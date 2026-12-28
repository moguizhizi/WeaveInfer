#include "distributed/worker_disk_prefix.h"

#include <array>
#include <iostream>

namespace {
using namespace weaveinfer;
using distributed::WorkerDiskPrefix;

/** 保留失败项的语义，交给后台入口记录非零退出码。 */
void Require(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

/** 覆盖真实启动配置解析和跨副本均分，使用超出双精度精确整数范围的奇数。 */
void ConfigCase(const std::string &name) {
    const std::string config = R"({"enable_hierarchical_cache":true,"enable_metrics":false,
        "hicache_host_memory_fraction":1,"hicache_host_memory_mode":"cache","hicache_mem_layout":"layer_first",
        "hicache_write_scope":"prompt","hicache_write_policy":"write_through","hicache_eviction_policy":"lru",
        "hicache_io_backend":"auto","hicache_disk_bytes":"9007199254740999","local_processes":4,)";
    const std::string path = name == "invalid_path" ? "." : "/tmp";
    const std::string available = name == "zero_host" ? "10" : "10737418304";
    const auto json = config + "\"available_bytes\":\"" + available + "\",\"hicache_disk_dir\":\"" + path + "\"}";
    try {
        auto parsed = hicache::ParseConfig(json, 2);
        Require(name == "quota" && parsed.diskBytes == 9007199254740999ULL / 4 && parsed.processBytes == 16 &&
                parsed.diskDirectory == path, "unexpected disk configuration");
    } catch (const std::invalid_argument &) {
        Require(name != "quota", "valid disk quota rejected");
    }
}

/**
 * 对本用例刚创建且没有目录项的文件注入截断或数据损坏。
 * @param directory 本用例独占的绝对目录，只允许修改其中带指定前缀的已删除文件。
 * @param truncate 设为真时截掉最后一个字节，否则翻转首字节。
 */
void Damage(const std::string &directory, bool truncate) {
    for (int fd = 3; fd < 1024; ++fd) {
        const auto path = "/proc/self/fd/" + std::to_string(fd);
        std::array<char, 4096> buffer{};
        const auto size = readlink(path.c_str(), buffer.data(), buffer.size());
        if (size <= 0 || size_t(size) == buffer.size()) continue;
        std::string link(buffer.data(), size_t(size));
        if (link.find(directory + "/weaveinfer-prefix-") || link.find(" (deleted)") == std::string::npos) continue;
        int flags = fcntl(fd, F_GETFD);
        Require(flags >= 0 && (flags & FD_CLOEXEC), "disk descriptor not isolated");
        if (truncate) {
            Require(ftruncate(fd, 15) == 0, "cannot truncate");
        } else {
            uint8_t first;
            Require(pread(fd, &first, 1, 0) == 1, "cannot read disk payload");
            first ^= 1;
            Require(pwrite(fd, &first, 1, 0) == 1, "cannot damage disk payload");
        }
        return;
    }
    throw std::runtime_error("missing anonymous worker file");
}

/**
 * 经过正式 CPU 缓存登记两段不同大小的数据，校验磁盘回载持有的真实槽位与布局。
 * @param name 独立检查的场景名称。
 * @param directory 仅本次运行使用的目录。
 */
void Check(const std::string &name, const std::string &directory) {
    if (name == "quota" || name == "invalid_path" || name == "zero_host") return ConfigCase(name);
    hicache::Config config;
    config.enabled = true;
    config.processBytes = 16;
    hicache::Runtime runtime(config);
    auto cache = std::make_shared<hicache::Cache>(runtime);
    auto access = cache->Begin();
    WorkerDiskPrefix disk(directory, name == "oversize" ? 15 : 39);
    auto keys = hicache::Keys({1, 2, 3, 4, 5, 6}, 0, 6, 2);
    auto key = keys.front();
    key.snapshot = name == "state" || name == "layout";
    std::array<uint8_t, 16> data{};
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i + 7);
    std::vector<hicache::Part> parts{{data.data(), 5, -1}, {data.data() + 5, 11, -1}};
    auto layout = std::make_shared<int>(73);
    cache->Save(key, parts, access);
    cache->Drain();
    if (name == "state") cache->Attach(key, layout);
    auto hit = cache->Lookup(key);
    Require(hit.slot && hit.serial && runtime.budget->Used() == 16, "missing CPU source");
    bool saved = disk.Save(key, hit);
    if (name == "oversize" || name == "layout") {
        Require(!saved && !disk.Read(key, *cache).slot, "invalid source published");
        return;
    }
    Require(saved, "cannot save complete object");
    if (name == "pinned" || name == "released") {
        Require(!disk.Read(key, *cache).slot && runtime.budget->Used() == 16, "overbooked host slot");
        if (name == "pinned") return;
    }
    hit = {};
    if (name == "wrapped") {
        for (size_t i = 1; i < keys.size(); ++i) {
            data[0] = uint8_t(i);
            cache->Save(keys[i], parts, access);
            cache->Drain();
            Require(disk.Save(keys[i], cache->Lookup(keys[i])), "cannot save next page");
        }
        Require(!disk.Read(key, *cache).slot, "old page after wrap");
        for (size_t i = 1; i < keys.size(); ++i) {
            auto kept = disk.Read(keys[i], *cache);
            Require(kept.slot && kept.slot->Data(0)[0] == i, "wrong page after wrap");
        }
        return;
    }

    cache->Clear();
    Require(runtime.budget->Used() == 0, "source not released");
    if (name == "short_read" || name == "corrupt") {
        Damage(directory, name == "short_read");
        Require(!disk.Read(key, *cache).slot && runtime.budget->Used() == 0, "bad data accepted or staging leaked");
        Require(!disk.Read(key, *cache).slot, "corrupt object reused");
        return;
    }
    if (name == "clear") {
        disk.Clear();
        Require(!disk.Read(key, *cache).slot, "cleared entry hit");
        return;
    }
    if (name == "collision" || name == "position" || name == "missing") {
        auto other = key;
        if (name == "collision") other.ids = std::make_shared<const std::vector<int>>(std::initializer_list<int>{9, 2});
        if (name == "position") ++other.position;
        if (name == "missing") other = keys[1];
        Require(!disk.Read(other, *cache).slot, "wrong page matched");
    } else if (name == "state") {
        Require(!disk.Read(keys.front(), *cache).slot, "state treated as KV page");
    } else Require(name == "roundtrip" || name == "released", "unknown case");

    auto restored = disk.Read(key, *cache);
    Require(restored.slot && !restored.serial && restored.sizes == std::vector<size_t>({5, 11}) &&
            !std::memcmp(restored.slot->Data(0), data.data(), 5) &&
            !std::memcmp(restored.slot->Data(1), data.data() + 5, 11), "disk payload mismatch");
    Require(key.snapshot ? restored.layout == layout : !restored.layout, "wrong layout");
    Require(!cache->Lookup(key).slot && runtime.budget->Used() == 16, "invalid staging charge");
    restored = {};
    Require(runtime.budget->Used() == 0, "staging not released");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    try {
        Check(argv[1], argv[2]);
        std::cout << "DISK_PASS " << argv[1] << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
}
