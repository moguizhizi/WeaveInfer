#pragma once

#include "hicache_store.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unistd.h>

namespace weaveinfer::distributed {

/**
 * Worker 独占的临时前缀目录，由本卡执行线程串行访问。单个匿名文件循环存放完整对象，
 * 模型布局及 Token 身份只保存在本次加载的内存索引中，卸载后文件随描述符关闭而回收。
 * 读出的槽位与文件无引用关系，仍由调用者保护至设备传输结束。
 */
class WorkerDiskPrefix {
    /** 一个完整 KV 页或一个模型状态快照，只有写入全部分量后才对查询可见。 */
    struct Entry {
        hicache::Key key;              ///< 保留完整历史以复核哈希，并区分同位置的页与快照。
        uint64_t end;                  ///< 文件区间的排他末尾，字节单位，不跨文件尾。
        uint64_t checksum;             ///< 写入时按分量顺序计算，用于检测数据损坏。
        std::vector<size_t> sizes;     ///< 对应本卡布局的各分量字节数，不从外部文件恢复形状。
        std::shared_ptr<void> layout;  ///< 模型提供的不可变布局信息，普通页为空。
    };

    /** 与公共前缀目录使用同一身份，最终相等性由 Key 复核。 */
    struct Hash {
        size_t operator()(const hicache::Key &key) const { return size_t(key.hash); }
    };

    const uint64_t limit;                              ///< 本卡文件数据上限，来自本机配置均分。
    const int fd;                                      ///< 仅本对象关闭，不随进程执行新程序继承。
    uint64_t next = 0;                                 ///< 下次写入起点，剩余不足一个对象时归零。
    std::map<uint64_t, Entry> ranges;                  ///< 起点到完整对象的索引，不允许区间交叠。
    std::unordered_map<hicache::Key, uint64_t, Hash> offsets; ///< 前缀身份到文件起点的反向索引。

    /** 为指定目录创建权限受限的临时文件，立即解除目录项，不读取历史文件。 */
    static int Open(const std::string &directory, uint64_t bytes) {
        if (directory.empty() || directory.front() != '/' || directory.find('\0') != std::string::npos ||
            !bytes || bytes > uint64_t(std::numeric_limits<off_t>::max()))
            throw std::invalid_argument("invalid worker disk prefix options");

        std::string name = directory + "/weaveinfer-prefix-XXXXXX";
        int file = mkostemp(name.data(), O_CLOEXEC);
        if (file < 0) throw std::runtime_error("cannot create worker disk prefix file");
        if (unlink(name.c_str())) {
            close(file);
            throw std::runtime_error("cannot isolate worker disk prefix file");
        }
        return file;
    }

    /** 按顺序累积整字和不足一字的尾部，不要求分量起点对齐。 */
    static void Update(uint64_t &digest, const uint8_t *data, size_t size) {
        while (size >= sizeof(uint64_t)) {
            uint64_t value;
            std::memcpy(&value, data, sizeof(value));
            digest = (digest ^ value) * 1099511628211ULL;
            data += sizeof(value);
            size -= sizeof(value);
        }
        while (size--) digest = (digest ^ *data++) * 1099511628211ULL;
    }

    /**
     * 在主机预算锁外按层读写，不发布短读或部分写入的数据。
     * @param offset 已校验的文件起点，调用方保证完整对象在额度内。
     * @param hit 持有全部分量的主机槽位，读时为未发布的独占目标。
     * @param write 写入文件时为真，回载时为假。
     * @param digest 完整传输后的校验值，失败时不可使用。
     * @return 遇到文件末尾或不可恢复的 I/O 错误返回假。
     */
    bool Transfer(uint64_t offset, const hicache::Hit &hit, bool write, uint64_t &digest) const {
        digest = 14695981039346656037ULL;
        for (size_t i = 0; i < hit.sizes.size(); ++i) {
            auto *data = hit.slot->Data(i);
            const auto size = hit.sizes[i];
            size_t done = 0;
            while (done < size) {
                const auto chunk = std::min<size_t>(size - done, 1u << 30);
                const auto n = write ? pwrite(fd, data + done, chunk, off_t(offset))
                                     : pread(fd, data + done, chunk, off_t(offset));
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) return false;
                done += size_t(n);
                offset += uint64_t(n);
            }
            Update(digest, data, size);
        }
        return true;
    }

public:
    WorkerDiskPrefix(const std::string &directory, uint64_t bytes) : limit(bytes), fd(Open(directory, bytes)) {}
    WorkerDiskPrefix(const WorkerDiskPrefix &) = delete;
    WorkerDiskPrefix &operator=(const WorkerDiskPrefix &) = delete;
    ~WorkerDiskPrefix() { close(fd); }

    /** 即使截断失败也先撤销全部索引，禁止旧对象恢复。 */
    void Clear() {
        offsets.clear();
        ranges.clear();
        next = 0;
        if (ftruncate(fd, 0)) throw std::runtime_error("cannot clear worker disk prefix file");
    }

    /**
     * 备份已完成的 CPU 副本。写入之前先撤销所有重叠区间，写失败时不能命中被覆盖的旧对象。
     * @param key 完整页或同位置的快照身份。
     * @param source 只接受已发布的驻留副本，快照必须已有模型布局。
     * @return 已有完整副本或新写入成功返回真，放不下或 I/O 失败时保留正常推理路径。
     */
    bool Save(const hicache::Key &key, const hicache::Hit &source) {
        if (offsets.count(key)) return true;
        if (!source.slot || !source.serial || source.sizes.empty() || (key.snapshot && !source.layout)) return false;
        uint64_t bytes = 0;
        for (auto size : source.sizes) {
            if (!size || size > limit - bytes) return false;
            bytes += size;
        }

        const auto start = limit - next >= bytes ? next : 0;
        const auto end = start + bytes;
        auto it = ranges.lower_bound(start);
        if (it != ranges.begin() && std::prev(it)->second.end > start) --it;
        while (it != ranges.end() && it->first < end) {
            offsets.erase(it->second.key);
            it = ranges.erase(it);
        }

        uint64_t digest;
        if (!Transfer(start, source, true, digest)) return false;
        ranges.emplace(start, Entry{key, end, digest, source.sizes, source.layout});
        offsets.emplace(key, start);
        next = end;
        return true;
    }

    /**
     * 查询已备份对象，读入有预算保护的独立槽位。文件短读或校验失败时立即撤销该对象。
     * @param key 需要精确匹配的前缀身份。
     * @param cache 本卡主机目录，不允许绕过其预算分配临时空间。
     * @return 校验完整的临时副本，未命中或容量不足时为空。零序号不更新 CPU 目录的访问计数。
     */
    hicache::Hit Read(const hicache::Key &key, hicache::Cache &cache) {
        auto found = offsets.find(key);
        if (found == offsets.end()) return {};
        auto it = ranges.find(found->second);
        const auto &entry = it->second;
        auto slot = cache.Stage(entry.sizes);
        if (!slot) return {};

        hicache::Hit hit{std::move(slot), entry.sizes, 0, entry.layout};
        uint64_t digest;
        if (Transfer(it->first, hit, false, digest) && digest == entry.checksum) return hit;
        offsets.erase(found);
        ranges.erase(it);
        return {};
    }
};

} // namespace weaveinfer::distributed
