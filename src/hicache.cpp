#include "hicache.h"
#include "json11.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace weaveinfer {
namespace hicache {
namespace {

/** 在原生边界复核 JSON 字段，避免错误的 worker 配置被解释成默认值。 */
std::string Choice(const json11::Json &root, const char *key, std::initializer_list<const char *> options) {
    const auto &value = root[key].string_value();
    if (std::find(options.begin(), options.end(), value) == options.end()) {
        std::string message = std::string("invalid HiCache option: ") + key;
        if (std::string(key) == "hicache_host_memory_mode" && value == "buffer_only") {
            message += " ('buffer_only' requires L3 support)";
        }
        for (auto it = options.begin(); it != options.end(); ++it) {
            message += it == options.begin() ? ", choose from " : ", ";
            message += *it;
        }
        throw std::invalid_argument(message);
    }
    return value;
}

/** 只接受可精确转换为正 int 的计数。 */
int Count(const json11::Json &value, const char *key) {
    double number = value.number_value();
    if (!value.is_number() || !(number >= 1 && number <= std::numeric_limits<int>::max()) ||
        std::floor(number) != number) {
        throw std::invalid_argument(std::string("invalid HiCache count: ") + key);
    }
    return static_cast<int>(number);
}

} // namespace

Config ParseConfig(const std::string &json, int groupSize) {
    std::string error;
    auto root = json11::Json::parse(json, error);
    if (!error.empty() || !root.is_object() || !root["enable_hierarchical_cache"].is_bool() ||
        !root["enable_metrics"].is_bool() || groupSize < 1) {
        throw std::invalid_argument("invalid HiCache startup configuration");
    }

    Config config;
    config.enabled = root["enable_hierarchical_cache"].bool_value();
    if (root.object_items().count("reload_experiment"))
        config.reloadExperiment = Choice(root, "reload_experiment", {"longest", "recompute"});
    config.metrics = root["enable_metrics"].bool_value();
    config.hostFraction = root["hicache_host_memory_fraction"].number_value();
    if (!(config.hostFraction > 0 && config.hostFraction <= 1)) {
        throw std::invalid_argument("invalid --hicache-host-memory-fraction");
    }
    config.hostMode = Choice(root, "hicache_host_memory_mode", {"cache"});
    config.layout = Choice(root, "hicache_mem_layout", {"layer_first"});
    config.writeScope = Choice(root, "hicache_write_scope", {"prompt", "all"});
    config.writePolicy = Choice(root, "hicache_write_policy", {"write_through", "write_through_selective", "write_back"});
    config.evictionPolicy = Choice(root, "hicache_eviction_policy", {"lru", "arc"});
    config.ioBackend = Choice(root, "hicache_io_backend", {"auto", "direct", "kernel"});
    if (root.object_items().count("prefix_cache_snapshot_interval_tokens")) {
        config.snapshotTokens = Count(root["prefix_cache_snapshot_interval_tokens"], "snapshot tokens");
    }
    const bool disk = root.object_items().count("hicache_disk_dir") || root.object_items().count("hicache_disk_bytes");
    if (disk && (!config.enabled || config.writePolicy == "write_back"))
        throw std::invalid_argument("disk prefixes require write-through hierarchical caching");
    if (!config.enabled) {
        return config;
    }

    const int processes = Count(root["local_processes"], "local processes");
    const auto &text = root["available_bytes"].string_value();
    if (processes % groupSize != 0 || text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("invalid HiCache memory snapshot or local process group size");
    }
    const uint64_t available = std::stoull(text);
    constexpr uint64_t reserve = 10ull << 30;
    const uint64_t remaining = available > reserve ? available - reserve : 0;
    config.instanceBytes = config.hostFraction == 1 ? remaining :
        static_cast<uint64_t>(static_cast<long double>(remaining) * config.hostFraction);
    config.processBytes = config.instanceBytes / processes;
    if (disk) {
        config.diskDirectory = root["hicache_disk_dir"].string_value();
        const auto &bytes = root["hicache_disk_bytes"].string_value();
        if (config.diskDirectory.empty() || config.diskDirectory.front() != '/' ||
            config.diskDirectory.find('\0') != std::string::npos || bytes.empty() ||
            bytes.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("invalid HiCache disk directory or budget");
        const auto total = std::stoull(bytes);
        if (total > uint64_t(std::numeric_limits<int64_t>::max()) || total < uint64_t(processes) || !config.processBytes)
            throw std::invalid_argument("insufficient or invalid HiCache disk or staging budget");
        config.diskBytes = total / processes;
    }
    return config;
}

uint64_t Budget::Used() const {
    std::lock_guard<std::mutex> guard(mutex);
    return used;
}

bool Budget::Reserve(uint64_t bytes) {
    std::lock_guard<std::mutex> guard(mutex);
    if (bytes > limit - used) {
        return false;
    }
    used += bytes;
    return true;
}

void Budget::Release(uint64_t bytes) {
    std::lock_guard<std::mutex> guard(mutex);
    used -= bytes;
}

std::shared_ptr<HostPool> HostPool::Create(const std::shared_ptr<Budget> &budget,
                                           const std::vector<size_t> &sizes, size_t count,
                                           const Allocator &allocator) {
    if (!budget || sizes.empty() || count == 0 || !allocator) {
        throw std::invalid_argument("missing HiCache budget, components, slots or allocator");
    }

    std::shared_ptr<HostPool> pool(new HostPool());
    for (size_t size : sizes) {
        if (size == 0 || size > (std::numeric_limits<size_t>::max() - pool->bytes) / count) {
            throw std::invalid_argument("empty or overflowing HiCache component");
        }
        pool->offsets.push_back(pool->bytes);
        pool->bytes += size * count;
    }
    if (!budget->Reserve(pool->bytes)) {
        return nullptr;
    }

    // 从此处开始，后续任意分配异常都会通过析构回滚本次预留。
    pool->budget = budget;
    pool->strides = sizes;
    pool->freeSlots.reserve(count);
    for (size_t i = count; i > 0; --i) {
        pool->freeSlots.push_back(i - 1);
    }
    pool->storage = allocator(pool->bytes);
    if (!pool->storage) {
        throw std::bad_alloc();
    }
    return pool;
}

/** 最后一个槽位归还后先释放数据，再允许其他池使用预算。 */
HostPool::~HostPool() {
    storage.reset();
    if (budget) {
        budget->Release(bytes);
    }
}

std::shared_ptr<HostPool::Slot> HostPool::Acquire() {
    std::unique_lock<std::mutex> lock(mutex);
    if (freeSlots.empty()) {
        return nullptr;
    }
    std::unique_ptr<Slot> slot(new Slot(shared_from_this(), freeSlots.back()));
    freeSlots.pop_back();
    // 创建共享控制块若失败，槽位析构也需要取得这把锁。
    lock.unlock();
    return std::shared_ptr<Slot>(std::move(slot));
}

/** 最后一个使用者释放句柄时归还槽位，其他池不能借用它的容量。 */
HostPool::Slot::~Slot() {
    std::lock_guard<std::mutex> guard(owner->mutex);
    owner->freeSlots.push_back(index);
}

uint8_t *HostPool::Slot::Data(size_t component) const {
    return owner->storage.get() + owner->offsets.at(component) + index * owner->strides.at(component);
}

} // namespace hicache
} // namespace weaveinfer
