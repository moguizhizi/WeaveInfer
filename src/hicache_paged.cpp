#include "fastllm.h"
#include "hicache_store.h"

#include <chrono>
#include <limits>
#include <stdexcept>

namespace weaveinfer {
namespace hicache {

/** 仅接受连续的 [pages, tokens, heads, dimension]，拒绝无法整字节寻址的分片。 */
Part PageComponent(PagedCacheManager &manager, int id) {
    if (manager.dims.size() != 4 || manager.dims[1] != manager.pageLen ||
        id < 0 || id >= manager.maxPages || manager.unitSize <= 0 || manager.unitSizeDiv <= 0)
        throw std::invalid_argument("invalid HiCache page shape or id");
    size_t bytes = manager.unitSize;
    for (int i = 1; i < 4; ++i) {
        if (manager.dims[i] < 1 || bytes > std::numeric_limits<size_t>::max() / manager.dims[i])
            throw std::overflow_error("invalid HiCache page stride");
        bytes *= manager.dims[i];
    }
    if (bytes % manager.unitSizeDiv) throw std::invalid_argument("fractional HiCache page");
    bytes /= manager.unitSizeDiv;
    bool gpu = manager.dataDevice == DataDevice::CUDA;
    auto *base = gpu ? static_cast<uint8_t*>(manager.cudaData) : manager.cpuData;
    if (!base || bytes > std::numeric_limits<size_t>::max() / manager.maxPages)
        throw std::invalid_argument("missing HiCache page storage");
    return {base + id * bytes, bytes, gpu ? (manager.dataDeviceIds.empty() ? 0 : manager.dataDeviceIds[0]) : -1};
}

void SavePages(const std::shared_ptr<Cache> &cache, const std::shared_ptr<Request> &request,
               const std::vector<Data*> &layers, const std::vector<int> &tokens, uint32_t position,
               size_t prompt, size_t &recorded) {
    if (!cache || !request || layers.empty() || !cache->config.enabled) return;
    const int page = layers.front()->pageLen;
    if (page < 1) return;
    size_t valid = tokens.size();
    std::set<PagedCacheManager*> seen;
    for (auto *data : layers) {
        if (!data || !data->pagedKVCacheData || data->pageLen != page || data->pageIndex.empty() ||
            !seen.insert(data->pagedKVCacheData).second) return;
        valid = std::min(valid, (data->pageIndex.size()-1) * page + data->lastPageLen);
    }
    if (cache->config.writeScope == "prompt") valid = std::min(valid, prompt);
    if (valid / page <= recorded) return;
    auto keys = Keys(tokens, position, valid, page);
    for (size_t i = 0; i < layers.size(); ++i) {
        auto *manager = layers[i]->pagedKVCacheData;
        std::lock_guard<std::mutex> lock(manager->pageIndexLocker);
        if (auto owner = manager->hierarchy.lock()) {
            if (owner != cache || manager->hierarchyIndex != i)
                throw std::runtime_error("HiCache layer identity changed");
        }
        manager->hierarchy = cache;
        manager->hierarchyIndex = i;
    }

    for (; recorded < keys.size(); ++recorded) {
        auto &key = keys[recorded];
        if (!cache->Eligible(key, prompt, request)) continue;
        std::vector<Part> parts;
        for (auto *data : layers) parts.push_back(PageComponent(*data->pagedKVCacheData, data->pageIndex[recorded]));
        // 反复命中同一组只读页时复用已有写回保护，避免请求越多回调链越长。
        if (cache->config.writePolicy == "write_back") {
            std::shared_ptr<Fence> first;
            bool same = true;
            for (auto *data : layers) {
                auto &manager = *data->pagedKVCacheData;
                std::lock_guard<std::mutex> lock(manager.pageIndexLocker);
                auto it = manager.transfers.find(data->pageIndex[recorded]);
                if (it == manager.transfers.end() || !it->second || (first && first != it->second)) {
                    same = false;
                    break;
                }
                first = it->second;
            }
            if (same) continue;
        }
        auto fence = cache->Save(key, std::move(parts), request);
        try {
            for (auto *data : layers) {
                auto &manager = *data->pagedKVCacheData;
                std::lock_guard<std::mutex> lock(manager.pageIndexLocker);
                auto &old = manager.transfers[data->pageIndex[recorded]];
                if (old && cache->config.writePolicy == "write_back") {
                    // 同一只读页可能被多条不同物理链复用，每条链在最早失效的分量处写回。
                    auto prior = old;
                    old = std::make_shared<Fence>([prior, fence](){ prior->Retire(); fence->Retire(); });
                } else {
                    old = fence;
                }
            }
        } catch (...) {
            fence->Retire();
            throw;
        }
    }
    cache->Flush();
}

/** 一个请求独占的目标预留。CPU 引用和 GPU 页都由最终完成事件保护。 */
struct Reload::State {
    std::shared_ptr<Cache> cache; // 目录所属模型。
    std::shared_ptr<Request> request; // 结算实际回载。
    std::vector<PagedCacheManager*> layers; // 当前模型各层 K/V 物理池。
    std::vector<int> ids; // 完整请求，供最终前缀登记。
    uint64_t generation = 0; // 计划对应的 CPU 目录版本，清空后重新查找。
    uint32_t position = 0; // 起始 RoPE 位置。
    size_t page = 0, base = 0, count = 0; // 页长、GPU 公共命中页数、目标页数。
    std::vector<std::vector<int>> pages; // 各层的物理页号，包含已有 GPU 前缀。
    std::vector<std::vector<int>> held; // 已实际取得且必须归还的临时引用。
    std::vector<size_t> existing; // 本层已经命中的只读 GPU 页数。
    std::vector<Hit> hits; // 从 base 起的连续 CPU 副本。
    std::vector<Completion> done; // 按层分量索引，成功后置空。
    bool prepared = false; // PD 目标已被外部引用，不能换页。
    bool published = false; // 防止重复登记。
    bool cancelled = false; // 终止提交或组内放弃后置位，后续只允许等待和释放。

    ~State() {
        for (auto &event : done) {
            if (event) {
                try { event(true); } catch (...) {}
                event = {};
            }
        }
        for (size_t i = 0; i < held.size(); ++i)
            if (!held[i].empty()) layers[i]->ReleasePageIndices(held[i]);
    }
};

Reload::Reload() : state(new State()) {}
Reload::~Reload() = default;

int Reload::Plan(const std::shared_ptr<Cache> &cache, const std::shared_ptr<Request> &request,
                 const std::vector<PagedCacheManager*> &layers, const std::vector<int> &tokens,
                 uint32_t position, int maximum, size_t concurrentTokens) {
    auto &s = *state;
    if (!cache || !request || !cache->config.enabled || layers.empty() || tokens.empty() || maximum <= 0) return 0;
    if (s.cache) throw std::logic_error("HiCache reload plan already used");
    s.cache = cache;
    s.generation = cache->Generation();
    s.request = request;
    s.layers = layers;
    s.position = position;
    s.ids = tokens;
    if (!layers.front()) return 0;
    s.page = layers.front()->pageLen;
    if (!s.page) return 0;
    size_t maxPages = std::min<size_t>(maximum, tokens.size()-1) / s.page;
    s.base = maxPages;
    s.pages.resize(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        auto *manager = layers[i];
        if (!manager || size_t(manager->pageLen) != s.page || manager->hierarchy.lock() != cache ||
            manager->hierarchyIndex != i) return 0;
        manager->Query(tokens, s.pages[i], position);
        s.base = std::min(s.base, s.pages[i].size());
        maxPages = std::min(maxPages, size_t(manager->maxPages));
    }
    if (s.base >= maxPages) return int(s.base * s.page);

    cache->Count("lookup_tokens", (maxPages - s.base) * s.page);
    auto keys = Keys(tokens, position, maxPages * s.page, s.page);
    std::vector<std::pair<size_t, uint64_t>> options;
    uint64_t bytes = 0;
    for (size_t p = s.base; p < maxPages; ++p) {
        auto hit = cache->Lookup(keys[p]);
        if (!hit.slot || hit.sizes.size() != layers.size()) break;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (PageComponent(*layers[i], 0).bytes != hit.sizes[i]) throw std::runtime_error("stale HiCache layout");
            if (p >= s.pages[i].size()) bytes += hit.sizes[i];
        }
        s.hits.push_back(std::move(hit));
        options.emplace_back(s.hits.size() * s.page, bytes);
    }
    cache->Count("matched_tokens", s.hits.size() * s.page);
    auto cost = cache->Estimate();
    if (cost.tokensPerMs > 0) cost.overlapMs = concurrentTokens / cost.tokensPerMs;
    size_t chosen = cost.Choose(options);
    if (cache->config.reloadExperiment == "longest") chosen = s.hits.size() * s.page;
    if (cache->config.reloadExperiment == "recompute") chosen = 0;
    if (!options.empty() && cache->config.reloadExperiment.empty()) {
        // 标定不足时同样可能全量回载，单独区分真正经过成本比较的选择。
        cache->Count(cost.tokensPerMs > 0 && cost.bytesPerMs > 0 ? "calibrated_choices" : "fallback_choices");
    }
    if (!options.empty()) cache->Count(chosen == 0 ? "decisions_recompute" :
        (chosen == options.back().first ? "decisions_full" : "decisions_partial"));
    s.hits.resize(chosen / s.page);
    return int(s.base * s.page + chosen);
}

bool Reload::Start(int length, const std::vector<Data*> &prepared, size_t reserve,
                   const std::function<bool()> &cancelled) {
    auto &s = *state;
    if (s.cancelled || length < 0 || !s.page || length % s.page || !s.held.empty())
        throw std::invalid_argument("invalid HiCache reload boundary");
    s.count = length / s.page;
    if (s.count <= s.base) return true;
    if (s.generation != s.cache->Generation()) throw std::length_error("HiCache cache cleared before admission");
    if (s.count > s.base + s.hits.size()) throw std::runtime_error("HiCache prefix lost before reload");
    s.prepared = !prepared.empty();
    if (s.prepared && prepared.size() != s.layers.size()) throw std::invalid_argument("wrong PD target count");
    s.hits.resize(s.count - s.base);
    s.existing.resize(s.layers.size());
    s.held.resize(s.layers.size());
    s.done.resize(s.layers.size());
    for (size_t i = 0; i < s.layers.size(); ++i) {
        auto *manager = s.layers[i];
        auto &pages = s.pages[i];
        pages.resize(std::min(pages.size(), s.count));
        auto &held = s.held[i];
        s.existing[i] = s.prepared ? s.base : pages.size();
        if (s.prepared) {
            if (prepared[i]->pageIndex.size() < s.count) throw std::runtime_error("PD target too short");
            pages.assign(prepared[i]->pageIndex.begin(), prepared[i]->pageIndex.begin() + s.count);
            continue;
        }
        pages.reserve(s.count);
        held.reserve(s.count);
        // TP 协商及等待 GPU 目标期间，原有页号可能已经被调度器复用。
        std::vector<int> current;
        manager->Query(s.ids, current, s.position);
        if (current.size() < pages.size() || !std::equal(pages.begin(), pages.end(), current.begin()))
            throw std::length_error("HiCache GPU prefix changed before admission");
        manager->Pick(pages);
        held = pages;
        if (size_t(manager->FreePageCount()) < reserve + s.count - pages.size())
            throw std::length_error("HiCache reload requires free GPU pages");
        while (pages.size() < s.count) {
            int id = manager->GetUnusedPageIndex(true);
            pages.push_back(id);
            held.push_back(id);
        }
    }

    for (size_t i = 0; i < s.layers.size(); ++i) {
        std::vector<Copy> copies;
        for (size_t p = s.existing[i]; p < s.count; ++p) {
            auto part = PageComponent(*s.layers[i], s.pages[i][p]);
            copies.push_back({part.address, s.hits[p-s.base].slot->Data(i), part.bytes, part.gpu});
        }
        if (copies.empty()) continue;
        s.done[i] = s.cache->Load(std::move(copies), !s.prepared, cancelled);
        if (!s.done[i]) {
            s.cancelled = true;
            return false;
        }
    }
    return true;
}

void Reload::Cancel() {
    auto &s = *state;
    if (s.published) throw std::logic_error("HiCache cannot cancel a published reload");
    s.cancelled = true;
    for (size_t i = 0; i < s.done.size(); ++i) Wait(i);
}

void Reload::Bind(const std::vector<Data*> &layers) {
    auto &s = *state;
    if (s.cancelled || s.prepared || layers.size() != s.layers.size() || s.count <= s.base)
        throw std::runtime_error("invalid HiCache bind");
    for (size_t i = 0; i < layers.size(); ++i)
        RestorePagedCachePages(*layers[i], *s.layers[i], s.pages[i], int(s.count));
}

void Reload::Wait(size_t component) {
    auto &s = *state;
    if (component >= s.done.size() || !s.done[component]) return;
    auto begin = std::chrono::steady_clock::now();
    s.done[component](true);
    s.done[component] = {};
    if (s.cache->config.metrics) s.cache->Count("reload_wait_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - begin).count());
}

void Reload::Publish() {
    auto &s = *state;
    if (s.cancelled) throw std::logic_error("HiCache cannot publish a cancelled reload");
    if (s.published || s.count <= s.base) return;
    for (size_t i = 0; i < s.done.size(); ++i) Wait(i);
    if (s.generation != s.cache->Generation()) throw std::length_error("HiCache cache cleared during reload");
    if (!s.prepared) {
        for (size_t i = 0; i < s.layers.size(); ++i)
            s.layers[i]->Record(s.ids, s.pages[i], s.position);
    }
    for (auto &hit : s.hits) s.cache->Used(hit, s.request);
    s.cache->Count("reused_tokens", (s.count-s.base)*s.page);
    s.published = true;
}

} // namespace hicache
} // namespace weaveinfer
