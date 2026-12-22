// Qwen3.5 共同前缀准入。以构造状态驱动正式快照、目录、页池与线程准入逻辑。
#include "qwen3_5.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace weaveinfer;
namespace hc = weaveinfer::hicache;
using Json = json11::Json;
constexpr int page = 128, pages = 6, shards = 4;
constexpr size_t bytes = page*16*sizeof(uint16_t);
Json::object report;
size_t verified = 0, errors = 0, total = 0, maximum = 0;

void Check(bool value, const char *reason) {
    if (!value) throw std::runtime_error(reason);
}

void Cuda(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

/** 线程模型夹具。两个线性层和一个分页层，借用测试持有的两卡 K、V 池直至模型析构。 */
class Mixed final : public Qwen3_5Model {
    PagedCacheManager **pools; // 顺序为 K0、K1、V0、V1，由本用例创建并在模型退出后释放。
public:
    using basellm::ReloadHostPrefix;
    explicit Mixed(PagedCacheManager **storage) : pools(storage) {
        block_cnt = 3;
        weight.weight[language_prefix+"layers.2.self_attn.o_proj.weight"];
    }
    std::vector<std::pair<int, PagedCacheManager*>> GetPagedKVCacheManagers(int layer, bool key) const override {
        if (layer != 2) return {};
        return {{0,pools[key ? 0 : 2]}, {1,pools[key ? 1 : 3]}};
    }
};

void Compare(const void *device, size_t length, int value) {
    std::vector<uint8_t> buffer(length);
    Cuda(cudaMemcpy(buffer.data(), device, length, cudaMemcpyDeviceToHost));
    for (auto x : buffer) {
        size_t delta = std::abs(int(x)-value);
        errors += delta != 0;
        maximum = std::max(maximum, delta);
        total += delta;
    }
    verified += length;
}

void Run(const std::string &name) {
    SetPageLen(page);
    setenv("WEAVEINFER_PREFIX_CACHE", "1", 1);
    setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_MAX_PER_REQUEST", "8", 1);
    setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", "8", 1);
    const bool missingState = name == "state_hole";
    const bool noState = name == "no_state";
    const bool skew = name.find("shard_") == 0;
    const bool gap = name.find("page_") == 0;
    const int absent = skew ? 3 : gap ? name.back()-'0' : -1;
    const int cut = noState || (gap && absent <= 2) ? 0 :
                    (missingState || skew || (gap && absent <= 4)) ? 256 : 512;
    report["expected_tokens"] = cut;
    std::unique_ptr<PagedCacheManager> owners[shards];
    PagedCacheManager *pools[shards] = {};
    Cuda(cudaSetDevice(0));
    Mixed model(pools);
    hc::Config cfg;
    cfg.enabled = cfg.metrics = true;
    cfg.ioBackend = "direct";
    cfg.snapshotTokens = 256;
    cfg.processBytes = 16 << 20;
    model.ConfigureHierarchicalCache(cfg);
    auto cache = model.HostCache();
    std::vector<int> tokens(769, 13);
    auto keys = hc::Keys(tokens, 0, pages*page, page);
    auto address = [&](int i, int id) {
        Check(id >= 0 && id < pages, "invalid physical page");
        return static_cast<uint8_t*>(pools[i]->cudaData)+id*bytes;
    };
    std::vector<int> ids[shards];
    for (int i = 0; i < shards; ++i) {
        Cuda(cudaSetDevice(i%2));
        Data shape(DataType::FLOAT16, {1,0,16});
        shape.dataDevice = DataDevice::CUDA;
        shape.dataDeviceIds = {i%2};
        owners[i].reset(CreatePagedCacheManager(PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE,
                                                shape, page, pages));
        pools[i] = owners[i].get();
        pools[i]->hierarchy = cache;
        pools[i]->hierarchyIndex = i;
        for (int p = 0; p < pages; ++p) {
            ids[i].push_back(pools[i]->GetUnusedPageIndex(true));
            Cuda(cudaMemset(address(i, ids[i].back()), 1+20*i+p, bytes));
        }
        Cuda(cudaDeviceSynchronize());
    }
    auto writer = cache->Begin();
    for (int p = 0; p < pages; ++p) {
        if (gap && p+1 == absent) continue;
        std::vector<hc::Part> parts;
        for (int i = 0; i < shards; ++i) {
            if (skew && p+1 == absent && i == name.back()-'0') continue;
            parts.push_back({address(i, ids[i][p]), bytes, i%2});
        }
        cache->Save(keys.at(p), std::move(parts), writer);
    }
    cache->Drain();
    Check(cache->Stats()["offload_objects"] == size_t(pages-int(gap)), "page fixture incomplete");
    for (int i = 0; i < shards; ++i) {
        Cuda(cudaSetDevice(i%2));
        Cuda(cudaMemset(pools[i]->cudaData, 0xaf, pages*bytes));
        Cuda(cudaDeviceSynchronize());
        pools[i]->ReleasePageIndices(ids[i]);
    }

    Cuda(cudaSetDevice(0));
    for (int n : {256,512}) {
        ResponseContext s;
        s.Init(3, DataType::FLOAT32, DataType::FLOAT32);
        s.allTokens = s.currentTokens = tokens;
        s.inputTokens = 769;
        s.cacheRequest = cache->Begin();
        s.pastKeyValues[2].first.Resize({1,n,16});
        for (int i = 0; i < 4; ++i) {
            if (i == 3 && (noState || (missingState && n == 512))) continue;
            auto &kv = s.pastKeyValues[i/2];
            auto &t = i%2 ? kv.second : kv.first;
            t.dataDevice = DataDevice::CUDA;
            t.dataDeviceIds = {0};
            t.isLinearAttention = true;
            t.Resize({1,16,4});
            t.Allocate();
            Cuda(cudaMemset(t.cudaData, 10*(n/256)+i, t.GetBytes()));
        }
        Cuda(cudaDeviceSynchronize());
        bool saved = model.TryRecordPagedPrefixCacheExtra(&s);
        Check(saved == !(noState || (missingState && n == 512)), "invalid partial snapshot");
    }
    cache->Drain();
    ResponseContext reader;
    reader.Init(3, DataType::FLOAT32, DataType::FLOAT32);
    reader.currentTokens = reader.allTokens = tokens;
    reader.inputTokens = 769;
    reader.cacheRequest = cache->Begin();
    model.ReloadHostPrefix(&reader);
    auto stats = cache->Stats();
    report["reused_tokens"] = int(stats["reused_tokens"]);
    report["matched_tokens"] = int(stats["matched_tokens"]);
    report["reload_bytes"] = double(stats["reload_bytes"]);
    Check(stats["matched_tokens"] == size_t(absent > 0 ? (absent-1)*page : 768), "wrong CPU coverage");
    Check(stats["reused_tokens"] == size_t(cut) && stats["reload_bytes"] == shards*bytes*(cut/page) &&
          !stats["reload_aborted"] && !stats["reload_failures"], "wrong common frontier");

    for (int i = 0; i < shards; ++i) {
        Cuda(cudaSetDevice(i%2));
        std::vector<int> found;
        pools[i]->Query(tokens, found);
        Check(found.size() == size_t(cut/page), "inconsistent publication");
        for (int p = 0; p < cut/page; ++p) Compare(address(i,found[p]), bytes, 1+20*i+p);
        if (!cut) Compare(address(i,0), pages*bytes, 0xaf);
        Check(pools[i]->FreePageCount() == pages, "leaked page references");
    }
    Cuda(cudaSetDevice(0));
    if (cut) {
        Check(model.RestorePagedPrefixCacheExtra(&reader, cut), "cannot restore matching state");
        for (int i = 0; i < 4; ++i) {
            auto &kv = reader.pastKeyValues[i/2];
            auto &t = i%2 ? kv.second : kv.first;
            Check(t.cudaData && t.GetBytes() == 256, "invalid restored tensor");
            Compare(t.cudaData, t.GetBytes(), 10*(cut/256)+i);
        }
    }
    cache->Clear();
    Check(!cache->Stats()["used_bytes"] && !errors && verified, "unreleased slots or corrupt data");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3 || std::string(argv[1]) != "joint") return 2;
    int code = 0;
    try { Run(argv[2]); }
    catch (const std::exception &e) {
        report["error"] = e.what();
        std::cerr << argv[2] << ": " << e.what() << '\n';
        code = 1;
    }
    report["case"] = argv[2];
    report["verified_bytes"] = double(verified);
    report["max_abs_error"] = int(maximum);
    report["mean_abs_error"] = verified ? double(total)/verified : 0;
    report["failed_elements"] = int(errors);
    std::cout << Json(report).dump() << '\n';
    return code;
}
