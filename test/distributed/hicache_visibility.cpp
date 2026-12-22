// 仅链接进 TP1 测试 worker。保留正式目录查询、CUDA 搬运、逐层等待和公共索引发布。
#include "distributed/qwen3_layer.h"
#include "fastllm.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <cstdlib>
#include <fstream>
#include <future>
#include <stdexcept>

namespace hc = weaveinfer::hicache;
using Executor = weaveinfer::distributed::Qwen3LayerExecutor;
using Views = std::vector<weaveinfer::Data*>;
using Json = json11::Json;
using Transfer = hc::Completion(const std::vector<hc::Copy>&, bool, const std::string&, std::string*);
extern Transfer RealTransfer asm("__real_" TRANSFER_SYMBOL);
extern Transfer TestTransfer asm("__wrap_" TRANSFER_SYMBOL);
std::shared_ptr<hc::Request> RealBegin(hc::Cache*) asm("__real_" BEGIN_SYMBOL);
std::shared_ptr<hc::Request> TestBegin(hc::Cache*) asm("__wrap_" BEGIN_SYMBOL);
hc::Hit RealLookup(hc::Cache*, const hc::Key&) asm("__real_" LOOKUP_SYMBOL);
hc::Hit TestLookup(hc::Cache*, const hc::Key&) asm("__wrap_" LOOKUP_SYMBOL);
void RealBind(hc::Reload*, const Views&) asm("__real_" BIND_SYMBOL);
void TestBind(hc::Reload*, const Views&) asm("__wrap_" BIND_SYMBOL);
void RealWait(hc::Reload*, size_t) asm("__real_" WAIT_SYMBOL);
void TestWait(hc::Reload*, size_t) asm("__wrap_" WAIT_SYMBOL);
void RealPublish(hc::Reload*) asm("__real_" PUBLISH_SYMBOL);
void TestPublish(hc::Reload*) asm("__wrap_" PUBLISH_SYMBOL);
void RealEnd(Executor*) asm("__real_" END_SYMBOL);
void TestEnd(Executor*) asm("__wrap_" END_SYMBOL);

namespace {
// 每个 worker 运行一个用例。只对第三个请求注入，前两次建立并挤出前缀，最后两次检验恢复。
const std::string mode = std::getenv("KV_VISIBILITY") ? std::getenv("KV_VISIBILITY") : "";
int ordinal = 0;
bool staging = false, hold = false, recorded = false;
std::shared_ptr<uint8_t> scratch;
std::weak_ptr<hc::Cache> directory;
Views views;
std::vector<hc::Copy> parts;
std::vector<int> attempts, waits, completed;
int heldPolls = 0, pendingMiss = 0, injected = 0, published = 0;
int during = -1, before = -1, after = -1, atFailure = -1;
const std::vector<int> prefix(128, 8);

void Check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

void Cuda(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

/** 在单独的读者线程查询所有层的实际页索引。调用方在指定边界暂停推进，保证视图不被释放。 */
int Visible() {
    Check(views.size() == 56, "invalid bound views");
    return std::async(std::launch::async, [] {
        int visible = 0;
        for (auto *view : views) {
            std::vector<int> pages;
            view->pagedKVCacheData->Query(prefix, pages);
            visible += int(pages.size());
        }
        return visible;
    }).get();
}

/** 从首次推理留下的同一页构造独立写入者。真实 D2H 的完成确认可延后到第三次查询返回。 */
void Prepare(hc::Cache *cache) {
    auto key = hc::Keys(prefix, 0, 128, 128).front();
    cache->Drain();
    auto old = RealLookup(cache, key);
    Check(old.slot && old.sizes == std::vector<size_t>(56, 262144), "missing original K/V");
    uint8_t *buffer = nullptr;
    Cuda(cudaMalloc(reinterpret_cast<void**>(&buffer), 56*262144));
    scratch.reset(buffer, [](uint8_t *p) { cudaFree(p); });
    std::vector<hc::Part> original;
    for (size_t i = 0; i < old.sizes.size(); ++i) {
        auto dst = buffer+i*262144;
        Cuda(cudaMemcpy(dst, old.slot->Data(i), 262144, cudaMemcpyHostToDevice));
        original.push_back({dst, 262144, 0});
    }
    old = {};
    cache->Clear();

    auto writer = RealBegin(cache);
    staging = true;
    hold = mode == "pending";
    auto fence = cache->Save(key, std::move(original), writer);
    cache->Flush();
    staging = false;
    if (!hold) cache->Drain();
}
} // namespace

std::shared_ptr<hc::Request> TestBegin(hc::Cache *cache) {
    ++ordinal;
    if (ordinal == 3) {
        directory = cache->shared_from_this();
        if (mode == "ready" || mode == "pending") Prepare(cache);
    }
    return RealBegin(cache);
}

hc::Hit TestLookup(hc::Cache *cache, const hc::Key &key) {
    auto hit = RealLookup(cache, key);
    if (hold) {
        Check(key == hc::Keys(prefix, 0, 128, 128).front() && !hit.slot && heldPolls > 0,
              "pending CPU copy was visible or not queried");
        ++pendingMiss;
        hold = false;
    }
    return hit;
}

/** 记录各分量物理地址。提交前或事件完成后仅首次抛错，检测重试是否改变目标或覆盖其他分量。 */
hc::Completion TestTransfer(const std::vector<hc::Copy> &copies, bool read, const std::string &backend,
                            std::string *selected) {
    if (ordinal != 3 || (!read && !staging)) return RealTransfer(copies, read, backend, selected);
    Check(backend == "direct", "wrong backend");
    int id = -1;
    if (read) {
        Check(copies.size() == 1 && copies[0].gpu == 0 && copies[0].bytes == 262144, "unexpected read");
        const auto &copy = copies.front();
        id = 0;
        while (size_t(id) < parts.size() && parts[id].host != copy.host) ++id;
        if (size_t(id) == parts.size()) parts.push_back(copy);
        else Check(parts[id].device == copy.device, "retry changed destination");
        attempts.push_back(id);
        if (!injected && mode == "submit_" + std::to_string(id)) {
            ++injected;
            atFailure = int(waits.size());
            throw std::runtime_error("injected H2D submission failure");
        }
    } else {
        Check(copies.size() == 56, "unexpected staged write");
    }

    std::string path;
    auto event = RealTransfer(copies, read, backend, &path);
    Check(path == "direct", "unexpected fallback");
    if (selected) *selected = path;
    return [event, read, id](bool wait) {
        if (!read && hold && !wait) {
            ++heldPolls;
            return false;
        }
        if (!event(wait)) return false;
        if (read && ordinal == 3) {
            if (!injected && mode == "done_" + std::to_string(id)) {
                ++injected;
                atFailure = int(waits.size());
                throw std::runtime_error("injected H2D completion failure");
            }
            completed.push_back(id);
        }
        return true;
    };
}

void TestBind(hc::Reload *reload, const Views &bound) {
    RealBind(reload, bound);
    if (ordinal != 3) return;
    views = bound;
    if (mode == "serial")
        for (size_t i = 0; i < bound.size(); ++i) RealWait(reload, i);
}

void TestWait(hc::Reload *reload, size_t i) {
    if (ordinal == 3 && i == 5) {
        Check(completed.size() == (mode == "serial" ? 56 : 5), "wrong completion boundary before layer 3 V");
        during = Visible();
    }
    RealWait(reload, i);
    if (ordinal == 3) waits.push_back(int(i));
}

void TestPublish(hc::Reload *reload) {
    if (ordinal == 3) before = Visible();
    RealPublish(reload);
    if (ordinal == 3) {
        after = Visible();
        ++published;
        views.clear();
    }
}

void TestEnd(Executor *executor) {
    RealEnd(executor);
    if (ordinal != 3 || recorded) return;
    recorded = true;
    auto cache = directory.lock();
    Check(bool(cache) && !hold, "request ended without expected lookup");
    cache->Drain();
    scratch.reset();
    auto dir = std::getenv("WEAVEINFER_HICACHE_METRICS_DIR");
    Check(dir, "missing evidence directory");
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(std::string(dir)+"/visibility.json");
    file << Json(Json::object{{"mode", mode}, {"attempts", attempts}, {"waits", waits},
        {"completed", completed}, {"injected", injected}, {"waited_before_error", atFailure},
        {"during", during}, {"before", before}, {"after", after}, {"published", published},
        {"held_polls", heldPolls}, {"pending_miss", pendingMiss}}).dump() << '\n';
    file.close();
}
