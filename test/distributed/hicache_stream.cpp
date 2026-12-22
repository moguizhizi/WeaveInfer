// 第二十七批。正式线程调度器，固定到达顺序，按实际提前规划量和搬运字节核对两次重访。
#include "model.h"
#include "hicache_store.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>

using namespace weaveinfer;
using Json = json11::Json;
using Clock = std::chrono::steady_clock;

namespace hc = weaveinfer::hicache;
using Transfer = hc::Completion(const std::vector<hc::Copy>&, bool, const std::string&, std::string*);
extern Transfer RealTransfer asm("__real_" TRANSFER_SYMBOL);
extern Transfer TrackTransfer asm("__wrap_" TRANSFER_SYMBOL);
using Plan = int(hc::Reload*, const std::shared_ptr<hc::Cache>&, const std::shared_ptr<hc::Request>&,
                 const std::vector<PagedCacheManager*>&, const std::vector<int>&, uint32_t, int, size_t);
extern Plan RealPlan asm("__real_" PLAN_SYMBOL);
extern Plan TrackPlan asm("__wrap_" PLAN_SYMBOL);
static std::atomic<uint64_t> reads{0}, writes{0}, unexpected{0}, planned{0}, concurrent{0}, ahead{0};
static std::atomic<int> injections{0};
static bool observeRecovery = false, pressure = false, calibrated = false;
static std::mutex observationLock;
static Json::array plans;

hc::Completion TrackTransfer(const std::vector<hc::Copy> &parts, bool read, const std::string &backend,
                             std::string *selected) {
    if (read && injections.load() > 0 && injections.fetch_sub(1) > 0)
        throw std::runtime_error("injected first-layer H2D submit failure");
    std::string path;
    auto event = RealTransfer(parts, read, backend, &path);
    if (selected) *selected = path;
    if (backend != "direct" || path != "direct") ++unexpected;
    (read ? reads : writes) += parts.size();
    return event;
}

int TrackPlan(hc::Reload *reload, const std::shared_ptr<hc::Cache> &cache, const std::shared_ptr<hc::Request> &req,
              const std::vector<PagedCacheManager*> &layers, const std::vector<int> &ids,
              uint32_t pos, int limit, size_t tokens) {
    int result = RealPlan(reload, cache, req, layers, ids, pos, limit, tokens);
    if (observeRecovery) {
        std::lock_guard<std::mutex> guard(observationLock);
        auto counters = cache->Stats();
        plans.emplace_back(Json::object{{"request",double(req->id)}, {"tokens",int(ids.size())},
            {"selected",result}, {"concurrent",int(tokens)}, {"head",ids.at(0)},
            {"preemptions",double(counters["preemptions"])}, {"calibrated",double(counters["calibrated_choices"])}});
    }
    // 2048 的前向开始前旧 GPU 页仍可见，仅统计挤出完成后的 768 Token 伴随计算。
    if (tokens == 768 && ids.size() == 513) {
        ++ahead;
        concurrent += tokens;
        planned += result;
    }
    return result;
}

namespace {
void Check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

/** 独立功能组。五个物理页先容纳四页输入，随后每个请求同时需要一个新页。 */
Json Recover(basellm &model, const std::string &mode, const std::string &dir) {
    const bool fault = mode == "retry" || mode == "exhaust";
    auto cache = model.HostCache();
    Json::array results;
    size_t firstGroupPlans = 0;
    GenerationConfig cfg;
    cfg.do_sample = false;
    cfg.output_logits = true;
    cfg.add_special_tokens = false;
    auto before = cache->Stats();
    for (int group = calibrated ? -18 : 0; group < 3; ++group) {
        if (group == 0 && calibrated) {
            before = cache->Stats();
            std::lock_guard<std::mutex> guard(observationLock);
            plans.clear();
        }
        cfg.output_token_limit = group < 0 || group == 1 ? 1 : 8;
        std::vector<int> handles;
        int length = group == 0 ? 256 : group == 1 ? 640 : 257;
        int head = group == 1 ? 710 : 410;
        if (group < 0) {
            int index = 18+group;
            length = index%3 == 1 ? 640 : 257;
            head = 810 + (index/3)*2 + int(index%3 == 1);
        }
        int n = group == 0 ? (pressure ? 3 : 2) : 1;
        if (group == 2 && fault) injections = mode == "retry" ? 1 : 2;
        for (int k = 0; k < n; ++k) {
            std::vector<int> input(pressure && k ? 128 : length,head+k);
            int handle = model.LaunchResponseTokens(input,cfg);
            Check(handle >= 0, "request rejected");
            handles.push_back(handle);
        }
        for (int k = 0; k < n; ++k) {
            Json::array tokens;
            int cached = -1, missed = -1, emitted = 0;
            std::vector<float> scores;
            std::ofstream raw;
            raw.exceptions(std::ios::badbit | std::ios::failbit);
            raw.open(dir+"/"+std::to_string(results.size())+".fp32",std::ios::binary);
            for (int i = 0; i < cfg.output_token_limit; ++i) {
                int token = model.FetchResponseLogits(handles[k],scores);
                Check(token >= 0 && size_t(token)<scores.size(), "short generation");
                if (!i) Check(model.GetResponseStatistics(handles[k],cached,missed,emitted), "missing usage");
                tokens.emplace_back(token);
                raw.write(reinterpret_cast<char*>(scores.data()),scores.size()*sizeof(float));
            }
            raw.close();
            Check(model.FetchResponseLogits(handles[k],scores)==-1, "extra output");
            results.emplace_back(Json::object{{"token_ids",tokens},{"cached",cached},{"missed",missed}});
        }
        cache->Drain();
        if (!group) {
            std::lock_guard<std::mutex> guard(observationLock);
            firstGroupPlans = plans.size();
        }
    }
    Json::object stats;
    for (auto &item : cache->Stats()) stats[item.first] = double(item.second)-double(before[item.first]);
    std::lock_guard<std::mutex> guard(observationLock);
    return Json::object{{"requests",results},{"stats",stats},{"plans",plans},{"first_group_plans",int(firstGroupPlans)},
        {"warmup_reads",double(before["reload_samples"])}, {"warmup_prefills",double(before["prefill_samples"])},
        {"warmup_choices",double(before["calibrated_choices"])},
        {"remaining_injections",injections.load()},{"unexpected",double(unexpected.load())}};
}

/** 每轮使用未出现的前缀，依次冷访、整池挤出和两次有伴随候选的重访。 */
Json Replay(basellm &model, int round, const std::string &dir) {
    auto cache = model.HostCache();
    cache->Drain();
    cache->Clear();
    auto before = cache->Stats();
    const int base = 1000+round*10;
    std::vector<std::vector<int>> ids;
    for (int i : {0,1,2,3,4,5,6}) {
        int size = i%3 == 0 ? 513 : i%3 == 1 ? 2048 : 768;
        ids.emplace_back(size, base+(i%3 == 0 ? 0 : i));
        ids.back().back() = base+i;
    }
    GenerationConfig cfg;
    cfg.output_token_limit = 1;
    cfg.output_logits = true;
    cfg.do_sample = false;
    cfg.add_special_tokens = false;
    int handles[7]{}, generated[7]{}, terminal[7]{};
    std::vector<std::vector<float>> logits(7);
    std::vector<float> extra;
    reads = writes = unexpected = planned = concurrent = ahead = 0;

    auto begin = Clock::now();
    for (int first : {0,1,4}) {
        int last = first == 0 ? 1 : first+3;
        for (int k = first; k < last; ++k) handles[k] = model.LaunchResponseTokens(ids[k], cfg);
        for (int k = first; k < last; ++k) {
            generated[k] = model.FetchResponseLogits(handles[k], logits[k]);
            terminal[k] = model.FetchResponseLogits(handles[k], extra);
        }
    }
    auto end = Clock::now();
    cache->Drain();

    Check(!unexpected, "wrong transfer path");
    Json::array requests;
    for (int i = 0; i < 7; ++i) {
        Check(handles[i] >= 0 && terminal[i] == -1 && generated[i] >= 0 &&
              size_t(generated[i]) < logits[i].size(), "invalid generation");
        std::string name = std::to_string(round)+"_"+std::to_string(i)+".fp32";
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(dir+"/"+name, std::ios::binary);
        out.write(reinterpret_cast<char*>(logits[i].data()), logits[i].size()*sizeof(float));
        out.close();
        requests.emplace_back(Json::object{{"size",int(ids[i].size())}, {"head",ids[i][0]},
            {"tail",ids[i].back()}, {"token",generated[i]}, {"file",name}});
    }
    Json::object delta;
    for (auto &p : cache->Stats()) delta[p.first] = double(p.second)-double(before[p.first]);
    return Json::object{{"requests",requests}, {"delta",delta}, {"ahead",double(ahead.load())},
            {"concurrent",double(concurrent.load())}, {"planned",double(planned.load())},
            {"reads",double(reads.load())}, {"writes",double(writes.load())},
            {"ms",std::chrono::duration<double,std::milli>(end-begin).count()}};
}
} // namespace

int main(int argc, char **argv) {
    calibrated = argc == 5 && std::string(argv[4]) == "calibrated";
    pressure = calibrated || (argc == 5 && std::string(argv[4]) == "pressure");
    observeRecovery = pressure || (argc == 5 && std::string(argv[4]) == "recovery");
    if (argc != 4 && !observeRecovery) return 2;
    try {
        const std::string mode = argv[1], dir = argv[3];
        const bool enabled = mode != "reference";
        Check(!enabled || mode == "dynamic" || mode == "longest" || mode == "recompute" ||
              mode == "write_back" || mode == "write_through_selective" ||
              (!observeRecovery && (mode == "selective_recompute" || mode == "back_longest" || mode == "back_recompute")) ||
              (observeRecovery && (mode == "retry" || mode == "exhaust")), "mode");
        setenv("WEAVEINFER_PREFIX_CACHE", enabled ? "1" : "0", 1);
        SetThreads(4);
        SetDeviceMap({{"cuda:0",1}});
        SetPageLen(128);
        SetMaxTokens(observeRecovery ? 640 : 2048);
        Check(cudaSetDevice(0) == cudaSuccess, "no GPU");
        auto model = CreateLLMModelFromHF(argv[2], DataType::FLOAT16, -1, true);
        Check(model && model->block_cnt == 28, "wrong model");
        model->SetDataType(DataType::FLOAT16);
        model->SetKVCacheDataType(DataType::FLOAT16);
        model->maxBatch = observeRecovery && enabled ? (pressure ? 3 : 2) : 1;
        model->chunkedPrefillSize = 1024;
        model->eos_token_id = -1;
        model->eos_token_ids.clear();

        hc::Config config;
        config.enabled = enabled;
        config.metrics = true;
        config.ioBackend = "direct";
        if (mode == "longest" || mode == "recompute") config.reloadExperiment = mode;
        if (mode == "write_back" || mode == "write_through_selective") config.writePolicy = mode;
        if (mode == "selective_recompute") {
            config.writePolicy = "write_through_selective";
            config.reloadExperiment = "recompute";
        }
        if (mode == "back_longest" || mode == "back_recompute") {
            config.writePolicy = "write_back";
            config.reloadExperiment = mode.substr(5);
        }
        config.instanceBytes = config.processBytes = enabled ? 2ull << 30 : 0;
        model->ConfigureHierarchicalCache(config);
        model->AutoWarmup();
        Check(GetPageLen() == 128, "wrong page length");
        std::ofstream log;
        log.exceptions(std::ios::badbit | std::ios::failbit);
        log.open(dir+"/stream.json");
        Json::array rounds;
        if (observeRecovery) {
            log << Recover(*model,mode,dir).dump() << std::endl;
        }
        for (int round = 0; !observeRecovery && round < 6; ++round) {
            auto rec = Replay(*model,round,dir);
            rounds.push_back(rec);
            std::cout << round << " ahead=" << rec["ahead"].int_value()
                      << " reused=" << rec["delta"]["reused_tokens"].int_value() << std::endl;
        }
        if (!observeRecovery) log << Json(rounds).dump() << std::endl;
        model->HostCache()->Clear();
        Check(!model->HostCache()->Stats()["used_bytes"], "unreleased cache");
        model.reset();
        Check(cudaDeviceSynchronize() == cudaSuccess, "CUDA failure");
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    return 0;
}
