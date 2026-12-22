// Qwen3-1.7B 正式线程路径。只计发出请求到接收首个 Token 和原始 logits，证据整理放在计时外。
#include "model.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace hc = weaveinfer::hicache;
using Json = json11::Json;
using Transfer = hc::Completion(const std::vector<hc::Copy>&, bool, const std::string&, std::string*);
extern Transfer RealTransfer asm("__real_" TRANSFER_SYMBOL);
extern Transfer TrackTransfer asm("__wrap_" TRANSFER_SYMBOL);
static std::atomic<uint64_t> reads{0}, writes{0}, unexpected{0};

hc::Completion TrackTransfer(const std::vector<hc::Copy> &parts, bool read, const std::string &backend,
                             std::string *selected) {
    std::string path;
    auto ev = RealTransfer(parts, read, backend, &path);
    if (selected) *selected = path;
    if (backend != "direct" || path != "direct") ++unexpected;
    (read ? reads : writes) += parts.size();
    return ev;
}

namespace {
using namespace weaveinfer;
using Clock = std::chrono::steady_clock;
void Check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

/** 每轮先建立 8064 个共享位置，再以无关请求替换整个 GPU 池，最后只替换末页。 */
Json Generate(basellm &model, int round, int index, const std::string &folder) {
    const int prefix = 100+4*round;
    std::vector<int> ids(8192, index == 1 ? prefix+3 : prefix);
    if (index != 1) std::fill(ids.end()-128, ids.end(), prefix + (index ? 2 : 1));
    GenerationConfig cfg;
    cfg.output_token_limit = 1;
    cfg.output_logits = true;
    cfg.do_sample = false;
    cfg.add_special_tokens = false;
    auto cache = model.HostCache();
    cache->Drain();
    auto before = cache->Stats();
    const auto estimate = cache->Estimate();
    const uint64_t loaded = reads.load(), saved = writes.load();
    std::vector<float> logits;

    auto start = Clock::now();
    int handle = model.LaunchResponseTokens(ids, cfg);
    Check(handle >= 0, "request rejected");
    int token = model.FetchResponseLogits(handle, logits);
    auto end = Clock::now();

    int cached = 0, missed = 0, emitted = 0;
    Check(token >= 0 && !logits.empty() && size_t(token) < logits.size(), "missing output");
    Check(model.GetResponseStatistics(handle, cached, missed, emitted) && cached+missed == 8192,
          "cache statistics unavailable");
    std::vector<float> extra;
    Check(model.FetchResponseLogits(handle, extra) == -1, "extra output");
    cache->Drain();
    auto after = cache->Stats();
    Json::object delta;
    for (auto &p : after) delta[p.first] = double(p.second)-double(before[p.first]);
    const auto name = std::to_string(round)+"_"+std::to_string(index)+".fp32";
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(folder+"/"+name, std::ios::binary);
    out.write(reinterpret_cast<char*>(logits.data()), logits.size()*sizeof(float));
    out.close();
    Check(!unexpected, "unexpected transfer backend");
    return Json::object{{"token",token}, {"cached",cached}, {"computed",missed}, {"file",name},
                       {"prefill_tokens_ms",estimate.tokensPerMs}, {"bytes_ms",estimate.bytesPerMs},
                       {"ttft_ms",std::chrono::duration<double,std::milli>(end-start).count()},
                       {"read_segments",double(reads.load()-loaded)}, {"write_segments",double(writes.load()-saved)},
                       {"delta",delta}, {"first_id",ids.front()}, {"tail_id",ids.back()}};
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    try {
        const std::string mode = argv[1], dir = argv[3];
        const bool enabled = mode != "reference";
        Check(!enabled || mode == "longest" || mode == "dynamic" || mode == "recompute", "mode");
        setenv("WEAVEINFER_PREFIX_CACHE", enabled ? "1" : "0", 1);
        Check(cudaSetDevice(0) == cudaSuccess, "no GPU");
        SetThreads(4);
        SetDeviceMap({{"cuda:0",1}});
        SetPageLen(128);
        SetMaxTokens(8192);
        auto model = CreateLLMModelFromHF(argv[2], DataType::FLOAT16, -1, true);
        Check(model && model->block_cnt == 28, "expected 28 layers");
        model->SetDataType(DataType::FLOAT16);
        model->SetKVCacheDataType(DataType::FLOAT16);
        model->maxBatch = 1;
        model->chunkedPrefillSize = 1024;
        model->eos_token_id = -1;
        model->eos_token_ids.clear();
        hc::Config config;
        config.enabled = enabled;
        config.metrics = true;
        config.ioBackend = "direct";
        if (enabled && mode != "dynamic") config.reloadExperiment = mode;
        config.instanceBytes = config.processBytes = enabled ? 4ull << 30 : 0;
        model->ConfigureHierarchicalCache(config);
        model->AutoWarmup();
        Check(GetPageLen() == 128, "wrong page length");

        std::ofstream log;
        log.exceptions(std::ios::badbit | std::ios::failbit);
        log.open(dir+"/requests.jsonl");
        for (int r = 0; r <= 5; ++r) {
            // 每轮的三个输入均不同于其他轮，清空 CPU 副本，保留已标定的搬运与计算速率。
            if (r) model->HostCache()->Clear();
            for (int i = 0; i < 3; ++i) {
                auto record = Generate(*model, r, i, dir);
                auto text = record.dump();
                text.erase(std::remove(text.begin(), text.end(), '\n'), text.end());
                log << text << std::endl;
                if (i == 2) std::cout << mode << " " << r << "/5 TTFT "
                                      << record["ttft_ms"].number_value() << " ms 复用 "
                                      << record["cached"].int_value() << std::endl;
            }
        }
        model->HostCache()->Clear();
        Check(!model->HostCache()->Stats()["used_bytes"], "unreleased slots");
        model.reset();
        Check(cudaDeviceSynchronize() == cudaSuccess, "CUDA failure");
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
