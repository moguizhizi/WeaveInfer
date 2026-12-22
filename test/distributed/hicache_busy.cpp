// 在同一进程内发起真实 Qwen3 请求和独立的 KV 页卸载。只计算主机时间区间交集。
#include "model.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>

namespace hc = weaveinfer::hicache;
namespace {
using Clock = std::chrono::steady_clock;
using Json = json11::Json;
constexpr size_t Page = 128 * 8 * 128 * 2, Total = 256 * Page, Volume = 16 * Total;

void Check(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

double Ms(Clock::duration t) {
    return std::chrono::duration<double, std::milli>(t).count();
}

/** 对照无背景搬运及三种正式搬运路径，每轮传输相同的有效字节数。 */
void Run(const std::string &folder, const std::string &modelPath, const std::string &policy, size_t count) {
    using namespace weaveinfer;
    const bool busy = policy != "off";
    Check(busy ? (count == 16 || count == 64 || count == 256) : !count, "invalid count");
    Check(!busy || policy == "auto" || policy == "kernel" || policy == "direct", "invalid policy");
    Check(cudaSetDevice(0) == cudaSuccess, "no GPU");
    setenv("WEAVEINFER_PREFIX_CACHE", "0", 1);
    SetThreads(4);
    SetDeviceMap({{"cuda:0",1}});
    SetPageLen(128);
    SetMaxTokens(2048);
    auto model = CreateLLMModelFromHF(modelPath, DataType::FLOAT16, -1, true);
    Check(model && model->block_cnt == 28, "model");
    model->SetDataType(DataType::FLOAT16);
    model->SetKVCacheDataType(DataType::FLOAT16);
    model->maxBatch = 1;
    model->chunkedPrefillSize = 1024;
    model->eos_token_id = -1;
    model->eos_token_ids.clear();
    model->AutoWarmup();

    void *allocation = nullptr;
    Check(cudaMalloc(&allocation, Total) == cudaSuccess, "allocation");
    auto *dev = static_cast<uint8_t *>(allocation);
    std::unique_ptr<uint8_t, decltype(&cudaFree)> memory(dev, &cudaFree);
    auto host = hc::Pinned(Total);
    std::vector<uint8_t> expected(Total);
    std::vector<hc::Copy> parts;
    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < Page; ++j) expected[i * Page + j] = uint8_t(i*29 + j*13);
        parts.push_back({dev + i*Page, host.get() + i*Page, Page, 0});
    }
    Check(cudaMemcpy(dev, expected.data(), Total, cudaMemcpyHostToDevice) == cudaSuccess, "input copy");
    const size_t iterations = busy ? Volume/(count*Page) : 0;
    std::ofstream log;
    log.exceptions(std::ios::badbit | std::ios::failbit);
    log.open(folder+"/samples.jsonl");

    for (int r = 0; r <= 5; ++r) {
        std::vector<int> ids(1024, 100+r);
        GenerationConfig cfg;
        cfg.output_token_limit = 1;
        cfg.output_logits = true;
        cfg.do_sample = false;
        cfg.add_special_tokens = false;
        std::vector<float> logits, extra;
        std::string path = "off";
        std::memset(host.get(), 0xcc, Total);
        std::promise<void> ready, go;
        auto startSignal = go.get_future();
        auto readySignal = ready.get_future();
        Clock::time_point from, until;
        auto copier = std::async(std::launch::async, [&] {
            try {
                Check(cudaSetDevice(0) == cudaSuccess, "copy GPU");
                if (busy) {
                    Check(hc::Transfer(parts, false, policy, &path)(true), "warmup");
                    Check(path == (policy == "auto" ? "direct" : policy), "backend");
                    std::memset(host.get(), 0xcc, count*Page);
                }
            } catch (...) {
                ready.set_exception(std::current_exception());
                return;
            }
            ready.set_value();
            startSignal.get();
            from = Clock::now();
            for (size_t i = 0; i < iterations; ++i)
                Check(hc::Transfer(parts, false, policy)(true), "copy");
            until = Clock::now();
        });
        readySignal.get();
        const auto begin = Clock::now();
        go.set_value();
        int h = model->LaunchResponseTokens(ids, cfg);
        Check(h >= 0, "request rejected");
        int token = model->FetchResponseLogits(h, logits);
        const auto end = Clock::now();
        copier.get();

        Check(token >= 0 && size_t(token) < logits.size(), "invalid logits");
        int cached = 0, computed = 0, emitted = 0;
        Check(model->GetResponseStatistics(h, cached, computed, emitted) && !cached && computed == 1024,
              "unexpected reuse");
        Check(model->FetchResponseLogits(h, extra) == -1, "extra output");
        Check(!std::memcmp(expected.data(), host.get(), count*Page), "invalid page");
        for (size_t j = count*Page; j < Total; ++j) Check(host.get()[j] == 0xcc, "sentinel");
        double overlap = busy ? Ms(std::min(end,until)-std::max(begin,from)) : 0;
        Check(!busy || overlap > 0, "disjoint windows");
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(folder+"/"+std::to_string(r)+".fp32", std::ios::binary);
        out.write(reinterpret_cast<char*>(logits.data()), logits.size()*sizeof(float));
        out.close();
        Json item = Json::object{{"round",r},{"id",ids[0]},{"token",token},{"policy",policy},{"path",path},
                                 {"count",int(count)},{"iterations",int(iterations)},{"bytes",double(iterations*count*Page)},
                                 {"ttft",Ms(end-begin)},{"d2h",busy ? Ms(until-from) : 0.0},{"intersection",overlap}};
        auto text = item.dump();
        text.erase(std::remove(text.begin(), text.end(), '\n'), text.end());
        log << text << std::endl;
    }
    model.reset();
    Check(cudaDeviceSynchronize() == cudaSuccess, "CUDA completion");
}
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    try {
        Run(argv[1], argv[2], argv[3], std::stoul(argv[4]));
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
