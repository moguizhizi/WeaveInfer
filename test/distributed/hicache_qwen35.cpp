// Qwen3.5 单卡 FP16 整模推理。只用正式线程模型生成，通过公开目录与快照接口检查已记录的实际边界。
#include "model.h"
#include "qwen3_5.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using Json = json11::Json;
using namespace weaveinfer;

void Check(bool value, const char *why) {
    if (!value) throw std::runtime_error(why);
}

/** 记录正式生成器选中的 Token 和对应全词表的五个最高分。仅供逐级比较，不改写采样。 */
Json Candidates(const std::vector<float> &scores, int token) {
    Check(scores.size() >= 5 && token >= 0 && size_t(token) < scores.size(), "missing logits");
    std::vector<int> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    for (float v : scores) Check(std::isfinite(v), "nonfinite logits");
    std::partial_sort(ids.begin(), ids.begin()+5, ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    double maximum = scores[ids[0]], sum = 0, correction = 0;
    for (float v : scores) {
        double term = std::exp(double(v)-maximum)-correction;
        double next = sum+term;
        correction = (next-sum)-term;
        sum = next;
    }
    Json::array top;
    for (int i = 0; i < 5; ++i)
        top.emplace_back(Json::object{{"token_id", ids[i]}, {"logit", double(scores[ids[i]])}});
    return Json::object{{"format","native_top5_v1"}, {"vocab_size", int(scores.size())},
                        {"logits_max", maximum}, {"log_sum_exp", std::log(sum)}, {"candidates", top},
                        {"sampled_token", Json::object{{"token_id",token},{"logit",double(scores[token])}}}};
}

/** 以相同的输入和贪心参数运行，每步获取真实 logits，结束后才读取 CPU 副本及快照位置。 */
void Generate(Qwen3_5Model &model, const std::vector<int> &input, int length, const std::string &path) {
    GenerationConfig cfg;
    cfg.output_token_limit = length;
    cfg.output_logits = true;
    cfg.add_special_tokens = false;
    cfg.do_sample = false;
    const int id = model.LaunchResponseTokens(input, cfg);
    Check(id >= 0, "request rejected");
    std::vector<int> generated;
    Json::array steps;
    while (true) {
        std::vector<float> scores;
        int token = model.FetchResponseLogits(id, scores);
        if (token < 0) {
            Check(token == -1 && int(generated.size()) == length, "short or failed generation");
            break;
        }
        Check(int(generated.size()) < length, "too many tokens");
        steps.emplace_back(Json::object{{"token_id",token}, {"top5", Candidates(scores, token)}});
        generated.push_back(token);
    }

    auto cache = model.HostCache();
    cache->Drain();
    Json::object counters;
    for (auto &entry : cache->Stats()) counters[entry.first] = double(entry.second);
    ResponseContext ctx;
    ctx.Init(model.block_cnt, DataType::FLOAT16, DataType::FLOAT16);
    ctx.currentTokens = input;
    ctx.currentTokens.insert(ctx.currentTokens.end(), generated.begin(), generated.end());
    Json::array positions, host;
    const int valid = int(ctx.currentTokens.size())-1;
    for (int end = GetPageLen(); end <= valid; end += GetPageLen()) {
        if (model.QueryPagedPrefixCacheExtra(&ctx, end) == end) positions.emplace_back(end);
        auto key = hicache::Keys(ctx.currentTokens, 0, end, end).back();
        key.snapshot = true;
        if (cache->Lookup(key).slot) host.emplace_back(end);
    }
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << Json(Json::object{{"input",input}, {"token_ids",generated}, {"steps", steps},
                             {"status","PASS"}, {"finish_reason","length"}, {"page_len", GetPageLen()},
                             {"positions",positions}, {"host_positions",host}, {"counters",counters}}).dump();
    out.close();
    std::cout << "生成 " << input.size() << "+" << length << " 快照 " << Json(positions).dump()
              << " CPU " << Json(host).dump() << std::endl;
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    try {
        const std::string mode = argv[1], output = argv[3];
        const bool enabled = mode != "reference";
        Check(!enabled || mode == "prompt" || mode == "all", "unknown configuration");
        setenv("WEAVEINFER_PREFIX_CACHE", enabled ? "1" : "0", 1);
        setenv("WEAVEINFER_QWEN35_ENABLE_MTP", "0", 1);
        setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_MAX_PER_REQUEST", "4", 1);
        setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", "3", 1);
        SetThreads(4);
        SetDeviceMap({{"cuda:0", 1}});
        SetPageLen(128);
        SetMaxTokens(1152);
        Check(cudaSetDevice(0) == cudaSuccess, "cannot select GPU");
        auto model = CreateLLMModelFromHF(argv[2], DataType::FLOAT16, -1, true);
        auto *q = dynamic_cast<Qwen3_5Model*>(model.get());
        Check(q && q->block_cnt > 1, "expected Qwen3.5 mixed model");
        model->SetDataType(DataType::FLOAT16);
        model->SetKVCacheDataType(DataType::FLOAT16);
        model->maxBatch = 1;
        model->chunkedPrefillSize = 256;
        model->eos_token_id = -1;
        model->eos_token_ids.clear();
        hicache::Config config;
        config.enabled = enabled;
        config.metrics = true;
        config.writeScope = enabled ? mode : "prompt";
        config.ioBackend = "direct";
        config.snapshotTokens = enabled ? 256 : 0;
        config.instanceBytes = config.processBytes = enabled ? 2ull << 30 : 0;
        model->ConfigureHierarchicalCache(config);
        model->AutoWarmup();
        Check(GetPageLen() == 128, "unexpected final page size");
        std::cout << "Qwen3.5 层数 " << q->block_cnt << " 页长 " << GetPageLen() << std::endl;

        std::vector<int> a(600), b(897);
        std::iota(a.begin(), a.end(), 1010);
        std::iota(b.begin(), b.end(), 2010);
        Generate(*q, a, 201, output+"/first.json");
        Generate(*q, b, 2, output+"/evict.json");
        Generate(*q, a, 8, output+"/return.json");
        model->HostCache()->Clear();
        Check(!model->HostCache()->Stats()["used_bytes"], "unreleased slots");
        model.reset();
        Check(cudaDeviceSynchronize() == cudaSuccess, "CUDA error after shutdown");
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
