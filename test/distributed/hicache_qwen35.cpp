// Qwen3.5 单卡 FP16 整模推理。只用正式线程模型生成，通过公开目录与快照接口检查已记录的实际边界。
#include "model.h"
#include "qwen3_5.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <stdexcept>

#ifdef TRANSFER_SYMBOL
namespace hc = weaveinfer::hicache;
using Transfer = hc::Completion(const std::vector<hc::Copy>&, bool, const std::string&, std::string*);
extern Transfer RealTransfer asm("__real_" TRANSFER_SYMBOL);
extern Transfer ObserveTransfer asm("__wrap_" TRANSFER_SYMBOL);
static std::mutex traceMutex;
static json11::Json::array paths;
// 正式回载按分量上限分批，同一调用线程在返回前提交这个位置的所有批次。
static thread_local int readingPosition = 0;

/** 只记录正式传输所选路径，保持原始提交和完成回调，排除普通 KV 页。 */
hc::Completion ObserveTransfer(const std::vector<hc::Copy> &copies, bool read, const std::string &choice,
                               std::string *selected) {
    std::string path;
    auto event = RealTransfer(copies, read, choice, &path);
    if (selected) *selected = path;
    if (read || copies.size() == 48) {
        size_t bytes = 0;
        for (const auto &c : copies) bytes += c.bytes;
        std::lock_guard<std::mutex> guard(traceMutex);
        paths.emplace_back(json11::Json::object{{"read",read}, {"choice",choice}, {"path",path},
                                               {"position",readingPosition}, {"parts",int(copies.size())},
                                               {"bytes",double(bytes)}});
    }
    return event;
}
#endif

namespace {
using Json = json11::Json;
using namespace weaveinfer;

/** 读取正式模型的验证计数和诊断上下文恢复出的 MTP 状态。只清理该临时上下文。 */
struct MtpEvidence : Qwen3_5Model {
    static long long Count(const Qwen3_5Model &model) {
        auto counter = &MtpEvidence::mtpValidationCount;
        return (model.*counter).load();
    }

    /** 在模型锁内导出独立恢复的草稿 K/V，按当前逻辑尺寸读取，不包含扩容空间。 */
    static void Export(Qwen3_5Model &model, ResponseContext &ctx, int position,
                       std::ofstream &raw, Json::array &parts) {
        auto lock = &MtpEvidence::mtpCacheMutex;
        auto cache = &MtpEvidence::mtpCaches;
        std::lock_guard<std::mutex> guard(model.*lock);
        auto &states = model.*cache;
        auto &kv = states.at(&ctx);
        if (kv.tokens != position) throw std::runtime_error("wrong MTP position");
        for (int i = 0; i < 2; ++i) {
            auto &data = i ? kv.value : kv.key;
            if (data.dataDevice != DataDevice::CUDA || !data.cudaData || !data.GetBytes() ||
                data.dims.size() < 2 || data.dims[data.dims.size()-2] != position) {
                throw std::runtime_error("invalid MTP dimensions");
            }
            std::vector<char> bytes(data.GetBytes());
            if (cudaMemcpy(bytes.data(), data.cudaData, bytes.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("cannot read MTP tensor");
            raw.write(bytes.data(), bytes.size());
            parts.emplace_back(Json::object{{"layer",-1}, {"part",i}, {"dtype",int(data.dataType)},
                {"dims",data.dims}, {"bytes",int(bytes.size())}});
        }
        states.erase(&ctx);
    }
};

void Check(bool value, const std::string &why) {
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

/**
 * 从线程参考模型的独立页表按逻辑位置提取完整有效前缀，保留 FP16 原始位。
 * @param raw 当前参考前缀的输出流，写入失败由调用者捕获。
 * @param data 单个 K 或 V 缓存，物理布局为 [页,页内位置,头,通道]。
 * @param layer 全注意力层号。
 * @param count 参考前缀的 Token 数。
 * @param value 为真时导出 V，否则导出 K。
 */
void ExportPrefixKV(std::ofstream &raw, const Data &data, int layer, int count, bool value) {
    const auto *pool = data.pagedKVCacheData;
    Check(data.isPagedKVCache && !data.isLinearAttention && data.dataType == DataType::FLOAT16 &&
          data.dims.size() == 3 && data.dims[0] > 0 && data.dims[1] == count && data.dims[2] > 0 &&
          data.pageLen == 128 && data.lastPageLen == (count - 1) % 128 + 1 &&
          data.pageIndex.size() == size_t((count + 127) / 128) && pool && pool->cudaData &&
          pool->dataDevice == DataDevice::CUDA && pool->dataType == DataType::FLOAT16 &&
          pool->dims == std::vector<int>{pool->maxPages, 128, data.dims[0], data.dims[2]} &&
          pool->strides.size() == 4 && pool->strides[3] == 1 && pool->strides[2] == uint64_t(data.dims[2]) &&
          pool->strides[1] == uint64_t(data.dims[0]) * data.dims[2] && pool->strides[0] == 128 * pool->strides[1],
          "invalid thread KV page layout");
    const uint64_t header[] = {uint64_t(layer), uint64_t(count), uint64_t(value),
                               uint64_t(data.dims[0]), uint64_t(data.dims[2])};
    raw.write(reinterpret_cast<const char *>(header), sizeof(header));
    std::vector<uint16_t> rows(pool->strides[0]);
    for (int start = 0; start < count; start += 128) {
        const int page = data.pageIndex.at(start / 128);
        Check(page >= 0 && page < pool->maxPages, "invalid thread KV page");
        const auto *source = static_cast<const uint16_t *>(pool->cudaData) + page * pool->strides[0];
        const auto bytes = std::min(128, count - start) * pool->strides[1] * sizeof(uint16_t);
        Check(cudaMemcpy(rows.data(), source, bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
              "cannot read thread KV prefix");
        raw.write(reinterpret_cast<const char *>(rows.data()), bytes);
    }
}

/**
 * 导出参考模型本层的 FP16 卷积窗口 [通道,4]，布局或设备读取失败时中止。
 * @param raw 当前参考前缀的输出流。
 * @param history 本层独占的卷积窗口。
 * @param layer 线性层号。
 * @param count 完整参考前缀长度。
 */
void ExportWindow(std::ofstream &raw, const Data &history, int layer, int count) {
    Check(history.isLinearAttention && history.dataDevice == DataDevice::CUDA && history.cudaData &&
          history.dataType == DataType::FLOAT16 && history.dims.size() == 3 &&
          history.dims[0] == 1 && history.dims[1] > 0 && history.dims[2] == 4 &&
          history.GetBytes() == uint64_t(history.dims[1]) * 4 * sizeof(uint16_t),
          "unexpected thread convolution history");
    std::vector<char> data(history.GetBytes());
    Check(cudaMemcpy(data.data(), history.cudaData, data.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
          "cannot read thread convolution history");
    const uint64_t header[] = {uint64_t(layer), uint64_t(count), uint64_t(history.dims[1]), 4};
    raw.write(reinterpret_cast<const char *>(header), sizeof(header));
    raw.write(data.data(), data.size());
}

/**
 * 用正式线程模型的单次完整 Prefill 生成逐层状态对照。
 * 每段前缀使用全新上下文，直接读取活动历史，排除前缀复用和进程端分块逻辑。
 * @param model 已完成预热的同版单卡 FP16 模型。
 * @param output 独立目录，prefixes.ids 逐段提供长度和实际 Token，输出按前缀序号归档。
 * @param mode conv_tp1 和 recurrent_tp1 分别导出卷积窗口和递归矩阵，progress_tp1 逐层导出三类状态。
 */
void ExportPrefixState(Qwen3_5Model &model, const std::string &output, const std::string &mode) {
    Check(model.CanUseGPUForward(), "thread GPU forward unavailable");
    const auto vocab = model.weight.weight.at(Qwen3_5Model::language_prefix + "embed_tokens.weight").dims.at(0);
    std::ifstream source(output + "/prefixes.ids");
    int prefixes = 0;
    Check(bool(source >> prefixes) && prefixes > 0, "missing Qwen3.5 prefix reference inputs");
    for (int index = 0; index < prefixes; ++index) {
        int count = 0;
        Check(bool(source >> count) && count >= 2 && count <= 2048, "invalid reference prefix length");
        std::vector<float> tokens(count), positions(count);
        for (float &token : tokens) {
            int id = 0;
            Check(bool(source >> id) && id >= 0 && id < vocab, "invalid reference token");
            token = float(id);
        }
        std::iota(positions.begin(), positions.end(), 0.0f);
        Data ids(DataType::FLOAT32, {1, count}, tokens);
        Data pos(DataType::FLOAT32, {1, count}, positions);
        ResponseContext ctx;
        ctx.Init(model.block_cnt, DataType::FLOAT16, DataType::FLOAT16);
        std::vector<std::pair<Data*, Data*>> caches;
        for (auto &kv : ctx.pastKeyValues) caches.emplace_back(&kv.first, &kv.second);
        GenerationConfig cfg;
        cfg.do_sample = false;
        const auto result = model.ForwardGPU(1, ids, {nullptr}, {&pos}, {count}, caches,
                                             {cfg}, LastTokensManager(1, 64));
        Check(result.size() == 1 && cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess,
              "thread prefix reference forward failed");

        std::ofstream raw;
        raw.exceptions(std::ios::failbit | std::ios::badbit);
        raw.open(output + "/prefix_" + std::to_string(index) + ".bin", std::ios::binary);
        for (int layer = 0; layer < model.block_cnt; ++layer) {
            if (!model.IsLinearAttentionLayer(layer)) {
                if (mode == "progress_tp1") {
                    const auto &kv = ctx.pastKeyValues.at(layer);
                    ExportPrefixKV(raw, kv.first, layer, count, false);
                    ExportPrefixKV(raw, kv.second, layer, count, true);
                }
                continue;
            }
            if (mode != "recurrent_tp1") {
                ExportWindow(raw, ctx.pastKeyValues.at(layer).first, layer, count);
            }
            if (mode != "conv_tp1") {
                const auto &state = ctx.pastKeyValues.at(layer).second;
                const auto &dims = state.dims;
                Check(state.isLinearAttention && !state.isPagedKVCache && !state.isLinearAttentionTransposed &&
                      state.dataDevice == DataDevice::CUDA && state.cudaData && state.dataType == DataType::FLOAT16 &&
                      dims.size() == 4 && dims[0] == 1 && dims[1] > 0 && dims[2] > 0 && dims[3] > 0 &&
                      state.GetBytes() == uint64_t(dims[1]) * dims[2] * dims[3] * sizeof(uint16_t),
                      "unexpected thread recurrent matrix at layer " + std::to_string(layer));
                std::vector<char> data(state.GetBytes());
                Check(cudaMemcpy(data.data(), state.cudaData, data.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "cannot read thread recurrent matrix at layer " + std::to_string(layer));
                const uint64_t header[] = {uint64_t(layer), uint64_t(count), uint64_t(dims[1]),
                                           uint64_t(dims[2]), uint64_t(dims[3]), uint64_t(state.isLinearAttentionTransposed)};
                raw.write(reinterpret_cast<const char *>(header), sizeof(header));
                raw.write(data.data(), data.size());
            }
        }
        raw.close();
    }
    std::string extra;
    Check(!(source >> extra), "trailing reference inputs");
}

/** 以相同的输入和贪心参数运行，每步获取真实 logits，结束后才读取 CPU 副本及快照位置。 */
std::vector<int> Generate(Qwen3_5Model &model, const std::vector<int> &input, int length, const std::string &path,
                          bool statistics = false, bool mtp = false) {
    auto validations = MtpEvidence::Count(model);
    GenerationConfig cfg;
    cfg.output_token_limit = length;
    // 正式 MTP 入口不支持输出 logits，使用 Token 接口，缺少候选时严格保留分歧。
    cfg.output_logits = !mtp;
    cfg.add_special_tokens = false;
    cfg.do_sample = false;
    const int id = model.LaunchResponseTokens(input, cfg);
    Check(id >= 0, "request rejected");
    std::vector<int> generated;
    Json::array steps;
    int cached = -1, missed = -1, emitted = 0;
    while (true) {
        std::vector<float> scores;
        int token = mtp ? model.FetchResponseTokens(id) : model.FetchResponseLogits(id, scores);
        if (token < 0) {
            Check(token == -1 && int(generated.size()) == length, "short or failed generation");
            break;
        }
        Check(int(generated.size()) < length, "too many tokens");
        if (statistics && generated.empty()) {
            Check(model.GetResponseStatistics(id, cached, missed, emitted), "missing response statistics");
            Check(cached + missed == int(input.size()), "invalid response statistics");
        }
        if (!mtp) steps.emplace_back(Json::object{{"token_id",token}, {"top5", Candidates(scores, token)}});
        generated.push_back(token);
    }

    auto cache = model.HostCache();
    cache->Drain();
    Json::object counters;
    for (auto &entry : cache->Stats()) counters[entry.first] = double(entry.second);
    ResponseContext ctx;
    ctx.Init(model.block_cnt, DataType::FLOAT16, DataType::FLOAT16);
    if (mtp) ctx.generationConfig = cfg;
    ctx.currentTokens = input;
    ctx.currentTokens.insert(ctx.currentTokens.end(), generated.begin(), generated.end());
    Json::array positions, host;
    const int valid = int(ctx.currentTokens.size())-1;
    for (int end = GetPageLen(); end <= valid; end += GetPageLen()) {
        if (model.QueryPagedPrefixCacheExtra(&ctx, end) == end) {
            positions.emplace_back(end);
            if (mtp) {
                ctx.currentTokens[end] ^= 1;
                Check(model.QueryPagedPrefixCacheExtra(&ctx, end) < end, "MTP GPU accepted wrong successor");
                ctx.currentTokens[end] ^= 1;
            }
        }
        auto key = hicache::Keys(ctx.currentTokens, 0, end, end).back();
        key.snapshot = true;
        if (mtp) key.hash ^= 0x9e3779b97f4a7c15ULL + uint32_t(ctx.currentTokens[end]);
        if (cache->Lookup(key).slot) host.emplace_back(end);
    }
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << Json(Json::object{{"input",input}, {"token_ids",generated}, {"steps", steps},
                             {"status","PASS"}, {"finish_reason","length"}, {"page_len", GetPageLen()},
                             {"positions",positions}, {"host_positions",host}, {"counters",counters},
                             {"validations",double(MtpEvidence::Count(model)-validations)},
                             {"cached",cached}, {"missed",missed}}).dump();
    out.close();
    std::cout << "生成 " << input.size() << "+" << length << " 快照 " << Json(positions).dump()
              << " CPU " << Json(host).dump() << std::endl;
    return ctx.currentTokens;
}

#ifdef TRANSFER_SYMBOL
/** 从实际前缀查询可用的 CPU 状态。淘汰后同时要求可用于恢复的张量布局。 */
Json::array Available(Qwen3_5Model &model, const std::vector<int> &tokens, bool retired) {
    auto cache = model.HostCache();
    cache->Drain();
    Json::array positions;
    for (int end : {256,512,768}) {
        auto key = hicache::Keys(tokens, 0, end, end).back();
        key.snapshot = true;
        auto hit = cache->Lookup(key);
        if (hit.slot) {
            Check(!retired || hit.layout, "missing retired tensor layout");
            positions.emplace_back(end);
        }
    }
    return positions;
}

/** 用公开恢复入口读取实际线性层状态。独立请求触发复用，快照淘汰后再次取回并逐字节检查。 */
void VerifyStates(Qwen3_5Model &model, const std::vector<int> &tokens, const std::vector<int> &b,
                  const std::string &output, bool prompt) {
    std::map<int, std::vector<uint8_t>> saved;
    std::map<int, std::string> layouts;
    Json::array checks;
    size_t total = 0, failures = 0;
    double absSum = 0;
    int maxAbs = 0;
    const auto cache = model.HostCache();
    auto restore = [&](int end, bool retired) {
        ResponseContext ctx;
        ctx.Init(model.block_cnt, DataType::FLOAT16, DataType::FLOAT16);
        ctx.currentTokens = ctx.allTokens = tokens;
        ctx.inputTokens = 600;
        ctx.cacheRequest = cache->Begin();
        readingPosition = retired ? end : 0;
        Check(model.RestorePagedPrefixCacheExtra(&ctx, end), "missing state");
        readingPosition = 0;
        int components = 0;
        for (int layer = 0; layer < model.block_cnt; ++layer) {
            auto &kv = ctx.pastKeyValues[layer];
            if (!kv.first.isLinearAttention && !kv.second.isLinearAttention) continue;
            for (int i = 0; i < 2; ++i) {
                auto &data = i ? kv.second : kv.first;
                Check(data.isLinearAttention && data.dataDevice == DataDevice::CUDA &&
                      data.cudaData && data.GetBytes(), "invalid state");
                int key = end*100 + layer*2 + i;
                auto layout = Json(Json::array{data.dims,int(data.dataType),data.isLinearAttentionTransposed}).dump();
                std::vector<uint8_t> raw(data.GetBytes());
                Check(cudaMemcpy(raw.data(), data.cudaData, raw.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "copy state failed");
                ++components;
                if (!retired) {
                    layouts[key] = layout;
                    saved.emplace(key, std::move(raw));
                    continue;
                }

                const auto &previous = saved.at(key);
                Check(layouts.at(key) == layout && previous.size() == raw.size(), "layout changed");
                size_t before = failures;
                for (size_t j = 0; j < raw.size(); ++j) {
                    int diff = std::abs(int(raw[j])-int(previous[j]));
                    maxAbs = std::max(maxAbs, diff);
                    failures += diff != 0;
                    absSum += diff;
                }
                total += raw.size();
                checks.emplace_back(Json::object{{"position",end}, {"layer",layer}, {"part",i},
                        {"dims",data.dims}, {"dtype",int(data.dataType)}, {"bytes",double(raw.size())},
                        {"mismatches",double(failures-before)}});
            }
        }
        Check(components == 48, "expected 24 linear attention layers");
    };

    for (int end : {256,512,768}) restore(end, false);
    auto reused = Available(model, tokens, false);
    Generate(model, b, 2, output+"/evict.json");
    auto retired = Available(model, tokens, true);
    for (int end : {256,512,768}) {
        if (!prompt || end <= 600) restore(end, true);
    }
    cache->Drain();
    Check(total && !cache->Stats()["active_requests"], "incomplete state comparison");
    std::lock_guard<std::mutex> guard(traceMutex);
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(output+"/states.json");
    out << Json(Json::object{{"after_reuse",reused}, {"after_eviction",retired}, {"transfers",paths},
             {"components",checks}, {"verified_bytes",double(total)}, {"failed_elements",double(failures)},
             {"max_abs_error",maxAbs}, {"mean_abs_error",absSum/total}}).dump();
    out.close();
    Check(!failures, "changed state bytes");
}
#endif

/** 导出独立请求保留在 GPU 上的线性状态，按层、卷积历史、递归状态顺序拼接，另存布局。 */
void ExportStates(Qwen3_5Model &model, const std::vector<int> &tokens, const std::string &output, bool mtp) {
    ResponseContext ctx;
    ctx.Init(model.block_cnt, DataType::FLOAT16, DataType::FLOAT16);
    ctx.currentTokens = ctx.allTokens = tokens;
    ctx.generationConfig.output_logits = !mtp;
    ctx.generationConfig.do_sample = false;
    // 不持有 CPU 恢复请求，避免 CPU 副本掩盖 GPU 记录缺失。
    for (int end = 256; end < int(tokens.size()); end += 256) {
        Check(model.RestorePagedPrefixCacheExtra(&ctx, end), "GPU state missing");
        std::string file = output+"/state_"+std::to_string(end);
        std::ofstream raw, metadata;
        raw.exceptions(std::ios::failbit | std::ios::badbit);
        metadata.exceptions(std::ios::failbit | std::ios::badbit);
        raw.open(file+".bin", std::ios::binary);
        Json::array parts;
        for (int layer = 0; layer < model.block_cnt; ++layer) {
            auto &kv = ctx.pastKeyValues[layer];
            if (!kv.first.isLinearAttention && !kv.second.isLinearAttention) continue;
            for (int i = 0; i < 2; ++i) {
                auto &data = i ? kv.second : kv.first;
                Check(data.isLinearAttention && data.dataDevice == DataDevice::CUDA &&
                      data.cudaData && data.GetBytes(), "invalid linear tensor");
                std::vector<char> bytes(data.GetBytes());
                Check(cudaMemcpy(bytes.data(), data.cudaData, bytes.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "failed to read linear tensor");
                raw.write(bytes.data(), bytes.size());
                parts.emplace_back(Json::object{{"layer",layer}, {"part",i}, {"dtype",int(data.dataType)},
                    {"dims",data.dims}, {"transposed",data.isLinearAttentionTransposed}, {"bytes",int(bytes.size())}});
            }
        }
        Check(parts.size() == 48, "invalid linear layer count");
        if (mtp) MtpEvidence::Export(model, ctx, end, raw, parts);
        raw.close();
        metadata.open(file+".json");
        metadata << Json(parts).dump();
        metadata.close();
    }
}
} // namespace

int main(int argc, char **argv) {
    const bool convReference = argc == 5 && std::string(argv[1]) == "reference" &&
                               std::string(argv[4]) == "conv_tp1";
    const bool recurrentReference = argc == 5 && std::string(argv[1]) == "reference" &&
                                    std::string(argv[4]) == "recurrent_tp1";
    const bool progressReference = argc == 5 && std::string(argv[1]) == "reference" &&
                                   std::string(argv[4]) == "progress_tp1";
    const bool processReference = argc == 5 && std::string(argv[1]) == "reference" &&
                                  (convReference || recurrentReference || progressReference ||
                                   std::string(argv[4]) == "process_tp1");
    const bool mtpBoundary = argc == 8 && std::string(argv[4]) == "mtp_boundary";
    const bool boundary = mtpBoundary || (argc == 8 && std::string(argv[4]) == "boundary");
    const bool repeated = argc == 5 && std::string(argv[4]) == "mtp_repeat";
    const bool mtp = repeated || mtpBoundary || (argc == 5 && std::string(argv[4]) == "mtp");
    if (argc != 4 && argc != 6 && !boundary && !mtp && !processReference) return 2;
    try {
        const std::string mode = argv[1], output = argv[3];
        const bool enabled = mode != "reference";
        Check(!enabled || mode == "prompt" || mode == "all", "unknown configuration");
        setenv("WEAVEINFER_PREFIX_CACHE", enabled ? "1" : "0", 1);
        setenv("WEAVEINFER_QWEN35_ENABLE_MTP", mtp ? "1" : "0", 1);
        setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_MAX_PER_REQUEST", "4", 1);
        setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", "3", 1);
        SetThreads(4);
        SetDeviceMap({{"cuda:0", 1}});
        SetPageLen(128);
        SetMaxTokens(processReference ? 2048 : 1152);
        if (processReference) {
            Check(!GetWeaveInferEnv().cudaGraph && !GetWeaveInferEnv().skipWarmup, "requires Eager warmup");
            SetCudaEmbedding(true);
        }
        Check(cudaSetDevice(0) == cudaSuccess, "cannot select GPU");
        auto model = CreateLLMModelFromHF(argv[2], DataType::FLOAT16, -1, true);
        auto *q = dynamic_cast<Qwen3_5Model*>(model.get());
        Check(q && q->block_cnt > 1, "expected Qwen3.5 mixed model");
        model->SetDataType(DataType::FLOAT16);
        model->SetKVCacheDataType(DataType::FLOAT16);
        model->maxBatch = 1;
        model->chunkedPrefillSize = processReference ? 2048 : boundary ? std::stoi(argv[6]) : 256;
        model->eos_token_id = -1;
        model->eos_token_ids.clear();
        hicache::Config config;
        config.enabled = enabled;
        config.metrics = true;
        config.writeScope = enabled ? mode : "prompt";
        config.ioBackend = argc == 6 ? argv[5] : "direct";
        if (argc == 6) config.writePolicy = argv[4];
        config.snapshotTokens = enabled ? 256 : 0;
        config.instanceBytes = config.processBytes = enabled ? 2ull << 30 : 0;
        model->ConfigureHierarchicalCache(config);
        model->AutoWarmup();
        Check(GetPageLen() == 128, "unexpected final page size");
        std::cout << "Qwen3.5 层数 " << q->block_cnt << " 页长 " << GetPageLen() << std::endl;

        if (convReference || recurrentReference || progressReference) {
            ExportPrefixState(*q, output, argv[4]);
            return 0;
        }

        std::vector<int> a(600), b(897);
        std::iota(a.begin(), a.end(), 1010);
        std::iota(b.begin(), b.end(), 2010);
        if (processReference) {
            // 输入由正式聊天模板生成。三个请求分别执行，绝不复用其他版本的采样证据。
            for (const auto *name : {"short_a", "long_b", "short_a_again"}) {
                std::string path = output + "/" + name;
                std::ifstream source(path + ".ids");
                Check(bool(source), "reference input unavailable");
                std::vector<int> ids;
                int token;
                while (source >> token) {
                    Check(token >= 0 && ids.size() < 2033, "invalid reference input");
                    ids.push_back(token);
                }
                Check(source.eof() && !ids.empty(), "bad reference token file");
                Generate(*q, ids, 16, path + ".json");
            }
        } else if (boundary) {
            int stop = std::stoi(argv[5]);
            Check(stop >= 255 && stop <= 800, "invalid stop position");
            if (std::string(argv[7]) == "resume") {
                Generate(*q, std::vector<int>(a.begin(), a.begin()+257), 1, output+"/seed.json", true, mtp);
            }
            a.resize(std::min(600, stop));
            auto tokens = Generate(*q, a, stop-int(a.size())+1, output+"/first.json", true, mtp);
            if (enabled) ExportStates(*q, tokens, output, mtp);
        } else if (mtp) {
            auto original = Generate(*q, a, 201, output+"/first.json", true, true);
            Generate(*q, b, 2, output+"/evict.json", true, true);
            if (enabled) {
                ResponseContext probe;
                probe.Init(q->block_cnt, DataType::FLOAT16, DataType::FLOAT16);
                probe.generationConfig.do_sample = false;
                probe.generationConfig.output_logits = false;
                probe.currentTokens = original;
                Check(q->QueryPagedPrefixCacheExtra(&probe,512) < 512, "expected evicted GPU state");
                probe.cacheRequest = q->HostCache()->Begin();
                Check(q->QueryPagedPrefixCacheExtra(&probe,512) == 512, "expected MTP host state");
                probe.currentTokens[512] ^= 1;
                Check(q->QueryPagedPrefixCacheExtra(&probe,512) == 256, "wrong MTP host predecessor");
            }
            Generate(*q, a, 8, output+"/return.json", true, true);
            if (repeated) {
                // 使用不同的长输入挤出 A，每次保留估时历史，避免 B 自行命中。
                for (int i = 1; i <= 5; ++i) {
                    std::iota(b.begin(), b.end(), 2010+1000*i);
                    const std::string suffix = std::to_string(i)+".json";
                    Generate(*q, b, 2, output+"/evict"+suffix, true, true);
                    Generate(*q, a, 8, output+"/return"+suffix, true, true);
                }
            }
        } else if (argc == 6 && enabled) {
#ifdef TRANSFER_SYMBOL
            auto first = Generate(*q, a, 201, output+"/first.json");
            VerifyStates(*q, first, b, output, mode == "prompt");
#else
            throw std::runtime_error("transfer observer required");
#endif
        } else {
            Generate(*q, a, 201, output+"/first.json");
            Generate(*q, b, 2, output+"/evict.json");
            if (argc == 4) Generate(*q, a, 8, output+"/return.json");
        }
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
