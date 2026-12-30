#ifndef WEAVEINFER_DISTRIBUTED_QWEN3_LAYER_H
#define WEAVEINFER_DISTRIBUTED_QWEN3_LAYER_H

#include "distributed/process_group.h"
#include "distributed/process_allreduce.h"
#include "distributed/qwen3_device_weights.h"
#include <functional>
#include <nccl.h>
#include "hicache_store.h"

namespace weaveinfer {
namespace distributed {

/** 进程 Rank 上的逐层执行器，独占页目录及当前请求的回载引用。 */
class Qwen3LayerExecutor {
public:
    /**
     * 创建单个 worker 的执行器，不取得权重、stream 或通信组所有权。
     * @param weights 已上传的 rank-local FP16 权重，必须比执行器存活更久。
     * @param stream worker 执行 stream；Qwen3分页路径要求cudaStreamPerThread，算子与NCCL共用此流。
     * @param comm 已初始化的 TP 通信组。
     * @param allReduce 与执行器共享 stream 的规约器；须晚于全部请求图释放。
     * @param cudaGraph true 时单 token Decode 使用严格 CUDA Graph；Prefill 保持 Eager。
     * @param prefixCache 是否保留跨请求Prompt前缀；TP 和 EP 复用 FT 完整页，EP 按副本独立查询。
     * @param batchInvariant 固定 SM70 专家 GEMM；加载时验证支持条件，失败不回退。
     * @param cache 本进程的分层缓存配置，执行器不接管启动上下文。
     * @param pages 公共批次执行器核定的每层 K/V 池页数，负数沿用兼容路径配置。
     * @param workspaceLimit 批次路径扣除权重、常驻分数及页池后的本卡临时额度，单位字节。
     *                       旧入口传零，沿用原有的固定工作区限制。
     */
    Qwen3LayerExecutor(const Qwen3DeviceWeights &weights, cudaStream_t stream, ncclComm_t comm,
                       ProcessAllReduce &allReduce, bool cudaGraph = false, bool prefixCache = false,
                       bool batchInvariant = false, const hicache::Runtime *cache = nullptr,
                       int pages = -1, size_t workspaceLimit = 0);
    /** 联合 EP 加载时从本卡工作区上限中一次性扣除 Worker 持有的设备采样空间，单位字节。 */
    void ReserveMoeSampling(size_t bytes);
    /** 返回本 Rank 的分层缓存统计，未开启指标时为空。 */
    std::map<std::string, uint64_t> CacheStats() const;
    ~Qwen3LayerExecutor();
    Qwen3LayerExecutor(const Qwen3LayerExecutor&) = delete;
    Qwen3LayerExecutor &operator=(const Qwen3LayerExecutor&) = delete;

    /**
     * 执行单请求无历史 KV 的 causal prefill，并同步读回输出。
     *
     * FP16 激活与权重，FP32 累加/规约；Attention 和 MLP 分别调用一次生产 Sum。
     * 临时缓冲总上限 256 MiB，每次成功调用后释放；失败后必须终止 worker。
     * 不含 embedding、最终 Norm、lm_head 或采样；独立阶段与 Full 共用全部算子。
     * @param layer 模型层号。
     * @param tokens 序列长度，受位置范围限制。
     * @param hidden 模型隐藏维度。
     * @param positionBegin 连续位置起点，仅影响 RoPE，不表示已有 KV。
     * @param stage Full、Attention 或 Mlp，均包含对应残差。
     * @param input 行主序 FP32 [tokens, hidden]，入口转成 FP16。
     * @return 行主序 FP32 输出；越界、配置不支持或非有限值抛异常，无 CPU fallback。
     */
    std::vector<float> Forward(uint32_t layer, uint32_t tokens, uint32_t hidden,
        uint32_t positionBegin, Qwen3LayerStage stage, const std::vector<float> &input);

    /**
     * 执行本 rank 的 MoE 单层，与其他 rank 共同进行 EP 集合通信。
     * @param layer 已加载模型的层号。
     * @param tokens 本 rank 有效 Token 数；0 表示空闲。
     * @param capacity 本轮各 rank 最大 Token 数，至少 1；固定 NCCL 分块长度。
     * @param positionBegin 本地序列 RoPE 起点；不表示历史 KV。
     * @param stage Full/Attention/Mlp；同阶段在所有 rank 一致。
     * @param input FP32 [tokens,hidden]；转换后在 worker stream 计算。
     * @return 真实 FP16 输出及中间量；同步失败或非法状态抛异常，必须退出 worker。
     */
    QwenMoeLayerResult ForwardMoe(uint32_t layer, uint32_t tokens, uint32_t capacity,
        uint32_t positionBegin, Qwen3LayerStage stage, const std::vector<float> &input);

    /**
     * 执行完整 MoE 联合轮次；所有 rank 必须共同调用，包括空闲 rank。
     * @param step 本 rank 的准入、Decode、结束或空闲操作。
     * @param graph 使用整组固定地址 Graph，动态位置与活动掩码在设备更新。
     * @param scores 非空时移交本卡已就绪的设备 FP32 [vocab]，图输出在采样结束前不可覆盖。
     * @param decodeToken 普通设备续算时借用本卡已确认的 FP32[1]，主机 ID 仅更新缓存历史。
     * @return 兼容路径返回完整分数，设备采样及空闲时返回空，失败后必须终止 Worker。
     */
    std::vector<float> StepMoe(const QwenMoeStep &step, bool graph, std::shared_ptr<const void> *scores = nullptr,
                               const float *decodeToken = nullptr);

    /**
     * 运行完整无 KV prefill，复用单层执行路径和同一 stream，仅读回本 rank 的末 token logits。
     *
     * 输入、隐藏状态和工作区在一次请求内复用；成功后释放，失败必须终止 worker。
     * @param tokenIds 非空 token ID，受位置范围限制，不能超出词表。
     * @param positionBegin 连续位置起点，范围 0..1048576。
     * @param scores 可选，接收无状态前向的设备分数，不持有活动请求的 KV。
     * @return 本 rank 的 [vocabCount] FP32 logits，词表起点由权重 Plan 指定。
     */
    std::vector<float> Prefill(const std::vector<uint32_t> &tokenIds, uint32_t positionBegin,
                              std::shared_ptr<const void> *scores = nullptr);

    /**
     * 普通 TP 只建立请求并恢复前缀，首个模型前向由 ExecutePrefill 提交。
     * @param tokenIds 完整 Prompt，移入当前请求，首次预填充或收尾后解除占用。
     * @param capacity 包含 Prompt 的有效位置数上限。
     * @param positionBegin Prompt 首个 Token 的绝对位置。
     * @param cancelled 回载期间使用的组内取消探针。组内统一传空时不开启取消表决，取消后仍须结束请求。
     * @return 实际复用的前缀长度。至少保留一个待计算位置。
     */
    uint32_t PrepareRequest(std::vector<uint32_t> tokenIds, uint32_t capacity, uint32_t positionBegin,
                            const std::function<bool()> &cancelled);

    /**
     * 执行已初始化请求尚未复用的 Prompt 后缀，成功后才登记可共享的完整页。
     * @param scores 可选，接收本卡 FP32 [vocabCount] 设备输出的持有引用。
     * @param deviceOnly 仅交付设备引用，省略本卡分数回读，必须同时提供 scores。
     * @return 最后位置的本卡 FP32 词表分片，设备模式返回空。未初始化、已取消或重复提交均抛出异常。
     */
    std::vector<float> ExecutePrefill(std::shared_ptr<const void> *scores = nullptr, bool deviceOnly = false);

    /**
     * 兼容旧调用，一次完成请求准备和首个 Prefill。
     * 成功后登记完整Prompt页；至少重算一个token，Decode不改写共享前缀页，失败终止worker。
     * @param tokenIds 非空的合法 ID。
     * @param capacity 不超过本次加载的上下文上限，覆盖 Prompt 和后续 token；同时受页池可用容量限制。
     * @param positionBegin 起点，容量末位置不得超过 1048576。
     * @param cancelled 可选的同步探针，提交期间取消须在 TP 组内达成一致后抛出 Qwen3GenerationCancelled。
     * @return 本 rank 末 token 的 FP32 词表分片。
     */
    std::vector<float> BeginRequest(const std::vector<uint32_t> &tokenIds,
        uint32_t capacity, uint32_t positionBegin, const std::function<bool()> &cancelled = {});

    /**
     * 为已完成预填充的请求追加一个位置。
     * @param tokenId 追加的合法 ID，请求必须有剩余容量。
     * @param scores 可选，接收本卡 FP32 [vocabCount] 设备输出。图回放前必须解除上次引用。
     * @param decodeToken 非空时前向直接读取设备 FP32[1] 结果槽。tokenId 只用于本卡历史登记和边界校验。
     * @return 主机路径返回本卡分数，设备路径仅写入 scores，失败终止 Worker。
     */
    std::vector<float> Decode(uint32_t tokenId, std::shared_ptr<const void> *scores = nullptr,
                              const float *decodeToken = nullptr);

    /** 为本卡常驻批次登记独立的空页表。编号仅在当前模型实例内解释。 */
    void AddContext(uint64_t context);
    /**
     * 追加常驻批次的一行。复用本卡算子与工作区，同步完成后才允许下一行覆盖临时数据。
     * @param context 本次代次持有的页表标识。
     * @param start 本请求已经完成的位置数，须与所有层的页表一致。
     * @param ids 本行连续输入，Decode 时为上次采样的本卡回执。
     * @param token 非空时直接从本卡 FP32[1] 结果槽读取 Decode 输入。
     * @param scores 设备端 FP32[local_vocab] 目标行，中间 Prefill 分块传空。
     * @param observe 仅启动预热时采集工作区尚未释放的显存占用。
     */
    void AppendContext(uint64_t context, uint32_t start, const std::vector<uint32_t> &ids, const float *token,
                       float *scores, const std::function<void()> &observe = nullptr);
    /** 同步前向已结束后解除指定上下文的页引用。 */
    void RemoveContext(uint64_t context);

    /** 同步解除请求页引用，普通 TP 销毁请求图，EP 保留跨请求图和工作区。 */
    void EndRequest();

    /** 准备、导出、提交或解除 KV 占用；调用者必须先验证交接身份，并等待在途访问结束。 */
    std::vector<PDRegion> PDStorage(const PDCommand &command);
    /** 在预先分配的页中生成 KV；层完成通知只携带 key/rank/layer，不承载 KV。 */
    void PDPrefill(const std::vector<uint32_t> &tokens, uint64_t key, const std::string &notifyPath);

    /** 同步清空前缀索引；保留命中计数及活动请求页引用，不破坏正在使用的KV或Graph。 */
    void ClearPrefixCache(int layer = -1);

    /** @return 请求KV、Graph计数/工作区、前缀目录及分页资源统计。 */
    Qwen3RequestInfo RequestInfo() const;

    /** 同步 Worker 在消费分数后、回传成功前检查设备分数释放失败，不执行额外同步。 */
    void CheckScoreRelease() const;

    /** 返回最紧张的分页池计数；不修改缓存、执行GPU操作或扫描前缀目录。 */
    Qwen3KVUsage KVUsage() const;

    /** 同步释放请求KV、前缀索引/页池、Graph私有计划、工作区和cuBLAS handle；必须在权重卸载前调用，失败须终止 worker。 */
    void Clear();

private:
    /**
     * 复用完整模型计算，成功同步并释放临时工作区后才提交缓存有效长度。
     * @param tokenIds 非空的输入 ID，Decode 仅传一个；入口检查词表边界。
     * @param positionBegin 当前输入的 RoPE 起点，缓存模式必须紧接历史位置。
     * @param cached true 时读取并追加各层 FP16 KV；false 不接触活动请求缓存。
     * @param scores 非空时接管设备分数，临时工作区释放后仍可读取。
     * @param deviceOnly 为真时不回读分数。单请求 Prefill 中间块不传 scores，仅追加 KV。
     * @param decodeToken 可选本卡 FP32[1]，仅单步 Decode 使用，执行完成前不得改写。
     * @param context 非零时按常驻批次的本卡上下文访问 KV。
     * @param row 批次借用的分数行，非采样位置为空。
     * @param observe 预热时的显存采样函数，调用结束即解绑。
     * @return 本 rank 的 FP32 词表分片，设备路径为空，出现异常后必须终止 worker。
     */
    std::vector<float> RunTokens(const std::vector<uint32_t> &tokenIds, uint32_t positionBegin, bool cached,
                                 std::shared_ptr<const void> *scores = nullptr, bool deviceOnly = false,
                                 const float *decodeToken = nullptr, uint64_t context = 0, float *row = nullptr,
                                 const std::function<void()> &observe = nullptr);
    /**
     * 使用请求内固定地址重放单 token Decode，成功后才提交 KV 长度。
     * @param tokenId 已验证范围的输入 ID；首次调用先预热同一位置，再捕获和重放。
     * @param scores 非空时借出固定输出地址，最后一个引用释放前禁止覆盖。
     * @param decodeToken 设备采样槽地址，非空时须在图销毁前保持稳定。
     * @return 主机路径返回本卡分数，设备路径只交付引用。捕获、执行或检查失败均终止 worker。
     */
    std::vector<float> DecodeGraph(uint32_t tokenId, std::shared_ptr<const void> *scores, const float *decodeToken);
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace distributed
} // namespace weaveinfer
#endif
