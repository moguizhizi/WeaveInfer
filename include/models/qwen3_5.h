//
// Created by huangyuyang on 3/5/26.
//

#ifndef WEAVEINFER_QWEN3_5_H
#define WEAVEINFER_QWEN3_5_H
#include "basellm.h"
#include "qwen3_5_progress.h"
#include "cmath"
#include "utils/persistent_worker_group.h"

#include <array>
#include <atomic>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

namespace weaveinfer {
    /** Qwen3.5 推理模型。根据实际层类型配置前缀恢复边界，按请求保存线性层和卷积状态。 */
    class Qwen3_5Model: public basellm {
    public:
    Qwen3_5Model (); // 构造函数
        virtual ~Qwen3_5Model();

        virtual void InitParams(); // 初始化参数信息

        virtual void OnWeightLoaded(const std::string &weightName, const std::set<std::string> &finishedWeightNames) override;

        virtual void OnWeightsCreated(const std::set<std::string> &allWeightNames) override;

        virtual int GetWeightLoadPriority(
                const std::string &tensorName,
                const std::vector <std::pair <std::string, DataType> > &mappedWeights) const override;

        virtual bool ShouldLoadWeightSeriallyBeforeOthers(
                const std::string &tensorName,
                const std::vector <std::pair <std::string, DataType> > &mappedWeights) const override;

        virtual void OnWeightLoadGroupStarted(const std::set<std::string> &weightNames) override;

        virtual bool IsWeightConsumedAfterLoad(const std::string &weightName) const override;

        virtual void OnWeightLoadGroupFinished() override;

        virtual void OnModelWeightsLoaded() override;

        virtual bool ShouldDelaySpecialWeightCudaMove(const std::string &weightName) const override;
        
        // 推理
        virtual int Forward(
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector <std::pair <Data, Data> > &pastKeyValues,
            const GenerationConfig &generationConfig = GenerationConfig(),
            const LastTokensManager &lastTokens = LastTokensManager(),
            std::vector <float> *logits = nullptr);
            
        virtual std::vector <int> ForwardV2(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr);

        virtual std::vector <int> ForwardGPU(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr) override;

        /** 在本卡流中读取 FP32 ID 和本地 FP16 权重，返回可供第一层使用的完整隐藏状态。 */
        using ProcessEmbedding = std::function<void(const Data &, const Data &, Data &)>;
        /** 进程 TP 中原地合并完整隐藏宽度的 FP16 部分和，参数按设备地址和元素数传递。 */
        using ProcessProjectionSum = std::function<void(void *, size_t)>;
        /** 借用本卡 FP32 词表分片及有效宽度，由公共采样器返回已核对的全局候选 ID。 */
        using ProcessDraftSelection = std::function<uint32_t(const float *, uint32_t)>;

        /**
         * 在稠密进程实例预热前，按配置顺序一次性绑定本卡已加载的注意力投影。
         * @param order 每层一个字符，F 为全注意力，L 为线性注意力。重复绑定或权重不符时抛出异常。
         * @param embedding 由进程执行器提供的本卡词表查表及合并操作，仅检查权重时允许为空。
         * @param sum 仅多卡进程使用的输出规约，借用 Worker 通信组，不依赖线程后端拓扑。
         * @param context 本次部署的单请求上限，零仅用于离线核对层布局。
         * @param select 仅启用预测时绑定，借用 Worker 的汇总区和临时槽，不能用于最终采样。
         */
        void BindProcessLayerPlan(const std::string &order, ProcessEmbedding embedding = nullptr,
                                  ProcessProjectionSum sum = nullptr, ProcessDraftSelection select = nullptr,
                                  uint32_t context = 0);

        /**
         * 获取稠密进程单卡正式前向所用的全注意力池编号，供预热后核对和重建页池。
         * @param layer 当前模型的零基层号。
         * @param key 为真时取 K 池，否则取 V 池。
         * @return 本实例在当前 Worker 内的池编号。尚未预热或层类型不符时抛异常。
         */
        int ProcessKVPoolIndex(int layer, bool key) const;

        /**
         * 查询本层的注意力类型，进程实例直接读取加载计划，线程实例沿用权重判定。
         * @param layer 从零开始的模型层号。
         * @return 线性注意力返回 true，全注意力返回 false。
         */
        bool IsLinearAttentionLayer(int layer) const;

        /** 稠密进程本卡递归矩阵的诊断时机。取值仅用于本地记录，不跨进程传输。 */
        enum class RecurrentEvent : uint32_t {
            Before = 1,       ///< 即将实际转置，尚未更换设备指针。
            Converted = 2,    ///< 设备转置已提交，布局标记已经更新。
            Chunk = 3,        ///< 分块算子已按 [K,V] 更新状态，包括首次单 Token 输入。
            Single = 4,       ///< 普通单步算子已按 [K,V] 更新状态。
            Fused = 5,        ///< 融合单步算子已按 [V,K] 更新状态。
            Unchanged = 6     ///< 可选转置未执行，保留原矩阵供普通单步算子使用。
        };

        /** 一条序列的预测层 KV。由各后端自己的请求对象持有，不能与主模型的分页 KV 混用。 */
        struct MtpKvCache {
            Data key; ///< 预测层 K，按 [本卡头数,有效长度,头维度] 读取。
            Data value; ///< 预测层 V，物理容量始终与 K 一致。
            int tokens = 0; ///< 已写入的预测位置数，链式预测结束后须截掉未经主模型确认的输入。
        };

        /** 稠密进程的预测上下文，按请求代次独占。仅完整重算或新请求从位置零建立。 */
        struct ProcessDraft {
            MtpKvCache kv; ///< 空闲时比主模型少一个位置，最后一个输入尚缺与之配对的输出。
            Data last; ///< 上一次主模型确认位置的归一化隐状态，FP16 [1,1,H]。
        };

        /**
         * 从本卡真实输入和上次主模型隐状态开始，连续预测候选。保留第一个真实输入对应的预测 KV。
         * @param draft 当前请求独占的预测上下文。
         * @param start 主模型已确认的输入长度。
         * @param token Worker 借用的本卡上次采样结果，FP32[1]。
         * @param count 候选数。零表示普通 Decode，仅更新预测 KV。
         * @param select 本轮随机候选回调。省略时沿用本卡加载时绑定的贪心选择。
         * @return 按预测顺序排列的候选 ID。设备或进度异常时抛出，当前代次不得续用。
         */
        std::vector<uint32_t> PredictProcessTokens(ProcessDraft &draft, uint32_t start, const float *token,
                                                   uint32_t count, const ProcessDraftSelection &select = {});

        /**
         * 以主模型实际保留的隐状态和后继 ID 校准预测层，最后一个位置留到下次 Decode。
         * @param draft 当前请求的预测上下文，写入前须已对齐 start。
         * @param start 本段主模型输入起点。
         * @param hidden 本次前向归一化输出 FP16 [1,T,H]，T 可以包含已拒绝的后缀。
         * @param shifted 位置 start+1 起已确认的输入，分块中间段还包含下一块首个真实 ID。
         * @param pending 末位置是否需要等待下一次采样。为真时留存一行隐状态。
         */
        void AlignProcessDraft(ProcessDraft &draft, uint32_t start, Data &hidden,
                               const std::vector<uint32_t> &shifted, bool pending);

        /**
         * 稠密进程验证前向的 FP16 中间张量。每卡执行器按最大验证宽度预留一份，
         * 同一流上逐行、逐层复用。归一化后的隐藏状态和快照必须由各请求独占。
         * 普通前向只在调用期间构造此组局部变量，不借用进程验证工作区。
         */
        struct ProcessVerificationWork {
            Data attenInput; ///< 归一化的隐藏状态，各层和 MLP 依次复用。
            Data merged; ///< 本卡拼接的 Q、门控、K 和 V 投影。
            Data qgate; ///< 非融合全注意力的 Q 和门控，拆分后复用为头优先的验证查询。
            Data gate; ///< 全注意力逐通道门控。
            Data q; ///< 旋转后的本卡查询。
            Data k; ///< 本卡写入页池前的键。
            Data v; ///< 本卡写入页池前的值。
            Data attenOutput; ///< 全注意力的门控输出。
            Data attenLastOutput; ///< 注意力分支的残差投影。
            Data gateupResult; ///< 本卡 Gate 和 Up 合并结果。
            Data swigluResult; ///< 门控后的本卡 MLP 激活。
            Data mlpPart; ///< Down 投影及本卡残差部分和。
            Data gdnMerged; ///< 线性注意力 QKV、Z、B、A 合并结果。
            Data baMerged; ///< 每个 V 头的 B、A 参数。
            Data qkvConvInput; ///< 卷积输入，按位置连续。
            Data qkvConvInputPermuted; ///< 卷积输入，按通道连续。
            Data z; ///< 线性注意力输出门控。
            Data convOutput; ///< 逐通道卷积和激活结果。
            Data convOutputPermuted; ///< 按位置排列的递归输入。
            Data coreAttnOut; ///< FP16 [1,T,H,D] 递归结果，逐位置路径借用各行直接写入。
        };

        /**
         * 稠密进程单个验证行的设备存储。Worker 在前向前独占领取，确认及回退完成、
         * 最后一个使用者解除引用后才能再次领取。按首次使用的位置分配，卸载前地址不变。
         * 本卡按并发槽数限制总量，槽号和写入掩码不参与跨卡协商或前缀复用。
         */
        struct ProcessVerification {
            static constexpr int maxDrafts = 5; ///< 现有序列算子最多处理六行，首行留给上次真实采样结果。
            uint32_t slot{}; ///< 当前模型实例、本卡内从零分配的存储编号，不用作请求或代次标识。
            uint64_t uses{}; ///< 通过本轮完整性检查的次数，仅供核对跨轮复用。
            Data ids; ///< FP32 [1,K+1] 输入，首项取自设备采样槽，容量为加载时核准的最大宽度。
            Data hidden; ///< FP16 [1,K+1,H] 直接承接词嵌入、逐层残差与最终归一化，保留至预测层校准完毕。
            Data projection; ///< FP16 [1,K+1,V] 本卡词表投影，独占到验证结束。转换后的 FP32 分数另归批次持有。
            Data positions; ///< FP32 [1,K+1] 本次主模型的绝对位置，回退后从已确认进度重新生成。
            Data queries; ///< INT32 [0,K+1]，单请求验证的查询区间。
            Data pageSizes; ///< INT32 [0,N]，N 含暂时保留、尚未确认的后缀页。
            Data pages; ///< INT32 [N]，本卡全部全注意力层共用的物理页号。只借用页，实际引用归请求。
            Data tail; ///< INT32 [1]，本次追加后的最后一页有效长度，整页为页长。
            uint32_t recurrentRows{}; ///< 本次逐位置递归成功提交的层与位置对数，领取时清零，融合序列不计入。
            bool hiddenWritten{}; ///< 领取时清除，当前前向提交最终归一化后设置，流完成后才能消费。
            std::vector<std::vector<std::pair<Data, Data>>> states; ///< [层][有效输入长度减一] 的卷积历史与递归矩阵。
            std::vector<std::vector<int>> written; ///< 每次领取清零，仅本次 K 项有效。位 0 为卷积，位 1 为递归。
            std::vector<const void *> addresses; ///< 只记录本次实际借用的地址，按输入、隐状态、投影、绝对位置、分页参数、逐层各对快照顺序核验。
        };

        /** 本卡执行器为单次前向提供的写入记录和可选诊断。模型不持有记录或跨轮保存张量。 */
        struct ProcessTrace {
            Qwen35CacheProgress *progress = nullptr;  ///< 仅借用至本次前向返回，算子提交后记录，线程路径不启用。
            bool recordLayers = true;  ///< 执行器仅在请求层序诊断时打开，避免常规推理逐层拼接字符串。
            std::string visited;  ///< 实际分派的层号和类型，前向开始时清空，成功后由 Worker 读取。
            // 写页前借用 K、V，普通或融合路径为 [H,T,D]，非融合验证为 [1,T,H,D]。回调返回后不得引用。
            std::function<void(int, const Data &, const Data &)> beforeAppend;
            // 线性层完成卷积后借用原始合并投影和活动窗口，末参标记是否实际走融合 Prefill。
            std::function<void(int, const Data &, const Data &, bool)> convHistory;
            // 回调仅在当前层内借用矩阵，物理顺序以数据的转置标记为准，禁止保留指针。
            std::function<void(int, RecurrentEvent, const Data &)> recurrent;
            // 仅显式 Eager 诊断借用本卡激活，层号从零开始，阶段名区分同层各次写入。
            std::function<void(int, const char *, const Data &)> activation;
            // 仅归一化诊断按实际运算顺序借用本卡权重与输入输出，最终归一化使用总层数作为层号。
            std::function<void(int, const char *, const Data &)> normalization;
            // 逐头诊断专用。借用实际投影、旋转后 Q 与门控前后 V，回调不得修改原张量。
            std::function<void(int, const char *, const Data &)> heads;
            Data *hidden = nullptr; ///< 开启预测时借用本请求的 FP16 [1,T,H] 目标，保存归一化后的实际输入隐状态。
            ProcessVerification *verification = nullptr; ///< 只在一次 K+1 行的主模型验证中借用，普通前向为空。
            const void *verificationGraphOwner = nullptr; ///< 仅图预热及捕获借用，输入已在图外就绪，分页计划由图实例负责释放。
            ProcessVerificationWork *work = nullptr; ///< 仅在当前验证前向借用，按流顺序覆盖，不延长至保留回调。
        };

        /**
         * 在进程 Worker 上执行单卡文本前向，返回采样前最后一个位置的设备分数。
         * @param tokens Prefill 的连续输入 ID，普通 Decode 为空，验证时仅传入 K 个候选。
         * @param start 已确认的请求内计算进度。
         * @param layers 借用本卡请求槽的逐层 KV 引用或独占 FP16 卷积历史、递归矩阵，前向期间禁止换槽。
         * @param logits 普通采样输出 FP32 [1,1,V]。验证时须传入验证槽的 FP16 [1,K+1,V] 投影，由执行器转换到批次分数行。V 为本卡词表宽度。
         * @param intermediate 中间分块只更新缓存，允许跳过词表投影。
         * @param trace 本段写入记录及可选的层序和缓存诊断，失败时不得使用其结果。
         * @param deviceToken Decode 使用本卡只读 FP32[1] 结果，Worker 持有至本段设备访问完成。
         */
        void ForwardProcessTokens(const std::vector<uint32_t> &tokens, uint32_t start,
                                  std::vector<std::pair<Data, Data>> &layers, Data &logits, bool intermediate,
                                  ProcessTrace *trace = nullptr, const float *deviceToken = nullptr);

        /** 本次普通 Decode 的一行。仅在本卡回放期间借用，行号不代表请求或槽身份。 */
        struct ProcessDecodeRow {
            uint32_t start; ///< 本请求已确认的位置数，本轮只追加一个位置。
            const float *token; ///< 由 Worker 保留到回放结束的本卡 FP32[1] 采样输入。
            std::vector<std::pair<Data, Data>> *layers; ///< 对应请求槽的整套可写缓存，禁止与其他行共用。
            std::string tracePath; ///< 非空时在本步回放完成后导出本行实际设备输入，仅用于验收。
            bool traceLaunch{}; ///< 仅多卡时序验收记录本轮就绪和提交事件，默认关闭。
            bool unavailable{}; ///< 仅故障验收在本卡模拟图失效，仍走正式的不可用检查。
            ProcessDraft *draft{}; ///< 仅回放期间借用。已有预测历史时在图外推进一个真实位置，填充行无此上下文。
        };

        /**
         * 对整个稠密 Decode 批次回放一次指定规格的进程图，提交后不允许切换到普通前向。
         * @param rows 按指令顺序排列的独立请求，全部为单步解码。
         * @param logits 输出连续 FP32 [1,B,V]，V 为本卡词表分片宽度，第 b 行对应 rows[b]。
         * @param writes 所有行共享的逐层写入证明，只有回放和状态回写完成才记录。
         * @param paddingPage 精确命中时为 -1。需要补齐一行时，传入执行器独占的公共页号。
         */
        void ForwardProcessDecodeGraph(const std::vector<ProcessDecodeRow> &rows, Data &logits,
                                       Qwen35CacheProgress &writes, int paddingPage);

        /**
         * 使用临时前缀捕获本实例的稠密 Decode，仅在本卡 KV 池建好且尚未接受请求时调用。
         * @param rows 捕获行数，包含未来可能补齐的位置。多卡按相同次序捕获，每次重建前先销毁旧图。
         */
        void CaptureProcessGraph(int rows);

        /** 在设备访问确认结束后，先销毁图实例再解除固定地址，必须早于重建页池或卸载。 */
        void ReleaseProcessGraph();

        virtual std::vector <int> ForwardMultimodal(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector <std::pair <Data, Data> > &pastKeyValues,
                const std::map <std::string, std::vector <Data*> > &multimodalInput,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector <std::vector <float>*> *logits = nullptr) override;
        
        // 是否需要生成AttentionMask
        virtual bool NeedAttentionMask(int qlen, int klen);

        virtual void WarmUp(); // 预热

        virtual bool CanUseGPUForward() const override;

        virtual void OnAutoWarmupFinished() override;

        /** 在真实层类型与实际页长确定后校验混合模型的恢复边界。 */
        void ConfigureHierarchicalCache(const hicache::Config &config) override;

        virtual PagedCacheManager* GetPagedKVCacheManager(int layerIndex, bool isKey) const override;
        virtual std::vector<std::pair<int, PagedCacheManager*> > GetPagedKVCacheManagers(int layerIndex, bool isKey) const override;
        virtual bool TryRecordPagedPrefixCacheExtra(ResponseContext *context) override;
        virtual int QueryPagedPrefixCacheExtra(ResponseContext *context, int maxCachedLen) const override;
        virtual bool RestorePagedPrefixCacheExtra(ResponseContext *context, int cachedLen) const override;
        virtual int GetChunkedPrefillSize() override;

        virtual int GetBatchedPrefillTokenLimit() override;

        virtual long long GetAutoWarmupCudaRuntimeReserveBytes(int deviceId, int batch) const override;

        virtual long long GetAutoWarmupCudaServingReserveBytes(int deviceId) const override;

        virtual int GetAutoWarmupLinearAttentionBatchBudgetPercent() const override;

        virtual bool ShouldEnforceAutoWarmupRuntimeBatchLimit() const override;

        virtual void WarmupCudaRuntimeBuffers(int batch) override;

        virtual void WarmupCudaServingHighWaterBuffers() override;

        virtual bool MaterializeCudaServingForFinalKvCalibration() override;

        virtual void ResetCudaServingForKvCacheResize() override;

        virtual void OnResponseContextCreated(ResponseContext *context) override;

        virtual void OnResponseContextRemoved(ResponseContext *context) override;

        virtual bool UseModelSpecificScheduler() const override;

        virtual void RunModelSpecificScheduler() override;

        virtual std::string MakeInput(const std::string &history, int round, const std::string &input); // 根据历史信息和当前输入生成prompt

        virtual std::string MakeHistory(const std::string &history, int round, const std::string &input, const std::string &output); // 根据当前回复更新history

        std::pair<std::vector<float>, std::vector<float>> UpdateRotaryPosEmb(float base, float factor, int seqLen = 0); // 更新位置编码

        static const std::string language_prefix;
        static const std::string visual_prefix;

    private:
        /** 稠密进程实例的一层。本卡权重由模型持有，计划只借用张量对象，直至实例卸载。 */
        struct ProcessLayer {
            std::string prefix;  ///< 归一化后的本层权重前缀，按配置层号构造。
            bool linear;         ///< 由配置确定，预热及各轮前向不再重新推断。
            Data *input;         ///< 全注意力的合并 QKV 或线性注意力的合并 QKVZBA 投影。
            Data *output;        ///< 本层注意力输出投影，不缓存可能迁移的显存地址。
        };
        struct DenseProcessGraph;
        std::map<int, std::shared_ptr<DenseProcessGraph>> processGraphs; ///< 按行数独占固定地址，卸载或重建页池前统一失效。
        uint32_t processContext{}; ///< 进程模型绑定时确定的逻辑长度，不随物理页池扩容而变化。
        std::vector<ProcessLayer> processLayers;  ///< 按层号索引，整体验证通过后发布一次，线程实例保持为空。
        ProcessProjectionSum processProjectionSum; ///< 进程 TP 模型加载时绑定，单卡及线程实例保持为空。
        ProcessDraftSelection processSelectDraft; ///< 随模型绑定并释放，完成本次候选广播后才可发起下一次。
        ProcessEmbedding processEmbedding;  ///< 与层计划一起发布，预热和实际推理共用，模型卸载时释放。

    protected:
        bool IsThreadTensorParallelEnabled() const;

        std::vector <int> ForwardGPUWithHiddenStates(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens,
                std::vector <std::vector <float>*> *logits,
                Data *precomputedHiddenStates, Data *processLogits = nullptr,
                ProcessTrace *trace = nullptr);

        std::vector <int> ForwardV2ThreadTensorParallel(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens,
                std::vector <std::vector <float>*> *logits = nullptr);

        void ForwardSingleGPU(
                int gpuId,
                std::map <int, int> ratios,
                int batch,
                const Data &inputIds,
                const Data &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                bool all1,
                bool isPrefill,
                bool tensorParallel,
                bool firstTensorParallelRank,
                int pagedCacheLayerOffset,
                Data &logits,
                Data *precomputedHiddenStates = nullptr, ProcessTrace *trace = nullptr);

        bool ForwardSingleGPUDecodeGraph(
                int gpuId,
                std::map <int, int> ratios,
                int batch,
                const Data &inputIds,
                const Data &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                bool all1,
                bool isPrefill,
                bool tensorParallel,
                bool firstTensorParallelRank,
                int pagedCacheLayerOffset,
                Data &logits,
                Data *precomputedHiddenStates = nullptr,
                bool scheduledGraph = false, int paddingPage = -1);

        void PrepareMtpCudaServingWarmup();
        void PrepareCudaServingAfterWarmup(bool highWaterOnly = false,
                                           bool allowDuringAutoWarmup = false);
        void PreAllocateLinearSlotPoolsForCudaGraph(
                const std::vector<int> &devices,
                const std::map<int, int> &ratios,
                int slotCapacity);

        Data &GetThreadTensorParallelBias(const std::string &name);

        RoPEType rope_type = RoPEType::BASE;

        float rope_base = 10000.f;

        float rope_factor = 1.f;

        int num_key_value_heads = num_attention_heads;

        float rms_norm_eps = 1e-6;

        bool mergeQKV = false;
        bool mergeSwiglu = false;

        bool initialized_add1 = false;

        int num_k_heads, num_v_heads, head_k_dim, head_v_dim;
        int mtp_num_hidden_layers = 0;
        bool mtpWeightsPrepared = false;
        bool mtpSharedWeightsPrepared = false;
        int mtpWeightsPreparedDevice = -1;
        std::vector <Data*> mtpMoeWeights;
        std::vector <Data*> mtpMoeBiass;
        bool speculativeCollectAllLogits = false;
        bool speculativeCaptureAllHiddenStates = false;
        bool speculativeCacheOnlyForward = false;
        Data speculativeHiddenStates;
        std::vector<unsigned char> speculativeTypicalAccepted;
        bool speculativeCaptureFirstTokenLinearState = false;
        int speculativeLinearStateCaptureSlots = 0;
        std::vector<std::vector<std::pair<Data, Data> > > speculativeLinearStates;
        std::vector<std::vector<int> > speculativeLinearCaptureMask;
        std::vector<std::pair<Data, Data> > speculativeFirstTokenLinearStates;
        std::vector<int> speculativeFirstTokenLinearCaptureMask;
        mutable std::unordered_map<ResponseContext*, MtpKvCache> mtpCaches;
        mutable std::mutex mtpCacheMutex;
        std::atomic<bool> mtpLogPrinted{false};
        std::atomic<bool> mtpSkipLogPrinted{false};
        std::atomic<long long> mtpValidationCount{0};
        std::array<std::atomic<long long>, 8> mtpDraftPositionAttempts{};
        std::array<std::atomic<long long>, 8> mtpDraftPositionAccepts{};

        Data inv_scale_data;

        std::vector <std::vector <Data*> > weights;
        std::vector <std::vector <Data*> > biass;
        bool loadFusedMoePlanned = false;
        bool moeFusedWeightsPrepared = false;
        std::vector <char> moeFusedLayerPlanned;
        std::set <std::string> loadFusedMoeSourceWeights;
        std::set <std::string> consumedFusedMoeSourceWeights;
        std::vector <Data*> moeGate3DWeights;
        std::vector <Data*> moeUp3DWeights;
        std::vector <Data*> moeDown3DWeights;
        std::vector <std::vector <char> > moeGate3DExpertReady;
        std::vector <std::vector <char> > moeUp3DExpertReady;
        std::vector <std::vector <char> > moeDown3DExpertReady;
        std::unordered_map <int, std::vector <std::vector <Data*> > > threadTpMoeWeights;
        std::unordered_map <int, std::vector <std::vector <Data*> > > threadTpMoeBiass;
        std::unordered_map <int, std::vector <std::vector <Data*> > > singleGpuMoeWeights;
        std::unordered_map <int, std::vector <std::vector <Data*> > > singleGpuMoeBiass;
        bool moeWeightsPrepared = false;
        bool gdnMergedWeightsPrepared = false;
        std::vector <int> mrope_sections = {11, 11, 10};
        bool visionPrepared = false;
        int vision_depth = 0;
        int vision_hidden_size = 0;
        int vision_num_heads = 0;
        int vision_head_dim = 0;
        int vision_intermediate_size = 0;
        int vision_patch_size = 16;
        int vision_temporal_patch_size = 2;
        int vision_spatial_merge_size = 2;
        int vision_out_hidden_size = 0;
        int vision_num_position_embeddings = 0;
        int vision_num_grid_per_side = 0;
        int image_token_id = -1;
        int video_token_id = -1;
        int vision_start_token_id = -1;
        int vision_end_token_id = -1;
        std::vector<int> vision_deepstack_visual_indexes;
        std::vector<float> vision_image_mean = {0.5f, 0.5f, 0.5f};
        std::vector<float> vision_image_std = {0.5f, 0.5f, 0.5f};
        Data visionSinData;
        Data visionCosData;

        std::unordered_map <std::string, Data> threadTpEmptyBiases;
        int threadTpPagedCacheBase = -1;
        std::mutex threadTpWeightPrepareLock;
        std::atomic<bool> singleGpuWeightsPrepared{false};
        std::atomic<bool> threadTpWeightsPrepared{false};
        std::atomic<bool> cudaGraphPreCaptureRunning{false};
        bool mtpCudaServingWarmupPrepared = false;
        bool cudaServingHighWaterPrepared = false;
        bool cudaServingPrepared = false;
        std::vector <int> threadTpPreparedDevices;
        std::map <int, int> threadTpPreparedRatios;
        std::vector <std::map <int, std::vector <std::pair <int, int> > > > threadTpAttentionKVHeadSchemes;
        std::vector <std::map <int, std::vector <std::pair <int, int> > > > threadTpLinearKeyHeadSchemes;
        std::vector <std::map <int, std::vector <std::pair <int, int> > > > threadTpLinearValueHeadSchemes;
        std::vector <std::map <int, std::vector <std::pair <int, int> > > > threadTpLinearConvSchemes;
        std::map <int, std::vector <std::pair <int, int> > > threadTpLmHeadScheme;
        std::vector <uint8_t> threadTpLinearAttentionLayers;
        std::unordered_map <int, Data*> mtpDraftLmHeadWeights;
        PersistentWorkerGroup threadTpWorkerGroup;

        void SplitFusedMoeWeightsIfNeeded(const std::string &layerPrefix);
        void PrepareMoeWeights();
        bool TryConsumeFusedMoeSourceWeight(const std::string &weightName);
        void TryFinalizeFusedMoeLayerParts(int layer);
        bool TryBuildFusedMoeWeightsFromLoaded();
        bool TryBuildFusedMoeLayerFromLoaded(int layer);
        bool IsFusedMoeLayerPlanned(int layer) const;
        bool HasPlannedFusedMoeLayers() const;
        bool ArePlannedFusedMoeLayersReady() const;
        bool HasFusedMoeWeights(int layer) const;
        Data *GetFusedMoeWeightForDevice(Data *weight, int device) const;
        void PrepareFusedMoeLayerForDevices(int layer, const std::vector <int> &devices,
                                             std::map <int, int> ratios);
        void PrepareFusedMoeWeightsForDevices(const std::vector <int> &devices,
                                              std::map <int, int> ratios);
        void PrepareGdnWeights();
        void PrepareVision();
        Data BuildFlattenedPositionIds(const std::vector <Data*> &positionIds,
                                      const std::vector <int> &seqLens,
                                      bool all1);
        void MergeMultimodalFeaturesIntoText(const Data &mmTokenTypeIds,
                                             const Data *imageEmbeds,
                                             const Data *videoEmbeds,
                                             Data &hiddenStates);
        void ApplyVisionRotary(Data &input, const Data &posX, const Data &posY);
        void EncodeVisualItems(const std::vector <Data*> &rawInputs,
                               const Data *gridThwData,
                               bool isVideo,
                               Data &features,
                               std::vector<std::vector<int>> &gridThwList);
        void BuildMultimodalPositionData(const Data &inputIds,
                                         const std::vector<std::vector<int>> &imageGridThwList,
                                         const std::vector<std::vector<int>> &videoGridThwList,
                                         Data &mmTokenTypeIds,
                                         Data &mropePositionIds,
                                         Data &mropePositionDelta);
        void ApplyMultimodalRotary(Data &input, const Data &positionIds, float ropeScale);
        void AdjustPositionIdsWithDelta(const Data &positionIds,
                                        const Data &mropePositionDelta,
                                        Data &adjustedPositionIds);
        bool HasMtpWeights() const;
        bool HasMtpMoeWeights() const;
        bool CanUseQwen35MTPBatchForward(int draftsPerStep) const;
        bool RequiresMtpPrefixSnapshot(const ResponseContext *context) const;
        void AddMtpRmsNormOffset();
        void PrepareMtpWeightsForDevice(int device, bool includeSharedWeights = true);
        void RunMtpFeedForward(int device, Data &hiddenStates);
        void PrepareMtpDraftLmHeadWeights(const std::vector<int> &devices);
        Data BuildMtpPositionIds(const Data &positionIds, int row, int delta);
        Data BuildMtpPositionIdsSlice(const Data &positionIds, int begin, int end, int delta);
        int RunMtpGreedyDraft(int device, const std::vector<int> &devices,
                              MtpKvCache &cache,
                              const Data &targetHiddenStates,
                              const std::vector<int> &inputTokens,
                              const Data &positionIds, int sampleRow,
                              Data *sampledHiddenStates = nullptr,
                              bool cacheOnly = false, const float *processToken = nullptr,
                              const ProcessDraftSelection &select = {});
        std::vector<int> RunMtpGreedyDraftBatch(
                              int device,
                              const std::vector<int> &devices,
                              const std::vector<MtpKvCache*> &caches,
                              const std::vector<const Data*> &targetHiddenStates,
                              const std::vector<std::vector<int> > &inputTokens,
                              const std::vector<Data*> &positionIds,
                              const std::vector<int> &sampleRows,
                              std::vector<Data> *sampledHiddenStates = nullptr);
        void Qwen35MTPLoop();
        bool Qwen35MTPForward(
                bool useGPUForward,
                ResponseContext *context,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                std::vector <std::vector <int> > &acceptedTokens,
                std::vector <std::vector <int> > &nextInputTokens,
                std::vector <int> &keptInputLens);
        bool Qwen35MTPBatchForward(
                bool useGPUForward,
                const std::vector <ResponseContext*> &contexts,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const std::vector <Data*> &positionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                std::vector <std::vector <int> > &acceptedTokens,
                std::vector <std::vector <int> > &nextInputTokens,
                std::vector <int> &keptInputLens);
        std::vector <int> ForwardFromHiddenStates(
                int batch,
                const Data &inputIds,
                const std::vector <Data*> &attentionMask,
                const Data &allPositionIds,
                const std::vector <int> &seqLens,
                std::vector <std::pair <Data*, Data*> > &pastKeyValues,
                const std::vector <GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens,
                std::vector <std::vector <float>*> *retLogits,
                Data &hiddenStates,
                bool all1);
    };
}

#endif //WEAVEINFER_QWEN3_5_H
