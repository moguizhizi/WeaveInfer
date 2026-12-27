#pragma once
#include "distributed/process_group.h"
#include "distributed/request_lifecycle.h"

namespace weaveinfer::distributed {

/** 服务或 CLI 提交的固定生成参数，协调器在请求开始前校验。 */
struct GenerationOptions {
    uint32_t maxNewTokens = 32;        ///< 最大输出数，包含命中的 EOS。
    double temperature = 0.0;          ///< 零表示贪心选择。
    uint32_t topK = 0;                 ///< 零表示不截断。
    double topP = 1.0;                 ///< 累计概率阈值。
    uint32_t seed = 0;                 ///< 请求级随机种子。
    std::vector<uint32_t> eosTokenIds; ///< 实际词表中的停止 ID。
};

/** 请求结束且资源归还确认后输出的结果。 */
struct GenerationResult {
    std::vector<uint32_t> tokenIds; ///< 最后一个 Token 不再送入 Decode。
    std::string finishReason;       ///< 服务协议使用的 eos 或 length。
};

/** 取消探针命中时终止后续计算，由调用者区分普通取消与故障。 */
class GenerationCancelled : public std::runtime_error {
public:
    GenerationCancelled() : std::runtime_error("generation cancelled") {}
};

/** C++ 协调器内的单卡常驻模型会话。只持有已确认的进度，模型、页表和分数留在 Worker。 */
class ProcessGeneration {
public:
    /** 使用 Worker 内注册的模型加载器，等待实际容量确认。 */
    ProcessGeneration(ProcessGroup &group, const std::string &directory, const std::string &type, uint32_t chunkSize = 2048);
    /**
     * 执行一次独立生成，按实际位置推进请求。
     * @param prompt 全局词表 ID，初始化时只传输一次。
     * @param options 请求固定参数，暂只允许贪心。
     * @param uuid 服务生成的内部 UUID 十六进制串，独立 CLI 为空时在本地生成。
     * @param trace 仅诊断请求完整分数。
     * @param observer 有效采样结果的同步通知。
     * @param cancelled 每次提交前和处理结果前检查。
     * @return 已确认释放后的输出。取消或异常保留原错误，禁止重试已执行计算。
     */
    GenerationResult Generate(const std::vector<uint32_t> &prompt, const GenerationOptions &options,
                              const std::string &uuid, bool trace,
                              const std::function<void(uint32_t, const std::vector<float>&)> &observer,
                              const std::function<bool()> &cancelled);
    /** 无活动请求时清理可复用前缀。 */
    void Clear();
    /** 显式卸载实例，保留通信组。 */
    void Unload();
    /** 核对最近一次确认的请求占用，无需追加同步状态查询。 */
    void RequireIdle() const;
private:
    ProcessGroup &group;           ///< 借用上层常驻进程组，生命周期长于本对象。
    uint32_t chunkSize;           ///< 每次执行的提示词 Token 数上限，末块按剩余长度缩小。
    std::optional<RequestLifecycle> last; ///< 保留最近一次收尾或隔离记录，已确认完成后才能替换。
    ExecutorReply confirmed;       ///< 最后一次完整确认，不把通信超时视为已释放。
    bool loaded{};                 ///< 只有加载成功且未卸载时才允许提交。
    bool uncertain{};              ///< 在途或通信异常时不得报告空闲。
    /** 发送后保留在途状态，直到成功验证返回值。 */
    void Run(const ExecutorCommand &cmd);
};
}
