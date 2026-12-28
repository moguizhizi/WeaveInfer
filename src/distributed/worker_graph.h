#pragma once

#include <memory>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * GPU Worker 的单张图及其固定地址使用权。模型持有每个规格的图、权重和固定缓冲区。
 * 同一提交线程先检查可写条件，再准备输入、提交并确认完成。输出可由其他消费者持有。
 * 运行时错误保留原异常并禁止重试。不在异常析构期间等待设备，由故障 Worker 退出回收。
 */
template<class Backend>
class WorkerGraph {
    /** 仅本卡执行线程修改。设备调用未返回时先封锁图，异常退出时不得借用或重新提交。 */
    enum class Phase {
        Empty,     ///< 无图，可以准备新的固定地址和捕获。
        Ready,     ///< 已实例化，最后一次提交已确认，还须检查输出消费者。
        Submitted, ///< 已提交回放，只有确认本次设备访问完成才可回到 Ready。
        Failed     ///< 运行时操作尚未成功返回或结果未知，禁止复用地址。
    };

    using Stream = typename Backend::Stream;
    Backend backend;                 ///< 本卡捕获与可执行句柄，不持有模型张量。
    Phase phase = Phase::Empty;      ///< 按本次实例化和每次提交推进，销毁成功后回到 Empty。
    bool outputReady{};             ///< 回放完成时置位，发出视图、再次提交或销毁时清除，预热不产生可借用结果。
    Stream capturedOn{};            ///< 本实例捕获时的执行流，重建前不允许切换。
    std::weak_ptr<const void> read; ///< 只观察本次输出借用，消费者持有至实际设备读取结束。

public:
    WorkerGraph() = default;
    WorkerGraph(const WorkerGraph &) = delete;
    WorkerGraph &operator=(const WorkerGraph &) = delete;

    /** @return 已完成捕获且未失效。仍有读写时不允许更新输入。 */
    bool Active() const { return phase == Phase::Ready || phase == Phase::Submitted; }

    /** 在写入固定区及推进模型元数据之前调用，拒绝尚未结束的访问及流不一致。 */
    void RequireWritable(Stream stream) const {
        if (phase == Phase::Empty) return;
        if (phase != Phase::Ready || !read.expired() || stream != capturedOn)
            throw std::logic_error("graph buffers unavailable");
    }

    /**
     * 在本卡相同的流上完成预热、捕获和实例化，不推进请求已确认进度。
     * @param stream 本模型的固定提交流。
     * @param enqueue 模型提供的可捕获前向，已准备好输入及全部固定存储。
     * @param finish 确认预热已完成并检查通信状态，失败抛出原始错误。
     */
    template<class Enqueue, class Finish>
    void Capture(Stream stream, Enqueue enqueue, Finish finish) {
        if (phase != Phase::Empty) throw std::logic_error("graph capture requires empty slot");
        phase = Phase::Failed;
        enqueue();
        finish();

        backend.Begin(stream);
        try {
            enqueue();
        } catch (...) {
            backend.Abort(stream);
            throw;
        }
        backend.Instantiate(stream);
        capturedOn = stream;
        phase = Phase::Ready;
    }

    /** 将已选中的图提交一次，提交失败不能改用普通前向重新执行。 */
    void Launch(Stream stream) {
        RequireWritable(stream);
        if (phase != Phase::Ready) throw std::logic_error("missing executable graph");
        phase = Phase::Failed;
        outputReady = false;
        backend.Launch(stream);
        phase = Phase::Submitted;
    }

    /** 只在设备流和相关通信操作均已成功完成后确认本次回放。 */
    void Confirm() {
        if (phase != Phase::Submitted) throw std::logic_error("missing graph submission");
        phase = Phase::Ready;
        outputReady = true;
    }

    /**
     * 为本次已完成的输出创建独立引用组。借用者可复制视图，旧弱引用不能重新取得使用权。
     * @param storage 模型持有的固定输出，实际内容由模型解释。
     * @return 所有消费者解除前禁止下一次写入或释放图。
     */
    std::shared_ptr<const void> Borrow(const std::shared_ptr<const void> &storage) {
        if (phase != Phase::Ready || !outputReady || !read.expired() || !storage)
            throw std::logic_error("graph output unavailable");
        auto owner = std::make_shared<std::shared_ptr<const void>>(storage);
        std::shared_ptr<const void> view(owner, storage.get());
        outputReady = false;
        read = view;
        return view;
    }

    /** 先使图失效，再销毁可执行实例和原图。仅成功返回后才允许释放或更换模型固定地址。 */
    void Invalidate() {
        if (phase == Phase::Empty) return;
        RequireWritable(capturedOn);
        phase = Phase::Failed;
        backend.Destroy();
        outputReady = false;
        capturedOn = {};
        read.reset();
        phase = Phase::Empty;
    }
};

} // namespace weaveinfer::distributed
