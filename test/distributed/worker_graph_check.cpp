#include "distributed/worker_graph.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

/** 单个主机用例的调用顺序。每次启动只测试一张图，使用整数模拟流标识。 */
struct Trace {
    std::string failure; ///< 要注入失败的调用名称，空串表示全部成功。
    std::string sequence; ///< 已经发生的调用，保留失败步骤和中止标记。

    /** 先记录调用再注入错误，以便确认失败后没有重放。 */
    void Step(const std::string &name) {
        sequence += " " + name;
        if (failure == name) throw std::runtime_error(name);
    }
};

Trace trace;

/** 主机模拟运行时，借用当前进程的调用记录，不调用 CUDA 或分配设备存储。 */
struct Backend {
    using Stream = int;
    void Begin(Stream) { trace.Step("begin"); }
    void Abort(Stream) noexcept { trace.sequence += " abort"; }
    void Instantiate(Stream) { trace.Step("instantiate"); }
    void Launch(Stream) { trace.Step("launch"); }
    void Destroy() { trace.Step("destroy"); }
};

using Graph = weaveinfer::distributed::WorkerGraph<Backend>;

void Check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected graph state");
}

/** 必须在变更后端状态之前拒绝非法操作。 */
template<class F>
void Reject(F operation) {
    auto before = trace.sequence;
    try {
        operation();
    } catch (const std::logic_error &) {
        Check(before == trace.sequence);
        return;
    }
    throw std::runtime_error("invalid graph operation accepted");
}

/** 两次提交依次模拟预热与捕获，正式的公共图管理器负责实际调用顺序。 */
void Capture(Graph &graph) {
    int count = 0;
    graph.Capture(7, [&] { trace.Step(count++ ? "record" : "warmup"); }, [] { trace.Step("sync"); });
    Check(count == 2 && graph.Active());
}

/** 独立检查重建、读写互斥、过期消费者及运行时错误。 */
void Exercise(const std::string &name) {
    Graph graph;
    if (name.rfind("fail_", 0) == 0) {
        trace.failure = name.substr(5);
        try {
            Capture(graph);
            graph.Launch(7);
            graph.Confirm();
            graph.Invalidate();
        } catch (const std::runtime_error &error) {
            Check(error.what() == trace.failure && !graph.Active());
            Reject([&] { graph.RequireWritable(7); });
            Reject([&] { graph.Launch(7); });
            Reject([&] { graph.Invalidate(); });
            Reject([&] { Capture(graph); });
            return;
        }
        throw std::runtime_error("expected backend fault");
    }

    if (name == "empty") {
        graph.Invalidate();
        Reject([&] { graph.Launch(7); });
        Reject([&] { graph.Confirm(); });
        return;
    }
    if (name != "recapture" && name != "foreign" && name != "warm_score" && name != "inflight" &&
        name != "confirm" && name != "readers" && name != "stale" && name != "replay" && name != "rebuild")
        throw std::invalid_argument("unknown graph case");
    auto scores = std::make_shared<int>(19);
    Capture(graph);
    if (name == "recapture") Reject([&] { Capture(graph); });
    else if (name == "foreign") Reject([&] { graph.Launch(8); });
    else if (name == "warm_score") Reject([&] { graph.Borrow(scores); });

    graph.Launch(7);
    if (name == "inflight") {
        Reject([&] { graph.RequireWritable(7); });
        Reject([&] { graph.Launch(7); });
        Reject([&] { graph.Borrow(scores); });
        Reject([&] { graph.Invalidate(); });
    }
    graph.Confirm();
    if (name == "confirm") Reject([&] { graph.Confirm(); });
    if (name == "readers" || name == "stale") {
        auto view = graph.Borrow(scores);
        auto peer = view;
        std::weak_ptr<const void> stale(view);
        view.reset();
        Check(*static_cast<const int *>(peer.get()) == 19);
        Reject([&] { graph.Invalidate(); });
        Reject([&] { graph.Launch(7); });
        peer.reset();
        Reject([&] { graph.Borrow(scores); });
        if (name == "stale") {
            graph.RequireWritable(7);
            *scores = 37;
            graph.Launch(7);
            graph.Confirm();
            auto next = graph.Borrow(scores);
            Check(!stale.lock() && next.get() == scores.get() && *static_cast<const int *>(next.get()) == 37);
        }
    }
    if (name == "replay") {
        graph.Launch(7);
        graph.Confirm();
    }
    graph.Invalidate();
    Check(!graph.Active());
    if (name == "rebuild") {
        Capture(graph);
        graph.Launch(7);
        graph.Confirm();
        graph.Invalidate();
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        Exercise(argv[1]);
        std::cout << "GRAPH " << argv[1] << trace.sequence << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << trace.sequence << " " << error.what() << '\n';
        return 1;
    }
}
