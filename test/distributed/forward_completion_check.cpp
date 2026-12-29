#include "distributed/batch_workspace.h"
#include "distributed/qwen35_cache_state.h"

#include <iostream>
#include <vector>
#include <stdexcept>
#include <string>

namespace {
using weaveinfer::distributed::qwen35::CachePosition;
using Progress = weaveinfer::Qwen35CacheProgress;
using Write = Progress::Write;

/** 模拟已经实际提交的两层写入，用正式记录器核对层序。 */
void Submit(CachePosition &p, uint32_t start, uint32_t count) {
    p.Submit(start, count, "FL", [&](Progress &writes) {
        writes.Record(0, Write::KV, count);
        writes.Record(1, Write::Conv, count);
        writes.Record(1, Write::Recurrent, count);
    });
}

/** 检查位置和可用性，拒绝只推进位置或误复用历史前缀。 */
void Check(const CachePosition &p, uint32_t position, bool usable) {
    if (p.Confirmed() != position || p.UsableAt(position) != usable ||
        p.UsableAt(position + 1) || (position && p.UsableAt(position - 1)))
        throw std::runtime_error("unexpected cache boundary");
}

/** 拒绝路径必须观察到真实校验异常。 */
template<class Error, class F>
void Reject(F fn) {
    try {
        fn();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error("accepted invalid cache operation");
}

/**
 * 使用带编号的主机向量模拟独立设备区域，实际调用公共工作区和输出别名的生命周期逻辑。
 * @param name 每次只执行一个独立场景，检查租约归属、写入内容及申请次数。
 */
void Workspace(const std::string &name) {
    using Buffer = std::vector<int>;
    using Pool = weaveinfer::distributed::BatchWorkspace<Buffer>;
    Pool pool(4);
    int creates = 0;
    auto allocate = [&](size_t units) {
        ++creates;
        return std::make_shared<Buffer>(units, creates);
    };
    auto check = [](bool ok) {
        if (!ok) throw std::runtime_error("incorrect workspace ownership or contents");
    };
    if (name == "ws_bounds") {
        check(!pool.Acquire(0, allocate) && !pool.Acquire(5, allocate) && !creates && !pool.Busy());
        return;
    }

    auto a = pool.Acquire(2, allocate);
    check(a && pool.Busy() && *a == Buffer(2, 1));
    a->at(1) = 17;
    if (name == "ws_storage" || name == "ws_invalid_storage") {
        auto b = pool.Acquire(1, allocate);
        const auto copy = a;
        b.reset();
        size_t units = 0, calls = 0;
        const auto &view = pool;
        const bool complete = view.InspectStorage([&](const Buffer &data) {
            ++calls;
            units += data.size();
            return name == "ws_storage";
        });
        check(copy == a && creates == 2 && pool.Busy());
        if (name == "ws_storage") check(complete && calls == 2 && units == 3);
        else check(!complete && calls == 1 && units == 2);
        check(pool.Acquire(1, allocate) && creates == 2);
    } else if (name == "ws_serial") {
        a.reset();
        check(!pool.Busy());
        auto b = pool.Acquire(2, allocate);
        check(b && creates == 1 && b->at(1) == 17);
    } else if (name == "ws_isolated") {
        auto b = pool.Acquire(2, allocate);
        check(b && *b == Buffer(2, 2));
        b->at(1) = 43;
        check(a->at(1) == 17 && !pool.Acquire(1, allocate) && creates == 2);
    } else if (name == "ws_completion" || name == "ws_alias") {
        auto tail = a;
        std::shared_ptr<const void> view(a, a->data());
        a.reset();
        if (name == "ws_completion") view.reset();
        else tail.reset();
        check(!pool.Acquire(4, allocate) && creates == 1);
        if (view) check(static_cast<const int *>(view.get())[1] == 17);
        if (tail) check(tail->at(1) == 17);
        tail.reset();
        view.reset();
        check(!pool.Busy() && pool.Acquire(4, allocate) && creates == 2);
    } else if (name == "ws_old") {
        std::weak_ptr<Buffer> old = a;
        a.reset();
        auto b = pool.Acquire(2, allocate);
        check(b && !old.lock() && b->at(1) == 17 && creates == 1);
    } else if (name == "ws_best") {
        auto b = pool.Acquire(1, allocate);
        a.reset();
        b.reset();
        auto c = pool.Acquire(1, allocate);
        auto d = pool.Acquire(2, allocate);
        check(c && d && *c == Buffer(1, 2) && d->at(1) == 17 && creates == 2);
    } else if (name == "ws_grow") {
        auto b = pool.Acquire(1, allocate);
        b.reset();
        auto c = pool.Acquire(2, allocate);
        check(c && *c == Buffer(2, 3) && a->at(1) == 17 && !pool.Acquire(1, allocate));
    } else if (name == "ws_failure") {
        Reject<std::runtime_error>([&] {
            pool.Acquire(2, [](size_t) { return std::shared_ptr<Buffer>{}; });
        });
        auto b = pool.Acquire(2, allocate);
        check(b && *b == Buffer(2, 2) && a->at(1) == 17);
    } else if (name == "ws_local") {
        Pool other(2);
        auto b = other.Acquire(2, allocate);
        check(b && *b == Buffer(2, 2) && a->at(1) == 17);
        a.reset();
        check(!pool.Busy() && other.Busy());
    } else {
        throw std::invalid_argument("unknown workspace case");
    }
}

/**
 * 核对单段、快照分段和故障后的缓存边界。这里没有设备执行证据。
 * @param name 固定的主机用例名。
 */
void Exercise(const std::string &name) {
    if (name.rfind("ws_", 0) == 0) return Workspace(name);
    CachePosition p;
    if (name == "empty") {
        Reject<std::logic_error>([&] { p.Confirm(0); });
        Reject<std::logic_error>([&] { p.Confirm(2); });
        Check(p, 0, true);
        return;
    }
    p.Restore(8);
    if (name == "incomplete" || name == "submit_error") {
        Reject<std::runtime_error>([&] {
            p.Submit(8, 3, "FL", [&](Progress &writes) {
                writes.Record(0, Write::KV, 3);
                writes.Record(1, Write::Conv, 3);
                if (name == "submit_error") {
                    writes.Record(1, Write::Recurrent, 3);
                    throw std::runtime_error("submission aborted");
                }
            });
        });
        Reject<std::logic_error>([&] { p.Confirm(11); });
        Reject<std::logic_error>([&] { Submit(p, 8, 3); });
        Check(p, 8, false);
        return;
    }
    Submit(p, 8, 3);
    Check(p, 8, false);
    if (p.UsableAt(11)) throw std::runtime_error("published before device completion");

    if (name == "overlap") Reject<std::logic_error>([&] { Submit(p, 8, 3); });
    else if (name == "resume") Reject<std::logic_error>([&] { Submit(p, 11, 1); });
    else if (name == "restore") Reject<std::logic_error>([&] { p.Restore(8); });
    else if (name == "wrong_end") Reject<std::logic_error>([&] { p.Confirm(12); });
    else if (name == "old_end") Reject<std::logic_error>([&] { p.Confirm(8); });
    else if (name == "device_error") return;
    else if (name != "complete" && name != "duplicate" && name != "segments")
        throw std::invalid_argument("unknown forward completion check");

    Check(p, 8, false);
    p.Confirm(11);
    if (name == "duplicate") Reject<std::logic_error>([&] { p.Confirm(11); });
    Check(p, 11, true);
    if (name == "segments") {
        Submit(p, 11, 1);
        Reject<std::logic_error>([&] { p.Confirm(11); });
        Check(p, 11, false);
        p.Confirm(12);
        Check(p, 12, true);
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        Exercise(argv[1]);
        std::cout << "CHECKED " << argv[1] << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << argv[1] << " " << e.what() << '\n';
        return 1;
    }
}
