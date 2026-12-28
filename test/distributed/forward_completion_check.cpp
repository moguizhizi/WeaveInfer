#include "distributed/qwen35_cache_state.h"

#include <iostream>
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
 * 核对单段、快照分段和故障后的缓存边界。这里没有设备执行证据。
 * @param name 固定的主机用例名。
 */
void Exercise(const std::string &name) {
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
