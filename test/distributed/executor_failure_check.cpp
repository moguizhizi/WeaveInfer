#include "distributed/executor_failure.h"
#include "distributed/executor_result.h"

#include <fstream>
#include <iostream>
#include <iterator>

using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

namespace {
/** 检查器自身错误必须非零退出，不能伪装成协议正常拒绝。 */
void Check(bool ok) {
    if (!ok) throw std::logic_error("executor failure evidence mismatch");
}

/** 区分空值和已知为零的资源。对照由 Python 独立编码的报文和本地结果解包路径。 */
void CheckFailure(const ExecutorFailure &failure, const Message &frame, uint32_t code) {
    const auto &detail = failure.detail;
    Check(failure.origin && failure.origin->session == 17 && failure.origin->sequence == 9 &&
          failure.origin->rank == 1 && failure.origin->op == ExecutorOp::ExecuteBatch);
    Check(uint32_t(detail.code) + 1 == code && uint32_t(detail.scope) == (code-1)%5);
    Check(bool(detail.key) == (code != 1) && bool(detail.nativeCode) == (code % 2 == 0) &&
          bool(detail.usage) == (code % 3 == 0));
    if (detail.key) Check(*detail.key == RequestKey{{1}, 2});
    if (detail.nativeCode) Check(*detail.nativeCode == (code == 2 ? INT32_MIN : -int(code)));
    if (detail.usage) Check(detail.usage->pages == (code == 3 ? 0u : 9u) &&
                            detail.usage->slots == 0 && detail.usage->bytes == (code == 3 ? 0u : UINT64_MAX));
    Check(detail.message == (code == 1 ? "" : code == 17 ? std::string(4096-52, 'm') : "diagnostic"));

    auto copy = detail;
    if (code == 17) copy.message.append(100, 'm');
    try {
        sync_worker::Require<Done>(Result<Done>{std::move(copy)});
        Check(false);
    } catch (const ExecutorFailure &local) {
        Check(!local.origin);
        const auto encoded = EncodeExecutorFailure(local.detail, *failure.origin);
        Check(encoded.kind == frame.kind && encoded.session == frame.session && encoded.sequence == frame.sequence &&
              encoded.payload == frame.payload);
    }
}
}

/** 使用实际混合计划校验错误回执，确保只允许原始请求与代次。 */
int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::invalid_argument("expected case and frame");
        std::ifstream source(argv[2], std::ios::binary);
        if (!source) throw std::runtime_error("missing input");
        std::vector<uint8_t> data{std::istreambuf_iterator<char>(source), std::istreambuf_iterator<char>()};
        if (source.bad() || data.size() < 16) throw std::runtime_error("invalid input");
        Message frame{Kind::ExecutorFailure, Get64(data, 0), Get64(data, 8), {data.begin()+16, data.end()}};

        ExecutorCommand a{ExecutorOp::ExecuteBatch, {{2}, 3}};
        a.phase = Phase::Prefill;
        a.count = 3;
        ExecutorCommand b{ExecutorOp::ExecuteBatch, {{1}, 2}};
        b.phase = Phase::Decode;
        b.start = 3;
        b.count = 1;
        b.step = 2;
        const auto plans = EncodePlans({a, b});
        const auto code = uint32_t(std::stoul(argv[1]));
        try {
            ValidateExecution(frame, 17, 9, 1, plans);
        } catch (const ExecutorFailure &failure) {
            Check(code > 0);
            CheckFailure(failure, frame, code);
            std::cout << "PRESERVED " << code << '\n';
            return 0;
        } catch (const std::runtime_error &error) {
            Check(code == 0);
            std::cout << "REJECTED " << error.what() << '\n';
            return 0;
        }
        throw std::runtime_error("accepted failed batch");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
