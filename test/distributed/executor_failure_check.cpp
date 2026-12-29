#include "distributed/executor_failure.h"
#include "distributed/executor_batch.h"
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

/**
 * 让正式预检在混合批次尾行拒绝错误计划，再经正式协议还原原始请求键。
 * @param a 正常的首行 Prefill，先于错误行通过本卡检查。
 * @param b 原始 Decode 指令，校验失败时其代次不能被活动表中较新代次替换。
 * @param code 本例检查的公共错误编号。
 */
void CheckPreflight(const ExecutorCommand &a, const ExecutorCommand &b, uint32_t code) {
    using namespace sync_worker;
    const RequestKey newer{b.key.uuid, b.key.generation + 1};
    if (code == 6) {
        Check(BeginConflict(b.key, b.key) == ExecutorCode::REQUEST_EXISTS);
        Check(BeginConflict(newer, b.key) == ExecutorCode::GENERATION_MISMATCH);
        Check(BeginConflict(a.key, b.key) == ExecutorCode::BUSY);
        return;
    }
    if (code != 7 && code != 8 && code != 12) return;

    ActiveRequests active;
    const BeginInfo head{a.key, 1, 0, {0, 1, 0}, false, "test"};
    active.emplace(a.key.uuid, ActiveRequest{head, 0, std::nullopt, 0, 0});
    if (code != 7) {
        const BeginInfo tail{code == 8 ? newer : b.key, 2, 0, {1, 1, 0}, false, "test"};
        active.emplace(b.key.uuid, ActiveRequest{tail, b.start + 1, 7, 1, 1});
    }
    float slots[]{3, 7};
    SampleBindings previous{slots, 2, 1};
    previous.slots[0] = 1;
    try {
        (void)PrepareBatch({a, b}, active, slots, 2, 0, &previous);
        Check(false);
    } catch (const ExecutorFailure &error) {
        Check(previous.count == 1 && previous.slots.front() == 1 && !active.at(a.key.uuid).computed);
        if (code != 7) Check(active.at(b.key.uuid).computed == b.start + 1);
        const auto frame = EncodeExecutorFailure(error.detail, {17, 9, 1, ExecutorOp::ExecuteBatch});
        try {
            ValidateExecution(frame, 17, 9, 1, EncodePlans({a, b}));
            Check(false);
        } catch (const ExecutorFailure &decoded) {
            const auto &detail = decoded.detail;
            Check(uint32_t(detail.code) + 1 == code && detail.scope == ErrorScope::Request);
            Check(detail.key && *detail.key == b.key && !detail.usage && !detail.nativeCode);
        }
    }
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
        CheckPreflight(a, b, code);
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
