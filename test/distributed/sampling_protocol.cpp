#include "distributed/executor_protocol.h"
#include "distributed/process_generation.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>

using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

namespace {
/**
 * 沿公共计划接口构造首次分配及抢占后一轮重新准入。
 * @param resume 为真时先确认一次采样并归还第一代资源，保留已接受的 ID 零。
 * @return 当前代初始化指令，测试不提交给设备。
 */
ExecutorCommand Init(bool resume) {
    RequestLifecycle request({1}, 1, 3);
    const std::vector<uint32_t> prompt{4, 5, 6};
    const SamplingParameters options{0, 3, std::nextafter(0.5, 1.0), UINT32_MAX};
    request.Enqueue();
    request.Admit();
    auto first = PlanGenerationBegin(request, prompt, {}, 6, options);
    if (!resume) return first;

    const auto key = first.key;
    request.AllocationSubmitted(key, 0);
    request.Allocated(key, 0);
    const auto cmd = PlanGenerationStep(request, 3, false);
    request.Execute(key, 0, cmd.phase);
    request.Submitted(cmd);
    if (!request.ForwardCompleted(cmd, 3) || !request.Sampled(key, 1))
        throw std::runtime_error("missing first output");
    request.Preempt(key);
    request.Quiescent(key, 0);
    if (!request.Released(key, 0)) throw std::runtime_error("missing release");
    request.Admit();
    return PlanGenerationBegin(request, prompt, {0}, 6, options);
}

/**
 * 从测试目录读取独立生成的小端帧，拒绝测试工具本身的文件读取失败。
 * @param path 测试私有二进制输入。
 * @return 原始消息体，通信帧头检查另行验证。
 */
std::vector<uint8_t> ReadFrame(const char *path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open input");
    std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (input.bad()) throw std::runtime_error("cannot read input");
    return bytes;
}

/**
 * 经正式编码路径产生有效或预期被拒绝的初始化、普通执行和提前执行指令。
 * @param mode 选定本项输入或唯一故障。
 * @return 已编码消息。请求校验故障由调用方核对拒绝原因。
 */
std::vector<uint8_t> EncodeCase(const std::string &mode) {
    auto cmd = Init(mode == "resume");
    if (mode == "begin" || mode == "resume") return EncodeCommand(cmd);
    if (mode == "negative") cmd.sampling.temperature = -1;
    else if (mode == "nonfinite") cmd.sampling.topP = std::numeric_limits<double>::quiet_NaN();
    else if (mode == "misplaced") cmd.op = ExecutorOp::ClearCache;
    else if (mode == "full" || mode == "oversized") {
        // 三个输入的首代帧含 56 字节前缀、16 字节停止条件头和 28 字节采样段。
        const size_t limit = (kMaxPayload - 56 - 16 - 28) / 4;
        cmd.guard.emplace().eos.resize(limit + (mode == "oversized"));
    } else if (mode == "batch" || mode == "ahead") {
        ExecutorCommand plan{ExecutorOp::ExecuteBatch, cmd.key};
        plan.count = 1;
        plan.phase = Phase::Decode;
        plan.start = 3;
        plan.step = 2;
        plan.sampling = cmd.sampling;
        return EncodePlans({plan}, mode == "ahead");
    } else throw std::runtime_error("unknown protocol check");
    return EncodeCommand(cmd);
}
} // namespace

/**
 * 检查主机消息编解码，不创建 Worker。只将指定校验阶段的异常作为拒绝证据。
 * @param argc 模式和文件路径或用例名，共三个参数。
 * @param argv decode 读取原始消息，encode 构造对应计划。
 * @return 传回原始帧或明确拒绝文本，非零表示检查器无法完成操作。
 */
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    try {
        std::vector<uint8_t> frame;
        const std::string action(argv[1]);
        if (action == "decode") {
            const auto bytes = ReadFrame(argv[2]);
            ExecutorCommand cmd{ExecutorOp::BeginRequest};
            try {
                cmd = DecodeCommand(bytes);
            } catch (const std::runtime_error &error) {
                std::cout << "REJECTED " << error.what() << '\n';
                return 0;
            }
            frame = EncodeCommand(cmd);
        } else if (action == "encode") {
            try {
                frame = EncodeCase(argv[2]);
            } catch (const std::invalid_argument &error) {
                std::cout << "REJECTED " << error.what() << '\n';
                return 0;
            }
        } else return 2;

        constexpr char hex[] = "0123456789abcdef";
        for (auto byte : frame) std::cout << hex[byte >> 4] << hex[byte & 15];
        std::cout << '\n';
        return std::cout ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
