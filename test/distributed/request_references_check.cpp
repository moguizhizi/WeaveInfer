#include "distributed/executor_batch.h"
#include "distributed/executor_protocol.h"
#include "distributed/process_group.h"
#include "distributed/qwen35_cache_state.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

/** 检查器自身遇到的证据错误不能算作协议预期拒绝。 */
void Check(bool value, const char *reason) {
    if (!value) throw std::logic_error(reason);
}

/** 区分请求仍持有、同 UUID 已换代及未找到。 */
char Presence(RequestPresence state) {
    switch (state) {
        case RequestPresence::Held: return 'H';
        case RequestPresence::Absent: return 'A';
        case RequestPresence::DifferentGeneration: return 'D';
    }
    throw std::logic_error("unknown query state");
}

/**
 * 对独立生成的逐卡消息执行正式解码，合法结果还需逐字节还原原始帧。
 * @param argc 程序、模式、组大小及各卡的完整消息体路径。
 * @param argv 每个路径都对应独立的来源连接。
 */
void Wire(int argc, char **argv) {
    const std::string mode = argv[1];
    const size_t world = std::stoul(argv[2]);
    const RequestKey key{{1}, 7};
    const ExecutorCommand cmd{ExecutorOp::QueryState, key};
    std::vector<Message> messages;
    for (int i = 3; i < argc; ++i) {
        std::ifstream input(argv[i], std::ios::binary);
        Check(input.is_open(), "missing input");
        Message message{Kind::ExecutorReply, 21, 3, {}};
        message.payload.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
        Check(!input.bad(), "failed to read input");
        messages.push_back(std::move(message));
    }
    if (mode == "session") ++messages.back().session;
    if (mode == "sequence") ++messages.back().sequence;
    if (mode == "kind") messages.back().kind = Kind::Pong;
    std::vector<RequestReference> refs;
    try {
        refs = DecodeRequestReferences(key, messages, 21, 3, world);
    } catch (const std::runtime_error &error) {
        std::cout << "REJECTED " << error.what() << '\n';
        return;
    }

    Check(refs.size() == world, "lost rank");
    std::string statuses;
    for (size_t i = 0; i < world; ++i) {
        const auto &ref = refs[i];
        Check(ref.key == key && ref.rank == i, "wrong source");
        statuses += Presence(ref.presence);
        if (ref.presence == RequestPresence::Held) {
            const bool empty = mode == "empty";
            Check(ref.computed == (empty ? 0 : 129) && ref.usage.pages == (empty ? 0 : 2) &&
                  ref.usage.slots == 1 && ref.usage.bytes == 8 + i, "wrong active usage");
            const ExecutorReply reply{32, ref.computed, 0, ref.usage};
            Check(EncodeReply(cmd, reply, i) == messages[i].payload, "wrong active frame");
        } else {
            const auto code = ref.presence == RequestPresence::Absent ? ExecutorCode::REQUEST_NOT_FOUND :
                                                                       ExecutorCode::GENERATION_MISMATCH;
            Check(!ref.computed && !ref.usage.slots && !ref.usage.pages && !ref.usage.bytes &&
                  EncodeQueryError(cmd, code) == messages[i].payload, "wrong query outcome");
        }
    }
    std::cout << "REFERENCES " << statuses << '\n';
}

/** 物理页 0 为共同前缀，页 1、2 为各自可写后缀。只有全部活动引用退出后页 0 才能进入可淘汰列表。 */
void Pages(const std::string &mode) {
    bool accepted = false;
    if (mode == "both")
        accepted = qwen35::SharedPagesMatch({0, 1, 0, 2}, {2, 1, 1, 0}, {3}, {});
    else if (mode == "peer")
        accepted = qwen35::SharedPagesMatch({0, 2}, {1, 0, 1, 0}, {1, 3}, {});
    else if (mode == "cached")
        accepted = qwen35::SharedPagesMatch({}, {0, 0, 0, 0}, {1, 2, 3}, {0});
    else if (mode == "residual")
        accepted = qwen35::SharedPagesMatch({0, 2}, {2, 0, 1, 0}, {1, 3}, {});
    else if (mode == "orphan")
        accepted = qwen35::SharedPagesMatch({}, {0, 1, 0, 0}, {2, 3}, {0});
    else if (mode == "evict_live")
        accepted = qwen35::SharedPagesMatch({0, 2}, {1, 0, 1, 0}, {1, 3}, {0});
    else throw std::invalid_argument("unknown page case");
    Check(accepted == (mode == "both" || mode == "peer" || mode == "cached"), "wrong reference accounting");
    std::cout << "CHECKED " << mode << '\n';
}

/**
 * 检查每卡的独立查询结果，不用组内某一卡的回复替代其余卡。
 * @param group 已启动的真实进程组。
 * @param world 参加的 Worker 数量。
 * @param key 指定请求及代次。
 * @param expected 该时刻各卡预期的引用状态。
 * @param tokens 目标代次已确认的位置，未命中为零。
 */
void Observe(ProcessGroup &group, size_t world, const RequestKey &key, RequestPresence expected, uint32_t tokens) {
    const auto refs = group.QueryRequestReferencesAsync(key).get();
    Check(refs.size() == world, "missing rank evidence");
    for (size_t i = 0; i < world; ++i) {
        const auto &ref = refs.at(i);
        Check(ref.key == key && ref.rank == i && ref.presence == expected && ref.computed == tokens &&
              ref.usage.pages == (tokens + 127) / 128 && ref.usage.slots == uint64_t(expected == RequestPresence::Held),
              "unexpected ownership");
        std::cout << "REF " << i << ' ' << unsigned(key.uuid.front()) << ' ' << key.generation << ' '
                  << Presence(ref.presence) << ' ' << ref.computed << ' ' << ref.usage.pages << '\n';
    }
}

/**
 * 预先发布完整前缀。两个请求追加私有尾页后回收第一条，再检查第二条可继续解码。
 * @param worker 正式 GPU Worker 已有可执行文件。
 * @param directory 稠密模型目录。
 * @param world 使用连续可见设备编号的副本大小。
 */
void Device(const char *worker, const char *directory, size_t world) {
    ProcessGroupOptions options;
    options.workerPath = worker;
    for (size_t rank = 0; rank < world; ++rank) options.devices.push_back(int(rank));
    options.operationTimeoutMs = 300000;
    options.pageSize = 128;
    options.cacheTokens = 2048;
    ProcessGroup group;
    group.Start(options);
    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelDir = directory;
    load.modelType = "qwen3_5";
    load.requestSlots = 2;
    load.prefix = PrefixOptions{128, 0};
    const auto vocab = group.ExecuteModel(load).vocab;
    Check(vocab > 2000, "unexpected vocabulary");

    const RequestKey seed{{3}, 1}, a{{1}, 1}, b{{2}, 1}, probe{{4}, 1};
    auto begin = [&](const RequestKey &key) {
        ExecutorCommand cmd{ExecutorOp::BeginRequest, key};
        cmd.capacity = 132;
        cmd.prompt.resize(key == b ? 130 : 129);
        std::iota(cmd.prompt.begin(), cmd.prompt.end(), 1000u);
        if (key == a) cmd.prompt.back() = 2000;
        cmd.restoreLimit = 128;
        cmd.restorePages = 1;
        const auto reply = group.ExecuteModel(cmd);
        Check(reply.HasUsageFrom(world) && reply.computed == (key == seed ? 0 : 128) &&
              reply.usage.pages == (key == seed ? 0 : 1) && reply.sharedPages == unsigned(key == b),
              "wrong restored prefix");
        if (key == b) Check(reply.sharedWith == std::vector<RequestKey>(world, a), "wrong sharing partner");
    };
    auto end = [&](const RequestKey &key, unsigned shared) {
        ExecutorCommand cmd{ExecutorOp::EndRequest, key};
        cmd.reason = key == b ? FinishReason::LENGTH : FinishReason::CANCELLED;
        const auto reply = group.ExecuteModel(cmd);
        Check(reply.HasUsageFrom(world) && !reply.usage.slots && !reply.usage.pages && reply.sharedPages == shared,
              "wrong detached pages");
    };
    begin(seed);
    ExecutorCommand publish{ExecutorOp::ExecuteBatch, seed};
    publish.count = 128;
    Check(group.ExecuteModel(publish).computed == 128, "seed failed");
    end(seed, 0);
    begin(a);
    begin(b);
    ExecutorCommand first{ExecutorOp::ExecuteBatch, a};
    first.start = 128;
    first.count = 1;
    first.step = 1;
    auto second = first;
    second.key = b;
    second.count = 2;
    const auto replies = group.ExecuteModelBatch({second, first});
    Check(replies.size() == 2 && replies[0].computed == 130 && replies[1].computed == 129 &&
          replies[0].token < vocab && replies[1].token < vocab, "invalid suffix response");
    Observe(group, world, a, RequestPresence::Held, 129);
    Observe(group, world, {a.uuid, 2}, RequestPresence::DifferentGeneration, 0);
    end(a, 1);
    Observe(group, world, a, RequestPresence::Absent, 0);
    Observe(group, world, b, RequestPresence::Held, 130);
    for (size_t i = 0; i < world; ++i) {
        const auto local = group.QueryWorker(i, {ExecutorOp::QueryState});
        Check(local.usage.slots == 1 && local.usage.pages == 2, "incorrect usage after exit");
    }

    second.phase = Phase::Decode;
    second.start = 130;
    second.count = 1;
    second.step = 2;
    second.trace = true;
    const auto next = group.ExecuteModel(second);
    Check(next.computed == 131 && next.logits.size() == vocab &&
          next.token == SampleCpuRow(next.logits, SamplingParameters{}, 0.0), "wrong remaining sample");
    std::cout << "SAMPLE " << replies[0].token << ' ' << next.token << ' ' << vocab << '\n';
    end(b, 0);
    Observe(group, world, b, RequestPresence::Absent, 0);
    begin(probe);
    Observe(group, world, probe, RequestPresence::Held, 128);
    end(probe, 0);
    Check(group.ExecuteModel({ExecutorOp::UnloadModel}).HasUsageFrom(world), "unload failed");
    group.Stop();
    Check(group.State() == ProcessGroupState::Stopped && group.LastError().empty(), "unclean shutdown");
}
} // namespace

/** 分开执行独立帧检查、页池核对及真实设备查询。 */
int main(int argc, char **argv) {
    try {
        Check(argc >= 3, "expected mode and input");
        const std::string mode = argv[1];
        if (mode == "pages") Pages(argv[2]);
        else if (mode == "device" && argc == 5) Device(argv[2], argv[3], std::stoul(argv[4]));
        else Wire(argc, argv);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
