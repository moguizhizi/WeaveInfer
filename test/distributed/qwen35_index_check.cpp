// 通过正式进程组检查同一卡上的请求交替、批次换序与旧代次重复收尾。
#include "distributed/context_limit.h"
#include "distributed/decode_graph_plan.h"
#include "distributed/executor_batch.h"
#include "distributed/executor_protocol.h"
#include "distributed/process_group.h"
#include "distributed/process_generation.h"
#include "distributed/qwen35_cache_state.h"
#include "distributed/startup_cache.h"
#include "distributed/startup_schedule.h"
#include "distributed/worker_budget.h"
#include "models/qwen3_5_progress.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>

namespace {
using namespace weaveinfer::distributed;

void Check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

/** 为可复现的执行序列指定 UUID 首字节及资源代次。 */
ExecutorCommand Item(RequestKey key, Phase phase, uint32_t start, uint32_t count, uint64_t step) {
    ExecutorCommand cmd{ExecutorOp::ExecuteBatch, key};
    cmd.phase = phase;
    cmd.start = start;
    cmd.count = count;
    cmd.step = step;
    return cmd;
}

/** 验证正式协议拒绝无效帧，不能把未拒绝的输入记为成功。 */
template<class F>
void Reject(F run) {
    try {
        run();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("invalid batch accepted");
}

/**
 * 调用正式本卡容量核对和逐卡准入判定，不分配设备存储。
 * @param name 包含固定页、初始化前已扣除、布局缺失及多卡容量差异的场景。
 * @return 当前场景全部校验通过后，返回可用页数或预期拒绝的零值。
 */
uint64_t PoolInventory(const std::string &name) {
    const auto plan = FullHistoryKV::Plan(2048, 128, 512, 4);
    const auto bytes = plan.pageBytes;
    if (name == "wrong_count") {
        Reject([&] { (void)StartupKVPools(plan, {3}); });
    } else if (name == "wrong_order") {
        Reject([&] { (void)StartupKVPools(plan, {9, 3}); });
    } else if (name == "duplicate_layer") {
        Reject([&] { (void)StartupKVPools(plan, {3, 3}); });
    } else if (name == "tp4" || name == "temporary") {
        std::vector<uint64_t> limits;
        for (uint64_t pages : {1000u, 980u, 960u, 1000u}) {
            StartupKVPools local(plan, {3, 9});
            local.Record(3, true, 1100, 0, 1100 * bytes);
            local.Record(3, false, 1000, 0, 1000 * bytes);
            local.Record(9, true, 1024, 0, 1024 * bytes);
            local.Record(9, false, 1024, 1024 - pages, 1024 * bytes);
            limits.push_back(local.Capacity());
        }
        const ResidentKVPools group(4, {960, 128}, limits);
        if (name == "temporary") {
            GenerationBudget room(group.Common(), 4, 256, 4, 256, 0, 0, {}, 0);
            room.Hold(128);
            Check(!room.Continuation(128) && !room.Available().pages, "ignored temporary shortage");
        }
        const auto required = group.Common().Required(122880);
        Check(!group.FirstExceeded([&](size_t) { return required; }), "rejected exact fit");
        Check(group.FirstExceeded([&](size_t) { return required + 1; }) == 2, "missed rank 2");
        return group.Common().pages;
    } else {
        StartupKVPools pools(plan, {3, 9});
        pools.Record(3, true, 1024, 2, 1024 * bytes);
        if (name == "duplicate_pool") {
            Reject([&] { pools.Record(3, true, 1024, 2, 1024 * bytes); });
            return 0;
        }
        pools.Record(3, false, 1000, 0, 1000 * bytes);
        if (name == "wrong_layer") {
            Reject([&] { pools.Record(8, true, 1000, 0, 1000 * bytes); });
            return 0;
        }
        pools.Record(9, true, 1000, 0, 1000 * bytes);
        if (name == "missing_v") {
            Reject([&] { pools.Capacity(); });
        } else if (name == "short_v") {
            Reject([&] { pools.Record(9, false, 18, 3, 18 * bytes); });
        } else if (name == "truncated_v") {
            Reject([&] { pools.Record(9, false, 18, 2, 18 * bytes - 1); });
        } else if (name == "reserved" || name == "net" || name == "extra_pool") {
            const uint64_t fixed = name == "net" ? 0 : 20;
            const auto usable = pools.Record(9, false, 980 + fixed, fixed, (980 + fixed) * bytes);
            Check(usable == 980 && pools.Capacity() == 980, "incorrect fixed page deduction");
            if (name == "extra_pool") {
                Reject([&] { pools.Record(10, true, 1000, 0, 1000 * bytes); });
                return 0;
            }
            return pools.Capacity();
        } else throw std::invalid_argument("unknown startup inventory case");
    }
    return 0;
}

/**
 * 逐项调用 Worker 启动时使用的完整历史页池核算逻辑，不分配设备缓存。
 * @param name 主机用例名称，每个异常场景单独执行并记录结论。
 */
void StartupCapacity(const std::string &name) {
    const auto kv = FullHistoryKV::Plan(32768, 128, 512, 4);
    constexpr uint64_t page = 65536;
    if (name == "capacity_exact") {
        Check(kv.pages == 256 && kv.pageBytes == page && kv.totalBytes == 4 * 256 * page, "wrong KV floor");
        kv.CheckPool("K", 256, 0, 256 * page);
    } else if (name == "capacity_roundup") {
        Check(FullHistoryKV::Plan(2049, 128, 512, 2).pages == 17, "lost partial page");
    } else if (name == "capacity_partial") {
        Check(FullHistoryKV::Plan(1, 128, 512, 2).totalBytes == 2 * page, "wrong single page floor");
    } else if (name == "capacity_short") {
        kv.CheckPool("K", 257, 0, 257 * page);
        Reject([&] { kv.CheckPool("V", 255, 0, 255 * page); });
    } else if (name == "capacity_reserved") {
        kv.CheckPool("K", 257, 1, 257 * page);
    } else if (name == "capacity_unavailable") {
        Reject([&] { kv.CheckPool("K", 256, 1, 256 * page); });
    } else if (name == "capacity_underflow") {
        Reject([&] { kv.CheckPool("K", 1, 2, page); });
    } else if (name == "capacity_truncated") {
        Reject([&] { kv.CheckPool("V", 256, 0, 256 * page - 1); });
    } else if (name == "capacity_empty") {
        Reject([] { FullHistoryKV::Plan(0, 128, 512, 2); });
    } else if (name == "capacity_length") {
        Reject([] { FullHistoryKV::Plan(2048, 0, 512, 2); });
    } else if (name == "capacity_no_pool") {
        Reject([] { FullHistoryKV::Plan(2048, 128, 512, 0); });
    } else if (name == "capacity_overflow") {
        Reject([] { FullHistoryKV::Plan(UINT64_MAX, 128, 1, 2); });
    } else if (name == "capacity_product") {
        Reject([] { FullHistoryKV::Plan(1, 1, UINT64_MAX, 2); });
    } else {
        throw std::runtime_error("unknown KV capacity case");
    }
}

/** 用实际的单段更新检查器验证长度、层序和不完整的线性状态。无需加载模型或使用 GPU。 */
void Progress() {
    using Updates = weaveinfer::Qwen35CacheProgress;
    using Write = Updates::Write;
    Reject([] { Updates("L", 0); });
    Reject([] { Updates("", 1); });
    for (int n : {1, 65}) {
        Updates segment("LFL", n);
        Check(!segment.Complete(), "empty segment confirmed");
        Reject([&] { segment.Record(-1, Write::Conv, n); });
        Reject([&] { segment.Record(0, Write::KV, n); });
        Reject([&] { segment.Record(0, Write::Recurrent, n); });
        Reject([&] { segment.Record(0, Write::Conv, n + 1); });
        segment.Record(0, Write::Conv, n);
        Reject([&] { segment.Record(0, Write::Conv, n); });
        Reject([&] { segment.Record(1, Write::KV, n); });
        Reject([&] { segment.Record(0, Write::Recurrent, n - 1); });
        segment.Record(0, Write::Recurrent, n);
        Reject([&] { segment.Record(1, Write::KV, n + 1); });
        Reject([&] { segment.Record(1, Write::Conv, n); });
        segment.Record(1, Write::KV, n);
        segment.Record(2, Write::Conv, n);
        Check(!segment.Complete(), "missing last recurrent update");
        segment.Record(2, Write::Recurrent, n);
        Check(segment.Complete(), "complete segment rejected");
        Reject([&] { segment.Record(3, Write::KV, n); });
    }
}

/**
 * 用正式请求位置记录模拟同一上下文在不同写入点中断，不运行 CUDA。
 * @param fault 指定部分更新、设备完成失败或提交前拒绝场景。
 */
void CacheFailure(const std::string &fault) {
    using Write = weaveinfer::Qwen35CacheProgress::Write;
    qwen35::CachePosition position;
    auto complete = [](auto &updates) {
        updates.Record(0, Write::KV, 128);
        updates.Record(1, Write::Conv, 128);
        updates.Record(1, Write::Recurrent, 128);
    };
    position.Update(0, 128, "FL", complete);
    Check(position.UsableAt(128), "initial segment not confirmed");
    if (fault == "preflight") {
        Reject([&] { position.Update(127, 128, "FL", complete); });
        Reject([&] { position.Update(128, 0, "FL", complete); });
        Reject([&] { position.Update(128, UINT32_MAX, "FL", complete); });
        position.Update(128, 128, "FL", complete);
        Check(position.UsableAt(256), "preflight rejection invalidated valid data");
        return;
    }

    Check(fault == "kv" || fault == "window" || fault == "incomplete" || fault == "device",
          "unknown cache failure case");
    bool entered = false, reached = false;
    Reject([&] {
        position.Update(128, 1, "FL", [&](auto &updates) {
            entered = !position.UsableAt(128);
            updates.Record(0, Write::KV, 1);
            if (fault == "kv") {
                reached = true;
                throw std::runtime_error("after KV");
            }
            updates.Record(1, Write::Conv, 1);
            reached = fault == "window" || fault == "incomplete";
            if (fault == "window") throw std::runtime_error("after window");
            if (fault == "incomplete") return;
            updates.Record(1, Write::Recurrent, 1);
            reached = updates.Complete();
            throw std::runtime_error("device completion failed");
        });
    });
    Check(entered && reached, "failed before the designated write");
    Check(position.Confirmed() == 128 && !position.UsableAt(128) && !position.UsableAt(129),
          "damaged cache visible at old or new position");
    bool retried = false;
    Reject([&] { position.Update(128, 128, "FL", [&](auto &updates) { retried = true; complete(updates); }); });
    Check(!retried, "reused damaged context");
    qwen35::CachePosition fresh;
    fresh.Update(0, 128, "FL", complete);
    Check(fresh.UsableAt(128) && !position.UsableAt(128), "recomputation changed old context");
}

/**
 * 用本卡单层 K 或 V 的引用表验证正式回收检查，覆盖同页误归还和空闲列表损坏。
 * @param name 选择一种页池状态。仅检查主机侧归属，不分配显存。
 */
void PageOwnership(const std::string &name) {
    std::vector<int> owned{0, 2}, refs{1, 0, 1, 0}, free{1}, cached{3};
    const bool valid = name == "active" || name == "returned" || name == "idle";
    if (name == "returned" || name == "idle") {
        owned.pop_back();
        refs[2] = 0;
        free.push_back(2);
        if (name == "idle") {
            owned.clear();
            refs[0] = 0;
            free.push_back(0);
        }
    } else if (name == "duplicate_owner") owned[1] = 0;
    else if (name == "free_in_use") free[0] = 2;
    else if (name == "duplicate_free") cached[0] = 1;
    else if (name == "missing_page") cached.clear();
    else if (name == "dangling_ref") refs[1] = 1;
    else if (name == "missing_ref") refs[0] = 0;
    else if (name == "extra_ref") refs[2] = 2;
    else if (name == "negative_page") owned[0] = -1;
    else if (name == "outside_pool") free[0] = int(refs.size());
    else Check(name == "active", "unknown page ownership case");

    Check(qwen35::ExclusivePagesMatch(owned, refs, free, cached) == valid, "incorrect page ownership result");
}

/**
 * 调用 Worker 正式回执处理，核对归还身份和活动表的修改范围。
 * @param name 每次仅检查一种归还或拒绝场景。两个请求分别持有独立的采样 ID 和上下文。
 */
void Receipt(const std::string &name) {
    using namespace sync_worker;
    const RequestKey a{{1}, 2}, b{{2}, 1};
    ActiveRequests active;
    active.emplace(a.uuid, ActiveRequest{{a, 11, 0, {1, 1, 0}, false, "model"}, 128, 0});
    active.emplace(b.uuid, ActiveRequest{{b, 12, 0, {1, 1, 0}, false, "model"}, 32, 7});
    ReleaseInfo result{a, {{"model", 11}}, {}};

    if (name == "receipt_repeat") {
        result.detached.push_back({"prefix", 11});
        Check(ConfirmRelease(active, a, result) && !ConfirmRelease(active, a, result), "non-idempotent release");
        Check(active.size() == 1 && !active.count(a.uuid), "released request still active");
    } else {
        if (name == "receipt_old") {
            result.key.generation = 1;
            result.returned.front().id = 9;
            Check(!ConfirmRelease(active, result.key, result), "late receipt consumed current allocation");
        } else {
            if (name == "receipt_wrong_key") result.key = b;
            else if (name == "receipt_future") ++result.key.generation;
            else if (name == "receipt_missing") result.returned.clear();
            else if (name == "receipt_pool") result.returned.front().pool = "prefix";
            else if (name == "receipt_peer") result.returned.front().id = 12;
            else if (name == "receipt_duplicate") result.returned.push_back({"model", 11});
            else if (name == "receipt_extra") result.returned.push_back({"model", 12});
            else if (name == "receipt_shared") result.detached.push_back({"model", 11});
            else throw std::invalid_argument("unknown release receipt case");
            const auto expected = name == "receipt_future" ? result.key : a;
            Reject([&] { ConfirmRelease(active, expected, result); });
        }
        const auto &left = active.at(a.uuid);
        Check(active.size() == 2 && left.begin.key == a && left.begin.context == 11 &&
              left.computed == 128 && left.sample == 0u, "invalid receipt changed request");
    }
    const auto &peer = active.at(b.uuid);
    Check(peer.begin.key == b && peer.begin.context == 12 && peer.computed == 32 &&
          peer.sample == 7u, "release changed peer");
}

/**
 * 用主机数组替代设备地址，检查实际 Worker 的结果位置分配和输入映射，不启动设备计算。
 * @param name 单一换序、代次复用或非法来源用例。
 */
void DeviceMapping(const std::string &name) {
    using namespace sync_worker;
    const RequestKey a{{1}, 1}, b{{2}, 1}, c{{3}, 1};
    ActiveRequests active;
    float slots[] = {0, 205, 308};
    for (const auto &key : {a, b, c}) {
        const auto slot = FirstFreeSlot(active, 3);
        Check(slot == active.size(), "unexpected first free slot");
        active.emplace(key.uuid, ActiveRequest{{key, 11u + slot, 0, {1, 1, 0}, false, "model"},
                                               128, uint32_t(slots[slot]), 1, slot});
    }
    Check(FirstFreeSlot(active, 3) == 3, "full allocation has room");
    auto left = Item(c, Phase::Decode, 128, 1, 2);
    const auto right = Item(a, Phase::Decode, 128, 1, 2);
    if (name.rfind("slot_finish_", 0) == 0) {
        // C 使用自己的上轮 ID，A 执行末块 Prefill，B 不在本批。按真实控制帧重建本卡映射。
        auto &prefill = active.at(a.uuid);
        prefill.sample.reset();
        prefill.accepted = 0;
        const auto payload = protocol::EncodePlans({left, Item(a, Phase::Prefill, 128, 4, 1)});
        const auto plans = protocol::DecodePlans(payload);
        SampleBindings bindings;
        const auto batch = PrepareBatch(plans, active, slots, 3, 0, &bindings);
        bindings.Check(batch, active, slots, 3);
        Check(!batch.localTokens && batch.items.size() == 2 && batch.items[0].decodeToken == slots + 2 &&
              *batch.items[0].decodeToken == 308 && batch.items[0].decodeId == 308u &&
              !batch.items[1].decodeToken && !batch.items[1].decodeId &&
              bindings.slots[0] == 2 && bindings.slots[1] == 0, "wrong mixed input or destination");

        float other[3]{};
        const float *base = slots;
        std::string expected;
        if (name == "slot_finish_prefill") {
            std::swap(prefill.resultSlot, active.at(b.uuid).resultSlot);
            expected = "changed worker sample binding";
        } else if (name == "slot_finish_alias") {
            active.at(b.uuid).resultSlot = prefill.resultSlot;
            expected = "invalid worker sample slot";
        } else if (name == "slot_finish_base") {
            base = other;
            expected = "changed worker sample storage";
        } else if (name == "slot_finish_token") {
            active.at(c.uuid).sample = 0;
            expected = "changed worker decode source";
        } else throw std::invalid_argument("unknown binding case");

        try {
            bindings.Check(batch, active, base, 3);
        } catch (const std::runtime_error &error) {
            Check(error.what() == expected && slots[0] == 0 && slots[1] == 205 && slots[2] == 308 &&
                  prefill.computed == 128 && !prefill.sample, "wrong failure or slot mutation");
            return;
        }
        throw std::logic_error("accepted changed sample binding");
    }
    if (name == "slot_order") {
        const auto batch = PrepareBatch({left, right}, active, slots, 3);
        Check(!batch.localTokens && batch.items.size() == 2 && batch.items[0].decodeToken == slots + 2 &&
              batch.items[1].decodeToken == slots && *batch.items[1].decodeToken == 0, "batch position used as slot");
    } else if (name == "slot_resume") {
        PrepareBatch({left, right}, active, slots, 3);
        slots[0] = 100;
        slots[2] = 400;
        const auto batch = PrepareBatch({Item(b, Phase::Decode, 128, 1, 2)}, active, slots, 3);
        Check(batch.items.at(0).decodeToken == slots + 1 && *batch.items.at(0).decodeToken == 205,
              "unscheduled request lost token");
    } else if (name == "slot_reentry") {
        ReleaseInfo receipt{a, {{"model", 11}}, {}};
        Check(ConfirmRelease(active, a, receipt), "release failed");
        const RequestKey next{a.uuid, 2};
        const auto slot = FirstFreeSlot(active, 3);
        Check(slot == 0, "released slot not reusable");
        active.emplace(a.uuid, ActiveRequest{{next, 14, 0, {0, 1, 0}, false, "model"}, 0, std::nullopt, 1, slot});
        Check(!ConfirmRelease(active, a, receipt), "old release unbound new slot");
        Reject([&] { PrepareBatch({Item(next, Phase::Decode, 0, 1, 2)}, active, slots, 3); });
        const auto batch = PrepareBatch({Item(next, Phase::Prefill, 0, 4, 2)}, active, slots, 3);
        Check(!batch.items.at(0).decodeToken, "recompute read stale token");
    } else {
        auto &owner = active.at(c.uuid);
        const float *base = slots;
        if (name == "slot_alias") active.at(b.uuid).resultSlot = 2;
        else if (name == "slot_overflow") owner.resultSlot = 3;
        else if (name == "slot_storage") base = nullptr;
        else if (name == "slot_stale") ++left.key.generation;
        else if (name == "slot_repeat") --left.step;
        else if (name == "slot_skip") ++left.step;
        else if (name == "slot_zero") left.step = 0;
        else if (name == "slot_unready") owner.sample.reset();
        else if (name == "slot_count") ++left.count;
        else throw std::invalid_argument("unknown device mapping case");
        Reject([&] { PrepareBatch({left}, active, base, 3); });
    }
}

/**
 * 通过正式提交与回填函数模拟迟到完成、换序及末项失败。主机采样替身只返回固定 ID。
 * @param name 单一检查场景，不创建 CUDA 上下文。
 */
void Mapping(const std::string &name) {
    using namespace sync_worker;
    const RequestKey a{{1}, 1}, b{{2}, 1};
    ActiveRequests active;
    active.emplace(a.uuid, ActiveRequest{{a, 11, 0, {1, 1, 0}}, 128, 0, 1, 0});
    active.emplace(b.uuid, ActiveRequest{{b, 12, 0, {0, 1, 0}}, 0, std::nullopt, 0, 1});
    float slots[] = {0, -1};
    auto first = Item(b, Phase::Prefill, 0, 64, name == "compact" ? 0 : 1);
    auto last = Item(a, Phase::Decode, 128, 1, 2);
    if (name == "no_sample") {
        first.step = 0;
        const auto segment = PrepareBatch({first}, active, slots, 2);
        BatchReport partial;
        partial.items.emplace_back(b, ItemProgress{0, 64, {1, 0, 0}, {}, std::nullopt});
        const auto replies = FinishBatch(active, segment, std::move(partial), std::nullopt, VocabularyShard::Plan(8, 0, 1),
            [](size_t, size_t, ExecutorReply &) -> uint32_t { throw std::runtime_error("unexpected sample"); });
        Check(!segment.localTokens && replies.size() == 1 && !replies[0].token &&
              active.at(b.uuid).computed == 64 && !active.at(b.uuid).sample &&
              active.at(a.uuid).computed == 128 && active.at(a.uuid).sample == 0u, "invalid intermediate result");
        return;
    }
    if (name == "missing_token" || name == "bad_start" || name == "bad_key") {
        if (name == "missing_token") active.at(a.uuid).sample.reset();
        if (name == "bad_start") ++last.start;
        if (name == "bad_key") ++last.key.generation;
        Reject([&] { PrepareBatch({first, last}, active, slots, 2); });
        return;
    }

    const auto submitted = PrepareBatch({first, last}, active, slots, 2);
    Check(submitted.items[0].context == 12 && submitted.items[1].context == 11 &&
          submitted.items[1].offset == 64 && !submitted.localTokens && !submitted.items[0].decodeToken &&
          submitted.items[1].decodeToken == slots, "wrong submitted context or zero ID");
    BatchReport report;
    std::optional<LogitsView> view(std::in_place);
    auto scores = std::make_shared<std::array<float, 16>>();
    view->buffer = {std::shared_ptr<const void>(scores, scores->data()), sizeof(*scores), {}};
    view->stride = view->vocabCount = 8;
    for (const auto &item : submitted.items) {
        ItemProgress progress{item.start, item.count, {1, 0, 0}, {}, std::nullopt};
        if (item.sampleStep) {
            progress.logitsRow = uint32_t(view->rows.size());
            view->rows.push_back({item.key, *item.sampleStep});
        }
        report.items.emplace_back(item.key, progress);
    }

    auto &end = report.items.back();
    if (name == "late_generation") ++active.at(a.uuid).begin.key.generation;
    else if (name == "late_context") ++active.at(a.uuid).begin.context;
    else if (name == "advanced") ++active.at(a.uuid).computed;
    else if (name == "removed") active.erase(a.uuid);
    else if (name == "executor_error")
        end.second = ExecutorError{ExecutorCode::COMPUTE_FAILED, ErrorScope::Batch, "last item failed", a};
    else if (name == "wrong_key") end.first = b;
    else if (name == "wrong_position") ++std::get<ItemProgress>(end.second).start;
    else if (name == "wrong_row") std::get<ItemProgress>(end.second).logitsRow = 0;
    else if (name == "wrong_step") ++view->rows.back().step;
    else if (name == "wrong_owner") view->rows.back().key = b;
    else if (name == "truncated") report.items.pop_back();
    else if (name == "short_scores") --view->buffer.bytes;
    else Check(name == "reorder" || name == "compact" || name == "sample_error" ||
               name == "bad_id" || name == "replace_during_sample", "unknown mapping case");

    size_t calls = 0;
    auto finish = [&] {
        return FinishBatch(active, submitted, report, view, VocabularyShard::Plan(8, 0, 1),
                           [&](size_t index, size_t row, ExecutorReply &) {
            ++calls;
            if (index == 1 && name == "sample_error") throw std::runtime_error("last sample failed");
            if (index == 1 && name == "bad_id") return 8u;
            if (index == 1 && name == "replace_during_sample") ++active.at(a.uuid).begin.key.generation;
            return uint32_t(row + 3);
        });
    };
    if (name == "reorder" || name == "compact") {
        const auto replies = finish();
        const auto &left = active.at(b.uuid);
        const auto &right = active.at(a.uuid);
        Check(replies.size() == 2 && left.computed == 64 && right.computed == 129 &&
              left.begin.usage.pages == 1 && right.begin.usage.pages == 2 &&
              replies[0].computed == 64 && replies[1].computed == 129 &&
              left.sample == (first.step ? std::optional<uint32_t>(3) : std::nullopt) &&
              right.sample == (first.step ? 4u : 3u) && right.sample == replies[1].token, "wrong result mapping");
        Reject(finish);
        Check(calls == view->rows.size() && active.at(a.uuid).computed == 129, "duplicate commit");
        return;
    }

    Reject(finish);
    const bool attempted = name == "sample_error" || name == "bad_id" || name == "replace_during_sample";
    const auto &left = active.at(b.uuid);
    Check(calls == (attempted ? 2u : 0u) && !left.computed && !left.sample && !left.begin.usage.pages,
          "partial update of first request");
    if (name == "removed") Check(!active.count(a.uuid), "removed request recreated");
    else {
        const auto &right = active.at(a.uuid);
        Check(right.computed == (name == "advanced" ? 129u : 128u) && right.sample == 0u &&
              right.begin.usage.pages == 1, "updated stale request");
    }
}

/**
 * 从正式进程组入口验证本地拒绝的错误作用域。组保持未启动，意外进入发送路径即失败。
 * @param name 单个无效参数、同批身份冲突或不兼容的诊断模式。
 */
void RejectedPlan(const std::string &name) {
    auto a = Item({{1}, 7}, Phase::Decode, 129, 1, 2);
    auto b = Item({{2}, 3}, Phase::Decode, 130, 1, 2);
    bool local = true;
    if (name == "zero") a.count = 0;
    else if (name == "overflow") a.count = UINT32_MAX;
    else if (name == "limit") a.start = kMaxProcessPositions;
    else if (name == "phase") a.phase = static_cast<Phase>(2);
    else {
        local = false;
        b.count = 0;
        if (name == "duplicate") a.key.uuid = b.key.uuid;
        else if (name == "no_key") a.key.uuid = {};
        else if (name == "no_generation") a.key.generation = 0;
        else if (name == "trace") a.trace = true;
        else if (name == "op") a.op = ExecutorOp::EndRequest;
        else if (name == "multiple") a.count = 0;
        else throw std::invalid_argument("unknown rejection case");
    }

    ProcessGroup group;
    try {
        group.ExecuteModelBatch({b, a});
    } catch (const RequestPlanError &error) {
        Check(local && error.key == a.key, "misattributed local failure");
        return;
    } catch (const std::invalid_argument &) {
        Check(!local, "lost invalid request identity");
        return;
    }
    throw std::runtime_error("accepted invalid plan");
}

/** 检查旧单项帧兼容性、批次身份、帧边界和响应关联，不启动 Worker。 */
void Protocol() {
    using namespace weaveinfer::distributed::protocol;
    auto a = Item({{1}, 1}, Phase::Decode, 128, 1, 2);
    auto b = Item({{2}, 1}, Phase::Prefill, 0, 64, 0);
    Check(EncodePlans({a}) == EncodeCommand(a), "single frame layout changed");
    const auto plans = DecodePlans(EncodePlans({b, a}));
    Check(plans.size() == 2 && plans[0].key == b.key && plans[1].key == a.key, "wrong batch order");
    ExecutorReply ra{256, 129, 42, {2, 1, 0}}, rb{256, 64, 0, {1, 1, 0}};
    auto bytes = EncodePlanReplies(plans, {rb, ra});
    auto decoded = DecodePlanReplies(plans, bytes);
    Check(decoded.size() == 2 && decoded[0].computed == 64 && decoded[1].token == 42, "reply mismatch");
    Reject([&] { DecodePlanReplies({a, b}, bytes); });
    rb.token = 1;
    Reject([&] { DecodePlanReplies(plans, EncodePlanReplies(plans, {rb, ra})); });
    rb.token = 0;
    rb.vocab = 255;
    Reject([&] { DecodePlanReplies(plans, EncodePlanReplies(plans, {rb, ra})); });
    ++a.key.generation;
    Reject([&] { DecodePlanReplies({b, a}, bytes); });
    Reject([&] { EncodePlans({plans[1], a}); });
    bytes.pop_back();
    Reject([&] { DecodePlanReplies(plans, bytes); });
    auto frames = EncodePlans(plans);
    frames.push_back(0);
    Reject([&] { DecodePlans(frames); });
    frames.resize(frames.size() - 2);
    Reject([&] { DecodePlans(frames); });

    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelType = "qwen3_5";
    load.modelDir = "model";
    Check(DecodeCommand(EncodeCommand(load)).requestSlots == 1, "legacy slot limit");
    load.requestSlots = 2;
    Check(DecodeCommand(EncodeCommand(load)).requestSlots == 2, "missing slot limit");
    load.requestSlots = kMaxLocalRequests + 1;
    Reject([&] { EncodeCommand(load); });
}

/**
 * 逐项检查实际释放帧、回执和调度状态边界，不启动 Worker。
 * @param name 主机用例名，每次仅运行一个用例。
 */
void PreemptProtocol(const std::string &name) {
    RequestLifecycle request({1}, 1, 2);
    const auto key = request.Key();
    request.Enqueue();
    request.Admit();
    request.AllocationSubmitted(key, 0);
    request.Allocated(key, 0);
    auto plan = PlanGenerationStep(request, 2, false);
    request.Execute(key, 0, plan.phase);
    request.Submitted(plan);
    Check(request.ForwardCompleted(plan, 2) && request.Sampled(key, 1), "missing initial step");
    if (name == "pause_running") {
        Reject([&] { request.PlanPreemptRelease(); });
        return;
    }
    request.Preempt(key);
    if (name == "pause_retained") {
        request.ConfirmRetained(key, 0, 2, 1);
        Reject([&] { request.PlanPreemptRelease(); });
        return;
    }

    auto cmd = request.PlanPreemptRelease();
    auto frame = protocol::EncodeCommand(cmd);
    const auto decoded = protocol::DecodeCommand(frame);
    Check(decoded.key == key && decoded.release && decoded.release->computed == 2 && decoded.release->accepted == 1 &&
          !decoded.count && !decoded.step && decoded.reason == FinishReason::NONE, "bad pause plan");
    ExecutorReply reply;
    reply.vocab = 4096;
    auto receipt = protocol::EncodeReply(decoded, reply);
    if (name == "pause_roundtrip") {
        const auto result = protocol::DecodeReply(cmd, receipt);
        Check(!result.usage.slots && !result.computed && !result.token, "unexpected release usage");
    } else if (name == "pause_mixed") {
        cmd.count = 1;
        Reject([&] { protocol::EncodeCommand(cmd); });
    } else if (name == "pause_batch") {
        Reject([&] { protocol::EncodePlans({cmd, Item({{2}, 1}, Phase::Prefill, 0, 1, 0)}); });
    } else if (name == "pause_truncated") {
        frame.pop_back();
        Reject([&] { protocol::DecodeCommand(frame); });
    } else if (name == "pause_marker") {
        frame.at(frame.size() - 16) ^= 1;
        Reject([&] { protocol::DecodeCommand(frame); });
    } else if (name == "pause_limit") {
        // 释放帧只检查协议上界。模型的实际上下文限制由请求准入时核对。
        cmd.release->computed = kMaxProcessPositions;
        const auto boundary = protocol::DecodeCommand(protocol::EncodeCommand(cmd));
        Check(boundary.release && *boundary.release == *cmd.release, "lost maximum release progress");
        ++cmd.release->computed;
        Reject([&] { protocol::EncodeCommand(cmd); });
    } else if (name == "pause_generation") {
        ++cmd.key.generation;
        Reject([&] { protocol::DecodeReply(cmd, receipt); });
    } else if (name == "pause_progress") {
        ++cmd.release->accepted;
        Reject([&] { protocol::DecodeReply(cmd, receipt); });
    } else if (name == "pause_usage") {
        reply.usage.pages = 1;
        Reject([&] { protocol::DecodeReply(cmd, protocol::EncodeReply(cmd, reply)); });
    } else if (name == "pause_missing") {
        receipt.resize(receipt.size() - 16);
        Reject([&] { protocol::DecodeReply(cmd, receipt); });
    } else throw std::invalid_argument("unknown pause protocol case");

    Check(request.Status() == RequestLifecycle::State::Waiting && request.Reason() == FinishReason::NONE &&
          request.ResourceAt(0) == RequestLifecycle::Resource::InUse, "planning released allocation early");
}

/** 为主机用例提供可控设备读数。槽位地址只用于核对归还，不分配真实显存。 */
struct BudgetDevice {
    DeviceMemoryInfo reading{64, 128}; ///< 设备可用和总字节数，外部占用可随时改变。
    size_t slots[4]{};                 ///< 非零为模拟设备实际持有的字节，释放后清零。
    unsigned allocations{};           ///< 到达底层的申请次数，含失败调用。
    unsigned releases{};              ///< 到达底层的释放次数，含失败调用。
    bool bound{true};                  ///< 模拟当前线程是否仍绑定原卡。
    bool failAllocate{};               ///< 模拟查询成功后底层分配失败。
    bool failRelease{};                ///< 模拟设备未确认释放。
};

/** 只替换设备调用，使用与 Worker 相同的预算、编号登记及释放逻辑。 */
struct BudgetDriver {
    BudgetDevice &state; ///< 测试持有，生命周期覆盖管理器及其析构。

    void CheckDevice() const { Check(state.bound, "device changed"); }
    DeviceMemoryInfo Info() const { return state.reading; }

    void *Allocate(size_t bytes) {
        ++state.allocations;
        Check(!state.failAllocate && bytes <= state.reading.free, "device refused allocation");
        for (auto &slot : state.slots) {
            if (slot) continue;
            state.reading.free -= bytes;
            slot = bytes;
            return &slot;
        }
        throw std::runtime_error("no device slots");
    }

    void Release(void *address) {
        ++state.releases;
        Check(!state.failRelease, "device release unconfirmed");
        for (auto &slot : state.slots) {
            if (address != &slot || !slot) continue;
            state.reading.free += slot;
            slot = 0;
            return;
        }
        throw std::runtime_error("unknown device slot");
    }
};

/**
 * 用可控的预热峰值及发布时读数检查同一份启动计划，不分配真实设备内存。
 * @param name 独立主机用例名。基础 KV 为 4096 字节，两个活动槽位各 128 字节。
 */
void WarmupMemoryBudget(const std::string &name) {
    BudgetDevice d;
    d.reading = {10000, 10000};
    if (name == "driver") d.reading.free = 8500;
    WorkerMemoryManager<BudgetDriver> memory{BudgetDriver{d}};
    auto plan = memory.BeginLoad(4);
    WarmupMemory sample{3, 10000, 2000, 800, 4096, 128, 256};
    d.reading.free = 5000;

    if (name == "sampler_exact" || name == "sampler_batch") {
        // 峰值后可用 1000 字节，减去额外状态 128 和结果 4，批次与采样合计至多 868。
        sample.batchScratch = name == "sampler_batch" ? 100 : 0;
        const size_t sampler = 868 - sample.batchScratch;
        plan.RecordWarmup(sample, sampler);
        Check(memory.KVBytes(plan, 800, 256, 4096) == 4096, "sampling reservation leaked into KV");
        memory.PlanRemaining(plan, 800, {4096, 0, 0}, {128, 128});
        const auto result = memory.Allocate(4);
        const auto scratch = memory.Allocate(sampler);
        Check(!memory.RemainingBytes() && memory.AllocatedBytes() == sampler + 4, "wrong sampling balance");
        memory.Release(scratch);
        memory.Release(result);
        Check(!memory.AllocatedBytes() && memory.RemainingBytes() == sampler + 4, "sampling refund failed");
        return;
    }
    if (name == "sampler_short" || name == "sampler_overflow") {
        sample.batchScratch = 100;
        Reject([&] { plan.RecordWarmup(sample, name == "sampler_short" ? 769 : SIZE_MAX); });
        Check(!plan.warmupKVLimit && plan.pending == 4 && !d.allocations, "published invalid sampling plan");
        return;
    }

    if (name == "driver") sample.minFree = 500;
    else if (name == "exact") sample.minFree = 1132;
    else if (name == "floor") sample.minFree = 9000;
    else if (name == "single") sample.states = 128;
    else if (name == "short" || name == "total" || name == "invalid_reading" || name == "few" ||
             name == "bad_state" || name == "overflow" || name == "above_limit") {
        if (name == "short") sample.minFree = 1131;
        if (name == "total") ++sample.total;
        if (name == "invalid_reading") sample.minFree = 10001;
        if (name == "few") sample.samples = 2;
        if (name == "bad_state") sample.activeState = 257;
        if (name == "overflow") sample.kv = UINT64_MAX;
        if (name == "above_limit") sample.minFree = 0;
        Reject([&] { plan.RecordWarmup(sample); });
        Check(!plan.warmupKVLimit && !memory.RemainingBytes(), "published invalid warmup");
        return;
    }

    plan.RecordWarmup(sample);
    const auto available = memory.KVBytes(plan, 800, sample.states, 4096);
    if (name == "driver") {
        Check(available == 4464, "ignored minimum free memory");
    } else if (name == "exact") {
        Check(available == 4096, "counted base pool twice");
    } else if (name == "floor") {
        Check(plan.warmupKVLimit == 7940 && available == 7836, "ignored floor or steady state");
    } else if (name == "single") {
        Check(available == 5092, "counted active state twice");
    } else if (name == "duplicate") {
        Reject([&] { plan.RecordWarmup(sample); });
        Check(plan.warmupKVLimit == 4964, "replaced peak");
    } else if (name == "resize") {
        d.reading.free = 4000;
        Check(available == 4964 && memory.KVBytes(plan, 800, 256, 4864) == 4964, "lost original cap");
    } else if (name == "overrun") {
        Reject([&] { memory.PlanRemaining(plan, 800, {4965, 0, 0}, {128, 128}); });
        Check(!memory.RemainingBytes(), "accepted oversized pool");
    } else if (name == "managed" || name == "steady" || name == "exhausted") {
        d.reading.free = name == "steady" ? 1300 : 4000;
        const uint64_t kv = name == "exhausted" ? 4964 : 4864;
        memory.PlanRemaining(plan, 800, {kv, 0, 0}, {128, 128});
        const auto id = memory.Allocate(4);
        const size_t expected = name == "steady" ? 40 : (name == "managed" ? 100 : 0);
        Check(memory.RemainingBytes() == expected, "wrong managed balance");
        memory.Release(id);
    } else {
        throw std::invalid_argument("unknown warmup memory case");
    }
}

/**
 * 复用单卡启动选择器和容量帧，核对调低自动项、换进程及停止重试的边界。
 * @param name 用例名称。只替换实际加载与进程回收，所有决策走正式 C++ 路径。
 */
void StartupAdjustment(const std::string &name) {
    if (name == "slot_cap" || name == "token_cap" || name == "joint_cap") {
        const ScheduleCandidate capacity = name == "slot_cap" ? ScheduleCandidate{100, 2048} :
            (name == "token_cap" ? ScheduleCandidate{256, 1031} : ScheduleCandidate{100, 100});
        const auto fit = FitSchedule({256, 2048}, capacity, -1, -1, 2);
        const auto expected = name == "joint_cap" ? 99u : capacity.maxBatch;
        Check(fit.maxBatch == expected && fit.maxBatchedTokens == capacity.maxBatchedTokens, "bad fit");
        return;
    }
    if (name == "fixed_slots" || name == "fixed_tokens" || name == "no_slots" || name == "chunk_short") {
        Reject([&] { FitSchedule({256, 2048}, {name == "no_slots" ? 0u : 100u, 1024},
                                name == "fixed_slots" ? 256 : -1, name == "fixed_tokens" ? 2048 : -1,
                                name == "chunk_short" ? 1025 : 1); });
        return;
    }

    ExecutorCommand cmd{ExecutorOp::LoadModel};
    cmd.prefillLimit = 7;
    const std::string reason = "insufficient warmup capacity";
    auto frame = protocol::EncodeWarmupCapacity(cmd, reason);
    if (name == "ordinary") {
        ExecutorReply success;
        success.vocab = 42;
        protocol::CheckWarmupCapacity(cmd, protocol::EncodeReply(cmd, success));
        return;
    }
    if (name == "missing_reason") {
        Reject([&] { protocol::EncodeWarmupCapacity(cmd, ""); });
        return;
    }
    if (name == "truncated" || name == "suffix" || name == "wrong_chunk" || name == "wrong_op" ||
        name == "wrong_slots" || name == "nul" || name == "oversize") {
        if (name == "truncated") frame.pop_back();
        if (name == "suffix") frame.push_back(0);
        if (name == "wrong_chunk") ++cmd.prefillLimit;
        if (name == "wrong_op") cmd.op = ExecutorOp::QueryState;
        if (name == "wrong_slots") ++cmd.requestSlots;
        if (name == "nul") frame.back() = 0;
        if (name == "oversize") frame.resize(4109, 1);
        try {
            protocol::CheckWarmupCapacity(cmd, frame);
        } catch (const WarmupCapacityError &) {
            throw std::runtime_error("protocol error allowed retry");
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("malformed capacity accepted");
    }

    std::vector<uint32_t> limits;
    size_t restarts = 0;
    auto restart = [&] {
        ++restarts;
        Check(restarts == limits.size(), "duplicate restart");
        if (name == "cleanup") throw std::runtime_error("cleanup failed");
    };
    auto load = [&](ScheduleCandidate plan, uint32_t limit) {
        Check(plan.maxBatch == 1 && limit <= plan.maxBatchedTokens && limits.size() == restarts,
              "retry without cleanup");
        limits.push_back(limit);
        if (name == "ordinary_error") throw std::runtime_error(reason);
        if (name == "first" || (name == "second" && limit == 3) || (name == "last" && limit == 1)) return;
        cmd.prefillLimit = limit;
        protocol::CheckWarmupCapacity(cmd, protocol::EncodeWarmupCapacity(cmd, reason));
    };
    const int explicitTokens = name == "explicit" ? 2048 : -1;
    try {
        const auto selected = SelectSingleSchedule({256, 2048}, -1, explicitTokens, 7, load, restart);
        const auto expected = name == "first" ? 2048u : (name == "second" ? 3u : 1u);
        Check((name == "first" || name == "second" || name == "last") &&
              selected.maxBatchedTokens == expected && selected.maxBatch == 1, "unexpected selected budget");
    } catch (const WarmupCapacityError &error) {
        Check((name == "exhaust" || name == "explicit") && std::string(error.what()).find(reason) == 0,
              "wrong terminal capacity failure");
    } catch (const std::runtime_error &error) {
        Check((name == "ordinary_error" && error.what() == reason) ||
              (name == "cleanup" && std::string(error.what()) == "cleanup failed"), "unexpected startup failure");
    }
    const auto expected = name == "second" ? std::vector<uint32_t>{7, 3} :
        (name == "last" || name == "exhaust" ? std::vector<uint32_t>{7, 3, 1} : std::vector<uint32_t>{7});
    Check(limits == expected && restarts == expected.size() - 1 + (name == "cleanup"), "wrong attempts");
}

/**
 * 通过正式预算和编解码路径验证整页容量、预热开销及单请求与整卡的不同上限。
 * @param name 独立主机用例名，使用可控读数，不触发设备加载。
 */
void KVBudget(const std::string &name) {
    const auto kv = FullHistoryKV::Plan(2048, 128, 1, 2);
    BudgetDevice d;
    d.reading = {10000, 10000};
    WorkerMemoryManager<BudgetDriver> memory{BudgetDriver{d}};
    const auto plan = memory.BeginLoad(4);
    // 预热使用 5000 字节，其中已有 4096 字节 KV，实际权重至少占 800 字节。
    d.reading.free = 5000;
    auto available = [&] { return memory.KVBytes(plan, 800, 256, 4096); };
    ExecutorCommand load{ExecutorOp::LoadModel};
    ExecutorReply reply;
    reply.vocab = 42;
    reply.kvPages = 30;
    auto roundtrip = [&](const ExecutorCommand &cmd) {
        return protocol::DecodeReply(cmd, protocol::EncodeReply(cmd, reply));
    };

    if (name == "kv_growth") {
        Check(available() == 7836 && kv.PagesWithin(available(), 128) == 30, "bad page budget");
    } else if (name == "kv_driver") {
        d.reading.free = 500;
        Check(available() == 3336, "external allocation ignored");
        Reject([&] { kv.PagesWithin(available(), 128); });
    } else if (name == "kv_free") {
        d.reading.free = 128;
        auto restricted = plan;
        restricted.before.free = 6000;
        restricted.modelStorageLimit = 5996;
        Check(memory.KVBytes(restricted, 800, 256, 4096) == 3964, "free limit ignored");
    } else if (name == "kv_weight_floor") {
        d.reading.free = 5800;
        Check(available() == 7940, "weight undercounted");
    } else if (name == "kv_stable") {
        d.reading.free = 5000 + 4096 - 7680;
        Check(memory.KVBytes(plan, 800, 256, 7680) == 7836, "pool counted twice");
        memory.PlanRemaining(plan, 800, {7680, 0, 0}, {128, 128});
        Check(memory.RemainingBytes() == 160, "invalid final balance");
        Reject(available);
    } else if (name == "kv_rounding") {
        d.reading.free = 5000 + 4096 - 7680 - 200;
        Check(kv.PagesWithin(memory.KVBytes(plan, 800, 256, 7680), 128) == 29, "overhead ignored");
    } else if (name == "kv_no_state_room") {
        Check(memory.KVBytes(plan, 800, UINT64_MAX, 4096) == 0, "state reserve wrapped");
    } else if (name == "kv_bad_total") {
        ++d.reading.total;
        Reject(available);
    } else if (name == "kv_bad_capacity") {
        d.reading.free = 6000;
        Reject(available);
    } else if (name == "kv_min") {
        Check(kv.PagesWithin(4096, 128) == 16, "minimum rejected");
    } else if (name == "kv_partial") {
        Check(kv.PagesWithin(4351, 128) == 16, "partial page counted");
    } else if (name == "kv_page_limit") {
        Reject([&] { kv.PagesWithin(UINT64_MAX, 128); });
    } else if (name == "kv_legacy") {
        reply.kvPages = 0;
        Check(!roundtrip(load).kvPages, "invented load capacity");
    } else if (name == "kv_receipt") {
        reply.weights.push_back({"q", 0, 1, 0, 2});
        const auto result = roundtrip(load);
        Check(result.kvPages == 30 && result.weights.size() == 1, "missing capacity or weight receipt");
    } else if (name == "kv_corrupt") {
        auto frame = protocol::EncodeReply(load, reply);
        frame[frame.size() - 12] ^= 1;
        Reject([&] { protocol::DecodeReply(load, frame); });
    } else if (name == "kv_too_small") {
        auto frame = protocol::EncodeReply(load, reply);
        frame[frame.size() - 8] = 15;
        Reject([&] { protocol::DecodeReply(load, frame); });
    } else if (name == "kv_wrong_op") {
        Reject([&] { roundtrip({ExecutorOp::QueryState}); });
    } else if (name == "kv_combined") {
        reply.kvPages = 0;
        reply.usage = {18, 2, 0};
        Check(roundtrip({ExecutorOp::QueryState}).usage.pages == 18, "limited to one request");
    } else if (name == "kv_combined_max") {
        reply.kvPages = 0;
        reply.usage = {33, 2, 0};
        Reject([&] { roundtrip({ExecutorOp::ClearCache}); });
    } else if (name == "kv_single_max") {
        reply.kvPages = 0;
        reply.usage = {17, 1, 0};
        Reject([&] { roundtrip({ExecutorOp::QueryState, {{1}, 1}}); });
    } else throw std::invalid_argument("unknown KV budget case");
}

/**
 * 用给定的 Hello 扩展和 CUDA 型号走正式单卡选档逻辑，Python 按独立表格核对应答。
 * @param name 单个用例名称，标识要构造的异常或设备。
 * @param gpu 用于模型例外判断的设备名称。
 * @param bytes 扣除引擎预留之前的设备总量。
 * @param mode 由测试入口指定的使用场景。
 */
void ScheduleProfile(const std::string &name, const std::string &gpu, uint64_t bytes, ScheduleMode mode) {
    std::vector<uint8_t> payload(40);
    protocol::Put32(payload, protocol::kHelloDeviceMemory);
    protocol::Put64(payload, bytes);
    payload.insert(payload.end(), gpu.begin(), gpu.end());
    if (name == "bad_marker") payload[40] ^= 1;
    if (name == "truncated") payload.resize(50);
    if (name == "embedded_nul") payload.at(53) = 0;

    auto read = [&] {
        const auto total = protocol::HelloDeviceMemory(payload);
        return InitialSchedule(std::string(payload.begin() + 52, payload.end()), total, mode);
    };
    if (name == "bad_marker" || name == "truncated" || name == "empty" || name == "zero" || name == "embedded_nul") {
        Reject(read);
        std::cout << "QWEN35_PROFILE_REJECT " << name << '\n';
        return;
    }
    const auto profile = read();
    std::cout << "QWEN35_PROFILE " << name << ' ' << profile.maxBatch << ' ' << profile.maxBatchedTokens << '\n';
}

/**
 * 通过正式编解码器校验单请求预热上限与原有加载字段的组合。
 * @param name 只注入一个协议异常或验证一组合法配置。
 */
void WarmupProtocol(const std::string &name) {
    using namespace weaveinfer::distributed::protocol;
    ExecutorCommand cmd{ExecutorOp::LoadModel};
    cmd.modelType = "qwen3_5";
    cmd.modelDir = "model";
    const auto base = EncodeCommand(cmd);
    if (name == "old") {
        Check(base.size() == 12 + cmd.modelDir.size() + cmd.modelType.size() &&
              !DecodeCommand(base).prefillLimit, "old load frame changed");
        return;
    }

    cmd.prefillLimit = name == "one" ? 1 : 2048;
    if (name == "wide") {
        cmd.prefillLimit = 2049;
        Reject([&] { EncodeCommand(cmd); });
        return;
    }
    if (name == "wrong_op" || name == "wrong_batch") {
        auto plan = Item({{1}, 1}, Phase::Prefill, 0, 1, 1);
        plan.prefillLimit = 1;
        if (name == "wrong_op") Reject([&] { EncodeCommand(plan); });
        else Reject([&] { EncodePlans({plan}); });
        return;
    }
    if (name == "combined" || name == "reversed" || name == "repeat_memory")
        cmd.gpuMemoryUtilization = 0.75;
    if (name == "combined" || name == "slots") cmd.requestSlots = 2;
    if (name == "oversized") {
        cmd.modelDir.resize(kMaxPayload - cmd.modelType.size() - 23, 'a');
        Reject([&] { EncodeCommand(cmd); });
        return;
    }

    auto frame = EncodeCommand(cmd);
    if (name == "one" || name == "full" || name == "slots" || name == "combined") {
        const auto load = DecodeCommand(frame);
        Check(frame.size() == base.size() + (name == "combined" ? 24 : 12) &&
              load.requestSlots == cmd.requestSlots && load.prefillLimit == cmd.prefillLimit &&
              load.gpuMemoryUtilization == cmd.gpuMemoryUtilization && EncodeCommand(load) == frame,
              "Prefill load roundtrip");
        return;
    }

    if (name == "zero" || name == "too_many") {
        frame.resize(frame.size() - 4);
        Put32(frame, name == "zero" ? 0 : 2049);
    } else if (name == "marker") frame[frame.size() - 8] ^= 1;
    else if (name == "truncated") frame.pop_back();
    else if (name == "repeat") {
        Put32(frame, kPrefillLimit);
        Put32(frame, 1);
    } else if (name == "reversed") {
        std::rotate(frame.end() - 20, frame.end() - 8, frame.end());
    } else if (name == "repeat_memory") {
        const std::vector<uint8_t> copy(frame.end() - 20, frame.end() - 8);
        frame.insert(frame.end() - 8, copy.begin(), copy.end());
    } else throw std::invalid_argument("unknown Prefill protocol case");
    Reject([&] { DecodeCommand(frame); });
}

/**
 * 复用正式的状态池计划和加载预算，分别核对槽位需求、各池缺口和临时空间。
 * @param name 独立主机用例名，以字节为单位构造边界，不分配设备内存。
 */
void StateCapacity(const std::string &name) {
    ModelInfo model{};
    model.capacity.slots = 2;
    model.convolution = {3, 1};
    model.recurrent = {5, 3};
    const auto pools = StatePoolPlan::Plan(model);
    if (name == "state_double") {
        Check(pools.convolution == 7 && pools.recurrent == 13, "temporary storage scaled by slots");
    } else if (name == "state_single") {
        model.capacity.slots = 1;
        Check(StatePoolPlan::Plan(model).Additional({}) == 12, "wrong single slot capacity");
    } else if (name == "state_covered") {
        Check(!pools.Additional({4, 7, 13}), "charged resident pools twice");
    } else if (name == "state_short_conv") {
        Check(pools.Additional({4, 6, 14}) == 1, "recurrent storage covered missing convolution");
    } else if (name == "state_short_matrix") {
        Check(pools.Additional({4, 8, 12}) == 1, "convolution storage covered missing matrix");
    } else if (name == "state_no_slots") {
        model.capacity.slots = 0;
        Reject([&] { StatePoolPlan::Plan(model); });
    } else if (name == "state_overflow") {
        model.recurrent = {UINT64_MAX / 2, 2};
        Reject([&] { StatePoolPlan::Plan(model); });
    } else if (name == "state_total") {
        Reject([] { StatePoolPlan{UINT64_MAX, 1}.Additional({}); });
    } else if (name == "state_engine" || name == "state_free" || name == "state_exact") {
        BudgetDevice device;
        device.reading = {100, 100};
        if (name == "state_free") device.reading.total = 128;
        WorkerMemoryManager<BudgetDriver> manager{BudgetDriver{device}};
        const auto plan = manager.BeginLoad(4);
        // 已有 2 + 3 字节，两个池还需合计 15 字节，采样另占 4 字节。
        const CacheStorage storage{6, 2, 3};
        const auto weights = name == "state_engine" ? 61 : 60;
        device.reading.free = name == "state_free" ? 18 : 29;
        if (name == "state_exact") {
            manager.PlanRemaining(plan, weights, storage, pools);
            manager.Allocate(4);
            Check(!manager.RemainingBytes(), "unexpected budget after state reservation");
        } else {
            Reject([&] { manager.PlanRemaining(plan, weights, storage, pools); });
            Check(!manager.RemainingBytes() && !device.allocations, "infeasible plan published");
        }
    } else {
        throw std::runtime_error("unknown state capacity case");
    }
}

/**
 * 在预热、逐笔托管分配和发布之间改变设备余量，用正式管理器检查每张卡的独立预留。
 * @param name 只运行指定情形，每卡 8 字节托管、6 字节工作区、12 字节专用池缺口。
 */
void StartupReservation(const std::string &name) {
    using Manager = WorkerMemoryManager<BudgetDriver>;
    auto prepare = [](BudgetDevice &device, Manager &memory) {
        device.reading = {120, 128};
        auto plan = memory.BeginLoad(4);
        WarmupMemory sample{3, 128, 96, 12, 8, 4, 12};
        sample.batchScratch = 6;
        plan.RecordWarmup(sample, 4);
        device.reading.free = 96;
        memory.PlanRemaining(plan, 12, {8, 0, 0}, {4, 8});
        device.reading.free = 26;
        return plan;
    };

    BudgetDevice device;
    Manager memory{BudgetDriver{device}};
    const auto plan = prepare(device, memory);
    const auto before = memory.RemainingBytes();
    if (name == "reserve_first" || name == "reserve_overflow" || name == "reserve_overplan") {
        if (name == "reserve_first") --device.reading.free;
        Reject([&] { memory.AllocateForLoad(plan, name == "reserve_overflow" ? UINT64_MAX : 12,
                                            name == "reserve_overplan" ? 9 : 4); });
        Check(!device.allocations && memory.RemainingBytes() == before, "unauthorized first allocation");
        return;
    }

    const auto a = memory.AllocateForLoad(plan, 12, 4);
    if (name == "reserve_between" || name == "reserve_device" || name == "reserve_cards") {
        if (name == "reserve_device") --device.reading.total;
        else --device.reading.free;
        Reject([&] { memory.AllocateForLoad(plan, 12, 4); });
        Check(device.allocations == 1 && memory.AllocatedBytes() == 4, "second allocation changed balance");
        if (name == "reserve_cards") {
            BudgetDevice other;
            Manager peer{BudgetDriver{other}};
            auto second = prepare(other, peer);
            peer.AllocateForLoad(second, 12, 8);
            Check(peer.ConfirmLoad(second, 12).free == 18 && memory.AllocatedBytes() == 4,
                  "other device affected by local shortage");
        }
    } else if (name == "reserve_incomplete") {
        Reject([&] { memory.ConfirmLoad(plan, 12); });
    } else {
        const auto b = memory.AllocateForLoad(plan, 12, 4);
        if (name == "reserve_after") {
            --device.reading.free;
            Reject([&] { memory.ConfirmLoad(plan, 12); });
        } else if (name == "reserve_exact") {
            Check(memory.ConfirmLoad(plan, 12).free == 18 && memory.RemainingBytes() == before - 8,
                  "incorrect final reserve");
        } else {
            throw std::invalid_argument("unknown startup reservation check");
        }
        memory.Release(b);
    }
    memory.Release(a);
    Check(memory.RemainingBytes() == before && device.allocations == device.releases, "startup balance leak");
}

/**
 * 核对已落实的验证工作区从预留转为常驻后的各阶段额度。
 * @param name 每例在本卡规划 10 字节工作区，其中 6 字节在加载完成前已常驻。
 */
void StartupScratch(const std::string &name) {
    BudgetDevice device;
    device.reading = {120, 128};
    WorkerMemoryManager<BudgetDriver> memory{BudgetDriver{device}};
    auto plan = memory.BeginLoad(4);
    const bool graph = name == "scratch_graph" || name == "scratch_shrink";
    WarmupMemory sample{3, 128, 96, 12, 8, 4, 12};
    sample.batchScratch = graph ? 4 : 10;
    sample.residentScratch = graph ? 6 : 0;
    if (name == "scratch_overflow") {
        sample.residentScratch = UINT64_MAX;
        Reject([&] { plan.RecordWarmup(sample, 4); });
        Check(!plan.warmupKVLimit && plan.pending == 4, "mutated failed warmup");
        return;
    }

    plan.RecordWarmup(sample, 4);
    device.reading.free = 100;
    Check(plan.warmupKVLimit == 73 && plan.modelStorageLimit == 97 &&
          memory.KVBytes(plan, 12, 12, 8) == 73, "incorrect KV allocation before confirmation");
    if (name == "scratch_shrink" || name == "scratch_excess") {
        Reject([&] { plan.ConfirmScratch(graph ? 5 : 11); });
        Check(plan.batchScratch == sample.batchScratch && plan.residentScratch == sample.residentScratch &&
              plan.pending == 8 + sample.batchScratch, "mutated rejected workspace");
        return;
    }

    plan.ConfirmScratch(6);
    plan.ConfirmScratch(6);
    Check(plan.pending == 12 && plan.batchScratch == 4 && plan.residentScratch == 6 &&
          plan.modelStorageLimit == 97 && plan.warmupKVLimit == 73, "double charged workspace");
    if (name == "scratch_floor" || graph) {
        // 其他进程归还了显存，驱动增量低于本次分配下限。
        memory.PlanRemaining(plan, 12, {8, 6, 0}, {4, 8});
        Check(memory.RemainingBytes() == 71, "missing resident floor");
        return;
    }

    device.reading.free = 29;
    memory.PlanRemaining(plan, 12, {8, 0, 0}, {4, 8});
    Check(memory.RemainingBytes() == 8, "charged resident twice");
    if (name == "scratch_short") {
        device.reading.free = 23;
        Reject([&] { memory.AllocateForLoad(plan, 12, 4); });
        Check(!device.allocations, "ignored pending workspace");
        return;
    }
    if (name != "scratch_eager" && name != "scratch_late")
        throw std::invalid_argument("unknown workspace check");
    device.reading.free = 24;
    const auto result = memory.AllocateForLoad(plan, 12, 4);
    const auto sampling = memory.AllocateForLoad(plan, 12, 4);
    if (name == "scratch_late") {
        --device.reading.free;
        Reject([&] { memory.ConfirmLoad(plan, 12); });
    } else {
        Check(memory.ConfirmLoad(plan, 12).free == 16, "missing final workspace");
    }
    memory.Release(sampling);
    memory.Release(result);
}

/**
 * 用可变设备余量验证按卡计费，分别检查预算拒绝和驱动拒绝。
 * @param name 单个主机用例名称。失败时抛出异常交给检查器记录。
 */
void MemoryBudget(const std::string &name) {
    using Manager = WorkerMemoryManager<BudgetDriver>;
    BudgetDevice d;
    Manager m{BudgetDriver{d}};
    m.SetBudget(32);
    if (name == "memory_limit_exact") {
        const auto a = m.Allocate(12);
        const auto b = m.Allocate(20);
        Reject([&] { m.Allocate(1); });
        Check(m.RemainingBytes() == 0 && d.allocations == 2, "over budget allocation");
        m.Release(a);
        Check(m.RemainingBytes() == 12 && m.AllocatedBytes() == 20, "wrong partial refund");
        m.Release(b);
        Check(m.RemainingBytes() == 32 && d.reading.free == 64, "missing credit");
    } else if (name == "memory_limit_driver") {
        d.reading.free = 7;
        Reject([&] { m.Allocate(8); });
        Check(d.allocations == 0 && m.RemainingBytes() == 32, "free bytes ignored");
        m.Allocate(7);
        d.reading.free = 10;
        m.Allocate(10);
        auto s = m.Snapshot({});
        Check(s.deviceFree == 0 && s.managed == 17 && s.remaining == 15, "stale device free bytes");
    } else if (name == "memory_limit_cards") {
        BudgetDevice other;
        Manager b{BudgetDriver{other}};
        b.SetBudget(4);
        m.Allocate(16);
        const auto id = b.Allocate(4);
        Check(b.RemainingBytes() == 0 && m.RemainingBytes() == 16, "limits crossed devices");
        b.Release(id);
        Check(b.RemainingBytes() == 4 && d.reading.free == 48 && m.AllocatedBytes() == 16, "refund crossed devices");
    } else if (name == "memory_limit_resize") {
        m.Allocate(8);
        Reject([&] { m.SetBudget(7); });
        Check(m.RemainingBytes() == 24, "lost previous limit");
        m.SetBudget(8);
        Check(!m.RemainingBytes(), "budget reduction failed");
        m.SetBudget(40);
        Check(m.RemainingBytes() == 32, "budget increase reset usage");
    } else if (name == "memory_limit_zero") {
        Reject([&] { m.SetBudget(0); });
        Reject([&] { m.Allocate(0); });
        Check(!d.allocations && m.RemainingBytes() == 32, "accepted empty allocation");
    } else if (name == "memory_limit_recycle") {
        auto old = m.Allocate(8);
        auto address = m.Address(old);
        m.Release(old);
        auto next = m.Allocate(8);
        Check(old != next && address == m.Address(next), "expected new id for reused slot");
        Reject([&] { m.Release(old); });
        Reject([&] { m.Address(old); });
        Check(d.releases == 1 && m.RemainingBytes() == 24, "duplicate release");
    } else if (name == "memory_limit_failed") {
        d.failAllocate = true;
        Reject([&] { m.Allocate(12); });
        Check(d.allocations == 1 && !m.AllocatedBytes() && m.RemainingBytes() == 32, "failed allocation charged");
        d.failAllocate = false;
        m.Release(m.Allocate(32));
        Check(d.releases == 1 && m.RemainingBytes() == 32, "lost credit after retry");
    } else if (name == "memory_limit_isolated") {
        auto id = m.Allocate(8);
        d.failRelease = true;
        Reject([&] { m.Release(id); });
        d.failRelease = false;
        Reject([&] { m.Release(id); });
        Reject([&] { m.Allocate(8); });
        Reject([&] { m.Address(id); });
        Check(d.releases == 1 && !m.RemainingBytes() && m.AllocatedBytes() == 8, "unsafe credit on release failure");
    } else if (name == "memory_limit_device") {
        auto id = m.Allocate(4);
        d.bound = false;
        Reject([&] { m.Release(id); });
        Reject([&] { m.Allocate(4); });
        Check(!d.releases && d.allocations == 1 && m.RemainingBytes() == 28, "touched wrong device");
        d.bound = true;
        m.Release(id);
    } else if (name == "memory_limit_reading") {
        d.reading.free = 129;
        Reject([&] { m.Allocate(8); });
        d.reading = {};
        Reject([&] { m.Allocate(8); });
        Check(!d.allocations && !m.AllocatedBytes(), "invalid reading accepted");
    } else if (name == "memory_limit_overflow") {
        d.reading = {SIZE_MAX, SIZE_MAX};
        m.SetBudget(SIZE_MAX);
        m.Allocate(SIZE_MAX - 1);
        Reject([&] { m.Allocate(2); });
        m.Allocate(1);
        Check(d.allocations == 2 && m.AllocatedBytes() == SIZE_MAX && !m.RemainingBytes(), "budget wrapped");
    } else if (name == "memory_limit_startup") {
        constexpr size_t gib = size_t{1} << 30;
        d.reading = {24 * gib, 24 * gib};
        const auto plan = m.BeginLoad(4);
        d.reading.free -= 14 * gib;
        m.PlanRemaining(plan, 12 * gib, {gib, 0, 0}, {});
        Check(plan.engineLimit == 216 * gib / 10 && m.RemainingBytes() == 76 * gib / 10,
              "double counted safety margin or storage");
    } else if (name == "memory_limit_external") {
        d.reading = {20, 100};
        const auto plan = m.BeginLoad(4);
        Check(plan.engineLimit == 90 && plan.modelStorageLimit == 16, "wrong initial free or budget");
        d.reading.free = 5;
        m.PlanRemaining(plan, 15, {}, {});
        Reject([&] { m.Allocate(6); });
        m.Allocate(4);
        Check(d.allocations == 1 && m.RemainingBytes() == 71, "charged external occupancy");
    } else if (name == "memory_limit_floor") {
        const auto plan = m.BeginLoad(4);
        d.reading.free += 10;
        m.PlanRemaining(plan, 16, {8, 2, 4}, {});
        Check(m.RemainingBytes() == 85, "lost known resident minimum");
    } else if (name == "memory_limit_bounds") {
        const auto plan = m.BeginLoad(4);
        Reject([&] { m.PlanRemaining(plan, plan.modelStorageLimit + 1, {}, {}); });
        Reject([&] { m.PlanRemaining(plan, plan.modelStorageLimit, {1, 0, 0}, {}); });
        Reject([&] { m.PlanRemaining(plan, 12, {UINT64_MAX, 0, 0}, {}); });
        Check(!m.RemainingBytes() && !d.allocations, "budget published after invalid storage");
    } else if (name == "memory_limit_warmup") {
        d.reading = {100, 100};
        const auto plan = m.BeginLoad(4);
        d.reading.free = 8;
        Reject([&] { m.PlanRemaining(plan, 72, {}, {}); });
        Check(!m.RemainingBytes() && !d.allocations, "warmup exceeded engine budget");
    } else if (name == "memory_limit_reload") {
        auto id = m.Allocate(4);
        Reject([&] { m.BeginLoad(4); });
        m.Release(id);
        const auto plan = m.BeginLoad(4);
        ++d.reading.total;
        Reject([&] { m.PlanRemaining(plan, 12, {}, {}); });
        Check(!m.RemainingBytes() && !m.AllocatedBytes(), "reused stale budget");
    } else throw std::invalid_argument("unknown memory budget case");
}

/**
 * 对照旧资源帧检查显存统计的查询范围、消息完整性和容量边界。
 * @param name 主机用例名，不加载模型或启动设备进程。
 */
void MemoryProtocol(const std::string &name) {
    using namespace weaveinfer::distributed::protocol;
    ExecutorCommand plain{ExecutorOp::QueryState};
    auto cmd = plain;
    cmd.memoryStats = true;
    const auto query = DecodeCommand(EncodeCommand(cmd));
    Check(query.memoryStats && query.key == RequestKey{}, "missing memory query");
    ExecutorReply reply;
    reply.vocab = 4096;
    const auto legacy = EncodeReply(plain, reply);
    reply.memory = WorkerMemoryStats{8192, 1024, 4, 8000, {2048, 512, 4096}};
    auto frame = EncodeReply(query, reply);
    if (name == "memory_roundtrip") {
        auto result = DecodeReply(cmd, frame);
        Check(result.memory && result.memory->deviceTotal == 8192 && result.memory->deviceFree == 1024 &&
              result.memory->managed == 4 && result.memory->remaining == 8000 &&
              result.memory->storage.kvPool == 2048 && result.memory->storage.convolution == 512 &&
              result.memory->storage.recurrent == 4096, "memory layout changed");
    } else if (name == "memory_legacy") {
        Check(EncodeCommand(plain).size() == 28 && !DecodeCommand(EncodeCommand(plain)).memoryStats &&
              !DecodeReply(plain, legacy).memory, "unexpected legacy query extension");
    } else if (name == "memory_request") {
        cmd.key = {{1}, 1};
        Reject([&] { EncodeCommand(cmd); });
    } else if (name == "memory_marker") {
        auto bytes = EncodeCommand(cmd);
        bytes.back() ^= 1;
        Reject([&] { DecodeCommand(bytes); });
    } else if (name == "memory_batch") {
        auto item = Item({{1}, 1}, Phase::Prefill, 0, 1, 1);
        item.memoryStats = true;
        Reject([&] { EncodePlans({item}); });
    } else if (name == "memory_truncated") {
        frame.pop_back();
        Reject([&] { DecodeReply(cmd, frame); });
    } else if (name == "memory_missing") {
        Reject([&] { DecodeReply(cmd, legacy); });
    } else if (name == "memory_extra") {
        Reject([&] { DecodeReply(plain, frame); });
    } else if (name == "memory_overflow") {
        std::fill(frame.end() - 8, frame.end(), 0xff);
        Reject([&] { DecodeReply(cmd, frame); });
    } else if (name == "memory_budget") {
        reply.memory->remaining = 8189;
        Reject([&] { EncodeReply(cmd, reply); });
    } else if (name == "memory_free") {
        reply.memory->deviceFree = 8193;
        Reject([&] { EncodeReply(cmd, reply); });
    } else throw std::invalid_argument("unknown memory protocol case");
}

/**
 * 对照两项本卡活动记录，验证成功查询、操作级未命中、账目冲突和畸形应答。
 * @param name 单个主机用例名。协议损坏不得按可恢复的查询错误处理。
 */
void QuerySnapshot(const std::string &name) {
    using namespace sync_worker;
    using namespace protocol;
    const RequestKey a{{1}, 2}, b{{2}, 1};
    ActiveRequests active;
    active.emplace(a.uuid, ActiveRequest{{a, 11, 0, {1, 1, 0}}, 128, 0});
    active.emplace(b.uuid, ActiveRequest{{b, 12, 0, {2, 1, 0}}, 129, 7});
    StateSnapshot snapshot{true, RequestProgress{a, 128}, ResourceUsage{1, 1, 0}};
    ExecutorCommand cmd{ExecutorOp::QueryState, a};
    const auto missing = ExecutorCode::REQUEST_NOT_FOUND;
    const auto stale = ExecutorCode::GENERATION_MISMATCH;
    if (name == "query_hit") {
        Check(!CheckRequestQuery(active, a, snapshot), "valid query rejected");
        ExecutorReply reply{512};
        reply.computed = snapshot.request->tokens;
        reply.usage = *snapshot.usage;
        const auto state = DecodeReply(DecodeCommand(EncodeCommand(cmd)), EncodeReply(cmd, reply));
        Check(state.computed == 128 && state.usage.pages == 1 && state.usage.slots == 1, "query scope changed");
    } else if (name == "query_missing" || name == "query_stale") {
        const auto code = name == "query_missing" ? missing : stale;
        cmd.key = code == missing ? RequestKey{{3}, 1} : RequestKey{a.uuid, 1};
        const ExecutorError error{code, ErrorScope::Operation, "query"};
        Check(CheckRequestQuery(active, cmd.key, error) == code, "wrong query classification");
        try {
            DecodeReply(cmd, EncodeQueryError(cmd, code));
            throw std::runtime_error("missing request reported as success");
        } catch (const RequestQueryError &failure) {
            Check(failure.key == cmd.key && failure.code == code, "lost query identity");
        }
    } else if (name == "query_wrong_owner" || name == "query_dirty" || name == "query_missing_live") {
        if (name == "query_wrong_owner") snapshot.request->key = b;
        else if (name == "query_dirty") snapshot.usage->pages = 2;
        Result<StateSnapshot> result = snapshot;
        if (name == "query_missing_live") result = ExecutorError{missing, ErrorScope::Operation, "query"};
        Reject([&] { CheckRequestQuery(active, a, result); });
    } else if (name == "query_slot") {
        Reject([&] { DecodeReply(cmd, EncodeReply(cmd, ExecutorReply{512})); });
    } else if (name == "query_scope") {
        const ExecutorError error{missing, ErrorScope::Worker, "isolated worker"};
        try {
            CheckRequestQuery(active, {{3}, 1}, error);
        } catch (const std::runtime_error &failure) {
            Check(std::string(failure.what()).find("scope=Worker isolated worker") != std::string::npos,
                  "lost worker failure scope");
            return;
        }
        throw std::runtime_error("worker failure treated as query miss");
    } else {
        auto bytes = EncodeQueryError(cmd, missing);
        if (name == "query_suffix") bytes.push_back(0);
        else if (name == "query_identity") cmd.key = b;
        else if (name == "query_wrong_code") bytes[bytes.size() - 4] = 3;
        else if (name == "query_short") bytes.pop_back();
        else throw std::invalid_argument("unknown query case");
        try {
            DecodeReply(cmd, bytes);
        } catch (const RequestQueryError &) {
            throw std::runtime_error("corruption treated as query miss");
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("accepted malformed query response");
    }
    Check(active.size() == 2 && active.at(a.uuid).computed == 128 && active.at(a.uuid).sample == 0 &&
          active.at(b.uuid).computed == 129 && active.at(b.uuid).sample == 7, "query mutated requests");
}

/**
 * 要求正式进程组只向调用方报告未命中，后续查询和推理必须仍可执行。
 * @param group 当前模型所在的单卡进程组。
 * @param key 本次指定查询的 UUID 与代次。
 * @param expected 只允许预期的查无记录或代次不符，其他错误继续上抛。
 */
void ExpectQueryError(ProcessGroup &group, RequestKey key, ExecutorCode expected) {
    try {
        group.ExecuteModel({ExecutorOp::QueryState, key});
    } catch (const RequestQueryError &error) {
        Check(error.code == expected && error.key == key, "incorrect query failure identity");
        std::cout << "QWEN35_QUERY " << int(key.uuid.front()) << ' ' << key.generation << ' '
                  << (error.code == ExecutorCode::REQUEST_NOT_FOUND ? "missing" : "mismatch") << '\n';
        return;
    }
    throw std::runtime_error("unexpected active request");
}

/**
 * 单卡实际分配两份上下文，在第一份抢占并重算时让另一份继续解码。
 * @param group 已加载双槽模型的正式进程组。
 * @param out 按提交顺序保留代次、位置、生成步、采样结果和相同分数行的参考 ID。
 * @param memory 仅显存验收时写入各边界的独立快照。
 * @param random 正温度专项使用独立于 Worker 的连续随机流，抢占后不重建参考流。
 */
void ExerciseReentry(ProcessGroup &group, std::ofstream &out, std::ostream *memory, bool random) {
    RequestLifecycle a({1}, 1, 129), b({2}, 1, 130);
    const SamplingParameters firstParams{random ? 1.5 : 0.0, 3, std::nextafter(0.5, 1.0), UINT32_MAX};
    const SamplingParameters peerParams{random ? 0.75 : 0.0, 17, 0.875, 0};
    RequestSamplingStream firstStream(firstParams.seed), peerStream(peerParams.seed);
    auto parameters = [&](const RequestLifecycle &request) {
        if (memory) return SamplingParameters{};
        return &request == &a ? firstParams : peerParams;
    };

    auto open = [&](RequestLifecycle &request, const std::vector<uint32_t> &history) {
        request.Admit();
        std::vector<uint32_t> prompt(request.PrefillEnd() - history.size());
        std::iota(prompt.begin(), prompt.end(), 1000u * request.Key().uuid.front());
        const auto init = PlanGenerationBegin(request, prompt, history, 132, parameters(request));
        request.AllocationSubmitted(init.key, 0);
        const auto reply = group.ExecuteModel(init);
        Check(!reply.computed && reply.usage.slots == 1 && !reply.usage.pages, "dirty reentry context");
        request.Allocated(init.key, 0);
    };
    auto step = [&](RequestLifecycle &request, uint32_t chunk) {
        const auto plan = PlanGenerationStep(request, chunk, true);
        request.Execute(plan.key, 0, plan.phase);
        request.Submitted(plan);
        const auto reply = group.ExecuteModel(plan);
        Check(request.ForwardCompleted(plan, reply.computed), "duplicate forward");
        int reference = -1;
        if (plan.step) {
            Check(!reply.logits.empty(), "missing sampled logits");
            auto &stream = &request == &a ? firstStream : peerStream;
            reference = random ? int(SampleCpuRow(reply.logits, parameters(request), stream.Draw(plan.step)))
                               : int(std::max_element(reply.logits.begin(), reply.logits.end()) - reply.logits.begin());
            Check(request.Sampled(plan.key, plan.step), "duplicate sample");
        }
        out << int(plan.key.uuid.front()) << ' ' << plan.key.generation << ' ' << reply.computed
            << ' ' << plan.step << ' ' << reply.token << ' ' << reference << std::endl;
        Check(plan.step ? reply.token == uint32_t(reference) : !reply.token, "incorrect worker sample");
        return reply.token;
    };
    auto usage = [&](uint64_t slots, uint64_t pages) {
        ExecutorCommand query{ExecutorOp::QueryState};
        query.memoryStats = memory != nullptr;
        const auto state = group.ExecuteModel(query);
        Check(state.usage.slots == slots && state.usage.pages == pages, "unexpected TP1 resource usage");
        if (memory) {
            const auto &m = state.memory.value();
            *memory << slots << ' ' << pages << ' ' << m.deviceTotal << ' ' << m.deviceFree << ' '
                    << m.managed << ' ' << m.remaining << ' ' << m.storage.kvPool << ' '
                    << m.storage.convolution << ' ' << m.storage.recurrent << std::endl;
        }
    };

    a.Enqueue();
    b.Enqueue();
    open(a, {});
    open(b, {});
    if (memory) usage(2, 0);
    const auto first = step(a, 129);
    if (memory) usage(2, 2);
    step(b, 130);
    usage(2, 4);
    a.Preempt(a.Key());
    const auto old = a.PlanPreemptRelease();
    ReleasePreemptedAllocation(group, a);
    Check(a.Status() == RequestLifecycle::State::Waiting && a.Counts().generated == 1 &&
          a.ResourceAt(0) == RequestLifecycle::Resource::Released, "lost preempted request");
    usage(1, 2);
    step(b, 1);

    open(a, {first});
    if (memory) usage(2, 2);
    step(a, 128);
    ExpectQueryError(group, old.key, ExecutorCode::GENERATION_MISMATCH);
    Check(group.ExecuteModel({ExecutorOp::QueryState, a.Key()}).computed == 128, "stale query changed new request");
    group.ExecuteModel(old);
    usage(2, 3);
    step(a, 2);
    usage(2, 4);
    step(a, 1);
    // B 暂缓期间 A 完成重算和续算。再次提交 B，检查它仍使用自己的原代及第三步。
    if (!memory) step(b, 1);
    for (const auto key : {a.Key(), b.Key()}) {
        ExecutorCommand end{ExecutorOp::EndRequest, key};
        end.reason = FinishReason::LENGTH;
        group.ExecuteModel(end);
    }
    usage(0, 0);
    if (memory) {
        // 在首次计算前取消，检查已归还的常驻槽既不携带逻辑进度，也不会被提前释放。
        const RequestKey key{{3}, 1};
        ExecutorCommand begin{ExecutorOp::BeginRequest, key};
        begin.capacity = 3;
        begin.prompt = {1000, 1001};
        Check(!group.ExecuteModel(begin).computed, "new owner inherited progress");
        usage(1, 0);
        ExecutorCommand cancel{ExecutorOp::EndRequest, key};
        cancel.reason = FinishReason::CANCELLED;
        group.ExecuteModel(cancel);
        usage(0, 0);
    }
}

/**
 * 核对单卡共享前缀实验中每个阶段的物理页和实际线性状态字节数。
 * @param group 本次验收独占的已加载进程组。
 * @param stage 输出记录的稳定名称。
 * @param slots 正在使用的请求槽位数。
 * @param pages 所有活动请求去重后持有的 KV 页数，排除零引用索引。
 * 将实际存储量写入标准输出，供脚本按模型布局校验快照与私有状态的份数。
 */
void SharedUsage(ProcessGroup &group, const char *stage, uint32_t slots, uint32_t pages) {
    ExecutorCommand query{ExecutorOp::QueryState};
    query.memoryStats = true;
    const auto state = group.ExecuteModel(query);
    Check(state.memory && state.usage.slots == slots && state.usage.pages == pages, "incorrect physical prefix usage");
    const auto &storage = state.memory->storage;
    std::cout << "QWEN35_SHARED " << stage << ' ' << state.usage.slots << ' ' << state.usage.pages << ' '
              << storage.kvPool << ' ' << storage.convolution << ' ' << storage.recurrent << '\n';
}

/**
 * 在相同请求上逐次改变 MTP 候选数，记录验证租约归还后的本卡存储。
 * 按实际接受的前缀推进生成位置。缺少任何一步结果或统计时立即终止。
 * @param group 已加载稠密模型及四候选预测层的单卡进程组。
 * @param out 每行保存本轮候选数、已计算位置、逻辑占用及七项显存读数。
 * @param vocab 加载确认的词表大小，用来检查实际生成结果。
 */
void ExerciseMtpMemory(ProcessGroup &group, std::ostream &out, uint32_t vocab) {
    auto snapshot = [&](uint32_t count, uint32_t position) {
        ExecutorCommand query{ExecutorOp::QueryState};
        query.memoryStats = true;
        const auto state = group.QueryWorker(0, query);
        Check(state.computed == position, "inconsistent MTP cache position");
        const auto &m = state.memory.value();
        out << count << ' ' << position << ' ' << state.usage.slots << ' ' << state.usage.pages << ' '
            << m.deviceTotal << ' ' << m.deviceFree << ' ' << m.managed << ' ' << m.remaining << ' '
            << m.storage.kvPool << ' ' << m.storage.convolution << ' ' << m.storage.recurrent << std::endl;
    };

    snapshot(0, 0);
    const RequestKey key{{1}, 1};
    ExecutorCommand begin{ExecutorOp::BeginRequest, key};
    begin.capacity = 32;
    begin.prompt = {1000, 1001};
    begin.guard.emplace();
    group.ExecuteModel(begin);
    const auto first = group.ExecuteModel(Item(key, Phase::Prefill, 0, 2, 1));
    Check(first.computed == 2 && first.nextDraftLimit == 4 && first.token < vocab, "missing MTP prefill");
    auto position = first.computed;
    snapshot(0, position);

    // 两个提示词完成后生成第一项。每次验证保留的输出数等于已计算位置增量。
    for (uint32_t count : {1u, 4u, 2u}) {
        auto step = Item(key, Phase::Decode, position, count + 1, position);
        step.draftCount = count;
        const auto results = group.ExecuteModelBatch({step});
        Check(results.size() == 1 && results.front().ValidVerification(step) &&
              results.front().nextDraftLimit == 4 && results.front().vocab == vocab, "invalid MTP verification");
        position = results.front().computed;
        snapshot(count, position);
    }

    ExecutorCommand end{ExecutorOp::EndRequest, key};
    end.reason = FinishReason::LENGTH;
    group.ExecuteModel(end);
    snapshot(0, 0);
}

/**
 * 运行多请求交替序列。多卡直接使用各卡进度回执，逐项额外查询只用于单卡验收。
 * @param worker 已有正式 Worker 的路径。
 * @param model 稠密 FP16 模型目录。
 * @param path 由检查器独占的逐项进度和采样 ID 文件。
 * @param compare 开启时扩缩批次，再在同一 Worker 上逐请求单独运行相同的分块计划。
 * @param exitMode 非空时检查同批成员在两次提交之间结束、取消或计划参数出错。
 * @param shared 预先由独立请求发布快照，使两个请求实际领取同一整页。
 * @param draws 四行图和设备映射专项使用独立随机流，第二个请求保持贪心以检查混合采样。
 * @param world 普通 TP 组的卡数，默认单卡。多卡用于设备结果映射、四行图和整批回退验收。
 */
void Exercise(const char *worker, const char *model, const char *path, bool compare = false,
              const std::string &exitMode = "", bool shared = false, bool draws = false,
              size_t world = 1) {
    ProcessGroup group;
    ProcessGroupOptions options;
    options.workerPath = worker;
    options.devices.resize(world);
    std::iota(options.devices.begin(), options.devices.end(), 0);
    options.pageSize = 128;
    options.cacheTokens = 2048;
    options.operationTimeoutMs = 300000;
    const bool four = exitMode == "padded_four" || exitMode == "exact_four";
    const uint32_t fallback = exitMode == "graph_three" || exitMode == "eager_three" ? 3u :
                              exitMode == "graph_five" || exitMode == "eager_five" ? 5u : 0u;
    const bool mtpMemory = exitMode == "mtp_memory_graph" || exitMode == "mtp_memory_eager";
    options.cudaGraph = four || exitMode == "mtp_memory_graph" || exitMode == "graph_pair" ||
                        exitMode == "graph_three" || exitMode == "graph_five";
    options.graphPadding = exitMode != "exact_four" && fallback != 3;
    group.Start(options);
    ExecutorCommand load{ExecutorOp::LoadModel};
    load.modelDir = model;
    load.modelType = "qwen3_5";
    load.requestSlots = fallback ? 5 : (four ? 4 : (exitMode == "tp_mapping" ? 3 : 2));
    if (mtpMemory) load.mtp = 4;
    if (shared) load.prefix = PrefixOptions{128, 0};
    const auto loaded = group.ExecuteModel(load);
    const auto vocab = loaded.vocab;
    Check(vocab > 3500, "test prompt exceeds vocabulary");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    if (mtpMemory) {
        ExerciseMtpMemory(group, out, vocab);
        group.ExecuteModel({ExecutorOp::UnloadModel});
        group.Stop();
        out.close();
        return;
    }
    if (exitMode == "preempt" || exitMode == "memory" || exitMode == "random_reentry") {
        std::ofstream memory;
        if (exitMode == "memory") {
            memory.exceptions(std::ios::badbit | std::ios::failbit);
            memory.open(std::string(path) + ".memory");
        }
        ExerciseReentry(group, out, memory.is_open() ? &memory : nullptr, exitMode == "random_reentry");
        if (memory.is_open()) memory.close();
        group.ExecuteModel({ExecutorOp::UnloadModel});
        group.Stop();
        out.close();
        return;
    }

    auto begin = [&](RequestKey key, uint32_t first, size_t length) {
        ExecutorCommand cmd{ExecutorOp::BeginRequest, key};
        cmd.capacity = exitMode == "kv_budget" ? 1025 : 132;
        cmd.prompt.resize(length);
        std::iota(cmd.prompt.begin(), cmd.prompt.end(), first);
        // 常规换序验收保持未过滤的贪心语义，独立执行与混排的相同输入使用相同种子。
        if (compare) cmd.sampling.seed = first == 1000 ? 0u : (first == 2000 ? 17u : UINT32_MAX);
        if (draws && key.uuid.front() != 2)
            cmd.sampling = {0.75, 32, 0.875, uint32_t(key.uuid.front()) * 17u};
        if (!four && !fallback && !exitMode.empty() && exitMode != "kv_budget" &&
            exitMode != "tp_mapping" && key.uuid.front() == 1) cmd.prompt.back() = 2000;
        if (shared) {
            cmd.restoreLimit = 128;
            cmd.restorePages = 1;
        }
        const auto reply = group.ExecuteModel(cmd);
        const auto tag = key.uuid.front();
        const bool hit = shared && (tag == 1 || tag == 2 || tag == 5);
        const bool reused = shared && (tag == 2 || tag == 5);
        Check(reply.computed == (hit ? 128u : 0u) && reply.usage.pages == uint64_t(hit) &&
              reply.sharedPages == uint32_t(reused) && reply.usage.slots == 1, "unexpected initial prefix");
        if (reused) {
            const RequestKey source{{uint8_t(tag == 2 ? 1 : 2)}, 1};
            Check(reply.sharedWith == std::vector<RequestKey>{source}, "wrong live prefix source");
        } else Check(reply.sharedWith.empty(), "unexpected live prefix source");
    };
    auto end = [&](RequestKey key) {
        ExecutorCommand cmd{ExecutorOp::EndRequest, key};
        cmd.reason = (compare || !exitMode.empty()) ? FinishReason::LENGTH : FinishReason::CANCELLED;
        group.ExecuteModel(cmd);
    };
    auto usage = [&](uint32_t slots, uint32_t pages) {
        if (world > 1 && slots) return;
        for (size_t rank = 0; rank < world; ++rank) {
            const auto state = group.QueryWorker(rank, {ExecutorOp::QueryState});
            Check(state.usage.slots == slots && state.usage.pages == pages, "wrong aggregate usage");
        }
    };
    auto batch = [&](const std::vector<ExecutorCommand> &plan) {
        const auto replies = group.ExecuteModelBatch(plan);
        Check(replies.size() == plan.size(), "wrong reply count");
        for (size_t i = 0; i < plan.size(); ++i) {
            const auto &item = plan[i];
            const auto &reply = replies[i];
            Check(reply.computed == item.start + item.count && reply.usage.pages == (reply.computed + 127) / 128 &&
                  reply.usage.slots == 1 && reply.vocab == vocab && reply.token < vocab, "wrong request progress");
            if (world == 1) {
                const auto state = group.ExecuteModel({ExecutorOp::QueryState, item.key});
                Check(state.computed == reply.computed && state.usage.pages == reply.usage.pages &&
                      state.usage.slots == 1, "wrong request state");
            } else {
                Check(reply.HasUsageFrom(world), "missing or inconsistent rank usage");
            }
            out << int(item.key.uuid.front()) << ' ' << item.key.generation << ' ' << reply.computed
                << ' ' << reply.token << '\n';
        }
        out.flush();
    };

    if (exitMode == "tp_mapping") {
        // 批内次序不等于本卡槽位。先跳过 B，再让 B 单独续算，最后以同一 UUID 的新代复用 A 的槽。
        const RequestKey a{{1}, 1}, b{{2}, 1}, c{{3}, 1}, again{{1}, 2};
        begin(a, 1000, 3);
        begin(b, 2000, 4);
        begin(c, 3000, 5);
        batch({Item(a, Phase::Prefill, 0, 3, 1), Item(b, Phase::Prefill, 0, 4, 1),
               Item(c, Phase::Prefill, 0, 5, 1)});
        batch({Item(c, Phase::Decode, 5, 1, 2), Item(a, Phase::Decode, 3, 1, 2)});
        batch({Item(b, Phase::Decode, 4, 1, 2)});
        batch({Item(a, Phase::Decode, 4, 1, 3), Item(c, Phase::Decode, 6, 1, 3),
               Item(b, Phase::Decode, 5, 1, 3)});

        end(a);
        begin(again, 1500, 6);
        end(a);
        batch({Item(again, Phase::Prefill, 0, 6, 1), Item(b, Phase::Decode, 6, 1, 4)});
        batch({Item(c, Phase::Decode, 7, 1, 4), Item(again, Phase::Decode, 6, 1, 2)});
        end(b);
        end(c);
        end(again);
        usage(0, 0);
        group.ExecuteModel({ExecutorOp::UnloadModel});
        group.Stop();
        out.close();
        return;
    }

    if (fallback) {
        // 两种模式使用同一请求、相同顺序和实际设备采样槽。两个 Decode 批次均无匹配图。
        const auto graphs = DecodeGraphs::Read(loaded.enabled, load.requestSlots, options.graphPadding);
        Check(options.cudaGraph ? graphs.Supports(4, 4) : graphs.Empty(), "unexpected fallback graph set");
        std::vector<ExecutorCommand> prefill, reverse, forward;
        for (uint32_t n = 1; n <= fallback; ++n) {
            const RequestKey key{{uint8_t(n)}, 1};
            begin(key, n * 100, n + 1);
            prefill.push_back(Item(key, Phase::Prefill, 0, n + 1, 1));
            reverse.push_back(Item(key, Phase::Decode, n + 1, 1, 2));
            forward.push_back(Item(key, Phase::Decode, n + 2, 1, 3));
        }
        std::reverse(reverse.begin(), reverse.end());
        Check(!graphs.Select(reverse) && !graphs.Select(forward), "unexpected graph selected before dispatch");
        batch(prefill);
        batch(reverse);
        batch(forward);
        for (const auto &cmd : forward) end(cmd.key);
        usage(0, 0);
        group.ExecuteModel({ExecutorOp::UnloadModel});
        group.Stop();
        Check(group.LastError().empty() && group.Workers().empty(), "fallback shutdown failed");
        out.close();
        return;
    }

    if (four) {
        const auto graphs = DecodeGraphs::Read(loaded.enabled, load.requestSlots);
        Check(graphs.Supports(4, 4) && graphs.Supports(3, 4) == options.graphPadding,
              "wrong four-row graph capabilities or insufficient padding capacity");
        const RequestKey a{{1}, 1}, b{{2}, 1}, c{{3}, 1}, d{{4}, 1}, e{{5}, 1};
        begin(a, 100, 127);
        begin(b, 200, 128);
        begin(c, 300, 126);
        begin(d, 400, 125);
        batch({Item(a, Phase::Prefill, 0, 127, 1), Item(b, Phase::Prefill, 0, 128, 1),
               Item(c, Phase::Prefill, 0, 126, 1), Item(d, Phase::Prefill, 0, 125, 1)});
        usage(4, 4);
        batch({Item(a, Phase::Decode, 127, 1, 2), Item(b, Phase::Decode, 128, 1, 2),
               Item(c, Phase::Decode, 126, 1, 2), Item(d, Phase::Decode, 125, 1, 2)});
        end(d);
        usage(3, 4);
        batch({Item(c, Phase::Decode, 127, 1, 3), Item(a, Phase::Decode, 128, 1, 3),
               Item(b, Phase::Decode, 129, 1, 3)});
        usage(3, 5);
        begin(e, 500, 128);
        batch({Item(e, Phase::Prefill, 0, 128, 1)});
        batch({Item(b, Phase::Decode, 130, 1, 4), Item(c, Phase::Decode, 128, 1, 4),
               Item(a, Phase::Decode, 129, 1, 4), Item(e, Phase::Decode, 128, 1, 2)});
        usage(4, 8);
        for (auto key : {a, b, c, e}) end(key);
        usage(0, 0);
        group.ExecuteModel({ExecutorOp::UnloadModel});
        group.Stop();
        out.close();
        return;
    }
    if (exitMode == "graph_pair" || exitMode == "eager_pair") {
        const auto graphs = DecodeGraphs::Read(loaded.enabled, load.requestSlots);
        Check(graphs.Supports(1, 1) == options.cudaGraph && graphs.Supports(2, 2) == options.cudaGraph,
              "wrong two-row graph capabilities");
        const RequestKey a{{1}, 1}, b{{2}, 1};
        begin(a, 1000, 127);
        begin(b, 2000, 128);
        batch({Item(a, Phase::Prefill, 0, 127, 1), Item(b, Phase::Prefill, 0, 128, 1)});
        usage(2, 2);
        batch({Item(b, Phase::Decode, 128, 1, 2), Item(a, Phase::Decode, 127, 1, 2)});
        usage(2, 3);
        batch({Item(a, Phase::Decode, 128, 1, 3), Item(b, Phase::Decode, 129, 1, 3)});
        usage(2, 4);
        end(a);
        usage(1, 2);
        batch({Item(b, Phase::Decode, 130, 1, 4)});
        end(b);
        usage(0, 0);
        group.ExecuteModel({ExecutorOp::UnloadModel});
        group.Stop();
        out.close();
        return;
    }
    if (exitMode == "kv_budget") {
        Check(loaded.kvPages >= 18, "device test needs at least 18 pages per pool");
        const RequestKey a{{1}, 1}, b{{2}, 1};
        begin(a, 1000, 1024);
        begin(b, 2000, 1024);
        batch({Item(a, Phase::Prefill, 0, 512, 0), Item(b, Phase::Prefill, 0, 512, 0)});
        usage(2, 8);
        batch({Item(b, Phase::Prefill, 512, 512, 1), Item(a, Phase::Prefill, 512, 512, 1)});
        usage(2, 16);
        batch({Item(a, Phase::Decode, 1024, 1, 2), Item(b, Phase::Decode, 1024, 1, 2)});
        usage(2, 18);
        end(a);
        usage(1, 9);
        end(b);
        usage(0, 0);
        std::cout << "QWEN35_KV_PAGES " << loaded.kvPages << '\n';
        group.ExecuteModel({ExecutorOp::UnloadModel});
        group.Stop();
        out.close();
        return;
    }
    if (!exitMode.empty()) {
        // A、B 的首个完整页输入相同。仅显式共享组先建立独立的可复用前缀。
        const RequestKey a{{1}, 1}, b{{2}, 1}, solo{{3}, 1};
        Check(exitMode == "length" || exitMode == "cancel" || exitMode == "error", "invalid peer exit");
        const auto reason = exitMode == "length" ? FinishReason::LENGTH :
                            exitMode == "cancel" ? FinishReason::CANCELLED : FinishReason::ERROR;
        if (shared) {
            const RequestKey seed{{4}, 1};
            begin(seed, 1000, 129);
            batch({Item(seed, Phase::Prefill, 0, 128, 0)});
            ExecutorCommand stop{ExecutorOp::EndRequest, seed};
            stop.reason = FinishReason::CANCELLED;
            Check(!group.ExecuteModel(stop).sharedPages, "unexpected seed references");
            SharedUsage(group, "seed", 0, 0);
        }
        begin(a, 1000, 129);
        begin(b, 1000, 130);
        if (shared) SharedUsage(group, "restored", 2, 1);
        else batch({Item(a, Phase::Prefill, 0, 128, 0), Item(b, Phase::Prefill, 0, 128, 0)});
        batch({Item(b, Phase::Prefill, 128, 2, 1), Item(a, Phase::Prefill, 128, 1, 1)});
        if (shared) SharedUsage(group, "suffix", 2, 3);
        else usage(2, 4);
        ExpectQueryError(group, {b.uuid, 2}, ExecutorCode::GENERATION_MISMATCH);
        const auto current = group.ExecuteModel({ExecutorOp::QueryState, {b.uuid, 0}});
        Check(current.computed == 130 && current.usage.slots == 1 && current.usage.pages == 2,
              "UUID query returned wrong state");

        if (reason == FinishReason::ERROR) {
            try {
                group.ExecuteModelBatch({Item(b, Phase::Decode, 130, 1, 2), Item(a, Phase::Decode, 129, 0, 2)});
                throw std::runtime_error("accepted invalid peer plan");
            } catch (const RequestPlanError &error) {
                Check(error.key == a, "wrong failed request");
                std::cout << "QWEN35_PEER_REJECTED 1 1\n";
            }
            Check(group.ExecuteModel({ExecutorOp::QueryState, a}).computed == 129, "invalid plan advanced A");
        }
        ExecutorCommand finish{ExecutorOp::EndRequest, a};
        finish.reason = reason;
        Check(group.ExecuteModel(finish).sharedPages == uint32_t(shared), "wrong detached references");
        Check(!group.ExecuteModel(finish).sharedPages, "duplicate detachment");
        ExpectQueryError(group, a, ExecutorCode::REQUEST_NOT_FOUND);
        usage(1, 2);
        const auto peer = group.ExecuteModel({ExecutorOp::QueryState, b});
        Check(peer.computed == 130 && peer.usage.pages == 2 && peer.usage.slots == 1, "peer state changed");
        std::cout << "QWEN35_QUERY 2 1 live " << peer.computed << ' ' << peer.usage.slots << ' '
                  << peer.usage.pages << '\n';

        if (shared) {
            SharedUsage(group, "retired", 1, 2);
            // 双方均已写入私有后缀，再次领取，逐层核对最初发布的快照未变。
            const RequestKey probe{{5}, 1};
            begin(probe, 1000, 129);
            SharedUsage(group, "probe", 2, 2);
            ExecutorCommand stop{ExecutorOp::EndRequest, probe};
            stop.reason = FinishReason::CANCELLED;
            Check(group.ExecuteModel(stop).sharedPages == 1, "probe did not share live prefix");
            const auto cleared = group.ExecuteModel({ExecutorOp::ClearCache});
            Check(cleared.usage.slots == 1 && cleared.usage.pages == 2, "clear lost active pages");
            SharedUsage(group, "cleared", 1, 2);
        }
        batch({Item(b, Phase::Decode, 130, 1, 2)});
        batch({Item(b, Phase::Decode, 131, 1, 3)});
        end(b);
        usage(0, 0);
        if (shared) SharedUsage(group, "released", 0, 0);

        begin(solo, 1000, 130);
        batch({Item(solo, Phase::Prefill, 0, 128, 0)});
        batch({Item(solo, Phase::Prefill, 128, 2, 1)});
        batch({Item(solo, Phase::Decode, 130, 1, 2)});
        batch({Item(solo, Phase::Decode, 131, 1, 3)});
        end(solo);
        usage(0, 0);
        group.ExecuteModel({ExecutorOp::UnloadModel});
        group.Stop();
        out.close();
        return;
    }

    const RequestKey a{{1}, 1}, b{{2}, 1}, again{{1}, 2};
    begin(a, 1000, 127);
    if (compare) {
        batch({Item(a, Phase::Prefill, 0, 127, 1)});
        begin(b, 2000, 128);
        batch({Item(b, Phase::Prefill, 0, 64, 0), Item(a, Phase::Decode, 127, 1, 2)});
        batch({Item(a, Phase::Decode, 128, 1, 3), Item(b, Phase::Prefill, 64, 64, 1)});
        usage(2, 3);
        end(a);
        usage(1, 1);
        batch({Item(b, Phase::Decode, 128, 1, 2)});
    } else {
        begin(b, 2000, 128);
        batch({Item(a, Phase::Prefill, 0, 127, 1), Item(b, Phase::Prefill, 0, 64, 0)});
        batch({Item(b, Phase::Prefill, 64, 64, 1), Item(a, Phase::Decode, 127, 1, 2)});
        batch({Item(a, Phase::Decode, 128, 1, 3), Item(b, Phase::Decode, 128, 1, 2)});
        usage(2, 4);
        end(a);
    }
    usage(1, 2);
    begin(again, 3000, 127);
    end(a);
    usage(2, 2);
    batch({Item(b, Phase::Decode, 129, 1, 3), Item(again, Phase::Prefill, 0, 127, 1)});
    end(b);
    usage(1, 1);
    batch({Item(again, Phase::Decode, 127, 1, 2)});
    end(again);
    usage(0, 0);
    if (compare) {
        for (uint8_t tag : {4, 5, 6}) {
            const RequestKey solo{{tag}, 1};
            const uint32_t length = tag == 5 ? 128 : 127;
            begin(solo, (tag - 3) * 1000, length);
            if (tag == 5) {
                batch({Item(solo, Phase::Prefill, 0, 64, 0)});
                batch({Item(solo, Phase::Prefill, 64, 64, 1)});
            } else {
                batch({Item(solo, Phase::Prefill, 0, length, 1)});
            }
            batch({Item(solo, Phase::Decode, length, 1, 2)});
            if (tag != 6) batch({Item(solo, Phase::Decode, length + 1, 1, 3)});
            end(solo);
            usage(0, 0);
        }
    }
    group.ExecuteModel({ExecutorOp::UnloadModel});
    group.Stop();
    out.close();
}
/**
 * 验证图回放的进度提交边界。禁止在同批后续行失败时保留已更新的首行。
 * @param name 当前独立的主机检查项，不执行设备计算。
 */
void GraphProgress(const std::string &name) {
    using Position = qwen35::CachePosition;
    using Write = weaveinfer::Qwen35CacheProgress::Write;
    Position a, b;
    a.Restore(127);
    b.Restore(name == "overflow" ? UINT32_MAX : 128);
    bool entered = false;
    auto step = [&](auto &writes) {
        entered = true;
        Check(!a.UsableAt(127) && !b.UsableAt(128), "batch write allowed stale access");
        writes.Record(0, Write::KV, 1);
        writes.Record(1, Write::Conv, 1);
        if (name == "partial") return;
        writes.Record(1, Write::Recurrent, 1);
        if (name == "second_failed") throw std::runtime_error("second row layout failure");
    };
    std::vector<Position *> rows{&b, &a};
    if (name == "reorder") {
        Position::UpdateDecodeBatch(rows, "FL", step);
        Check(entered && a.UsableAt(128) && b.UsableAt(129), "wrong batch progress");
        return;
    }
    if (name == "duplicate") rows.back() = &b;
    if (name == "null") rows.back() = nullptr;
    if (name == "empty") rows.clear();
    Reject([&] { Position::UpdateDecodeBatch(rows, "FL", step); });
    const bool written = name == "partial" || name == "second_failed";
    Check(entered == written && a.Confirmed() == 127 && b.Confirmed() == (name == "overflow" ? UINT32_MAX : 128) &&
          a.UsableAt(a.Confirmed()) != written && b.UsableAt(b.Confirmed()) != written, "wrong partial completion");
    if (written) {
        Reject([&] { a.Confirm(128); });
        Reject([&] { b.Confirm(129); });
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--padding-page") {
            const std::string name = argv[2];
            const auto pages = name == "minimum" ? 16u : name == "overflow" ? UINT32_MAX : 17u;
            const auto planned = qwen35::PlanPaddingPage(pages, 16, name == "small" ? 3 : 4, name != "disabled");
            Check(planned == (name == "extra" ? 16 : -1), "wrong padding reservation");
            std::cout << "QWEN35_PAGE_PASS " << name << '\n';
            return 0;
        }
        if (argc == 7 && (std::string(argv[1]) == "--fallback-three" ||
                          std::string(argv[1]) == "--fallback-five")) {
            const std::string mode = argv[2], devices = argv[6];
            Check(mode == "graph" || mode == "eager", "invalid fallback mode");
            Check(devices == "2" || devices == "4", "invalid fallback TP group");
            const auto tag = mode + (std::string(argv[1]) == "--fallback-three" ? "_three" : "_five");
            Exercise(argv[3], argv[4], argv[5], false, tag, false, false, size_t(devices.front() - '0'));
            std::cout << "QWEN35_FALLBACK_PASS " << tag << " tp=" << devices << '\n';
            return 0;
        }
        if ((argc == 6 || argc == 7) &&
            (std::string(argv[1]) == "--decode-four" || std::string(argv[1]) == "--draw-four")) {
            const std::string mode = argv[2];
            Check(mode == "exact" || mode == "padded", "invalid four-row mode");
            const std::string devices = argc == 7 ? argv[6] : "1";
            Check(argc == 6 || devices == "2" || devices == "4", "invalid TP group size");
            Exercise(argv[3], argv[4], argv[5], false, mode + "_four", false,
                     std::string(argv[1]) == "--draw-four", size_t(devices.front() - '0'));
            std::cout << "QWEN35_FOUR_PASS " << mode << '\n';
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--graph-progress") {
            GraphProgress(argv[2]);
            std::cout << "QWEN35_PROGRESS_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 6 && std::string(argv[1]) == "--decode-pair") {
            const std::string mode = argv[2];
            Check(mode == "graph" || mode == "eager", "invalid pair mode");
            Exercise(argv[3], argv[4], argv[5], false, mode + "_pair");
            std::cout << "QWEN35_PAIR_PASS " << mode << '\n';
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--startup-adjustment") {
            StartupAdjustment(argv[2]);
            std::cout << "QWEN35_ADJUST_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 6 && std::string(argv[1]) == "--mtp-memory") {
            const std::string mode = argv[2];
            Check(mode == "mtp_memory_graph" || mode == "mtp_memory_eager", "unknown MTP memory mode");
            Exercise(argv[3], argv[4], argv[5], false, mode);
            std::cout << "QWEN35_MEMORY_PASS " << mode << '\n';
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--warmup-memory") {
            WarmupMemoryBudget(argv[2]);
            std::cout << "QWEN35_PEAK_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--warmup-protocol") {
            WarmupProtocol(argv[2]);
            std::cout << "QWEN35_WARMUP_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 6 && std::string(argv[1]) == "--schedule-limits") {
            const auto chunk = uint32_t(std::stoul(argv[5]));
            try {
                const auto batch = ParseScheduleLimit("--max_batch", argv[3]);
                const auto tokens = ParseScheduleLimit("--max_batched_tokens", argv[4]);
                const auto plan = ApplyScheduleLimits({256, 2048}, batch, tokens, chunk);
                std::cout << "QWEN35_LIMITS " << argv[2] << ' ' << plan.maxBatch << ' ' << plan.maxBatchedTokens << '\n';
            } catch (const std::invalid_argument &e) {
                std::cout << "QWEN35_LIMITS_REJECT " << argv[2] << ' ' << e.what() << '\n';
            }
            return 0;
        }
        if (argc == 6 && std::string(argv[1]) == "--schedule-profile") {
            const std::string mode = argv[5];
            Check(mode == "online" || mode == "offline", "unknown profile mode");
            ScheduleProfile(argv[2], argv[3], std::stoull(argv[4]),
                            mode == "online" ? ScheduleMode::Online : ScheduleMode::Offline);
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--kv-budget") {
            KVBudget(argv[2]);
            std::cout << "QWEN35_KV_BUDGET_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--kv-budget-device") {
            Exercise(argv[2], argv[3], argv[4], false, "kv_budget");
            std::cout << "QWEN35_KV_BUDGET_PASS tp1_kv_budget\n";
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--query-snapshot") {
            QuerySnapshot(argv[2]);
            std::cout << "QWEN35_QUERY_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--rejected-plan") {
            RejectedPlan(argv[2]);
            std::cout << "QWEN35_PLAN_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 6 && (std::string(argv[1]) == "--peer-exit" || std::string(argv[1]) == "--shared-exit")) {
            Exercise(argv[3], argv[4], argv[5], false, argv[2], std::string(argv[1]) == "--shared-exit");
            std::cout << "QWEN35_PEER_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--mapping") {
            if (std::string(argv[2]).find("slot_") == 0) DeviceMapping(argv[2]);
            else Mapping(argv[2]);
            std::cout << "QWEN35_MAPPING_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 7 && std::string(argv[1]) == "--tp-mapping") {
            const std::string mode = argv[2], devices = argv[6];
            Check(mode == "greedy" || mode == "mixed", "invalid mapping sampling mode");
            Check(devices == "2" || devices == "4", "invalid mapping TP group");
            Exercise(argv[3], argv[4], argv[5], false, "tp_mapping", false, mode == "mixed",
                     size_t(devices.front() - '0'));
            std::cout << "QWEN35_TP_MAPPING_PASS " << mode << " tp=" << devices << '\n';
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--batch-isolation") {
            Exercise(argv[2], argv[3], argv[4], true);
            std::cout << "QWEN35_BATCH_PASS\n";
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--page-ownership") {
            PageOwnership(argv[2]);
            std::cout << "QWEN35_OWNERSHIP_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--cache-failure") {
            CacheFailure(argv[2]);
            std::cout << "QWEN35_CACHE_FAILURE_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--progress") {
            Progress();
            std::cout << "QWEN35_PROGRESS_PASS\n";
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--startup-inventory") {
            const auto pages = PoolInventory(argv[2]);
            std::cout << R"({"backend":"worker/host","status":"PASS","scenario":")" << argv[2]
                      << R"(","usable":)" << pages << "}" << std::endl;
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--startup-capacity") {
            if (std::string(argv[2]).find("state_") == 0) StateCapacity(argv[2]);
            else StartupCapacity(argv[2]);
            std::cout << "QWEN35_CAPACITY_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--memory-protocol") {
            if (std::string(argv[2]).find("memory_limit_") == 0) MemoryBudget(argv[2]);
            else if (std::string(argv[2]).find("reserve_") == 0) StartupReservation(argv[2]);
            else if (std::string(argv[2]).find("scratch_") == 0) StartupScratch(argv[2]);
            else MemoryProtocol(argv[2]);
            std::cout << "QWEN35_MEMORY_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--memory-stats") {
            Exercise(argv[2], argv[3], argv[4], false, "memory");
            std::cout << "QWEN35_MEMORY_PASS tp1_memory\n";
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--preempt") {
            PreemptProtocol(argv[2]);
            std::cout << "QWEN35_PREEMPT_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--random-reentry") {
            Exercise(argv[2], argv[3], argv[4], false, "random_reentry");
            std::cout << "QWEN35_RANDOM_REENTRY_PASS\n";
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--preempt-reentry") {
            Exercise(argv[2], argv[3], argv[4], false, "preempt");
            std::cout << "QWEN35_REENTRY_PASS\n";
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--receipt") {
            Receipt(argv[2]);
            std::cout << "QWEN35_RECEIPT_PASS " << argv[2] << '\n';
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--protocol") Protocol();
        else if (argc == 4) Exercise(argv[1], argv[2], argv[3]);
        else return 2;
        std::cout << "QWEN35_INDEX_PASS\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
