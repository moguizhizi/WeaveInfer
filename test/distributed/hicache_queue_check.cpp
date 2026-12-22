#include "hicache_store.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace weaveinfer::hicache;
namespace {
constexpr size_t MiB = 1u << 20;

void Check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

/** 在真实目录和队列下记录每次主机模拟提交。主机数组由用例持有至所有完成回调释放。 */
struct Trace {
    std::vector<std::vector<size_t>> sizes; // 逐次提交的区段字节数，重试独立记录。
    std::vector<int> order; // 每个区段首字节对应的输入编号，按提交顺序记录。
    std::vector<int> waited; // 阻塞等待物理批次的顺序，从 0 起。
    int failSubmit = 0; // 后续需要模拟提交失败的次数。
    int failDone = 0; // 后续需要模拟完成失败的次数。
    bool hold = false; // 仅允许阻塞等待完成，用于制造可观察的在途窗口。
    uint64_t checked = 0; // 所有已完成的主机传输累计检查的字节数。
    uint64_t bad = 0; // 非零字节差的个数。
    uint64_t delta = 0; // 绝对差之和，保留整数便于复算。
    int maximum = 0; // 单字节最大绝对差。

    Completion SubmitBatch(const std::vector<Copy> &parts, bool read, const std::string &backend) {
        Check(!parts.empty() && backend == "direct", "unexpected backend or empty batch");
        int index = int(sizes.size());
        sizes.emplace_back();
        for (const auto &p : parts) {
            Check(p.gpu == -1 && p.bytes && p.device && p.host, "invalid segment");
            sizes.back().push_back(p.bytes);
            order.push_back(*(read ? p.host : p.device));
        }
        if (failSubmit) {
            --failSubmit;
            throw std::runtime_error("injected submit");
        }
        return [this, parts, read, index](bool wait) {
            if (hold && !wait) return false;
            if (wait) waited.push_back(index);
            if (failDone) {
                --failDone;
                throw std::runtime_error("injected done");
            }
            for (const auto &p : parts) {
                std::memcpy(read ? p.device : p.host, read ? p.host : p.device, p.bytes);
                checked += p.bytes;
                for (size_t i = 0; i < p.bytes; ++i) {
                    int error = std::abs(int(p.device[i]) - int(p.host[i]));
                    bad += error != 0;
                    delta += error;
                    maximum = std::max(maximum, error);
                }
            }
            return true;
        };
    }
};

std::shared_ptr<Cache> Make(Trace &trace, size_t limit, const std::string &policy = "lru") {
    Config cfg;
    cfg.enabled = cfg.metrics = true;
    cfg.ioBackend = "direct";
    cfg.evictionPolicy = policy;
    cfg.processBytes = limit;
    return std::make_shared<Cache>(Runtime(cfg), HostPool::Allocator{},
        [&trace](const auto &parts, bool read, const auto &backend) {
            return trace.SubmitBatch(parts, read, backend);
        });
}

Key Id(int i) {
    return Keys({i}, 0, 1, 1).front();
}

/** 通过受害者身份、历史长度和请求结算次序检查淘汰，不直接改动内部队列。 */
void Eviction(const std::string &name, Trace &t) {
    uint8_t data[] = {10, 11, 12, 13, 14, 15, 16, 17};
    auto c = Make(t, 4, name == "lru" ? "lru" : "arc");
    auto put = [&](int i, size_t n = 1) {
        c->Save(Id(i), {{data + i, n, -1}}, c->Begin());
        c->Drain();
    };
    auto has = [&](int i) { return bool(c->Lookup(Id(i)).slot); };
    auto use = [&](int i) {
        auto r = c->Begin();
        auto h = c->Lookup(Id(i));
        Check(bool(h.slot), "reuse missed");
        c->Used(h, r);
        c->Used(h, r);
        Check(r->reused.size() == 1, "duplicate settlement");
    };

    if (name == "arc_suffix") {
        auto keys = Keys({10, 11, 12, 13}, 0, 4, 1);
        auto active = c->Begin();
        for (int i = 0; i < 4; ++i) c->Save(keys[i], {{data + i, 1, -1}}, active);
        c->Drain();
        auto guard = c->Lookup(keys[3]);
        put(4);
        for (int i = 0; i < 4; ++i)
            Check(bool(c->Lookup(keys[i]).slot) == (i != 2), "wrong evictable suffix");
        return;
    }

    for (int i = 0; i < 4; ++i) put(i);
    if (name == "lru" || name == "arc_promote") {
        use(0);
        put(4);
        Check(has(0) && !has(1) && has(4), "wrong victim after reuse");
        put(5);
        put(6);
        put(7);
        Check(has(0) == (name == "arc_promote"), "wrong protection of frequent entry");
    } else if (name == "arc_ghost") {
        use(0);
        use(1);
        put(4);
        Check(!has(2) && c->Stats()["arc_b1"] == 1, "T1 eviction missing");
        put(2);
        Check(!has(3) && c->Stats()["arc_b1"] == 1, "B1 reentry");
        // 冻结一个 T1，使候选退回 T2，随后重新访问 B2。
        auto a = c->Lookup(Id(4)), b = c->Lookup(Id(2));
        put(5);
        Check(!has(0) && c->Stats()["arc_b2"] == 1, "T2 eviction missing");
        a = {}; b = {};
        put(0);
        Check(has(0) && !has(4) && c->Stats()["arc_b2"] == 0, "B2 reentry");
        for (int i = 0; i < 24; ++i) {
            put(i % 8);
            Check(c->Stats()["arc_b1"] <= 4 && c->Stats()["arc_b2"] <= 4, "unbounded history");
        }
        c->Clear();
        Check(!c->Stats()["arc_b1"] && !c->Stats()["arc_b2"], "stale ARC history");
    } else if (name == "arc_atomic") {
        auto a = c->Lookup(Id(0)), b = c->Lookup(Id(1));
        put(4, 3);
        Check(c->Stats()["evictions"] == 0 && c->Stats()["skipped_no_space"] == 1 &&
              has(0) && has(1) && has(2) && has(3) && !has(4), "partial eviction on shortage");
        b = {};
        put(4, 3);
        auto hit = c->Lookup(Id(4));
        Check(hit.slot && !std::memcmp(hit.slot->Data(0), data + 4, 3) && has(0) &&
              c->Stats()["evictions"] == 3 && c->Stats()["used_bytes"] == 4, "batch eviction");
    } else if (name == "arc_retry") {
        put(4);
        auto r = c->Begin();
        auto hold = c->Lookup(Id(1)), hold2 = c->Lookup(Id(2));
        for (int i = 0; i < 2; ++i) {
            c->Save(Id(0), {{data, 3, -1}}, r);
            c->Drain();
        }
        Check(r->adjusted->size() == 1 && c->Stats()["skipped_no_space"] == 2 &&
              c->Stats()["evictions"] == 1, "ghost counted twice");
    } else throw std::invalid_argument(name);
}

/** 使用持久源和延迟事件覆盖前缀注册、在途写保护、失效后重试。 */
void Directory(const std::string &name, Trace &t) {
    uint8_t data[] = {17, 19, 23, 29, 31};
    auto c = Make(t, 4);
    auto r = c->Begin();
    auto k = Keys({1, 2, 3, 4}, 0, 4, 2).back();
    auto save = [&] { return c->Save(k, {{data, 4, -1}}, r); };
    auto first = save();
    if (name == "identity") {
        c->Drain();
        auto diff = Keys({9, 2, 3, 4}, 0, 4, 2).back();
        diff.hash = k.hash;
        auto pos = k, snap = k;
        ++pos.position;
        snap.snapshot = true;
        Check(!c->Lookup(diff).slot && !c->Lookup(pos).slot && !c->Lookup(snap).slot, "identity alias");
        auto h = c->Lookup(Keys({1, 2, 3, 4, 5}, 0, 5, 2).back());
        Check(h.slot && !std::memcmp(h.slot->Data(0), data, 4), "full prefix not found");
    } else if (name == "dedup") {
        t.hold = true;
        auto other = c->Begin();
        auto second = c->Save(k, {{data + 1, 4, -1}}, other);
        c->Flush();
        Check(!c->Lookup(k).slot, "pending entry visible");
        save();
        second->Retire();
        first->Retire();
        data[0] = 99;
        save();
        c->Drain();
        auto h = c->Lookup(k);
        Check(h.slot && h.slot->Data(0)[0] == 17 && t.order == std::vector<int>{17} &&
              c->Stats()["offload_objects"] == 1, "duplicate or premature page reuse");
    } else if (name == "invalidate") {
        c->Clear();
        first->Retire();
        Check(t.order.empty() && !c->Lookup(k).slot, "old fence resurrected write");
        save();
        c->Drain();
        auto generation = c->Lookup(k).serial;
        c->Save(Id(1), {{data + 1, 4, -1}}, r);
        c->Drain();
        Check(!c->Lookup(k).slot, "eviction missed");
        save();
        c->Drain();
        auto h = c->Lookup(k);
        Check(h.slot && h.serial != generation && t.order.size() == 3, "missing re-registration");
    } else if (name == "write_submit" || name == "write_done") {
        t.failSubmit = name == "write_submit";
        t.failDone = !t.failSubmit;
        t.hold = true;
        bool failed = false;
        try { c->Drain(); }
        catch (const std::runtime_error &e) {
            failed = std::string(e.what()) == (name == "write_submit" ? "injected submit" : "injected done");
        }
        Check(failed && !c->Lookup(k).slot && c->Stats()["used_bytes"] == 0, "bad write rollback");
        save();
        c->Drain();
        auto h = c->Lookup(k);
        Check(h.slot && !std::memcmp(h.slot->Data(0), data, 4) && c->Stats()["offload_failures"] == 1,
              "write retry failed");
    } else throw std::invalid_argument(name);
}

/** 经实际目录观察第四个紧急批次失败前后的顺序。每个首字节是一项唯一的提交标记。 */
void Interrupt(const std::string &name, Trace &t) {
    const bool done = name == "done";
    const bool submit = name == "submit";
    const bool stale = name == "stale";
    const bool invalid = name == "empty";
    Check(done || submit || stale || invalid, "unknown interruption");
    t.hold = true;
    std::vector<uint8_t> src{0,1,2,3,4,5,6,7,8};
    auto cache = Make(t, 64);
    auto req = cache->Begin();
    auto save = [&](int i, size_t bytes = 1) {
        return cache->Save(Id(i), {{&src.at(i),bytes,-1}}, req);
    };
    auto old = save(8);
    cache->Clear();
    auto ordinary = save(0);
    for (int i = 1; i <= 3; ++i) save(i)->Retire();
    Check(t.order == std::vector<int>({1,2,3}), "unexpected initial order");
    t.failSubmit = submit;
    t.failDone = done;
    bool caught = false;
    try {
        if (stale) old->Retire();
        else save(4, invalid ? 0 : 1)->Retire();
    } catch (const std::runtime_error &e) {
        if (!submit || std::string(e.what()) != "injected submit") throw;
        caught = true;
    }
    auto counters = cache->Stats();
    Check(caught == submit && counters["urgent_batches"] == (done ? 4u : 3u) &&
          counters["offload_failures"] == unsigned(done || submit), "wrong failure accounting");
    Check(!cache->Lookup(Id(4)).slot && counters["used_bytes"] == 3, "failed object retained");
    save(5)->Retire();
    save(6)->Retire();
    cache->Drain();
    std::vector<int> expected{1,2,3};
    if (submit || done) expected.push_back(4);
    if (done) expected.insert(expected.end(), {0,5,6});
    else expected.insert(expected.end(), {5,0,6});
    Check(t.order == expected, "fairness advanced on discard or failed submission");

    auto retry = save(4);
    retry->Retire();
    ordinary->Retire();
    cache->Drain();
    expected.push_back(4);
    Check(t.order == expected, "unexpected duplicate after retry");
    for (int i = 0; i <= 6; ++i) {
        auto hit = cache->Lookup(Id(i));
        Check(hit.slot && *hit.slot->Data(0) == i, "bad retry payload");
    }
    cache->Clear();
    Check(!cache->Stats()["used_bytes"], "retry leaked a slot");
}

/** 保留另一请求的完成引用，检查队列满载出错后未入队对象可以独立重新登记。 */
void Saturated(const std::string &name, Trace &t) {
    const bool failure = name == "saturated_submit";
    const bool retained = name == "saturated_release";
    Check(failure || retained || name == "saturated_promote", "unknown saturated case");
    t.hold = true;
    std::vector<uint8_t> src(129);
    std::iota(src.begin(), src.end(), 0);
    auto cache = Make(t, 256);
    auto request = cache->Begin();
    auto owner = cache->Begin();
    auto save = [&](int i) { return cache->Save(Id(i), {{&src.at(i),1,-1}}, request); };
    auto anchor = cache->Save(Id(128), {{&src[128],1,-1}}, owner);
    anchor->Retire();
    auto keep = cache->Lookup(Id(128));
    Check(bool(keep.slot), "missing independent reference");
    std::vector<std::shared_ptr<Fence>> pending;
    for (int i = 0; i < 127; ++i) pending.push_back(save(i));
    Check(t.order.size() == 1 && cache->Stats()["used_bytes"] == 1, "premature submit");
    if (failure) {
        t.failSubmit = 1;
        bool failed = false;
        try { save(127); }
        catch (const std::runtime_error &e) { failed = std::string(e.what()) == "injected submit"; }
        Check(failed && cache->Stats()["used_bytes"] == 1, "failed queue admission retained slots");
        Check(!cache->Lookup(Id(127)).slot && !cache->Lookup(Id(0)).slot, "failed registration visible");
        for (int i = 0; i < 32; ++i) pending[i] = save(i);
    } else if (!retained) {
        pending[65]->Retire();
        Check(t.order == std::vector<int>({128,65}), "promotion dispatched unrelated objects");
    }
    pending.push_back(save(127));
    if (retained) {
        Check(!cache->Lookup(Id(0)).slot, "in-flight task visible");
        request.reset();
        Check(!cache->Lookup(Id(0)).slot, "request release published pending data");
        pending[0]->Retire();
        Check(t.waited.back() == 1 && t.order.size() == 33, "page released before its event");
    }
    cache->Drain();
    for (auto &f : pending) f->Retire();
    for (int i = 0; i <= 128; ++i) {
        auto hit = cache->Lookup(Id(i));
        Check(hit.slot && *hit.slot->Data(0) == i, "lost object or wrong content");
        Check(std::count(t.order.begin(), t.order.end(), i) == 1 + int(failure && i < 32), "duplicate");
    }
    Check(keep.serial == cache->Lookup(Id(128)).serial && cache->Stats()["offload_objects"] == 129,
          "independent reference replaced");
    cache->Clear();
    Check(*keep.slot->Data(0) == 128 && cache->Stats()["used_bytes"] == 1, "released live reference");
    keep = {};
    Check(!cache->Stats()["used_bytes"], "retained budget after last reference");
}

void Dispatch(const std::string &name, Trace &t) {
    const bool full = name == "queue_full";
    const bool fair = name == "promotion";
    const bool bytes = name == "write_bytes" || name == "write_both";
    const size_t count = full ? 128 : fair ? 7 : bytes && name == "write_bytes" ? 3 : 33;
    const size_t size = !bytes ? 1 : name == "write_bytes" ? 12 * MiB : MiB;
    std::vector<uint8_t> data(count * size);
    auto c = Make(t, data.size());
    std::vector<std::shared_ptr<Fence>> fences;
    auto a = c->Begin(), b = c->Begin();
    for (size_t i = 0; i < count; ++i) {
        data[i * size] = uint8_t(i);
        fences.push_back(c->Save(Id(int(i)), {{data.data() + i * size, size, -1}}, i % 2 ? a : b));
        if (full && i == 126) Check(t.sizes.empty(), "normal queue dispatched too early");
    }
    if (full) {
        Check(t.sizes.size() == 1 && t.sizes[0].size() == 32, "no space reserved at full queue");
        fences.back()->Retire();
    } else if (fair) {
        for (int i = 1; i <= 5; ++i) fences[i]->Retire();
    } else Check(name == "write_items" || bytes, "unknown write plan");
    c->Drain();
    auto m = c->Stats();
    Check(m["offload_bytes"] == data.size() && m["offload_objects"] == count, "wrong write accounting");
    for (size_t i = 0; i < count; ++i) {
        auto hit = c->Lookup(Id(int(i)));
        Check(hit.slot && !std::memcmp(hit.slot->Data(0), data.data() + i * size, size), "bad copy");
    }
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    if (fair) {
        Check(t.order == std::vector<int>({1, 2, 3, 4, 0, 6, 5}) &&
              m["urgent_batches"] == 5 && m["normal_batches"] == 1, "promotion, FIFO or fairness");
    } else if (full) {
        std::rotate(order.begin()+32, order.end()-1, order.end());
        Check(t.order == order && m["urgent_batches"] == 1 && m["normal_batches"] == 4, "reserved slot");
    } else {
        Check(t.order == order && t.sizes.size() == 2 && t.sizes.front().size() == count - 1 &&
              t.sizes.back().size() == 1 && m["normal_batches"] == 2, "split or tail");
    }
}

/** 每次提交先保留到等待点，检查同一目标的读共享、取消、重试及容量回压。 */
void Reads(const std::string &name, Trace &t) {
    t.hold = true;
    size_t count = name == "read_full" ? 129 : name == "read_bytes" ? 3 : 33;
    size_t size = name == "read_bytes" ? 12 * MiB : 1;
    std::vector<uint8_t> src(count * size), dst(src.size());
    std::vector<Copy> parts;
    for (size_t i = 0; i < count; ++i) {
        src[i * size] = uint8_t(i + 1);
        parts.push_back({dst.data() + i * size, src.data() + i * size, size, -1});
    }
    auto c = Make(t, src.size());
    const auto one = std::vector<Copy>{parts[0]};
    if (name == "read_full") {
        std::vector<Completion> events;
        for (const auto &p : parts) events.push_back(c->Load({p}));
        Check(t.waited == std::vector<int>{0}, "did not drain oldest at 128");
        for (auto &event : events) Check(event(true), "queue did not drain");
        Check(src == dst && t.waited.size() == count && c->Stats()["reload_batches"] == count, "read FIFO");
    } else if (name == "read_bytes") {
        auto done = c->Load(parts, true);
        Check(!done(false) && done(true) && src == dst && t.sizes.size() == 2 &&
              t.sizes[0].size() == count - 1 && t.sizes[1].size() == 1 &&
              c->Stats()["reload_bytes"] == src.size(), "read split");
    } else if (name == "cancel_split" || name == "cancel_before") {
        int checks = 0;
        int expected = name == "cancel_before" ? 0 : 1;
        auto done = c->Load(parts, true, [&] { return checks++ == expected; });
        Check(!done && int(t.sizes.size()) == expected && c->Stats()["reload_bytes"] == expected * 32 &&
              std::equal(src.begin(), src.begin()+expected*32, dst.begin()) && dst.back() == 0, "cancel boundary");
    } else if (name == "shared" || name == "private") {
        bool share = name == "shared";
        auto a = c->Load(one, share), b = c->Load(one, share);
        auto other = c->Load({parts[1]}, share);
        a = {};
        Check(t.waited.size() == size_t(!share) && b(true) && other(true), "cancelled another dependent");
        Check(t.sizes.size() == (share ? 2u : 3u) && c->Stats()["shared_reloads"] == uint64_t(share) &&
              dst[0] == 1 && dst[1] == 2, "target alias or missing write");
    } else if (name == "shared_retry" || name == "shared_failure") {
        bool fail = name == "shared_failure";
        t.failDone = fail ? 2 : 1;
        auto a = c->Load(one, true), b = c->Load(one, true);
        int failures = 0;
        for (auto *event : {&a, &b}) {
            try { Check((*event)(true), "incomplete shared event"); }
            catch (const std::runtime_error &e) {
                if (std::string(e.what()) != "injected done") throw;
                ++failures;
            }
        }
        auto m = c->Stats();
        Check(failures == (fail ? 2 : 0) && m["reload_retries"] == 1 &&
              m["reload_failures"] == uint64_t(fail) && m["shared_reloads"] == 1 &&
              t.sizes.size() == 2 && dst[0] == uint8_t(!fail), "wrong shared retry result");
        Check(c->Load({parts[1]})(true) && dst[1] == 2, "next read poisoned");
    } else if (name == "pending") {
        for (int i = 0; i < 5; ++i) {
            c->Observe(128, 1.0);
            Check(c->Load(one)(true), "calibration failed");
        }
        auto a = c->Load(one, true), b = c->Load(one, true), d = c->Load({parts[1]});
        Check(c->Estimate().pending == 2 && c->Estimate().tokensPerMs == 128, "duplicate in-flight bytes");
        Check(a(true) && c->Estimate().pending == 1 && b(true) && d(true) && c->Estimate().pending == 0 &&
              c->Stats()["reload_samples"] == 6 && dst[0] == 1 && dst[1] == 2, "link budget not released");
    } else throw std::invalid_argument(name);
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    Trace trace;
    int rc = 0;
    try {
        const std::string group = argv[1];
        if (group == "evict") Eviction(argv[2], trace);
        else if (group == "directory") Directory(argv[2], trace);
        else if (group == "dispatch") Dispatch(argv[2], trace);
        else if (group == "interrupt") Interrupt(argv[2], trace);
        else if (group == "saturated") Saturated(argv[2], trace);
        else if (group == "read") Reads(argv[2], trace);
        else throw std::invalid_argument(group);
    } catch (const std::exception &e) {
        std::cerr << argv[2] << " " << e.what() << '\n';
        rc = 1;
    }
    for (size_t i = 0; i < trace.sizes.size(); ++i) {
        const auto &sizes = trace.sizes[i];
        std::cout << "batch " << i << " " << sizes.size() << " "
                  << std::accumulate(sizes.begin(), sizes.end(), size_t(0)) << '\n';
    }
    std::cout << "bytes " << trace.checked << " " << trace.maximum << " " << trace.delta << " "
              << trace.bad << '\n';
    std::cout << "order";
    for (int i : trace.order) std::cout << " " << i;
    if (trace.bad) rc = 1;
    std::cout << '\n' << (rc ? "FAIL" : "PASS") << '\n';
    return rc;
}
