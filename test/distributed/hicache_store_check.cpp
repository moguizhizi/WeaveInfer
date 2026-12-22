#include "hicache_store.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace weaveinfer::hicache;

namespace {

/** 检查失败立即返回该 case 的失败原因。 */
void Require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

/** 驱动正式调度器的优先级选择和成功提交计数，未就绪、取消与失败均不推进。 */
void Priority(const std::string &name) {
    Fairness rank, other;
    std::string sequence;
    auto dispatch = [&](bool urgent, bool normal, bool accepted = true) {
        bool high = rank.Urgent(urgent, normal);
        unsigned before = rank.Streak();
        if (accepted && (urgent || normal)) {
            rank.Submitted(high);
            sequence += high ? 'H' : 'N';
        }
        std::cout << urgent << ' ' << normal << ' ' << high << ' ' << accepted << ' '
                  << before << ' ' << rank.Streak() << '\n';
    };
    int first = name == "OQ05C" ? 0 : name == "OQ07A" ? 1 : name == "OQ07D" ? 2 :
                (name == "OQ05D" || name == "OQ07C" || name == "OQ07F") ? 3 : 4;
    for (int i = 0; i < first; ++i) dispatch(true, true);
    Require(rank.Streak() == unsigned(first), "wrong initial streak");

    if (name == "OQ05A") {
        for (int i = 0; i < 6; ++i) dispatch(true, true);
        Require(sequence == "HHHHNHHHHN", "fairness limit");
    } else if (name == "OQ05B") {
        for (int i = 0; i < 4; ++i) dispatch(true, false);
        Require(rank.Streak() == 4 && sequence == "HHHHHHHH", "urgent only");
    } else if (name == "OQ05C" || name == "OQ05D") {
        dispatch(false, true);
        if (!first) dispatch(false, true);
        Require(rank.Streak() == 0 && sequence == (first ? "HHHN" : "NN"), "ordinary order");
    } else if (name == "OQ06A" || name == "OQ06B" || name == "OQ06C") {
        dispatch(true, false);
        dispatch(false, false);
        Require(rank.Streak() == 4, "not-ready normal must not block");
        dispatch(true, true);
        dispatch(true, true);
        Require(sequence == "HHHHHNH", "normal not resumed");
    } else if (name == "OQ07A") {
        Require(sequence == "H" && rank.Streak() == 1, "one batch");
    } else if (name == "OQ07B" || name == "OQ07D") {
        for (int i = first; i < 6; ++i) dispatch(true, true);
        Require(sequence == "HHHHNH", "split batch or new forward");
    } else if (name == "OQ07E") {
        other.Submitted(true);
        other.Submitted(true);
        Require(!rank.Urgent(true, true) && other.Urgent(true, true), "rank isolation");
    } else if (name == "OQ07C" || name == "OQ07F") {
        dispatch(true, true, false);
        Require(rank.Streak() == 3, "selection alone changed counter");
        dispatch(true, true);
        dispatch(true, true);
        Require(sequence == "HHHHN", "failed submission, promotion or cancellation");
    } else throw std::invalid_argument(name);
}

/** 在小容量目录中驱动正式策略和内存池。注入的搬运只替换设备访问。 */
void Store(const std::string &name) {
    Config config;
    config.enabled = config.metrics = true;
    config.processBytes = 8;
    if (name == "WF02") config.writePolicy = "write_through_selective";
    if (name == "WF03") config.writePolicy = "write_back";
    if (name == "EV02") config.evictionPolicy = "arc";
    if (name == "OB01") config.metrics = false;
    if (name == "WS02") config.writeScope = "all";
    Runtime runtime(config);
    int calls = 0, allocations = 0;
    bool ready = name != "SY01" && name != "EX06";
    Submit submit = [&](const std::vector<Copy> &copies, bool reload, const std::string &) -> Completion {
        ++calls;
        if (name == "EX01" && !reload) throw std::runtime_error("injected");
        if (name == "EX04" && reload) throw std::runtime_error("injected");
        if (name == "EX03" && reload && calls == 2)
            return [](bool) -> bool { throw std::runtime_error("injected"); };
        for (auto &c : copies) std::memcpy(reload ? c.device : c.host, reload ? c.host : c.device, c.bytes);
        return [&](bool wait) { return ready || wait; };
    };
    auto cache = std::make_shared<Cache>(runtime, [&](size_t n) -> HostPool::Allocation {
        ++allocations;
        if (name == "EX08") return {};
        return HostPool::Allocation(new uint8_t[n], std::default_delete<uint8_t[]>());
    }, submit);
    auto r = cache->Begin();
    auto keys = Keys({1,2,3,4,5,6,7}, 0, 7, 2);
    Require(keys.size() == 3, "tail must not become page");
    if (name == "WS01" || name == "WS02") {
        Require(cache->Eligible(keys[0], 3, r) && cache->Eligible(keys[1], 3, r) == (name == "WS02"),
                "mixed page scope");
        return;
    }
    if (name == "WF02") {
        Require(!cache->Eligible(keys[0], 6, r) && !cache->Eligible(keys[0], 6, r), "duplicate visit");
        r = cache->Begin();
    }
    Require(cache->Eligible(keys[0], 6, r), "first eligible visit");
    uint8_t src[] = {11, 22, 33, 44};
    auto save = [&](size_t i) {
        return cache->Save(keys.at(i), {{src, 2, -1}, {src+2, 2, -1}}, r);
    };
    if (name == "OQ02") {
        auto many = Keys(std::vector<int>(260, 3), 0, 260, 2);
        for (auto &key : many) cache->Save(key, {{src, 4, -1}}, r);
        cache->Drain();
        Require(calls == 65 && cache->Stats().at("offload_objects") == 130 &&
                cache->Lookup(many.back()).slot, "queue lost or duplicated a write");
        return;
    }
    if (name == "EX05" || name == "EX06") {
        auto guard = save(0);
        if (name == "EX06") cache->Flush();
        cache->Clear();
        guard->Retire();
        Require(!cache->Lookup(keys[0]).slot && runtime.budget->Used() == 0 &&
                calls == (name == "EX06" ? 1 : 0), "stale queued write or leaked destination");
        return;
    }
    auto guard = save(0);
    if (name == "DD01") save(0);
    if (name == "OQ01") save(1);
    try {
        cache->Flush();
    } catch (const std::runtime_error &error) {
        if (name != "EX01" || std::string(error.what()) != "injected") throw;
        Require(!cache->Lookup(keys[0]).slot && !runtime.budget->Used(), "failed copy leaked");
        return;
    }
    Require(name != "EX01", "submission fault not detected");
    if (name == "EX08") {
        Require(!cache->Lookup(keys[0]).slot && !runtime.budget->Used(), "allocation leaked");
        return;
    }
    if (name == "WF03" || name == "SY01") Require(!cache->Lookup(keys[0]).slot, "premature hit");
    if (name == "WF03") Require(calls == 0, "early write back");
    guard->Retire();
    guard->Retire();
    ready = true;
    Require(calls == 1, "unexpected transfer count");
    if (name == "DD01") {
        save(0);
        cache->Flush();
        Require(calls == 1, "duplicate write");
    }
    if (name == "OQ01") Require(cache->Lookup(keys[1]).slot != nullptr, "batch tail missing");
    if (name == "OB01") Require(cache->Stats().empty(), "disabled metrics");
    if (name == "DD02") {
        auto collision = Keys({4,5}, 0, 2, 2).front();
        collision.hash = keys[0].hash;
        Require(!cache->Lookup(collision).slot && !cache->Lookup(Keys({1,2}, 1, 2, 2).front()).slot,
                "position or hash collision");
    }

    auto hit = cache->Lookup(keys[0]);
    Require(hit.slot && !std::memcmp(src, hit.slot->Data(0), 2) &&
            !std::memcmp(src+2, hit.slot->Data(1), 2), "host backup bytes");
    if (name == "RQ_batch") {
        std::vector<uint8_t> dest(65);
        std::vector<Copy> regions;
        for (auto &v : dest) regions.push_back({&v, hit.slot->Data(0), 1, -1});
        auto first = cache->Load(regions, true);
        auto second = cache->Load(regions, true);
        first = {};
        Require(second(true) && calls == 4 && cache->Stats().at("shared_reloads") == 3 &&
                std::all_of(dest.begin(), dest.end(), [](uint8_t v){ return v == 11; }),
                "split reload duplicated or lost the final component");
        return;
    }
    uint8_t target[4] = {};
    std::memset(src, 0, 4);
    try {
        std::vector<Copy> copies{{target, hit.slot->Data(0), 2, -1}, {target+2, hit.slot->Data(1), 2, -1}};
        auto first = cache->Load(copies, true);
        if (name == "RQ01") {
            auto second = cache->Load(copies, true);
            first = {};
            Require(second(true) && calls == 2, "shared request cancelled or duplicated");
        } else {
            first(true);
        }
    } catch (const std::runtime_error &error) {
        if (name != "EX04" || std::string(error.what()) != "injected") throw;
        Require(calls == 3, "retry limit");
        return;
    }
    Require(name != "EX04" && !std::memcmp(target, "\x0b\x16\x21\x2c", 4), "reload bytes");
    if (name == "EX03") Require(calls == 3, "missing completion retry");

    if (name == "EV01" || name == "EV02" || name == "EV03") {
        save(1);
        cache->Flush();
        if (name != "EV03") {
            auto reuse = cache->Begin();
            cache->Used(hit, reuse);
            hit = {};
        }
        save(2);
        cache->Flush();
        Require(cache->Lookup(keys[0]).slot && !cache->Lookup(keys[1]).slot &&
                cache->Lookup(keys[2]).slot && allocations == 2, "wrong victim or slot not recycled");
        if (name == "EV02") Require(cache->Stats().at("arc_b1") == 1, "ARC history");
    }
    cache->Clear();
    Require(!cache->Lookup(keys[0]).slot, "stale identity");
    hit = {};
    Require(runtime.budget->Used() == 0, "slot leaked");
}

/**
 * 用真实目录的共享提交和独立完成事件检查回载估时。
 * @param name RD_group 验证标定和计费，RD_failed 验证部分失败，RD_quiet 关闭指标。
 */
void Calibration(const std::string &name) {
    Config config;
    config.enabled = true;
    config.metrics = name != "RD_quiet";
    config.processBytes = 128;
    bool fail = name == "RD_failed";
    uint8_t src[] = {11, 22, 33, 44}, dst[4] = {};
    Submit submit = [&](const std::vector<Copy> &copies, bool, const std::string &) -> Completion {
        const auto part = copies.at(0);
        return [&, part](bool wait) {
            if (!wait) return false;
            if (fail && part.device == dst) throw std::runtime_error("injected read failure");
            std::memcpy(part.device, part.host, part.bytes);
            return true;
        };
    };
    auto cache = std::make_shared<Cache>(Runtime(config), HostPool::Allocator{}, submit);
    cache->Observe(1, 20);
    cache->Observe(128, std::numeric_limits<double>::infinity());
    for (int i = 0; i < 5; ++i) cache->Observe(128, 2);

    auto first = [&] { return cache->Load({{dst, src, 1, -1}}, true); };
    auto second = [&] { return cache->Load({{dst + 1, src + 1, 3, -1}}); };
    if (fail) {
        auto bad = first();
        auto good = second();
        bool rejected = false;
        try { bad(true); } catch (const std::runtime_error &) { rejected = true; }
        Require(rejected && good(true) && cache->Stats().at("reload_samples") == 0,
                "failed interval contributed bandwidth");
        fail = false;
    }

    uint64_t span = 0;
    double expected = 0;
    for (int i = 0; i < 5; ++i) {
        auto a = first(), shared = first(), b = second();
        Require(!b(false) && a(true) && shared(true), "shared completion");
        Require(cache->Estimate().bytesPerMs == 0, "calibrated before five complete intervals");
        Require(b(true) && !std::memcmp(src, dst, 4), "group payload mismatch");
        if (config.metrics) {
            const auto stats = cache->Stats();
            const auto end = stats.at("reload_span_ns");
            Require(end > span && stats.at("reload_samples") == uint64_t(i + 1) &&
                    stats.at("prefill_samples") == 5, "wrong calibration sample count");
            const double rate = 4.0e6 / (end - span);
            expected = i ? .8 * expected + .2 * rate : rate;
            span = end;
        }
    }
    const auto cost = cache->Estimate();
    Require(cost.tokensPerMs == 64 && cost.bytesPerMs > 0 && !cost.pending, "calibration missing");
    if (config.metrics)
        Require(std::abs(cost.bytesPerMs - expected) <= expected * 1e-6, "incorrect interval byte rate");
    else Require(cache->Stats().empty(), "metrics unexpectedly enabled");
    auto pending = second();
    Require(cache->Estimate().pending == 3 && pending(true) && !cache->Estimate().pending, "pending leak");
}

/**
 * 按完整页边界检查动态回载决策。给定耗时只用于逻辑验证，不代表设备性能。
 * @param name 用例编号，未知编号拒绝执行。
 */
void Decide(const std::string &name) {
    if (name == "RD_group" || name == "RD_failed" || name == "RD_quiet") return Calibration(name);
    if (name == "RD01_8192" || name == "RD02_8192" || name == "RD04_pages") {
        constexpr uint64_t perToken = 128u << 10;
        Cost c;
        c.bytesPerMs = 25.0 * (1ull << 30) / 1000;
        c.overlapMs = name == "RD04_pages" ? 500 * perToken / c.bytesPerMs : 30;
        c.tokensPerMs = 2048.0 / (name == "RD02_8192" ? 15 : 6);
        std::vector<std::pair<size_t, uint64_t>> options;
        for (size_t n = 128; n <= 8192; n += 128) options.emplace_back(n, n * perToken);
        const size_t expected = name == "RD01_8192" ? 6144 : name == "RD02_8192" ? 8192 : 384;
        const auto actual = c.Choose(options);
        std::cout << name << " reusable=" << actual << " recompute=" << 8192 - actual << '\n';
        Require(actual == expected, "wrong Full KV boundary");
        return;
    }
    if (name == "RD03_keep" || name == "RD03_load") {
        Cost c;
        const bool load = name == "RD03_load";
        c.bytesPerMs = (128u << 17) / (load ? 1.0 : 2.0);
        c.tokensPerMs = 128 / (load ? 2.0 : 1.0);
        const size_t extra = c.Choose({{128, 128u << 17}});
        Require(256 + extra == (load ? 384 : 256), "wrong boundary after GPU hit");
        return;
    }
    Cost cost;
    cost.overlapMs = 3;
    cost.bytesPerMs = 10;
    cost.tokensPerMs = 8;
    size_t expected = 24;
    if (name == "RD02") { cost.tokensPerMs = 2; expected = 32; }
    if (name == "RD03") { cost.overlapMs = 0; expected = 0; }
    if (name == "RD05") { cost.pending = 10; expected = 16; }
    if (name == "RD06") { cost.bytesPerMs = 0; expected = 32; }
    if (name != "RD01" && name != "RD02" && name != "RD03" && name != "RD05" && name != "RD06")
        throw std::invalid_argument(name);
    Require(cost.Choose({{8,10}, {16,20}, {24,30}, {32,60}}) == expected, "wrong recovery boundary");
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        std::string name(argv[1]);
        if (name.substr(0, 3) == "OQ0" && name.size() == 5) Priority(name);
        else if (name.substr(0, 2) == "RD") Decide(name);
        else Store(name);
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << " FAIL " << error.what() << '\n';
        return 1;
    }
}
