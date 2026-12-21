#include "hicache.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace weaveinfer::hicache;

namespace {

/** 即使在关闭 assert 的发布构建中也保留检查，失败信息由报告脚本记录。 */
void Require(bool ok, const char *reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

/** 提供带正确数组释放函数的 CPU 测试内存，实际分配仅几十字节。 */
HostPool::Allocation Allocate(size_t count) {
    return HostPool::Allocation(new uint8_t[count], std::default_delete<uint8_t[]>());
}

/** 核对失败后原预算和其他池的内容不变。 */
void CheckPool(const std::string &name) {
    auto budget = std::make_shared<Budget>(64);
    auto pool = HostPool::Create(budget, {4, 8, 4}, 3, Allocate);
    Require(pool && budget->Used() == 48, "incorrect initial allocation");
    auto first = pool->Acquire();
    auto second = pool->Acquire();
    Require(first && second, "missing slot");
    first->Data(0)[0] = 37;
    if (name == "MM_layout") {
        Require(second->Data(0) - first->Data(0) == 4 &&
                second->Data(1) - first->Data(1) == 8 &&
                first->Data(1) - first->Data(0) == 12 &&
                first->Data(2) - first->Data(0) == 36, "wrong layer_first offsets");
        auto third = pool->Acquire();
        Require(third && !pool->Acquire(), "pool exceeded capacity");
        auto address = second->Data(1);
        second.reset();
        auto next = pool->Acquire();
        Require(next && next->Data(1) == address, "slot was not reused");
    } else if (name == "MM_shared") {
        Require(!HostPool::Create(budget, {17}, 1, Allocate), "overcommit");
        auto other = HostPool::Create(budget, {8}, 2, Allocate);
        Require(other && budget->Used() == 64, "incorrect combined budget");
    } else if (name == "MM_overflow") {
        try {
            HostPool::Create(budget, {1, std::numeric_limits<size_t>::max()}, 2, Allocate);
            throw std::runtime_error("capacity overflow accepted");
        } catch (const std::invalid_argument &) {
        }
    } else if (name == "EX08_rollback") {
        try {
            HostPool::Create(budget, {8}, 2, [](size_t) { return HostPool::Allocation{}; });
            throw std::runtime_error("null allocation accepted");
        } catch (const std::bad_alloc &) {
        }
    } else if (name != "MM_lifetime") {
        throw std::invalid_argument("unknown pool check");
    }

    auto hold = first;
    first.reset();
    second.reset();
    pool.reset();
    Require(budget->Used() == 48 && hold->Data(0)[0] == 37, "early release or corrupt data");
    hold.reset();
    Require(budget->Used() == 0, "budget leak");
}

} // namespace

/**
 * 单进程验证正式配置、分块边界或内存池，按独立场景返回退出码。
 * @param argc 参数个数，含程序名。
 * @param argv 场景名，配置场景另传 JSON 和本组大小。
 * @return 成功返回 0，拒绝或校验失败返回 1 并输出原因。
 */
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "config") {
            Runtime runtime(ParseConfig(argv[2], std::stoi(argv[3])));
            const auto &config = runtime.config;
            Require(config.enabled == bool(runtime.budget), "budget switch mismatch");
            std::cout << config.enabled << ' ' << config.metrics << ' ' << config.instanceBytes << ' '
                      << config.processBytes << ' ' << config.snapshotTokens << ' ' << config.hostMode << ' '
                      << config.layout << ' ' << config.writeScope << ' ' << config.writePolicy << ' '
                      << config.evictionPolicy << ' ' << config.ioBackend << std::endl;
        } else if (argc == 2 && std::string(argv[1]) == "SS_chunks") {
            Require(ChunkLimit(0, 384, 0) == 384 && ChunkLimit(128, 384, 256) == 128 &&
                    ChunkLimit(256, 96, 256) == 96 && ChunkLimit(480, 96, 256) == 32,
                    "wrong snapshot boundary after resume");
        } else if (argc == 2) {
            CheckPool(argv[1]);
        } else {
            throw std::invalid_argument("expected case or config JSON group_size");
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
