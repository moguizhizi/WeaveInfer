#pragma once

#include "distributed/model_executor.h"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace weaveinfer::distributed {

/**
 * 协调器在一个副本内跟踪活动请求的整页前缀引用。只有初始化可以引入共享，后续追加的页独占。
 * 各卡的物理编号互不相通。在同一张卡、同一逻辑页位置，最初持有该页的请求键相同才表示共享。
 * 本表只持有值拷贝，不延长设备页或请求对象寿命。由调度控制线程在完整回执后维护。
 */
class PrefixReferences {
    /** 一次已确认的分配。其他请求从本记录复制来源键，不会持有可能失效的记录地址。 */
    struct Allocation {
        RequestKey key; ///< 本代请求身份，整代归还后允许相同 UUID 以新代次进入。
        uint32_t full;  ///< 已确认的完整页数，不包含可写尾页，取消后也须等归还确认再移除。
        std::vector<std::vector<RequestKey>> sources; ///< 按卡、逻辑位置保存领取时的共享来源。独占时为空。

        /** 当前分配自行取得的独占后缀以本代身份标记，后来共享时一并继承。 */
        const RequestKey &Source(size_t rank, uint32_t index) const {
            return sources.empty() || index >= sources[rank].size() ? key : sources[rank][index];
        }
    };
    size_t ranks{}; ///< 首次领取时固定的参与卡数，至本副本销毁不变。
    std::map<RequestId, Allocation> active; ///< 从初始化确认到归还确认之间的全部分配，含正在收尾的请求。

    /** 按完整代次匹配，拒绝已归还或错代的来源。 */
    const Allocation &Find(const RequestKey &key) const {
        const auto it = active.find(key.uuid);
        if (it == active.end() || !(it->second.key == key))
            throw std::runtime_error("unknown active prefix allocation");
        return it->second;
    }

public:
    /**
     * 按各卡的最长重叠来源登记共享关系，校验完整后才发布。
     * @param key 已初始化的本代身份。
     * @param world 本副本实际卡数。
     * @param full 初始已恢复的整页数。
     * @param shared 已有活动引用的页数，所有卡上必须相同。
     * @param peers 每张卡实际报告的一个共享来源。没有共享时为空。
     */
    void Attach(const RequestKey &key, size_t world, uint32_t full, uint32_t shared,
                const std::vector<RequestKey> &peers) {
        if (!world || (ranks && ranks != world) || !key.generation || key.uuid == RequestId{} ||
            active.count(key.uuid) || shared > full || peers.size() != (shared ? world : 0))
            throw std::runtime_error("invalid active prefix allocation");

        Allocation next{key, full, {}};
        for (size_t rank = 0; rank < peers.size(); ++rank) {
            const auto &source = Find(peers[rank]);
            if (source.full < shared) throw std::runtime_error("shared range exceeds confirmed prefix");
            auto &row = next.sources.emplace_back();
            row.reserve(shared);
            for (uint32_t i = 0; i < shared; ++i) row.push_back(source.Source(rank, i));
        }
        active.emplace(key.uuid, std::move(next));
        ranks = world;
    }

    /** 只登记已完成的物理增长，即使已取消并丢弃采样结果也保留实际占用。 */
    void Advance(const RequestKey &key, uint32_t full) {
        auto it = active.find(key.uuid);
        if (it == active.end() || !(it->second.key == key) || full < it->second.full)
            throw std::runtime_error("invalid active prefix growth");
        it->second.full = full;
    }

    /**
     * 计算当前卡上仍有其他活动引用的页数。各请求交集都是从零开始的只读前缀，取最长即可去重。
     * @param key 受检分配。
     * @param rank 本卡编号。不能跨卡比较来源键。
     * @param excluded 抢占试算中拟归还的活动请求，默认按真实持有者核对。不改变来源键。
     * @return 未归还的其他分配仍持有的完整页数。
     */
    uint32_t Shared(const RequestKey &key, size_t rank, const std::set<RequestId> &excluded = std::set<RequestId>{}) const {
        const auto &self = Find(key);
        if (rank >= ranks) throw std::out_of_range("invalid prefix rank");
        uint32_t shared = 0;
        for (const auto &entry : active) {
            const auto &peer = entry.second;
            if (&peer == &self || excluded.count(peer.key.uuid)) continue;
            const auto limit = std::min(self.full, peer.full);
            uint32_t common = 0;
            while (common < limit && self.Source(rank, common) == peer.Source(rank, common)) ++common;
            shared = std::max(shared, common);
        }
        return shared;
    }

    /** 所有卡实际解除的共享引用均已核对后才移除分配。错误或重复回执不能改变账目。 */
    void Detach(const RequestKey &key, uint32_t shared) {
        Find(key);
        for (size_t rank = 0; rank < ranks; ++rank)
            if (Shared(key, rank) != shared) throw std::runtime_error("unconfirmed shared prefix release");
        active.erase(key.uuid);
    }

    bool Empty() const { return active.empty(); }
};

} // namespace weaveinfer::distributed
