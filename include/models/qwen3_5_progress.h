#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace weaveinfer {

/**
 * Qwen3.5 稠密进程单请求、单段前向的缓存更新记录。
 * 按模型层序消费算子的提交事件，不读设备数据。只有本卡流完成且实际布局也通过核对，
 * 执行器才可发布本段进度。异常时丢弃整份记录，不能带入下一段。
 */
class Qwen35CacheProgress {
    std::string_view plan;  ///< 借用加载计划，F 为全注意力，L 为线性注意力，前向期间不可变。
    uint32_t count;         ///< 本段实际输入的 Token 数，单步 Decode 为 1。
    std::size_t next = 0;        ///< 首个尚未收齐更新的层号，按层递增。
    bool window = false;    ///< 本层已提交卷积更新，须收到同层递归更新才可跨层。

public:
    /** 当前算子已提交的写入种类。递归矩阵只转换布局时不产生更新事件。 */
    enum class Write {
        KV,         ///< 全注意力已追加本段 K 和 V。
        Conv,       ///< 线性层已滚动卷积窗口。
        Recurrent   ///< 线性层已用本段输入递推状态矩阵。
    };

    /**
     * 为本段输入建立独立的核对记录，拒绝空计划或空区间。
     * @param layers 本次执行的逐层类型，生命周期覆盖本次前向。
     * @param tokens 本请求本段输入长度，不包括刚采样但未送入模型的 Token。
     */
    Qwen35CacheProgress(std::string_view layers, uint32_t tokens) : plan(layers), count(tokens) {
        if (!count || plan.empty()) throw std::invalid_argument("empty Qwen3.5 cache update");
    }

    /**
     * 核对实际执行层、写入顺序及长度。缺层、重复或错位立即终止，禁止按旧状态续算。
     * @param layer 当前模型层号，从零开始。
     * @param kind 本层刚提交的写入。
     * @param tokens 算子实际处理的输入长度，不含内部补齐位置。
     */
    void Record(int layer, Write kind, int tokens) {
        if (layer < 0 || std::size_t(layer) != next || next >= plan.size() ||
            tokens <= 0 || uint32_t(tokens) != count) {
            throw std::runtime_error("Qwen3.5 cache update at layer " + std::to_string(layer) +
                                     " length " + std::to_string(tokens) + ", expected layer " +
                                     std::to_string(next) + " length " + std::to_string(count));
        }

        if (plan[next] == 'F' && kind == Write::KV) {
            ++next;
        } else if (plan[next] == 'L' && !window && kind == Write::Conv) {
            window = true;
        } else if (plan[next] == 'L' && window && kind == Write::Recurrent) {
            window = false;
            ++next;
        } else {
            throw std::runtime_error("unexpected Qwen3.5 cache write order at layer " + std::to_string(layer));
        }
    }

    /** @return 全部层都已提交本段写入时返回 true，尚需执行器确认设备完成。 */
    bool Complete() const { return next == plan.size(); }
};

} // namespace weaveinfer
