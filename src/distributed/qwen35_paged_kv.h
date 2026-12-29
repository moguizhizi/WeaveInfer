#pragma once

#include "fastllm.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace weaveinfer::distributed::qwen35 {

/** 稠密 Worker 的本卡全注意力布局。加载时确定，不持有公共页池或请求页的引用。 */
struct KVLayout {
    int pageLen{};  ///< 单页的 Token 容量，首版为 128。
    int heads{};    ///< 本卡 KV 头数，TP1 等于配置的 KV 总头数。
    int width{};    ///< 每个头的 FP16 元素数。

    /** 检查单个 K 或 V 物理池的 FP16 设备布局，不依赖请求是否已创建。 */
    bool ValidPool(const PagedCacheManager &pool) const;

    /**
     * 核对单个 K 或 V 的逻辑长度、物理池布局及本请求持有的页号。
     * @param cache 请求借用的逻辑缓存，形状为 [heads, end, width]。
     * @param end 本轮已完成的 Token 位置上界，不包含该位置。
     * @return 页表可在本卡安全寻址时返回 true。
     */
    bool Valid(const Data &cache, int end) const;
};

/** 仅显式启用的单轮写页检查。记录边界或所有验证位置，回退前读出实际页内容，不保留设备指针。 */
class KVProbe {
    KVLayout layout;  ///< 本次采样沿用的加载布局。
    int start;        ///< 本轮首个输入的逻辑位置，从零计数。
    int end;          ///< 本轮输入的逻辑位置上界，不包含该位置。
    bool verification; ///< 当前段为主模型验证时，所有位置均须检查，包括可能被拒绝的后缀。
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file;  ///< 仅创建新文件，异常时自动关闭。
    std::vector<uint16_t> row;  ///< 复用的主机缓冲，按头号保存一个位置的 FP16 原始位。

    /**
     * 写入一个位置所有头的 FP16 数据，失败时中止诊断。
     * @param layer 模型层号。
     * @param value 为 true 时记录 V，否则记录 K。
     * @param position 请求内从零计数的逻辑位置。
     * @param page 本卡物理页号，写页前的参考张量按头排列时记 -1，按位置排列时记 -2。
     * @param offset 页内或参考张量内的 Token 偏移。
     * @param capacity 页池总页数，参考张量则为本轮 Token 数。
     */
    void Write(int layer, bool value, int position, int page, int offset, int capacity);

public:
    /**
     * 为本次边界采样或预测验证打开独立文件，文件已存在或无法创建时抛出异常。
     * @param path 本次运行目录下对应上下文、资源代次和输入区间的新文件。
     * @param dims 加载时确定的本卡布局。
     * @param begin 本轮的首个输入位置。
     * @param limit 本轮输入位置上界，不包含该位置。
     * @param verify 为真时记录完整验证区间，普通写页仍只检查首个页边界。
     */
    KVProbe(const std::string &path, KVLayout dims, int begin, int limit, bool verify = false);

    /**
     * 从写页前的独立张量收集参考值，返回前结束对临时张量的读取。
     * @param layer 模型层号。
     * @param value 为 true 时读取 V，否则读取旋转位置编码后的 K。
     * @param input 本轮 FP16 张量 [heads, end-start, width]，验证时也允许 [1, end-start, heads, width]。
     */
    void BeforeAppend(int layer, bool value, const Data &input);

    /**
     * 从已完成写入的页池还原边界，跨页后也复查此前写过的尾部位置。
     * @param layer 模型层号。
     * @param value 为 true 时读取 V，否则读取 K。
     * @param cache 已通过布局校验的本请求缓存。
     */
    void AfterAppend(int layer, bool value, const Data &cache);

    /** 检查缓冲写入及关闭结果，错误由 Worker 作为本轮执行失败上报。 */
    void Finish();
};

}  // namespace weaveinfer::distributed::qwen35
