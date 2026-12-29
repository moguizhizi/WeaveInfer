#pragma once

#include "json11.hpp"
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace weaveinfer::distributed::session {

/**
 * 检查已解码的键或字符串，拒绝过长编码、代理码点以及超出 Unicode 范围的字节。
 * @param text JSON 解码后的 UTF-8 字节串，允许转义产生的零字节。
 * @return 所有字符都是合法 Unicode 标量时为真。
 */
inline bool ValidSessionText(const std::string &text) {
    for (size_t i = 0; i < text.size();) {
        const auto head = static_cast<unsigned char>(text[i++]);
        if (head < 0x80) continue;
        if (head < 0xc2 || head > 0xf4) return false;
        const size_t count = head < 0xe0 ? 1 : head < 0xf0 ? 2 : 3;
        if (count > text.size() - i) return false;
        const auto second = static_cast<unsigned char>(text[i]);
        if ((head == 0xe0 && second < 0xa0) || (head == 0xed && second >= 0xa0) ||
            (head == 0xf0 && second < 0x90) || (head == 0xf4 && second >= 0x90)) return false;
        for (size_t j = 0; j < count; ++j)
            if ((static_cast<unsigned char>(text[i++]) & 0xc0) != 0x80) return false;
    }
    return true;
}

/**
 * 遍历解析器已限制深度的对象，检查文本、有限数值并统计保留下来的所有键。
 * @param value 本次请求树中的一个节点，不修改其内容。
 * @return 所有层级的键数，非法值抛出协议错误。
 */
inline size_t SessionFields(const json11::Json &value) {
    if ((value.is_number() && !std::isfinite(value.number_value())) ||
        (value.is_string() && !ValidSessionText(value.string_value())))
        throw std::runtime_error("invalid session JSON value");

    size_t count = 0;
    if (value.is_object()) {
        for (const auto &entry : value.object_items()) {
            if (!ValidSessionText(entry.first)) throw std::runtime_error("invalid session JSON key");
            count += 1 + SessionFields(entry.second);
        }
    } else if (value.is_array()) {
        for (const auto &item : value.array_items()) count += SessionFields(item);
    }
    return count;
}

/**
 * 在登记提交、关联取消或加载单次请求前校验完整 JSON 对象。
 *
 * json11 按已解码键写入映射，重复键会覆盖旧值。合法 JSON 中每个字符串外的冒号
 * 恰好对应一个字段，覆盖只能减少可见字段总数。比较两者也能识别转义后的同名键，
 * 无需复制请求树或在公共层解释模型数据。
 * @param body 已核实长度的完整请求正文，不含网络序帧头。
 * @return 唯一且有效的对象，语法或字段有歧义时抛出协议错误。
 */
inline json11::Json ParseSessionObject(const std::string &body) {
    std::string error;
    auto result = json11::Json::parse(body, error);
    if (!error.empty() || !result.is_object()) throw std::runtime_error("invalid session JSON");

    size_t fields = 0;
    bool quoted = false;
    for (size_t i = 0; i < body.size(); ++i) {
        if (quoted && body[i] == '\\') ++i;
        else if (body[i] == '"') quoted = !quoted;
        else if (!quoted && body[i] == ':') ++fields;
    }
    if (fields != SessionFields(result)) throw std::runtime_error("duplicate session JSON key");
    return result;
}

/**
 * 将生成回执追加到单次报告或常驻响应帧，保留原请求中采样参数的双精度值。
 *
 * json11 默认只输出小数点后 12 位，可能将非零温度写成零。只展开回执和原请求
 * 两层对象，Token 数组、步骤记录、诊断数据及不带请求的中间事件仍由原编码器输出。
 * @param message 本次回执或其 request 对象，不修改请求及实际采样参数。
 * @param out 调用方独占的输出，可已有帧头占位。编码失败时不得发送部分内容。
 * @param request 仅递归写入原请求时为真，其他同名字段不受影响。
 */
inline void AppendSessionReport(const json11::Json &message, std::string &out, bool request = false) {
    if (!request && !message["request"].is_object()) {
        message.dump(out);
        return;
    }

    out += "{\n";
    bool first = true;
    for (const auto &[name, value] : message.object_items()) {
        if (!first) out += ",\n";
        first = false;
        out += request ? "\t\t" : "\t";
        json11::Json(name).dump(out);
        out += ": ";
        if (!request && name == "request") {
            AppendSessionReport(value, out, true);
        } else if (request && (name == "temperature" || name == "top_p" || name == "repeat_penalty") &&
                   value.is_number() && !value.ll_value()) {
            // 解析得到的非零整数沿用原整数编码，避免转成 double 丢失低位。
            if (!std::isfinite(value.number_value())) throw std::runtime_error("invalid session sampling value");
            std::ostringstream number;
            number.imbue(std::locale::classic());
            number << std::setprecision(std::numeric_limits<double>::max_digits10) << value.number_value();
            if (!number) throw std::runtime_error("cannot encode session sampling value");
            out += number.str();
        } else {
            value.dump(out);
        }
    }
    out += request ? "\n\t}" : "\n}";
}

} // namespace weaveinfer::distributed::session
