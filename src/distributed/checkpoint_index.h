#pragma once

#include "json11.hpp"
#include "distributed/weight_loading.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace weaveinfer::distributed::checkpoint {
using Json = json11::Json;
namespace fs = std::filesystem;
constexpr uint64_t kMaxHeaderBytes = 64ULL * 1024 * 1024;

/** 校验输入约束；失败时抛出包含上下文的异常。 */
inline void Require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error("checkpoint: " + message);
    }
}

/** 返回经过溢出检查的非负整数乘积。 */
inline uint64_t Multiply(uint64_t a, uint64_t b) {
    Require(b == 0 || a <= std::numeric_limits<uint64_t>::max() / b, "size overflow");
    return a * b;
}

/** 从 JSON 读取可精确表示的非负整数，拒绝小数、负数和缺失字段。 */
inline uint64_t Integer(const Json &value, const std::string &name) {
    double n = value.number_value();
    Require(value.is_number() && std::isfinite(n) && n >= 0 &&
            n <= 9007199254740991.0 && n == std::floor(n), "invalid integer " + name);
    return static_cast<uint64_t>(n);
}

/** 返回未量化浮点存储宽度；其他 dtype 必须走独立的量化布局适配。 */
inline uint64_t ItemSize(const std::string &dtype, const std::string &name = "") {
    if (dtype != "F16" && dtype != "BF16" && dtype != "F32")
        throw std::runtime_error("checkpoint: unsupported dtype " + dtype +
            (name.empty() ? "" : ": " + name) + " expected=F16/BF16/F32");
    return dtype == "F32" ? 4 : 2;
}

/** 读取指定字节区间，短读/越界失败；不读取该区间以外的张量 payload。 */
inline void ReadAt(std::ifstream &stream, uint64_t offset, uint8_t *destination, uint64_t bytes) {
    Require(offset <= static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) &&
            bytes <= static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()), "I/O size overflow");
    stream.seekg(static_cast<std::streamoff>(offset));
    stream.read(reinterpret_cast<char*>(destination), static_cast<std::streamsize>(bytes));
    Require(stream.good() && static_cast<uint64_t>(stream.gcount()) == bytes, "short read or seek failure");
}

/**
 * 拒绝同一对象内的重复 JSON 字段，避免 json11 默认覆盖前一个字段。
 *
 * 仅接收已通过 json11 语法检查的文本；遍历时跳过字符串中的括号和转义，
 * 键名先解码再比较，因此 Unicode 转义与其字面形式不能绕过重复检查。
 * @param text 已验证语法的 JSON 文本。
 * @param context 出错时报告的配置、索引或 safetensors 文件路径。
 */
inline void RejectDuplicateKeys(const std::string &text, const std::string &context) {
    std::vector<std::set<std::string>> objects;
    size_t position = 0;
    while (position < text.size()) {
        char ch = text[position++];
        if (ch == '{') {
            objects.emplace_back();
        } else if (ch == '}') {
            Require(!objects.empty(), context + ": invalid object nesting");
            objects.pop_back();
        } else if (ch == '"') {
            size_t begin = position - 1;
            while (position < text.size() && text[position] != '"') {
                if (text[position] == '\\') {
                    ++position;
                }
                ++position;
            }
            Require(position < text.size(), context + ": unterminated string");
            ++position;
            size_t next = text.find_first_not_of(" \t\r\n", position);
            if (next != std::string::npos && text[next] == ':') {
                std::string error;
                Json key = Json::parse(text.substr(begin, position - begin), error);
                Require(error.empty() && key.is_string() && !objects.empty(), context + ": invalid object key");
                Require(objects.back().insert(key.string_value()).second,
                        context + ": duplicate JSON key: " + key.string_value());
            }
        }
    }
}

/** 解析有大小上限的 JSON 文本，要求顶层为对象且所有对象的键唯一。 */
inline Json ParseObject(const std::string &text, const std::string &context) {
    std::string error;
    Json json = Json::parse(text, error);
    Require(error.empty() && json.is_object(), context + ": invalid JSON: " + error);
    RejectDuplicateKeys(text, context);
    return json;
}

/** 读取配置/索引文件，不用于读取权重 payload。 */
inline Json ReadJson(const fs::path &path) {
    uint64_t size = fs::file_size(path);
    Require(size > 0 && size <= kMaxHeaderBytes, "invalid JSON size: " + path.string());
    std::ifstream stream(path, std::ios::binary);
    std::string text(static_cast<size_t>(size), '\0');
    ReadAt(stream, 0, reinterpret_cast<uint8_t*>(&text[0]), size);
    return ParseObject(text, path.string());
}

/**
 * 读取 HF 模型配置的公共部分。复用文件大小、对象格式和重复键校验，具体架构由适配器判断。
 * @param directory Worker 看到的模型根目录。
 * @return 本次加载独占的完整配置对象。缺少模型类型或通用尺寸非法时拒绝加载。
 */
inline Json ReadModelConfig(const fs::path &directory) {
    Json root = ReadJson(directory / "config.json");
    Require(!root["model_type"].string_value().empty(), "invalid model_type");
    const Json &text = root["text_config"];
    Require(text.is_null() || text.is_object(), "invalid text_config");
    const auto &fields = text.is_object() ? text : root;
    for (const char *name : {"vocab_size", "hidden_size", "num_hidden_layers"}) {
        if (fields.object_items().count(name)) {
            auto n = Integer(fields[name], name);
            Require(n && n <= std::numeric_limits<int>::max(), std::string("invalid model dimension ") + name);
        }
    }
    return root;
}

/** Worker 加载期使用的通用浮点权重索引，模型执行器另行校验具体布局。 */
struct Index {
    Sources sources; ///< 按原始权重名索引，跨分片不允许重名。

    /** 校验文件头与全部数据区间，只保存 metadata，不读取张量。 */
    void IndexFile(const fs::path &path, size_t maxRank) {
        uint64_t fileSize = fs::file_size(path);
        Require(fileSize >= 8, "truncated safetensors: " + path.string());
        std::ifstream stream(path, std::ios::binary);
        uint8_t prefix[8];
        ReadAt(stream, 0, prefix, 8);
        uint64_t headerSize = 0;
        for (int i = 0; i < 8; ++i) {
            headerSize |= static_cast<uint64_t>(prefix[i]) << (8 * i);
        }
        Require(headerSize > 0 && headerSize <= kMaxHeaderBytes && headerSize <= fileSize - 8,
                "invalid safetensors header size: " + path.string());
        std::string text(static_cast<size_t>(headerSize), '\0');
        ReadAt(stream, 8, reinterpret_cast<uint8_t*>(&text[0]), headerSize);
        Json header = ParseObject(text, path.string());
        uint64_t base = 8 + headerSize;
        std::vector<std::pair<uint64_t, uint64_t>> intervals;

        for (const auto &entry : header.object_items()) {
            if (entry.first == "__metadata__") {
                continue;
            }
            const Json &meta = entry.second;
            Require(meta.is_object() && meta["dtype"].is_string(), "invalid tensor " + entry.first);
            SourceTensor tensor;
            tensor.file = path;
            tensor.fileSize = fileSize;
            tensor.dtype = meta["dtype"].string_value();
            uint64_t elements = 1;
            Require(meta["shape"].is_array() && !meta["shape"].array_items().empty() &&
                    meta["shape"].array_items().size() <= maxRank, "unexpected tensor rank: " + entry.first);
            for (const auto &dimension : meta["shape"].array_items()) {
                uint64_t dim = Integer(dimension, entry.first + ".shape");
                Require(dim > 0, "zero dimension: " + entry.first);
                tensor.shape.push_back(dim);
                elements = Multiply(elements, dim);
            }
            Require(meta["data_offsets"].is_array() && meta["data_offsets"].array_items().size() == 2,
                    "invalid offsets: " + entry.first);
            uint64_t begin = Integer(meta["data_offsets"][0], entry.first + ".offset_begin");
            uint64_t end = Integer(meta["data_offsets"][1], entry.first + ".offset_end");
            tensor.bytes = Multiply(elements, ItemSize(tensor.dtype, entry.first));
            Require(begin <= end && end <= fileSize - base && end - begin == tensor.bytes,
                    "tensor size/offset mismatch: " + entry.first + " expected_bytes=" +
                    std::to_string(tensor.bytes) + " actual=[" + std::to_string(begin) + "," +
                    std::to_string(end) + ") payload_bytes=" + std::to_string(fileSize - base));
            tensor.offset = base + begin;
            Require(sources.emplace(entry.first, tensor).second, "duplicate tensor: " + entry.first);
            intervals.push_back({begin, end});
        }

        std::sort(intervals.begin(), intervals.end());
        uint64_t end = 0;
        for (const auto &interval : intervals) {
            Require(interval.first == end, "overlapping or noncontiguous safetensors payload: " + path.string());
            end = interval.second;
        }
        Require(end == fileSize - base, "unindexed safetensors payload: " + path.string());
    }

    /**
     * 打开标准 HF 单文件或分片索引，验证映射与真实文件头一致。
     * @param directory 模型根目录。
     * @param maxRank 张量最大维数。
     * @param observe 预读时在访问前登记每份文件，包含可能不存在的分片索引。
     */
    void IndexDirectory(const fs::path &directory, size_t maxRank,
                        const std::function<void(const fs::path &)> &observe = nullptr) {
        fs::path index = directory / "model.safetensors.index.json";
        if (observe) observe(index);
        if (!fs::exists(index)) {
            if (observe) observe(directory / "model.safetensors");
            IndexFile(directory / "model.safetensors", maxRank);
            return;
        }
        Json mapping = ReadJson(index)["weight_map"];
        Require(mapping.is_object() && !mapping.object_items().empty(), "invalid weight_map");
        std::set<std::string> files;
        for (const auto &entry : mapping.object_items()) {
            std::string name = entry.second.string_value();
            Require(entry.second.is_string() && !name.empty() && fs::path(name).filename() == fs::path(name) &&
                    fs::path(name).extension() == ".safetensors", "invalid weight_map file: " + name);
            files.insert(name);
        }
        for (const auto &name : files) {
            if (observe) observe(directory / name);
            IndexFile(directory / name, maxRank);
        }
        Require(sources.size() == mapping.object_items().size(), "weight_map/header tensor count mismatch");
        for (const auto &entry : mapping.object_items()) {
            auto found = sources.find(entry.first);
            Require(found != sources.end() && found->second.file.filename().string() == entry.second.string_value(),
                    "weight_map/header mismatch: " + entry.first);
        }
    }
};
} // namespace weaveinfer::distributed::checkpoint
