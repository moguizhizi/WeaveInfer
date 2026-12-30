#pragma once

#include "distributed/context_limit.h"
#include "json11.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace weaveinfer::distributed {

/**
 * 从与 Worker 相同的本地模型目录读取文本模型位置上限。缺省兼容旧配置，显式非法值拒绝启动。
 * @param directory 已选中的模型目录，混合模型优先采用 text_config。
 * @return 原始位置上限，零表示配置缺省。实际部署上限由 ResolveContextLimit 确认。
 */
inline uint32_t ReadModelContext(const std::filesystem::path &directory) {
    std::ifstream input(directory / "config.json");
    if (!input) throw std::runtime_error("cannot open model config.json");
    std::string error;
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const auto config = json11::Json::parse(text, error);
    if (!error.empty() || !config.is_object()) throw std::runtime_error("invalid model config.json");
    const auto &model = config["text_config"].is_object() ? config["text_config"] : config;
    const auto &value = model["max_position_embeddings"];
    if (value.is_null()) return 0;
    const auto n = value.number_value();
    if (!value.is_number() || !(n >= 1 && n <= INT32_MAX) || n != std::floor(n))
        throw std::invalid_argument("invalid max_position_embeddings");
    return uint32_t(n);
}

} // namespace weaveinfer::distributed
