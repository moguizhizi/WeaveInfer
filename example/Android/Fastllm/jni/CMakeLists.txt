cmake_minimum_required(VERSION 3.18.1)
project("weaveinfer_jni")

set(WEAVEINFER_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --std=c++17 -O2 -march=armv8.2-a+fp16")

file(GLOB CPU_DEVICE_FILES "${WEAVEINFER_ROOT}/src/devices/cpu/*.cpp")
file(GLOB BLOCK_FILES "${WEAVEINFER_ROOT}/src/blocks/*.cpp")
file(GLOB GRAPH_MODEL_FILES "${WEAVEINFER_ROOT}/src/models/graph/*.cpp")

include("${WEAVEINFER_ROOT}/cmake/WeaveInferGGUF.cmake")
set(WEAVEINFER_SOURCES
    ${WEAVEINFER_ROOT}/src/fastllm.cpp
    ${WEAVEINFER_ROOT}/src/device.cpp
    ${WEAVEINFER_ROOT}/src/model.cpp
    ${WEAVEINFER_ROOT}/src/executor.cpp
    ${WEAVEINFER_ROOT}/src/template.cpp
    ${WEAVEINFER_ROOT}/src/graph.cpp
    ${WEAVEINFER_ROOT}/src/tokenizer.cpp
    ${WEAVEINFER_ROOT}/src/devices/cpu/cpudevice.cpp
    ${WEAVEINFER_ROOT}/src/devices/cpu/cpudevicebatch.cpp
    ${WEAVEINFER_ROOT}/src/models/graphllm.cpp
    ${WEAVEINFER_ROOT}/src/models/chatglm.cpp
    ${WEAVEINFER_ROOT}/src/models/moss.cpp
    ${WEAVEINFER_ROOT}/src/models/llama.cpp
    ${WEAVEINFER_ROOT}/src/models/qwen.cpp
    ${WEAVEINFER_ROOT}/src/models/basellm.cpp
    ${WEAVEINFER_ROOT}/src/models/glm.cpp
    ${WEAVEINFER_ROOT}/src/models/minicpm.cpp
    ${WEAVEINFER_ROOT}/src/models/minicpm3.cpp
    ${WEAVEINFER_ROOT}/src/models/internlm2.cpp
    ${WEAVEINFER_ROOT}/src/models/bert.cpp
    ${WEAVEINFER_ROOT}/src/models/moe.cpp
    ${WEAVEINFER_ROOT}/src/models/deepseekv2.cpp
    ${WEAVEINFER_ROOT}/src/models/phi3.cpp
    ${WEAVEINFER_ROOT}/src/models/xlmroberta.cpp
    ${WEAVEINFER_ROOT}/src/models/cogvlm.cpp
    ${WEAVEINFER_ROOT}/src/models/qwen3.cpp
    ${WEAVEINFER_ROOT}/src/models/qwen3_moe.cpp
    ${WEAVEINFER_ROOT}/src/models/qwen3_next.cpp
    ${WEAVEINFER_ROOT}/src/models/minimax.cpp
    ${WEAVEINFER_ROOT}/src/models/hunyuan.cpp
    ${WEAVEINFER_ROOT}/src/models/ernie4_5.cpp
    ${WEAVEINFER_ROOT}/src/models/pangu_moe.cpp
    ${WEAVEINFER_ROOT}/src/models/glm4_moe.cpp
    ${WEAVEINFER_ROOT}/src/models/glm5_moe_dsa.cpp
    ${WEAVEINFER_ROOT}/src/models/gpt_oss.cpp
    ${WEAVEINFER_ROOT}/src/models/minimax_m2.cpp
    ${WEAVEINFER_ROOT}/src/models/qwen2.cpp
    ${WEAVEINFER_ROOT}/src/models/gemma4.cpp
    ${WEAVEINFER_ROOT}/third_party/json11/json11.cpp
    ${WEAVEINFER_GGUF_SOURCES}
    ${CPU_DEVICE_FILES}
    ${BLOCK_FILES}
    ${GRAPH_MODEL_FILES})

include_directories(
    ${WEAVEINFER_ROOT}/include
    ${WEAVEINFER_ROOT}/include/utils
    ${WEAVEINFER_ROOT}/include/models
    ${WEAVEINFER_ROOT}/include/blocks
    ${WEAVEINFER_ROOT}/include/devices/cpu
    ${WEAVEINFER_ROOT}/third_party/json11
    ${WEAVEINFER_ROOT}/third_party/gguf
    ${WEAVEINFER_ROOT}/third_party/flashinfer)

add_library(weaveinfer SHARED ${WEAVEINFER_SOURCES} jni_bridge.cpp)
find_library(log-lib log)
target_link_libraries(weaveinfer ${log-lib})
