# 上游 GGUF 源码会重新打开 fastllm 命名空间。只在这五个编译单元中
# 映射命名空间，保证其定义与项目侧 weaveinfer_gguf.h 的声明一致。
get_filename_component(WEAVEINFER_GGUF_DIR "${CMAKE_CURRENT_LIST_DIR}/../third_party/gguf" ABSOLUTE)
set(WEAVEINFER_GGUF_SOURCES
    "${WEAVEINFER_GGUF_DIR}/gguf.cpp"
    "${WEAVEINFER_GGUF_DIR}/ggml-quant.cpp"
    "${WEAVEINFER_GGUF_DIR}/ggml-iqk.cpp"
    "${WEAVEINFER_GGUF_DIR}/ggml-dequantize.cpp"
    "${WEAVEINFER_GGUF_DIR}/gguf-adapter.cpp")
set_property(SOURCE ${WEAVEINFER_GGUF_SOURCES} APPEND PROPERTY COMPILE_DEFINITIONS fastllm=weaveinfer)
