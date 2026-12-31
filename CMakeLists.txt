cmake_minimum_required(VERSION 3.5)

project(WeaveInfer LANGUAGES CXX)

option(USE_NUMAS "use numas" ON)

option(USE_CUDA "use CUDA" OFF)
option(CUDA_NO_TENSOR_CORE "Optimize for legacy CUDA GPUs which has Tensor Core." OFF)
option(CUDA_MEM_DEBUG "Enable CUDA memory pool debug logging" OFF)

option(USE_ROCM "use ROCm" OFF)

option(USE_TFACC "use tfacc" OFF)

option(PY_API "python api" OFF)

option(USE_MMAP "use mmap" OFF)

option(USE_SENTENCEPIECE "use sentencepiece" OFF)

option(USE_IVCOREX "use iluvatar corex gpu" OFF)

option(BUILD_CLI "build cli" OFF)

option(UNIT_TEST "build unit tests" OFF)

option(BUILD_PROCESS_TP "build Linux process TP infrastructure (experimental)" OFF)

if(NOT DEFINED CUDA_ARCH)
    if(DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CUDA_ARCH "${CMAKE_CUDA_ARCHITECTURES}")
    else()
        set(CUDA_ARCH "native")
    endif()
endif()

# ROCm device detection function
function(detect_rocm_devices)
    if(USE_ROCM)
        # Try to find rocminfo
        find_program(ROCMINFO rocminfo PATHS ${ROCM_PATH}/bin /opt/rocm/bin)
        
        if(ROCMINFO)
            # Execute rocminfo to get device info
            execute_process(
                COMMAND ${ROCMINFO}
                OUTPUT_VARIABLE ROCMINFO_OUTPUT
                ERROR_QUIET
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
            
            # Parse the output to find device architectures
            set(DETECTED_ARCHS "")
            set(HAS_MI50 FALSE)
            
            # Extract gfx architectures from rocminfo output
            string(REGEX MATCHALL "Name:[ \t]+gfx[0-9a-f]+" GFX_MATCHES "${ROCMINFO_OUTPUT}")
            foreach(MATCH ${GFX_MATCHES})
                string(REGEX REPLACE "Name:[ \t]+" "" ARCH ${MATCH})
                list(APPEND DETECTED_ARCHS ${ARCH})
                if(${ARCH} STREQUAL "gfx906")
                    set(HAS_MI50 TRUE)
                endif()
            endforeach()
            
            # Also check for device names containing MI50
            string(REGEX MATCH "Marketing Name:[ \t]+[^\n]*MI50" MI50_MATCH "${ROCMINFO_OUTPUT}")
            if(MI50_MATCH)
                set(HAS_MI50 TRUE)
            endif()
            
            # Remove duplicates
            if(DETECTED_ARCHS)
                list(REMOVE_DUPLICATES DETECTED_ARCHS)
            endif()
            
            # Set parent scope variables
            set(ROCM_DETECTED_ARCHS "${DETECTED_ARCHS}" PARENT_SCOPE)
            set(ROCM_HAS_MI50 ${HAS_MI50} PARENT_SCOPE)
        else()
            message(WARNING "rocminfo not found, cannot auto-detect ROCm devices")
            set(ROCM_DETECTED_ARCHS "" PARENT_SCOPE)
            set(ROCM_HAS_MI50 FALSE PARENT_SCOPE)
        endif()
    endif()
endfunction()

# Call device detection
detect_rocm_devices()

# Set ROCM_ARCH based on detection or use default
if(USE_ROCM)
    if(NOT DEFINED ROCM_ARCH)
        if(ROCM_DETECTED_ARCHS)
            # Use detected architectures
            set(ROCM_ARCH "${ROCM_DETECTED_ARCHS}")
            message(STATUS "Auto-detected ROCm architectures: ${ROCM_ARCH}")
        else()
            # Use default if detection failed
            set(ROCM_ARCH "gfx908;gfx90a;gfx1100")
            message(STATUS "ROCM_ARCH not set and auto-detection failed, using default: ${ROCM_ARCH}")
        endif()
    else()
        message(STATUS "Using user-specified ROCM_ARCH: ${ROCM_ARCH}")
        # Check if user specified gfx906
        if("gfx906" IN_LIST ROCM_ARCH)
            set(ROCM_HAS_MI50 TRUE)
            message(STATUS "gfx906 (MI50) found in user-specified ROCM_ARCH")
        endif()
    endif()
    
    # Report MI50 detection status
    if(ROCM_HAS_MI50)
        message(STATUS "MI50 device detected (gfx906)")
    endif()
endif()

message(STATUS "USE_NUMAS: ${USE_NUMAS}")

message(STATUS "USE_CUDA: ${USE_CUDA}")

message(STATUS "USE_ROCM: ${USE_ROCM}")

message(STATUS "CUDA_ARCH: ${CUDA_ARCH}")

message(STATUS "USE_TFACC: ${USE_TFACC}")

message(STATUS "For legacy CUDA GPUs: ${CUDA_NO_TENSOR_CORE}")

message(STATUS "CUDA_MEM_DEBUG: ${CUDA_MEM_DEBUG}")

message(STATUS "PYTHON_API: ${PY_API}")

message(STATUS "BUILD_CLI: ${BUILD_CLI}")

message(STATUS "USE_SENTENCEPIECE: ${USE_SENTENCEPIECE}")

message(STATUS "USE_IVCOREX: ${USE_IVCOREX}")

message(STATUS "MAKE_WHL_X86: ${MAKE_WHL_X86}")

set(CMAKE_BUILD_TYPE "Release")

string(REGEX REPLACE "^([0-9]+)\\.[0-9]+\\.[0-9]+$" "\\1" CXX_MAJOR_VERSION "${CMAKE_CXX_COMPILER_VERSION}")

if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread --std=c++17 -O2")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    string(REPLACE "/Ob2" "/Ob1 /Gy" CMAKE_CXX_FLAGS_RELEASE ${CMAKE_CXX_FLAGS_RELEASE})
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DNOMINMAX /std:c++17 /arch:AVX2 /source-charset:utf-8")
    if (CXX_MAJOR_VERSION GREATER_EQUAL 19 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
        set_source_files_properties(
            "src/devices/cpu/avx512f.cpp"
            PROPERTIES
            COMPILE_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX10.1"
        )
        set_source_files_properties(
            "src/devices/cpu/avx512bf16.cpp"
            PROPERTIES
            COMPILE_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX10.1"
        )
        set_source_files_properties(
            "src/devices/cpu/avx512vnni.cpp"
            PROPERTIES
            COMPILE_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX10.1"
        )
    endif()
else()
    if (MAKE_WHL_X86)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread --std=c++17 -O2 -mavx -mavx2 -mf16c -mfma -static-libstdc++ -static-libgcc -fPIC -Wl,-Bsymbolic -Wl,--exclude-libs,ALL")
    else()
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread --std=c++17 -O2 -march=native")
    endif()
    message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")
    if (CXX_MAJOR_VERSION GREATER_EQUAL 10 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
        set_source_files_properties(
            "src/devices/cpu/avx512f.cpp"
            PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl"
        )
        
        set_source_files_properties(
            "src/devices/cpu/avx512bf16.cpp"
            PROPERTIES
            COMPILE_OPTIONS "-mavx512bf16;-mavx512f;-mavx512bw;-mavx512vl"
        )
        set_source_files_properties(
            "src/devices/cpu/avx512vnni.cpp"
            PROPERTIES
            COMPILE_OPTIONS "-mavx512vnni;-mavx512f"
        )
        set(AMX_COMPILE_OPTIONS "-mavx512bf16;-mavx512f;-mavx512bw;-mavx512vl")
        if (CXX_MAJOR_VERSION GREATER_EQUAL 11)
            list(APPEND AMX_COMPILE_OPTIONS "-mamx-tile" "-mamx-bf16")
            message(STATUS "AMX support enabled (g++ >= 11)")
        endif()
        set_source_files_properties(
            "src/devices/cpu/amx.cpp"
            PROPERTIES
            COMPILE_OPTIONS "${AMX_COMPILE_OPTIONS}"
        )
    endif()
endif()


message(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")
file(GLOB GRAPH_MODEL_FILES "src/models/graph/*.cpp")
file(GLOB BLOCK_FILES "src/blocks/*.cpp")
file(GLOB CPU_DEVICE_FILES "src/devices/cpu/*.cpp")
include(cmake/WeaveInferGGUF.cmake)
set(WEAVEINFER_CXX_SOURCES src/fastllm.cpp src/device.cpp src/model.cpp src/executor.cpp src/template.cpp src/graph.cpp src/tokenizer.cpp
        src/hicache.cpp src/hicache_store.cpp src/hicache_paged.cpp
        src/devices/disk/diskdevice.cpp
        src/models/graphllm.cpp src/models/chatglm.cpp src/models/moss.cpp src/models/llama.cpp src/models/qwen.cpp src/models/basellm.cpp
        src/models/glm.cpp src/models/minicpm.cpp src/models/minicpm3.cpp src/models/internlm2.cpp src/models/bert.cpp src/models/moe.cpp src/models/deepseekv2.cpp src/models/deepseekv4.cpp
        src/models/phi3.cpp src/models/xlmroberta.cpp src/models/cogvlm.cpp src/models/qwen3.cpp src/models/qwen3_moe.cpp src/models/hy_v3.cpp src/models/qwen3_next.cpp src/models/kimi_k3.cpp
        src/models/minimax.cpp src/models/hunyuan.cpp
        src/models/ernie4_5.cpp src/models/pangu_moe.cpp src/models/glm4_moe.cpp src/models/glm5_moe_dsa.cpp src/models/gpt_oss.cpp
        src/models/minimax_m2.cpp src/models/qwen2.cpp src/models/qwen3_5.cpp src/models/gemma4.cpp src/models/step3p5.cpp src/models/laguna.cpp
        third_party/json11/json11.cpp
        ${WEAVEINFER_GGUF_SOURCES}
        ${CPU_DEVICE_FILES}
        ${BLOCK_FILES}
        ${GRAPH_MODEL_FILES})

include_directories(include)
include_directories(include/utils)
include_directories(include/models)
include_directories(include/blocks)
include_directories(include/devices/cpu)
include_directories(include/devices/disk)
include_directories(third_party/json11)
include_directories(third_party/gguf)
include_directories(third_party/flashinfer)

# 独立的 HiCache 启动配置和主机池验收，不依赖 CUDA 或模型权重。
add_executable(weaveinfer_hicache_check EXCLUDE_FROM_ALL
        test/distributed/hicache_check.cpp src/hicache.cpp third_party/json11/json11.cpp)
target_compile_features(weaveinfer_hicache_check PRIVATE cxx_std_17)
add_executable(weaveinfer_hicache_store_check EXCLUDE_FROM_ALL
        test/distributed/hicache_store_check.cpp src/hicache.cpp src/hicache_store.cpp third_party/json11/json11.cpp)
target_compile_definitions(weaveinfer_hicache_store_check PRIVATE WEAVEINFER_HICACHE_HOST_TEST)
target_compile_features(weaveinfer_hicache_store_check PRIVATE cxx_std_17)
add_executable(weaveinfer_hicache_queue_check EXCLUDE_FROM_ALL
        test/distributed/hicache_queue_check.cpp src/hicache.cpp src/hicache_store.cpp third_party/json11/json11.cpp)
target_compile_definitions(weaveinfer_hicache_queue_check PRIVATE WEAVEINFER_HICACHE_HOST_TEST)
target_compile_features(weaveinfer_hicache_queue_check PRIVATE cxx_std_17)

if (USE_MMAP)
    add_compile_definitions(USE_MMAP)
endif()

if (USE_SENTENCEPIECE)
    set(CMAKE_CXX_STANDARD 17)
    add_compile_definitions(USE_SENTENCEPIECE)
    set(WEAVEINFER_LINKED_LIBS ${WEAVEINFER_LINKED_LIBS} sentencepiece)
endif()

if (USE_CUDA)
    enable_language(CUDA)
    add_library(weaveinfer_weight_offload STATIC src/weight_offload.cpp)
    set_target_properties(weaveinfer_weight_offload PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(weaveinfer_weight_offload PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    if (NOT USE_ROCM)
        add_compile_definitions(WEAVEINFER_CUDA_WEIGHT_OFFLOAD)
        list(APPEND WEAVEINFER_CXX_SOURCES src/thread_weight_offload.cpp)
        # Qwen3.5 的 C++ 翻译单元经 worker_cuda_graph.h 引用 CUDA Runtime。
        set_property(SOURCE src/thread_weight_offload.cpp src/models/qwen3_5.cpp APPEND PROPERTY
            INCLUDE_DIRECTORIES "${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
        list(APPEND WEAVEINFER_LINKED_LIBS weaveinfer_weight_offload)
    endif()
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/fastllm_cccl.cmake")
    if (CMAKE_BUILD_TYPE STREQUAL "Release" AND CMAKE_CUDA_FLAGS_RELEASE STREQUAL "")
        set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "CUDA release flags" FORCE)
    endif()
    if ("cuda_std_20" IN_LIST CMAKE_CUDA_COMPILE_FEATURES)
        set(CMAKE_CUDA_STANDARD 20)
    else()
        set(CMAKE_CUDA_STANDARD 17)
        message(STATUS "CUDA20 is unavailable for this CMake/NVCC combination, falling back to CUDA17")
    endif()
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>)
    # TurboMind s884 内核（third_party/turbomind）依赖这些 nvcc 特性。
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
    set(WEAVEINFER_CUDA_ARCHITECTURES ${CUDA_ARCH})
    if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
        set(WEAVEINFER_CUDA_ARCHITECTURES_NORMALIZED "")
        foreach(WEAVEINFER_CUDA_ARCH IN LISTS WEAVEINFER_CUDA_ARCHITECTURES)
            if (WEAVEINFER_CUDA_ARCH STREQUAL "100")
                if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
                    list(APPEND WEAVEINFER_CUDA_ARCHITECTURES_NORMALIZED "100f")
                else()
                    list(APPEND WEAVEINFER_CUDA_ARCHITECTURES_NORMALIZED "100a")
                endif()
            elseif (WEAVEINFER_CUDA_ARCH STREQUAL "120")
                if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
                    list(APPEND WEAVEINFER_CUDA_ARCHITECTURES_NORMALIZED "120f")
                else()
                    list(APPEND WEAVEINFER_CUDA_ARCHITECTURES_NORMALIZED "120a")
                endif()
            elseif (WEAVEINFER_CUDA_ARCH STREQUAL "121")
                if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
                    list(APPEND WEAVEINFER_CUDA_ARCHITECTURES_NORMALIZED "121f")
                else()
                    list(APPEND WEAVEINFER_CUDA_ARCHITECTURES_NORMALIZED "121a")
                endif()
            else()
                list(APPEND WEAVEINFER_CUDA_ARCHITECTURES_NORMALIZED "${WEAVEINFER_CUDA_ARCH}")
            endif()
        endforeach()
        set(WEAVEINFER_CUDA_ARCHITECTURES ${WEAVEINFER_CUDA_ARCHITECTURES_NORMALIZED})
    endif()
    message(STATUS "Effective CUDA architectures: ${WEAVEINFER_CUDA_ARCHITECTURES}")
    add_compile_definitions(USE_CUDA)
    add_executable(weaveinfer_hicache_cuda_check EXCLUDE_FROM_ALL
        test/distributed/hicache_cuda_check.cu src/devices/cuda/hicache_transfer.cu
        src/hicache.cpp src/hicache_store.cpp third_party/json11/json11.cpp)
    target_compile_features(weaveinfer_hicache_cuda_check PRIVATE cxx_std_17)
    set_target_properties(weaveinfer_hicache_cuda_check PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${WEAVEINFER_CUDA_ARCHITECTURES}")
    if (CUDA_NO_TENSOR_CORE)
        add_compile_definitions(CUDA_NO_TENSOR_CORE)
    endif()
    if (CUDA_MEM_DEBUG)
        add_compile_definitions(CUDA_MEM_DEBUG)
    endif()
    include_directories(include/devices/cuda)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/devices/cuda/linear/marlin_dense_fp8)
    set(WEAVEINFER_CUTLASS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass")
    set(WEAVEINFER_CUTLASS_FP8_ARCH_ENABLED OFF)
    set(WEAVEINFER_CUTLASS_FP8_SM89_ENABLED OFF)
    set(WEAVEINFER_CUTLASS_FP8_SM90_ENABLED OFF)
    set(WEAVEINFER_CUTLASS_FP8_SM120_ENABLED OFF)
    set(WEAVEINFER_CUTLASS_FP8_SM121_ENABLED OFF)
    foreach(WEAVEINFER_CUDA_ARCH IN LISTS WEAVEINFER_CUDA_ARCHITECTURES)
        if (WEAVEINFER_CUDA_ARCH STREQUAL "89")
            set(WEAVEINFER_CUTLASS_FP8_SM89_ENABLED ON)
        elseif (WEAVEINFER_CUDA_ARCH STREQUAL "90a" OR
            WEAVEINFER_CUDA_ARCH STREQUAL "9.0a")
            set(WEAVEINFER_CUTLASS_FP8_ARCH_ENABLED ON)
            set(WEAVEINFER_CUTLASS_FP8_SM90_ENABLED ON)
        endif()
        if (WEAVEINFER_CUDA_ARCH STREQUAL "120a" OR WEAVEINFER_CUDA_ARCH STREQUAL "120f")
            set(WEAVEINFER_CUTLASS_FP8_SM120_ENABLED ON)
        elseif (WEAVEINFER_CUDA_ARCH STREQUAL "121a" OR WEAVEINFER_CUDA_ARCH STREQUAL "121f")
            set(WEAVEINFER_CUTLASS_FP8_SM121_ENABLED ON)
        endif()
    endforeach()
    if (WEAVEINFER_CUTLASS_FP8_SM89_ENABLED AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.4)
        set(WEAVEINFER_CUTLASS_FP8_ARCH_ENABLED ON)
    endif()
    if ((WEAVEINFER_CUTLASS_FP8_SM120_ENABLED OR WEAVEINFER_CUTLASS_FP8_SM121_ENABLED) AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
        set(WEAVEINFER_CUTLASS_FP8_ARCH_ENABLED ON)
    endif()
    if (NOT WEAVEINFER_CUTLASS_DIR STREQUAL "" AND EXISTS "${WEAVEINFER_CUTLASS_DIR}/include/cutlass/cutlass.h" AND
        WEAVEINFER_CUTLASS_FP8_ARCH_ENABLED)
        message(STATUS "CUTLASS FP8 kernels: ON (${WEAVEINFER_CUTLASS_DIR})")
        include_directories("${WEAVEINFER_CUTLASS_DIR}/include")
        if (EXISTS "${WEAVEINFER_CUTLASS_DIR}/tools/util/include")
            include_directories("${WEAVEINFER_CUTLASS_DIR}/tools/util/include")
        endif()
        add_compile_definitions(WEAVEINFER_ENABLE_CUTLASS_FP8)
        if (WEAVEINFER_CUTLASS_FP8_SM89_ENABLED AND
            CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.4)
            add_compile_definitions(WEAVEINFER_CUTLASS_FP8_ENABLE_SM89)
        endif()
        if (WEAVEINFER_CUTLASS_FP8_SM90_ENABLED)
            add_compile_definitions(WEAVEINFER_CUTLASS_FP8_ENABLE_SM90)
        endif()
        if (WEAVEINFER_CUTLASS_FP8_SM120_ENABLED AND
            CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
            add_compile_definitions(WEAVEINFER_CUTLASS_FP8_ENABLE_SM120)
        endif()
        if (WEAVEINFER_CUTLASS_FP8_SM121_ENABLED AND
            CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
            add_compile_definitions(WEAVEINFER_CUTLASS_FP8_ENABLE_SM121)
        endif()
    else()
        message(STATUS "CUTLASS FP8 kernels: OFF (${WEAVEINFER_CUTLASS_DIR})")
    endif()

    # Native NVFP4 W4A4 uses block-scaled Tensor Core instructions.  Keep the
    # feature tied to the exact accelerated architecture variants that CUTLASS
    # requires; a plain PTX-compatible target is not sufficient.
    set(WEAVEINFER_CUTLASS_NVFP4_SM100_ENABLED OFF)
    set(WEAVEINFER_CUTLASS_NVFP4_SM120_ENABLED OFF)
    foreach(WEAVEINFER_CUDA_ARCH IN LISTS WEAVEINFER_CUDA_ARCHITECTURES)
        if (WEAVEINFER_CUDA_ARCH STREQUAL "100a" OR
            WEAVEINFER_CUDA_ARCH STREQUAL "100f" OR
            WEAVEINFER_CUDA_ARCH STREQUAL "10.0a" OR
            WEAVEINFER_CUDA_ARCH STREQUAL "10.0f")
            set(WEAVEINFER_CUTLASS_NVFP4_SM100_ENABLED ON)
        elseif(WEAVEINFER_CUDA_ARCH STREQUAL "120a" OR
               WEAVEINFER_CUDA_ARCH STREQUAL "121a" OR
               WEAVEINFER_CUDA_ARCH STREQUAL "120f" OR
               WEAVEINFER_CUDA_ARCH STREQUAL "121f" OR
               WEAVEINFER_CUDA_ARCH STREQUAL "12.0a" OR
               WEAVEINFER_CUDA_ARCH STREQUAL "12.1a" OR
               WEAVEINFER_CUDA_ARCH STREQUAL "12.0f" OR
               WEAVEINFER_CUDA_ARCH STREQUAL "12.1f")
            set(WEAVEINFER_CUTLASS_NVFP4_SM120_ENABLED ON)
        endif()
    endforeach()
    set(WEAVEINFER_CUTLASS_NVFP4_ENABLED OFF)
    if (EXISTS "${WEAVEINFER_CUTLASS_DIR}/include/cutlass/cutlass.h" AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8 AND
        (WEAVEINFER_CUTLASS_NVFP4_SM100_ENABLED OR WEAVEINFER_CUTLASS_NVFP4_SM120_ENABLED))
        set(WEAVEINFER_CUTLASS_NVFP4_ENABLED ON)
        include_directories("${WEAVEINFER_CUTLASS_DIR}/include")
        include_directories(src/devices/cuda/fp4)
        add_compile_definitions(WEAVEINFER_ENABLE_CUTLASS_NVFP4)
        if (WEAVEINFER_CUTLASS_NVFP4_SM100_ENABLED)
            add_compile_definitions(WEAVEINFER_ENABLE_CUTLASS_NVFP4_SM100)
        endif()
        if (WEAVEINFER_CUTLASS_NVFP4_SM120_ENABLED)
            add_compile_definitions(WEAVEINFER_ENABLE_CUTLASS_NVFP4_SM120)
        endif()
        if (CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
            message(STATUS "CUTLASS NVFP4 W4A4 kernels: ON (PACK16 activation quantization)")
        else()
            message(STATUS "CUTLASS NVFP4 W4A4 kernels: ON (PACK8 activation quantization)")
        endif()
    else()
        message(STATUS "CUTLASS NVFP4 W4A4 kernels: OFF")
    endif()

    set(WEAVEINFER_CUTLASS_W4A8_ARCH_ENABLED OFF)
    foreach(WEAVEINFER_CUDA_ARCH IN LISTS WEAVEINFER_CUDA_ARCHITECTURES)
        if (WEAVEINFER_CUDA_ARCH STREQUAL "90a" OR
            WEAVEINFER_CUDA_ARCH STREQUAL "90" OR
            WEAVEINFER_CUDA_ARCH STREQUAL "9.0a")
            set(WEAVEINFER_CUTLASS_W4A8_ARCH_ENABLED ON)
        endif()
    endforeach()
    set(WEAVEINFER_CUTLASS_W4A8_ENABLED OFF)
    if (NOT WEAVEINFER_CUTLASS_DIR STREQUAL "" AND
        EXISTS "${WEAVEINFER_CUTLASS_DIR}/include/cutlass/cutlass.h" AND
        WEAVEINFER_CUTLASS_W4A8_ARCH_ENABLED AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0)
        set(WEAVEINFER_CUTLASS_W4A8_ENABLED ON)
        include_directories("${WEAVEINFER_CUTLASS_DIR}/include")
        if (EXISTS "${WEAVEINFER_CUTLASS_DIR}/tools/util/include")
            include_directories("${WEAVEINFER_CUTLASS_DIR}/tools/util/include")
        endif()
        add_compile_definitions(WEAVEINFER_ENABLE_CUTLASS_W4A8)
        message(STATUS "CUTLASS W4A8 kernels: ON (${WEAVEINFER_CUTLASS_DIR})")
    else()
        message(STATUS "CUTLASS W4A8 kernels: OFF (${WEAVEINFER_CUTLASS_DIR})")
    endif()

    set(WEAVEINFER_CUTLASS_W8A8_ENABLED OFF)
    if (EXISTS "${WEAVEINFER_CUTLASS_DIR}/include/cutlass/cutlass.h" AND
        ((WEAVEINFER_CUTLASS_FP8_SM90_ENABLED AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.3) OR
         (WEAVEINFER_CUTLASS_FP8_SM120_ENABLED AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)))
        set(WEAVEINFER_CUTLASS_W8A8_ENABLED ON)
        add_compile_definitions(WEAVEINFER_ENABLE_CUTLASS_W8A8)
        if (WEAVEINFER_CUTLASS_FP8_SM90_ENABLED AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.3)
            add_compile_definitions(WEAVEINFER_CUTLASS_W8A8_SM90)
        endif()
        if (WEAVEINFER_CUTLASS_FP8_SM120_ENABLED AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
            add_compile_definitions(WEAVEINFER_CUTLASS_W8A8_SM120)
        endif()
    endif()

    #message(${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
    set(WEAVEINFER_CUDA_SOURCES src/devices/cuda/cudadevice.cpp src/devices/cuda/cudadevicebatch.cpp
        src/devices/cuda/hicache_transfer.cu
        src/devices/cuda/fastllm-cuda.cu
        src/devices/cuda/fastllm-triton-cuda.cu
        src/devices/cuda/fastllm-ggml-cuda.cu
        src/devices/cuda/attention/fastllm-attention-backend.cpp
        src/devices/cuda/attention/fastllm-attention.cu
        src/devices/cuda/attention/paged/fastllm-paged-attention-native.cu
        src/devices/cuda/linear/fastllm-linear-fp32.cu
        src/devices/cuda/linear/fastllm-linear-fp16.cu
        src/devices/cuda/linear/fastllm-linear-bf16.cu
        src/devices/cuda/linear/fastllm-linear-fp8.cu
        src/devices/cuda/linear/fastllm-linear-fp8-marlin.cu
        src/devices/cuda/linear/fastllm-linear-nvfp4-marlin.cu
        src/devices/cuda/linear/fastllm-marlin-fp8-dense.cu
        src/devices/cuda/linear/fastllm-linear-fp8-cutlass.cu
        src/devices/cuda/linear/fastllm-linear-w8a8-cutlass.cu
        src/devices/cuda/linear/fastllm-linear-fp8-cutlass-sm89.cu
        src/devices/cuda/moe/fastllm-moe-fp8.cu
        src/devices/cuda/moe/fastllm-moe-vllm-marlin.cu
        src/devices/cuda/linear/fastllm-linear-int8.cu
        src/devices/cuda/linear/fastllm-linear-machete.cu
        src/devices/cuda/linear/fastllm-linear-int4.cu
        src/devices/cuda/linear/fastllm-linear-int4group.cu
        src/devices/cuda/linear/fastllm-marlin.cu
        src/devices/cuda/linear/fastllm-linear-int4nozero.cu
        src/devices/cuda/models/deepseekv4-kernels.cu)

    option(WEAVEINFER_ENABLE_MACHETE_BUILD "Build Hopper Machete W4A16/W8A16 backend" ON)
    if(WEAVEINFER_ENABLE_MACHETE_BUILD AND WEAVEINFER_CUTLASS_W4A8_ENABLED)
        # 独立目标强制90a，不能仅设置无效的逐源文件CUDA_ARCHITECTURES属性。
        add_library(weaveinfer_machete_kernels OBJECT
            src/devices/cuda/linear/machete/fastllm-machete-kernel.cu)
        set_target_properties(weaveinfer_machete_kernels PROPERTIES
            CUDA_ARCHITECTURES "90a" CUDA_STANDARD 17
            POSITION_INDEPENDENT_CODE ON)
        target_compile_options(weaveinfer_machete_kernels PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
        add_compile_definitions(WEAVEINFER_ENABLE_MACHETE)
        list(APPEND WEAVEINFER_CUDA_SOURCES $<TARGET_OBJECTS:weaveinfer_machete_kernels>)
        message(STATUS "Machete W4A16/W8A16: ON (sm_90a; runtime opt-in)")
    else()
        message(STATUS "Machete W4A16/W8A16: OFF")
    endif()

    if(WEAVEINFER_CUTLASS_W4A8_ENABLED)
        include_directories(src)
        list(APPEND WEAVEINFER_CUDA_SOURCES
            src/devices/cuda/linear/fastllm-linear-w4a8-cutlass.cu
            src/devices/cuda/linear/fastllm-w4a8-utils.cu
            src/devices/cuda/moe/fastllm-moe-w4a8-cutlass.cu
        )
    endif()

    if(WEAVEINFER_CUTLASS_W8A8_ENABLED AND WEAVEINFER_CUTLASS_FP8_SM90_ENABLED)
        list(APPEND WEAVEINFER_CUDA_SOURCES
            src/devices/cuda/moe/fastllm-moe-fp8-w8a8-cutlass-sm90.cu
        )
    endif()

    if(WEAVEINFER_CUTLASS_NVFP4_ENABLED)
        list(APPEND WEAVEINFER_CUDA_SOURCES
            src/devices/cuda/fp4/fastllm-nvfp4-quant.cu
            src/devices/cuda/linear/fastllm-linear-nvfp4-cutlass.cu
            src/devices/cuda/linear/fastllm-linear-nvfp4-cutlass-sm100.cu
            src/devices/cuda/linear/fastllm-linear-nvfp4-cutlass-sm120.cu
            src/devices/cuda/moe/fastllm-moe-nvfp4-cutlass-sm100.cu
            src/devices/cuda/moe/fastllm-moe-nvfp4-cutlass-sm120.cu
            src/devices/cuda/moe/fastllm-moe-nvfp4-cutlass.cu
        )
    endif()

    # FlashInfer's DeepSeek-V4 sparse MLA decode kernel uses SM120-only
    # block-scaled FP8 MMA instructions.  Compile it as a separate fatbin so a
    # multi-architecture WeaveInfer build keeps the generic sparse-attention path
    # for older GPUs instead of embedding unsupported PTX in their code.
    if (WEAVEINFER_CUTLASS_FP8_SM120_ENABLED AND
        CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
        include_directories(
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/deep_gemm/include")
        set(WEAVEINFER_DSV4_SPARSE_MLA_SM120_SOURCE
            src/devices/cuda/models/fastllm-deepseekv4-sparse-mla-sm120.cu)
        set(WEAVEINFER_DSV4_MOE_DEEPGEMM_SM120_SOURCE
            src/devices/cuda/moe/fastllm-moe-deepgemm-sm120.cu)
        set(WEAVEINFER_DSV4_WOA_DEEPGEMM_SM120_SOURCE
            src/devices/cuda/models/fastllm-deepseekv4-woa-deepgemm-sm120.cu)
        list(APPEND WEAVEINFER_CUDA_SOURCES
            ${WEAVEINFER_DSV4_SPARSE_MLA_SM120_SOURCE}
            ${WEAVEINFER_DSV4_MOE_DEEPGEMM_SM120_SOURCE}
            ${WEAVEINFER_DSV4_WOA_DEEPGEMM_SM120_SOURCE})
        set_source_files_properties(
            ${WEAVEINFER_DSV4_SPARSE_MLA_SM120_SOURCE}
            ${WEAVEINFER_DSV4_MOE_DEEPGEMM_SM120_SOURCE}
            ${WEAVEINFER_DSV4_WOA_DEEPGEMM_SM120_SOURCE}
            PROPERTIES CUDA_ARCHITECTURES "120f")
        add_compile_definitions(WEAVEINFER_ENABLE_DSV4_SPARSE_MLA_SM120)
        add_compile_definitions(WEAVEINFER_ENABLE_DSV4_MOE_DEEPGEMM_SM120)
        add_compile_definitions(WEAVEINFER_ENABLE_DSV4_WOA_DEEPGEMM_SM120)
        message(STATUS "DeepSeek-V4 SM120 sparse MLA kernel: ON")
        message(STATUS "DeepSeek-V4 SM120 DeepGEMM MoE kernel: ON")
        message(STATUS "DeepSeek-V4 SM120 DeepGEMM WoA kernel: ON")
    else()
        message(STATUS "DeepSeek-V4 SM120 sparse MLA kernel: OFF")
        message(STATUS "DeepSeek-V4 SM120 DeepGEMM MoE kernel: OFF")
        message(STATUS "DeepSeek-V4 SM120 DeepGEMM WoA kernel: OFF")
    endif()

    # Marlin 内核需要 sm_75+，但通过 __CUDA_ARCH__ 宏保护可在低算力（如 sm_70）下编译为占位实现，
    # 运行期再根据设备算力回退到朴素 int4 linear，因此这里始终编译 marlin.cu 以兼容多 CUDA_ARCH 打包。

    # SM70 (V100) AWQ W4A16: 移植的 TurboMind s884 内核子集 + fastllm 对接层。
    # 仅在编译目标包含 sm_70 时编译；其它算力下这些 .cu 编译为占位实现（运行期不调度）。
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/turbomind)
    set(TURBOMIND_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/third_party/turbomind/src/turbomind)
    set(WEAVEINFER_CUDA_SOURCES ${WEAVEINFER_CUDA_SOURCES}
        src/devices/cuda/awq_sm70/fastllm-awq-sm70.cu
        src/devices/cuda/awq_sm70/tm_registry_sm70.cu
        ${TURBOMIND_ROOT}/core/check.cc
        ${TURBOMIND_ROOT}/core/layout.cc
        ${TURBOMIND_ROOT}/core/context.cc
        ${TURBOMIND_ROOT}/core/allocator.cc
        ${TURBOMIND_ROOT}/core/buffer.cc
        ${TURBOMIND_ROOT}/core/stream.cc
        ${TURBOMIND_ROOT}/utils/logger.cc
        ${TURBOMIND_ROOT}/utils/parser.cc
        ${TURBOMIND_ROOT}/kernels/gemm/gemm.cu
        ${TURBOMIND_ROOT}/kernels/gemm/kernel.cu
        ${TURBOMIND_ROOT}/kernels/gemm/dispatch_cache.cu
        ${TURBOMIND_ROOT}/kernels/gemm/context.cu
        ${TURBOMIND_ROOT}/kernels/gemm/convert_v3.cu
        ${TURBOMIND_ROOT}/kernels/gemm/cast.cu
        ${TURBOMIND_ROOT}/kernels/gemm/unpack.cu
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/cache_utils.cu
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/measurer.cu
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/sampler.cu
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/stopping_criterion.cc
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/params.cc
        ${TURBOMIND_ROOT}/kernels/gemm/kernel/sm70_884_4.cu
        ${TURBOMIND_ROOT}/kernels/gemm/kernel/sm70_884_8.cu
        ${TURBOMIND_ROOT}/kernels/gemm/kernel/sm70_884_16.cu)

    # TurboMind 的 .cc 为主机代码但依赖 CUDA 头文件，强制用 nvcc 编译以获得 CUDA include/链接。
    set_source_files_properties(
        ${TURBOMIND_ROOT}/core/check.cc
        ${TURBOMIND_ROOT}/core/layout.cc
        ${TURBOMIND_ROOT}/core/context.cc
        ${TURBOMIND_ROOT}/core/allocator.cc
        ${TURBOMIND_ROOT}/core/buffer.cc
        ${TURBOMIND_ROOT}/core/stream.cc
        ${TURBOMIND_ROOT}/utils/logger.cc
        ${TURBOMIND_ROOT}/utils/parser.cc
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/stopping_criterion.cc
        ${TURBOMIND_ROOT}/kernels/gemm/tuner/params.cc
        PROPERTIES LANGUAGE CUDA)

    include_directories(include/devices/multicuda)
    set(WEAVEINFER_CUDA_SOURCES ${WEAVEINFER_CUDA_SOURCES}
        src/devices/multicuda/multicudadevice.cpp
        src/devices/multicuda/fastllm-multicuda.cu
        src/devices/multicuda/fastllm-custom-allreduce.cu)

    add_compile_definitions(WEAVEINFER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    set(WEAVEINFER_LINKED_LIBS ${WEAVEINFER_LINKED_LIBS} cublas nccl cuda)
    set(CMAKE_CUDA_ARCHITECTURES ${WEAVEINFER_CUDA_ARCHITECTURES})
endif()

if(USE_ROCM)
    list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/third_party/hipify_torch/cmake")
    include(Hipify)
    enable_language(HIP)

    # remove target hip dirs first
    EXECUTE_PROCESS(COMMAND rm -rf ${PROJECT_SOURCE_DIR}/src/devices/hip)
    EXECUTE_PROCESS(COMMAND rm -rf ${PROJECT_SOURCE_DIR}/src/devices/multihip)
    hipify(CUDA_SOURCE_DIR ${PROJECT_SOURCE_DIR}/src/devices/cuda HIP_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/devices/hip")
    hipify(CUDA_SOURCE_DIR ${PROJECT_SOURCE_DIR}/src/devices/multicuda HIP_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/devices/multihip")
    include_directories(include/devices/cuda)
    include_directories(include/devices/multicuda)
    set(WEAVEINFER_CUDA_SOURCES src/devices/cuda/cudadevice.cpp src/devices/cuda/cudadevicebatch.cpp
        src/devices/hip/fastllm-hip.hip src/devices/hip/fastllm-ggml-hip.hip 
        src/devices/multicuda/multicudadevice.cpp src/devices/multihip/fastllm-multihip.hip)
    add_compile_definitions(USE_ROCM)
    add_compile_definitions(USE_CUDA)
    if (DEFINED $ENV{ROCM_PATH})
        set(ROCM_PATH $ENV{ROCM_PATH})
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
    set(CMAKE_HIP_COMPILER_ROCM_ROOT ${ROCM_PATH})
    set(CMAKE_CXX_COMPILER "${CMAKE_HIP_COMPILER_ROCM_ROOT}/bin/amdclang++")
    message(STATUS "CMAKE_HIP_COMPILER_ROCM_ROOT: ${CMAKE_HIP_COMPILER_ROCM_ROOT}")
    message(STATUS "CMAKE_HIP_COMPILER: ${CMAKE_HIP_COMPILER}")
    message(STATUS "CMAKE_CXX_COMPILER: ${CMAKE_CXX_COMPILER}")
    
    set(CMAKE_PREFIX_PATH ${ROCM_PATH})
    find_package(hip REQUIRED) 
    find_package(hipblas REQUIRED)
    find_package(rocprim REQUIRED)
    list(APPEND WEAVEINFER_LINKED_LIBS hip::device roc::hipblas roc::rocprim)
    set(CMAKE_HIP_ARCHITECTURES ${ROCM_ARCH})
    add_compile_definitions(HIPBLAS_V2)

    # Check if gfx906(MI50) is in the architecture list
    set(HAS_MI50_IN_TARGETS FALSE)
    foreach(ARCH IN LISTS CMAKE_HIP_ARCHITECTURES)
        if(${ARCH} STREQUAL "gfx906")
            set(HAS_MI50_IN_TARGETS TRUE)
            break()
        endif()
    endforeach()
    
    # Enable MI50 workaround if MI50 is detected or in target architectures
    if(ROCM_HAS_MI50 OR HAS_MI50_IN_TARGETS)
        add_compile_definitions(USE_MI50_WORKAROUND)
        add_compile_definitions(HIP_NO_TENSOR_CORE)
        message(STATUS "MI50 support enabled (USE_MI50_WORKAROUND defined)")
    endif()
endif()

if (USE_IVCOREX)
    set(WEAVEINFER_LINKED_LIBS ${WEAVEINFER_LINKED_LIBS} cudart)
    set(CMAKE_CUDA_ARCHITECTURES ${IVCOREX_ARCH})
endif()

if (USE_TFACC)
    #execute_process(
    #    COMMAND "./insmodTFDriver.sh"
    #    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/thinkforce"
    #)

    add_compile_definitions(USE_TFACC)
    set(WEAVEINFER_TFACC_SOURCES src/devices/tfacc/tfaccdevice.cpp src/devices/tfacc/fastllm-tfacc.cpp)
    include_directories(include/devices/tfacc)
endif()

if (USE_NUMAS)
    add_compile_definitions(USE_NUMAS)
    set(WEAVEINFER_CXX_SOURCES ${WEAVEINFER_CXX_SOURCES} src/devices/numas/numasdevice.cpp src/devices/numas/numas.cpp)
    include_directories(include/devices/numas)
    set(WEAVEINFER_LINKED_LIBS ${WEAVEINFER_LINKED_LIBS} numa)
endif()

if (USE_TOPS) # For suiyuan
    add_compile_definitions(USE_TOPS)
    set(WEAVEINFER_TOPS_SOURCES src/devices/tops/topsdevice.cpp)
    include_directories(include/devices/tops)

    include_directories(/usr/include/gcu/)
    include_directories(/opt/tops/include)
    include_directories(/usr/include/gcu/topsdnn)
    include_directories(/usr/src/topsaten_samples/common)

    link_directories(/usr/lib)
    link_directories(/opt/tops/lib)
    set(WEAVEINFER_LINKED_LIBS ${WEAVEINFER_LINKED_LIBS} topsaten /opt/tops/lib/libtopsrt.so)
    #target_link_libraries(main rtcu)
endif()

if (BUILD_PROCESS_TP)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR USE_ROCM OR USE_IVCOREX)
        message(FATAL_ERROR "Process TP currently requires Linux with NVIDIA CUDA or a CPU control-only build")
    endif()
    find_package(Threads REQUIRED)
    # PD 控制核心独立构建，不依赖模型对象或 CPU SIMD 算子。
    if(CMAKE_VERSION VERSION_LESS 3.18)
        message(FATAL_ERROR "The PD Python extension requires CMake 3.18 or newer")
    endif()
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    set(WEAVEINFER_PD_PYBIND_INCLUDE "${PROJECT_SOURCE_DIR}/third_party/pybind11/include")
    if(NOT EXISTS "${WEAVEINFER_PD_PYBIND_INCLUDE}/pybind11/pybind11.h")
        execute_process(COMMAND ${Python3_EXECUTABLE} -c
            "import pybind11; print(pybind11.get_include())"
            OUTPUT_VARIABLE WEAVEINFER_PD_PYBIND_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE WEAVEINFER_PD_PYBIND_STATUS)
        if(NOT WEAVEINFER_PD_PYBIND_STATUS EQUAL 0)
            message(FATAL_ERROR "PD requires pybind11 headers from the existing submodule or selected Python environment")
        endif()
    endif()
    add_library(weaveinfer_pd_core MODULE
        src/distributed/pd_bindings.cpp src/distributed/pd_metadata.cpp
        src/distributed/pd_routing.cpp src/distributed/pd_resources.cpp
        src/distributed/pd_tasks.cpp src/distributed/pd_cuda.cpp
        src/distributed/pd_execution.cpp src/distributed/pd_moe.cpp
        src/distributed/pd_service.cpp src/distributed/pd_service_transfer.cpp
        src/distributed/pd_service_output.cpp src/distributed/pd_router.cpp
        src/distributed/pd_pairing.cpp)
    target_include_directories(weaveinfer_pd_core PRIVATE ${WEAVEINFER_PD_PYBIND_INCLUDE})
    target_link_libraries(weaveinfer_pd_core PRIVATE Python3::Module Threads::Threads)
    target_compile_features(weaveinfer_pd_core PRIVATE cxx_std_17)
    set_target_properties(weaveinfer_pd_core PROPERTIES PREFIX "" OUTPUT_NAME "_pd_core"
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    install(TARGETS weaveinfer_pd_core LIBRARY DESTINATION weaveinfer/pd)
    add_library(weaveinfer_process_tp STATIC src/distributed/process_group.cpp
        src/distributed/weight_validation.cpp src/distributed/process_sampling.cpp
        src/distributed/qwen3_generation.cpp src/distributed/process_generation.cpp
        src/distributed/generation_round.cpp src/distributed/continuation_trace.cpp)
    set_target_properties(weaveinfer_process_tp PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(weaveinfer_process_tp PUBLIC ${PROJECT_SOURCE_DIR}/include)
    target_link_libraries(weaveinfer_process_tp PUBLIC Threads::Threads)
    add_executable(weaveinfer_tp_generate tools/src/tp_generate.cpp third_party/json11/json11.cpp)
    target_include_directories(weaveinfer_tp_generate PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
    target_link_libraries(weaveinfer_tp_generate PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_moe_generate tools/src/moe_generate.cpp third_party/json11/json11.cpp)
    target_include_directories(weaveinfer_moe_generate PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
    target_link_libraries(weaveinfer_moe_generate PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_tp_sampling_check tools/src/tp_sampling_check.cpp third_party/json11/json11.cpp)
    target_include_directories(weaveinfer_tp_sampling_check PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11 ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_tp_sampling_check PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_sampling_protocol_check EXCLUDE_FROM_ALL test/distributed/sampling_protocol.cpp)
    target_include_directories(weaveinfer_sampling_protocol_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_sampling_protocol_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_forward_completion_check EXCLUDE_FROM_ALL test/distributed/forward_completion_check.cpp)
    target_include_directories(weaveinfer_forward_completion_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_forward_completion_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_executor_pending_check EXCLUDE_FROM_ALL test/distributed/executor_pending_check.cpp)
    target_include_directories(weaveinfer_executor_pending_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_executor_pending_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_model_lifetime_check EXCLUDE_FROM_ALL test/distributed/model_lifetime_check.cpp)
    target_include_directories(weaveinfer_model_lifetime_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_model_lifetime_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_request_references_check EXCLUDE_FROM_ALL test/distributed/request_references_check.cpp)
    target_include_directories(weaveinfer_request_references_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_request_references_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_prefix_budget_check EXCLUDE_FROM_ALL test/distributed/prefix_budget_check.cpp)
    target_include_directories(weaveinfer_prefix_budget_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_prefix_budget_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_capacity_recheck EXCLUDE_FROM_ALL test/distributed/capacity_recheck.cpp)
    target_include_directories(weaveinfer_capacity_recheck PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_capacity_recheck PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_kv_release_check EXCLUDE_FROM_ALL test/distributed/kv_release_check.cpp)
    target_include_directories(weaveinfer_kv_release_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_kv_release_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_tp_cancel_check EXCLUDE_FROM_ALL test/distributed/tp_cancel_check.cpp)
    target_include_directories(weaveinfer_tp_cancel_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_tp_cancel_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_batch_isolation_check EXCLUDE_FROM_ALL test/distributed/batch_isolation_check.cpp)
    target_include_directories(weaveinfer_batch_isolation_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_batch_isolation_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_batch_peer_check EXCLUDE_FROM_ALL test/distributed/batch_peer_check.cpp)
    target_include_directories(weaveinfer_batch_peer_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_batch_peer_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_worker_graph_check EXCLUDE_FROM_ALL test/distributed/worker_graph_check.cpp)
    target_include_directories(weaveinfer_worker_graph_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_worker_graph_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_decode_graph_plan_check EXCLUDE_FROM_ALL test/distributed/decode_graph_plan_check.cpp)
    target_include_directories(weaveinfer_decode_graph_plan_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_decode_graph_plan_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_mtp_capability_check EXCLUDE_FROM_ALL test/distributed/mtp_capability_check.cpp)
    target_include_directories(weaveinfer_mtp_capability_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_mtp_capability_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_mtp_plan_check EXCLUDE_FROM_ALL test/distributed/mtp_plan_check.cpp)
    target_include_directories(weaveinfer_mtp_plan_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_mtp_plan_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_mtp_output_check EXCLUDE_FROM_ALL test/distributed/mtp_output_check.cpp)
    target_include_directories(weaveinfer_mtp_output_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_mtp_output_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_mtp_budget_check EXCLUDE_FROM_ALL test/distributed/mtp_budget_check.cpp)
    target_include_directories(weaveinfer_mtp_budget_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_mtp_budget_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_tp_window_check EXCLUDE_FROM_ALL test/distributed/tp_window_check.cpp)
    target_include_directories(weaveinfer_tp_window_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_tp_window_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_replica_schedule_check EXCLUDE_FROM_ALL test/distributed/replica_schedule_check.cpp)
    target_include_directories(weaveinfer_replica_schedule_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_replica_schedule_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_disk_prefix_check EXCLUDE_FROM_ALL test/distributed/disk_prefix_check.cpp
            src/hicache.cpp src/hicache_store.cpp third_party/json11/json11.cpp)
    target_include_directories(weaveinfer_disk_prefix_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_definitions(weaveinfer_disk_prefix_check PRIVATE WEAVEINFER_HICACHE_HOST_TEST)
    target_compile_features(weaveinfer_disk_prefix_check PRIVATE cxx_std_17)
    target_link_libraries(weaveinfer_disk_prefix_check PRIVATE Threads::Threads)

    add_executable(weaveinfer_input_rejection_check EXCLUDE_FROM_ALL test/distributed/input_rejection_check.cpp)
    target_include_directories(weaveinfer_input_rejection_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_input_rejection_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_begin_rejection_check EXCLUDE_FROM_ALL test/distributed/begin_rejection_check.cpp)
    target_include_directories(weaveinfer_begin_rejection_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_begin_rejection_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_executor_failure_check EXCLUDE_FROM_ALL test/distributed/executor_failure_check.cpp)
    target_include_directories(weaveinfer_executor_failure_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_executor_failure_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_group_replies_check EXCLUDE_FROM_ALL test/distributed/group_replies_check.cpp)
    target_include_directories(weaveinfer_group_replies_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_group_replies_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_release_batch_check EXCLUDE_FROM_ALL test/distributed/release_batch_check.cpp)
    target_include_directories(weaveinfer_release_batch_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_release_batch_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_release_progress_check EXCLUDE_FROM_ALL test/distributed/release_progress_check.cpp)
    target_include_directories(weaveinfer_release_progress_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_release_progress_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_request_delivery_check EXCLUDE_FROM_ALL test/distributed/request_delivery_check.cpp)
    target_link_libraries(weaveinfer_request_delivery_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_release_history_check EXCLUDE_FROM_ALL test/distributed/release_history_check.cpp)
    target_include_directories(weaveinfer_release_history_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_release_history_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_control_retry_check EXCLUDE_FROM_ALL test/distributed/control_retry_check.cpp)
    target_include_directories(weaveinfer_control_retry_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_control_retry_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_tp_worker tools/src/tp_worker.cpp)
    target_include_directories(weaveinfer_tp_worker PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_tp_worker PRIVATE weaveinfer_process_tp)
    if(USE_CUDA)
        find_path(WEAVEINFER_PROCESS_NVTX3_INCLUDE nvtx3/nvToolsExt.h
            HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        if(WEAVEINFER_PROCESS_NVTX3_INCLUDE)
            target_compile_definitions(weaveinfer_process_tp PRIVATE WEAVEINFER_HAVE_NVTX3)
            target_include_directories(weaveinfer_process_tp PRIVATE ${WEAVEINFER_PROCESS_NVTX3_INCLUDE})
            target_link_libraries(weaveinfer_process_tp PUBLIC ${CMAKE_DL_LIBS})
        endif()
        find_library(WEAVEINFER_PROCESS_CUDART cudart HINTS ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
        if(NOT WEAVEINFER_PROCESS_CUDART)
            message(FATAL_ERROR "Process TP worker requires the CUDA runtime library (cudart)")
        endif()
        set_target_properties(weaveinfer_pd_core PROPERTIES
            INSTALL_RPATH "$ORIGIN/../../nvidia/cuda_runtime/lib")
        target_compile_definitions(weaveinfer_pd_core PRIVATE WEAVEINFER_PD_CUDA)
        target_include_directories(weaveinfer_pd_core PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_pd_core PRIVATE ${WEAVEINFER_PROCESS_CUDART})
        target_compile_definitions(weaveinfer_tp_worker PRIVATE WEAVEINFER_PROCESS_TP_CUDA)
        target_include_directories(weaveinfer_tp_worker PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_tp_worker PRIVATE ${WEAVEINFER_PROCESS_CUDART} nccl)
        set_target_properties(weaveinfer_tp_worker PROPERTIES
            BUILD_RPATH "$ORIGIN;$ORIGIN/../nvidia/cuda_runtime/lib;$ORIGIN/../nvidia/nccl/lib"
            INSTALL_RPATH "$ORIGIN;$ORIGIN/../nvidia/cuda_runtime/lib;$ORIGIN/../nvidia/nccl/lib")
    endif()

    target_compile_features(weaveinfer_process_tp PUBLIC cxx_std_17)
    add_executable(weaveinfer_executor_check EXCLUDE_FROM_ALL test/distributed/executor_contract.cpp)
    target_include_directories(weaveinfer_executor_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_executable(weaveinfer_tp_check tools/src/tp_check.cpp third_party/json11/json11.cpp)
    target_link_libraries(weaveinfer_tp_check PRIVATE weaveinfer_process_tp)

    # 独立的 rank-local 权重加载组件；不链接 CUDA，也不启用模型 process 后端。
    add_library(weaveinfer_tp_weights STATIC
        src/distributed/weight_loading.cpp src/distributed/qwen3_shard_loader.cpp
        src/distributed/qwen35_config.cpp src/distributed/qwen35_checkpoint.cpp
        src/distributed/qwen35_moe_shard_loader.cpp
        third_party/json11/json11.cpp)
    set_target_properties(weaveinfer_tp_weights PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(weaveinfer_tp_weights PUBLIC ${PROJECT_SOURCE_DIR}/include
        PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
    target_compile_features(weaveinfer_tp_weights PUBLIC cxx_std_17)
    target_link_libraries(weaveinfer_tp_weights PUBLIC Threads::Threads)
    target_link_libraries(weaveinfer_process_tp PUBLIC weaveinfer_tp_weights)
    target_link_libraries(weaveinfer_executor_check PRIVATE weaveinfer_process_tp weaveinfer_tp_weights)
    add_executable(weaveinfer_prefix_check EXCLUDE_FROM_ALL test/distributed/prefix_check.cpp)
    target_include_directories(weaveinfer_prefix_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_prefix_check PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_prefill_limits_check EXCLUDE_FROM_ALL test/distributed/prefill_limits_check.cpp)
    target_include_directories(weaveinfer_prefill_limits_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_prefill_limits_check PRIVATE weaveinfer_process_tp)

    add_executable(weaveinfer_kv_prefill_check EXCLUDE_FROM_ALL test/distributed/kv_prefill_check.cpp)
    target_include_directories(weaveinfer_kv_prefill_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_kv_prefill_check PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_qwen35_index_check EXCLUDE_FROM_ALL test/distributed/qwen35_index_check.cpp)
    target_include_directories(weaveinfer_qwen35_index_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_qwen35_index_check PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_qwen35_group_check EXCLUDE_FROM_ALL test/distributed/qwen35_group_check.cpp)
    target_include_directories(weaveinfer_qwen35_group_check PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
    target_link_libraries(weaveinfer_qwen35_group_check PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_admission_lookahead_bench EXCLUDE_FROM_ALL test/distributed/admission_lookahead_bench.cpp)
    target_include_directories(weaveinfer_admission_lookahead_bench PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_compile_features(weaveinfer_admission_lookahead_bench PRIVATE cxx_std_17)
    target_link_libraries(weaveinfer_admission_lookahead_bench PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_expert_group_check EXCLUDE_FROM_ALL test/distributed/expert_group_check.cpp)
    target_include_directories(weaveinfer_expert_group_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_expert_group_check PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_qwen35_moe_report_check EXCLUDE_FROM_ALL test/distributed/qwen35_moe_report_check.cpp)
    target_include_directories(weaveinfer_qwen35_moe_report_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_qwen35_moe_report_check PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_compat_batch_check EXCLUDE_FROM_ALL test/distributed/compat_batch_check.cpp)
    target_include_directories(weaveinfer_compat_batch_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_compat_batch_check PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_qwen35_validation_check EXCLUDE_FROM_ALL test/distributed/qwen35_validation.cpp)
    target_include_directories(weaveinfer_qwen35_validation_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_qwen35_validation_check PRIVATE weaveinfer_process_tp)
    add_executable(weaveinfer_qwen35_weight_check EXCLUDE_FROM_ALL test/distributed/qwen35_weight_check.cpp)
    target_include_directories(weaveinfer_qwen35_weight_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(weaveinfer_qwen35_weight_check PRIVATE weaveinfer_tp_weights)
    add_executable(weaveinfer_tp_shard_check tools/src/tp_shard_check.cpp)
    target_link_libraries(weaveinfer_tp_shard_check PRIVATE weaveinfer_tp_weights)
    if(USE_CUDA)
        add_executable(weaveinfer_paged_budget_check EXCLUDE_FROM_ALL test/distributed/paged_expert_budget_check.cpp)
        target_include_directories(weaveinfer_paged_budget_check PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
        target_compile_features(weaveinfer_paged_budget_check PRIVATE cxx_std_17)
        add_library(weaveinfer_tp_device_weights STATIC src/distributed/weight_transfer.cpp
            src/distributed/qwen3_device_weights.cpp src/distributed/qwen35_moe_weights.cpp
            src/paged_expert_weights.cpp)
        target_include_directories(weaveinfer_tp_device_weights PUBLIC ${PROJECT_SOURCE_DIR}/include
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_compile_features(weaveinfer_tp_device_weights PUBLIC cxx_std_17)
        target_link_libraries(weaveinfer_tp_device_weights PUBLIC weaveinfer_weight_offload weaveinfer_tp_weights ${WEAVEINFER_PROCESS_CUDART})
        find_library(WEAVEINFER_PROCESS_CUBLAS cublas HINTS ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
        find_library(WEAVEINFER_PROCESS_CUBLASLT cublasLt HINTS ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
        if(NOT WEAVEINFER_PROCESS_CUBLAS OR NOT WEAVEINFER_PROCESS_CUBLASLT)
            message(FATAL_ERROR "Process TP layer execution requires cuBLAS and cuBLASLt")
        endif()
        add_executable(weaveinfer_weight_slot_check EXCLUDE_FROM_ALL test/distributed/weight_slot_check.cpp)
        target_include_directories(weaveinfer_weight_slot_check PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_weight_slot_check PRIVATE weaveinfer_weight_offload weaveinfer_tp_weights
            ${WEAVEINFER_PROCESS_CUBLAS} ${WEAVEINFER_PROCESS_CUDART})
        add_library(weaveinfer_tp_layer STATIC src/distributed/qwen3_layer.cu
            src/distributed/executor_worker.cpp src/distributed/executor_sampling.cu src/distributed/vocabulary_embedding.cu
            src/distributed/qwen3_executor.cpp src/distributed/compat_batch_executor.cpp
            src/distributed/qwen3_batch_executor.cpp src/distributed/qwen2_moe_batch_executor.cpp
            src/distributed/qwen35_executor.cpp src/distributed/qwen35_weights.cpp
            src/distributed/qwen35_paged_kv.cpp src/distributed/qwen35_conv_history.cpp
            src/distributed/qwen35_moe_model.cpp src/distributed/qwen35_moe_cache.cpp
            src/distributed/qwen35_moe_block.cu src/distributed/qwen35_moe_full.cu
            src/distributed/qwen35_moe_linear.cu src/distributed/qwen35_moe_forward.cu
            src/distributed/qwen35_moe_executor.cpp
            src/distributed/process_allreduce.cu src/distributed/sm70_expert_gemm.cu)
        target_include_directories(weaveinfer_tp_layer PRIVATE ${PROJECT_SOURCE_DIR}/third_party/cutlass/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        set_target_properties(weaveinfer_tp_layer PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        target_link_libraries(weaveinfer_tp_layer PUBLIC weaveinfer_tp_device_weights weaveinfer_process_tp
            ${WEAVEINFER_PROCESS_CUBLAS} ${WEAVEINFER_PROCESS_CUBLASLT} nccl)
        target_link_libraries(weaveinfer_tp_worker PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_qwen35_moe_device_check EXCLUDE_FROM_ALL test/distributed/qwen35_moe_device_check.cpp)
        target_include_directories(weaveinfer_qwen35_moe_device_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(weaveinfer_qwen35_moe_device_check PRIVATE weaveinfer_tp_device_weights)
        add_executable(weaveinfer_qwen35_moe_executor_check EXCLUDE_FROM_ALL test/distributed/qwen35_moe_executor_check.cpp)
        target_include_directories(weaveinfer_qwen35_moe_executor_check PRIVATE ${PROJECT_SOURCE_DIR}/src
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_qwen35_moe_executor_check PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_qwen35_moe_forward_check EXCLUDE_FROM_ALL test/distributed/qwen35_moe_forward_check.cpp)
        target_include_directories(weaveinfer_qwen35_moe_forward_check PRIVATE ${PROJECT_SOURCE_DIR}/src
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_qwen35_moe_forward_check PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_qwen35_moe_attention_check EXCLUDE_FROM_ALL test/distributed/qwen35_moe_attention_check.cpp)
        target_include_directories(weaveinfer_qwen35_moe_attention_check PRIVATE ${PROJECT_SOURCE_DIR}/src
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_qwen35_moe_attention_check PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_qwen35_moe_routes_check EXCLUDE_FROM_ALL test/distributed/qwen35_moe_routes_check.cpp)
        target_include_directories(weaveinfer_qwen35_moe_routes_check PRIVATE ${PROJECT_SOURCE_DIR}/src
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_qwen35_moe_routes_check PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_qwen35_device_check EXCLUDE_FROM_ALL test/distributed/qwen35_weight_check.cpp)
        target_compile_definitions(weaveinfer_qwen35_device_check PRIVATE WEAVEINFER_CHECK_DEVICE_WEIGHTS)
        target_include_directories(weaveinfer_qwen35_device_check PRIVATE ${PROJECT_SOURCE_DIR}/src
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_qwen35_device_check PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_vocabulary_check EXCLUDE_FROM_ALL test/distributed/vocabulary_check.cpp)
        target_include_directories(weaveinfer_vocabulary_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(weaveinfer_vocabulary_check PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_kv_room_check EXCLUDE_FROM_ALL test/distributed/worker_kv_room_check.cpp)
        target_include_directories(weaveinfer_kv_room_check PRIVATE ${PROJECT_SOURCE_DIR}/src
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_kv_room_check PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_warmup_slots_check EXCLUDE_FROM_ALL test/distributed/warmup_slots_check.cpp)
        target_include_directories(weaveinfer_warmup_slots_check PRIVATE ${PROJECT_SOURCE_DIR}/src
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_warmup_slots_check PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_vocabulary_logits_check EXCLUDE_FROM_ALL test/distributed/vocabulary_logits_check.cpp)
        target_include_directories(weaveinfer_vocabulary_logits_check PRIVATE ${PROJECT_SOURCE_DIR}/src
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_vocabulary_logits_check PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_qwen35_projection_check EXCLUDE_FROM_ALL test/distributed/qwen35_projection_check.cpp)
        target_include_directories(weaveinfer_qwen35_projection_check PRIVATE ${PROJECT_SOURCE_DIR}/src
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_qwen35_projection_check PRIVATE weaveinfer_tp_layer)
        # 单独生成线程路径对照证据，不加入进程推理发行包。
        add_executable(weaveinfer_qwen35_reference EXCLUDE_FROM_ALL test/distributed/hicache_qwen35.cpp)
        target_include_directories(weaveinfer_qwen35_reference PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_qwen35_reference PRIVATE weaveinfer_tp_layer)
        add_executable(weaveinfer_sm70_expert_gemm_check tools/src/sm70_expert_gemm_check.cu
            src/distributed/sm70_expert_gemm.cu third_party/json11/json11.cpp)
        target_include_directories(weaveinfer_sm70_expert_gemm_check PRIVATE
            ${PROJECT_SOURCE_DIR}/third_party/cutlass/include ${PROJECT_SOURCE_DIR}/third_party/json11)
        set_target_properties(weaveinfer_sm70_expert_gemm_check PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        target_link_libraries(weaveinfer_sm70_expert_gemm_check PRIVATE ${WEAVEINFER_PROCESS_CUBLAS} ${WEAVEINFER_PROCESS_CUDART})
        add_executable(weaveinfer_tp_model_check tools/src/tp_model_check.cpp)
        target_include_directories(weaveinfer_tp_model_check PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
        target_link_libraries(weaveinfer_tp_model_check PRIVATE weaveinfer_process_tp weaveinfer_tp_weights)
        add_executable(weaveinfer_moe_layer_check tools/src/moe_layer_check.cpp)
        target_include_directories(weaveinfer_moe_layer_check PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
        target_link_libraries(weaveinfer_moe_layer_check PRIVATE weaveinfer_process_tp weaveinfer_tp_weights)
        add_executable(weaveinfer_tp_layer_check tools/src/tp_layer_check.cpp third_party/json11/json11.cpp)
        target_include_directories(weaveinfer_tp_layer_check PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
        target_link_libraries(weaveinfer_tp_layer_check PRIVATE weaveinfer_process_tp)
        add_executable(weaveinfer_tp_prefill_check tools/src/tp_prefill_check.cpp third_party/json11/json11.cpp)
        target_include_directories(weaveinfer_tp_prefill_check PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
        target_link_libraries(weaveinfer_tp_prefill_check PRIVATE weaveinfer_process_tp)
        add_executable(weaveinfer_tp_decode_check tools/src/tp_decode_check.cpp third_party/json11/json11.cpp)
        target_include_directories(weaveinfer_tp_decode_check PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
        target_link_libraries(weaveinfer_tp_decode_check PRIVATE weaveinfer_process_tp)
    endif()
    install(TARGETS weaveinfer_tp_worker weaveinfer_tp_check weaveinfer_tp_generate weaveinfer_moe_generate RUNTIME DESTINATION bin)
    # 独立打包进程后端，不要求构建旧线程后端的完整共享库。
    add_custom_target(weaveinfer_process_tp_package
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/process-tp-python/weaveinfer
        COMMAND ${CMAKE_COMMAND} -E copy_directory ${PROJECT_SOURCE_DIR}/tools/weaveinfer
            ${CMAKE_BINARY_DIR}/process-tp-python/weaveinfer
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:weaveinfer_tp_generate> $<TARGET_FILE:weaveinfer_moe_generate>
            $<TARGET_FILE:weaveinfer_tp_worker> ${CMAKE_BINARY_DIR}/process-tp-python/weaveinfer/
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:weaveinfer_pd_core>
            ${CMAKE_BINARY_DIR}/process-tp-python/weaveinfer/pd/
        DEPENDS weaveinfer_tp_generate weaveinfer_moe_generate weaveinfer_tp_worker weaveinfer_pd_core
        VERBATIM
        COMMENT "Stage the process TP Python package and native executables")
endif()

if (PY_API)
    if(POLICY CMP0148)
        cmake_policy(SET CMP0148 NEW)
    endif()
    set(PYBIND third_party/pybind11)
    add_subdirectory(${PYBIND})
    add_compile_definitions(PY_API)
    
    set(Python3_ROOT_DIR "/usr/local/python3.10.6/bin/")
    find_package(Python3 REQUIRED)

    include_directories(third_party/pybind11/include)
    file(GLOB WEAVEINFER_CXX_HEADERS include/**/*.h)
    if (BUILD_PROCESS_TP AND USE_CUDA)
        # Python模块与进程worker共享同一份FT核心对象，缓存与CUDA实现只编译一次。
        add_library(weaveinfer_process_core OBJECT ${WEAVEINFER_CXX_SOURCES} ${WEAVEINFER_CUDA_SOURCES} ${WEAVEINFER_TFACC_SOURCES} ${WEAVEINFER_TOPS_SOURCES})
        set_target_properties(weaveinfer_process_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
        target_link_libraries(weaveinfer_process_core PUBLIC ${WEAVEINFER_LINKED_LIBS} pybind11::embed)
        add_library(weaveinfer_python MODULE src/pybinding.cpp ${WEAVEINFER_CXX_HEADERS})
        target_link_libraries(weaveinfer_python PUBLIC weaveinfer_process_core)
        target_link_libraries(weaveinfer_tp_layer PUBLIC weaveinfer_process_core)
        add_executable(weaveinfer_tp_paged_cache_check tools/src/tp_paged_cache_check.cpp)
        target_include_directories(weaveinfer_tp_paged_cache_check PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
        target_link_libraries(weaveinfer_tp_paged_cache_check PRIVATE weaveinfer_process_core)
        add_executable(weaveinfer_hicache_replay EXCLUDE_FROM_ALL test/distributed/hicache_replay.cpp)
        target_include_directories(weaveinfer_hicache_replay PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(weaveinfer_hicache_replay PRIVATE weaveinfer_process_core)
    else()
        add_library(weaveinfer_python MODULE src/pybinding.cpp ${WEAVEINFER_CXX_SOURCES} ${WEAVEINFER_CXX_HEADERS} ${WEAVEINFER_CUDA_SOURCES} ${WEAVEINFER_TFACC_SOURCES} ${WEAVEINFER_TOPS_SOURCES})
    endif()
    target_link_libraries(weaveinfer_python PUBLIC pybind11::module ${WEAVEINFER_LINKED_LIBS})
    pybind11_extension(weaveinfer_python)
    set_target_properties(weaveinfer_python PROPERTIES OUTPUT_NAME pyweaveinfer)
else()
add_library(weaveinfer OBJECT
            ${WEAVEINFER_CXX_SOURCES}
            ${WEAVEINFER_CUDA_SOURCES}
            ${WEAVEINFER_TFACC_SOURCES}
            ${WEAVEINFER_TOPS_SOURCES}
            )
target_link_libraries(weaveinfer PUBLIC ${WEAVEINFER_LINKED_LIBS})
if (USE_CUDA AND NOT USE_ROCM)
    add_executable(weaveinfer_hicache_replay EXCLUDE_FROM_ALL test/distributed/hicache_replay.cpp)
    target_include_directories(weaveinfer_hicache_replay PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(weaveinfer_hicache_replay PRIVATE weaveinfer)
endif()
if (BUILD_PROCESS_TP AND USE_CUDA)
    target_link_libraries(weaveinfer_tp_layer PUBLIC weaveinfer)
    add_executable(weaveinfer_tp_paged_cache_check tools/src/tp_paged_cache_check.cpp)
    target_include_directories(weaveinfer_tp_paged_cache_check PRIVATE ${PROJECT_SOURCE_DIR}/third_party/json11)
    target_link_libraries(weaveinfer_tp_paged_cache_check PRIVATE weaveinfer)
endif()

if (TARGET weaveinfer_tp_paged_cache_check)
    target_include_directories(weaveinfer_tp_paged_cache_check PRIVATE
        ${PROJECT_SOURCE_DIR}/src ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(weaveinfer_tp_paged_cache_check PRIVATE ${WEAVEINFER_PROCESS_CUDART})
endif()

add_executable(main main.cpp)
target_link_libraries(main weaveinfer)

add_executable(quant tools/src/quant.cpp)
target_link_libraries(quant weaveinfer)

if (UNIT_TEST)
    add_executable(optest test/ops/cppOps.cpp)
    target_link_libraries(optest weaveinfer)
    set_target_properties(optest PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}
    )

    add_executable(testTokenizer test/ops/tokenizerTest.cpp)
    target_link_libraries(testTokenizer weaveinfer)

    add_executable(regressionOps test/ops/regressionOps.cpp)
    target_link_libraries(regressionOps weaveinfer)
    if (USE_CUDA AND NOT USE_ROCM)
        target_include_directories(regressionOps PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    endif()

    if (USE_CUDA AND NOT USE_ROCM)
        add_executable(macheteLinearTest test/ops/macheteLinearTest.cpp)
        target_link_libraries(macheteLinearTest weaveinfer)
        target_include_directories(macheteLinearTest PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        add_executable(cudaGraphPoolMissRegression test/ops/cudaGraphPoolMissRegression.cpp)
        target_link_libraries(cudaGraphPoolMissRegression weaveinfer)
        target_include_directories(cudaGraphPoolMissRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

        add_executable(customAllReduceRegression test/ops/customAllReduceRegression.cpp)
        target_link_libraries(customAllReduceRegression weaveinfer)
        target_include_directories(customAllReduceRegression PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    endif()
endif()

add_executable(webui example/webui/webui.cpp)
target_link_libraries(webui weaveinfer)
add_custom_command(
        TARGET webui
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory web
        COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/example/webui/web ${CMAKE_BINARY_DIR}/web
)

add_executable(benchmark example/benchmark/benchmark.cpp)
target_link_libraries(benchmark weaveinfer)

add_executable(apiserver example/apiserver/apiserver.cpp)
target_link_libraries(apiserver weaveinfer)

if (BUILD_CLI)
    if (NOT EXISTS "${PROJECT_SOURCE_DIR}/example/FastllmStudio/cli/cli.cpp" OR
        NOT EXISTS "${PROJECT_SOURCE_DIR}/example/FastllmStudio/cli/ui.cpp")
        message(FATAL_ERROR "BUILD_CLI requires the optional Studio C++ sources in example/FastllmStudio/cli. Use -DBUILD_CLI=OFF for the standard build.")
    endif()
    add_executable(WeaveInferStudio_cli example/FastllmStudio/cli/cli.cpp example/FastllmStudio/cli/ui.cpp)
    target_link_libraries(WeaveInferStudio_cli weaveinfer)
endif()

add_library(weaveinfer_tools SHARED ${WEAVEINFER_CXX_SOURCES} ${WEAVEINFER_CUDA_SOURCES} ${WEAVEINFER_TFACC_SOURCES} ${WEAVEINFER_TOPS_SOURCES} tools/src/pytools.cpp)
target_link_libraries(weaveinfer_tools PUBLIC ${WEAVEINFER_LINKED_LIBS})

set(BUILD_INFO_USE_CUDA "false")
set(BUILD_INFO_USE_ROCM "false")
set(BUILD_INFO_USE_NUMAS "false")
set(BUILD_INFO_USE_TFACC "false")
set(BUILD_INFO_USE_TOPS "false")
set(BUILD_INFO_USE_IVCOREX "false")
if (USE_CUDA)
    set(BUILD_INFO_USE_CUDA "true")
endif()
if (USE_ROCM)
    set(BUILD_INFO_USE_ROCM "true")
endif()
if (USE_NUMAS)
    set(BUILD_INFO_USE_NUMAS "true")
endif()
if (USE_TFACC)
    set(BUILD_INFO_USE_TFACC "true")
endif()
if (USE_TOPS)
    set(BUILD_INFO_USE_TOPS "true")
endif()
if (USE_IVCOREX)
    set(BUILD_INFO_USE_IVCOREX "true")
endif()
file(WRITE "${CMAKE_BINARY_DIR}/build_info.json"
"{\n  \"USE_CUDA\": ${BUILD_INFO_USE_CUDA},\n  \"USE_ROCM\": ${BUILD_INFO_USE_ROCM},\n  \"USE_NUMAS\": ${BUILD_INFO_USE_NUMAS},\n  \"USE_TFACC\": ${BUILD_INFO_USE_TFACC},\n  \"USE_TOPS\": ${BUILD_INFO_USE_TOPS},\n  \"USE_IVCOREX\": ${BUILD_INFO_USE_IVCOREX}\n}\n")

# 直接把共享库写到加载器所在目录，多配置生成器也不追加 Debug/Release 子目录。
set(WEAVEINFER_PACKAGE_DIR "${CMAKE_BINARY_DIR}/tools/weaveinfer")
set_target_properties(weaveinfer_tools PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${WEAVEINFER_PACKAGE_DIR}/$<0:>"
    RUNTIME_OUTPUT_DIRECTORY "${WEAVEINFER_PACKAGE_DIR}/$<0:>")
if (WIN32)
    set_target_properties(weaveinfer_tools PROPERTIES PREFIX "")
endif()

# Python 脚本或进程程序单独更新时也刷新安装目录，不依赖共享库重新链接。
if (USE_ROCM)
    set(WEAVEINFER_SETUP_SCRIPT setup_rocm.py)
else()
    set(WEAVEINFER_SETUP_SCRIPT setup.py)
endif()
add_custom_target(weaveinfer_stage_python
    COMMAND ${CMAKE_COMMAND} -E make_directory "${WEAVEINFER_PACKAGE_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/tools/weaveinfer" "${WEAVEINFER_PACKAGE_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/tools/scripts" "${CMAKE_BINARY_DIR}/tools"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/tools/scripts/${WEAVEINFER_SETUP_SCRIPT}" "${CMAKE_BINARY_DIR}/tools/setup.py"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_BINARY_DIR}/build_info.json" "${WEAVEINFER_PACKAGE_DIR}/"
    VERBATIM)
if (BUILD_PROCESS_TP)
    add_dependencies(weaveinfer_stage_python weaveinfer_tp_worker weaveinfer_tp_check
        weaveinfer_tp_generate weaveinfer_moe_generate weaveinfer_pd_core)
    add_custom_command(TARGET weaveinfer_stage_python POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:weaveinfer_tp_worker>" "$<TARGET_FILE:weaveinfer_tp_check>"
            "$<TARGET_FILE:weaveinfer_tp_generate>" "$<TARGET_FILE:weaveinfer_moe_generate>"
            "${WEAVEINFER_PACKAGE_DIR}/"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:weaveinfer_pd_core>" "${WEAVEINFER_PACKAGE_DIR}/pd/"
        VERBATIM)
endif()
add_dependencies(weaveinfer_tools weaveinfer_stage_python)

endif()

if (TARGET weaveinfer_hicache_replay AND NOT USE_ROCM)
    add_executable(weaveinfer_hicache_pages_check EXCLUDE_FROM_ALL test/distributed/hicache_pages_check.cpp)
    target_include_directories(weaveinfer_hicache_pages_check PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    if (TARGET weaveinfer_process_core)
        target_link_libraries(weaveinfer_hicache_pages_check PRIVATE weaveinfer_process_core)
    else()
        target_link_libraries(weaveinfer_hicache_pages_check PRIVATE weaveinfer)
    endif()
endif()
