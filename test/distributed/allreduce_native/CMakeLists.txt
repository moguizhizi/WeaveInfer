cmake_minimum_required(VERSION 3.18)
project(weaveinfer_allreduce_adapter LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
set(NCCL_ROOT "" CACHE PATH "NCCL headers and library prefix used by the server Python environment")
find_path(NCCL_INCLUDE_DIR nccl.h HINTS "${NCCL_ROOT}/include")
find_library(NCCL_LIBRARY nccl HINTS "${NCCL_ROOT}/lib" "${NCCL_ROOT}/lib64")
if(NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
    message(FATAL_ERROR "Set NCCL_ROOT or NCCL_INCLUDE_DIR/NCCL_LIBRARY to the installed NCCL")
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES)
    message(FATAL_ERROR "Specify CMAKE_CUDA_ARCHITECTURES explicitly (V100: 70)")
endif()

get_filename_component(WEAVEINFER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${WEAVEINFER_ROOT}/src/distributed/process_allreduce.cu" "${WEAVEINFER_ROOT}/include/distributed/process_allreduce.h")
file(SHA256 "${WEAVEINFER_ROOT}/src/distributed/process_allreduce.cu" AR_SOURCE_SHA)
file(SHA256 "${WEAVEINFER_ROOT}/include/distributed/process_allreduce.h" AR_HEADER_SHA)
execute_process(COMMAND git -C "${WEAVEINFER_ROOT}" rev-parse HEAD OUTPUT_VARIABLE AR_BUILD_GIT
    OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE AR_GIT_RESULT)
if(NOT AR_GIT_RESULT EQUAL 0)
    message(FATAL_ERROR "Cannot record source Git revision")
endif()
add_library(weaveinfer_allreduce_adapter SHARED adapter.cpp
    "${WEAVEINFER_ROOT}/src/distributed/process_allreduce.cu")
target_include_directories(weaveinfer_allreduce_adapter PRIVATE "${WEAVEINFER_ROOT}/include" "${NCCL_INCLUDE_DIR}")
target_link_libraries(weaveinfer_allreduce_adapter PRIVATE CUDA::cudart "${NCCL_LIBRARY}")
set_target_properties(weaveinfer_allreduce_adapter PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_compile_options(weaveinfer_allreduce_adapter PRIVATE -O2)
string(REPLACE ";" "," AR_ARCH_STRING "${CMAKE_CUDA_ARCHITECTURES}")
target_compile_definitions(weaveinfer_allreduce_adapter PRIVATE AR_BUILD_ARCH="${AR_ARCH_STRING}")
target_compile_definitions(weaveinfer_allreduce_adapter PRIVATE
    AR_SOURCE_SHA="${AR_SOURCE_SHA}" AR_HEADER_SHA="${AR_HEADER_SHA}" AR_BUILD_GIT="${AR_BUILD_GIT}")
get_filename_component(NCCL_LIBRARY_DIR "${NCCL_LIBRARY}" DIRECTORY)
set_target_properties(weaveinfer_allreduce_adapter PROPERTIES BUILD_RPATH "${NCCL_LIBRARY_DIR}")
