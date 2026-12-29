#ifndef WEAVEINFER_CUDA_CUH
#define WEAVEINFER_CUDA_CUH

#include "fastllm.h"

// native/machete/auto策略由WEAVEINFER_LINEAR_BACKEND指定，默认native。
#ifdef USE_ROCM
#include <cstdlib>
#include <stdexcept>
inline bool FastllmCudaTryMacheteLinear(const weaveinfer::Data&, weaveinfer::Data&,
                                      const weaveinfer::Data&, weaveinfer::Data&) {
    const char *policy = std::getenv("WEAVEINFER_LINEAR_BACKEND");
    if (policy && std::string(policy) == "machete") {
        throw std::runtime_error("Machete requires NVIDIA Hopper, not ROCm");
    }
    return false;
}
inline void FastllmCudaReleaseMacheteCache(const weaveinfer::Data*) {}
#else
bool FastllmCudaTryMacheteLinear(const weaveinfer::Data &input, weaveinfer::Data &weight,
                               const weaveinfer::Data &bias, weaveinfer::Data &output);
void FastllmCudaReleaseMacheteCache(const weaveinfer::Data *weight);
#endif

// Device-resident request/chunk offsets shared by the ragged GDN frontend,
// recurrent kernels, and output layout conversion.  The backing storage is
// owned by a per-worker CUDA cache; callers must only retain this view until
// the next call made by the same worker with different sequence lengths.
struct FastllmCudaRaggedGdnMetadataView {
    const int *tokenOffsets = nullptr;
    const int *chunkOffsets = nullptr;
    const int *chunkTokenBases = nullptr;
    const int *chunkValidTokens = nullptr;
    int batch = 0;
    int totalTokens = 0;
    int totalChunks = 0;
    int maxChunks = 0;
    int maxPaddedTokens = 0;
};

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cuda_profiler_api.h>
#include <cuda.h>
#include <stdio.h>
#include <vector>
#include <chrono>
#include <map>
#include <memory>

#define checkCudaErrors(message, val) showError(val, message, __FILE__, __LINE__)
void showError(cudaError_t result, char const* const message, const char* const file, int const line);

#ifdef USE_ROCM
#include "fastllm-hip.h"
#endif

#define CUDA_MAX(a, b) ((a) > (b) ? (a) : (b))

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 // support tensor core
#include "mma.h"
using namespace nvcuda;
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 530
#define CUDA_NO_TENSOR_CORE
#endif

typedef union __align__(16) {
    uint2 in;
    uint8_t out[8];
} union_char8;

typedef union __align__(16) {
    uint32_t in;
    uint8_t out[4];
} union_char4;

typedef union __align__(16) _union_half_4 {
    uint2 in;
    half out[4];
    half2 out2[2];
    __device__ _union_half_4() {
      // Do nothing
    }
} union_half4;

typedef union __align__(16) _union_half_8 {
    uint4 in;
    half out[8];
    half2 out2[4];
    __device__ _union_half_8() {
      // Do nothing
    }
} union_half8;
#else
typedef void* cublasHandle_t;
#endif

std::vector <long long> FastllmCudaGetFreeSizes();
long long FastllmCudaGetFreeSize();
std::vector <long long> FastllmCudaGetTotalSizes();

#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])
#define FETCH_FLOAT2(pointer) (reinterpret_cast<float2*>(&(pointer))[0])

#ifdef  __cplusplus
extern "C" {
#endif

struct CudaInfos {
    int cudaArch;
    bool hasTensorCore;

    CudaInfos ();
};

const size_t ST128_FP16_COUNT = 8;

CudaInfos *getCudaInfos();

// FlashInfer attention requires compute capability >= 7.5 (Turing+).
bool FastllmCudaFlashInferSupported();
// BF16 FlashInfer kernels additionally require SM80; FP16 remains available
// from SM75. Other compute types are rejected.
bool FastllmCudaFlashInferDataTypeSupported(weaveinfer::DataType dataType);

void *FastllmCudaPrepareInput(const weaveinfer::Data &input);
void *FastllmCudaPrepareOutput(weaveinfer::Data &output);
void FastllmCudaFinishInput(const weaveinfer::Data &input, void *data);
void FastllmCudaFinishOutput(weaveinfer::Data &output, void *data);
cublasHandle_t getFastllmCublasHandle();

void FastllmCudaPickInput(uint8_t *input, uint8_t *partInput, int rows, int cols, int *cudaIndex);
void FastllmCudaPickOutput(uint8_t *partOutput, uint8_t *output, int rows, int cols, int *index, float *scales, weaveinfer::DataType dataType);

void DeviceSync();
void ForceDeviceSync();
void FastllmCudaSyncCurrentThreadStream();
void FastllmInitCublas(void);

void *FastllmCudaStreamCreate(bool nonBlocking = true);
void FastllmCudaStreamDestroy(void *stream);
void FastllmCudaStreamSynchronize(void *stream);

void *FastllmCudaEventCreate();
void *FastllmCudaEventCreateTiming();
void FastllmCudaEventDestroy(void *event);
void FastllmCudaEventRecord(void *event, void *stream = nullptr);
void FastllmCudaEventRecordCurrentThread(void *event);
void FastllmCudaEventSynchronize(void *event);
float FastllmCudaEventElapsedTime(void *start, void *end);
void FastllmCudaStreamWaitEvent(void *stream, void *event);
void FastllmCudaCurrentThreadStreamWaitEvent(void *event);

bool FastllmCudaGraphBeginCapture();
// Resolve per-device process-lifetime graph sentinels before any stream in a
// multi-GPU capture has begun. Calling cudaMalloc after the first rank starts
// capture invalidates that rank even when the allocation targets another GPU.
bool FastllmCudaGraphPrepareCaptureDevice();
bool FastllmCudaGraphEndCapture(void **graph);
bool FastllmCudaGraphInstantiate(void *graph, void **exec);
bool FastllmCudaTensorParallelGreedyGatherGraphCreate(
        int rootDevice, int ranks,
        const void *const *ids, const void *const *scores,
        void *cudaGather, void *hostGather,
        size_t rankBytes, size_t scoreBase, size_t totalBytes,
        void **exec);
bool FastllmCudaGraphLaunch(void *exec);
void FastllmCudaGraphDestroy(void *graph);
void FastllmCudaGraphExecDestroy(void *exec);
const char *FastllmCudaGraphLastError();
bool FastllmCudaGraphIsCapturing();
bool FastllmCudaGraphCaptureInvalidated();

// Qwen3.5 MoE graph markers are emitted only while the per-thread stream is
// being captured. After capture, the optimizer rewires the sequential region
// into shared/routed expert branches and removes every marker node. CUDA does
// not allow node removal from graphs containing allocation/free nodes; in that
// case the optimizer leaves the graph untouched and asks the caller to capture
// again with markers disabled.
static constexpr int WEAVEINFER_CUDA_GRAPH_MOE_RECAPTURE_WITHOUT_MARKERS = -2;
bool FastllmCudaGraphSetQwen35MoeMarkersEnabled(bool enabled);
void FastllmCudaGraphMarkQwen35MoeFork(int layer);
void FastllmCudaGraphMarkQwen35MoeSharedDone(int layer);
void FastllmCudaGraphMarkQwen35MoeRoutedBegin(int layer);
void FastllmCudaGraphMarkQwen35MoeJoin(int layer);
// Returns the number of parallelized layers, the recapture status above, or
// -1 on an invalid graph/runtime error.
int FastllmCudaGraphOptimizeQwen35Moe(void *graph);
bool FastllmCudaGraphQwen35MoeSelfTest();
// CUDA graph 捕获期间，算子内部仍会从 FastLLM 内存池申请并归还临时块。
// 捕获结束后 Graph 会长期保存这些地址，因此需要把已归还、但被 Graph 引用的
// 内存池块保留到 Graph 销毁。Begin/End 之间允许正常复用，以保持逐层 workspace
// 的峰值而不是把整步所有临时张量累加起来。
bool FastllmCudaGraphMemoryPoolBegin();
bool FastllmCudaGraphMemoryPoolEnd(std::vector<void*> &reservedPointers);
void FastllmCudaGraphMemoryPoolAbort();
void FastllmCudaGraphMemoryPoolRelease(const std::vector<void*> &reservedPointers);
// Returns a valid device address only after an allocation failure in a managed
// whole-step capture. Kernels may retain this address while the failed capture
// is completed and discarded, but it must never be launched or freed by Data.
bool FastllmCudaGraphGetAllocationFailurePlaceholder(void **ptr);

// 线程级 CUDA 错误标志：showError 报错时置位；graph 捕获路径用于错误熔断。
void FastllmCudaClearThreadError();
void FastllmCudaSetThreadError();
bool FastllmCudaGetThreadError();
void FastllmCudaClearGraphError();
bool FastllmCudaGetGraphError();

// Best-effort warmup reserve allocation.  Returns the number of blocks added
// and preserves every existing pool entry when a later block cannot be
// allocated.  Capacity failures are reported to the caller without poisoning
// the CUDA thread/graph error flags, so the caller can restore its state and
// fail startup cleanly.
int FastllmCudaTryMallocBigBuffers(size_t size, int count);
void FastllmCudaMallocBigBuffer(size_t size);
void FastllmCudaClearBigBuffer();
#ifdef __CUDACC__
cudaError_t FastllmCudaCheckedMalloc(void **ret, size_t size, const char *file, int line);
#endif
void *FastllmCudaMalloc(size_t size);
void *FastllmCudaMallocWithSource(size_t size, const char *file, int line);
void *FastllmCudaMallocWithDataTag(size_t size, const void *owner,
                                   int dataType, const int *dims, int dimCount,
                                   bool isFake, bool isKVCache,
                                   const char *file, int line);
#ifndef WEAVEINFER_CUDA_NO_MALLOC_CHECK_MACRO
#define FastllmCudaMalloc(size) \
    FastllmCudaMallocWithSource((size), __FILE__, __LINE__)
#endif
void FastllmCudaForceFree(void *ret);
// Return a pooled allocation after all work already submitted to this host
// thread's per-thread stream has completed. The allocation is detached from
// its Data owner immediately but is not eligible for pool reuse until the
// recorded stream event is ready. Returns false for non-pooled allocations or
// while CUDA Graph capture owns the ordinary free path.
bool FastllmCudaFreeAfterCurrentThreadStream(void *ret);
void FastllmCudaFree(void *ret);
void DisableCudaMalloc();
// 由 multicuda 在 NCCL 初始化成功后置位；置位后真实 cudaMalloc 前会先排空在途 NCCL 集合通信，
// 规避 cudaMalloc 与 NCCL 主机 proxy 争用 CUDA 驱动锁导致的跨 rank 死锁。
void FastllmCudaSetNcclActive(bool value);
// 控制 NCCL 集合通信是否「发射后立即同步」。默认 true（权重加载/warmup 阶段防死锁），
// warmup 成功结束后由 basellm 置 false 以恢复稳态解码吞吐。
void FastllmCudaSetNcclForceSync(bool value);
bool FastllmCudaGetNcclForceSync();
void FastllmCudaSetWeightSlabBytes(size_t bytes);
size_t FastllmCudaGetWeightSlabBytes();
void *FastllmCudaMallocModelWeight(size_t size, const std::string &name);
void FastllmCudaMemPoolStats();
void * FastllmCudaDirectMalloc(size_t size);
void FastllmCudaDirectFree(void *ret);
void FastllmCudaMemset0(void *ret, size_t size);

// Borrow a per-device temporary CUDA buffer for short-lived intermediate data.
// Small requests reuse the existing FlashInfer float workspace when it has
// already been created and is large enough. Larger requests use one persistent
// grow-only temp buffer per device, so warmup can reserve the max scratch size
// and serving does not need to create another CUDA allocation.
//
// outOwn is kept for compatibility with older scratch users. Current borrowed
// buffers are cache-owned, so callers should still pair Release with Borrow but
// should not assume Release frees the CUDA memory.
void *FastllmBorrowCudaTempBuffer(size_t needBytes, size_t *outBytes, bool *outOwn);
void FastllmReleaseCudaTempBuffer(void *ptr, bool own);

// 借用 FlashInfer 的 d_float_workspace 作为临时 scratch（例如 INT4 反量化为 FP16 的临时缓冲）。
// 语义：
//   - 当前 device 的 workspace 指针 + 字节大小通过出参返回；
//   - 仅在两次 attention 调用之间使用是安全的，因为下一次 attention 会重新 plan 并覆盖里面的 tmp_v/tmp_s；
//   - 调用方需自行保证调用本身是串行的（同一个 stream），且不要在 attention kernel 还在跑时使用；
//   - 如果 workspace 还没有创建，会按默认大小（WEAVEINFER_FLOAT_WORKSPACE_SIZE 或 256MB）惰性分配。
// 注意：返回的指针只是借用，不需要 free。
void *FastllmCudaGetFlashInferFloatWorkspace(size_t *outSize);

// 借/还 dequant 用的临时 scratch buffer。
// FastllmBorrowDequantScratch:
//   - needBytes: 期望大小（字节）；如果为 0，按 workspace 大小返回。
//   - outBytes:  实际可用字节数（>= 1，可能小于 needBytes，表示需要分块）。
//   - outOwn:    兼容旧调用方；当前返回的 scratch 由缓存持有，调用方只需要配对 Release。
// 行为：优先借用已有 FlashInfer workspace；不足时使用每设备一个 grow-only temp buffer。
void *FastllmBorrowDequantScratch(size_t needBytes, size_t *outBytes, bool *outOwn);
// 与 Borrow 配对。
void FastllmReleaseDequantScratch(void *ptr, bool own);

bool FastllmCudaGptqMarlinRepack(const uint32_t *b_q_weight, uint32_t *out,
                                 int size_k, int size_n);
bool FastllmCudaGptqMarlinRepackStream(const uint32_t *b_q_weight, uint32_t *out,
                                       int size_k, int size_n, void *stream);
bool FastllmCudaGptqMarlinRepackBits(const uint32_t *b_q_weight, uint32_t *out,
                                     int size_k, int size_n, int num_bits);
bool FastllmCudaGptqMarlinRepackBitsStream(const uint32_t *b_q_weight, uint32_t *out,
                                           int size_k, int size_n, int num_bits,
                                           void *stream);
bool FastllmCudaMarlinHalfInt4Gemm(const void *a, const uint32_t *b_q_weight,
                                   const void *b_scales, const uint32_t *b_zeros,
                                   void *c, int size_m, int size_n, int size_k,
                                   int group_size, int *workspace);
// SM75+ weight-only FP8 Marlin (W8A16), for small-batch / MTP verify (n<=8).
// Returns false to fall back to native FP8 GEMV.
bool FastllmCudaMarlinHalfFP8Gemm(const void *a, const uint32_t *b_q_weight,
                                  const void *b_scales, void *c,
                                  int size_m, int size_n, int size_k,
                                  int group_size, int *workspace);
bool FastllmCudaMarlinHalfNVFP4Gemm(const void *a, const uint32_t *b_q_weight,
                                    const void *b_scales,
                                    const float *global_scale, void *c,
                                    int size_m, int size_n, int size_k,
                                    int *workspace, void *c_tmp = nullptr);
bool FastllmCudaTryMarlinHalfMatMulNVFP4(
    const weaveinfer::Data &input, weaveinfer::Data &weight,
    const weaveinfer::Data &bias, weaveinfer::Data &output,
    int n, int m, int k);
bool FastllmCudaTryNvfp4W4A4Linear(
    const weaveinfer::Data &input, weaveinfer::Data &weight,
    const weaveinfer::Data &bias, weaveinfer::Data &output,
    int n, int m, int k);
void FastllmCudaReleaseNvfp4MarlinCache(const weaveinfer::Data *weight);
// SM75+ weight-only NVFP4 Marlin (W4A16, group size 16).  SM75 selects the
// two-stage Turing specialization; SM80+ selects the four-stage kernel.
bool FastllmCudaMarlinNVFP4Supported(int size_n, int size_k);
bool FastllmCudaHasFp8MarlinLayout(const weaveinfer::Data &weight);
bool FastllmCudaTryMarlinHalfMatMulFloatFP8E4M3(const weaveinfer::Data &input,
                                                weaveinfer::Data &weight,
                                                const weaveinfer::Data &bias,
                                                 weaveinfer::Data &output,
                                                 int n, int m, int k);
bool FastllmCudaHasNVFP4MarlinLayout(const weaveinfer::Data &weight);
bool FastllmCudaTryMarlinHalfMatMulFloatNVFP4Block16(
        const weaveinfer::Data &input, weaveinfer::Data &weight,
        const weaveinfer::Data &bias, weaveinfer::Data &output,
        int n, int m, int k);

void FastllmCudaCopyFromHostToDevice(void *dst, void *src, size_t size);
void FastllmCudaCopyFromPinnedHostToDevice(void *dst, void *src, size_t size);
void FastllmCudaCopyFromHostToDeviceAsync(void *dst, void *src, size_t size, void *stream);
void FastllmCudaCopyFromPinnedHostToDeviceAsync(void *dst, void *src, size_t size, void *stream);
void FastllmCudaCopyFromDeviceToHost(void *dst, void *src, size_t size);
bool FastllmCudaCopyFromDeviceToPinnedHostAsync(
    void *dst, const void *src, size_t size, void *stream);
bool FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
    void *dst, const void *src, size_t size);
bool FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
    void *dst, const void *src, size_t size);
void FastllmCudaCopyFromDeviceToDevice(void *dst, void *src, size_t size);
bool FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
    void *dst, const void *src, size_t size);
bool FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
    void *const *dsts, const void *const *srcs, const size_t *sizes, int count);

/** 返回是否启用分页Attention的CUDA阶段诊断。 */
bool FastllmCudaPagedDebugEnabled();

/**
 * 同步检查分页Attention阶段，并在首次CUDA错误处输出张量上下文。
 *
 * 仅在WEAVEINFER_CUDA_PAGED_DEBUG非零时执行同步；默认路径直接返回，不改变
 * 正式推理的异步边界。失败日志包含阶段、层号、设备以及两个相关张量的
 * dtype、shape和CUDA地址，调用方应立即停止当前Attention Block。
 *
 * @param stage  当前分页执行阶段名称。
 * @param layer  当前模型层号。
 * @param first  第一相关张量，可为空。
 * @param second 第二相关张量，可为空。
 * @return true表示未启用诊断或同步成功；false表示发现CUDA错误。
 */
bool FastllmCudaPagedDebugSynchronize(
    const char *stage, int layer, const weaveinfer::Data *first,
    const weaveinfer::Data *second);

void *FastllmCudaHostMalloc(size_t size);
void FastllmCudaHostFree(void *ptr);
bool FastllmCudaHostRegister(void *ptr, size_t size);
void FastllmCudaHostUnregister(void *ptr);

// 将 host 端数据拷到 GPU 临时缓冲区，按数据类型加到 dst（GPU）上，len 为元素个数
void FastllmCudaAddHostToDevice(void *dst, void *hostSrc, int len, weaveinfer::DataType dataType);
void FastllmCudaMemcpyBetweenDevices(int dstId, void *dst, int srcId, void *src, size_t size);
bool FastllmCudaMemcpyPeerAsyncCurrentThread(
    int dstId, void *dst, int srcId, const void *src, size_t size);

void FastllmCudaMemcpy2DDeviceToDeviceAuto(void * 	dst, size_t 	dpitch, const void * 	src,
    size_t 	spitch, size_t 	width, size_t 	height, int dstDeviceId, int srcDeviceId);
    
void FastllmCudaMemcpy2DDeviceToDevice(void * 	dst, size_t 	dpitch, const void * 	src,
                                       size_t 	spitch, size_t 	width, size_t 	height);
void FastllmCudaMemcpy2DDeviceToDeviceBatch(void ** 	dsts, size_t *	dpitchs, void ** 	srcs,
                                       size_t *	spitchs, size_t *widths, size_t *	heights,
                                       int batch);
void FastllmCudaShiftAppendWindow(uint8_t *cache, const uint8_t *newToken, int channels, int window, int unitSize);
void FastllmCudaRepeat(void *input, void *output, int outer, int repeatTimes, int inputStride, int outputStride0, int outputStride1, int copyLen);
void FastllmCudaPagedCacheCopy(uint8_t *pagedData, int pageIdx, int pageLen, int numHeads, int headDim,
                               weaveinfer::DataType dstType, uint8_t *inputData, weaveinfer::DataType srcType,
                               int seqLen, int inputOffset, int copyLen, int pageOffset);
bool FastllmCudaPagedCacheCopyMultiPage(uint8_t *pagedData, const int *pageIdxHost, int pageCount,
                                        int firstPageOffset, int pageLen, int numHeads, int headDim,
                                        weaveinfer::DataType dstType, uint8_t *inputData,
                                        weaveinfer::DataType srcType, int seqLen);
/**
 * 用一份设备页表将一条序列的 K 和 V 同时追加到本卡两个页池，按 FP16 位模式复制。
 * @param key 本卡连续的 [头数, 本段长度, 头维度] 或 [1, 本段长度, 头数, 头维度] K 张量。
 * @param value 与 key 同布局的 V 张量。
 * @param keys [物理页数, 页长, 头数, 头维度] K 目标池。
 * @param values 与 keys 同布局的独立 V 目标池。
 * @param pages 从逻辑页号到本卡物理页号的 INT32 映射。调用方已核对独占范围和页号。
 * @param sizes INT32 [0, 本次写入后的页数]。
 * @param tail INT32 [末页有效位置数]，满页时为页长。
 * @return 布局不符或设备提交失败时返回 false，调用方须隔离该次写入。
 */
bool FastllmCudaAppendPagedKVPairFP16(const weaveinfer::Data &key, const weaveinfer::Data &value,
                                      weaveinfer::Data &keys, weaveinfer::Data &values,
                                      const weaveinfer::Data &pages, const weaveinfer::Data &sizes,
                                      const weaveinfer::Data &tail);
/**
 * 在本线程 CUDA 流上准备单条多位置验证的固定输入。按值传递短页表和候选，不借用主机指针。
 * 调用方负责确认目标均由当前卡独占。设备结果在流内可直接被后续前向使用。
 * @param ids FP32 [1,K+1]，依次写入已采样的真实输入和 K 个候选。
 * @param positions FP32 [1,K+1]，写入从 start 开始的连续文本位置。
 * @param queries INT32 [2]，写入查询范围。
 * @param sizes INT32 [2]，写入本请求持有的页数前缀和。
 * @param pages INT32 [N]，主机镜像提供按逻辑顺序排列的 N 个物理页号。
 * @param tail INT32 [1]，主机镜像提供验证段结束后的末页长度。
 * @param start 本轮主模型起点，所有位置须能由 FP32 精确表示。
 * @param token 本卡 FP32 [1] 上一轮真实采样结果，流内读取结束前不可覆盖。
 * @param candidates K 个有效词表编号，必须与页号一起容纳于单次短参数列表。
 * @return 元数据、存储或提交无效时返回 false，调用方不得继续前向。
 */
bool FastllmCudaPreparePagedVerification(
    weaveinfer::Data &ids, weaveinfer::Data &positions, weaveinfer::Data &queries, weaveinfer::Data &sizes,
    weaveinfer::Data &pages, weaveinfer::Data &tail, uint32_t start, const float *token,
    const std::vector<uint32_t> &candidates);

bool FastllmCudaPreparePagedBatchParamsSingle(
    int32_t *qSizes, int32_t *pageSizes, int32_t *pageIndexs,
    int32_t *lastPageLens, const int *pageIdxHost, int pageIndexCount,
    int totalPages, int qSize, int lastPageLen);
void FastllmCudaPagedCacheCopyBatch(uint8_t *pagedData, int32_t *pageIdxArray, int32_t *pageOffsetArray,
                                    int pageLen, int batch, int numHeads, int headDim,
                                    weaveinfer::DataType dstType, uint8_t *inputData, weaveinfer::DataType srcType,
                                    bool sync = true);

bool FastllmFloatToHalf(void *a, void *b, int len);
bool FastllmHalfToFloat(void *a, void *b, int len);
bool FastllmBF16ToFloat(void *a, void *b, int len);
bool FastllmFloatToBF16(void *a, void *b, int len);
bool FastllmBF16ToHalf(void *a, void *b, int len);
bool FastllmHalfToBF16(void *a, void *b, int len);

void FastllmReduce(uint8_t *output, uint8_t* partOutput, int len, int threadNum, weaveinfer::DataType dataType);

bool FastllmCudaMLA(const weaveinfer::Data &qNope, const weaveinfer::Data &qPe, const weaveinfer::Data &kvCache, const weaveinfer::Data &peCache,
                    weaveinfer::Data &score, weaveinfer::Data &output, float softmaxScale);

bool FastllmCudaMLAPaged(const weaveinfer::Data &qNope, const weaveinfer::Data &qPe, const weaveinfer::Data &kvCachePaged, const weaveinfer::Data &peCachePaged,
                         weaveinfer::Data &output, float softmaxScale, int kvLen = -1);

bool FastllmCudaEmbedding(const weaveinfer::Data &input, const weaveinfer::Data &weight, weaveinfer::Data &output);
bool FastllmCudaEmbeddingDirect(const weaveinfer::Data &input, const weaveinfer::Data &weight, weaveinfer::Data &output);
bool FastllmCudaAttention(const weaveinfer::Data &q, const weaveinfer::Data &k, const weaveinfer::Data &v,
                          const weaveinfer::Data &mask, const weaveinfer::Data &output, int group, float scale, int maskType);
bool FastllmCudaGeluNew(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaGelu(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaGeglu(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaRelu(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaSilu(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaSigmoid(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaSigmoidMulTo(weaveinfer::Data &input,
                             const weaveinfer::Data &gate);
bool FastllmCudaClamp(weaveinfer::Data &input, bool hasMin, float minValue, bool hasMax, float maxValue);
bool FastllmCudaExp(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaMambaSoftplus(const weaveinfer::Data &input, weaveinfer::Data &output, weaveinfer::Data &aLogData, weaveinfer::Data &dtBiasData, float outputScale = 1.0f);
bool FastllmCudaSigmoidMambaSoftplus(weaveinfer::Data &sigmoidInputOutput, const weaveinfer::Data &softplusInput, weaveinfer::Data &softplusOutput, const weaveinfer::Data &aLogData, const weaveinfer::Data &dtBiasData);
bool FastllmCudaSigmoidMambaSoftplusCombinedFloat16(
        const weaveinfer::Data &input,
        const weaveinfer::Data &aLogData,
        const weaveinfer::Data &dtBiasData,
        int batch, int seqLen, int inputChannels,
        int baOffset, int channels,
        weaveinfer::Data &sigmoidOutput,
        weaveinfer::Data &softplusOutput);
bool FastllmCudaSwiglu(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaCrossSwiglu(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaCopy(const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaAdd(const weaveinfer::Data &input, float v, weaveinfer::Data &output);
bool FastllmCudaMul(const weaveinfer::Data &input, float v, weaveinfer::Data &output);
bool FastllmCudaSoftmax(const weaveinfer::Data &input, weaveinfer::Data &output, int axis);
bool FastllmCudaAddTo(weaveinfer::Data &input0, const weaveinfer::Data &input1, float alpha);
bool FastllmCudaMulTo(weaveinfer::Data &input0, const weaveinfer::Data &input1, float alpha);
bool FastllmCudaMulToCausalMask(weaveinfer::Data &input0,
                                const weaveinfer::Data &input1,
                                float alpha, int base, float maskValue);
bool FastllmCudaMulCausalMask(const weaveinfer::Data &input0,
                              const weaveinfer::Data &input1,
                              weaveinfer::Data &output,
                              float alpha, int base, float maskValue);
// Merge the routed and shared Qwen3.5 MoE branches into destination. When
// sharedGate is non-null it contains the per-token gate. It is pre-sigmoid
// unless sharedGateAlreadySigmoid is true. Setting addResidual preserves
// destination and adds the merged local result to it; otherwise destination
// is overwritten. The FLOAT16 path deliberately keeps the same intermediate
// FP16 rounding as Sigmoid + MulTo + AddTo (+ AddTo).
bool FastllmCudaQwen35FusedMoeJoin(
        weaveinfer::Data &destination,
        const weaveinfer::Data &routedOutput,
        const weaveinfer::Data &sharedOutput,
        const weaveinfer::Data *sharedGate,
        bool addResidual,
        bool sharedGateAlreadySigmoid = false);
bool FastllmCudaAttentionMask(weaveinfer::Data &input, const weaveinfer::Data &mask, float maskValue);
bool FastllmCudaAlibiMask(weaveinfer::Data &input, const weaveinfer::Data &mask, float maskValue);
bool FastllmCudaTransferAttn(weaveinfer::Data &input);
bool FastllmCudaCumSumLastDim(weaveinfer::Data &input);
bool FastllmCudaCausalMask(weaveinfer::Data &input, int base, float maskValue);
bool FastllmCudaMakeDecayMask(weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaCumSumLastDimMakeDecayMask(weaveinfer::Data &input,
                                           weaveinfer::Data &output);
bool FastllmCudaCumSumDecayMaskNegMulCausal(
        weaveinfer::Data &input, const weaveinfer::Data &matrix,
        weaveinfer::Data &decayMask, weaveinfer::Data &output);
bool FastllmCudaApplyChunkDecayByLastLogG(weaveinfer::Data &input, const weaveinfer::Data &g);

bool FastllmCudaRMSNorm(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output, float eps);
bool FastllmCudaRMSNormCombinedQKFloat16(
        const weaveinfer::Data &qkvInput, const weaveinfer::Data &weight,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float eps,
        weaveinfer::Data &q, weaveinfer::Data &k);
bool FastllmCudaQwen35GdnPostConvExactFloat16(
        const weaveinfer::Data &qkvInput, const weaveinfer::Data &normWeight,
        const weaveinfer::Data &gInput, const weaveinfer::Data &betaInput,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v,
        weaveinfer::Data &g, weaveinfer::Data &beta,
        weaveinfer::Data &kBeta, weaveinfer::Data &vBeta);
bool FastllmCudaQwen35GdnPostConvRaggedExactFloat16(
        const weaveinfer::Data &qkvInput,
        const weaveinfer::Data &normWeight,
        const weaveinfer::Data &combinedBaInput,
        const weaveinfer::Data &aLog,
        const weaveinfer::Data &dtBias,
        int baOffset, const std::vector<int> &seqLens,
        int chunkSize, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        weaveinfer::Data &q, weaveinfer::Data &k,
        weaveinfer::Data &g, weaveinfer::Data &kBeta,
        weaveinfer::Data &vBeta);
bool FastllmCudaKimiK3RMSNorm(const weaveinfer::Data &input,
                              const weaveinfer::Data &weight,
                              weaveinfer::Data &output, float eps);
bool FastllmCudaKimiK3CausalConv1D(const weaveinfer::Data &input,
                                   const weaveinfer::Data &weight,
                                   weaveinfer::Data *cache,
                                   weaveinfer::Data &output, int kernelSize,
                                   bool initializeCache);
bool FastllmCudaKimiK3UpdatePackedConvCache(
        const weaveinfer::Data &q, const weaveinfer::Data &k,
        const weaveinfer::Data &v, weaveinfer::Data &cache,
        int history, int tokens);
bool FastllmCudaKimiK3L2Norm(const weaveinfer::Data &input,
                             weaveinfer::Data &output, float eps);
bool FastllmCudaKimiK3RecurrentKDA(
        const weaveinfer::Data &q, const weaveinfer::Data &k,
        const weaveinfer::Data &v, const weaveinfer::Data &rawGate,
        const weaveinfer::Data &rawBeta, const weaveinfer::Data &aLog,
        const weaveinfer::Data &dtBias, weaveinfer::Data &state,
        weaveinfer::Data &output, weaveinfer::Data &decay,
        weaveinfer::Data &beta, float lowerBound, bool initializeState,
        int tokenLimit = -1, bool stateOnly = false,
        bool outputAux = true);
bool FastllmCudaKimiK3RMSNormSigmoidGate(
        const weaveinfer::Data &input, const weaveinfer::Data &gate,
        const weaveinfer::Data &weight, weaveinfer::Data &output, float eps);
bool FastllmCudaKimiK3AttnRes(
        const weaveinfer::Data &prefixSum,
        const weaveinfer::Data &blockResidual,
        const weaveinfer::Data &projection, const weaveinfer::Data &norm,
        weaveinfer::Data &output, float eps);
bool FastllmCudaKimiK3SiTUAndMul(
        const weaveinfer::Data &gate, const weaveinfer::Data &up,
        weaveinfer::Data &output, float beta, float linearBeta);
bool FastllmCudaKimiK3CausalAttention(
        const weaveinfer::Data &q, const weaveinfer::Data &k,
        const weaveinfer::Data &v, weaveinfer::Data &output, float scale);
// Benchmark/validation entry. threadCount == 0 selects the legacy launch;
// threadCount == 32 selects the exact FP16 channel-128 specialization.
bool FastllmCudaRMSNormFloat16WithThreadCount(const weaveinfer::Data &input, weaveinfer::Data &weight,
                                              weaveinfer::Data &output, float eps, int threadCount);
// Benchmark/validation entry. threadCount == 0 selects the legacy launch;
// threadCount == 256 selects the exact BF16 channel-3072 specialization.
bool FastllmCudaRMSNormBFloat16WithThreadCount(const weaveinfer::Data &input, weaveinfer::Data &weight,
                                               weaveinfer::Data &output, float eps, int threadCount);
bool FastllmCudaRMSNormPart(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output, float eps, int start, int end);
bool FastllmCudaDeepSeekV4ScaleQRotary(weaveinfer::Data &q, int ropeDim, float ropeBase, int startPos,
                                       int originalSeqLen, float ropeFactor, int betaFast, int betaSlow,
                                       float eps);
bool FastllmCudaDeepSeekV4ScaleQRotaryGraph(weaveinfer::Data &q, int ropeDim, float ropeBase,
                                            const int32_t *decodeMeta, int originalSeqLen,
                                            float ropeFactor, int betaFast, int betaSlow, float eps);
bool FastllmCudaDeepSeekV4RotaryQuant(weaveinfer::Data &x, int ropeDim, float ropeBase, int startPos,
                                      int originalSeqLen, float ropeFactor, int betaFast, int betaSlow,
                                      int quantDim, int blockSize, int posStep);
bool FastllmCudaDeepSeekV4RotaryQuantGraph(weaveinfer::Data &x, int ropeDim, float ropeBase,
                                           const int32_t *decodeMeta, int originalSeqLen,
                                           float ropeFactor, int betaFast, int betaSlow,
                                           int quantDim, int blockSize, int posStep);
// Decode-only horizontal fusion matching DeepSeek-V4's production shape:
// per-head Q RMSNorm + RoPE, weighted KV RMSNorm + RoPE + quant round-trip,
// and the FLOAT32 sliding-window cache write. Unsupported layouts return false.
bool FastllmCudaDeepSeekV4FusedQKVRopeCacheGraph(
                                            weaveinfer::Data &q, weaveinfer::Data &kv,
                                            weaveinfer::Data &kvNormWeight,
                                            const int32_t *decodeMeta,
                                            int ropeDim, float ropeBase,
                                            int originalSeqLen, float ropeFactor,
                                            int betaFast, int betaSlow, float eps,
                                            int quantDim, int quantBlockSize,
                                            int windowSize, weaveinfer::Data &windowKV);
bool FastllmCudaDeepSeekV4RouteScoreTransform(weaveinfer::Data &logits, int scoreFuncMode);
// Fused DeepSeek-V4 sqrt-softplus router for the production 256-expert,
// top-6 shape. The built-in CUDA kernel is architecture-generic; when
// allowTriton is true an eligible SM120 device may use the faster Triton path.
bool FastllmCudaDeepSeekV4SqrtSoftplusRouter(const weaveinfer::Data &logits,
                                             const weaveinfer::Data &gateBias,
                                             float routeScale,
                                             weaveinfer::Data &expertIndex,
                                             weaveinfer::Data &expertScore,
                                             bool allowTriton = true);
bool FastllmCudaDeepSeekV4HashRouteScore(const weaveinfer::Data &logits, weaveinfer::Data &tid2eid,
                                         const int *inputIds, int tokens, int topk,
                                         int scoreFuncMode, float routeScale,
                                         weaveinfer::Data &expertIndex, weaveinfer::Data &expertScore);
bool FastllmCudaDeepSeekV4HashRouteScoreGraph(const weaveinfer::Data &logits, weaveinfer::Data &tid2eid,
                                              const int32_t *decodeMeta, int tokens, int topk,
                                              int scoreFuncMode, float routeScale,
                                              weaveinfer::Data &expertIndex, weaveinfer::Data &expertScore);
// Drop every per-device CUDA copy owned by a CPU route table. Data destruction
// calls this before the object's address can be reused by another model.
void FastllmCudaReleaseDeepSeekV4RouteTableCache(const weaveinfer::Data *routeTable);
bool FastllmCudaDeepSeekV4HcPre(const weaveinfer::Data &x, weaveinfer::Data &hcFn,
                                weaveinfer::Data &hcScale, weaveinfer::Data &hcBase,
                                int hcMult, int sinkhornIters, float eps, float normEps,
                                weaveinfer::Data &y, weaveinfer::Data &post, weaveinfer::Data &comb);
// Decode-only fused mHC pre + RMSNorm.  Unsupported layouts return false so
// callers can fall back to DeepSeekV4HcPre followed by RMSNorm.
bool FastllmCudaDeepSeekV4HcPreNorm(const weaveinfer::Data &x, weaveinfer::Data &hcFn,
                                    weaveinfer::Data &hcScale, weaveinfer::Data &hcBase,
                                    weaveinfer::Data &normWeight, int hcMult,
                                    int sinkhornIters, float eps, float normEps,
                                    weaveinfer::Data &normOutput, weaveinfer::Data &post,
                                    weaveinfer::Data &comb);
// Decode-only fusion across an mHC transition: previous HcPost, next HcPre,
// and the next block's RMSNorm. Unsupported layouts return false.
bool FastllmCudaDeepSeekV4HcPostPreNorm(
                                    const weaveinfer::Data &x,
                                    const weaveinfer::Data &residual,
                                    const weaveinfer::Data &previousPost,
                                    const weaveinfer::Data &previousComb,
                                    weaveinfer::Data &nextHcFn,
                                    weaveinfer::Data &nextHcScale,
                                    weaveinfer::Data &nextHcBase,
                                    weaveinfer::Data &nextNormWeight,
                                    int hcMult, int sinkhornIters,
                                    float eps, float normEps,
                                    weaveinfer::Data &residualOutput,
                                    weaveinfer::Data &normOutput,
                                    weaveinfer::Data &nextPost,
                                    weaveinfer::Data &nextComb);
bool FastllmCudaDeepSeekV4HcPreDots(const weaveinfer::Data &x, const weaveinfer::Data &hcFn,
                                    int hcMult, weaveinfer::Data &dotsFloat);
bool FastllmCudaDeepSeekV4HcHead(const weaveinfer::Data &x, const weaveinfer::Data &hcFn,
                                 const weaveinfer::Data &hcScale, const weaveinfer::Data &hcBase,
                                 int hcMult, float eps, float normEps, weaveinfer::Data &output);
// FP32-accumulating mean over the mHC axis. Unsupported layouts return false
// so CPU and older/general execution retain the operator-composed fallback.
bool FastllmCudaDeepSeekV4HcMean(const weaveinfer::Data &x,
                                 weaveinfer::Data &output);
bool FastllmCudaDeepSeekV4DsparkMarkovLocalArgmax(
    const float *baseLogits, const float *markovBias,
    int *packedCandidate, int vocabSize);
// SM120 graph path: copy the root rank's tiny FP32 Markov latent once to each
// TP rank, then compute the local FP16 weight shard from that local replica.
// Unsupported devices return false and retain the operator-composed fallback.
bool FastllmCudaDeepSeekV4DsparkMarkovPeerAvailable();
bool FastllmCudaDeepSeekV4DsparkMarkovLinearPeer(
    const float *peerLatent, const weaveinfer::Data &localWeight,
    float *localOutput, int hiddenSize, int localVocabSize);
bool FastllmCudaDeepSeekV4DsparkMarkovSignal(
    uint32_t *signal, int step);
bool FastllmCudaDeepSeekV4DsparkMarkovCopyPeer(
    const uint32_t *peerSignal, uint32_t *localSeen, int step,
    const float *peerLatent, float *localLatent, int hiddenSize);
bool FastllmCudaDeepSeekV4DsparkMarkovWaitPeer(
    const uint32_t *peerSignal, uint32_t *localSeen, int step);
bool FastllmCudaDeepSeekV4DsparkMarkovSelect(
    const int *packedCandidates, const int *globalOffsets,
    int ranks, int *proposalIds, float *previousId, int step);
bool FastllmCudaDeepSeekV4DsparkMarkovSelectPeer(
    const uint64_t *peerCandidatePointers,
    const uint64_t *peerSignalPointers, uint32_t *localSeen,
    const int *globalOffsets, int ranks, int steps,
    int *proposalIds, float *previousId, int step);
// SM120 steady-state DSpark handoff.  Wait for the root draft proposal and
// populate this rank's target decode metadata without a GPU-to-host boundary.
bool FastllmCudaDeepSeekV4DsparkPrepareTargetPeer(
    const uint32_t *peerSignal, uint32_t *localSeen,
    const int *peerProposalIds, int proposalCount,
    int anchorToken, int startPos, int32_t *decodeMeta,
    float *inputIds);
// SM120 verifier postprocess: reduce the TP-local greedy candidates, compare
// them with the draft proposal, and publish the accepted prefix on the root.
bool FastllmCudaDeepSeekV4DsparkAcceptPeer(
    const int *candidateIds, const float *candidateScores,
    const int *globalOffsets, const int *proposalIds,
    int ranks, int rows, int *result, uint32_t *readySignal);
// SM120 next-draft preamble.  Every TP rank waits for the root acceptance,
// commits the dynamic prefix into its three chronological draft KV windows,
// and fills the stable draft graph metadata/input allocations.
bool FastllmCudaDeepSeekV4DsparkPrepareDraftPeer(
    const uint32_t *peerSignal, uint32_t *localSeen,
    const int *peerResult, int baseCommittedTokens,
    const void *stageKv0, void *windowKv0,
    const void *stageKv1, void *windowKv1,
    const void *stageKv2, void *windowKv2,
    int rows, int windowSize, int headDim,
    int noiseTokenId, int proposalCount,
    int32_t *decodeMeta, float *inputIds);
bool FastllmCudaDeepSeekV4StoreWindowKVCache(const weaveinfer::Data &kv, int startPos,
                                             int windowSize, weaveinfer::Data &windowKV);
bool FastllmCudaDeepSeekV4UpdateWindowKVCache(const weaveinfer::Data &kv, int startPos,
                                             int windowSize, weaveinfer::Data &windowKV);
bool FastllmCudaDeepSeekV4UpdateWindowKVCacheGraph(const weaveinfer::Data &kv,
                                                   const int32_t *decodeMeta,
                                                   int windowSize, weaveinfer::Data &windowKV);
// Append the first appendTokens rows of kv to an already-full chronological
// window in place. Appends longer than the window retain the trailing window
// rows of that committed prefix. This keeps the cache address captured by the
// draft CUDA graph stable and needs no temporary allocation.
bool FastllmCudaDeepSeekV4AppendFullWindowKVCache(const weaveinfer::Data &kv,
                                                  int appendTokens,
                                                  weaveinfer::Data &windowKV);
bool FastllmCudaDeepSeekV4BuildWindowKVPrefix(const weaveinfer::Data &windowKV, int startPos,
                                             int windowSize, int prefixLen, weaveinfer::Data &output);
bool FastllmCudaDeepSeekV4BuildCompressedKV(const weaveinfer::Data &kv, const weaveinfer::Data &score,
                                            const weaveinfer::Data &ape, int rawTokenBase, int rawLen,
                                            int blockStart, int blockCount, int compressRatio,
                                            int headDim, int wideDim, bool overlap,
                                            weaveinfer::Data &output);
// Preserve the eager pipeline's FP32 -> BF16 -> RMSNorm -> BF16 -> RoPE /
// quantization boundaries, but finish each compressed row in one launch and
// write it directly into an already-reserved cache.
bool FastllmCudaDeepSeekV4FinalizeCompressedKV(
                                            const weaveinfer::Data &compressed,
                                            const weaveinfer::Data &normWeight,
                                            int blockStart, int compressRatio,
                                            int ropeDim, float ropeBase,
                                            int originalSeqLen, float ropeFactor,
                                            int betaFast, int betaSlow,
                                            weaveinfer::Data &cache);
// Drop a disjoint prefix from the two raw compressor caches in place.  The
// allocation and its reserve stride remain stable; only logical dimensions
// are shortened after the byte-identical device copy is enqueued.
bool FastllmCudaDeepSeekV4CompactCompressorRaw(weaveinfer::Data &kv,
                                               weaveinfer::Data &score,
                                               int dropLen);
bool FastllmCudaDeepSeekV4InitGraphRawRing(const weaveinfer::Data &raw, int rawTokenBase,
                                           weaveinfer::Data &ring);
bool FastllmCudaDeepSeekV4UpdateCompressedKVGraph(
                                            const weaveinfer::Data &kv, const weaveinfer::Data &score,
                                            const weaveinfer::Data &ape, const weaveinfer::Data &normWeight,
                                            const int32_t *decodeMeta, int compressRatio,
                                            int headDim, int ropeDim, float ropeBase,
                                            int originalSeqLen, float ropeFactor,
                                            int betaFast, int betaSlow,
                                            weaveinfer::Data &kvRing, weaveinfer::Data &scoreRing,
                                            weaveinfer::Data &compressedKV);
bool FastllmCudaDeepSeekV4SparseAttentionDecodeCached(const weaveinfer::Data &q, const weaveinfer::Data &windowKV,
                                                      const weaveinfer::Data &compressedKV, weaveinfer::Data &attnSink,
                                                      int windowSize, int startPos, int compressedCount,
                                                      int ropeDim, float ropeBase, int originalSeqLen,
                                                      float ropeFactor, int betaFast, int betaSlow,
                                                      float softmaxScale, weaveinfer::Data &output);
bool FastllmCudaDeepSeekV4SparseAttentionDecodeCachedGraph(
                                                      const weaveinfer::Data &q,
                                                      const weaveinfer::Data &windowKV,
                                                      const weaveinfer::Data &compressedKV,
                                                      const weaveinfer::Data *compressedIndices,
                                                      const weaveinfer::Data *compressedLengths,
                                                      weaveinfer::Data &attnSink, int windowSize,
                                                      int compressRatio, const int32_t *decodeMeta,
                                                      int ropeDim, float ropeBase, int originalSeqLen,
                                                      float ropeFactor, int betaFast, int betaSlow,
                                                      float softmaxScale, weaveinfer::Data &output,
                                                      bool allowTriton = true);
// SM120-only optimized path. The two cache tensors use FlashInfer's packed
// DSv4 ABI (64-token pages, 584 logical bytes/token). These helpers return
// false on unsupported devices/layouts so callers retain the generic kernel.
bool FastllmCudaDeepSeekV4SparseMlaSm120Available();
bool FastllmCudaDeepSeekV4PrepareSparseMlaSm120Cache(
                                                      const weaveinfer::Data &windowKV,
                                                      int totalLen, int windowSize,
                                                      const weaveinfer::Data &compressedKV,
                                                      int compressedCount,
                                                      weaveinfer::Data &packedWindowKV,
                                                      weaveinfer::Data &packedCompressedKV);
// Build C4 learned-indexer candidates.  The function uses the exact SM120
// DeepGEMM MQA scorer when available and an architecture-independent CUDA
// scorer otherwise; both preserve vLLM's ascending shortcut for <=512 rows.
bool FastllmCudaDeepSeekV4BuildIndexerTopKGraph(
                                                      const weaveinfer::Data &q,
                                                      const weaveinfer::Data &weights,
                                                      const weaveinfer::Data &compressedKV,
                                                      const int32_t *decodeMeta,
                                                      int compressRatio,
                                                      float ropeBase,
                                                      int originalSeqLen,
                                                      float ropeFactor,
                                                      int betaFast,
                                                      int betaSlow,
                                                      weaveinfer::Data &indices,
                                                      weaveinfer::Data &lengths);
size_t FastllmCudaDeepSeekV4SparseAttentionDecodeCachedGraphSm120ScratchBytes(
                                                      int seqlen, int heads,
                                                      int compressRatio);
bool FastllmCudaDeepSeekV4SparseAttentionDecodeCachedGraphSm120(
                                                      const weaveinfer::Data &q,
                                                      const weaveinfer::Data &windowKV,
                                                      const weaveinfer::Data &compressedKV,
                                                      const weaveinfer::Data *compressedIndices,
                                                      const weaveinfer::Data *compressedLengths,
                                                      weaveinfer::Data &packedWindowKV,
                                                      weaveinfer::Data &packedCompressedKV,
                                                      weaveinfer::Data *scratch,
                                                      weaveinfer::Data &attnSink,
                                                      int windowSize, int compressRatio,
                                                      const int32_t *decodeMeta,
                                                      int ropeDim, float ropeBase,
                                                      int originalSeqLen, float ropeFactor,
                                                      int betaFast, int betaSlow,
                                                      float softmaxScale,
                                                      weaveinfer::Data &output);
bool FastllmCudaDeepSeekV4SparseAttentionDecodeCachedBatch(
                                                      const std::vector<weaveinfer::Data*> &q,
                                                      const std::vector<weaveinfer::Data*> &windowKV,
                                                      const std::vector<weaveinfer::Data*> &compressedKV,
                                                      weaveinfer::Data &attnSink,
                                                      int windowSize,
                                                      const std::vector<int> &startPositions,
                                                      const std::vector<int> &compressedCounts,
                                                      int ropeDim, float ropeBase, int originalSeqLen,
                                                      float ropeFactor, int betaFast, int betaSlow,
                                                      float softmaxScale, weaveinfer::Data &output);
bool FastllmCudaDeepSeekV4SparseAttentionPrefill(const weaveinfer::Data &q, const weaveinfer::Data &kv,
                                                 weaveinfer::Data &attnSink, int windowSize, int startPos,
                                                 int compressRatio, int ropeDim, float ropeBase,
                                                 int originalSeqLen, float ropeFactor, int betaFast,
                                                 int betaSlow, float softmaxScale, weaveinfer::Data &output,
                                                 int prefixLen = 0,
                                                 bool nonCausalBlock = false,
                                                 const int32_t *decodeMeta = nullptr);
bool FastllmCudaDeepSeekV4WoA(const weaveinfer::Data &o, const weaveinfer::Data &woA,
                              int groups, int oRank, weaveinfer::Data &output,
                              bool allowTriton = true);
bool FastllmCudaDeepSeekV4PrepareMoeDownInput(
                              const weaveinfer::Data &gateUp,
                              weaveinfer::Data &downInput,
                              const float *routeScales,
                              float swigluLimit,
                              bool quantize);
#ifdef WEAVEINFER_ENABLE_DSV4_WOA_DEEPGEMM_SM120
extern "C" bool FastllmCudaDeepSeekV4WoADeepGemmSm120(
                              const weaveinfer::Data &o,
                              const weaveinfer::Data &woA,
                              int groups, int oRank,
                              weaveinfer::Data &output);
#endif
namespace weaveinfer {
bool FastllmCudaTryTritonDeepSeekV4WoA(const Data &o, Data &woA,
                                       int groups, int oRank, Data &output);
bool FastllmCudaTryCombinedBaSigmoidMambaSoftplus(
        const Data &input, const Data &aLog, const Data &dtBias,
        int batch, int seqLen, int inputChannels,
        int baOffset, int channels,
        Data &sigmoidOutput, Data &softplusOutput);
bool FastllmCudaTryCombinedGdnConvInput(
        const std::vector<Data*> &caches,
        const Data &combinedInput,
        Data &weight, Data &bias, Data &output);
bool FastllmCudaTryCombinedGdnZGate(
        const Data &input, Data &weight,
        const Data &combinedGateInput,
        int gateOffset, int gateHeads,
        Data &output, float eps);
bool FastllmCudaTryCombinedGdnOutputGate(
        const Data &headMajorInput, Data &weight,
        const Data &combinedGateInput,
        int batch, int seqLen,
        int gateOffset, int gateHeads,
        Data &output, float eps);
bool FastllmCudaTryTritonChunkGdnPostConv(
        const Data &qkvInput, const Data &normWeight,
        const Data &gInput, const Data &betaInput,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        Data &normalizedQ, Data &normalizedK,
        Data &q, Data &k, Data &v, Data &g, Data &beta,
        Data &kBeta, Data &vBeta);
bool FastllmCudaTryChunkGdnRaggedPostConv(
        const Data &qkvInput, const Data &normWeight,
        const Data &combinedBaInput, const Data &aLog,
        const Data &dtBias, int baOffset,
        const std::vector<int> &seqLens, int chunkSize,
        int keyHeads, int valueHeads, int kDim, int vDim,
        float normEps, float qScale,
        Data &q, Data &k, Data &g,
        Data &kBeta, Data &vBeta);
bool FastllmCudaMappedGdnKkt(
        const Data &kBeta, const Data &k,
        int headGroup, Data &output);
bool FastllmCudaTryTritonChunkGdnRecompute(
        const Data &attn, const Data &vBeta,
        const Data &kBeta, const Data &gExp, const Data &g,
        Data &vOutput, Data &kOutput);
bool FastllmCudaChunkGatedDeltaRuleVarlenPrefill(
        Data &q, Data &k, Data &v, Data &g, Data &attn,
        Data &decayMask, Data &kCumdecay, Data &lastRecurrentState,
        bool fuseDecayMask, bool directOutputQk,
        const std::vector<int> &seqLens, Data &coreAttnOut);
// Runs only the optional Triton implementation. Unlike the availability-first
// wrapper above, this returns false without entering the native CUDA fallback.
bool FastllmCudaTryTritonChunkGdnVarlenPrefill(
        Data &q, Data &k, Data &v, Data &g, Data &attn,
        Data &decayMask, Data &kCumdecay, Data &lastRecurrentState,
        bool fuseDecayMask, bool directOutputQk,
        const std::vector<int> &seqLens, Data &coreAttnOut);
bool FastllmCudaTryTritonDeepSeekV4SparseAttentionDecodeGraph(
        const Data &q, const Data &windowKV, const Data &compressedKV,
        const Data &attnSink, int windowSize, int compressRatio,
        const int32_t *decodeMeta, float softmaxScale, float *output);
bool FastllmCudaTryTritonDeepSeekV4SqrtSoftplusRouter(
        const Data &logits, const Data &gateBias,
        float routeScale, Data &expertIndex, Data &expertScore);
}
bool FastllmCudaDeepSeekV4HcPost(const weaveinfer::Data &x, const weaveinfer::Data &residual, const float *post,
                                 const float *comb, int bsz, int seqlen, int hcMult, int dim,
                                 weaveinfer::Data &output);
bool FastllmCudaDeepSeekV4HcPostCudaMix(const weaveinfer::Data &x, const weaveinfer::Data &residual,
                                        const weaveinfer::Data &post, const weaveinfer::Data &comb,
                                        int bsz, int seqlen, int hcMult, int dim,
                                        weaveinfer::Data &output);
// 计算每个 outer 行在 [start, end) 范围内的 sum(x^2) (FP32)，用于多卡 RMSNorm 的跨卡归约。
// outer 与通道的物理布局来自 input；output sumOut 长度为 outer。
// 同时如果 copyInput == true 且 input != outputBuffer，会把 input 完整内容拷到 outputBuffer（用于后续 apply 阶段就地写回）。
bool FastllmCudaRMSNormPartSum2(const weaveinfer::Data &input, float *sumOut, int start, int end);
// 给定外部已经聚合好的 sumIn（长度 outer，FP32），按 partChannelsGlobal 计算 scale，并对 input[start:end) 做 weight * scale 写到 output。
// input == output 时为 in-place 操作；start/end 可以是 input 局部坐标，weight 物理上是与 partLocal 对齐的局部权重。
bool FastllmCudaRMSNormPartApply(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output, const float *sumIn, float eps, int start, int end, int partChannelsGlobal);
bool FastllmCudaRMSNormSiluMulFloat16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &gateInput, weaveinfer::Data &output, float eps);
bool FastllmCudaRMSNormSiluMulFloat16WithThreadCount(
    const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &gateInput,
    weaveinfer::Data &output, float eps, int threadCount);
bool FastllmCudaRMSNormSiluMulFloat16CombinedGate(
    const weaveinfer::Data &input, weaveinfer::Data &weight,
    const weaveinfer::Data &combinedGateInput,
    int gateOffset, int gateHeads,
    weaveinfer::Data &output, float eps);
bool FastllmCudaRMSNormSiluMulFloat16HeadMajorCombinedGate(
    const weaveinfer::Data &headMajorInput, weaveinfer::Data &weight,
    const weaveinfer::Data &combinedGateInput,
    int batch, int seqLen,
    int gateOffset, int gateHeads,
    weaveinfer::Data &output, float eps);
bool FastllmCudaLayerNorm(const weaveinfer::Data &input, weaveinfer::Data &gamma, weaveinfer::Data &beta, weaveinfer::Data &output, int axis);
bool FastllmCudaTopK(const weaveinfer::Data &input, weaveinfer::Data &output, int topk);
bool FastllmCudaSelectExpert(const weaveinfer::Data &logits, const weaveinfer::Data *gateBias,
    weaveinfer::Data &index, weaveinfer::Data &score, int topk, bool needNorm, float routeScale);
bool FastllmCudaFusedSoftmaxSelectExpert(const weaveinfer::Data &logits, const weaveinfer::Data *gateBias,
    weaveinfer::Data &index, weaveinfer::Data &score, int topk, bool needNorm, float routeScale);
bool FastllmCudaFusedSigmoidSelectExpert(const weaveinfer::Data &logits, const weaveinfer::Data *gateBias,
    weaveinfer::Data &index, weaveinfer::Data &score, int topk, bool needNorm, float routeScale);
// Remap global expert ids in [expertStart, expertEnd) to local ids. Remote slots
// become index -1 with score 0 so fused MoE kernels can skip them entirely.
bool FastllmCudaMaskAndRemapExpertsForLocalRange(weaveinfer::Data &index, weaveinfer::Data &score,
                                                 int expertStart, int expertEnd);
bool FastllmCudaPermute(weaveinfer::Data &input, const std::vector<int> &axis);
bool FastllmCudaPermuteTo(const weaveinfer::Data &input, weaveinfer::Data &output,
                          const std::vector<int> &axis);
bool TryFastllmCudaAwqGemm(const weaveinfer::Data &input, weaveinfer::Data &weight,
                           const weaveinfer::Data &bias, weaveinfer::Data &output,
                           int numTokens, int inChannels, int outChannels);

/** NVFP4权重在指定GPU上的W4A4后端选择与兼容降级状态。 */
enum class FastllmCudaNvfp4BackendState : uint8_t {
    Uninitialized,
    Prepared,
    CutlassW4A4,
    Cutlass = CutlassW4A4,
    MarlinW4A16Fallback,
    NativeW4A16Fallback,
    Rejected,
};

#ifdef WEAVEINFER_ENABLE_CUTLASS_NVFP4
size_t FastllmCudaNvfp4SwizzledScaleBytes(int rows, int columns);
bool FastllmCudaNvfp4QuantizeActivation(
    const void *input, weaveinfer::DataType inputType,
    uint8_t *output, uint8_t *outputScales,
    int rows, int columns, float globalScale, void *streamPtr = nullptr);
bool FastllmCudaNvfp4QuantizeActivationPadded(
    const void *input, weaveinfer::DataType inputType,
    uint8_t *output, uint8_t *outputScales,
    int rows, int columns, int paddedColumns,
    float globalScale, void *streamPtr = nullptr);
enum class FastllmCudaNvfp4SiluMulVersion {
    Baseline,
    Optimized,
    Cached,
};
bool FastllmCudaSiluMulNvfp4QuantizeVersion(
    const void *input, weaveinfer::DataType inputType,
    uint8_t *output, uint8_t *outputScales,
    int rows, int hidden, float globalScale,
    FastllmCudaNvfp4SiluMulVersion version, void *streamPtr = nullptr);
bool FastllmCudaSiluMulNvfp4Quantize(
    const void *input, weaveinfer::DataType inputType,
    uint8_t *output, uint8_t *outputScales,
    int rows, int hidden, float globalScale, void *streamPtr = nullptr);
bool FastllmCudaSiluMulNvfp4QuantizePadded(
    const void *input, weaveinfer::DataType inputType,
    uint8_t *output, uint8_t *outputScales,
    int rows, int hidden, int paddedHidden,
    float globalScale, void *streamPtr = nullptr);
bool FastllmCudaNvfp4Block16ToCutlass(
    const uint8_t *source, const uint8_t *groupScales,
    uint8_t *packedWeight, uint8_t *weightScales,
    int rows, int columns, void *streamPtr = nullptr);
bool FastllmCudaNvfp4Block16ToCutlassPadded(
    const uint8_t *source, const uint8_t *groupScales,
    uint8_t *packedWeight, uint8_t *weightScales,
    int rows, int columns, int paddedRows, int paddedColumns,
    void *streamPtr = nullptr);
bool FastllmCudaNvfp4CutlassGemmSm100(
    const uint8_t *a, const uint8_t *b, const uint8_t *scaleA,
    const uint8_t *scaleB, const float *alpha, void *d,
    weaveinfer::DataType outputType, int m, int n, int k, void *streamPtr = nullptr);
bool FastllmCudaNvfp4CutlassGemmSm120(
    const uint8_t *a, const uint8_t *b, const uint8_t *scaleA,
    const uint8_t *scaleB, const float *alpha, void *d,
    weaveinfer::DataType outputType, int m, int n, int k, void *streamPtr = nullptr);
bool FastllmCudaNvfp4GroupedGemmSm100(
    const uint8_t *const *a, const uint8_t *const *b,
    const uint8_t *const *scaleA, const uint8_t *const *scaleB,
    const float *const *alpha, void *const *d, const int *rows,
    int groups, int n, int k, weaveinfer::DataType outputType,
    void *streamPtr = nullptr);
bool FastllmCudaNvfp4GroupedGemmSm120(
    const uint8_t *const *a, const uint8_t *const *b,
    const uint8_t *const *scaleA, const uint8_t *const *scaleB,
    const float *const *alpha, void *const *d, const int *rows,
    int groups, int n, int k, weaveinfer::DataType outputType,
    void *streamPtr = nullptr);
bool FastllmCudaNvfp4GroupedGemmSm120DeviceRoutes(
    const uint8_t *aBase, const uint8_t *scaleABase, void *dBase,
    const uint8_t *const *b, const uint8_t *const *scaleB,
    const float *const *alpha, const int *expertOffsets,
    const int *blockscaleOffsets, int groups, int n, int k,
    weaveinfer::DataType outputType, void *streamPtr = nullptr);
bool FastllmCudaPrepareNvfp4W4A4Weight(
    weaveinfer::Data &weight, int inFeatures, int outFeatures,
    const uint8_t **packedWeight, const uint8_t **scales,
    const float **alpha);
bool FastllmCudaTryPrepackNvfp4W4A4Weight(weaveinfer::Data &weight);
FastllmCudaNvfp4BackendState FastllmCudaGetNvfp4W4A4BackendState(
    const weaveinfer::Data &weight, int device);
void FastllmCudaSetNvfp4W4A4BackendState(
    const weaveinfer::Data &weight, int device,
    FastllmCudaNvfp4BackendState state);
void FastllmCudaReleaseNvfp4W4A4CacheForDevice(
    const weaveinfer::Data *weight, int device);
bool TryCudaCutlassNvfp4W4A4(
    const weaveinfer::Data &input, weaveinfer::Data &weight,
    const weaveinfer::Data &bias, weaveinfer::Data &output,
    int m, int n, int k);
bool FastllmCudaCutlassNvfp4W4A4FromSwiglu(
    const weaveinfer::Data &input, weaveinfer::Data &weight,
    const weaveinfer::Data &bias, weaveinfer::Data &output,
    int n, int m, int k);
void FastllmCudaReleaseNvfp4W4A4Cache(const weaveinfer::Data *weight);
bool FastllmCudaMergeMoeNvfp4W4A4Grouped(
    const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &w2,
    weaveinfer::Data &output, weaveinfer::Data **weights, int weightsBatch,
    const weaveinfer::Data &index, const weaveinfer::Data &score,
    int batch, int topk, int hidden, int inter,
    weaveinfer::MoeGateType gateType);
#else
inline bool TryCudaCutlassNvfp4W4A4(
    const weaveinfer::Data &, weaveinfer::Data &, const weaveinfer::Data &,
    weaveinfer::Data &, int, int, int) { return false; }
inline bool FastllmCudaTryPrepackNvfp4W4A4Weight(weaveinfer::Data &) {
    return false;
}
/**
 * 在未启用CUTLASS NVFP4时拒绝取得W4A4权重cache。
 *
 * 本占位实现只用于保持不同CUDA架构下的接口完整性；它不创建cache，
 * 并清空所有可选输出，调用方应据false返回值回退或拒绝对应图路径。
 *
 * @param weight         未使用的逻辑权重。
 * @param inFeatures     未使用的输入特征数。
 * @param outFeatures    未使用的输出特征数。
 * @param packedWeight   可选输出，存在时写为nullptr。
 * @param scales         可选输出，存在时写为nullptr。
 * @param alpha          可选输出，存在时写为nullptr。
 * @return 始终返回false，表示当前构建没有CUTLASS NVFP4权重cache。
 */
inline bool FastllmCudaPrepareNvfp4W4A4Weight(
        weaveinfer::Data &weight, int inFeatures, int outFeatures,
        const uint8_t **packedWeight, const uint8_t **scales,
        const float **alpha) {
    (void)weight;
    (void)inFeatures;
    (void)outFeatures;

    if (packedWeight != nullptr) *packedWeight = nullptr;
    if (scales != nullptr) *scales = nullptr;
    if (alpha != nullptr) *alpha = nullptr;

    return false;
}
inline FastllmCudaNvfp4BackendState FastllmCudaGetNvfp4W4A4BackendState(
        const weaveinfer::Data &, int) {
    return FastllmCudaNvfp4BackendState::Rejected;
}
inline void FastllmCudaSetNvfp4W4A4BackendState(
        const weaveinfer::Data &, int, FastllmCudaNvfp4BackendState) {}
inline void FastllmCudaReleaseNvfp4W4A4CacheForDevice(
        const weaveinfer::Data *, int) {}
inline bool FastllmCudaCutlassNvfp4W4A4FromSwiglu(
    const weaveinfer::Data &, weaveinfer::Data &, const weaveinfer::Data &,
    weaveinfer::Data &, int, int, int) { return false; }
inline void FastllmCudaReleaseNvfp4W4A4Cache(const weaveinfer::Data *) {}
inline bool FastllmCudaMergeMoeNvfp4W4A4Grouped(
    const weaveinfer::Data &, weaveinfer::Data &, weaveinfer::Data &,
    weaveinfer::Data &, weaveinfer::Data **, int, const weaveinfer::Data &,
    const weaveinfer::Data &, int, int, int, int,
    weaveinfer::MoeGateType) {
    return false;
}
#endif
#ifdef WEAVEINFER_ENABLE_CUTLASS_W4A8
bool TryCudaCutlassW4A8(const weaveinfer::Data &input, weaveinfer::Data &weight,
                        const weaveinfer::Data &bias, weaveinfer::Data &output,
                        int n, int m, int k);
bool FastllmCudaW4A8QuantizeActivationPerToken(
    const weaveinfer::Data &input, int n, int m,
    void *fp8Data, float *tokenScales);
bool FastllmCudaW4A8QuantizeActivationPerTokenStream(
    const weaveinfer::Data &input, int n, int m,
    void *fp8Data, float *tokenScales, void *stream);
bool FastllmCudaW4A8PrepareWeightCache(
    weaveinfer::Data &weight, int inChannels, int outChannels);
bool FastllmCudaInspectW4A8Activation(
    const weaveinfer::Data &input, int n, int m,
    std::vector<uint8_t> &fp8Bytes, std::vector<float> &tokenScales);
void FastllmCudaReleaseW4A8WeightCache(weaveinfer::Data &weight);
bool FastllmCudaBFloat16MergeMOEW4A8GroupedIndexed(
    const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &w2,
    weaveinfer::Data &output, weaveinfer::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales,
    const int *routePositions, const int *expertStarts,
    const int *expertCounts, int batch, int topk, int totalTasks,
    int hidden, int inter);
#else
inline bool TryCudaCutlassW4A8(const weaveinfer::Data &, weaveinfer::Data &,
                               const weaveinfer::Data &, weaveinfer::Data &,
                               int, int, int) {
    return false;
}
inline void FastllmCudaReleaseW4A8WeightCache(weaveinfer::Data &weight) {
    weight.w4a8CudaCaches.clear();
}
inline bool FastllmCudaBFloat16MergeMOEW4A8GroupedIndexed(
    const weaveinfer::Data &, weaveinfer::Data &, weaveinfer::Data &,
    weaveinfer::Data &, weaveinfer::Data **, int, const int *, const float *,
    const int *, const int *, const int *, int, int, int, int, int) {
    return false;
}
#endif
#if defined(WEAVEINFER_ENABLE_CUTLASS_W8A8) && \
    defined(WEAVEINFER_CUTLASS_W8A8_SM90)
bool FastllmCudaMergeMOEFp8W8A8CutlassSm90(
    const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &w2,
    weaveinfer::Data &output, weaveinfer::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales,
    const int *routePositions, const int *expertStarts,
    const int *expertCounts, int batch, int topk, int totalTasks,
    int hidden, int inter);
#else
inline bool FastllmCudaMergeMOEFp8W8A8CutlassSm90(
    const weaveinfer::Data &, weaveinfer::Data &, weaveinfer::Data &,
    weaveinfer::Data &, weaveinfer::Data **, int, const int *, const float *,
    const int *, const int *, const int *, int, int, int, int, int) {
    return false;
}
#endif
bool FastllmCudaMatMulFloatInt8(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatInt4(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatInt4NoZero(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatInt4Group(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatInt4Group32(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloat32(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloat16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulBFloat16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatFP8E4M3(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaQuantizeLinearWeightFP8E4M3Block128(
    const weaveinfer::Data &input, weaveinfer::Data &output);
bool FastllmCudaMatMulFloatGGUF(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaFloatMergeMOEGGUFBatch1(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                        weaveinfer::Data **gateups, weaveinfer::Data **downs, const float *scores,
                                        bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaMatMulFloatFP8E4M3Block128(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatFP8E4M3PerChannel(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatNVFP4(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatNVFP4Block16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaMatMulFloatNVFP4Block16E8M0(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);

bool FastllmCudaHalfMatMulFloat32(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);

bool FastllmCudaConv1DPerChannelFloat32(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &bias, int inputChannels, int outputChannels, int kernel, int stride, int pad, weaveinfer::Data &output);
bool FastllmCudaConv1DPerChannelSiluSingleTokenFloat16(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &bias, weaveinfer::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16(weaveinfer::Data &cache, const weaveinfer::Data &newToken, weaveinfer::Data &weight, weaveinfer::Data &bias, weaveinfer::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluTwoTokenFloat16(weaveinfer::Data &cache, const weaveinfer::Data &newTokens, weaveinfer::Data &weight, weaveinfer::Data &bias, weaveinfer::Data &output, weaveinfer::Data *firstTokenCache = nullptr);
bool FastllmCudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16(weaveinfer::Data &cache, const weaveinfer::Data &newTokens, weaveinfer::Data &weight, weaveinfer::Data &bias, weaveinfer::Data &output, weaveinfer::Data **tokenCaches, int numTokenCaches);
bool FastllmCudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointers(
    const std::vector<weaveinfer::Data*> &caches, const weaveinfer::Data &newTokens,
    weaveinfer::Data &weight, weaveinfer::Data &bias, weaveinfer::Data &output,
    const std::vector<weaveinfer::Data*> &tokenCaches, int numTokenCaches,
    int tokenMajorInputOffset = 0);
bool FastllmCudaShiftAppendConv1DPerChannelSiluRaggedPrefillFloat16BatchPointers(
    const std::vector<weaveinfer::Data*> &caches, const weaveinfer::Data &newTokens,
    const std::vector<int> &seqLens, weaveinfer::Data &weight,
    weaveinfer::Data &bias, weaveinfer::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchPointers(const std::vector<weaveinfer::Data*> &caches, const weaveinfer::Data &newToken, weaveinfer::Data &weight, weaveinfer::Data &bias, weaveinfer::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchDevicePointers(void *cudaCachePointers, int batch, const weaveinfer::Data &firstCache, const weaveinfer::Data &newToken, weaveinfer::Data &weight, weaveinfer::Data &bias, weaveinfer::Data &output);
bool FastllmCudaShiftAppendConv1DPerChannelSiluSingleTokenFloat16BatchSlots(void *cudaCachePool, void *cudaSlotIds, int batch, const weaveinfer::Data &firstCache, const weaveinfer::Data &newToken, weaveinfer::Data &weight, weaveinfer::Data &bias, weaveinfer::Data &output);

bool FastllmCudaPackRaggedGdnPrefillFloat16(
    const weaveinfer::Data &q, const weaveinfer::Data &k,
    const weaveinfer::Data &v, const weaveinfer::Data &b,
    const weaveinfer::Data &g, const std::vector<int> &seqLens,
    int paddedSeqLen, float qScale,
    weaveinfer::Data &qPadded, weaveinfer::Data &kPadded,
    weaveinfer::Data &vPadded, weaveinfer::Data &bPadded,
    weaveinfer::Data &gPadded);
bool FastllmCudaUnpackRaggedGdnPrefillFloat16(
    const weaveinfer::Data &padded, const std::vector<int> &seqLens,
    weaveinfer::Data &ragged);
bool FastllmCudaPackRaggedGdnPrefillChunksFloat16(
    const weaveinfer::Data &q, const weaveinfer::Data &k,
    const weaveinfer::Data &v, const weaveinfer::Data &b,
    const weaveinfer::Data &g, const std::vector<int> &seqLens,
    int chunkSize, float qScale,
    weaveinfer::Data &qPacked, weaveinfer::Data &kPacked,
    weaveinfer::Data &vPacked, weaveinfer::Data &bPacked,
    weaveinfer::Data &gPacked);
bool FastllmCudaUnpackRaggedGdnPrefillChunksFloat16(
    const weaveinfer::Data &packed, const std::vector<int> &seqLens,
    int chunkSize, weaveinfer::Data &ragged);
bool FastllmCudaGetRaggedGdnMetadata(
    const std::vector<int> &seqLens, int chunkSize,
    FastllmCudaRaggedGdnMetadataView &view);

bool FastllmCudaConv2DFloat32(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &bias, int inputChannels, int outputChannels, int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, weaveinfer::Data &output);

bool FastllmCudaBatchMatMul(const weaveinfer::Data &input0, const weaveinfer::Data &input1, weaveinfer::Data &output,
                                  int input0Spatial, int input1Spatial, int outputSpatial,
                                  int input0Stride, int input1Stride,
                                  int batch, int n, int m, int k, float alpha);
bool FastllmCudaBatchMatMulTransB(const weaveinfer::Data &input0, const weaveinfer::Data &input1, weaveinfer::Data &output,
                              int input0Spatial, int input1Spatial, int outputSpatial,
                              int input0Stride, int input1Stride,
                              int batch, int n, int m, int k, float alpha);
bool FastllmCudaBatchMatMulTransBHeadMapped(
    const weaveinfer::Data &input0, const weaveinfer::Data &input1,
    weaveinfer::Data &output, int headGroup, float alpha = 1.0f);
bool FastllmCudaRotatePosition2D(weaveinfer::Data &data, const weaveinfer::Data &positionIds,
                                 const weaveinfer::Data &sinData, const weaveinfer::Data &cosData, int rotaryDim);
bool FastllmCudaNearlyRotatePosition2D(weaveinfer::Data &data, const weaveinfer::Data &positionIds,
                                 const weaveinfer::Data &sinData, const weaveinfer::Data &cosData, int rotaryDim, int positionStride);
bool FastllmCudaLlamaRotatePosition2D(weaveinfer::Data &data, const weaveinfer::Data &positionIds,
                                 const weaveinfer::Data &sinData, const weaveinfer::Data &cosData, int rotaryDim);
bool FastllmCudaLlamaRotatePosition2DPart(weaveinfer::Data &data, const weaveinfer::Data &positionIds,
                                 const weaveinfer::Data &sinData, const weaveinfer::Data &cosData, int rotaryDim, int part);
bool FastllmCudaRopeEncoding(weaveinfer::Data &data, const weaveinfer::Data &positionIds, int rotaryDim, float ropeTheta, float ropeScale);
bool FastllmCudaLlama3RopeEncoding(weaveinfer::Data &data, const weaveinfer::Data &positionIds, int rotaryDim,
                                   float ropeTheta, float factor, float originalMaxPosition,
                                   float lowFreqFactor, float highFreqFactor);
bool FastllmCudaYarnRopeEncoding(weaveinfer::Data &data, const weaveinfer::Data &positionIds, int rotaryDim,
                                 float ropeTheta, float factor, float attentionFactor,
                                 float correctionLow, float correctionHigh);
bool FastllmCudaQwen35InterleavedRope(weaveinfer::Data &data, const weaveinfer::Data &positionIds, int rotaryDim,
                                      int sectionT, int sectionH, int sectionW,
                                      float ropeTheta, float ropeScale);
bool FastllmCudaQKVRMSNormRope(weaveinfer::Data &qkv, weaveinfer::Data &qNormWeight, weaveinfer::Data &kNormWeight,
                                const weaveinfer::Data &positionIds,
                                int q_heads, int k_heads, int head_dim,
                                int rotateDim, float eps, float ropeTheta, float ropeScale);
// 融合 QKVRMSNormRope + Split KV + AppendPagedCacheBatch
// qkv: [bs, seqlen, total_dim], qOutput: [bs*q_heads, seqlen, head_dim] (permuted)
// K/V 直接写入 paged cache
bool FastllmCudaQKVRMSNormRopeSplitAppendPagedCache(
    weaveinfer::Data &qkv, weaveinfer::Data &qNormWeight, weaveinfer::Data &kNormWeight,
    const weaveinfer::Data &positionIds,
    weaveinfer::Data &qOutput,
    uint8_t *pagedKData, uint8_t *pagedVData,
    int32_t *insertIndexs, int32_t *insertPositions,
    int32_t *lastPageLens,
    int q_heads, int k_heads, int head_dim,
    int rotateDim, float eps, float ropeTheta, float ropeScale,
    int pageLen, int maxPages, weaveinfer::DataType pagedDataType, int batch,
    int doQKNorm,
    int useLlama3 = 0, float llama3Factor = 1.0f,
    float llama3OriginalMaxPosition = 131072.0f,
    float llama3LowFreqFactor = 1.0f,
    float llama3HighFreqFactor = 32.0f,
    int useYarn = 0, float yarnFactor = 1.0f,
    float yarnAttentionFactor = 1.0f,
    float yarnCorrectionLow = 0.0f,
    float yarnCorrectionHigh = 1.0f);
bool FastllmCudaQwen35QGateKVRMSNormRopeSplitAppendPagedCache(
    weaveinfer::Data &qgatekv, weaveinfer::Data &qNormWeight, weaveinfer::Data &kNormWeight,
    const weaveinfer::Data &positionIds,
    weaveinfer::Data &qOutput, weaveinfer::Data &gateOutput,
    uint8_t *pagedKData, uint8_t *pagedVData,
    int32_t *insertIndexs, int32_t *insertPositions,
    int32_t *lastPageLens,
    int qHeads, int kHeads, int headDim,
    int rotaryDim, int sectionT, int sectionH, int sectionW,
    float eps, float ropeTheta, float ropeScale,
    int pageLen, weaveinfer::DataType pagedDataType, int batch,
    int doQKNorm);
bool FastllmCudaQwen35QGateKVPrefill(
    const weaveinfer::Data &qgatekv,
    const weaveinfer::Data &qNormWeight,
    const weaveinfer::Data &kNormWeight,
    const weaveinfer::Data &positionIds,
    weaveinfer::Data &qOutput, weaveinfer::Data &gateOutput,
    weaveinfer::Data &kOutput, weaveinfer::Data &vOutput,
    int qHeads, int kHeads, int headDim,
    int rotaryDim, int sectionT, int sectionH, int sectionW,
    float eps, float ropeTheta, float ropeScale);
bool FastllmCudaAdvanceDecodeMeta(
    int32_t *insertPositions, int32_t *lastPageLens, int batch);
bool FastllmCudaRepeatPenalty (weaveinfer::Data &input, weaveinfer::Data &penalty, weaveinfer::Data &penaltyScale);
bool FastllmCudaTopKTopPSampling(float *logits, float *temperatures,
                                  int *topKArr, float *topPArr,
                                  int *output,
                                  int batch, int vocabSize);
bool FastllmCudaTopKTopPSamplingWithTypicalAcceptance(
                                  float *logits, float *temperatures,
                                  int *topKArr, float *topPArr,
                                  int *output,
                                  int batch, int vocabSize,
                                  const int *typicalCandidateIds,
                                  const int *typicalCandidateRows,
                                  unsigned char *typicalAccepted,
                                  int *typicalRecoveredIds,
                                  int typicalCount,
                                  float typicalPosteriorThreshold,
                                  float typicalPosteriorAlpha);
bool FastllmCudaTopKTopPSamplingToDevice(
                                  float *logits, float *probs,
                                  float *temperatures, int *topKArr,
                                  float *topPArr,
                                  int *penaltyIds, float *penaltyFactors,
                                  int penaltyTokens,
                                  int *output, float *floatOutput,
                                  int batch, int vocabSize);
bool FastllmCudaGreedySampling(float *logits, int *output,
                               int batch, int vocabSize);
bool FastllmCudaGreedySamplingWithFloatOutput(float *logits, int *output,
                                              float *floatOutput,
                                              int batch, int vocabSize);
bool FastllmCudaGreedySamplingWithScores(float *logits, int *output,
                                         float *scores, int batch,
                                         int vocabSize);
bool FastllmCudaGreedySamplingPackedCandidateWithIdOffset(
                                         float *logits,
                                         void *packedCandidates,
                                         int batch, int vocabSize,
                                         int idOffset);
bool FastllmCudaMergeShardedGreedyCandidates(
                                         const void *packedCandidates,
                                         int *output, float *floatOutput,
                                         int ranks, int batch);
bool FastllmCudaSampleTopK(float *topk, float *temperatures,
                           int *topKArr, float *topPArr, float *randoms,
                           int *output,
                           int batch, int maxTopK);
bool FastllmCudaApplyLognAttn (weaveinfer::Data &input, weaveinfer::Data &lognAttn, weaveinfer::Data &positionIds);

bool FastllmCudaAttentionBatch(weaveinfer::Data **q, weaveinfer::Data **k, weaveinfer::Data **v,
                          weaveinfer::Data **mask, weaveinfer::Data **output, int group, float scale, int batch);
bool FastllmCudaSplitBatch(weaveinfer::Data &input, weaveinfer::Data **outputs, int axis);
bool FastllmCudaCatBatch(weaveinfer::Data **inputs, weaveinfer::Data &output, int axis);
bool FastllmCudaMulBatch(weaveinfer::Data **inputs, float v, int batch, weaveinfer::Data **outputs);
bool FastllmCudaSoftmaxBatch(weaveinfer::Data **inputs, weaveinfer::Data **outputs, int axis, int batch);
bool FastllmCudaBatchMatMulTransBBatch(void **i0s, void **i1s, void **os,
                                      int *ns, int *ms, int *ks,
                                      int *i0Strides, int *i1Strides, float alpha, int batch);
bool FastllmCudaBatchMatMulBatch(void **i0s, void **i1s, void **os,
                                       int *ns, int *ms, int *ks,
                                       int *i0Strides, int *i1Strides, float alpha, int batch);

bool FastllmCudaHalfAttention(const weaveinfer::Data &q, const weaveinfer::Data &k, const weaveinfer::Data &v,
                          const weaveinfer::Data &mask, const weaveinfer::Data &output, int group, float scale, int maskType);
bool FastllmCudaHalfPagedAttention(weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v, weaveinfer::Data &output, int group, float scale, bool inited = false);
bool FastllmCudaHalfPagedAttentionBatch(weaveinfer::Data &q, weaveinfer::Data &kCaches, weaveinfer::Data &vCaches, weaveinfer::Data &qSizes, weaveinfer::Data &pageSizes, weaveinfer::Data &pageIndexs, weaveinfer::Data &lastPageLens, weaveinfer::Data &output, int group, float scale, int attentionType, bool inited = false, bool sync = true, bool enableCudaGraph = false, int flashInferCudaGraph = -1, int windowLeft = -1, const void *graphResourceOwner = nullptr);
bool FastllmCudaHalfMatMulFloat16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k, bool addTo = false);
enum FastllmCudaLinearFp16Path {
    WEAVEINFER_CUDA_LINEAR_FP16_PATH_AUTO = 0,
    WEAVEINFER_CUDA_LINEAR_FP16_PATH_NATIVE = 1,
    WEAVEINFER_CUDA_LINEAR_FP16_PATH_CUBLAS = 2,
};
// AUTO keeps B1-B7 on the native kernels, uses the verified Qwen3.6 B8 GDN
// specialization for 5120x48 without bias, and retains cuBLAS otherwise.
// Exposed so correctness tests can verify the production dispatch policy.
FastllmCudaLinearFp16Path FastllmCudaResolveLinearFp16AutoPath(int n, int m, int k, bool addTo, bool hasBias);
// Explicit path selection is intended for correctness tests and benchmarks.
// Production callers should use AUTO through FastllmCudaHalfMatMulFloat16.
// NATIVE supports one to eight rows; CUBLAS bypasses AUTO dispatch.
bool FastllmCudaHalfMatMulFloat16WithPath(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k, bool addTo, bool allowRouterSpecialization, FastllmCudaLinearFp16Path path);
bool FastllmCudaHalfMatMulFloat16WithRouterSpecialization(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k, bool addTo, bool allowRouterSpecialization);
// Fuses the Qwen3.5 FP16 router and shared-gate projections for one to seven
// flattened decode rows. Larger batches keep the cuBLAS GEMM path.
bool FastllmCudaQwen35RouterSharedGateFloat16(const weaveinfer::Data &input, weaveinfer::Data &routerWeight, weaveinfer::Data &sharedGateWeight, weaveinfer::Data &routerOutput, weaveinfer::Data &sharedGateOutput, bool sigmoidSharedGate = false);
bool FastllmCudaHalfMatMulFloat16AddToNoBias(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulBFloat16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatInt8(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMergeMOEInt8Batch1Indexed(const weaveinfer::Data &input,
                                              weaveinfer::Data &scratch,
                                              weaveinfer::Data &output,
                                              weaveinfer::Data **weights,
                                              int weightsBatch,
                                              const int32_t *indices,
                                              const float *scores,
                                              int topk);
bool FastllmCudaHalfMatMulFloatInt4Group(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatInt4Group32(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMergeMOEInt4GroupBatch1Indexed(const weaveinfer::Data &input,
                                                   weaveinfer::Data &scratch,
                                                   weaveinfer::Data &output,
                                                   weaveinfer::Data **weights,
                                                   int weightsBatch,
                                                   const int32_t *indices,
                                                   const float *scores,
                                                   int topk);
bool FastllmCudaHalfMergeMOEInt4GroupSmallBatchIndexed(const weaveinfer::Data &input,
                                                       weaveinfer::Data &scratch,
                                                       weaveinfer::Data &output,
                                                       weaveinfer::Data **weights,
                                                       int weightsBatch,
                                                       const int32_t *indices,
                                                       const float *scores,
                                                       int batch,
                                                       int topk);
bool FastllmCudaHalfMergeMOEInt4GroupMarlinIndexed(
        const weaveinfer::Data &input, weaveinfer::Data &gateOutput,
        weaveinfer::Data &activation, weaveinfer::Data &output,
        weaveinfer::Data **weights, int weightsBatch,
        const int32_t *indices, const float *scores,
        int batch, int topk);
bool FastllmCudaHalfMatMulFloatInt4Group128(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatInt4NoZero(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
void FastllmCudaFP8E4M3EnsureScalesAndBiasOnDevice(weaveinfer::Data &weight, const weaveinfer::Data &bias, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3Swiglu(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3AddTo(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool FastllmCudaRegisterMoeFp8ExpertTableFromPacked(weaveinfer::Data **weights, int weightsBatch, int hidden, int inter,
                                                    void *packedGateWeights, void *packedGateScales,
                                                    void *packedDownWeights, void *packedDownScales,
                                                    int gateBlockM, int gateBlockK, int downBlockM, int downBlockK);
bool FastllmCudaHalfMergeMOEFP8E4M3Batch1(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                          weaveinfer::Data **gateups, weaveinfer::Data **downs, const float *scores,
                                          bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOEFP8E4M3Batch1Indexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                 weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                 const float *scores, int topk, int hidden, int inter,
                                                 bool allowWarpSpecialization = true);
bool FastllmCudaHalfMergeMOEFP8E4M3Block128Batch1Indexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                         weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                         const float *scores, int topk, int hidden, int inter);
bool FastllmCudaHalfFusedMOEFP8E4M3(const weaveinfer::Data &input, weaveinfer::Data &gate, weaveinfer::Data &up,
                                    weaveinfer::Data &down, const weaveinfer::Data &index, const weaveinfer::Data &score,
                                    weaveinfer::Data &w1, weaveinfer::Data &output,
                                    int batch, int topk, int hidden, int inter, int experts, float swigluLimit,
                                    bool allowWarpSpecialization = true);
bool FastllmCudaHalfFusedMOEFP8E4M3Block128(const weaveinfer::Data &input, weaveinfer::Data &gate, weaveinfer::Data &up,
                                            weaveinfer::Data &down, const weaveinfer::Data &index, const weaveinfer::Data &score,
                                            weaveinfer::Data &w1, weaveinfer::Data &output,
                                            int batch, int topk, int hidden, int inter, int experts, float swigluLimit);
bool FastllmCudaHalfMergeMOEFP8E4M3SmallBatchIndexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                     weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                     const float *scores, int batch, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOEFP8E4M3GroupedIndexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &w2, weaveinfer::Data &output,
                                                  weaveinfer::Data **weights, int weightsBatch,
                                                  const int *routeRows, const float *routeScales,
                                                  const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                  int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4Batch1(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                        weaveinfer::Data **gateups, weaveinfer::Data **downs, const float *scores,
                                        bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4Batch1Indexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                               weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                               const float *scores, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4Batch1IndexedSharedFP8(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                        weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                        const float *scores, float sharedScale,
                                                        int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4SmallBatchIndexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                   weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                   const float *scores, int batch, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4GroupedIndexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &w2, weaveinfer::Data &output,
                                                weaveinfer::Data **weights, int weightsBatch,
                                                const int *routeRows, const float *routeScales,
                                                const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool FastllmCudaHalfMatMulFloatFP8E4M3Block128(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3PerChannel(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3Block128Swiglu(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatFP8E4M3Block128AddTo(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatNVFP4(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatNVFP4Block16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulFloatNVFP4Block16E8M0(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMatMulGGUF(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaHalfMergeMOEGGUFBatch1(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                       weaveinfer::Data **gateups, weaveinfer::Data **downs, const float *scores,
                                       bool scoresOnCuda, int topk, int hidden, int inter);

bool FastllmCudaBFloat16MatMulBFloat16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulInt4Group32(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFloat32(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFloat16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulNVFP4(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3Swiglu(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3AddTo(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool FastllmCudaBFloat16MergeMOEFP8E4M3Batch1(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                              weaveinfer::Data **gateups, weaveinfer::Data **downs, const float *scores,
                                              bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOEFP8E4M3Batch1Indexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                     weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                     const float *scores, int topk, int hidden, int inter,
                                                     bool allowWarpSpecialization = true);
bool FastllmCudaBFloat16MergeMOEFP8E4M3Block128Batch1Indexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                             weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                             const float *scores, int topk, int hidden, int inter);
bool FastllmCudaBFloat16FusedMOEFP8E4M3(const weaveinfer::Data &input, weaveinfer::Data &gate, weaveinfer::Data &up,
                                        weaveinfer::Data &down, const weaveinfer::Data &index, const weaveinfer::Data &score,
                                        weaveinfer::Data &w1, weaveinfer::Data &output,
                                        int batch, int topk, int hidden, int inter, int experts, float swigluLimit,
                                        bool allowWarpSpecialization = true);
bool FastllmCudaBFloat16FusedMOEFP8E4M3Block128(const weaveinfer::Data &input, weaveinfer::Data &gate, weaveinfer::Data &up,
                                                weaveinfer::Data &down, const weaveinfer::Data &index, const weaveinfer::Data &score,
                                                weaveinfer::Data &w1, weaveinfer::Data &output,
                                                int batch, int topk, int hidden, int inter, int experts, float swigluLimit);
bool FastllmCudaBFloat16MergeMOEFP8E4M3SmallBatchIndexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                         weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                         const float *scores, int batch, int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOEFP8E4M3GroupedIndexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &w2, weaveinfer::Data &output,
                                                      weaveinfer::Data **weights, int weightsBatch,
                                                      const int *routeRows, const float *routeScales,
                                                      const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                      int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOENVFP4Batch1(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                            weaveinfer::Data **gateups, weaveinfer::Data **downs, const float *scores,
                                            bool scoresOnCuda, int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOENVFP4Batch1Indexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                   weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                   const float *scores, int topk, int hidden, int inter);
bool FastllmCudaHalfMergeMOENVFP4Batch1ExpertParallel(const weaveinfer::Data &input, weaveinfer::Data &w1,
                                                      weaveinfer::Data &output, weaveinfer::Data **weights,
                                                      int weightsBatch, const int32_t *globalIndices,
                                                      const float *scores, int topk,
                                                      int ownerRank, int ownerCount);
bool FastllmCudaBFloat16MergeMOENVFP4Batch1ExpertParallel(const weaveinfer::Data &input, weaveinfer::Data &w1,
                                                           weaveinfer::Data &output, weaveinfer::Data **weights,
                                                           int weightsBatch, const int32_t *globalIndices,
                                                           const float *scores, int topk,
                                                           int ownerRank, int ownerCount);
bool FastllmCudaHalfMergeMOEVllmMarlinBatch1ExpertParallel(
        const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
        weaveinfer::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount);
bool FastllmCudaBFloat16MergeMOEVllmMarlinBatch1ExpertParallel(
        const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
        weaveinfer::Data **weights, int weightsBatch, const int32_t *globalIndices,
        const float *scores, int topk, int ownerRank, int ownerCount);
void FastllmCudaReleaseMergeMOEVllmMarlinCache(const weaveinfer::Data *layerKey);
#ifdef WEAVEINFER_ENABLE_DSV4_MOE_DEEPGEMM_SM120
bool FastllmCudaBFloat16MergeMOEDeepGemmSm120ExpertParallel(
        const weaveinfer::Data &input, weaveinfer::Data &output,
        weaveinfer::Data **weights, int weightsBatch,
        const int32_t *globalIndices, const float *scores,
        int topk, int ownerRank, int ownerCount, float swigluLimit);
bool FastllmCudaBFloat16MergeMOEDeepGemmSm120TensorParallel(
        const weaveinfer::Data &input, weaveinfer::Data &output,
        weaveinfer::Data **weights, int weightsBatch,
        const int32_t *globalIndices, const float *scores, int topk,
        float swigluLimit);
void FastllmCudaReleaseMergeMOEDeepGemmSm120Cache(
        const weaveinfer::Data *layerKey);
#endif
bool FastllmCudaBFloat16MergeMOENVFP4Batch1IndexedSharedFP8(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                            weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                            const float *scores, float sharedScale,
                                                            int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOENVFP4SmallBatchIndexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                                       weaveinfer::Data **weights, int weightsBatch, const int32_t *indices,
                                                       const float *scores, int batch, int topk, int hidden, int inter);
bool FastllmCudaBFloat16MergeMOENVFP4GroupedIndexed(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &w2, weaveinfer::Data &output,
                                                    weaveinfer::Data **weights, int weightsBatch,
                                                    const int *routeRows, const float *routeScales,
                                                    const int *routePositions, const int *expertStarts, const int *expertCounts,
                                                    int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);
bool FastllmCudaBFloat16MatMulFP8E4M3Block128(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3PerChannel(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3Block128Swiglu(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulFP8E4M3Block128AddTo(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output, float alpha, bool overwrite, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3PerChannel(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearInt8W8A8Sm90(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFp8W8A8(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFp8W8A8Sm120(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
enum class FastllmCudaFp8W8A8BackendState : uint8_t {
    Uninitialized,
    Prepared,
    Cutlass,
    Rejected,
};
bool FastllmCudaTryPrepareFp8W8A8Weight(weaveinfer::Data &weight);
FastllmCudaFp8W8A8BackendState FastllmCudaGetFp8W8A8BackendState(
    const weaveinfer::Data &weight, int device);
void FastllmCudaReleaseFp8W8A8BackendState(const weaveinfer::Data *weight);
bool FastllmCudaTryPrepareFp8W8A8Block128Weight(weaveinfer::Data &weight);
FastllmCudaFp8W8A8BackendState FastllmCudaGetFp8W8A8Block128BackendState(
    const weaveinfer::Data &weight, int device);
void FastllmCudaReleaseFp8W8A8Block128BackendState(
    const weaveinfer::Data *weight);
bool FastllmCudaCutlassLinearFp8W8A8Block128(
    const weaveinfer::Data &input, weaveinfer::Data &weight,
    const weaveinfer::Data &bias, weaveinfer::Data &output,
    int m, int k, int n);
bool FastllmCudaCutlassLinearFP8E4M3Block128Add(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNorm(const weaveinfer::Data &input, weaveinfer::Data &normWeight, float eps, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromRMSNormMaterialize(
        const weaveinfer::Data &input, weaveinfer::Data &normWeight, float eps,
        weaveinfer::Data &normOutput,
        weaveinfer::Data &weight, const weaveinfer::Data &bias,
        weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGate(
        const weaveinfer::Data &headMajorInput, weaveinfer::Data &normWeight,
        const weaveinfer::Data &combinedGateInput,
        int batch, int seqLen, int gateOffset, int gateHeads, float eps,
        weaveinfer::Data &weight, const weaveinfer::Data &bias,
        weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromGdnOutputGateAdd(
        const weaveinfer::Data &headMajorInput, weaveinfer::Data &normWeight,
        const weaveinfer::Data &combinedGateInput,
        int batch, int seqLen, int gateOffset, int gateHeads, float eps,
        weaveinfer::Data &weight, const weaveinfer::Data &bias,
        weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromSwiglu(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaCutlassLinearFP8E4M3Block128FromSwigluAdd(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulNVFP4Block16(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulNVFP4Block16E8M0(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MatMulGGUF(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);
bool FastllmCudaBFloat16MergeMOEGGUFBatch1(const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
                                           weaveinfer::Data **gateups, weaveinfer::Data **downs, const float *scores,
                                           bool scoresOnCuda, int topk, int hidden, int inter);

bool FastllmCudaTritonLinearFP8E4M3Block128(
    const char *quantCubitPath, const char *quantKernelName, int quantNumWarps, int quantShared,
    const char *matmulCubitPath, const char *matmulKernelName, int matmulNumWarps, int matmulShared,
    int blockM, int blockN, int blockK, int groupSizeM, bool packedWeight, bool stridedMatmul,
    const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output,
    int n, int m, int k);

bool FastllmCudaTritonDeepSeekV4WoA(
    const char *cubinPath, const char *kernelName, int numWarps, int shared,
    int blockTokens, int blockOut, int blockHidden,
    const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output,
    int numTokens, int groups, int outRank, int hiddenSize);

bool FastllmCudaTritonDeepSeekV4SparseAttentionDecodeGraph(
    const char *splitCubinPath, const char *splitKernelName,
    int splitNumWarps, int splitShared,
    const char *mergeCubinPath, const char *mergeKernelName,
    int mergeNumWarps, int mergeShared,
    int compressedCapacity, int numSplits, int splitSize,
    int splitHeadBlock, int blockD, int mergeBlockD, const weaveinfer::Data &q,
    const weaveinfer::Data &windowKV, const weaveinfer::Data &compressedKV,
    const weaveinfer::Data &attnSink, int windowSize, int compressRatio,
    const int32_t *decodeMeta, float softmaxScale, float *output);

bool FastllmCudaTritonDeepSeekV4SqrtSoftplusRouter(
    const char *cubinPath, const char *kernelName,
    int numWarps, int shared, int numExperts, int topk, int blockN,
    const weaveinfer::Data &logits, const weaveinfer::Data &gateBias,
    float routeScale, weaveinfer::Data &expertIndex,
    weaveinfer::Data &expertScore);

bool FastllmCudaTritonChunkGatedDeltaRulePrefill(
    const char *hCubinPath, const char *hKernelName, int hNumWarps, int hShared,
    const char *oCubinPath, const char *oKernelName, int oNumWarps, int oShared,
    const char *oFusedDecayCubinPath,
    const char *oFusedDecayKernelName,
    int oFusedDecayNumWarps, int oFusedDecayShared,
    const char *hPrecomputedScaleCubinPath,
    const char *hPrecomputedScaleKernelName,
    int hPrecomputedScaleNumWarps, int hPrecomputedScaleShared,
    bool precomputeScale, bool fuseDecayMask,
    int chunks, int chunkSize, int kDim, int vDim,
    int hBlockV, int oBlockV,
    weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v,
    weaveinfer::Data &g, weaveinfer::Data &attn,
    weaveinfer::Data &decayMask, weaveinfer::Data &kCumdecay,
    weaveinfer::Data &lastRecurrentState, weaveinfer::Data &coreAttnOut);

bool FastllmCudaTritonChunkGatedDeltaRuleVarlenPrefill(
    const char *hCubinPath, const char *hKernelName,
    int hNumWarps, int hShared,
    const char *oCubinPath, const char *oKernelName,
    int oNumWarps, int oShared,
    const char *oFusedDecayCubinPath,
    const char *oFusedDecayKernelName,
    int oFusedDecayNumWarps, int oFusedDecayShared,
    const char *hPrecomputedScaleCubinPath,
    const char *hPrecomputedScaleKernelName,
    int hPrecomputedScaleNumWarps, int hPrecomputedScaleShared,
    const char *oDirectQkCubinPath,
    const char *oDirectQkKernelName,
    int oDirectQkNumWarps, int oDirectQkShared,
    bool precomputeScale, bool fuseDecayMask, bool directOutputQk,
    int maxChunks, int chunkSize, int kDim, int vDim,
    int hBlockV, int oBlockV, const std::vector<int> &seqLens,
    weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v,
    weaveinfer::Data &g, weaveinfer::Data &attn,
    weaveinfer::Data &decayMask, weaveinfer::Data &kCumdecay,
    weaveinfer::Data &lastRecurrentState,
    weaveinfer::Data &coreAttnOut);

bool FastllmCudaTritonChunkGdnKkt(
    const char *cubinPath, const char *kernelName,
    int numWarps, int shared,
    const weaveinfer::Data &kBeta, const weaveinfer::Data &k,
    int headGroup, weaveinfer::Data &output);

bool FastllmCudaTritonChunkGdnPostConv(
    const char *cubinPath, const char *kernelName,
    int numWarps, int shared, int blockT,
    const weaveinfer::Data &qInput, const weaveinfer::Data &kInput,
    const weaveinfer::Data &qkvInput, const weaveinfer::Data &gInput,
    const weaveinfer::Data &betaInput,
    int batch, int seqLen, int keyHeads, int valueHeads,
    int kDim, int vDim, float qScale,
    weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v,
    weaveinfer::Data &g, weaveinfer::Data &beta,
    weaveinfer::Data &kBeta, weaveinfer::Data &vBeta);

bool FastllmCudaTritonChunkGdnRecompute(
    const char *cubinPath, const char *kernelName,
    int numWarps, int shared,
    bool precomputeScale, bool internalExp, int blockD,
    const weaveinfer::Data &attn, const weaveinfer::Data &vBeta,
    const weaveinfer::Data &kBeta, const weaveinfer::Data &gExp,
    const weaveinfer::Data &g,
    weaveinfer::Data &vOutput, weaveinfer::Data &kOutput);

bool FastllmCudaTritonMergeMOEFP8E4M3Indexed(
    const char *const *cubinPaths, const char *const *kernelNames,
    const int *numWarps, const int *shared,
    int routeBlockT, int maxExperts, int groupBlockM, int groupBlockN, int groupBlockK, int groupSizeM,
    const weaveinfer::Data &input, weaveinfer::Data &w1, weaveinfer::Data &output,
    weaveinfer::Data **weights, int weightsBatch, const int32_t *indices, const float *scores,
    int batch, int topk, int hidden, int inter);
bool FastllmCudaTritonMergeMOEFP8E4M3Block128Indexed(
    const char *const *cubinPaths, const char *const *kernelNames,
    const int *numWarps, const int *shared,
    int routeBlockT, int maxExperts, int groupBlockM, int groupBlockN,
    int groupBlockK, int groupSizeM, const weaveinfer::Data &input,
    weaveinfer::Data &w1, weaveinfer::Data &output, weaveinfer::Data **weights,
    int weightsBatch, const int32_t *indices, const float *scores,
    int batch, int topk, int hidden, int inter);
bool FastllmCudaTritonMergeMOEFP8E4M3IndexedIsPacked(
    weaveinfer::Data **weights, int weightsBatch, int hidden, int inter);

bool FastllmCudaTritonFusedMOEFP8E4M3(
    const char *const *cubinPaths, const char *const *kernelNames,
    const int *numWarps, const int *shared,
    int routeBlockT, int maxExperts, int groupBlockM, int groupBlockN, int groupBlockK, int groupSizeM,
    const weaveinfer::Data &input, weaveinfer::Data &gate, weaveinfer::Data &up, weaveinfer::Data &down,
    const weaveinfer::Data &index, const weaveinfer::Data &score,
    weaveinfer::Data &w1, weaveinfer::Data &output,
    int batch, int topk, int hidden, int inter, int experts);
bool FastllmCudaTritonFusedMOEFP8E4M3Block128(
    const char *const *cubinPaths, const char *const *kernelNames,
    const int *numWarps, const int *shared,
    int routeBlockT, int maxExperts, int groupBlockM, int groupBlockN, int groupBlockK, int groupSizeM,
    const weaveinfer::Data &input, weaveinfer::Data &gate, weaveinfer::Data &up, weaveinfer::Data &down,
    const weaveinfer::Data &index, const weaveinfer::Data &score,
    weaveinfer::Data &w1, weaveinfer::Data &output,
    int batch, int topk, int hidden, int inter, int experts);

bool FastllmCudaHalfMatMulFloat16Swiglu(const weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output, int n, int m, int k);

void FastllmResetLogitsOfEOS(int batch, weaveinfer::Data *logits, const std::vector<int> res_lenght,
    const std::vector<int> eos_nums, const std::vector<int> eos_ids);
void FastllmResetLogitsOfEOSAll(int batch, weaveinfer::Data *logits, const std::vector<int> &eos_ids);

void FastllmRecurrentGatedDeltaRule(weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v, weaveinfer::Data &g, weaveinfer::Data &b, weaveinfer::Data &last_recurrent_state, weaveinfer::Data &core_attn_out, float qScale = 1.0f);
bool FastllmLinearAttentionStateTransposeKVToVKFloat16(weaveinfer::Data &last_recurrent_state);
bool FastllmLinearAttentionStateTransposeVKToKVFloat16(weaveinfer::Data &last_recurrent_state);
bool FastllmRecurrentGatedDeltaRuleNormTransposedFloat16(weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v, weaveinfer::Data &g, weaveinfer::Data &b, weaveinfer::Data &normWeight, weaveinfer::Data &last_recurrent_state, weaveinfer::Data &core_attn_out, float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleNormBaTransposedFloat16(weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v, weaveinfer::Data &a, weaveinfer::Data &b, weaveinfer::Data &normWeight, weaveinfer::Data &aLog, weaveinfer::Data &dtBias, weaveinfer::Data &last_recurrent_state, weaveinfer::Data &core_attn_out, float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleFromConvBaTransposedFloat16(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    weaveinfer::Data &last_recurrent_state, weaveinfer::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
// Benchmark/validation entry for the single-token transposed recurrent kernel.
bool FastllmRecurrentGatedDeltaRuleFromConvBaTransposedFloat16WithConfig(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    weaveinfer::Data &last_recurrent_state, weaveinfer::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale, int tileV, bool exactNorm128);
bool FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    weaveinfer::Data &last_recurrent_state, weaveinfer::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16Snapshots(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    weaveinfer::Data &last_recurrent_state, weaveinfer::Data &core_attn_out,
    weaveinfer::Data **tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshots(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    const std::vector<weaveinfer::Data*> &lastRecurrentStates,
    weaveinfer::Data &coreAttnOut,
    const std::vector<weaveinfer::Data*> &tokenStates, int numTokenStates,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
void FastllmRecurrentGatedDeltaRuleBatch(weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v, weaveinfer::Data &g, weaveinfer::Data &b, std::vector<weaveinfer::Data*> &last_recurrent_states, weaveinfer::Data &core_attn_out, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleBatchDevicePointers(
    weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v, weaveinfer::Data &g, weaveinfer::Data &b,
    weaveinfer::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    weaveinfer::Data &core_attn_out, float qScale = 1.0f);
void FastllmRecurrentGatedDeltaRuleBatchFromConvBa(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    std::vector<weaveinfer::Data*> &last_recurrent_states, weaveinfer::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
void FastllmRecurrentGatedDeltaRuleBatchFromConvBaTransposed(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    std::vector<weaveinfer::Data*> &last_recurrent_states, weaveinfer::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleBatchFromConvBaDevicePointers(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    weaveinfer::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    weaveinfer::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleBatchFromConvBaTransposedDevicePointers(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    weaveinfer::Data &first_recurrent_state, void *cudaStatePointers, int batch,
    weaveinfer::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
bool FastllmRecurrentGatedDeltaRuleBatchFromConvBaTransposedSlots(
    weaveinfer::Data &convOutput, weaveinfer::Data &ba, weaveinfer::Data &normWeight,
    weaveinfer::Data &aLog, weaveinfer::Data &dtBias,
    void *cudaStatePool, void *cudaSlotIds, int batch,
    weaveinfer::Data &core_attn_out,
    int numKHeads, int numVHeads, int headKDim, int headVDim,
    float eps, float qScale = 1.0f);
void FastllmChunkGatedDeltaRulePrefill(weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v,
    weaveinfer::Data &g, weaveinfer::Data &attn, weaveinfer::Data &k_cumdecay,
    weaveinfer::Data &last_recurrent_state, weaveinfer::Data &core_attn_out);
bool FastllmChunkGatedDeltaRuleVarlenPrefillNative(
    weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v,
    weaveinfer::Data &g, weaveinfer::Data &attn,
    weaveinfer::Data &k_cumdecay, weaveinfer::Data &last_recurrent_state,
    const std::vector<int> &seqLens, weaveinfer::Data &core_attn_out,
    const weaveinfer::Data *decay_mask = nullptr,
    bool apply_decay_mask = false);

void FastllmCudaSetDevice(int gpu_id);
int FastllmCudaGetDevice();
int FastllmCudaRuntimeArch();
int GetPointerDeviceId(void *ptr);
bool FastllmCudaValidatePointerRange(const void *ptr, size_t bytes,
                                     int expectedDevice);
int FastllmCudaGetDeviceCount();
#ifdef  __cplusplus
}
#endif

#ifdef __CUDACC__
/* CUDA kernel declarations (shared by linear/ggml/attention .cu files) */
extern __global__ void FastllmCudaFloat2HalfKernel(float* a, half *b, int len);
extern __global__ void FastllmCudaHalf2FloatKernel(half* a, float *b, int len);
extern __global__ void FastllmCudaBF162FloatKernel(uint16_t* a, float *b, int len);
extern __global__ void FastllmCudaBiasKernel(float *a, float *bias, int k);
extern __global__ void FastllmCudaBiasKernel(half *a, half *bias, int k);
extern __global__ void FastllmCudaFloat2Bf16Kernel(float* a, __nv_bfloat16* b, int len);
extern __global__ void FastllmCudaBF162HalfKernel(uint16_t* a, half *b, int len);
extern __global__ void FastllmCudaHalf2BF16Kernel(half* a, __nv_bfloat16 *b, int len);
extern __global__ void FastllmCudaBiasKernel(__nv_bfloat16* a, __nv_bfloat16* bias, int k);

#ifndef WEAVEINFER_CUDA_NO_MALLOC_CHECK_MACRO
#define cudaMalloc(ptr, size) FastllmCudaCheckedMalloc((void **)(ptr), (size), __FILE__, __LINE__)
#endif
#endif

#endif // WEAVEINFER_CUDA_CUH
