#pragma once

#include "fastllm.h"

// V100 等无 FlashInfer 时的原生分页注意力实现（gather + cublas / graph-capturable kernel）。
bool FastllmCudaHalfPagedAttentionFastllmFallback(
    weaveinfer::Data &q, weaveinfer::Data &k, weaveinfer::Data &v, weaveinfer::Data &output, int group, float scale);

bool FastllmCudaHalfPagedAttentionBatchFastllmFallback(
    weaveinfer::Data &q, weaveinfer::Data &kCaches, weaveinfer::Data &vCaches,
    weaveinfer::Data &qSizes, weaveinfer::Data &pageSizes, weaveinfer::Data &pageIndexs,
    weaveinfer::Data &lastPageLens, weaveinfer::Data &output, int group, float scale,
    bool hostPageTableCurrent = false, bool graphWarmup = false);
