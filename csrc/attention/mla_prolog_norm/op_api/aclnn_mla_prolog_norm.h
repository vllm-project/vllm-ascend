#ifndef ACLNN_MLA_PROLOG_NORM_H
#define ACLNN_MLA_PROLOG_NORM_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnMlaPrologNormGetWorkspaceSize(
    const aclTensor* x, const aclTensor* gammaQ, const aclTensor* gammaKv, const aclTensor* sin, const aclTensor* cos,
    const aclTensor* index, const aclTensor* clipAlpha, const aclTensor* smoothScales, aclTensor* kvCache,
    aclTensor* krCache, aclTensor* normalized, aclTensor* quantized, aclTensor* quantScale, int64_t weightQuantMode,
    int64_t kvCacheQuantMode, int64_t tileSize,
    double epsQ, double epsKv, const char* cacheMode, double qcQrScale, double kcScale,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnMlaPrologNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                     aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
