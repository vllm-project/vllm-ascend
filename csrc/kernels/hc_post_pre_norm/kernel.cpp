// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "hc_pre_fields.h"
#include "hc_pre_m_k_split_core.h"
#if defined(__DAV_C220_VEC__)
#include "activation.h"
#endif

// A3 specialization: 4 HC channels, width 5120, 20 Sinkhorn iterations.
__aicore__ inline int ceil_div(int x, int y) { return (x + y - 1) / y; }
__aicore__ inline void init_hc_tiling(HcPreTilingData &d, int tokens, int cores, float eps, float hc_eps) {
    int groups = ceil_div(tokens, 256);
    if (groups > cores)
        groups = cores;
    if (cores / groups == 1)
        groups = cores;
    while (cores % groups != 0)
        groups++;
    int m_per = ceil_div(ceil_div(tokens, groups), 16) * 16;
    int k_per = ceil_div(ceil_div(20480, cores / groups), 256) * 256;
    d.bs = tokens;
    d.k = 20480;
    d.hcMix = 24;
    d.hcMult = 4;
    d.d = 5120;
    d.hcMultAlign = 8;
    d.cubeCoreNum = cores;
    d.cubeBlockDimM = groups;
    d.cubeBlockDimK = ceil_div(20480, k_per);
    d.multCoreSplitMSize = m_per;
    d.multCoreSplitKSize = k_per;
    d.mL1Size = m_per < 256 ? m_per : 256;
    int kl1 = 32768 / d.mL1Size;
    d.kL1Size = (kl1 < 1024 ? kl1 : 1024) / 128 * 128;
    d.cvLoopKSize = 1024;
    d.stage1MFactor = 16;
    d.rowOfFormerBlock = ceil_div(tokens, 2 * cores);
    d.secondUsedCoreNum = ceil_div(tokens, d.rowOfFormerBlock);
    d.rowOfTailBlock = tokens - (d.secondUsedCoreNum - 1) * d.rowOfFormerBlock;
    d.stage2RowFactor = 1;
    d.rowLoopOfFormerBlock = ceil_div(d.rowOfFormerBlock, d.stage2RowFactor);
    d.rowLoopOfTailBlock = ceil_div(d.rowOfTailBlock, d.stage2RowFactor);
    d.tailRowFactorOfFormerBlock = (d.rowOfFormerBlock - 1) % d.stage2RowFactor + 1;
    d.tailRowFactorOfTailBlock = (d.rowOfTailBlock - 1) % d.stage2RowFactor + 1;
    // The coefficient-only epilogue never reads the activation staging queues.
    d.dLoop = 0;
    d.dFactor = 16;
    d.tailDFactor = 16;
    if (tokens > 32) {
        d.prePostCoreNum = 8;
        d.sinkhornCoreNum = 2 * cores - 8;
        d.prePostRowOfFormerBlock = ceil_div(tokens, d.prePostCoreNum);
        d.secondUsedCoreNum = ceil_div(tokens, d.prePostRowOfFormerBlock);
        d.prePostRowOfTailBlock = tokens - (d.secondUsedCoreNum - 1) * d.prePostRowOfFormerBlock;
        // Pre/post writes four coefficients per row. Sinkhorn can vectorize
        // across 64 tokens in its element-major layout. Both use on-chip UB.
        constexpr int kLongBatchMinTokens = 1024;
        const int maxPrePostRows = tokens >= kLongBatchMinTokens ? 16 : 8;
        d.prePostRowFactor = d.prePostRowOfFormerBlock < maxPrePostRows ? d.prePostRowOfFormerBlock : maxPrePostRows;
        d.prePostRowLoopOfFormerBlock = ceil_div(d.prePostRowOfFormerBlock, d.prePostRowFactor);
        d.prePostRowLoopOfTailBlock = ceil_div(d.prePostRowOfTailBlock, d.prePostRowFactor);
        d.prePostTailRowFactorOfFormerBlock = (d.prePostRowOfFormerBlock - 1) % d.prePostRowFactor + 1;
        d.prePostTailRowFactorOfTailBlock = (d.prePostRowOfTailBlock - 1) % d.prePostRowFactor + 1;
        d.sinkhornRowOfFormerBlock = ceil_div(tokens, d.sinkhornCoreNum);
        d.sinkhornUsedCoreNum = ceil_div(tokens, d.sinkhornRowOfFormerBlock);
        d.sinkhornRowOfTailBlock = tokens - (d.sinkhornUsedCoreNum - 1) * d.sinkhornRowOfFormerBlock;
        const int maxRows = tokens >= kLongBatchMinTokens ? 64 : 8;
        d.sinkhornRowFactor = d.sinkhornRowOfFormerBlock < maxRows ? d.sinkhornRowOfFormerBlock : maxRows;
        d.sinkhornRowLoopOfFormerBlock = ceil_div(d.sinkhornRowOfFormerBlock, d.sinkhornRowFactor);
        d.sinkhornRowLoopOfTailBlock = ceil_div(d.sinkhornRowOfTailBlock, d.sinkhornRowFactor);
        d.sinkhornTailRowFactorOfFormerBlock = (d.sinkhornRowOfFormerBlock - 1) % d.sinkhornRowFactor + 1;
        d.sinkhornTailRowFactorOfTailBlock = (d.sinkhornRowOfTailBlock - 1) % d.sinkhornRowFactor + 1;
    }
    d.iterTimes = 20;
    d.hcEps = hc_eps;
    d.normEps = eps;
    d.hasPreOut = 1;
    d.hasPreMix = 0;
}
extern "C" __global__ __aicore__ void hc_post_pre_norm(GM_ADDR a, GM_ADDR r, GM_ADDR ap, GM_ADDR ac, GM_ADDR am,
                                                   GM_ADDR f, GM_ADDR scale, GM_ADDR base, GM_ADDR weight,
                                                   GM_ADDR h, GM_ADDR y, GM_ADDR post,
                                                   GM_ADDR comb, GM_ADDR pre, GM_ADDR scratch, int tokens,
                                                   int cores, float eps, float hc_eps) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    HcPreTilingData d{};
    init_hc_tiling(d, tokens, cores, eps, hc_eps);
    AscendC::TPipe first;
#if defined(__DAV_C220_VEC__)
    hc_activation::activation_rows((__gm__ bfloat16_t *)a, (__gm__ bfloat16_t *)r, (__gm__ float *)ap,
                                   (__gm__ float *)ac, (__gm__ float *)am, (__gm__ bfloat16_t *)weight,
                                   (__gm__ bfloat16_t *)h, (__gm__ bfloat16_t *)y, tokens,
                                   2 * cores, eps);
#endif
    AscendC::SyncAll<false>();
    HcPre::HcPreMembaseKSplitCorePart1<bfloat16_t> projection;
    projection.Init(h, f, scratch, &d, &first);
    projection.Process();
    first.Destroy();
    AscendC::TPipe second;
    if (tokens > 32) {
        HcPre::HcPreMembaseKSplitCorePart2<bfloat16_t, false> coefficients;
        coefficients.Init(h, scale, base, y, post, comb, am, pre, scratch, &d, &second);
        coefficients.Process();
    } else {
        HcPre::HcPreMembaseKSplitCorePart2<bfloat16_t, true> coefficients;
        coefficients.Init(h, scale, base, y, post, comb, am, pre, scratch, &d, &second);
        coefficients.Process();
    }
    second.Destroy();
}
