// SPDX-License-Identifier: Apache-2.0
#include "home_gmm_impl.h"
#include "tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(MoonepHomeGmm,
    ASCENDC_TPL_UINT_DECL(MODE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1));

#if ORIG_DTYPE_X == DT_BF16
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
    ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 0),
    ASCENDC_TPL_TILING_STRUCT_SEL(MoonepHomeGmmBf16Tiling)));
#else
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
    ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, 1),
    ASCENDC_TPL_TILING_STRUCT_SEL(RangeArgs)));
#endif

template <int8_t MODE>
__global__ __aicore__ void moonep_home_gmm(
    GM_ADDR x, GM_ADDR weight, GM_ADDR weight_scale, GM_ADDR x_scale, GM_ADDR counts,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
#if ORIG_DTYPE_X == DT_BF16
    static_assert(MODE == kHomeGmmBf16Key);
    (void)weight_scale;
    (void)x_scale;
    REGISTER_TILING_DEFAULT(MoonepHomeGmmBf16Tiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepHomeGmmBf16Tiling, params, tiling);
    if (params.plan.nz != 0) {
        if (params.plan.transposed != 0) {
            home_gmm_bf16_kernel<CubeFormat::NZ, true>(x, weight, counts, out, params.range, params.plan);
        } else {
            home_gmm_bf16_kernel<CubeFormat::NZ, false>(x, weight, counts, out, params.range, params.plan);
        }
    } else if (params.plan.transposed != 0) {
        home_gmm_bf16_kernel<CubeFormat::ND, true>(x, weight, counts, out, params.range, params.plan);
    } else {
        home_gmm_bf16_kernel<CubeFormat::ND, false>(x, weight, counts, out, params.range, params.plan);
    }
#else
    static_assert(MODE == kHomeGmmMxfp4Key);
    REGISTER_TILING_DEFAULT(RangeArgs);
    GET_TILING_DATA_WITH_STRUCT(RangeArgs, params, tiling);
    home_gmm_mxfp4_kernel(x, weight, weight_scale, x_scale, counts, out, params);
#endif
}
