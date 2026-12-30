// SPDX-License-Identifier: Apache-2.0
/*!
 * \file matmul_swiglu_def.cpp
 * \brief Operator definition for fused Matmul(gate_up) + SwiGLU (Ascend 950).
 *
 *   Y = silu(X @ gateW^T) * (X @ upW^T)
 *   x      : [M, K]      bf16 ND
 *   weight : [N, K]      bf16 ND or K-outer FRACTAL_NZ [K/16,N/16,16,16]
 *                        (gate;up tile-interleaved, N = 2 * Y.width; NZ weight is
 *                        pre-packed K-fractal-major to match B1 and avoid ND2NZ)
 *   y      : [M, N/2]    bf16 ND
 *
 *   Registration mirrors the ascend950 production NZ swiglu op (gmm_swiglu_oai_mx_quant):
 *   only DynamicCompileStaticFlag + DynamicShapeSupportFlag (NO DynamicFormatFlag), so a
 *   FRACTAL_NZ weight does not fork the runtime simplifiedKey (avoids ACLNN_ERR_FIND_KERNEL).
 */

#include "register/op_def_registry.h"

namespace ops {
class MatmulSwiglu : public OpDef {
public:
    explicit MatmulSwiglu(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        OpAICoreConfig cfg;
        cfg.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "matmul_swiglu");
        this->AICore().AddConfig("ascend950", cfg);
    }
};

OP_ADD(MatmulSwiglu);
}  // namespace ops
