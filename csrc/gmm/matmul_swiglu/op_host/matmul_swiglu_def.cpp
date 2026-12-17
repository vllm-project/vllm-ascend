// SPDX-License-Identifier: Apache-2.0
/*!
 * \file matmul_swiglu_def.cpp
 * \brief Operator definition for fused Matmul(gate_up) + SwiGLU (Ascend 950 only).
 *
 *   Y = silu(X @ gateW^T) * (X @ upW^T)
 *   x      : [M, K]      bf16 ND
 *   weight : [N, K]      bf16 ND (gate;up tile-interleaved, N = 2 * Y.width)
 *   y      : [M, N/2]    bf16 ND
 */

#include "register/op_def_registry.h"

namespace ops {
class MatmulSwiglu : public OpDef {
public:
    explicit MatmulSwiglu(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        OpAICoreConfig cfg;
        cfg.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "matmul_swiglu");
        this->AICore().AddConfig("ascend950", cfg);
    }
};

OP_ADD(MatmulSwiglu);
}  // namespace ops
