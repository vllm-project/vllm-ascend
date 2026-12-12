// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class FusedTransposeGatedRmsnorm : public OpDef {
public:
    explicit FusedTransposeGatedRmsnorm(const char* name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("gate_storage").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("num_actual_tokens").AttrType(REQUIRED).Int(0);
        this->Attr("tp_size").AttrType(REQUIRED).Int(0);
        this->Attr("capacity").AttrType(REQUIRED).Int(0);
        this->Attr("rank_heads").AttrType(REQUIRED).Int(0);
        this->Attr("gate_stride").AttrType(REQUIRED).Int(0);
        this->Attr("eps").AttrType(REQUIRED).Float(1.0e-6f);
        this->Attr("is_silu").AttrType(REQUIRED).Int(0);
        this->Attr("aiv_limit").AttrType(REQUIRED).Int(0);
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(FusedTransposeGatedRmsnorm);
}  // namespace ops
