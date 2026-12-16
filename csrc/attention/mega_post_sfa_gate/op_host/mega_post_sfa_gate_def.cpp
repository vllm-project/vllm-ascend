// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class MegaPostSfaGate : public OpDef {
public:
    explicit MegaPostSfaGate(const char* name) : OpDef(name) {
        this->Input("attn_out").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("gate_raw").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("t_local").AttrType(REQUIRED).Int(0);
        this->Attr("tp_size").AttrType(REQUIRED).Int(0);
        this->Attr("chunk_size").AttrType(REQUIRED).Int(0);
        this->Attr("gate_cap").AttrType(REQUIRED).Int(0);
        this->Attr("o_cap").AttrType(REQUIRED).Int(0);
        this->Attr("aiv_limit").AttrType(REQUIRED).Int(0);
        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(MegaPostSfaGate);
}  // namespace ops
