// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class FastConcatQkvBeta : public OpDef {
public:
    explicit FastConcatQkvBeta(const char* name) : OpDef(name) {
        this->Input("qkv").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("beta").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("aiv_limit").AttrType(REQUIRED).Int(0);
        this->AICore().AddConfig("ascend950").AddConfig("ascend910_93");
    }
};
OP_ADD(FastConcatQkvBeta);
}  // namespace ops
