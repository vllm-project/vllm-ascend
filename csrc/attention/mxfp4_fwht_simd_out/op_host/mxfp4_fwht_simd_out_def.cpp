// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "register/op_def_registry.h"

namespace ops {
class Mxfp4FwhtSimdOut : public OpDef {
 public:
  explicit Mxfp4FwhtSimdOut(const char* name) : OpDef(name) {
    this->Input("value")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("signs")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("out")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("inverse").AttrType(REQUIRED).Bool(false);
    this->AICore().AddConfig("ascend950");
  }
};
OP_ADD(Mxfp4FwhtSimdOut);
}  // namespace ops
