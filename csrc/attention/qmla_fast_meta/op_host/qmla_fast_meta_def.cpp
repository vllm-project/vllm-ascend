// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class QmlaFastMeta : public OpDef {
public:
    explicit QmlaFastMeta(const char* name) : OpDef(name)
    {
        this->Input("lengths").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("cu").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("used").ParamType(OPTIONAL).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Output("schedule").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Attr("heads").AttrType(REQUIRED).Int();
        this->Attr("group_requests").AttrType(REQUIRED).Bool();
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(QmlaFastMeta);
}  // namespace ops
