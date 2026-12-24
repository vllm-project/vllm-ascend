// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include "register/op_def_registry.h"

#include <vector>

namespace ops {
class A5AivDelay : public OpDef {
public:
    explicit A5AivDelay(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> types = {ge::DT_INT64};
        const std::vector<ge::Format> formats = {ge::FORMAT_ND};
        this->Input("ticket").ParamType(REQUIRED).DataType(types).Format(formats);
        this->Attr("delay_us").Int();
        this->Output("ticket_out").ParamType(REQUIRED).DataType(types).Format(formats);
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(A5AivDelay);
}  // namespace ops
