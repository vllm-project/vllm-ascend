// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class MoonepPrefetch : public OpDef {
public:
    explicit MoonepPrefetch(const char* name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> weights{ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::Format> ndFormats{ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("remote_expert").ParamType(REQUIRED).DataType(weights).Format(ndFormats).UnknownShapeFormat(ndFormats);
        // UDMA passes a byte view of the INT32 expert IDs to select its binary.
        this->Input("experts_to_copy").ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_UINT8}).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("prefetch_buffers").ParamType(REQUIRED).DataType(weights).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Attr("blocks").AttrType(REQUIRED).Int();
        this->Attr("prefetch_qp").AttrType(REQUIRED).Int();
        this->Attr("use_udma").AttrType(REQUIRED).Bool();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MoonepPrefetch);
}  // namespace ops
