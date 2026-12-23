// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class HisparseResolvePlan : public OpDef {
 public:
  explicit HisparseResolvePlan(const char* name) : OpDef(name) {
    // The two signatures differ only in the dtype of the current KV write slots.
    const std::initializer_list<ge::Format> ndFormat = {ge::FORMAT_ND, ge::FORMAT_ND};
    auto required = [&ndFormat](auto& param, ge::DataType dtype = ge::DT_INT32) -> auto& {
      return param.ParamType(REQUIRED).DataType({dtype, dtype}).Format(ndFormat).UnknownShapeFormat(ndFormat);
    };
    required(Input("logical")).IgnoreContiguous();
    required(Input("starts"));
    required(Input("states"));
    for (const char* table : {"source", "resident", "hot"}) {
      required(Input(table)).IgnoreContiguous();
    }
    required(Input("valid_rows"));
    Input("lengths")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_INT32, ge::DT_INT32})
        .Format(ndFormat)
        .UnknownShapeFormat(ndFormat);
    Input("write_slots")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_INT32, ge::DT_INT64})
        .Format(ndFormat)
        .UnknownShapeFormat(ndFormat);
    required(Input("request_ids"));

    for (const char* attr : {"hostRows", "hotRows", "attentionBlockStride", "requests", "logicalStride", "sourceStride",
                             "residentStride", "hotStride", "attentionStride", "teamSize"}) {
      Attr(attr).AttrType(REQUIRED).Int();
    }

    required(Output("tags"));
    required(Output("shadow"));
    required(Output("lru"), ge::DT_INT16);
    required(Output("physical"));
    required(Output("attention")).IgnoreContiguous();
    required(Output("swap_host"));
    required(Output("swap_device"));
    required(Output("swap_counts"));
    required(Output("stats"), ge::DT_INT64);
    required(Output("exchange"));
    required(Output("refill_plan"));

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicShapeSupportFlag(true)
        .DynamicRankSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
        .ExtendCfgInfo("prebuildPattern.value", "Opaque");
    AICore().AddConfig("ascend950", config);
  }
};
OP_ADD(HisparseResolvePlan);
}  // namespace ops
