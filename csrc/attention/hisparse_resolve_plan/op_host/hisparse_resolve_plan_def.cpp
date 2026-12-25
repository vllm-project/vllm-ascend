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
    auto optional = [&ndFormat](auto& param, ge::DataType dtype = ge::DT_INT32) -> auto& {
      return param.ParamType(OPTIONAL).DataType({dtype, dtype}).Format(ndFormat).UnknownShapeFormat(ndFormat);
    };
    required(Input("logical")).IgnoreContiguous();
    required(Input("starts"));
    required(Input("states"));
    for (const char* table : {"source", "resident", "hot"}) {
      required(Input(table)).IgnoreContiguous();
    }
    required(Input("valid_rows"));
    optional(Input("lengths"));
    Input("write_slots")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_INT32, ge::DT_INT64})
        .Format(ndFormat)
        .UnknownShapeFormat(ndFormat);
    required(Input("request_ids"));

    for (const char* attr :
         {"hostRows", "hotRows", "attentionBlockStride", "requests", "logicalStride", "sourceStride", "residentStride",
          "hotStride", "attentionStride", "teamSize", "maxUnionRows", "residentNullBlock"}) {
      Attr(attr).AttrType(REQUIRED).Int();
    }

    required(Output("tags"));
    required(Output("shadow"));
    required(Output("lru"), ge::DT_INT16);
    required(Output("physical"));
    optional(Output("attention")).IgnoreContiguous();
    optional(Output("swap_host"));
    optional(Output("swap_device"));
    optional(Output("swap_counts"));
    optional(Output("stats"), ge::DT_INT64);
    required(Output("exchange"));
    optional(Output("refill_plan"));
    optional(Output("errors"));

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
