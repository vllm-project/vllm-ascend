// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
// Single HiSparse residency op. The resolve launch carries every input and
// output; stats are accumulated by the kernel or adapter. Invalidation is
// implemented by the shared Triton kernel in vllm_ascend/ops/triton/hisparse.py
// on every SoC, so there is no native mode for it. All tensors are optional at
// the def level; each tiling/kernel path validates the bound geometry.
class HisparseResolveResidency : public OpDef {
public:
    explicit HisparseResolveResidency(const char* name) : OpDef(name) {
        const std::initializer_list<ge::Format> formats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        Input("logical").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("hot_table").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("requests").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("states").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("source").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("resident").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("valid_rows").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Attr("hostRows").AttrType(REQUIRED).Int();
        Attr("hotBlockSize").AttrType(REQUIRED).Int();
        Attr("sourceBlockSize").AttrType(REQUIRED).Int();
        Attr("residentBlockSize").AttrType(REQUIRED).Int();
        Attr("residentNullBlock").AttrType(REQUIRED).Int();
        Attr("attentionBlockStride").AttrType(REQUIRED).Int();
        Attr("maxUnionRows").AttrType(REQUIRED).Int();
        Attr("attentionCapacity").AttrType(REQUIRED).Int();
        Attr("logicalStride").AttrType(REQUIRED).Int();
        Attr("sourceStride").AttrType(REQUIRED).Int();
        Attr("residentStride").AttrType(REQUIRED).Int();
        Attr("hotTableStride").AttrType(REQUIRED).Int();
        Attr("attentionStride").AttrType(REQUIRED).Int();
        Attr("countsStride").AttrType(REQUIRED).Int();
        Attr("byteMissMask").AttrType(REQUIRED).Int();
        // 0: the cooperative multi-core wave on every AIV (chip-wide barriers).
        // 1: one AIV per request group with no chip-wide barrier, for a resolver
        // that runs beside compute on another stream and must not hold it back.
        // 2: the cooperative wave on few blocks (two per request group, eight at
        // least), for a class that mostly takes the device-hit exit.
        Attr("coreMode").AttrType(REQUIRED).Int();
        Output("tags").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats);
        Output("lru").ParamType(OPTIONAL)
            .DataType({ge::DT_INT16, ge::DT_INT16, ge::DT_INT16}).Format(formats).UnknownShapeFormat(formats);
        Output("physical").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats);
        Output("resolved").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats);
        Output("errors").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats);
        Output("attention").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats);
        Output("counts").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats);
        Output("swap_host").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats);
        Output("swap_device").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats);
        Output("swap_counts").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}).Format(formats).UnknownShapeFormat(formats);
        Output("miss_mask").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_UINT8, ge::DT_BOOL}).Format(formats).UnknownShapeFormat(formats);
        Output("stats").ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64}).Format(formats).UnknownShapeFormat(formats);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .DynamicRankSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("prebuildPattern.value", "Opaque");
        // arch22 (ascend910b / ascend910_93) reuses the same config; the
        // kernel entry selects its implementation through __CCE_AICORE__.
        AICore().AddConfig("ascend950", config);
        AICore().AddConfig("ascend910_93", config);
        AICore().AddConfig("ascend910b", config);
    }
};
OP_ADD(HisparseResolveResidency);
}  // namespace ops
