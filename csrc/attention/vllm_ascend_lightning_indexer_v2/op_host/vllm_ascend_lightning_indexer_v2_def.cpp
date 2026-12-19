// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class VllmAscendLightningIndexerV2 : public OpDef {
public:
    explicit VllmAscendLightningIndexerV2(const char *name) : OpDef(name)
    {
        this->Input("q").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("k").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        this->Input("w").ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        for (const char *input : {"cu_seqlens_q", "seqused_k", "block_table", "visible_lengths"}) {
            this->Input(input).ParamType(REQUIRED).DataTypeList({ge::DT_INT32})
                .FormatList({ge::FORMAT_ND}).AutoContiguous();
        }
        this->Output("sparse_indices").ParamType(REQUIRED).DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        this->Output("sparse_values").ParamType(REQUIRED).DataTypeList({ge::DT_FLOAT}).FormatList({ge::FORMAT_ND});
        this->Attr("topk").AttrType(REQUIRED).Int();
        this->Attr("key_stride_0").AttrType(REQUIRED).Int();
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};
OP_ADD(VllmAscendLightningIndexerV2);
} // namespace ops
