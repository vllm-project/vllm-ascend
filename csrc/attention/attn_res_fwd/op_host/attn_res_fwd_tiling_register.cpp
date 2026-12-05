// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <algorithm>

#include "attn_res_fwd_tiling.h"
#include "tiling_base/tiling_templates_registry.h"
#include "register/op_def_registry.h"
namespace optiling {
class AttnResFwdWithExpertAddTiling final : public AttnResFwdTiling {
public:
    explicit AttnResFwdWithExpertAddTiling(gert::TilingContext *context) : AttnResFwdTiling(context)
    {
        inputParams_.opName = "AttnResFwdWithExpertAdd";
    }

protected:
    ge::graphStatus GetPlatformInfo() override
    {
        const auto status = AttnResFwdTiling::GetPlatformInfo();
        if (status == ge::GRAPH_SUCCESS && compileInfo_.regBase) {
            // The A5 32-AIC configuration allows up to 64 AIVs. This op uses only AIVs.
            constexpr uint64_t A5_MAX_EXPERT_ADD_AIVS = 64U;
            compileInfo_.aivNum = std::min(compileInfo_.aivNum, A5_MAX_EXPERT_ADD_AIVS);
            tilingData_.usedCoreNum = static_cast<uint32_t>(compileInfo_.aivNum);
        }
        return status;
    }

    ge::graphStatus GetShapeAttrsInfo() override
    {
        if (GetExpertShapeAttrsInfo() != ge::GRAPH_SUCCESS ||
            !fusedChain_ || tilingData_.fusedAdd == 0 || tilingData_.mix == 0 ||
            tilingData_.saveMaterialized != 0 || tilingData_.needBackward != 0) {
            return ge::GRAPH_FAILED;
        }
        constexpr size_t expertAddend = 6;
        const auto *shape = context_->GetInputShape(expertAddend);
        const auto *desc = context_->GetInputDesc(expertAddend);
        if (shape == nullptr || desc == nullptr || desc->GetDataType() != ge::DT_BF16) {
            return ge::GRAPH_FAILED;
        }
        const auto &dims = shape->GetOriginShape();
        if (dims.GetDimNum() != 2 || dims.GetDim(0) != tilingData_.numTokens ||
            dims.GetDim(1) != tilingData_.hiddenSize) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }
};

REGISTER_OPS_TILING_TEMPLATE(AttnResFwd, AttnResFwdTiling, 0);
REGISTER_OPS_TILING_TEMPLATE(AttnResFwdWithExpertAdd, AttnResFwdWithExpertAddTiling, 0);
static ge::graphStatus Tiling(gert::TilingContext *context) {
    return Ops::Transformer::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}
static ge::graphStatus Parse(gert::TilingParseContext *context) {
    return context != nullptr && context->GetPlatformInfo() != nullptr ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}
IMPL_OP_OPTILING(AttnResFwd).Tiling(Tiling).TilingParse<AttnResFwdCompileInfo>(Parse);
IMPL_OP_OPTILING(AttnResFwdWithExpertAdd).Tiling(Tiling).TilingParse<AttnResFwdCompileInfo>(Parse);
}
