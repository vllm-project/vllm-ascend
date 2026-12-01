// SPDX-License-Identifier: Apache-2.0
#include "hc_gated_residual_nz_tiling.h"
#include "register/op_def_registry.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

REGISTER_OPS_TILING_TEMPLATE(HcGatedResidualNz, HcGatedResidualNzTiling, 0);

static ge::graphStatus Tiling(gert::TilingContext* context)
{
    return Ops::Transformer::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus Parse(gert::TilingParseContext* context)
{
    return context != nullptr && context->GetPlatformInfo() != nullptr ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

IMPL_OP_OPTILING(HcGatedResidualNz).Tiling(Tiling).TilingParse<HcGatedResidualNzCompileInfo>(Parse);

} // namespace optiling
