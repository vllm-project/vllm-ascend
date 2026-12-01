// SPDX-License-Identifier: Apache-2.0
#ifndef HC_GATED_RESIDUAL_NZ_TILING_H
#define HC_GATED_RESIDUAL_NZ_TILING_H

#include <tiling/tiling_api.h>
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "err/ops_err.h"
#include "../op_kernel/hc_gated_residual_nz_tiling_data.h"

namespace optiling {

struct HcGatedResidualNzCompileInfo {
    uint64_t aicNum{0UL};
    uint64_t aivNum{0UL};
    uint64_t ubSize{0UL};
};

class HcGatedResidualNzTiling : public Ops::Transformer::OpTiling::TilingBaseClass {
public:
    explicit HcGatedResidualNzTiling(gert::TilingContext* context)
        : Ops::Transformer::OpTiling::TilingBaseClass(context)
    {
        InitCompileInfo();
    }
    ~HcGatedResidualNzTiling() override = default;

protected:
    bool IsCapable() override
    {
        return true;
    }
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    void InitCompileInfo();

    HcGatedResidualNzCompileInfo compileInfo_{};
    HcGatedResidualNzTilingData tilingData_{};
    uint64_t tilingKey_{TILING_KEY_HC_NZ_SMALL_64};
    uint64_t workspaceSize_{0UL};
};

} // namespace optiling

#endif // HC_GATED_RESIDUAL_NZ_TILING_H
