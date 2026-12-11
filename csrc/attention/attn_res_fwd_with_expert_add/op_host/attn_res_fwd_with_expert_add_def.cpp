// SPDX-License-Identifier: Apache-2.0
#include "../../attn_res_fwd/op_host/attn_res_fwd_op_def.h"

namespace ops {
using AttnResFwdWithExpertAdd = AttnResFwdDef<true>;
OP_ADD(AttnResFwdWithExpertAdd);
} // namespace ops
