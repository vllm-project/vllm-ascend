// SPDX-License-Identifier: Apache-2.0
#include "attn_res_fwd_op_def.h"

namespace ops {
using AttnResFwd = AttnResFwdDef<false>;
OP_ADD(AttnResFwd);
} // namespace ops
