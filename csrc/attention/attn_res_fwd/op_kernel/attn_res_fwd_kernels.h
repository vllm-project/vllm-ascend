// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
#include "arch22/attn_res_fwd_reload.h"
#include "arch22/attn_res_fwd_resident.h"
#include "arch22/attn_res_fwd_cooperative.h"
#include "arch22/attn_res_fwd_token_group.h"
#else
#include "arch35/attn_res_fwd_reload.h"
#include "arch35/attn_res_fwd_resident.h"
#include "arch35/attn_res_fwd_cooperative.h"
#include "arch35/attn_res_fwd_token_group.h"
#endif
#include "attn_res_fwd_tiling_data.h"
#include "tiling_key_attn_res_fwd.h"
