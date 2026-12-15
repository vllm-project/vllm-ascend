/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_OPS_TRANSFORMER_CUSTOM_H_
#define ACLNN_OPS_TRANSFORMER_CUSTOM_H_

#include "aclnn_add_rms_norm_bias.h"
#include "aclnn_grouped_matmul_situ_quant.h"
#include "aclnn_hc_post.h"
#include "aclnn_hc_pre.h"
#include "aclnn_moe_gating_top_k_hash.h"
#include "aclnn_situ_mx_quant.h"
#include "aclnn_swiglu_group_quant.h"
#include "aclnn_compressor.h"
#include "aclnn_compressor_metadata.h"
#include "aclnn_hisparse_resolve_residency.h"
#include "aclnn_indexer_compress_epilog_v2.h"
#include "aclnn_inplace_partial_rotary_mul.h"
#include "aclnn_k2q_csr_hist.h"
#include "aclnn_k2q_csr_meta.h"
#include "aclnn_k2q_csr_row_prefix.h"
#include "aclnn_k2q_csr_scatter.h"
#include "aclnn_k2q_csr_tile_prefix.h"
#include "aclnn_kv_compress_epilog_v2.h"
#include "aclnn_kv_quant_sparse_attn_sharedkv.h"
#include "aclnn_kv_quant_sparse_flash_attention_vllm.h"
#include "aclnn_qsa_union_inputs.h"
#include "aclnnInner_sparse_flash_attention_vllm.h"
#include "aclnn_chunk_fwd_o_vllm.h"
#include "aclnn_chunk_gated_delta_rule_fwd_h_vllm.h"
#include "aclnn_scatter_nd_update_sk.h"
#include "aclnn_attn_res_fwd.h"
#include "aclnn_indexer_region_score.h"
#include "aclnn_kv_quant_sparse_attn_sharedkv_metadata.h"
#include "aclnn_quant_lightning_indexer_v2_metadata.h"
#include "aclnn_sparse_flash_attention_vllm.h"

#endif // ACLNN_OPS_TRANSFORMER_CUSTOM_H_
