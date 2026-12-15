#ifndef INDEXER_REGION_SCORE_PROTO_H_
#define INDEXER_REGION_SCORE_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(IndexerRegionScore)
    .INPUT(query, ge::TensorType::ALL())
    .INPUT(weights, ge::TensorType::ALL())
    .INPUT(key_summary, ge::TensorType::ALL())
    .INPUT(actual_kv_lengths, ge::TensorType::ALL())
    .INPUT(block_table, ge::TensorType::ALL())
    .INPUT(cu_seq_lens, ge::TensorType::ALL())
    .OUTPUT(output, ge::TensorType::ALL())
    .OUTPUT(selected_region_ids, ge::TensorType::ALL())
    .REQUIRED_ATTR(max_region_len, Int)
    .ATTR(top_k, Int, 512)
    .ATTR(region_size, Int, 8)
    .ATTR(head_scale, Float, 1)
    .ATTR(cache_mode, Int, 1)
    .ATTR(mask_mode, Int, 3)
    .ATTR(sort_mode, Int, 1)
    .ATTR(return_score, Bool, true)
    .OP_END_FACTORY_REG(IndexerRegionScore);

}

#endif
