#ifndef MOE_GATING_TOP_K_HASH_PROTO_H_
#define MOE_GATING_TOP_K_HASH_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(MoeGatingTopKHash)
    .INPUT(x, ge::TensorType::ALL())
    .OPTIONAL_INPUT(bias, ge::TensorType::ALL())
    .OPTIONAL_INPUT(input_ids, ge::TensorType::ALL())
    .OPTIONAL_INPUT(tid2eid, ge::TensorType::ALL())
    .OPTIONAL_INPUT(bias_vl, ge::TensorType::ALL())
    .OPTIONAL_INPUT(expert_replica_routing_table, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OUTPUT(expert_idx, ge::TensorType::ALL())
    .OUTPUT(out, ge::TensorType::ALL())
    .REQUIRED_ATTR(k, Int)
    .ATTR(k_group, Int, 1)
    .ATTR(group_count, Int, 1)
    .ATTR(group_select_mode, Int, 0)
    .ATTR(renorm, Int, 0)
    .ATTR(norm_type, Int, 0)
    .ATTR(out_flag, Bool, false)
    .ATTR(routed_scaling_factor, Float, 1)
    .ATTR(eps, Float, 9.99999968e-21)
    .ATTR(image_sentinel_lo, Int, 129257)
    .ATTR(image_sentinel_count, Int, 5)
    .OP_END_FACTORY_REG(MoeGatingTopKHash);

}

#endif
