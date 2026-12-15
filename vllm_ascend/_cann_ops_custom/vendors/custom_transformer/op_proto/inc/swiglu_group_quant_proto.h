#ifndef SWIGLU_GROUP_QUANT_PROTO_H_
#define SWIGLU_GROUP_QUANT_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(SwigluGroupQuant)
    .INPUT(x, ge::TensorType::ALL())
    .OPTIONAL_INPUT(topk_weight, ge::TensorType::ALL())
    .OPTIONAL_INPUT(group_index, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OUTPUT(scale, ge::TensorType::ALL())
    .OUTPUT(y_origin, ge::TensorType::ALL())
    .ATTR(dst_type, Int, 36)
    .ATTR(quant_mode, Int, 1)
    .ATTR(group_size, Int, 128)
    .ATTR(round_scale, Bool, true)
    .ATTR(ue8m0_scale, Bool, true)
    .ATTR(output_origin, Bool, false)
    .ATTR(group_list_type, Int, 0)
    .ATTR(clamp_value, Float, 0)
    .OP_END_FACTORY_REG(SwigluGroupQuant);

}

#endif
