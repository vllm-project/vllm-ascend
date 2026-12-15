#ifndef SITU_MX_QUANT_PROTO_H_
#define SITU_MX_QUANT_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(SituMxQuant)
    .INPUT(x, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OUTPUT(mxscale, ge::TensorType::ALL())
    .ATTR(beta, Float, 1)
    .ATTR(linear_beta, Float, 0)
    .ATTR(activate_left, Bool, false)
    .ATTR(axis, Int, -1)
    .ATTR(dst_type, Int, 36)
    .OP_END_FACTORY_REG(SituMxQuant);

}

#endif
