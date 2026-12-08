#pragma once
#include "graph/operator_reg.h"
namespace ge {
REG_OP(CustomA3Clip)
    .INPUT(x,TensorType({DT_FLOAT,DT_INT32,DT_INT64}))

    .OUTPUT(z,TensorType({DT_FLOAT,DT_INT32,DT_INT64}))
    .REQUIRED_ATTR(lower,Float).REQUIRED_ATTR(upper,Float).REQUIRED_ATTR(lower_i,Int).REQUIRED_ATTR(upper_i,Int)
    .OP_END_FACTORY_REG(CustomA3Clip)
}
