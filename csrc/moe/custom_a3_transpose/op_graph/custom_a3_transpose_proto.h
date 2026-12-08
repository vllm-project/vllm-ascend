#pragma once
#include "graph/operator_reg.h"
namespace ge {
REG_OP(CustomA3Transpose)
    .INPUT(x,TensorType({DT_FLOAT,DT_INT32,DT_INT64}))

    .OUTPUT(z,TensorType({DT_FLOAT,DT_INT32,DT_INT64}))

    .OP_END_FACTORY_REG(CustomA3Transpose)
}
