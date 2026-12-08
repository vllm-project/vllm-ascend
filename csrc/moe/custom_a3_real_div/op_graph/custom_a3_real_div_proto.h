#pragma once
#include "graph/operator_reg.h"
namespace ge {
REG_OP(CustomA3RealDiv)
    .INPUT(x,TensorType({DT_FLOAT,DT_INT32,DT_INT64}))
    .INPUT(y,TensorType({DT_FLOAT}))
    .OUTPUT(z,TensorType({DT_FLOAT,DT_INT32,DT_INT64}))

    .OP_END_FACTORY_REG(CustomA3RealDiv)
}
