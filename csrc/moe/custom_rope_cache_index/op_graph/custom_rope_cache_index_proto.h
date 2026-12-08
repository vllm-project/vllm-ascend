#pragma once
#include "graph/operator_reg.h"
namespace ge {
REG_OP(CustomRopeCacheIndex)
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(positions, TensorType({DT_INT64}))
    .OUTPUT(z, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OP_END_FACTORY_REG(CustomRopeCacheIndex)
}
