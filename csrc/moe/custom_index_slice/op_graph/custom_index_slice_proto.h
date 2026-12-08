#pragma once
#include "graph/operator_reg.h"
namespace ge {
REG_OP(CustomIndexSlice)
    .INPUT(x, TensorType({DT_INT64}))
    .OUTPUT(z, TensorType({DT_INT64}))
    .REQUIRED_ATTR(rows, Int)
    .REQUIRED_ATTR(columns, Int)
    .REQUIRED_ATTR(row_stride, Int)
    .REQUIRED_ATTR(offset, Int)
    .OP_END_FACTORY_REG(CustomIndexSlice)
}
