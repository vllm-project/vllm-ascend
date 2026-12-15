#ifndef KV_COMPRESS_EPILOG_V2_PROTO_H_
#define KV_COMPRESS_EPILOG_V2_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(KvCompressEpilogV2)
    .INPUT(cache, ge::TensorType::ALL())
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(slot_mapping, ge::TensorType::ALL())
    .OUTPUT(cache, ge::TensorType::ALL())
    .ATTR(quant_group_size, Int, 32)
    .ATTR(quant_mode, Int, 2)
    .ATTR(round_scale, Bool, true)
    .ATTR(x_scale, Float, 1)
    .ATTR(block_stride, Int, 0)
    .OP_END_FACTORY_REG(KvCompressEpilogV2);

}

#endif
