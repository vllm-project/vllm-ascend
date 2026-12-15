#ifndef INDEXER_COMPRESS_EPILOG_V2_PROTO_H_
#define INDEXER_COMPRESS_EPILOG_V2_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(IndexerCompressEpilogV2)
    .INPUT(indexer_compress_cache, ge::TensorType::ALL())
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(slot_mapping, ge::TensorType::ALL())
    .OUTPUT(indexer_compress_cache, ge::TensorType::ALL())
    .ATTR(layout, Int, 2)
    .ATTR(block_stride, Int, 0)
    .OP_END_FACTORY_REG(IndexerCompressEpilogV2);

}

#endif
