#ifndef HISPARSE_RESOLVE_RESIDENCY_PROTO_H_
#define HISPARSE_RESOLVE_RESIDENCY_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(HisparseResolveResidency)
    .OPTIONAL_INPUT(logical, ge::TensorType::ALL())
    .OPTIONAL_INPUT(hot_table, ge::TensorType::ALL())
    .OPTIONAL_INPUT(requests, ge::TensorType::ALL())
    .OPTIONAL_INPUT(states, ge::TensorType::ALL())
    .OPTIONAL_INPUT(source, ge::TensorType::ALL())
    .OPTIONAL_INPUT(resident, ge::TensorType::ALL())
    .OPTIONAL_INPUT(valid_rows, ge::TensorType::ALL())
    .OUTPUT(tags, ge::TensorType::ALL())
    .OUTPUT(lru, ge::TensorType::ALL())
    .OUTPUT(physical, ge::TensorType::ALL())
    .OUTPUT(resolved, ge::TensorType::ALL())
    .OUTPUT(errors, ge::TensorType::ALL())
    .OUTPUT(attention, ge::TensorType::ALL())
    .OUTPUT(counts, ge::TensorType::ALL())
    .OUTPUT(swap_host, ge::TensorType::ALL())
    .OUTPUT(swap_device, ge::TensorType::ALL())
    .OUTPUT(swap_counts, ge::TensorType::ALL())
    .OUTPUT(miss_mask, ge::TensorType::ALL())
    .OUTPUT(stats, ge::TensorType::ALL())
    .REQUIRED_ATTR(hostRows, Int)
    .REQUIRED_ATTR(hotBlockSize, Int)
    .REQUIRED_ATTR(sourceBlockSize, Int)
    .REQUIRED_ATTR(residentBlockSize, Int)
    .REQUIRED_ATTR(residentNullBlock, Int)
    .REQUIRED_ATTR(attentionBlockStride, Int)
    .REQUIRED_ATTR(maxUnionRows, Int)
    .REQUIRED_ATTR(attentionCapacity, Int)
    .REQUIRED_ATTR(logicalStride, Int)
    .REQUIRED_ATTR(sourceStride, Int)
    .REQUIRED_ATTR(residentStride, Int)
    .REQUIRED_ATTR(hotTableStride, Int)
    .REQUIRED_ATTR(attentionStride, Int)
    .REQUIRED_ATTR(countsStride, Int)
    .REQUIRED_ATTR(byteMissMask, Int)
    .OP_END_FACTORY_REG(HisparseResolveResidency);

}

#endif
