#ifndef QSA_UNION_INPUTS_PROTO_H_
#define QSA_UNION_INPUTS_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(QsaUnionInputs)
    .INPUT(compact_indices, ge::TensorType::ALL())
    .INPUT(visible_lengths, ge::TensorType::ALL())
    .INPUT(group_row_map, ge::TensorType::ALL())
    .OUTPUT(union_idx, ge::TensorType::ALL())
    .OUTPUT(union_count, ge::TensorType::ALL())
    .OUTPUT(exact_mask, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(QsaUnionInputs);

}

#endif
