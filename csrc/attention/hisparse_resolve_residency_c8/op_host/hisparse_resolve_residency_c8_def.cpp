// SPDX-License-Identifier: Apache-2.0
#include "../../hisparse_resolve_residency/op_host/resolver_def.h"

namespace ops {
class HisparseResolveResidencyC8 : public ResolverOp {
public:
    explicit HisparseResolveResidencyC8(const char* name) : ResolverOp(name, /*enableArch22=*/false) {}
};
OP_ADD(HisparseResolveResidencyC8);
}  // namespace ops
