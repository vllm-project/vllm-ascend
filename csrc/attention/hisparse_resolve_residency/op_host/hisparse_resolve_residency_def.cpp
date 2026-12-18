// SPDX-License-Identifier: Apache-2.0
#include "resolver_def.h"

namespace ops {
class HisparseResolveResidency : public ResolverOp {
public:
    explicit HisparseResolveResidency(const char* name) : ResolverOp(name, /*enableArch22=*/true) {}
};
OP_ADD(HisparseResolveResidency);
}  // namespace ops
