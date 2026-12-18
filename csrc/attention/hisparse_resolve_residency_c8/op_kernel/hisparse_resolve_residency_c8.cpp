// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
// Compile the same resolver with plan emission. The separate symbol lets
// the adapter detect missing OPP support before mutating residency.
#define HISPARSE_RESOLVER_ENTRY hisparse_resolve_residency_c8
#define HISPARSE_EMIT_PLAN true
#if __has_include("../../hisparse_resolve_residency/op_kernel/resolver_launch.h")
#include "../../hisparse_resolve_residency/op_kernel/resolver_launch.h"
#else
#include "../hisparse_resolve_residency/resolver_launch.h"
#endif
