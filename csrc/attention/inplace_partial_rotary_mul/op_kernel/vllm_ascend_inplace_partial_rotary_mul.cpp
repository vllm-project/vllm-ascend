// SPDX-License-Identifier: Apache-2.0

// Keep the legacy kernel implementation and generate the custom GE type's
// distinct binary and entry point, as required by the AscendC compile script.
#define inplace_partial_rotary_mul vllm_ascend_inplace_partial_rotary_mul
#include "inplace_partial_rotary_mul.cpp"
#undef inplace_partial_rotary_mul
