// SPDX-License-Identifier: Apache-2.0
// Generated with Ascriptor 8222cd12 for Huginn-0125 on dav-c220.

#include <type_traits>
#include "huginn_rms_vec.h"
#include "huginn_rms_pair_vec.h"
#include "huginn_qk_rope_vec.h"
#include "huginn_swiglu_vec.h"

extern "C" __global__ __aicore__ void huginn_rms_direct(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight, GM_ADDR out, int32_t rows, int32_t add_residual)
{
    huginn_rms_vec(x, residual, weight, out, rows, add_residual, nullptr);
}

extern "C" __global__ __aicore__ void huginn_rms_pair_direct(
    GM_ADDR x, GM_ADDR residual, GM_ADDR first_weight, GM_ADDR second_weight,
    GM_ADDR intermediate, GM_ADDR out)
{
    huginn_rms_pair_vec(x, residual, first_weight, second_weight, intermediate, out, nullptr);
}

extern "C" __global__ __aicore__ void huginn_qk_rope_direct(
    GM_ADDR qkv, GM_ADDR bias, GM_ADDR cos, GM_ADDR sin, GM_ADDR swap,
    GM_ADDR q, GM_ADDR k, int32_t rows)
{
    huginn_qk_rope_vec(qkv, bias, cos, sin, swap, q, k, rows, nullptr);
}
extern "C" __global__ __aicore__ void huginn_swiglu_direct(GM_ADDR gate_up, GM_ADDR out)
{
    huginn_swiglu_vec(gate_up, out, nullptr);
}
