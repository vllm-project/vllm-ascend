# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend C gated RMSNorm epilogue fragments for the A3 mixed-core Verify kernel."""

NORM_BUFFERS = [
    ("norm_z", "bfloat16_t", 4 * 256),
    ("norm_weight_bf", "bfloat16_t", 128),
    ("norm_weight_fp", "float", 128),
    ("norm_x", "float", 4 * 256),
    ("norm_gate", "float", 4 * 256),
    ("norm_exp", "float", 4 * 256),
    ("norm_square", "float", 4 * 256),
    ("norm_reductions", "float", 64),
    ("norm_rstd_offsets", "uint32_t", 8),
    ("norm_rstd_values", "float", 8),
    ("norm_rstd_blocks", "float", 64),
    ("reduce_tmp", "float", 128),
]

NORM_INIT = r"""
for (int i=0; i<8; ++i) {
    norm_rstd_offsets.SetValue(i, uint32_t(i*32));
}
SYNC(S_V);
"""

NORM_BINDINGS = r"""
GlobalTensor<bfloat16_t> norm_z_gm, norm_weight_gm;
norm_z_gm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_z_raw_handle);
norm_weight_gm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_w_raw_handle);
G2U(norm_weight_bf,norm_weight_gm[0],1,128,128,bfloat16_t);
SYNC(MTE2_V);
Cast(norm_weight_fp,norm_weight_bf,RoundMode::CAST_NONE,128);
"""

NORM_FP32_BINDINGS = r"""
GlobalTensor<bfloat16_t> norm_z_gm;
GlobalTensor<float> norm_weight_gm;
norm_z_gm.SetGlobalBuffer((__gm__ bfloat16_t*)norm_z_raw_handle);
norm_weight_gm.SetGlobalBuffer((__gm__ float*)norm_w_raw_handle);
G2U(norm_weight_fp,norm_weight_gm[0],1,128,128,float);
SYNC(MTE2_V);
"""

# Start from the same rounded BF16 attention result as the separate RMSNorm.
NORM_APPLY = r"""
G2U(norm_z,norm_z_gm[begin*3072+head*128],count,width,3072,bfloat16_t);
SYNC(MTE2_V);
const int norm_elements=count*width;
Cast(norm_x,outputs,RoundMode::CAST_NONE,norm_elements);
Cast(norm_gate,norm_z,RoundMode::CAST_NONE,norm_elements); BV();
Mul(norm_square,norm_x,norm_x,norm_elements);
Muls(norm_exp,norm_gate,-1.0f,norm_elements); BV();
Exp(norm_exp,norm_exp,norm_elements); BV();
Adds(norm_exp,norm_exp,1.0f,norm_elements); BV();
Div(norm_gate,norm_gate,norm_exp,norm_elements); BV();
const int norm_rows=count*owned;
Duplicate(norm_reductions,0.0f,64); BV();
for (int i=0; i<norm_rows; ++i) {
    ReduceSum(norm_reductions[i*8],norm_square[i*128],reduce_tmp,128); BV();
}
Muls(norm_reductions,norm_reductions,1.0f/128.0f,64); BV();
Adds(norm_reductions,norm_reductions,@NORM_EPS@,64); BV();
Rsqrt(norm_reductions,norm_reductions,64); BV();
Gather(norm_rstd_values,norm_reductions,norm_rstd_offsets,uint32_t(0),8); BV();
Brcb(norm_rstd_blocks,norm_rstd_values,1,{1,8}); BV();
for (int i=0; i<norm_rows; ++i) {
    const int row=i*128;
    // One FP32 data block of identical rstd values broadcasts across both repeats.
    Mul(norm_exp[row],norm_x[row],norm_rstd_blocks[i*8],64,2,{1,1,0,8,8,0}); BV();
    Mul(norm_x[row],norm_exp[row],norm_weight_fp,128); BV();
}
Mul(norm_x,norm_x,norm_gate,norm_elements); BV();
Cast(outputs,norm_x,RoundMode::CAST_RINT,norm_elements); BV();
"""


def norm_apply(activation: str) -> str:
    if activation not in ("silu", "swish", "sigmoid"):
        raise ValueError(f"Unsupported gated RMSNorm activation: {activation}")
    source = NORM_APPLY
    if activation == "sigmoid":
        division = "Div(norm_gate,norm_gate,norm_exp,norm_elements); BV();"
        source = source.replace(division, "Duplicate(norm_gate,1.0f,norm_elements); BV();\n" + division)
    return source
