# SPDX-License-Identifier: Apache-2.0
"""Serial MLA prolog for SFA's packed, two-dimensional token input."""

import torch
import torch_npu


def serial_mla_prolog(
    token_x,
    down_weight,
    weight_uq_qr,
    weight_uk,
    gamma_q,
    gamma_kv,
    kv_cache,
    kr_cache,
    slots,
    sin,
    cos,
    eps_q,
    eps_kv,
    down_scale,
    input_scale,
    up_scale,
    clip_alpha,
    return_norm,
):
    """Project Q and update dense PA_BSND cache slots in place on the current stream."""
    quant = down_scale is not None
    kv_mode = 3 if kv_cache.dtype == torch.int8 else 0
    if quant:
        down = torch_npu.npu_quant_matmul(
            token_x, down_weight, down_scale, pertoken_scale=input_scale.reshape(-1), output_dtype=torch.bfloat16
        )
    else:
        down = torch.matmul(token_x, down_weight)

    norm, q8, scale = torch.ops._C_ascend.serial_mla_norm(
        down,
        gamma_q,
        gamma_kv,
        sin,
        cos,
        slots,
        clip_alpha,
        kv_cache,
        kr_cache,
        2 if quant else 0,
        kv_mode,
        eps_q,
        eps_kv,
    )
    if quant:
        up = torch_npu.npu_quant_matmul(
            q8, weight_uq_qr, up_scale.reshape(-1), pertoken_scale=scale, output_dtype=torch.bfloat16
        )
    else:
        up = torch.matmul(norm, weight_uq_qr)
    heads, head_dim, _ = weight_uk.shape
    qc, qr = torch.ops._C_ascend.serial_mla_split(up, sin, cos, heads, head_dim)
    query = torch_npu.npu_transpose_batchmatmul(qc, weight_uk, perm_y=[1, 0, 2])
    query_norm = (q8 if quant else norm) if return_norm else None
    return query, qr, None, query_norm, scale.view(-1, 1) if quant and return_norm else None
