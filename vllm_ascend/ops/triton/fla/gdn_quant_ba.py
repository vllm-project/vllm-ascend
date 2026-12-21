# SPDX-License-Identifier: Apache-2.0
"""Joint BF16 BA projection and per-token INT8 input preparation for GDN."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["T"])
def _gdn_quant_ba_kernel(
    X, W, Q, S, B, T, SW0: tl.constexpr, SW1: tl.constexpr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr
):
    rows = tl.program_id(0) * M + tl.arange(0, M)
    heads = tl.arange(0, N)
    # One mixed launch. The Cube and Vector paths still load X separately.
    # Keep the Cube reduction order and bound Vector scratch use on A3.
    ba = tl.full((M, N), 0.0, tl.float32)
    for i in range(K // 512):
        c = i * 512 + tl.arange(0, 512)
        x = tl.load(X + rows[:, None] * K + c[None, :], rows[:, None] < T, other=0.0)
        w = tl.load(W + heads[:, None] * SW0 + c[None, :] * SW1)
        ba = tl.dot(x, tl.trans(w), ba)
    tl.store(B + rows[:, None] * N + heads[None, :], ba.to(tl.bfloat16), rows[:, None] < T)
    for j in range(M // 2):
        r = tl.program_id(0) * M + 2 * j
        off = r * K + tl.arange(0, 2 * K)
        xf = tl.load(X + off, off < T * K, other=0.0).to(tl.float32)
        xp = tl.reshape(xf, (2, 64, 64))
        peak = tl.max(tl.max(tl.abs(xp), axis=2), axis=1)
        # npu_dynamic_quant scales by a rounded reciprocal but quantizes
        # with a separate vector division. Reusing 1 / scale changes ties.
        scale = peak * (1.0 / 127.0)
        norm = xp * (127.0 / tl.where(peak == 0.0, 1.0, peak))[:, None, None]
        q = tl.extra.cann.libdevice.nearbyint(norm).to(tl.int8)
        tl.store(Q + off, tl.reshape(q, (2 * K,)), off < T * K)
        rs = r + tl.arange(0, 2)
        tl.store(S + rs, scale, rs < T)


def gdn_quant_ba(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return INT8 activations, FP32 per-token scales and BF16 BA."""
    block = 16
    assert x.ndim == 2 and x.shape[1] == 4096 and weight.shape == (16, 4096)
    assert x.is_contiguous() and weight.is_contiguous() and x.device == weight.device
    assert x.dtype == weight.dtype == torch.bfloat16
    t, k = x.shape
    n = weight.shape[0]
    q = torch.empty_like(x, dtype=torch.int8)
    s = x.new_empty(t, dtype=torch.float32)
    b = x.new_empty((t, n))
    if not t:
        return q, s, b
    _gdn_quant_ba_kernel[(triton.cdiv(t, block),)](x, weight, q, s, b, t, *weight.stride(), block, k, n)
    return q, s, b


def try_gdn_quant_ba(layer, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Only handle local, plain W8A8 dynamic QKVZ and unquantized BF16 BA."""
    # Native BA and the tiled dot can round differently on tail shapes
    # (observed at 4095 and 8191 rows). Restrict dispatch to the two
    # prefill sizes checked against every local BA layer on A3.
    if x.ndim != 2 or x.shape[0] not in (4096, 8192):
        return None

    from vllm_ascend.ops.linear import AscendMergedColumnParallelLinear, AscendUnquantizedLinearMethod
    from vllm_ascend.quantization.method_adapters import AscendLinearMethod
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
    from vllm_ascend.utils import is_internal_npu_format

    main, side = layer.in_proj_qkvz, layer.in_proj_ba
    if (
        x.shape[1] != 4096
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or type(main) is not AscendMergedColumnParallelLinear
        or type(side) is not AscendMergedColumnParallelLinear
        or main.bias is not None
        or side.bias is not None
        or type(main.quant_method) is not AscendLinearMethod
        or type(main.quant_method.quant_method) is not AscendW8A8DynamicLinearMethod
        or main.quant_method.quant_method.act_quant_type != torch.int8
        or type(side.quant_method) is not AscendUnquantizedLinearMethod
        or side.weight.shape != (16, 4096)
        or side.weight.dtype != x.dtype
        or not side.weight.is_contiguous()
        or side.weight.device != x.device
        or is_internal_npu_format(side.weight)
        or is_internal_npu_format(x)
        or side._forward_hooks
        or side._forward_pre_hooks
        or main._forward_hooks
        or main._forward_pre_hooks
    ):
        return None
    q, scales, ba = gdn_quant_ba(x, side.weight)
    prepared = PreparedLinearInput(q, scales, x.dtype)
    return main.quant_method.apply(main, prepared), ba
