# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Optional load-time MX FP8 quantization for a bare-BF16 dspark draft fc.

The MiniMax-M3.1-Flash dspark checkpoint ships every layer projection in
MXFP8 (F8_E4M3 weights + per-32-value U8 E8M0 scales) but keeps the
context-states projection ``fc`` bare BF16. Its input is produced by MXFP8
projections and its output is immediately consumed by MXFP8 projections,
so the BF16 fc doubles the cost of the largest single GEMM in the draft
path without buying end-to-end precision.

When ``VLLM_ASCEND_DFLASH_FC_MXFP8=1`` (Ascend 950DT), this module
converts the already-loaded BF16 fc weight to the same MXFP8 layout its
neighbors use and swaps the forward to the Ascend dynamic-MXFP8 matmul
(``npu_dynamic_mx_quant`` + ``npu_quant_matmul``), i.e. the same operator
family the static MXFP8 checkpoint path already runs.

Safety: the checkpoint is never modified. The conversion is guarded by a
load-time round-trip self-check (cosine >= 0.999, relative error <= 5%);
any failure -- including hardware without the MX units -- keeps the
original BF16 forward permanently, with the reason logged once.

Measured on PD-disaggregated 8x950DT, 31k-ctx prefill (vllm-ascend
f993f7fca + CANN 9.3): fc GEMM 4.1-4.8 ms -> 2.1-2.4 ms
(-49%, ~370 -> ~854 TFLOPS); spec-decode accept rate unchanged
(34.40% -> 34.74%); long-context needle retrieval 3/3; end-to-end
prompt throughput +0.23% (fc is ~1.2% of the step).
"""

from types import MethodType
from typing import Optional

import torch

_ROUNDTRIP_COS_GATE = 0.999
_ROUNDTRIP_REL_MAX = 0.05


def compute_mxfp8_quant(w: torch.Tensor):
    """BF16 ``[N, K]`` -> ``(E4M3 [N, K], E8M0 exponents [N, K//32])``.

    Pure torch, no NPU dependency (unit-testable on CPU). The E8M0 group
    scale is ``2^ceil(log2(amax/448))`` so ``amax/scale`` lands in
    ``(224, 446]``: values never saturate the E4M3 range. This matches
    ``npu_dynamic_mx_quant(scale_alg=CEIL)`` used for the activations.
    """
    N, K = w.shape
    if K % 32 != 0:
        raise ValueError(f"K={K} is not a multiple of the 32-value MX group")
    grp = w.float().view(N, K // 32, 32)
    amax = grp.abs().amax(dim=-1)
    e = torch.ceil(torch.log2((amax / 448.0).clamp(min=1e-30))).clamp(-127, 127)
    scale = torch.exp2(e)
    q = (grp / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    return q.to(torch.float8_e4m3fn).view(N, K), e


def roundtrip_metrics(w: torch.Tensor, w8: torch.Tensor, e: torch.Tensor):
    """Dequantize and measure (cosine, relative error) against ``w``."""
    grp = w.float().view(w.shape[0], -1, 32)
    wdq = w8.float().view(w.shape[0], -1, 32) * torch.exp2(e).unsqueeze(-1)
    cos = ((wdq * grp).sum() / (wdq.norm() * grp.norm() + 1e-30)).item()
    rel = ((wdq - grp).norm() / (grp.norm() + 1e-30)).item()
    return cos, rel


def _pack_fc_mxfp8(fc) -> tuple[Optional[tuple], float, float]:
    """Quantize the local fc shard and lay it out for npu_quant_matmul.

    Returns ``((w_nz, scales), cos, rel)`` with the packed tensors, or
    ``(None, cos, rel)`` when the round-trip self-check fails. The E8M0
    exponents are packed as uint8 (value = 2**(byte-127)) with the two
    32-value groups of each 64-value block paired along the last dim,
    transposed to ``(K//64, N, 2)`` -- the block layout
    ``npu_quant_matmul(group_sizes=[1, 1, 32])`` consumes on the weight
    side of the static MXFP8 path.
    """
    from vllm_ascend.quantization.nz import mxfp8_nz
    from vllm_ascend.utils import maybe_trans_nz

    w = fc.weight.data
    w8, e = compute_mxfp8_quant(w)
    cos, rel = roundtrip_metrics(w, w8, e)
    if cos < _ROUNDTRIP_COS_GATE or rel > _ROUNDTRIP_REL_MAX:
        return None, cos, rel

    w_nz = maybe_trans_nz(w8.t().contiguous(), **mxfp8_nz().cast_kwargs())
    N, K = w.shape
    sc = (e + 127).to(torch.uint8).view(N, K // 64, 2).transpose(0, 1).contiguous()
    return (w_nz, sc), cos, rel


def _quantized_fc_forward(self, x: torch.Tensor) -> torch.Tensor:
    import torch_npu
    from vllm.distributed import tensor_model_parallel_all_gather

    from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg

    x_q, x_s = torch_npu.npu_dynamic_mx_quant(
        x, dst_type=torch.float8_e4m3fn,
        scale_alg=get_dynamic_mx_quant_scale_alg(getattr(self, "_mxfp8_cfg", None)),
    )
    y = torch_npu.npu_quant_matmul(
        x_q, self._mxfp8_w, self._mxfp8_s,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=x_s, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        bias=None, output_dtype=x.dtype, group_sizes=[1, 1, 32],
    )
    if y.shape[-1] != self._mxfp8_out_width:
        # The bare-BF16 dspark fc is a ColumnParallelLinear with
        # gather_output=True: restore the full width the caller expects.
        y = tensor_model_parallel_all_gather(y.contiguous(), dim=-1)
        if y.shape[-1] != self._mxfp8_out_width:
            raise RuntimeError(
                f"fc MXFP8 output width {y.shape[-1]} != {self._mxfp8_out_width}")
    return y


def maybe_enable_fc_mx_fp8(model, vllm_config) -> bool:
    """Swap a bare-BF16 dspark draft fc to MX FP8 when opted in.

    Call from the draft model's ``post_process`` hook after weight loading.
    No-op (returns False) unless ``VLLM_ASCEND_DFLASH_FC_MXFP8=1``, the fc
    itself is still a bare floating-point linear, and the weight conversion
    self-check passes. Note the target case: the MiniMax dspark checkpoint
    quantizes every layer projection (the draft *model* carries a
    quant_config) yet leaves fc BF16, so eligibility is decided by fc's own
    payload, never by the model-level config. On any failure the original
    BF16 forward is kept and the reason is logged once.
    """
    from vllm.logger import init_logger

    from vllm_ascend import envs

    logger = init_logger(__name__)
    if not envs.VLLM_ASCEND_DFLASH_FC_MXFP8:
        return False
    draft = getattr(model, "model", None)
    fc = getattr(draft, "fc", None)
    if fc is None or getattr(fc, "weight", None) is None:
        return False
    if getattr(fc, "_mxfp8_w", None) is not None:
        return True  # Already converted; post_process may run more than once.
    if fc.weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        logger.info("dspark fc left as loaded: checkpoint already quantizes it")
        return False
    if getattr(fc, "weight_scale", None) is not None:
        logger.info("dspark fc left as loaded: fc carries quantization scales")
        return False
    try:
        packed, cos, rel = _pack_fc_mxfp8(fc)
        if packed is None:
            logger.warning(
                "dspark fc MXFP8 self-check failed (cos=%.5f rel=%.4f); keeping BF16",
                cos, rel)
            return False
        fc._mxfp8_w, fc._mxfp8_s = packed
        fc._mxfp8_cfg = vllm_config
        out_width = getattr(fc, "output_size", None)
        if not out_width:
            from vllm.distributed import get_tensor_model_parallel_world_size
            out_width = fc.weight.shape[0] * get_tensor_model_parallel_world_size()
        fc._mxfp8_out_width = out_width
        fc.forward = MethodType(_quantized_fc_forward, fc)
        logger.info(
            "dspark fc MXFP8 active (w=%s scales=%s, round-trip cos=%.5f rel=%.4f)",
            tuple(fc._mxfp8_w.shape), tuple(fc._mxfp8_s.shape), cos, rel)
        return True
    except Exception:
        logger.warning("dspark fc MXFP8 unavailable; keeping BF16", exc_info=True)
        return False
