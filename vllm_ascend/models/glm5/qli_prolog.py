# SPDX-License-Identifier: Apache-2.0
"""Project into rank-local MX buffers before the standard PCP gather and cache write."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.models.glm5 import tensor_signature

MAX_ROWS = 4096


def _fallback(reason):
    logger.info_once("GLM53 QLIProlog fallback: %s", reason, scope="process")
    return None


def _nd(t):
    if t.device.type != "npu" or torch_npu.get_npu_format(t) == 2:
        return t
    if t.dtype == torch.float8_e4m3fn:
        return torch_npu.npu_format_cast(t, 2, customize_dtype=t.dtype)
    return torch_npu.npu_format_cast(t, 2)


def _pack_q(weight):
    # Ascend stores [K,N] (possibly ACL_FORMAT_FRACTAL_NZ). QLIProlog expects a
    # contiguous ND tensor with explicit [N/32,K/16,16,32] tile axes.
    return (
        _nd(weight)
        .view(torch.uint8)
        .reshape(128, 16, 128, 32)
        .permute(2, 0, 1, 3)
        .contiguous()
        .view(torch.float8_e4m3fn)
    )


def _rope_hadamard(had):
    # Native non-NeoX Triton stores [lo0,hi0,lo1,hi1,...]. QLIProlog produces
    # [lo0,...,lo31,hi0,...,hi31]. Fold the inverse permutation into H.
    return torch.cat((had[:64:2], had[1:64:2], had[64:]), dim=0).contiguous()


def _weight_versions(layer):
    return tuple(
        (id(t), tensor_signature(t))
        for t in (
            layer.wq_b.weight,
            layer.wq_b.weight_scale,
            layer.wk_weights_proj.weight,
            layer.k_norm.weight,
            layer.k_norm.bias,
            layer.q_hadamard,
        )
    )


def prepare(layer):
    """Validate the source layout before converting it to the FlashInfer ABI."""
    try:
        from flashinfer.glm_v5 import qli_prolog
    except (ImportError, AttributeError, OSError):
        return _fallback("FlashInfer QLIProlog unavailable, using native projections")
    if not callable(qli_prolog):
        return _fallback("FlashInfer QLIProlog is not callable")

    wk, wq, ln = layer.wk_weights_proj, layer.wq_b, layer.k_norm
    scale = getattr(wq, "weight_scale", None)
    if (
        wk is None
        or scale is None
        or getattr(ln, "bias", None) is None
        or getattr(wk, "bias", None) is not None
        or getattr(wq, "bias", None) is not None
        or wk.weight.shape not in ((160, 6144), (6144, 160))
        or wk.weight.dtype != torch.bfloat16
        or wq.weight.shape != (2048, 4096)
        or wq.weight.dtype != torch.float8_e4m3fn
        or scale.shape != (32, 4096, 2)
        or scale.dtype not in (torch.float8_e8m0fnu, torch.uint8)
    ):
        return _fallback("unsupported GLM-5.3 projection or LayerNorm weights")

    wk_weight = _nd(wk.weight.detach())
    if wk_weight.shape == (160, 6144):
        wk_weight = wk_weight.t()
    return Adapter(
        qli_prolog,
        _weight_versions(layer),
        wk_weight.contiguous(),
        _pack_q(wq.weight.detach()),
        scale.detach().contiguous().view(torch.uint8),
        ln.weight.detach().float().contiguous(),
        ln.bias.detach().float().contiguous(),
        float(ln.eps),
        _rope_hadamard(layer.q_hadamard),
        torch.arange(MAX_ROWS, device=wq.weight.device, dtype=torch.int32),
    )


@dataclass
class Adapter:
    op: Callable
    sources: tuple
    wk: torch.Tensor
    wq: torch.Tensor
    swq: torch.Tensor
    gamma: torch.Tensor
    beta: torch.Tensor
    eps: float
    hadamard: torch.Tensor
    slots: torch.Tensor

    def run(self, layer, hidden, q_c, k_hidden, metadata):
        t = hidden.shape[0]
        if (
            hidden is not k_hidden
            or not isinstance(q_c, tuple)
            or not 1 <= metadata.num_actual_tokens <= t <= MAX_ROWS
            or metadata.kv_gather_block_ids is not None
            or self.sources != _weight_versions(layer)
        ):
            return _fallback("split projection, unsupported rows or changed weights")
        q, sq = q_c
        sin, cos = metadata.sin, metadata.cos
        # Native projections can supply non-MX inputs. Reject those before
        # viewing scale bytes or reshaping the native RoPE and scale layouts.
        if (
            q.dtype != torch.float8_e4m3fn
            or sq.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or sq.shape not in ((t, 64), (t, 32, 2), (t * 32, 2))
            or any(x is None or x.shape[0] != t or x.numel() != t * 64 for x in (sin, cos))
        ):
            return _fallback("unsupported MX query or RoPE layout")
        # Never pass global paged slots to a rank-local scratch tensor. All
        # padded rows still participate in the original PCP collectives.
        key = torch.empty((t, 128), device=hidden.device, dtype=torch.uint8)
        sk = torch.empty((t, 4), device=hidden.device, dtype=torch.uint8)
        query, sq, weights = self.op(
            hidden.contiguous(),
            q.contiguous(),
            sq.view(torch.uint8).reshape(t, 64).contiguous(),
            self.wk,
            self.wq,
            self.swq,
            self.gamma,
            self.beta,
            sin.reshape(t, 64).contiguous(),
            cos.reshape(t, 64).contiguous(),
            self.hadamard,
            self.slots[:t],
            key,
            sk,
            ln_eps=self.eps,
            backend="catlass_dsl",
        )
        return query, sq, key.view(torch.float8_e4m3fn), sk.view(torch.float8_e8m0fnu), weights
