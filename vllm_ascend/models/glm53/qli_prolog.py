# SPDX-License-Identifier: Apache-2.0
"""Project into rank-local MX buffers before the standard PCP gather and cache write."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch_npu
from vllm.logger import logger

_MAX_ROWS = 4096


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


def _signature(layer):
    return tuple(
        (t.data_ptr(), t.device, t.dtype, t.shape, t.stride(), None if torch.is_inference(t) else t._version)
        for t in (
            layer.wq_b.weight,
            layer.wq_b.weight_scale,
            layer.wk_weights_proj.weight,
            layer.k_norm.weight,
            layer.k_norm.bias,
            layer.q_hadamard,
        )
    )


def prepare(layer, vc):
    mc, pc = vc.model_config, vc.parallel_config
    if (
        mc.dtype != torch.bfloat16
        or getattr(mc, "enable_sleep_mode", False)
        or vc.lora_config is not None
        or pc.decode_context_parallel_size != 1
        or layer._sharded_dcp
        or layer.is_rope_neox_style
        or not layer.enable_sparse_li_c8
        or layer.enable_sparse_li_c4
        or layer.c8_k_cache_dtype != torch.float8_e4m3fn
        or layer.c8_k_scale_cache_dtype != torch.float8_e8m0fnu
        or (layer.n_head, layer.head_dim, layer.qk_rope_head_dim, layer.q_lora_rank, layer.topk_tokens)
        != (32, 128, 64, 2048, 2048)
    ):
        return _fallback("requires compatible GLM-5.3 non-DCP FP8 indexer")
    wk, wq, ln = layer.wk_weights_proj, layer.wq_b, layer.k_norm
    scale = getattr(wq, "weight_scale", None)
    eps = getattr(ln, "eps", None)
    if (
        wk is None
        or wq is None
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
        or ln.weight.shape != (128,)
        or ln.bias.shape != (128,)
        or not isinstance(eps, (float, int))
        or not math.isfinite(eps)
        or eps <= 0
        or layer.q_hadamard.shape != (128, 128)
        or layer.q_hadamard.dtype != torch.bfloat16
    ):
        return _fallback("projection, LayerNorm or MX scale layout")
    from flashinfer.glm_v5 import qli_prolog

    return _prepare(layer, qli_prolog)


def _prepare(layer, op):
    dev = layer.wq_b.weight.device
    wk = _nd(layer.wk_weights_proj.weight.detach())
    if wk.shape == (160, 6144):
        wk = wk.t()
    ln = layer.k_norm
    return Adapter(
        op,
        _signature(layer),
        wk.contiguous(),
        _pack_q(layer.wq_b.weight.detach()),
        layer.wq_b.weight_scale.detach().contiguous().view(torch.uint8),
        ln.weight.detach().float().contiguous(),
        ln.bias.detach().float().contiguous(),
        float(ln.eps),
        _rope_hadamard(layer.q_hadamard),
        torch.arange(_MAX_ROWS, device=dev, dtype=torch.int32),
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
            or len(q_c) != 2
            or not 1 <= metadata.num_actual_tokens <= t <= _MAX_ROWS
            or metadata.kv_gather_block_ids is not None
            or hidden.shape != (t, 6144)
            or hidden.dtype != torch.bfloat16
            or hidden.device != self.wq.device
            or self.sources != _signature(layer)
        ):
            return _fallback("unsupported rows, activation, graph or changed weights")
        q, sq = q_c
        sin, cos = metadata.sin, metadata.cos
        if (
            q.shape != (t, 2048)
            or q.dtype != torch.float8_e4m3fn
            or sq.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or sq.shape not in ((t, 64), (t, 32, 2), (t * 32, 2))
            or any(x is None or x.dtype != torch.bfloat16 or x.shape[0] != t or x.numel() != t * 64 for x in (sin, cos))
            or any(x.device != hidden.device for x in (q, sq, sin, cos))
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
        if (
            query.shape != (t, 32, 128)
            or query.dtype != torch.float8_e4m3fn
            or sq.shape != (t, 32, 2, 2)
            or sq.dtype != torch.float8_e8m0fnu
            or weights.shape != (t, 32)
            or weights.dtype != torch.float32
        ):
            raise RuntimeError("Unexpected FlashInfer QLIProlog outputs")
        return query, sq, key.view(torch.float8_e4m3fn), sk.view(torch.float8_e8m0fnu), weights
