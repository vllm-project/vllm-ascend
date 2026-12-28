# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend Inkling2 DSpark draft (`mtp.safetensors`): an anchor plus mask block
run through a dense transformer over DFlare-mixed target-feature K/V, followed
by a recurrent (`rnn_hidden`) Markov head."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.ir.ops import rms_norm
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.inkling2.configs import Inkling2DSparkConfig
from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendMetadata,
)

from .dspark_ops import (
    add_softcap,
    block_decode_attention,
    markov_gate,
    mix_rmsnorm,
    qk_norm_rope_,
    rope_,
    scatter_kv_cache,
    silu_and_mul,
)


def _is_dense_contiguous_cache(cache: torch.Tensor) -> bool:
    """Return True only when `cache` has dense, unpadded contiguous strides.

    PyTorch reports `is_contiguous() == True` when a strided axis has size 1
    (e.g. a 1-block unified KV view or `num_kv_heads == 1` transposed BNSD view),
    so verify every dimension's stride matches the dense row-major product.
    """
    return (
        cache.ndim >= 1
        and cache.numel() > 0
        and cache.is_contiguous()
        and cache.stride() == tuple(math.prod(cache.shape[d + 1 :]) for d in range(cache.ndim))
    )


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        if residual is None:
            return rms_norm(x.float(), self.weight.float(), self.eps).to(x.dtype)
        # In place: residual += x; return norm(unrounded_sum) in x.dtype.
        summed = residual.float() + x.float()
        residual.copy_(summed.to(residual.dtype))
        return rms_norm(summed, self.weight.float(), self.eps).to(x.dtype)


class _AscendEmbedNorm(nn.Module):
    """Adapter exposing AscendInkling2Model's `common['embed_norm.weight']` as a callable norm."""

    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        super().__init__()
        self._weight = weight
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x.float(), self._weight.float(), self.eps).bfloat16()


def all_reduce_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, norm: _RMSNorm) -> torch.Tensor:
    """In place: `residual += all_reduce(x); return norm(residual)`."""
    return norm(tensor_model_parallel_all_reduce(x), residual)


class AscendInkling2DraftSelfAttention(nn.Module):
    """Bidirectional anchored-window block attention over context K/V and block K/V."""

    def __init__(self, config: Inkling2DSparkConfig, is_local: bool, prefix: str) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if (
            tp_size > config.num_key_value_heads
            or config.num_key_value_heads % tp_size != 0
            or config.num_attention_heads % tp_size != 0
        ):
            raise ValueError(
                f"Inkling2 DSpark requires tensor_parallel_size ({tp_size}) to divide both "
                f"num_attention_heads ({config.num_attention_heads}) and "
                f"num_key_value_heads ({config.num_key_value_heads})."
            )
        hidden, self.head_dim = config.hidden_size, config.head_dim
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = config.num_key_value_heads // tp_size
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.eps = config.rms_norm_eps
        self.block = config.query_block_size
        self.is_local = is_local
        self.qkv_proj = QKVParallelLinear(
            hidden,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=f"{prefix}.qkv_proj",
        )
        self.kv_proj_ctx = MergedColumnParallelLinear(
            hidden,
            [config.num_key_value_heads * self.head_dim] * 2,
            bias=False,
            prefix=f"{prefix}.kv_proj_ctx",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            hidden,
            bias=False,
            reduce_results=False,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = _RMSNorm(self.head_dim, self.eps)
        self.k_norm = _RMSNorm(self.head_dim, self.eps)
        self.k_norm_ctx = _RMSNorm(self.head_dim, self.eps)
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            per_layer_sliding_window=config.sliding_window_size if is_local else None,
            prefix=f"{prefix}.attn",
            attn_backend=AscendAttentionBackend,
        )
        # Keys a block sees: itself and, if local, the window before it.
        self.window = config.sliding_window_size + self.block if is_local else 0

    def _kv_cache_pair(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        kv_cache = getattr(self.attn, "kv_cache", None)
        if kv_cache is None:
            return None
        if isinstance(kv_cache, torch.Tensor):
            if kv_cache.numel() == 0:
                return None
            if kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
                return kv_cache[0], kv_cache[1]
            raise RuntimeError(
                "Inkling2 DSpark expected a 2-tensor K/V cache or 5D [2, ...] tensor, "
                f"got shape {tuple(kv_cache.shape)}."
            )
        if isinstance(kv_cache, (list, tuple)):
            if len(kv_cache) == 0:
                return None
            if len(kv_cache) >= 2 and isinstance(kv_cache[0], torch.Tensor) and isinstance(kv_cache[1], torch.Tensor):
                if kv_cache[0].numel() == 0 or kv_cache[1].numel() == 0:
                    return None
                return kv_cache[0], kv_cache[1]
        raise RuntimeError(f"Unsupported Inkling2 DSpark KV cache container: {type(kv_cache).__name__}.")

    def _metadata(self) -> AscendMetadata | None:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict) or self._kv_cache_pair() is None:
            return None
        return cast(AscendMetadata, attn_metadata.get(self.attn.layer_name))

    def _write_kv(self, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        kv_pair = self._kv_cache_pair()
        if kv_pair is None:
            return
        num_write = min(k.shape[0], v.shape[0], slot_mapping.shape[0])
        if num_write == 0:
            return
        k = k[:num_write]
        v = v[:num_write]
        slot_mapping = slot_mapping[:num_write]
        key_cache, value_cache = kv_pair
        use_bnsd = bool(getattr(self.attn.impl, "use_bnsd_kv_cache", False))
        # Unified KV cache views interleave K and V inside each physical block
        # stride (`key_cache.is_contiguous() == False`), which `aclnnScatterPaKvCache`
        # rejects with EZ9999; BNSD backend scatter also requires `_C_ascend`.
        can_use_backend_scatter = (
            _is_dense_contiguous_cache(key_cache)
            and _is_dense_contiguous_cache(value_cache)
            and (
                not use_bnsd
                or key_cache.device.type != "npu"
                or hasattr(getattr(torch.ops, "_C_ascend", None), "npu_scatter_pa_kv_cache")
            )
        )
        if can_use_backend_scatter:
            impl = cast(AscendAttentionBackendImpl, self.attn.impl)
            impl.do_kv_cache_update(self.attn, k, v, list(kv_pair), slot_mapping.to(torch.int32))
            return
        if use_bnsd:
            key_cache = key_cache.transpose(1, 2)
            value_cache = value_cache.transpose(1, 2)
        scatter_kv_cache(k, v, key_cache, value_cache, slot_mapping)

    def forward(self, positions: torch.Tensor, x: torch.Tensor, cos_sin_cache: torch.Tensor) -> torch.Tensor:
        qkv = F.linear(x, self.qkv_proj.weight)
        qk_norm_rope_(
            qkv,
            positions,
            self.q_norm.weight,
            self.k_norm.weight,
            cos_sin_cache,
            self.num_heads,
            self.num_kv_heads,
            self.eps,
        )
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        out = q.new_zeros((q.shape[0], self.q_size))
        md = self._metadata()
        kv_pair = self._kv_cache_pair() if md is not None else None
        if md is not None and kv_pair is not None:
            num_write = min(q.shape[0], md.slot_mapping.shape[0])
            if num_write > 0:
                self._write_kv(
                    k[:num_write].view(num_write, self.num_kv_heads, self.head_dim),
                    v[:num_write].view(num_write, self.num_kv_heads, self.head_dim),
                    md.slot_mapping[:num_write],
                )
            key_cache, value_cache = kv_pair
            if getattr(self.attn.impl, "use_bnsd_kv_cache", False):
                key_cache = key_cache.transpose(1, 2)
                value_cache = value_cache.transpose(1, 2)
            # Prefer on-device post-rejection seq_lens_gpu (graph-safe, zero H2D/D2H sync).
            cache_seqlens = md.seq_lens_gpu if md.seq_lens_gpu is not None else md.seq_lens
            if cache_seqlens is None:
                cache_seqlens = getattr(md, "seq_lens_list", None)
            if cache_seqlens is not None and md.block_tables is not None:
                if not isinstance(cache_seqlens, torch.Tensor):
                    cache_seqlens = torch.tensor(cache_seqlens, dtype=torch.int32, device=q.device)
                elif cache_seqlens.device != q.device:
                    cache_seqlens = cache_seqlens.to(q.device)
                num_reqs = min(q.shape[0] // self.block, cache_seqlens.shape[0], md.block_tables.shape[0])
                num_tokens = num_reqs * self.block
                if num_reqs > 0:
                    block_decode_attention(
                        q[:num_tokens].view(num_tokens, self.num_heads, self.head_dim),
                        key_cache,
                        value_cache,
                        out[:num_tokens],
                        block_table=md.block_tables[:num_reqs],
                        cache_seqlens=cache_seqlens[:num_reqs],
                        block=self.block,
                        window=self.window,
                    )
        return F.linear(out, self.o_proj.weight)

    def store_context_kv(
        self,
        context: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        slot_mapping: torch.Tensor | None,
    ) -> None:
        k, v = F.linear(context, self.kv_proj_ctx.weight).split([self.kv_size, self.kv_size], dim=-1)
        k = self.k_norm_ctx(k.reshape(-1, self.head_dim))
        k = k.view(-1, self.num_kv_heads, self.head_dim).contiguous()
        rope_(k, positions, cos_sin_cache)
        if slot_mapping is not None and self._kv_cache_pair() is not None:
            self._write_kv(k, v.view(-1, self.num_kv_heads, self.head_dim), slot_mapping)


class AscendInkling2DraftMLP(nn.Module):
    def __init__(self, config: Inkling2DSparkConfig, prefix: str) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = silu_and_mul(F.linear(x, self.gate_up_proj.weight))
        return F.linear(x, self.down_proj.weight)


class AscendInkling2DraftLayer(nn.Module):
    def __init__(self, config: Inkling2DSparkConfig, is_local: bool, prefix: str) -> None:
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.input_layernorm = _RMSNorm(hidden, eps)
        self.post_attention_layernorm = _RMSNorm(hidden, eps)
        self.dflare_norm = _RMSNorm(hidden, eps)
        self.self_attn = AscendInkling2DraftSelfAttention(config, is_local, f"{prefix}.self_attn")
        self.mlp = AscendInkling2DraftMLP(config, f"{prefix}.mlp")

    def forward(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return this rank's partial MLP output and the running residual."""
        if residual is None:
            residual = x
            x = self.input_layernorm(x)
        else:
            x = all_reduce_add_rmsnorm(x, residual, self.input_layernorm)
        x = self.self_attn(positions, x, cos_sin_cache)
        x = all_reduce_add_rmsnorm(x, residual, self.post_attention_layernorm)
        return self.mlp(x), residual


class AscendInkling2MarkovHead(nn.Module):
    """Recurrent (`rnn_hidden`) correction of the draft's base logits."""

    def __init__(self, config: Inkling2DSparkConfig) -> None:
        super().__init__()
        hidden, rank = config.hidden_size, config.markov_rank
        self.markov_rank = rank
        self.markov_w1 = nn.Embedding(
            config.padded_vocab_size,
            rank,
            _weight=torch.empty(config.padded_vocab_size, rank),
            _freeze=True,
        )
        self.rnn_proj = ReplicatedLinear(2 * rank + 2 * hidden, 3 * rank, bias=True)
        self.hidden_out = ReplicatedLinear(rank, hidden, bias=True)
        self.dflare_norm = _RMSNorm(hidden, config.rms_norm_eps)
        self.fold_weight: torch.Tensor | None = None
        self.fold_bias: torch.Tensor | None = None
        self.rnn_bias: torch.Tensor | None = None

    @torch.no_grad()
    def fold(self, lm_head_weight: torch.Tensor) -> None:
        """Fold `hidden_out` into the TP-local LM head rows in FP64 on host.

        Computing the one-time FP64 fold on CPU avoids NPU FP64 MatMul gaps
        while preserving exact IEEE-754 rounding and refilling persistent
        device tensors in place for graph stability across weight reloads.
        """
        assert self.hidden_out.bias is not None
        projection = self.hidden_out.weight.to(device="cpu", dtype=torch.float64)
        bias = self.hidden_out.bias.to(device="cpu", dtype=torch.float64)
        num_rows = lm_head_weight.shape[0]
        target_dtype = torch.bfloat16
        if (
            self.fold_weight is None
            or self.fold_bias is None
            or self.fold_weight.shape != (num_rows, self.markov_rank)
            or self.fold_weight.device != lm_head_weight.device
        ):
            self.fold_weight = torch.empty(
                (num_rows, self.markov_rank), dtype=target_dtype, device=lm_head_weight.device
            )
            self.fold_bias = torch.empty((num_rows,), dtype=target_dtype, device=lm_head_weight.device)
        for start in range(0, num_rows, 4096):
            rows = slice(start, min(start + 4096, num_rows))
            head = lm_head_weight[rows].to(device="cpu", dtype=torch.float64)
            self.fold_weight[rows].copy_((head @ projection).to(target_dtype))
            self.fold_bias[rows].copy_((head @ bias).to(target_dtype))

    def context(self, hidden: torch.Tensor, f_rnn: torch.Tensor) -> torch.Tensor:
        """FP32 `rnn_proj` bias plus its `[hidden, f_rnn]` term; returns `(step, req, 3 * r)`."""
        assert self.rnn_bias is not None
        num_reqs, width = f_rnn.shape
        hidden_sr = hidden.view(num_reqs, -1, width).transpose(0, 1)
        inputs = torch.cat((hidden_sr, f_rnn.unsqueeze(0).expand_as(hidden_sr)), dim=-1)
        weight = self.rnn_proj.weight[:, 2 * self.markov_rank :]
        out = F.linear(inputs.flatten(0, 1).float(), weight.float(), self.rnn_bias)
        return out.view(hidden_sr.shape[0], num_reqs, -1)

    def step(
        self, state: torch.Tensor, prev_tokens: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One recurrence step; returns `(new_state, tp_local_bias)`."""
        assert self.fold_weight is not None and self.fold_bias is not None
        inputs = torch.cat((state, self.markov_w1(prev_tokens)), dim=-1)
        weight = self.rnn_proj.weight[:, : 2 * self.markov_rank]
        raw = F.linear(inputs.float(), weight.float()) + context
        state, latent = markov_gate(raw, state)
        return state, torch.addmm(self.fold_bias, latent, self.fold_weight.t())


class AscendInkling2DSparkDecoder(nn.Module):
    def __init__(self, config: Inkling2DSparkConfig, max_model_len: int, prefix: str) -> None:
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.layers = nn.ModuleList(
            AscendInkling2DraftLayer(config, i in config.local_layer_ids, f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)
        )
        self.norm = _RMSNorm(hidden, config.rms_norm_eps)
        self.markov_head = AscendInkling2MarkovHead(config)
        self.fuse_weight = nn.Parameter(
            torch.zeros(config.num_hidden_layers + 1, len(config.target_layer_ids)),
            requires_grad=False,
        )
        self.mask_embed = nn.Parameter(torch.zeros(hidden), requires_grad=False)
        self.register_buffer("fuse_alpha", torch.empty(self.fuse_weight.shape, dtype=torch.float32))
        cos_sin_cache = get_rope(
            config.head_dim,
            max_position=max_model_len,
            rope_parameters={"rope_type": "default", "rope_theta": config.rope_theta},
            dtype=torch.float32,
        ).cos_sin_cache
        self.register_buffer("cos_sin_cache", cos_sin_cache, persistent=False)
        # Bound from target model via `attach_target` / `load_dspark_model`.
        self.embed_tokens: nn.Module | None = None
        self.embed_norm: nn.Module | None = None

    def mix(self, features: torch.Tensor, row: int, norm: _RMSNorm) -> torch.Tensor:
        targets = features.view(features.shape[0], -1, self.config.hidden_size)
        return mix_rmsnorm(targets, self.fuse_alpha[row], norm.weight, norm.eps)

    def embed_block(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Normalized target embedding of each block's anchor, then learned mask embeddings."""
        assert self.embed_tokens is not None and self.embed_norm is not None
        block = self.config.query_block_size
        ids = input_ids.view(-1, block)
        x = self.mask_embed.expand(ids.shape[0], block, -1).clone()
        x[:, 0] = self.embed_norm(self.embed_tokens(ids[:, 0].contiguous()))
        return x.view(-1, self.config.hidden_size)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x = self.embed_block(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers:
            x, residual = layer(positions, x, residual, self.cos_sin_cache)
        assert residual is not None
        return all_reduce_add_rmsnorm(x, residual, self.norm)


class AscendInkling2DSparkModel(nn.Module):
    """Ascend DSpark draft for Inkling2; plugged in by `AscendInkling2DSparkSpeculator`."""

    speculator_config_class = Inkling2DSparkSpeculatorConfig
    allow_patterns_overrides = ["mtp.safetensors"]
    has_own_embed_tokens = False
    has_own_lm_head = False
    draft_id_to_target_id = None

    _stacked = (
        (".q_proj.", ".qkv_proj.", "q"),
        (".k_proj.", ".qkv_proj.", "k"),
        (".v_proj.", ".qkv_proj.", "v"),
        (".k_proj_ctx.", ".kv_proj_ctx.", 0),
        (".v_proj_ctx.", ".kv_proj_ctx.", 1),
        (".gate_proj.", ".gate_up_proj.", 0),
        (".up_proj.", ".gate_up_proj.", 1),
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        assert isinstance(config, Inkling2DSparkConfig)
        num_spec = vllm_config.speculative_config.num_speculative_tokens
        if not 1 <= num_spec <= config.draft_block_size - 1:
            raise ValueError(
                "Inkling2 DSpark requires 1 <= num_speculative_tokens <= "
                f"{config.draft_block_size - 1} (the checkpoint's block size - 1)"
            )
        if vllm_config.model_config.max_model_len > config.max_position_embeddings:
            raise ValueError(
                "Inkling2 DSpark drafts up to max_position_embeddings="
                f"{config.max_position_embeddings} positions; set --max-model-len to at most that"
            )
        config.query_block_size = num_spec + 1
        self.config = config
        self.model = AscendInkling2DSparkDecoder(config, vllm_config.model_config.max_model_len, f"{prefix}model")
        self.lm_head: nn.Module | None = None
        self._lm_head_bf16: torch.Tensor | None = None

    @torch.no_grad()
    def attach_target(self, target_model: nn.Module) -> None:
        """Bind target `embed_norm` and derive BF16 LM-head / Markov folded weights."""
        assert self.lm_head is not None
        target_inner = target_model.model
        if hasattr(target_inner, "embed_norm") and target_inner.embed_norm is not None:
            self.model.embed_norm = target_inner.embed_norm
        else:
            common = getattr(target_inner, "common", None)
            if common is None or "embed_norm.weight" not in common:
                raise RuntimeError("Target Inkling2 model is missing embed_norm / common['embed_norm.weight'].")
            eps = float(getattr(target_inner, "cfg", {}).get("rms_norm_eps", self.config.rms_norm_eps))
            self.model.embed_norm = _AscendEmbedNorm(common["embed_norm.weight"], eps)

        head = self.model.markov_head
        assert head.rnn_proj.bias is not None
        head.rnn_bias = torch.empty_like(head.rnn_proj.bias, dtype=torch.float32)
        self.refresh_derived_weights()

    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        """Re-derive in-place weights computed from target `lm_head` and draft parameters."""
        assert self.lm_head is not None
        lm_weight = cast(torch.Tensor, self.lm_head.weight)
        if lm_weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Inkling2 DSpark requires BF16 or FP32 target lm_head weights, got {lm_weight.dtype}.")
        if lm_weight.dtype == torch.bfloat16:
            self._lm_head_bf16 = lm_weight
        else:
            if (
                self._lm_head_bf16 is None
                or self._lm_head_bf16.shape != lm_weight.shape
                or self._lm_head_bf16.device != lm_weight.device
            ):
                self._lm_head_bf16 = torch.empty(lm_weight.shape, dtype=torch.bfloat16, device=lm_weight.device)
            self._lm_head_bf16.copy_(lm_weight)

        head = self.model.markov_head
        assert head.rnn_bias is not None and head.rnn_proj.bias is not None
        head.fold(self._lm_head_bf16)
        head.rnn_bias.copy_(head.rnn_proj.bias)
        self.model.fuse_alpha.copy_(torch.softmax(self.model.fuse_weight.float(), dim=-1))

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.attn.layer_name for layer in self.model.layers]

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Each draft layer mixes the raw target features via its own `fuse_alpha` row.
        return hidden_states

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        for i, layer in enumerate(self.model.layers):
            context = self.model.mix(context_states, i, layer.dflare_norm)
            slots = None if context_slot_mappings is None else context_slot_mappings[i]
            layer.self_attn.store_context_kv(context, context_positions, self.model.cos_sin_cache, slots)

    def compute_f_rnn(self, features: torch.Tensor) -> torch.Tensor:
        """Recurrent-head context from the last committed token's target features."""
        return self.model.mix(features, -1, self.model.markov_head.dflare_norm)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del inputs_embeds
        return self.model(input_ids, positions)

    def compute_base_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """TP-local BF16 base logits matching the reference draft GEMM."""
        assert self._lm_head_bf16 is not None
        return F.linear(hidden_states.to(torch.bfloat16), self._lm_head_bf16)

    def markov_step(
        self, state: torch.Tensor, prev_tokens: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance the recurrent head; return `(state, tp_local_bias)`."""
        return self.model.markov_head.step(state, prev_tokens, context)

    def markov_logits(self, base_logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """Full-vocab softcapped logits."""
        logits = add_softcap(base_logits, bias, self.config.final_logit_softcapping)
        logits = tensor_model_parallel_all_gather(logits)
        return logits[:, : self.config.vocab_size]

    def markov_argmax(self, base_logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """`markov_logits(...).argmax(-1)`, treating NaNs as -inf."""
        return greedy_argmax(self.markov_logits(base_logits, bias))

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            mapped, shard = f"model.{name}", None
            for old, new, shard_id in self._stacked:
                if old in mapped:
                    mapped, shard = mapped.replace(old, new), shard_id
                    break
            param = params[mapped]
            if weight.dtype != param.dtype:
                raise ValueError(f"{mapped}: expected {param.dtype}, got {weight.dtype}")
            if shard is None:
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
            else:
                param.weight_loader(param, weight, shard)
            loaded.add(mapped)
        return loaded
