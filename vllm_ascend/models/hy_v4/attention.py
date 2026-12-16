# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 checkpoint projections wired into the image-proven Ascend MLA path.

Unlike the image's global constructor patch, this class allocates no CUDA
attention/cache and leaves the preview model's classes untouched.
"""

import torch
from torch import nn
from transformers import PreTrainedConfig
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mla import MLAModules
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.model_executor.models.utils import compute_skip_topk_layers
from vllm.models.hy_v4.nvidia.attention import Indexer as UpstreamIndexer
from vllm.models.hy_v4.nvidia.attention import sparse_layer_ids

from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention


def _get_text_rope(vllm_config: VllmConfig, head_size: int, rope_parameters: dict) -> nn.Module:
    """Bound text positions to the serving window and share derived MLA tables."""
    max_position = vllm_config.model_config.max_model_len + vllm_config.num_lookahead_tokens
    rotary_emb = get_rope(
        head_size,
        max_position=max_position,
        rope_parameters=rope_parameters,
        is_neox_style=False,
        # This adapter is text-only: all three M-RoPE axes equal token positions.
        mrope_positions_factor=1,
    )
    if getattr(rotary_emb, "mrope_section", None):
        # Import lazily to avoid the model/Ascend rotary-op import cycle.
        from vllm_ascend.ops.rotary_embedding import _record_cos_and_sin_cache

        if not hasattr(rotary_emb, "_ascend_mrope_cos"):
            cos, sin = rotary_emb.cos_sin_cache.chunk(2, dim=-1)
            rotary_emb.register_buffer("_ascend_mrope_cos", cos.repeat(1, 2), persistent=False)
            rotary_emb.register_buffer("_ascend_mrope_sin", sin.repeat(1, 2), persistent=False)
        _record_cos_and_sin_cache(rotary_emb._ascend_mrope_cos, rotary_emb._ascend_mrope_sin)
    return rotary_emb


class Indexer(UpstreamIndexer):
    """Preserve HY4's non-rotary/rotary tail and interleaved RoPE layout."""

    rope_dim_at_end = True
    is_rope_neox_style = False


class HeadwiseGate(nn.Module):
    def __init__(self, projection: nn.Module, head_dim: int):
        super().__init__()
        self.projection = projection
        self.head_dim = head_dim

    def forward(self, hidden_states):
        gate, bias = self.projection(hidden_states)
        return gate.repeat_interleave(self.head_dim, dim=-1), bias


class HYV4MLAAttention(nn.Module):
    """Create the trained HY4 projections and exactly one Ascend MLA cache."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        max_position_embeddings: int = 8192,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        layer_idx: int = 0,
    ) -> None:
        """Keep upstream projection geometry without constructing a GPU cache.

        The image first defers its upstream attention allocation. Here the
        equivalent projection construction is local to the formal adapter,
        followed directly by Ascend's existing MLA wrapper and one KV cache.
        """
        super().__init__()
        self.topk_indices_buffer = topk_indices_buffer
        self.config = config
        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.layer_idx = layer_idx
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank

        self.num_heads = num_heads
        tp_size = get_tensor_model_parallel_world_size()
        assert num_heads % tp_size == 0
        self.num_local_heads = num_heads // tp_size

        self.layer_id = int(prefix.split(".")[-2])
        requested_sparse = self.layer_id in sparse_layer_ids(config)
        # Only actual sparse layers may share another layer's top-k indices.
        self.skip_topk = requested_sparse and self.layer_id in compute_skip_topk_layers(config)
        # The skip pattern only governs backbone layers. MTP/nextn layers
        # (layer_id >= num_hidden_layers) always build a full indexer: they
        # compute indices at draft step 0 and toggle at runtime.
        num_hidden_layers = getattr(config, "num_hidden_layers", None)
        is_mtp_layer = num_hidden_layers is not None and self.layer_id >= num_hidden_layers
        if getattr(config, "dfly_external_topk", False):
            self.skip_topk = True
        self.create_indexer = requested_sparse and (not self.skip_topk or is_mtp_layer)
        self.is_sparse = requested_sparse

        # Do not silently degrade sparse layers into dense attention. Probe the
        # sparse MLA backend directly and fail fast with the real error.
        self.scaling = self.qk_head_dim**-0.5
        self.max_position_embeddings = max_position_embeddings
        self.fused_qkv_a_proj = None
        self.kv_a_proj_with_mqa = None
        if self.q_lora_rank is not None:
            # ``q_a_proj`` and ``kv_a_proj_with_mqa`` read the same
            # ``hidden_states`` and are both TP-replicated, so they run as one
            # GEMM. The checkpoint keeps them separate; `load_weights` merges
            # them through ``stacked_params_mapping``.
            self.fused_qkv_a_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
                disable_tp=True,
            )
        else:
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                self.hidden_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.kv_a_proj_with_mqa",
            )

        self.q_a_layernorm = None
        self.q_b_proj = None
        self.q_proj = None
        if self.q_lora_rank is not None:
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = ColumnParallelLinear(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_b_proj",
            )
        else:
            self.q_proj = ColumnParallelLinear(
                self.hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = _get_text_rope(vllm_config, qk_rope_head_dim, config.rope_parameters)
        self.indexer_rope_emb: nn.Module | None
        self.indexer: Indexer | None
        if self.create_indexer:
            # The checkpoint stores indexer q_pe/k_pe in interleaved
            # (Megatron/PTM) layout, so the indexer must use interleaved RoPE
            # (is_neox_style=False) like the main attention path. Using NeoX
            # here loses the relative-position dependence and corrupts the DSA
            # top-k selection.
            self.indexer_rope_emb = _get_text_rope(vllm_config, qk_rope_head_dim, config.rope_parameters)
            # The indexer projects its queries from the MLA q_lora activations,
            # so a sparse layer requires a query down-projection.
            assert q_lora_rank is not None, "HYV4 sparse attention requires q_lora_rank to be set"
            self.indexer = Indexer(
                vllm_config,
                config,
                hidden_size,
                q_lora_rank,
                quant_config,
                cache_config,
                topk_indices_buffer,
                f"{prefix}.indexer",
            )
        else:
            self.indexer_rope_emb = None
            self.indexer = None

        self.gated_mla = bool(getattr(config, "gated_mla", False))
        self.linear_gate: ColumnParallelLinear | None
        if self.gated_mla:
            if config.gating_type == "headwise":
                self.gate_projection_size_per_head = 1
            elif config.gating_type == "elementwise":
                self.gate_projection_size_per_head = self.v_head_dim
            else:
                raise ValueError(f"Unknown gating type: {config.gating_type}")
            self.linear_gate = ColumnParallelLinear(
                self.hidden_size,
                self.num_heads * self.gate_projection_size_per_head,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.linear_gate",
            )
            self.use_hpc_gated_mla = False
        else:
            self.linear_gate = None
            self.use_hpc_gated_mla = False
        self.prefix = prefix

        if not self.is_sparse or self.q_lora_rank is None:
            raise ValueError("Formal HY4 on Ascend requires sparse MLA with q_lora_rank")
        self.learnable_sink_param = None
        if config.learnable_sink:
            self.learnable_sink_param = make_attention_sink(self.num_local_heads, torch.float32)
            torch.nn.init.constant_(self.learnable_sink_param, getattr(config, "learnable_sink_init", 0.0))
        gate = self.linear_gate
        if gate is not None and config.gating_type == "headwise":
            gate = HeadwiseGate(gate, self.v_head_dim)
        modules = MLAModules(
            kv_a_layernorm=self.kv_a_layernorm,
            kv_b_proj=self.kv_b_proj,
            rotary_emb=self.rotary_emb,
            o_proj=self.o_proj,
            fused_qkv_a_proj=self.fused_qkv_a_proj,
            kv_a_proj_with_mqa=self.kv_a_proj_with_mqa,
            q_a_layernorm=self.q_a_layernorm,
            q_b_proj=self.q_b_proj,
            q_proj=self.q_proj,
            indexer=self.indexer,
            indexer_rotary_emb=self.indexer_rope_emb,
            is_sparse=True,
            topk_indices_buffer=topk_indices_buffer,
            g_proj=gate,
        )
        self.mla_attn = AscendMultiHeadLatentAttention(
            self.hidden_size,
            self.num_local_heads,
            self.scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            modules,
            cache_config,
            quant_config,
            prefix,
            skip_topk=self.skip_topk,
        )
        self.mla_attn.mla_attn.impl.learnable_sink_param = self.learnable_sink_param
        self.post_proj_norm = (
            RMSNorm(hidden_size, config.rms_norm_eps) if getattr(config, "attn_post_proj_norm", False) else None
        )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
        output = self.mla_attn(positions, hidden_states)
        return self.post_proj_norm(output) if self.post_proj_norm is not None else output
