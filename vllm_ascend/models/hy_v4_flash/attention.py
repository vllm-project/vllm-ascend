# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager HY4 Flash attention using the public cache-only layer and allocator."""

import torch
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionBackend, CacheOnlyAttentionLayer
from vllm.models.hy_v4_flash.amd.indexpool_ops import (
    expand_groups,
    fwht_quantize,
    gated_pool,
    rotate_indexer,
    select_groups,
)
from vllm.models.hy_v4_flash.configs import SLIDING_ATTENTION
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder, CommonAttentionMetadata

from vllm_ascend.ops.hy_v4_flash import gather_cache, sparse_mla


class FlashMetadataBuilder(AttentionMetadataBuilder[CommonAttentionMetadata]):
    _cudagraph_support = AttentionCGSupport.NEVER

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        return common_attn_metadata


class FlashBackend(CacheOnlyAttentionBackend):
    @staticmethod
    def get_name():
        return "HY4_FLASH_ASCEND_EAGER"

    @staticmethod
    def get_builder_cls():
        return FlashMetadataBuilder


class FlashIndexPool(nn.Module):
    def __init__(self, config, quant_config, rope_parameters, prefix):
        super().__init__()
        self.ratio = config.compressed_indexer_compress_ratio
        self.budget = config.compressed_indexer_group_topk - 1
        self.heads = config.compressed_indexer_num_attention_heads
        self.rope_dim = config.qk_rope_head_dim
        self.rope_parameters = rope_parameters
        self.eps = config.rms_norm_eps
        for name, input_size, output_size in (
            ("query_projection", config.q_lora_rank, self.heads * 128),
            ("head_weight_projection", config.hidden_size, self.heads),
            ("token_key_projection", config.hidden_size, 128),
        ):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    input_size, output_size, bias=False, quant_config=quant_config, prefix=f"{prefix}.{name}"
                ),
            )
        self.token_key_norm = nn.RMSNorm(128, eps=self.eps)
        self.key_projection = MergedColumnParallelLinear(
            128,
            [128, 128],
            bias=False,
            params_dtype=torch.float32,
            return_bias=False,
            disable_tp=True,
            prefix=f"{prefix}.key_projection",
        )
        self.key_norm = nn.RMSNorm(128, eps=self.eps, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(torch.empty(self.ratio, 128, dtype=torch.float32))

    @staticmethod
    def _encode(value):
        # FP8 score rounding is part of IndexPool, independent of weight/KV quantization.
        quant, scales = fwht_quantize(value.reshape(-1, 128).bfloat16())
        return (quant.float() * scales[:, None]).view_as(value)

    def select(self, hidden, q_c, positions, keys):
        groups = keys.shape[0] // self.ratio
        raw = keys[: groups * self.ratio].float().view(groups, self.ratio, 128)
        if groups:
            projected = self.key_projection(raw.flatten(0, 1)).view(groups, self.ratio, 256)
            value, gate = projected.split(128, -1)
            pooled = gated_pool(value, gate, self.intra_group_ape, self.key_norm.weight, self.eps).bfloat16()
            group_positions = torch.arange(groups, device=keys.device) * self.ratio
            pooled = self._encode(rotate_indexer(pooled, group_positions, self.rope_dim, self.rope_parameters))
        else:
            pooled = keys.new_empty((0, 128), dtype=torch.float32)
        query = self.query_projection(q_c)[0].view(-1, self.heads, 128)
        query = self._encode(rotate_indexer(query, positions, self.rope_dim, self.rope_parameters))
        weights = self.head_weight_projection(hidden)[0].float() * (self.heads * 128) ** -0.5
        scores = (torch.einsum("qhd,kd->qhk", query, pooled).relu() * weights[..., None]).sum(1)
        selected = select_groups(scores, positions // self.ratio, self.budget)
        return expand_groups(selected, positions, self.ratio)


class AscendHYV4FlashAttention(nn.Module):
    def __init__(self, vllm_config, config, layer_idx, prefix):
        super().__init__()
        if config.kv_lora_rank != 512 or config.qk_rope_head_dim != config.swa_qk_rope_head_dim:
            raise ValueError("HY4 Flash requires latent512 and matching sparse/window rotary widths")
        if not (config.learnable_sink and config.gated_mla and config.gating_type == "elementwise"):
            raise ValueError("HY4 Flash requires learned sinks and elementwise MLA gates")
        if any(getattr(config, name, None) is not None for name in ("gate_lora_rank", "o_lora_rank")) or (
            config.gate_groups != 1 or config.o_groups != 1 or config.full_nope or not config.qk_norm
        ):
            raise ValueError("HY4 Flash requires normalized, ungrouped direct gate/output projections")
        self.is_window_layer = config.layer_types[layer_idx] == SLIDING_ATTENTION
        self.latent_dim, self.rope_dim = config.kv_lora_rank, config.qk_rope_head_dim
        self.nope_dim = config.swa_qk_nope_head_dim if self.is_window_layer else config.qk_nope_head_dim
        self.value_dim = config.swa_v_head_dim if self.is_window_layer else config.v_head_dim
        heads = config.swa_num_attention_heads if self.is_window_layer else config.num_attention_heads
        self.heads = heads // get_tensor_model_parallel_world_size()
        self.scale = (self.nope_dim + self.rope_dim) ** -0.5
        self.window = config.sliding_window
        self.q_rank = config.q_lora_rank
        hidden, quant = config.hidden_size, vllm_config.quant_config
        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            hidden,
            [self.q_rank, self.latent_dim + self.rope_dim],
            bias=False,
            quant_config=quant,
            disable_tp=True,
            prefix=f"{prefix}.fused_qkv_a_proj",
        )
        self.q_a_layernorm = RMSNorm(self.q_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.latent_dim, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_rank,
            heads * (self.nope_dim + self.rope_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.latent_dim,
            heads * (self.nope_dim + self.value_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        if vllm_config.model_config.quantization == "ascend" and not isinstance(
            self.kv_b_proj.quant_method, UnquantizedLinearMethod
        ):
            raise ValueError("HY4 Flash ModelSlim requires FLOAT kv_b_proj for absorbed MLA weights")
        self.linear_gate = ColumnParallelLinear(
            hidden, heads * self.value_dim, bias=False, quant_config=quant, prefix=f"{prefix}.linear_gate"
        )
        self.o_proj = RowParallelLinear(
            heads * self.value_dim, hidden, bias=False, quant_config=quant, prefix=f"{prefix}.o_proj"
        )
        rope = config.rope_for_layer(layer_idx)
        self.rotary_emb = get_rope(
            self.rope_dim,
            max_position=vllm_config.model_config.max_model_len,
            rope_parameters=rope,
            is_neox_style=False,
        )
        self.indexer = None if self.is_window_layer else FlashIndexPool(config, quant, rope, f"{prefix}.indexer")
        self.learnable_sink_param = make_attention_sink(self.heads, torch.float32)
        self.post_proj_norm = (
            RMSNorm(hidden, config.rms_norm_eps)
            if config.sandwich_norm and (self.is_window_layer or not config.dsa_skip_attn_post_norm)
            else None
        )
        self.mla_attn = CacheOnlyAttentionLayer(
            1, self.latent_dim + self.rope_dim + 128, vllm_config.cache_config, f"{prefix}.attn"
        )
        self.mla_attn.attn_backend = FlashBackend
        self.cache_width = self.latent_dim + self.rope_dim + 128
        self.kv_storage_width = self.latent_dim + self.rope_dim
        self.topk_snapshot = None

    @property
    def layer_name(self):
        return self.mla_attn.layer_name

    @property
    def kv_cache(self):
        return self.mla_attn.kv_cache

    def forward(self, positions, hidden_states):
        q_c, kv = self.fused_qkv_a_proj(hidden_states)[0].split((self.q_rank, self.latent_dim + self.rope_dim), -1)
        q_c = self.q_a_layernorm(q_c)
        q = self.q_b_proj(q_c)[0].view(-1, self.heads, self.nope_dim + self.rope_dim)
        latent, pe = kv.split((self.latent_dim, self.rope_dim), -1)
        latent = self.kv_a_layernorm(latent)
        q_pe, k_pe = self.rotary_emb(positions, q[..., self.nope_dim :].flatten(1), pe)
        q_pe = q_pe.view(q.shape[0], self.heads, self.rope_dim)
        key = (
            torch.zeros_like(latent[:, :128])
            if self.indexer is None
            else self.indexer.token_key_norm(self.indexer.token_key_projection(hidden_states)[0]).bfloat16()
        )
        to_cache = torch.cat((latent, k_pe.flatten(1), key), -1)
        metadata = get_forward_context().attn_metadata
        meta = metadata.get(self.mla_attn.layer_name) if isinstance(metadata, dict) else None
        result = torch.zeros(
            (hidden_states.shape[0], self.heads * self.value_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        if meta is not None and meta.num_actual_tokens:
            self.mla_attn(to_cache[:, None])
            # The public block-FP8 loader already leaves absorbed kv_b_proj dense.
            weight = self.kv_b_proj.weight
            if weight.device.type == "npu":
                import torch_npu

                weight = torch_npu.npu_format_cast(weight, 2)
            wk, wv = weight.view(self.heads, self.nope_dim + self.value_dim, self.latent_dim).split(
                (self.nope_dim, self.value_dim), 1
            )
            query = torch.cat((torch.einsum("thd,hdl->thl", q[..., : self.nope_dim], wk), q_pe), -1)
            starts = meta.query_start_loc_cpu[: meta.num_reqs + 1].tolist()
            lengths = meta.seq_lens_cpu[: meta.num_reqs].tolist()
            for request, (start, stop, length) in enumerate(zip(starts, starts[1:], lengths)):
                rows = gather_cache(self.mla_attn.kv_cache, meta.block_table_tensor[request], length)
                for begin in range(start, stop, 16):
                    end = min(begin + 16, stop)
                    logical = torch.arange(length - stop + begin, length - stop + end, device=rows.device)
                    if self.indexer is None:
                        selected = logical[:, None] - torch.arange(self.window - 1, -1, -1, device=rows.device)
                    else:
                        selected = self.indexer.select(
                            hidden_states[begin:end], q_c[begin:end], logical, rows[:, -128:]
                        )
                        if self.topk_snapshot is not None:
                            snapshot = self.topk_snapshot[begin:end]
                            snapshot.fill_(-1)
                            snapshot[:, : selected.shape[-1]].copy_(selected)
                    result[begin:end] = sparse_mla(
                        query[begin:end],
                        rows,
                        selected,
                        self.learnable_sink_param,
                        self.scale,
                        wv.transpose(1, 2),
                        self.latent_dim,
                    )
        result = result * self.linear_gate(hidden_states)[0].sigmoid()
        result = self.o_proj(result)[0]
        return self.post_proj_norm(result) if self.post_proj_norm is not None else result
