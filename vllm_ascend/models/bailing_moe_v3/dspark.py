# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ling V3 BF16 DSpark draft with gated MLA and routed experts."""

from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass, replace
from functools import partial

import torch
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.bailing_moe_v3 import (
    BailingMoeV3DecoderLayer,
    BailingMoeV3ForCausalLM,
    BailingMoeV3Model,
)
from vllm.model_executor.models.qwen3_dspark import DSparkConfidenceHead, DSparkMarkovHead
from vllm.model_executor.models.utils import maybe_prefix

from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLADecodeMetadata, AscendMLAMetadataBuilder
from vllm_ascend.attention.utils import mark_fused_preprocess_weights
from vllm_ascend.device.paged_mla_cache_read import load_mla_cache_rows_by_slots
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start
from vllm_ascend.models.bailing_moe_v3.ops.ling_dspark_window import build_ling_dspark_compact_window
from vllm_ascend.models.qwen3_dspark import AscendQwen3DSparkForCausalLM, align_draft_weights
from vllm_ascend.utils import enable_custom_op


def _draft_rope(rotary, positions):
    # The target vision tower may have registered a 36-wide global table.
    # The text draft needs its own 64-wide RoPE for both context and queries.
    cos, sin = rotary.cos_sin_cache.index_select(0, positions.flatten().long()).chunk(2, dim=-1)
    return cos.repeat(1, 2)[:, None, None, :], sin.repeat(1, 2)[:, None, None, :]


@dataclass
class _LingDraftDecodeMetadata(AscendMLADecodeMetadata):
    # FULL captures the gather from the persistent draft input buffers.
    window_seq_lens: torch.Tensor | None = None
    graph_window_size: int | None = None
    sparse_indices: torch.Tensor | None = None
    query_ends: torch.Tensor | None = None
    compact_lengths: torch.Tensor | None = None
    compact_slots: torch.Tensor | None = None
    compact_block_table: torch.Tensor | None = None


class _LingDraftBuilder(AscendMLAMetadataBuilder):
    decode_metadata_cls = _LingDraftDecodeMetadata
    ling_device_tiling = False

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        layers = vllm_config.compilation_config.static_forward_context
        impl = layers[layer_names[0]].impl
        self.rotary = impl.rotary_emb
        self.use_mla_rope = False  # Skip the global table lookup in the base builder.
        self.graph_window_size = None
        spec = vllm_config.speculative_config
        if spec is not None and not spec.enforce_eager and vllm_config.compilation_config.cudagraph_mode:
            self.graph_window_size = _draft_window(spec.draft_model_config.hf_config, spec.num_speculative_tokens)
            self.query_width = spec.num_speculative_tokens
            # The V2 Ling draft graph manager handles replay without FIA updates.
            self.ling_device_tiling = (
                device.type == "npu"
                and vllm_config.use_v2_model_runner
                and not (self.use_pcp or self.use_dcp)
                and impl.dtype == torch.bfloat16
                and (impl.num_kv_heads, impl.kv_lora_rank, impl.qk_rope_head_dim) == (1, 512, 64)
                and impl.num_heads in (1, 2, 4, 8, 16, 32, 64, 128)
                and enable_custom_op()
                and hasattr(torch.ops._C_ascend, "npu_sparse_flash_attention")
            )
            if self.ling_device_tiling:
                self.kernel_block_size = kv_cache_spec.block_size
                max_reqs = vllm_config.scheduler_config.max_num_seqs
                pages = (self.graph_window_size + self.kernel_block_size - 1) // self.kernel_block_size
                index_width = (self.graph_window_size + 31) // 32 * 32
                self.window_indices = torch.empty(
                    (max_reqs * self.query_width, 1, index_width), dtype=torch.int32, device=device
                )
                self.compact_slots = torch.empty(
                    (max_reqs, pages * self.kernel_block_size), dtype=torch.int64, device=device
                )
                self.compact_lengths = torch.empty((max_reqs,), dtype=torch.int32, device=device)
                self.compact_block_table = torch.arange(max_reqs * pages, dtype=torch.int32, device=device).view(
                    max_reqs, pages
                )
                self.query_ends = torch.arange(
                    self.query_width,
                    (max_reqs + 1) * self.query_width,
                    self.query_width,
                    dtype=torch.int32,
                    device=device,
                )
            # V2 builds draft-layer metadata during target capture as well.
            # A full B=16 verification needs 96 rows before the 80-row draft
            # replay, and a real prefill chunk can use the whole token budget.
            rows = vllm_config.scheduler_config.max_num_batched_tokens
            cache = self.rotary.cos_sin_cache
            self.graph_cos = cache.new_empty((rows, 1, 1, cache.shape[-1]))
            self.graph_sin = torch.empty_like(self.graph_cos)

    def build_decode_metadata(self, common_prefix_len, common_attn_metadata):
        info = super().build_decode_metadata(common_prefix_len, common_attn_metadata)
        rows = self.num_decode_tokens
        cos, sin = _draft_rope(self.rotary, info.input_positions[:rows])
        if self.graph_window_size is None:
            info.cos, info.sin = cos, sin
        else:
            # The metadata builder runs outside capture. Every replay must
            # refresh the same two addresses with *draft* positions.
            info.cos = self.graph_cos[:rows].copy_(cos)
            info.sin = self.graph_sin[:rows].copy_(sin)
            info.graph_window_size = self.graph_window_size
            # make_dummy and prepare_dflash_inputs share input_buffers.seq_lens.
            # Its values already account for rejected tokens.
            info.window_seq_lens = common_attn_metadata.seq_lens[: self.num_decodes]
            if (
                self.ling_device_tiling
                and not common_attn_metadata.causal
                and self.num_decodes == common_attn_metadata.num_reqs
                and rows == self.num_decodes * self.query_width
            ):
                info.compact_slots = self.compact_slots[: self.num_decodes]
                info.compact_lengths = self.compact_lengths[: self.num_decodes]
                info.compact_block_table = self.compact_block_table[: self.num_decodes]
                info.query_ends = self.query_ends[: self.num_decodes]
                info.sparse_indices = self.window_indices[:rows]
                build_ling_dspark_compact_window(
                    info.window_seq_lens,
                    info.block_table,
                    self.query_width,
                    self.graph_window_size,
                    self.kernel_block_size,
                    slots=info.compact_slots,
                    kv_lengths=info.compact_lengths,
                    indices=info.sparse_indices,
                )
        return info


class _LingDraftBackend(AscendMLABackend):
    @staticmethod
    def get_builder_cls():
        return _LingDraftBuilder


def _ling_sparse_decode(impl, result, block_size, info):
    # Read the suffix without asking CANN to repack the full strided KV cache.
    cache = load_mla_cache_rows_by_slots(result.k_nope, result.k_pe, info.compact_slots)
    k_nope, k_pe = cache.split((impl.kv_lora_rank, impl.qk_rope_head_dim), dim=-1)
    k_nope = k_nope.contiguous().view(-1, block_size, 1, impl.kv_lora_rank)
    k_pe = k_pe.contiguous().view(-1, block_size, 1, impl.qk_rope_head_dim)
    q_nope = result.ql_nope.view(-1, impl.num_heads, impl.kv_lora_rank).contiguous()
    q_pe = result.q_pe.view(-1, impl.num_heads, impl.qk_rope_head_dim).contiguous()
    record_attention_compute_start()
    latent, _, _ = torch.ops._C_ascend.npu_sparse_flash_attention(
        query=q_nope,
        key=k_nope,
        value=k_nope,
        sparse_indices=info.sparse_indices,
        scale_value=impl.scale,
        sparse_block_size=1,
        block_table=info.compact_block_table,
        actual_seq_lengths_query=info.query_ends,
        actual_seq_lengths_kv=info.compact_lengths,
        query_rope=q_pe,
        key_rope=k_pe,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=0,
        attention_mode=2,
        return_softmax_lse=False,
    )
    return impl._v_up_proj_batch_major(latent)


def _windowed_decode(decode, width, result, block_size, metadata, *, impl=None):
    """All queries attend to the same history and the complete draft block.

    FIA's causal sliding mask would shift the left boundary per query.
    Gather only the active suffix for non-causal attention, without changing
    the target's block table or the draft's persistent KV cache.
    """
    info = metadata.decode
    if getattr(info, "sparse_indices", None) is not None:
        assert impl is not None
        return _ling_sparse_decode(impl, result, block_size, info)
    lengths = info.seq_lens_list
    graph_lengths = getattr(info, "window_seq_lens", None)
    if graph_lengths is None and max(lengths, default=0) <= width:
        return decode(result, block_size, metadata)
    table = info.block_table
    pages = (width + block_size - 1) // block_size
    device = table.device
    if graph_lengths is not None:
        # Capture a single shape for short, long and mixed contexts. Only
        # FIA's lengths are host parameters, updated separately on replay.
        if info.graph_window_size != width or len(lengths) != graph_lengths.shape[0]:
            raise ValueError("Ling DSpark draft graph window or request count mismatch")
        live = graph_lengths.long()
        starts = (live - width).clamp_min(0)
        nrows = live.clamp(0, width)
    else:
        starts = torch.tensor([max(0, n - width) for n in lengths], device=device, dtype=torch.long)
        nrows = torch.tensor([min(n, width) for n in lengths], device=device, dtype=torch.long)
    kept = [min(n, width) for n in lengths]
    offsets = torch.arange(pages * block_size, device=device)
    valid = offsets < nrows[:, None]
    positions = torch.where(valid, starts[:, None] + offsets, 0)
    physical = table[: len(kept)].gather(1, positions // block_size)
    slots = torch.where(valid, physical.long() * block_size + positions % block_size, -1)
    cache = load_mla_cache_rows_by_slots(result.k_nope, result.k_pe, slots)
    latent, rope = cache.split((result.k_nope.shape[-1], result.k_pe.shape[-1]), dim=-1)
    result = result._replace(
        k_nope=latent.contiguous().view(-1, block_size, 1, latent.shape[-1]),
        k_pe=rope.contiguous().view(-1, block_size, 1, rope.shape[-1]),
    )
    dense = torch.arange(pages * len(kept), dtype=table.dtype, device=device).view(-1, pages)
    info = replace(info, block_table=dense, seq_lens_list=kept, max_seq_lens=width)
    return decode(result, block_size, replace(metadata, decode=info))


class _UnprojectedHeads(nn.Module):
    """Ling applies its head-wise gate and output projection after MLA."""

    def forward(self, x: torch.Tensor, *, is_prefill: bool = False):
        return x, None


def _draft_window(config, num_speculative_tokens: int) -> int:
    # KDA verifies the committed token plus the proposals in one recurrent call.
    if not 1 <= num_speculative_tokens <= 7:
        raise ValueError("Ling KDA verification supports at most 7 draft tokens plus the anchor")
    if not getattr(config, "sample_from_anchor", True):
        raise ValueError("Ling DSpark requires sampling from the anchor")
    # block_size is the training default. Non-causal queries share the same
    # 2048-token history even when the runtime proposal count changes.
    return config.swa_window_size + num_speculative_tokens


class LingDSparkModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, start_layer_id: int, prefix: str):
        super().__init__()
        config = self.config = vllm_config.model_config.hf_config
        spec = vllm_config.speculative_config
        assert spec is not None and spec.num_speculative_tokens is not None
        window = _draft_window(config, spec.num_speculative_tokens)
        self.embed_tokens: nn.Module | None = None
        self.context_proj = ReplicatedLinear(
            config.target_hidden_size * len(config.target_layer_ids),
            config.hidden_size,
            bias=False,
            return_bias=False,
            prefix=maybe_prefix(prefix, "context_proj"),
        )
        self.context_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList()
        for i in range(config.num_hidden_layers):
            layer = BailingMoeV3DecoderLayer(
                config=config,
                layer_id=i,
                prefix=maybe_prefix(prefix, f"layers.{start_layer_id + i}"),
                cache_config=vllm_config.cache_config,
                model_config=vllm_config.model_config,
                quant_config=None,
            )
            attn = layer.self_attn
            wrapper = attn.mla_attn
            wrapper.output_size = attn.num_local_heads * attn.v_head_dim
            mla = wrapper.mla_attn
            mla.attn_backend = _LingDraftBackend
            mla.non_causal_multi_token_decode = True
            mla.model_version = "ling_dspark"
            mla.impl.o_proj = _UnprojectedHeads()
            if mla.impl.enable_kv_nz or mla.impl.fa_quant_layer:
                raise NotImplementedError("Ling DSpark requires BF16 ND MLA cache")
            mla.impl._forward_decode = partial(_windowed_decode, mla.impl._forward_decode, window, impl=mla.impl)
            # Context writes need the unfused BF16 KV-A projection as well.
            mla.impl.enable_mlapo = False
            mark_fused_preprocess_weights(mla.impl)
            self.layers.append(layer)
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.markov_head = DSparkMarkovHead(
            config.vocab_size, config.vocab_size, config.markov_rank, prefix=maybe_prefix(prefix, "markov_head")
        )
        self.confidence_head = DSparkConfidenceHead(
            config.hidden_size + (config.markov_rank if config.confidence_head_with_markov else 0),
            prefix=maybe_prefix(prefix, "confidence_head"),
            bias=True,
            with_markov=config.confidence_head_with_markov,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None
        return self.embed_tokens(input_ids)

    @torch.inference_mode()
    def precompute_and_store_context_kv(self, context_states, context_positions, context_slot_mapping=None):
        if context_states.numel() == 0 or context_slot_mapping is None:
            return
        per_layer = isinstance(context_slot_mapping, (list, tuple))
        if per_layer and len(context_slot_mapping) != len(self.layers):
            raise ValueError("Ling DSpark requires one slot mapping per draft layer")
        cos, sin = _draft_rope(self.layers[0].self_attn.rotary_emb, context_positions)
        for i, layer in enumerate(self.layers):
            slots = context_slot_mapping[i] if per_layer else context_slot_mapping
            if slots is None or slots.numel() == 0:
                continue
            attn = layer.self_attn
            mla = attn.mla_attn.mla_attn
            cache = mla.kv_cache
            if isinstance(cache, torch.Tensor):
                cache = (cache[..., : attn.kv_lora_rank], cache[..., attn.kv_lora_rank :])
            if mla.impl._cache_requires_prolog_v3_writer(cache):
                mla.impl.exec_context_kv_prolog_v3(context_states, cos, sin, cache, slots)
            else:
                qkv = attn.fused_qkv_a_proj(context_states)[0]
                mla.impl.exec_kv_prefill(qkv[..., attn.q_lora_rank :].contiguous(), cos, sin, cache, slots)

    def forward(self, input_ids, positions, inputs_embeds=None):
        hidden_states = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, positions, residual)
        hidden_states, _ = self.final_norm(hidden_states, residual)
        return hidden_states


class LingV3ForCausalLMDSparkMLA(AscendQwen3DSparkForCausalLM):
    """Share the target vocabulary and reuse the standard DSpark sampling contract."""

    hf_to_vllm_mapper = BailingMoeV3ForCausalLM.hf_to_vllm_mapper
    packed_modules_mapping = BailingMoeV3ForCausalLM.packed_modules_mapping

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        spec = vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        self.draft_model_config = spec.draft_model_config
        self.config = config = self.draft_model_config.hf_config
        target = vllm_config.model_config
        self.target_vocab_size = target.get_vocab_size()
        depth = target.get_total_num_hidden_layers()
        if (
            config.num_target_layers != depth
            or config.target_hidden_size != target.get_hidden_size()
            or config.vocab_size != self.target_vocab_size
            or config.target_attn_input
            or config.layer_group_size != 1
            or getattr(config, "index_topk", None) is not None
            or config.gated_attention_proj_granularity_type != "head_wise"
        ):
            raise ValueError("Incompatible Ling V3 MLA DSpark draft or target configuration")
        if spec.enable_adaptive_verification:
            raise NotImplementedError("Ling DSpark currently supports static verification only")
        draft_config = copy(vllm_config)
        draft_config.model_config = self.draft_model_config
        draft_config.quant_config = self.quant_config = None
        with set_current_vllm_config(draft_config):
            self.model = LingDSparkModel(
                vllm_config=draft_config, start_layer_id=depth, prefix=maybe_prefix(prefix, "model")
            )
        self.logits_processor = LogitsProcessor(config.vocab_size, scale=getattr(config, "logit_scale", 1.0))
        self.lm_head = self.draft_id_to_target_id = None
        self.has_own_embed_tokens = self.has_own_lm_head = False
        self.enable_confidence_head = False

    def post_process(self, vllm_config: VllmConfig) -> None:
        align_draft_weights(self, self.model.context_proj, vllm_config)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] != self.model.context_proj.input_size:
            raise ValueError("Ling DSpark requires ordered auxiliary outputs from all configured target layers")
        return self.model.context_norm(self.model.context_proj(hidden_states))

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.mla_attn.mla_attn.layer_name for layer in self.model.layers]

    def get_draft_attn_causal(self) -> list[bool]:
        return [False] * len(self.model.layers)

    def get_expert_mapping(self):
        return BailingMoeV3Model.get_expert_mapping(self.model)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Preserve per-expert loading, TP sharding and Q/KV-A packing from the target.
        def normalize():
            for key, tensor in weights:
                if not key.startswith("dspark."):
                    raise ValueError(f"Unexpected Ling draft weight {key}")
                name = key.removeprefix("dspark.")
                name = name.replace("target_proj.", "context_proj.").replace("target_norm.", "context_norm.")
                name = name.replace("final_layernorm.", "final_norm.")
                yield f"model.{name}", tensor

        return BailingMoeV3ForCausalLM.load_weights(self, normalize())
