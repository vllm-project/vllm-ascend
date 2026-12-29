# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from copy import copy

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAMetadata
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, map_window_slots, scaled_window_table
from vllm_ascend.models.glm54.attention import (
    Glm54HiSparseImpl,
    Glm54SFABackend,
    Glm54SFAMetadataBuilder,
    LoopAttentionImpl,
)
from vllm_ascend.models.glm54.cache_config import Glm54WindowLayerConfig, window_cache_spec


class DampGate(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1, bias=True)

    def forward(self, inputs: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        normalized = torch.nn.functional.rms_norm(inputs, (inputs.shape[-1],))
        beta = self.proj(normalized).sigmoid()
        return inputs + beta * (candidate - inputs)


def mrope_axis_map(sections):
    if len(sections) != 3 or any(type(width) is not int or width < 0 for width in sections) or not sum(sections):
        raise ValueError("GLM-5.4 MRoPE requires three nonnegative sections with a positive sum")
    remaining = list(sections)
    axes = []
    for lane in range(sum(sections)):
        axis = lane % 3
        while not remaining[axis]:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


def interleaved_rope(positions, inverse_frequency, axes, dtype):
    if positions.ndim == 1:
        positions = positions.expand(3, -1)
    phase = positions[axes].T.float() * inverse_frequency
    # Ascend MLA groups interleaved input pairs into real/imaginary halves;
    # its Q/K kernels need the same frequency vector in both halves. The
    # indexer's interleaved rotation consumes the first half of this cache.
    return tuple(torch.cat((value, value), dim=-1).to(dtype)[:, None, None, :] for value in (phase.cos(), phase.sin()))


def register_mrope(module, config, device):
    rope = getattr(config, "rope_parameters", None)
    axes = frequency = None
    if rope is not None and "mrope_section" in rope:
        sections = rope["mrope_section"]
        dim = config.qk_rope_head_dim
        if sum(sections) * 2 != dim:
            raise ValueError("GLM-5.4 MRoPE sections must cover the rotary dimensions")
        axes = torch.tensor(mrope_axis_map(sections), device=device)
        frequency = rope["rope_theta"] ** (-torch.arange(0, dim, 2, device=device).float() / dim)
    module.register_buffer("rope_axes", axes, persistent=False)
    module.register_buffer("rope_frequency", frequency, persistent=False)


@contextmanager
def use_model_rope(positions, frequency, axes, dtype, layer_names: tuple[str, ...]):
    if frequency is None or not is_forward_context_available():
        yield
        return

    context = get_forward_context()
    original = context.attn_metadata
    if not original:
        yield
        return

    cos, sin = interleaved_rope(positions, frequency, axes, dtype)
    # Layers in one cache group share metadata, including cached slot conversions.
    # Preserve that sharing without modifying the runner's graph buffers.
    by_group = {}
    step = original.copy()
    for name in layer_names:
        metadata = original.get(name)
        if not isinstance(metadata, (AscendSFAMetadata, AscendSFAIndexerMetadata)):
            continue
        key = id(metadata)
        if key not in by_group:
            count = (
                metadata.num_input_tokens if isinstance(metadata, AscendSFAMetadata) else metadata.slot_mapping.shape[0]
            )
            current = copy(metadata)
            current.cos, current.sin = cos[:count], sin[:count]
            by_group[key] = current
        step[name] = by_group[key]

    context.attn_metadata = step
    try:
        yield
    finally:
        context.attn_metadata = original


class Glm54WindowBackend(AscendSFABackend):
    shared_plane_signature = staticmethod(Glm54SFABackend.shared_plane_signature)

    @staticmethod
    def get_builder_cls():
        # The window stays local and has neither DCP shards nor HiSparse swap state.
        return Glm54SFAMetadataBuilder

    @classmethod
    def bind_kv_cache(cls, layer, page, spec, config=None):
        from vllm_ascend.hisparse.binding import bind_packed_window_view

        views = bind_packed_window_view(layer, page, spec)
        if views is not None:
            if hasattr(layer, "bind_kv_cache"):
                layer.bind_kv_cache(views)
            else:
                layer.kv_cache = views
            return
        super().bind_kv_cache(layer, page, spec, config)


class HiSparseLoopAttentionImpl:
    """Consume the first pass selection without writing through its Host cache."""

    uses_physical_c8_window_pages = True

    def __init__(self, source, window):
        self.source = source
        self.window = window
        self.block_stride = 1
        impl = source.impl
        impl.use_index_cache = True
        impl.has_kv_reuse_cache = True

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, output):
        if attn_metadata is None or not attn_metadata.num_actual_tokens or not attn_metadata.cum_query_lens.numel():
            return output.zero_()
        from vllm_ascend.models.glm54.hisparse import make_two_bank_attention

        impl = self.source.impl
        context = get_forward_context()
        metadata = context.attn_metadata[self.source.layer_name]
        count = attn_metadata.num_actual_tokens
        slots = attn_metadata.slot_mapping[:count]
        table = attn_metadata.block_table
        stride = self.block_stride
        if stride != 1:
            slots = map_window_slots(slots, kv_cache[0].shape[1], stride)
            table = scaled_window_table(table, stride, context.additional_kwargs.setdefault("glm54_window_tables", {}))

        attend = make_two_bank_attention(self.source, kv_cache, metadata, table, self.window)
        return impl.forward_window(
            hidden_states, kv_cache, attn_metadata, output, main_metadata=metadata, slots=slots, attend=attend
        )


class LoopKVCache(nn.Module, AttentionLayerBase):
    """An engine-managed window with its own page table and no parameters."""

    binds_materialized_kv_cache = True

    def __init__(self, source: AscendMLAAttention, prefix: str, window: int, vllm_config: VllmConfig):
        super().__init__()
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        self.layer_name = prefix
        self.kv_cache = torch.tensor([])
        self.kv_lora_rank = source.kv_lora_rank
        self.qk_rope_head_dim = source.qk_rope_head_dim
        self.impl: HiSparseLoopAttentionImpl | LoopAttentionImpl
        if isinstance(source.impl, Glm54HiSparseImpl):
            self.impl = HiSparseLoopAttentionImpl(source, window)
        else:
            self.impl = LoopAttentionImpl(source, window)
        context[prefix] = self

    def bind_kv_cache(self, kv_cache) -> None:
        self.kv_cache = kv_cache

    def get_attn_backend(self):
        return Glm54WindowBackend

    def _window_spec(self, vllm_config: VllmConfig):
        source = self.impl.source
        spec = source.get_kv_cache_spec(vllm_config)
        if isinstance(source.impl, Glm54HiSparseImpl):
            return AscendMLAAttentionSpec(
                block_size=spec.block_size,
                num_kv_heads=spec.num_kv_heads,
                head_size=C8_ROW_BYTES,
                dtype=source.impl.c8_cache_dtype,
                cache_dtype_str=spec.cache_dtype_str,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                cache_sparse_sfa_c8=True,
                block_stride_alignment=spec.block_size * C8_ROW_BYTES,
                dcp_sharded=False,
            )
        return spec

    def get_kv_cache_spec(self, vllm_config: VllmConfig):
        return window_cache_spec(vllm_config, self._window_spec(vllm_config))

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> Glm54WindowLayerConfig:
        spec = Glm54WindowLayerConfig.layout_spec(vllm_config, self._window_spec(vllm_config))
        config = SlidingWindowManager.layer_config(spec, sliding_window=self.impl.window)
        return Glm54WindowLayerConfig(
            spec=config.spec,
            manager_config=config.manager_config,
            is_draft=config.is_draft,
            source_layer_name=self.impl.source.layer_name,
        )


class LoopAttention(nn.Module):
    """Use the same registered MLA op as the physical decoder layer."""

    def __init__(self, source, prefix: str, window: int, vllm_config: VllmConfig):
        super().__init__()
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        self.prefix = prefix
        self.hidden_size = source.hidden_size
        self.output_token_shard_size = source.output_token_shard_size
        self.mla_attn = LoopKVCache(source.mla_attn, f"{prefix}.attn", window, vllm_config)
        context[prefix] = self

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        rows = (hidden_states.shape[0] + self.output_token_shard_size - 1) // self.output_token_shard_size
        output = hidden_states.new_empty((rows, self.hidden_size))
        torch.ops.vllm.mla_forward(hidden_states, output, self.prefix, None)
        return output
