# SPDX-License-Identifier: Apache-2.0

import weakref
from copy import copy
from dataclasses import replace

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.utils import extract_layer_index

from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl, sfa_softmax_lse
from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.attention.sfa_v1 import (
    AscendSFABackend,
    AscendSFAImpl,
    AscendSFAMetadataBuilder,
    needs_pcp_kv_gather,
)
from vllm_ascend.attention.utils import (
    SFA_QSFA_TILE_SIZE,
    get_cann_sfa_lse_op,
    maybe_save_kv_layer_to_connector,
    merge_prefill_chunks,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec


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


_REFERENCE_QUERY_TILE = 64
_FUSED_LATENT_DIM = 512
_FUSED_ROPE_DIM = 64
_CANN_SWA_WINDOW = 128


def _merge_bank_lse(
    main: torch.Tensor, main_lse: torch.Tensor, window: torch.Tensor, window_lse: torch.Tensor
) -> torch.Tensor:
    # Update needs a finite LSE on fully padded rows. Give the main bank unit
    # weight there to preserve the reference merge's both-empty behavior.
    both_empty = (main_lse == -torch.inf) & (window_lse == -torch.inf)
    main_lse = main_lse.masked_fill(both_empty, 0)
    merged, _, _ = merge_prefill_chunks(
        [main.flatten(0, -2).float(), window.flatten(0, -2).float()],
        [main_lse.flatten(), window_lse.flatten()],
        None,
        return_lse=False,
    )
    return merged.view_as(main).to(main.dtype)


def sliding_window_indices(positions: torch.Tensor, window: int) -> torch.Tensor:
    offsets = torch.arange(window, dtype=torch.int32, device=positions.device)
    return (positions.to(torch.int32)[:, None] - offsets).clamp_min(-1).unsqueeze(1)


def merge_bank_attention(first_output, first_lse, window_output, window_lse):
    if (
        first_output.shape != window_output.shape
        or first_lse.shape != window_lse.shape
        or first_lse.shape != (*first_output.shape[:-1], 1)
    ):
        raise ValueError("GLM-5.4 bank output and LSE must agree on token and head dimensions")
    first_lse, window_lse = first_lse.float(), window_lse.float()
    first_valid = torch.isfinite(first_lse)
    window_valid = torch.isfinite(window_lse)
    first_weight = (first_lse - window_lse).sigmoid().masked_fill(~window_valid, 1).masked_fill(~first_valid, 0)
    first_output = first_output.float().masked_fill(~first_valid, 0)
    window_output_fp32 = window_output.float().masked_fill(~window_valid, 0)
    return torch.lerp(window_output_fp32, first_output, first_weight).to(window_output.dtype)


def _torch_bank_scores(q_latent, q_rope, latent, rope, mask, scale):
    latent = latent.float().masked_fill(~mask[:, :, None], 0)
    scores = torch.einsum("thd,tkd->thk", q_latent.float(), latent)
    if q_rope.shape[-1]:
        rope = rope.float().masked_fill(~mask[:, :, None], 0)
        scores += torch.einsum("thd,tkd->thk", q_rope.float(), rope)
    return (scores * scale).masked_fill(~mask[:, None, :], -torch.inf), latent


def _torch_bank_state(q_latent, q_rope, latent, rope, mask, scale):
    scores, latent = _torch_bank_scores(q_latent, q_rope, latent, rope, mask, scale)
    if scores.shape[-1] == 0:
        return torch.zeros_like(q_latent), scores.new_full(scores.shape[:2], -torch.inf)
    empty = ~mask.any(dim=-1)[:, None, None]
    scores = scores.masked_fill(empty, 0)
    output = torch.einsum("thk,tkd->thd", scores.softmax(dim=-1), latent)
    return output.to(q_latent.dtype), scores.logsumexp(dim=-1).masked_fill(empty.squeeze(-1), -torch.inf)


def _cann_window_state(q_latent, q_rope, cache, block_table, query_ends, seq_lens, positions, sinks, scale):
    packed = len(cache) == 1
    op = get_cann_sfa_lse_op(packed)
    if op is None:
        return None
    window_start = (positions + 1 - _CANN_SWA_WINDOW).clamp_min(0)
    indices = window_start[:, None] + torch.arange(_CANN_SWA_WINDOW, device=positions.device)
    indices = indices.masked_fill(indices > positions[:, None], -1).to(torch.int32).unsqueeze(1)
    kwargs = dict(
        block_table=block_table,
        actual_seq_lengths_query=query_ends.to(torch.int32),
        actual_seq_lengths_kv=seq_lens.to(torch.int32),
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        sinks=sinks,
        return_softmax_lse=True,
    )
    if packed:
        output, maximum, mass = op(
            torch.cat((q_latent, q_rope), dim=-1), cache[0], cache[0], indices, scale, 2, 2, **kwargs
        )
    else:
        output, maximum, mass = op(
            q_latent.contiguous(),
            cache[0],
            cache[0],
            indices,
            scale,
            query_rope=q_rope.contiguous(),
            key_rope=cache[1],
            **kwargs,
        )
    padding = positions < 0
    lse = maximum.squeeze(0) + mass.squeeze(0).log()
    return output.masked_fill(padding[:, None, None], 0), lse.masked_fill(padding[:, None], -torch.inf)


def two_bank_mla(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    first_cache: tuple[torch.Tensor, ...],
    local_cache: tuple[torch.Tensor, ...],
    first_indices: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    window: int,
    scale: float,
    local_block_table: torch.Tensor | None = None,
    *,
    quant_block_size: int | None = None,
    separate_banks: bool = False,
    window_sinks: torch.Tensor | None = None,
    query_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Torch MLA over indexed first-pass KV and causal second-pass KV.

    Both banks use engine-managed pages and separate logical block tables.
    The local table must retain the windows for every query in this chunk,
    including earlier queries when the chunk is larger than the window.
    """
    num_tokens = q_latent.shape[0]
    if num_tokens == 0:
        return torch.empty_like(q_latent)
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    request_ids = torch.repeat_interleave(
        torch.arange(query_lens.numel(), device=q_latent.device), query_lens, output_size=num_tokens
    )
    if query_positions is None:
        query_positions = (
            seq_lens[request_ids]
            - query_lens[request_ids]
            + torch.arange(num_tokens, device=q_latent.device)
            - query_start_loc[request_ids]
        )
    sparse_positions = first_indices.reshape(num_tokens, -1).long()
    sparse_mask = (sparse_positions >= 0) & (sparse_positions <= query_positions[:, None])

    def gather(cache, positions, table, valid, requests):
        page_size = cache[0].shape[1]
        safe_positions = torch.where(valid, positions, 0).clamp(0, table.shape[1] * page_size - 1)
        pages = table[requests[:, None], safe_positions // page_size].long()
        slots = pages * page_size + safe_positions % page_size
        if quant_block_size is not None and len(cache) == 1:
            (packed,) = cache
            # Index both axes before flattening: physical history can have a zero page stride.
            rows = packed.view(torch.uint8)[pages.clamp_min(0), safe_positions % page_size].reshape(
                *pages.shape, packed.shape[-1]
            )
            latent_dim, rope_dim = q_latent.shape[-1], q_rope.shape[-1]
            latent, rope, scales = rows.split((latent_dim, rope_dim * 2, latent_dim // quant_block_size * 4), dim=-1)
            latent = latent.view(packed.dtype).float().unflatten(-1, (latent_dim // quant_block_size, quant_block_size))
            scales = scales.clone(memory_format=torch.contiguous_format).view(torch.float32)
            rotary = (
                rope.clone(memory_format=torch.contiguous_format).view(torch.bfloat16)
                if rope_dim
                else torch.empty((*rows.shape[:-1], 0), device=rows.device, dtype=torch.bfloat16)
            )
            return (latent * scales.unsqueeze(-1)).flatten(-2), rotary, valid & (pages >= 0)
        latent, rotary = (
            component.reshape(component.shape[0] * page_size, component.shape[-1])[slots] for component in cache
        )
        return latent, rotary, valid

    local_block_table = block_table if local_block_table is None else local_block_table
    window_state = None
    if separate_banks and window_sinks is not None:
        window_state = _cann_window_state(
            q_latent,
            q_rope,
            local_cache,
            local_block_table,
            query_start_loc[1:],
            seq_lens,
            query_positions,
            window_sinks,
            scale,
        )
    if window_state is None:
        local_positions = query_positions[:, None] - torch.arange(window - 1, -1, -1, device=q_latent.device)
        local_mask = local_positions >= 0
    output = torch.empty_like(q_latent)
    # The gathered KV workspace is bounded independently of the prefill chunk.
    for start in range(0, num_tokens, _REFERENCE_QUERY_TILE):
        tile = slice(start, start + _REFERENCE_QUERY_TILE)
        requests = request_ids[tile]
        sparse_latent, sparse_rope, sparse_valid = gather(
            first_cache, sparse_positions[tile], block_table, sparse_mask[tile], requests
        )
        if window_state is None:
            local_latent, local_rope, local_valid = gather(
                local_cache, local_positions[tile], local_block_table, local_mask[tile], requests
            )
        if separate_banks:
            main, main_lse = _torch_bank_state(
                q_latent[tile], q_rope[tile], sparse_latent, sparse_rope, sparse_valid, scale
            )
            if window_state is None:
                local, local_lse = _torch_bank_state(
                    q_latent[tile], q_rope[tile], local_latent, local_rope, local_valid, scale
                )
            else:
                local, local_lse = window_state[0][tile], window_state[1][tile]
            output[tile] = _merge_bank_lse(main, main_lse, local, local_lse)
        else:
            scores, latent = _torch_bank_scores(
                q_latent[tile],
                q_rope[tile],
                torch.cat((sparse_latent, local_latent), dim=1),
                torch.cat((sparse_rope, local_rope), dim=1),
                torch.cat((sparse_valid, local_valid), dim=1),
                scale,
            )
            # Same-position entries from different passes are separate softmax terms.
            output[tile] = torch.einsum("thk,tkd->thd", scores.softmax(dim=-1), latent)
    return output


def _scale_window_slots(slots: torch.Tensor, page: int, stride: int) -> torch.Tensor:
    return torch.where(slots >= 0, slots // page * (page * stride) + slots % page, -1)


class LoopAttentionImpl:
    """Slot-local execution with projections prepared by the first-cycle owner."""

    forward = AscendSFAImpl.forward

    # Bind ordinary preprocessing to this slot so Window writes cannot
    # dispatch into the source's HiSparse Main-cache hooks.
    preprocess_kv_reuse = AscendSFAImpl.preprocess_kv_reuse
    exec_kv = AscendSFAImpl.exec_kv
    _exec_kv_local = AscendSFAImpl._exec_kv_local
    _finish_native_qkv = AscendSFAImpl._finish_native_qkv
    _store_packed_kv_cache = AscendSFAImpl._store_packed_kv_cache
    _sfa_preprocess_prolog_v3 = AscendSFAImpl._sfa_preprocess_prolog_v3
    _sync_pcp_kv_cache = AscendSFAImpl._sync_pcp_kv_cache

    def __init__(self, cache):
        self._cache_ref = weakref.ref(cache)
        self.layer_name = cache.layer_name
        self.position_rope = None
        self.skip_topk = True
        self.has_indexer = False
        self.indexer = None

    def __getattr__(self, name):
        return getattr(self._cache_ref()._source_ref().impl, name)

    def _has_pcp_prefill_for_o_proj(self, attn_metadata):
        source = self._cache_ref()._source_ref()
        # The replicated window has no DCP context. Match the main attention
        # route on every PCP rank, including ranks with no local queries.
        if isinstance(source.impl, AscendSFADCPImpl):
            attn_metadata = get_forward_context().attn_metadata[source.layer_name]
        return source.impl._has_pcp_prefill_for_o_proj(attn_metadata)

    def _forward_impl(self, layer_name, hidden_states, kv_cache, attn_metadata, output):
        if attn_metadata is None:
            return output.zero_()
        cache = self._cache_ref()
        source = cache._source_ref()
        metadata = copy(get_forward_context().attn_metadata[source.layer_name])
        metadata.cos, metadata.sin = attn_metadata.cos, attn_metadata.sin
        return cache.attend(hidden_states, source.kv_cache, metadata, output)


class LoopAttention(nn.Module):
    def __init__(self, source, prefix, window, vllm_config):
        super().__init__()
        original = source.mla_attn
        wrapper = type(original).__new__(type(original))
        nn.Module.__init__(wrapper)
        wrapper.hidden_size = original.hidden_size
        wrapper.output_token_shard_size = original.output_token_shard_size
        wrapper.prefix = prefix
        wrapper.mla_attn = LoopKVCache(original.mla_attn, f"{prefix}.attn", window, vllm_config)
        wrapper.skip_topk = True
        self.mla_attn = wrapper
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate loop attention: {prefix}")
        context[prefix] = wrapper

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        return self.mla_attn(positions, hidden_states)


class Glm54WindowSFABackend(AscendSFABackend):
    @staticmethod
    def get_builder_cls():
        # The replicated window uses global page IDs and slots on every rank.
        return AscendSFAMetadataBuilder


class LoopKVCache(AscendMLAAttention):
    """An independently managed window cache for a later loop pass."""

    def __init__(self, source: AscendMLAAttention, prefix: str, window: int, vllm_config):
        nn.Module.__init__(self)
        self._source_ref = weakref.ref(source)
        self.layer_name = prefix
        self.kv_cache = torch.tensor([])
        self.hisparse_cache = None
        source.impl.has_kv_reuse_cache = True
        self.impl = LoopAttentionImpl(self)
        self.window = window
        self.window_sinks: torch.Tensor | None = None
        self.hisparse_block_stride = 1
        self.saved_physical_indices = None
        self.use_hisparse = getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None
        if self.use_hisparse:
            source.impl.on_hisparse_decode_selected = self.save_physical_topk
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate loop cache: {prefix}")
        context[prefix] = self

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            source = self._source_ref()
            if source is None:
                raise RuntimeError("Loop cache outlived its physical layer") from None
            return getattr(source, name)

    def get_attn_backend(self):
        source = self._source_ref()
        if self.use_hisparse or isinstance(source.impl, AscendSFADCPImpl):
            return Glm54WindowSFABackend
        return source.get_attn_backend()

    def get_kv_cache_spec(self, vllm_config):
        layer = self._source_ref()
        return self._window_spec(layer, layer.get_kv_cache_spec(vllm_config))

    def _window_spec(self, layer, source):
        return Glm54WindowCacheSpec(
            block_size=source.block_size,
            num_kv_heads=source.num_kv_heads,
            head_size=source.head_size,
            dtype=source.dtype,
            cache_dtype_str=source.cache_dtype_str,
            sliding_window=self.window,
            uses_packed_sfa_main_cache=self.use_hisparse or getattr(source, "uses_packed_sfa_main_cache", False),
            block_stride_alignment=source.block_size * source.head_size if self.use_hisparse else None,
            dcp_sharded=False,
            source_layer_index=extract_layer_index(layer.layer_name),
        )

    def get_kv_cache_config(self, vllm_config):
        from vllm_ascend.core.kv_cache_compat import legacy_manager_config

        layer = self._source_ref()
        source = layer.get_kv_cache_config(vllm_config)
        spec = self._window_spec(layer, source.spec)
        return replace(source, manager_config=legacy_manager_config(spec), spec=spec)

    def process_weights_after_loading(self, act_dtype=None):
        # The physical layer owns projection weights and their postprocessing.
        pass

    def save_physical_topk(self, indices: torch.Tensor, mapped: bool) -> None:
        self.saved_physical_indices = (indices.clone(), mapped)

    def _hisparse_main(self, impl, q, rope, indices, metadata, positions):
        # Reuse the first pass's resolution. Resolving twice would advance
        # HiSparse residency twice and could evict the selected rows.
        decode = min(metadata.num_decode_tokens, len(q))
        parts = []
        selection, self.saved_physical_indices = self.saved_physical_indices, None
        if decode:
            if selection is None or selection[0].shape[0] != decode:
                raise RuntimeError("GLM-5.4 missing first-pass HiSparse selection")
            physical, mapped = selection
            cache = impl.index_group.physical_kv_cache(impl.index_group_index)
            parts.append(
                impl._c8_physical_attention(
                    q[:decode], rope[:decode], cache, physical, indices_are_mapped=mapped, return_lse=True
                )
            )
        if metadata.num_prefills:
            selected = indices[decode:].flatten(1)
            selected = selected.masked_fill(selected > positions[decode:, None], -1)
            if metadata.prefill_valid_token_mask is not None:
                selected = torch.where(metadata.prefill_valid_token_mask[decode : len(q)], selected, -1)
            cache, table, requests = impl._stage_prefill_rows(metadata)
            physical = impl._map_prefill_rows(selected, metadata, table, requests)
            parts.append(impl._c8_physical_attention(q[decode:], rope[decode:], cache, physical, return_lse=True))
        outputs = [out for out, _, _ in parts]
        lses = [sfa_softmax_lse(maximum, mass) for _, maximum, mass in parts]
        if not outputs:
            return torch.zeros_like(q), q.new_full((*q.shape[:-1], 1), -torch.inf, dtype=torch.float32)
        if len(outputs) == 1:
            return outputs[0], lses[0]
        return torch.cat(outputs), torch.cat(lses)

    def _attend_cp(self, impl, q_latent, q_rope, main_cache, metadata, window_metadata):
        # PCP rows can be discontiguous within a request. Use their absolute
        # positions for both causal masks, never a right-aligned local prefix.
        rows = q_latent.shape[0]
        positions = window_metadata.positions[:rows]
        indices = impl._get_indexcache_topk_indices(rows)

        def replicated_bank(cache, selected, bank_metadata):
            if cache[0].dtype in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2):
                tile = impl.sfa_qsfa_tile_size
                selected = torch.nn.functional.pad(selected, (0, -selected.shape[-1] % tile), value=-1)
            output, maximum, mass = DeviceOperator.execute_sparse_flash_attention_process(
                impl,
                q_latent,
                q_rope,
                cache,
                selected,
                bank_metadata,
                bank_metadata.cum_query_lens,
                bank_metadata.seq_lens,
                block_table=bank_metadata.block_table,
                sparse_mode=0,
                return_lse=True,
            )
            return output, sfa_softmax_lse(maximum, mass)

        if getattr(self, "use_hisparse", False):
            main, main_lse = self._hisparse_main(impl, q_latent, q_rope, indices, metadata, positions)
        elif isinstance(impl, AscendSFADCPImpl):
            # DCP owns index remapping and combines the main bank across
            # ranks. The replicated window must enter the softmax only once.
            main, main_lse = impl._execute_sparse_flash_attention_process(
                q_latent,
                q_rope,
                main_cache,
                indices,
                metadata,
                metadata.cum_query_lens,
                metadata.seq_lens,
                return_lse=True,
            )
        else:
            selected = indices.masked_fill(indices > positions[:, None, None], -1)
            if main_cache[0].dtype in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2):
                from vllm_ascend.hisparse.c8 import compact_c8_indices

                selected = compact_c8_indices(selected.reshape(rows, -1)).unsqueeze(1)
            main, main_lse = replicated_bank(main_cache, selected, metadata)

        window, window_lse = replicated_bank(
            self.kv_cache, sliding_window_indices(positions, self.window), window_metadata
        )
        return merge_bank_attention(main, main_lse, window, window_lse)

    def _get_window_sinks(self, q_latent, q_rope, quant_block_size):
        packed = len(self.kv_cache) == 1
        if (
            q_latent.device.type != "npu"
            or get_ascend_device_type() != AscendDeviceType.A5
            or self.window != _CANN_SWA_WINDOW
            or self.kv_cache[0].shape[1] != _CANN_SWA_WINDOW
            or q_latent.shape[-1] != _FUSED_LATENT_DIM
            or q_rope.shape[-1] != _FUSED_ROPE_DIM
            or (packed and (self.kv_cache[0].dtype != torch.float8_e4m3fn or quant_block_size != SFA_QSFA_TILE_SIZE))
            or get_cann_sfa_lse_op(packed) is None
        ):
            return None
        if self.window_sinks is None:
            # A noncontributing sink selects ACLNN V2 for packed KV. Keep it alive across ACLGraph replays.
            self.window_sinks = q_latent.new_full((q_latent.shape[1],), -torch.inf, dtype=torch.float32)
        return self.window_sinks

    def attend(self, hidden_states, main_cache, metadata, output):
        wait_for_kv_layer_from_connector(self.layer_name)
        result = self._attend(hidden_states, main_cache, metadata, output)
        window_caches = [self.kv_cache] if isinstance(self.kv_cache, torch.Tensor) else list(self.kv_cache)
        maybe_save_kv_layer_to_connector(self.layer_name, window_caches)
        return result

    def _attend(self, hidden_states, main_cache, metadata, output):
        impl = self._source_ref().impl
        graph = getattr(metadata, "glm54_decode_graph", False)
        num_tokens = metadata.num_input_tokens if graph else metadata.num_actual_tokens
        gather_kv = needs_pcp_kv_gather(metadata, impl.is_pcp_decode_sharded)
        input_tokens = metadata.num_input_tokens if gather_kv else num_tokens
        if input_tokens == 0:
            return output.zero_()
        local_metadata = get_forward_context().attn_metadata[self.layer_name]
        slots = (
            impl._get_sfa_kv_slot_mapping(local_metadata) if gather_kv else local_metadata.slot_mapping[:input_tokens]
        )
        cos, sin = metadata.cos[:input_tokens], metadata.sin[:input_tokens]
        local_cache = self.kv_cache
        prolog = impl
        hisparse = getattr(self, "use_hisparse", False)
        if hisparse:
            prolog = self.impl
            if self.hisparse_block_stride != 1:
                local_metadata = copy(local_metadata)
                local_metadata.block_table = local_metadata.block_table * self.hisparse_block_stride
                slots = _scale_window_slots(slots, local_cache[0].shape[1], self.hisparse_block_stride)
            if graph:
                slots = slots.masked_fill(
                    torch.arange(input_tokens, device=slots.device) >= metadata.query_start_loc[-1:], -1
                )
        q_latent, q_rope = prolog.preprocess_kv_reuse(
            hidden_states[:input_tokens],
            cos,
            sin,
            target_cache=local_cache,
            slot_mapping=slots,
            attn_metadata=local_metadata,
        )
        impl._prefetch_o_proj_in_preprocess()
        if isinstance(impl, AscendSFADCPImpl) and metadata.dcp_context.kv_gather_block_ids is not None:
            # Pass 1 consumed its gather. Supply the main history again on every
            # PCP rank, including ranks that will skip local window attention.
            impl._record_dcp_kv_gather_context(main_cache, metadata)
        # DCP must finish the history gather before launching the weight
        # collective. Empty query ranks must join it before returning too.
        impl._prefetch_o_proj_before_attention(metadata)
        if num_tokens == 0:
            latent_output = torch.zeros_like(q_latent)
            impl._finalize_o_proj(impl._v_up_proj(latent_output), output[:input_tokens])
            output[input_tokens:].zero_()
            return output
        indices = impl.topk_indices_buffer
        assert indices is not None
        q_latent, q_rope = q_latent[:num_tokens], q_rope[:num_tokens]
        first_indices = indices[:num_tokens]
        quant_block_size = impl.sfa_qsfa_tile_size if impl.uses_packed_sfa_main_cache else None
        if isinstance(impl, AscendSFADCPImpl) or metadata.pcp_partitioned or graph or hisparse:
            latent_output = self._attend_cp(impl, q_latent, q_rope, main_cache, metadata, local_metadata)
            if graph:
                latent_output.masked_fill_(local_metadata.positions[:num_tokens, None, None] < 0, 0)
        elif (
            impl.enable_sparse_sfa_c8
            and main_cache[0].dtype == torch.int8
            and (q_latent.shape[-1], q_rope.shape[-1]) == (_FUSED_LATENT_DIM, _FUSED_ROPE_DIM)
        ):
            from vllm_ascend.models.glm54.attention import two_bank_mla_quant

            latent_output = two_bank_mla_quant(
                q_latent,
                q_rope,
                main_cache,
                self.kv_cache,
                first_indices,
                metadata.block_table,
                metadata.query_start_loc,
                metadata.seq_lens,
                self.window,
                impl.scale,
                local_block_table=local_metadata.block_table,
                quant_block_size=quant_block_size,
                sfa_impl=impl,
            )
        else:
            sinks = self._get_window_sinks(q_latent, q_rope, quant_block_size)
            latent_output = two_bank_mla(
                q_latent,
                q_rope,
                main_cache,
                local_cache,
                first_indices,
                metadata.block_table,
                metadata.query_start_loc,
                metadata.seq_lens,
                self.window,
                impl.scale,
                local_block_table=local_metadata.block_table,
                quant_block_size=quant_block_size,
                separate_banks=True,
                window_sinks=sinks,
            )
        if input_tokens > num_tokens:
            latent_output = torch.nn.functional.pad(latent_output, (0, 0, 0, 0, 0, input_tokens - num_tokens))
        impl._finalize_o_proj(impl._v_up_proj(latent_output), output[:input_tokens])
        output[input_tokens:].zero_()
        return output
