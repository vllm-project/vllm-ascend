# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend, AscendHiSparseIndexerMetadataBuilder
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.attention.utils import merge_prefill_chunks
from vllm_ascend.hisparse.c8 import (
    c8_storage_view,
    compact_c8_indices,
    map_c8_physical_indices,
    physical_slot_tables,
    scaled_window_table,
)
from vllm_ascend.models.glm54.attention import _Glm54IndexerMixin, _Glm54RoPEMixin, _merge_banks


class Glm54HiSparseIndexerMetadataBuilder(_Glm54RoPEMixin, AscendHiSparseIndexerMetadataBuilder):
    pass


class Glm54HiSparseIndexerBackend(_Glm54IndexerMixin, AscendHiSparseIndexerBackend):
    @staticmethod
    def get_builder_cls():
        return Glm54HiSparseIndexerMetadataBuilder


class Glm54HiSparseMetadataBuilder(_Glm54RoPEMixin, AscendHiSparseMetadataBuilder):
    pass


class Glm54HiSparseSFABackend(AscendSFABackend):
    @staticmethod
    def get_builder_cls():
        return Glm54HiSparseMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return AscendHiSparseImpl


def two_bank_mla_hisparse(
    q_latent,
    q_rope,
    first_cache,
    local_cache,
    first_indices,
    block_table,
    query_start_loc,
    seq_lens,
    window,
    scale,
    local_block_table=None,
    *,
    quant_block_size,
    sfa_impl,
    metadata,
    physical_selection,
):
    """Read Main through its existing HiSparse owner and Window through HMA.

    Decode reuses the completed first-pass residency decision. Prefill stages
    one layer at a time using Core's original Host/Resident source plan.
    Neither path writes Main or advances its index-group swap state again.
    """
    from vllm_ascend.device.device_op import DeviceOperator

    tokens = q_latent.shape[0]
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    requests = torch.repeat_interleave(
        torch.arange(query_lens.numel(), device=q_latent.device), query_lens, output_size=tokens
    )
    positions = seq_lens[requests] - query_lens[requests] + torch.arange(tokens, device=q_latent.device)
    positions = positions - query_start_loc[requests]
    selected = first_indices.reshape(tokens, -1)
    selected = selected.masked_fill((selected < 0) | (selected > positions[:, None]), -1)
    local = positions[:, None] - torch.arange(window - 1, -1, -1, device=q_latent.device)
    local = compact_c8_indices(local.masked_fill(local < 0, -1).to(torch.int32))
    local = F.pad(local, (0, -local.shape[-1] % quant_block_size), value=-1).unsqueeze(1)
    local_result = DeviceOperator.execute_sparse_flash_attention_process(
        sfa_impl,
        q_latent,
        q_rope,
        local_cache,
        local,
        metadata,
        query_start_loc[1:],
        seq_lens,
        block_table=local_block_table,
        sparse_mode=0,
        return_lse=True,
        packed_query=torch.cat((q_latent, q_rope), dim=-1),
    )
    decode = metadata.num_decode_tokens
    results = []
    if decode:
        if physical_selection is None or physical_selection[1].shape[0] != decode:
            raise RuntimeError("Loop decode requires its first-pass HiSparse physical selection")
        history, indices, mapped = physical_selection
        results.append(
            sfa_impl._c8_physical_attention(
                q_latent[:decode],
                q_rope[:decode],
                history,
                indices,
                indices_are_mapped=mapped,
                return_lse=True,
            )
        )
    if metadata.num_prefills:
        indices = selected[decode:]
        if metadata.prefill_valid_token_mask is not None:
            indices = torch.where(metadata.prefill_valid_token_mask[decode:tokens], indices, -1)
        staged, physical = sfa_impl._stage_prefill_topk(indices, metadata)
        results.append(
            sfa_impl._c8_physical_attention(q_latent[decode:], q_rope[decode:], staged, physical, return_lse=True)
        )
    if not results:
        return torch.zeros_like(q_latent)
    first = tuple(torch.cat(parts, dim=axis) for parts, axis in zip(zip(*results), (0, 1, 1)))
    return _merge_banks(first, local_result, query_start_loc[1:])


_REFERENCE_QUERY_TILE = 64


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


def _hisparse_two_bank_batches(impl, q_latent, q_rope, logical, metadata, window_cache, window_table, window):
    num_tokens = q_latent.shape[0]
    num_decode = min(metadata.num_decode_tokens, num_tokens)
    num_decodes = metadata.num_decodes
    query_positions = metadata.positions[:num_tokens] if metadata.pcp_partitioned else None
    window_bank = (window_cache.unsqueeze(2),)

    def prepare(history, indices, tokens, requests, history_table=None, *, indices_are_mapped=False):
        local_table = window_table[requests]
        starts = metadata.query_start_loc[requests.start : requests.stop + 1]
        lengths = metadata.seq_lens[requests]
        positions = query_positions[tokens] if query_positions is not None else None
        if history_table is None:
            history, block, stride, capacity = c8_storage_view(history)
            if not indices_are_mapped:
                indices = map_c8_physical_indices(indices, block, stride, capacity)
            page_size = window_cache.shape[1]
            history_bank = (history.unsqueeze(1).expand(-1, page_size, -1, -1),)
            cache = (
                get_forward_context().additional_kwargs.setdefault("glm54_window_tables", {})
                if is_forward_context_available()
                else None
            )
            indices, history_table, local_table, starts, lengths = physical_slot_tables(
                indices, local_table, starts, lengths, positions, page_size, window, step_cache=cache
            )
            positions = None
        else:
            if tokens.start:
                starts = starts - tokens.start
            history_bank = (history.unsqueeze(2),)
        return (q_latent[tokens], q_rope[tokens], history_bank, window_bank, indices, history_table, starts, lengths), (
            local_table,
            positions,
        )

    if num_decode:
        if impl._loop_decode_kv is None:
            raise RuntimeError("GLM-5.4 Loop2 requires Loop1's physical decode rows")
        history, physical, mapped = impl._loop_decode_kv
        # Every later cycle reuses this view until the next source forward clears it.
        yield prepare(
            history,
            physical[:num_decode],
            slice(0, num_decode),
            slice(0, num_decodes),
            indices_are_mapped=mapped,
        )
    if num_decode < num_tokens:
        # Staging replaces logical positions with physical slots. Apply causality
        # before that conversion, while a comparison with the query is meaningful.
        indices = logical[num_decode:num_tokens]
        if query_positions is not None:
            positions = query_positions[num_decode:]
        else:
            requests = metadata.req_id_per_token[num_decode:num_tokens].long()
            positions = metadata.seq_lens[requests] - metadata.query_start_loc[requests + 1]
            positions = positions + torch.arange(num_decode, num_tokens, device=indices.device)
        invalid = indices > positions[:, None]
        if metadata.prefill_valid_token_mask is not None:
            invalid = invalid | ~metadata.prefill_valid_token_mask[num_decode:num_tokens]
        indices = indices.masked_fill(invalid, -1)
        resident = impl._c8_resident_prefill_view(metadata)
        if resident is None:
            history, indices = impl._stage_prefill_topk(indices, metadata)
            history_table = None
        else:
            history, history_table = resident
        yield prepare(
            history,
            indices,
            slice(num_decode, num_tokens),
            slice(num_decodes, metadata.seq_lens.shape[0]),
            history_table,
        )


def _run_two_bank_attention(batches, window, scale, quant_block_size):
    outputs = [
        two_bank_mla(
            *args,
            window,
            scale,
            local_block_table=table,
            query_positions=positions,
            quant_block_size=quant_block_size,
            separate_banks=True,
        )
        for args, (table, positions) in batches
    ]
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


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
        local_latent, local_rope, local_valid = gather(
            local_cache, local_positions[tile], local_block_table, local_mask[tile], requests
        )
        if separate_banks:
            main, main_lse = _torch_bank_state(
                q_latent[tile], q_rope[tile], sparse_latent, sparse_rope, sparse_valid, scale
            )
            local, local_lse = _torch_bank_state(
                q_latent[tile], q_rope[tile], local_latent, local_rope, local_valid, scale
            )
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


class HiSparseLoopAttentionImpl:
    """Consume the first pass selection without writing through its Host cache."""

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
        impl = self.source.impl
        context = get_forward_context()
        metadata = context.attn_metadata[self.source.layer_name]
        count = attn_metadata.num_actual_tokens
        slots = attn_metadata.slot_mapping[:count]
        table = attn_metadata.block_table
        stride = self.block_stride
        if stride != 1:
            page = kv_cache[0].shape[1]
            slots = torch.where(slots >= 0, slots // page * (page * stride) + slots % page, -1)
            table = scaled_window_table(table, stride, context.additional_kwargs.setdefault("glm54_window_tables", {}))

        def attend(q_latent, q_rope, indices):
            if impl.c8_cache_dtype == torch.int8:
                return two_bank_mla_hisparse(
                    q_latent,
                    q_rope,
                    self.source.kv_cache,
                    kv_cache,
                    indices,
                    metadata.block_table,
                    metadata.query_start_loc,
                    metadata.seq_lens,
                    self.window,
                    impl.scale,
                    local_block_table=table,
                    quant_block_size=impl.sfa_qsfa_tile_size,
                    sfa_impl=impl,
                    metadata=metadata,
                    physical_selection=impl._loop_decode_kv,
                )
            packed = kv_cache[0].squeeze(2)
            batches = _hisparse_two_bank_batches(impl, q_latent, q_rope, indices, metadata, packed, table, self.window)
            return _run_two_bank_attention(batches, self.window, impl.scale, impl.sfa_qsfa_tile_size)

        return impl.forward_window(
            hidden_states, kv_cache, attn_metadata, output, main_metadata=metadata, slots=slots, attend=attend
        )
