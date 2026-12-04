# SPDX-License-Identifier: Apache-2.0
"""HY4 eager Prefill batch preparation and greedy sampling."""

from typing import NamedTuple

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.block_table import _load_ptr
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_ascend.models.hy_v4_flash.rope import has_prefill_rope_row, prefill_rope_position
from vllm_ascend.ops.triton.block_table.compute_slot_mappings import _slots_from_positions
from vllm_ascend.ops.triton.hy4_vocab_lookup import rank_local_vocab_index


@triton.jit
def _prepare_prefill_row(
    row,
    input_ids,
    positions,
    seq_lens,
    logits_indices,
    next_tokens,
    history,
    mapping,
    starts,
    all_ids,
    prefill_lens,
    num_computed,
    rope_positions,
    rope_source,
    rope_delta,
    rope_linear,
    vocab_indices,
    VOCAB_START: tl.constexpr,
    VOCAB_END: tl.constexpr,
    ADDED_START: tl.constexpr,
    ADDED_END: tl.constexpr,
    ADDED_LOCAL: tl.constexpr,
    VOCAB_PAD: tl.constexpr,
    ROPE_DIMS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    ROPE_SOURCE_STRIDE: tl.constexpr,
    ALL_STRIDE: tl.constexpr,
    NEXT_STRIDE: tl.constexpr,
    LOOKAHEAD: tl.constexpr,
    LOOKAHEAD_BLOCK: tl.constexpr,
    REQS: tl.constexpr,
    MAX_REQS: tl.constexpr,
    BLOCK: tl.constexpr,
    DEPTH: tl.constexpr,
    HISTORY_BLOCK: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK)
    if row == REQS:
        tail = row + lanes
        tl.store(seq_lens + tail, 0, tail < MAX_REQS)
    else:
        req = tl.load(mapping + row)
        start = tl.load(starts + row)
        end = tl.load(starts + row + 1)
        computed = tl.load(num_computed + req)
        prompt_end = tl.load(prefill_lens + req)
        seq_len = computed + end - start
        req_ids = all_ids + req.to(tl.int64) * ALL_STRIDE
        if ROPE_DIMS:
            delta = tl.load(rope_delta + req)
            use_rope_table = has_prefill_rope_row(rope_linear, req, computed < prompt_end)
            rope_row = rope_source + req.to(tl.int64) * ROPE_DIMS * ROPE_SOURCE_STRIDE
        for offset in range(0, end - start, BLOCK):
            lane = offset + lanes
            mask = start + lane < end
            token = tl.load(req_ids + computed + lane, mask=mask)
            tl.store(input_ids + start + lane, token, mask)
            if VOCAB_PAD >= 0:
                rank_index, _ = rank_local_vocab_index(
                    token,
                    VOCAB_START,
                    VOCAB_END,
                    ADDED_START,
                    ADDED_END,
                    ADDED_LOCAL,
                    VOCAB_PAD,
                )
                tl.store(vocab_indices + start + lane, rank_index, mask)
            tl.store(positions + start + lane, computed + lane, mask)
            if ROPE_DIMS:
                for dim in tl.static_range(ROPE_DIMS):
                    pos = prefill_rope_position(
                        rope_row + dim * ROPE_SOURCE_STRIDE, computed + lane, delta, mask, use_rope_table
                    )
                    tl.store(rope_positions + dim * ROPE_STRIDE + start + lane, pos, mask)
        tl.store(seq_lens + row, seq_len)
        tl.store(logits_indices + row, end - 1)
        lookahead = tl.arange(0, LOOKAHEAD_BLOCK)
        token = tl.load(req_ids + seq_len + lookahead, (lookahead < LOOKAHEAD) & (seq_len + lookahead < prompt_end), 0)
        tl.store(next_tokens + lookahead * NEXT_STRIDE + req, token, lookahead < LOOKAHEAD)
        if DEPTH:
            previous = tl.arange(0, HISTORY_BLOCK)
            past = computed - 1 - previous
            token = tl.load(req_ids + tl.maximum(past, 0), (previous < DEPTH) & (past >= 0), -1)
            tl.store(history + row * DEPTH + previous, token, previous < DEPTH)


@triton.jit
def _hy4_prepare_prefill_kernel(
    input_ids,
    positions,
    seq_lens,
    logits_indices,
    next_tokens,
    history,
    mapping,
    starts,
    all_ids,
    prefill_lens,
    num_computed,
    ALL_STRIDE: tl.constexpr,
    NEXT_STRIDE: tl.constexpr,
    LOOKAHEAD: tl.constexpr,
    LOOKAHEAD_BLOCK: tl.constexpr,
    REQS: tl.constexpr,
    MAX_REQS: tl.constexpr,
    BLOCK: tl.constexpr,
    DEPTH: tl.constexpr,
    HISTORY_BLOCK: tl.constexpr,
):
    _prepare_prefill_row(
        tl.program_id(0),
        input_ids,
        positions,
        seq_lens,
        logits_indices,
        next_tokens,
        history,
        mapping,
        starts,
        all_ids,
        prefill_lens,
        num_computed,
        None,
        None,
        None,
        None,
        None,  # vocab_indices
        0,
        0,
        0,
        0,
        0,
        -1,
        0,
        0,
        0,
        ALL_STRIDE,
        NEXT_STRIDE,
        LOOKAHEAD,
        LOOKAHEAD_BLOCK,
        REQS,
        MAX_REQS,
        BLOCK,
        DEPTH,
        HISTORY_BLOCK,
    )


@triton.jit
def _gather_prefill_block_table(
    group,
    row,
    mapping,
    source_tables,
    batch_tables,
    strides,
    num_blocks,
    window_reach,
    block_sizes,
    num_computed,
    NUM_BLOCKS_STRIDE: tl.constexpr,
    REQS: tl.constexpr,
    MASK_SWA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # vLLM BlockTables gather, expressed without early returns so Ascend
    # Triton can inline it into the entry kernel.
    stride = tl.load(strides + group)
    target = _load_ptr(batch_tables + group, tl.int32) + row * stride
    lanes = tl.arange(0, BLOCK)
    if row >= REQS:
        for pad_start in tl.range(0, stride, BLOCK):
            pad_offsets = pad_start + lanes
            tl.store(target + pad_offsets, 0, pad_offsets < stride)
    else:
        req = tl.load(mapping + row)
        count = tl.load(num_blocks + group * NUM_BLOCKS_STRIDE + req)
        source = _load_ptr(source_tables + group, tl.int32) + req * stride
        masked_blocks = 0
        if MASK_SWA:
            reach = tl.load(window_reach + group)
            first_pos = tl.load(num_computed + req)
            block_size = tl.load(block_sizes + group)
            masked_blocks = tl.where(reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0)
        for i in tl.range(0, count, BLOCK):
            offsets = i + lanes
            values = tl.load(source + offsets, (offsets >= masked_blocks) & (offsets < count), other=0)
            tl.store(target + offsets, values, offsets < count)


@triton.jit
def _prefill_slot_mappings(
    group,
    row,
    mapping,
    starts,
    num_computed,
    source_tables,
    table_strides,
    block_sizes,
    slot_mappings,
    slot_mapping_enabled,
    REQS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SLOT_CAPACITY: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK: tl.constexpr,
    SLOT_WINDOW: tl.constexpr,
):
    slots = slot_mappings + group * SLOT_STRIDE
    lanes = tl.arange(0, BLOCK)
    if row == tl.num_programs(1) - 1:
        start = tl.load(starts + REQS)
        for i in range(start, SLOT_CAPACITY, BLOCK):
            tl.store(slots + i + lanes, PAD_ID, i + lanes < SLOT_CAPACITY)
    else:
        start = tl.load(starts + row)
        end = tl.load(starts + row + 1)
        if tl.load(slot_mapping_enabled + group):
            req = tl.load(mapping + row)
            real = req >= 0
            # Positions for this row are produced by a different program in the same launch.
            first = tl.load(num_computed + req, mask=real, other=0).to(tl.int32)
            stride = tl.load(table_strides + group)
            table = _load_ptr(source_tables + group, tl.int32) + req * stride
            size = tl.load(block_sizes + group)
            window = tl.arange(0, SLOT_WINDOW)
            for i in range(start, end, BLOCK):
                offset = i + lanes
                valid = offset < end
                slot = _slots_from_positions(table, stride, size, first + offset - start, valid, True, real, window)
                tl.store(slots + offset, tl.where(real, slot, PAD_ID), valid)
        else:
            # Circular-buffer groups have state slots rather than token-position block tables.
            for i in range(start, end, BLOCK):
                tl.store(slots + i + lanes, PAD_ID, i + lanes < end)


@triton.jit
def _hy4_prepare_prefill_entry_kernel(
    input_ids,
    positions,
    seq_lens,
    logits_indices,
    next_tokens,
    history,
    mapping,
    starts,
    all_ids,
    prefill_lens,
    num_computed,
    source_tables,
    batch_tables,
    table_strides,
    num_blocks,
    window_reach,
    block_sizes,
    slot_mappings,
    slot_mapping_enabled,
    rope_positions,
    rope_source,
    rope_delta,
    rope_linear,
    vocab_indices,
    VOCAB_START: tl.constexpr,
    VOCAB_END: tl.constexpr,
    ADDED_START: tl.constexpr,
    ADDED_END: tl.constexpr,
    ADDED_LOCAL: tl.constexpr,
    VOCAB_PAD: tl.constexpr,
    ROPE_DIMS: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    ROPE_SOURCE_STRIDE: tl.constexpr,
    GATHER_ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    NUM_BLOCKS_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SLOT_CAPACITY: tl.constexpr,
    SLOT_WINDOW: tl.constexpr,
    MASK_SWA: tl.constexpr,
    PAD_ID: tl.constexpr,
    ALL_STRIDE: tl.constexpr,
    NEXT_STRIDE: tl.constexpr,
    LOOKAHEAD: tl.constexpr,
    LOOKAHEAD_BLOCK: tl.constexpr,
    REQS: tl.constexpr,
    MAX_REQS: tl.constexpr,
    BLOCK: tl.constexpr,
    DEPTH: tl.constexpr,
    HISTORY_BLOCK: tl.constexpr,
):
    # The extra grid group prepares token inputs once. KV groups gather their own tables and slots.
    group = tl.program_id(0)
    row = tl.program_id(1)
    if group == GROUPS:
        if row <= REQS:
            _prepare_prefill_row(
                row,
                input_ids,
                positions,
                seq_lens,
                logits_indices,
                next_tokens,
                history,
                mapping,
                starts,
                all_ids,
                prefill_lens,
                num_computed,
                rope_positions,
                rope_source,
                rope_delta,
                rope_linear,
                vocab_indices,
                VOCAB_START,
                VOCAB_END,
                ADDED_START,
                ADDED_END,
                ADDED_LOCAL,
                VOCAB_PAD,
                ROPE_DIMS,
                ROPE_STRIDE,
                ROPE_SOURCE_STRIDE,
                ALL_STRIDE,
                NEXT_STRIDE,
                LOOKAHEAD,
                LOOKAHEAD_BLOCK,
                REQS,
                MAX_REQS,
                BLOCK,
                DEPTH,
                HISTORY_BLOCK,
            )
    else:
        if row < GATHER_ROWS:
            _gather_prefill_block_table(
                group,
                row,
                mapping,
                source_tables,
                batch_tables,
                table_strides,
                num_blocks,
                window_reach,
                block_sizes,
                num_computed,
                NUM_BLOCKS_STRIDE,
                REQS,
                MASK_SWA,
                BLOCK,
            )
        if row < REQS or row == tl.num_programs(1) - 1:
            _prefill_slot_mappings(
                group,
                row,
                mapping,
                starts,
                num_computed,
                source_tables,
                table_strides,
                block_sizes,
                slot_mappings,
                slot_mapping_enabled,
                REQS,
                SLOT_STRIDE,
                SLOT_CAPACITY,
                PAD_ID,
                BLOCK,
                SLOT_WINDOW,
            )


def prepare_hy4_prefill_inputs(
    buffers,
    states,
    idx_mapping,
    query_starts,
    *,
    lookback_depth=0,
    tables=None,
    num_tokens=0,
    rope=None,
    vocab=(),
):
    """Gather scheduled prompt rows, optionally preparing block tables, RoPE and local vocabulary indices."""
    rows = idx_mapping.shape[0]
    logits_indices = torch.empty(rows, dtype=torch.int64, device=idx_mapping.device)
    lookahead = states.next_prefill_tokens.shape[0]
    history = None
    if lookback_depth:
        history = torch.empty((rows, lookback_depth), device=idx_mapping.device, dtype=torch.int32)
    input_args = (
        buffers.input_ids,
        buffers.positions,
        buffers.seq_lens,
        logits_indices,
        states.next_prefill_tokens,
        history,
        idx_mapping,
        query_starts,
        states.all_token_ids.gpu,
        states.prefill_len.gpu,
        states.num_computed_tokens.gpu,
    )
    input_geometry = dict(
        ALL_STRIDE=states.all_token_ids.gpu.stride(0),
        NEXT_STRIDE=states.next_prefill_tokens.stride(0),
        LOOKAHEAD=lookahead,
        LOOKAHEAD_BLOCK=triton.next_power_of_2(max(1, lookahead)),
        REQS=rows,
        MAX_REQS=buffers.seq_lens.shape[0],
        BLOCK=1024,
        DEPTH=lookback_depth,
        HISTORY_BLOCK=triton.next_power_of_2(max(1, lookback_depth)),
    )
    attention_inputs = None
    vocab_indices = None
    if tables is None:
        _hy4_prepare_prefill_kernel[(rows + 1,)](*input_args, **input_geometry)
    else:
        groups = tables.num_kv_cache_groups
        gather_rows = max(rows, tables._num_dirty_rows)
        if rope is None:
            rope_tensors, rope_dims, rope_stride, rope_source_stride = (None, None, None, None), 0, 0, 0
        else:
            linear = getattr(rope, "prefill_linear", None)
            rope_tensors = (
                rope.positions,
                rope.prefill_positions.gpu,
                rope.prefill_delta.gpu,
                linear.gpu if linear is not None else None,
            )
            rope_dims = rope.num_dims
            rope_stride = rope.positions.stride(0)
            rope_source_stride = rope.max_model_len
        if vocab:
            vocab_indices = torch.empty(num_tokens, dtype=torch.int32, device=idx_mapping.device)
        vocab_start, vocab_end, added_start, added_end, added_local, vocab_pad = vocab or (0, 0, 0, 0, 0, -1)
        _hy4_prepare_prefill_entry_kernel[(groups + 1, max(rows + 1, gather_rows))](
            *input_args,
            tables.block_table_ptrs,
            tables.input_block_table_ptrs,
            tables.block_table_strides,
            tables.num_blocks.gpu,
            tables.sliding_window_reach,
            tables.block_sizes_tensor,
            tables.slot_mappings,
            tables.slot_mapping_enabled.view(torch.uint8),
            *rope_tensors,
            vocab_indices,
            VOCAB_START=vocab_start,
            VOCAB_END=vocab_end,
            ADDED_START=added_start,
            ADDED_END=added_end,
            ADDED_LOCAL=added_local,
            VOCAB_PAD=vocab_pad,
            ROPE_DIMS=rope_dims,
            ROPE_STRIDE=rope_stride,
            ROPE_SOURCE_STRIDE=rope_source_stride,
            GATHER_ROWS=gather_rows,
            GROUPS=groups,
            NUM_BLOCKS_STRIDE=tables.num_blocks.gpu.stride(0),
            SLOT_STRIDE=tables.slot_mappings.stride(0),
            SLOT_CAPACITY=tables.slot_mappings.shape[1],
            SLOT_WINDOW=tables._block_table_window_size,
            MASK_SWA=tables.has_sliding_window_groups,
            PAD_ID=PAD_SLOT_ID,
            **input_geometry,
        )
        tables._num_dirty_rows = rows
        attention_inputs = (
            tuple(table[:rows] for table in tables.input_block_tables),
            tables.slot_mappings[:, :num_tokens],
        )
    return logits_indices, history, attention_inputs, vocab_indices


class HY4PrefillInputs(NamedTuple):
    logits_indices: torch.Tensor
    lookback_token_ids: torch.Tensor | None
    attention_inputs: tuple[tuple[torch.Tensor, ...], torch.Tensor] | None
    rope_positions: torch.Tensor | None
    vocab_indices: torch.Tensor | None


class FlashPrefill:
    def __init__(self, max_num_reqs, device, is_padding):
        self.logit_offsets = torch.arange(max_num_reqs + 1, device=device, dtype=torch.int32)
        self.local_positions = torch.zeros(max_num_reqs, device=device, dtype=torch.int32)
        # Padded batches overwrite the runner's input mask. Keep this zero view independent.
        self.no_padding = torch.zeros_like(is_padding)

    @staticmethod
    def prepare_batch(
        runner, batch_req_state, batch_desc, idx_mapping, query_start_loc, *, draft_tokens, has_padding
    ) -> HY4PrefillInputs | None:
        """Prepare fused HY4 prompt inputs when the batch satisfies the eager path constraints."""
        from .model_state import FlashModelState

        model_state = runner.model_state
        block_tables = runner.block_tables

        prefill_progress = batch_req_state.num_computed_prefill_tokens_np
        prefill_lens = batch_req_state.prefill_len_np
        if not (
            type(model_state) is FlashModelState
            and runner.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
            and batch_desc.cg_mode == CUDAGraphMode.NONE
            and not has_padding
            and not model_state.kvpp_is_dummy_run
            and not draft_tokens
            and model_state.num_new_sampled_tokens_per_step == 1
            and np.all(prefill_progress < prefill_lens)
            and np.all(prefill_progress + batch_req_state.num_scheduled_tokens <= prefill_lens)
        ):
            return None

        num_tokens = batch_req_state.num_tokens
        lookback_depth = getattr(model_state.model, "token_lookback_depth", 0)
        fuse_cache_mapping = (
            runner.pcp_manager is None
            and runner.dcp_size == 1
            and block_tables.num_kv_cache_groups > 0
            and block_tables.cp_size == 1
        )
        rope = model_state.rope_state if fuse_cache_mapping else None
        vocab = model_state.prefill_vocab_parameters() if fuse_cache_mapping else None
        logits_indices, lookback, attention_inputs, vocab_indices = prepare_hy4_prefill_inputs(
            runner.input_buffers,
            runner.req_states,
            idx_mapping,
            query_start_loc,
            lookback_depth=lookback_depth if runner.pcp_manager is None else 0,
            tables=block_tables if fuse_cache_mapping else None,
            num_tokens=num_tokens,
            rope=rope,
            vocab=vocab or (),
        )
        positions = rope.get_positions(num_tokens) if rope is not None else None
        return HY4PrefillInputs(logits_indices, lookback, attention_inputs, positions, vocab_indices)


@triton.jit
def _hy4_prefill_argmax_parts(
    logits,
    mapping,
    indices,
    positions,
    min_lens,
    stop_counts,
    stop_ids,
    partial_values,
    partial_indices,
    VOCAB: tl.constexpr,
    STRIDE: tl.constexpr,
    STOP_STRIDE: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    MASK_STOP: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(logits + row * STRIDE + col, col < VOCAB, -float("inf"))
    if MASK_STOP:
        req = tl.load(mapping + row)
        index = tl.load(indices + row)
        pos = tl.load(positions + index)
        min_len = tl.load(min_lens + req)
        if pos + 1 < min_len:
            count = tl.load(stop_counts + req)
            for i in range(count):
                stop = tl.load(stop_ids + req * STOP_STRIDE + i)
                value = tl.where(col == stop, -float("inf"), value)
    best, index = tl.max(value, axis=0, return_indices=True)
    tl.store(partial_values + row * PARTS + part, best)
    tl.store(partial_indices + row * PARTS + part, part * BLOCK + index)


@triton.jit
def _hy4_prefill_argmax_finish(
    partial_values,
    partial_indices,
    sampled,
    mapping,
    seq_lens,
    prefill_lens,
    num_sampled,
    num_rejected,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(partial_values + row * PARTS + col, col < PARTS, -float("inf"))
    part = tl.argmax(value, axis=0)
    token = tl.load(partial_indices + row * PARTS + part)
    tl.store(sampled + row, token.to(tl.int64))
    req = tl.load(mapping + row)
    seq_len = tl.load(seq_lens + row)
    prefill_len = tl.load(prefill_lens + req)
    tl.store(num_sampled + row, (seq_len >= prefill_len).to(tl.int32))
    tl.store(num_rejected + row, 0)


def sample_prefill(logits, batch, bias, prefill_lens, mask_stop):
    rows, vocab = logits.shape
    block = 8192
    parts = triton.cdiv(vocab, block)
    values = torch.empty((rows, parts), dtype=torch.float32, device=logits.device)
    indices = torch.empty((rows, parts), dtype=torch.int32, device=logits.device)
    sampled = torch.empty(rows, dtype=torch.int64, device=logits.device)
    num_sampled = torch.empty_like(batch.seq_lens[:rows])
    num_rejected = torch.empty_like(num_sampled)
    _hy4_prefill_argmax_parts[(rows, parts)](
        logits,
        batch.idx_mapping,
        batch.logits_indices,
        batch.positions,
        bias.min_lens.gpu,
        bias.num_stop_token_ids.gpu,
        bias.stop_token_ids.gpu,
        values,
        indices,
        vocab,
        logits.stride(0),
        bias.stop_token_ids.gpu.stride(0),
        parts,
        block,
        mask_stop,
    )
    _hy4_prefill_argmax_finish[(rows,)](
        values,
        indices,
        sampled,
        batch.idx_mapping,
        batch.seq_lens,
        prefill_lens,
        num_sampled,
        num_rejected,
        parts,
        triton.next_power_of_2(parts),
    )
    return sampled, num_sampled, num_rejected


class PrefillSampler:
    """Keep upstream sampler state and fuse eligible greedy Prefill batches."""

    def __init__(self, sampler):
        self._sampler = sampler

    def __getattr__(self, name):
        return getattr(self._sampler, name)

    def __call__(self, logits, input_batch):
        reqs = input_batch.idx_mapping_np
        dims = self.get_logprobs_dims(reqs)
        if not self._can_sample_hy4_prefill(logits, input_batch, dims):
            return self._sampler(logits, input_batch)

        bias = self.logits_processors[0]
        sampled, num_sampled, num_rejected = sample_prefill(
            logits,
            input_batch,
            bias,
            self.req_states.prefill_len.gpu,
            bool(np.any(bias.num_stop_token_ids.np[reqs])),
        )
        logprobs = None
        if dims is not None:
            num_logprobs, max_per_req_token_ids = dims
            logprobs = compute_topk_scores(
                logits,
                num_logprobs,
                sampled,
                None,
                logprob_token_ids_state=self.logprob_token_ids_state,
                expanded_idx_mapping=input_batch.expanded_idx_mapping,
                max_per_req_token_ids=max_per_req_token_ids,
                logits_mode=self.logprobs_mode == "raw_logits",
            )
        return SamplerOutput(
            sampled_token_ids=sampled.view(-1, 1),
            logprobs_tensors=logprobs,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

    def _can_sample_hy4_prefill(self, logits, batch, logprobs_dims):
        if (
            getattr(batch, "hy4_prefill", None) is None
            or self.compute_nans
            or self.trace_replay_state is not None
            or self.return_sampling_mask
            or (logprobs_dims is not None and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)
            or len(self.logits_processors) != 3
            or logits.device.type != "npu"
            or logits.dtype != torch.float32
            or logits.stride(1) != 1
            or logits.shape[0] != batch.num_reqs
        ):
            return False

        req = batch.idx_mapping_np
        bias, penalties, bad_words = self.logits_processors
        return (
            np.all(self.sampling_states.temperature.np[req] == 0.0)
            and not np.any(self.sampling_states.min_p.np[req])
            and np.all(self.sampling_states.top_p.np[req] == 1.0)
            and np.all(self.sampling_states.top_k.np[req] == self.sampling_states.vocab_size)
            and not np.any(bias.num_allowed_token_ids.np[req])
            and not np.any(bias.num_logit_bias.np[req])
            and not np.any(bias.restore_when_all_masked.np[req])
            and not np.any(penalties.use_penalty[req])
            and not np.any(bad_words.num_bad_words.np[req])
            and (
                not self.thinking_budget_state.enabled
                or not np.any(self.thinking_budget_state.use_thinking_budget[req])
            )
        )
