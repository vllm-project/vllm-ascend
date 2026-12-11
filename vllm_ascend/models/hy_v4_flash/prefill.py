# SPDX-License-Identifier: Apache-2.0
"""HY4 eager Prefill batch preparation."""

from dataclasses import dataclass
from weakref import ref

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.triton_utils import triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.ops.triton.hy_v4_flash.prefill import _gather_prefill_block_table as _gather_prefill_block_table
from vllm_ascend.ops.triton.hy_v4_flash.prefill import (
    _hy4_prepare_prefill_entry_kernel as _hy4_prepare_prefill_entry_kernel,
)
from vllm_ascend.ops.triton.hy_v4_flash.prefill import _load_block_table_ptr as _load_block_table_ptr
from vllm_ascend.ops.triton.hy_v4_flash.prefill import _prefill_slot_mappings as _prefill_slot_mappings
from vllm_ascend.ops.triton.hy_v4_flash.prefill import _prepare_prefill_row as _prepare_prefill_row
from vllm_ascend.target_prep_masks import mask_write_host_scope, try_prepare_positions_with_padding
from vllm_ascend.worker.v2.input_batch import AscendInputBatch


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
        _prepare_prefill_row[(1, rows + 1)](*input_args, **input_geometry)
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


@dataclass
class HY4PrefillInputs:
    logits_indices: torch.Tensor
    lookback_token_ids: torch.Tensor | None
    attention_inputs: tuple[tuple[torch.Tensor, ...], torch.Tensor] | None
    rope_positions: torch.Tensor | None
    vocab_indices: torch.Tensor | None
    text_vocab_embeddings: bool = False


@dataclass
class HY4InputBatch(AscendInputBatch):
    prepared_prefill: HY4PrefillInputs | None = None
    skip_cpu_length_wait: bool = False


class FlashInputPreparer:
    """Own HY4 input policy while the runner retains the common preparation order."""

    input_batch_cls = HY4InputBatch

    def __init__(self, runner):
        self._runner = ref(runner)
        self.known_lengths: dict[str, int] = {}
        self.prefill = None
        if getattr(runner.model_state, "_use_prefill_fusions", False):
            self.prefill = FlashPrefill(runner.max_num_reqs, runner.device, runner.input_buffers.is_padding)

    @property
    def model_runner(self):
        runner = self._runner()
        if runner is None:
            raise RuntimeError("HY4 input preparer outlived its model runner")
        return runner

    def forget_request(self, req_id):
        self.known_lengths.pop(req_id, None)

    def observe_cpu_lengths(self, batch, cached_req_ids):
        """Remember only snapshots whose event the caller has already consumed."""
        lengths = self.model_runner.req_states.num_computed_tokens_cpu.numpy()[batch.idx_mapping_np]
        cached = set(cached_req_ids)
        self.known_lengths.update(
            (req_id, int(length)) for req_id, length in zip(batch.req_ids, lengths, strict=True) if req_id in cached
        )

    def can_skip_cpu_length_wait(self, batch, desc):
        runner = self.model_runner
        spec = runner.speculative_config
        if (
            spec is None
            or (getattr(spec, "custom_method", None) or spec.method) != "dfly"
            or runner.speculator is None
            or runner.sync_spec_pp_cpu_counts
            or runner.use_pp
            or runner.pcp_manager is not None
            or runner.dcp_size != 1
            or runner.adaptive_verification is not None
            or runner.ascend_config.sparse_kv_offload_config.enabled
            or self.prefill is not None
            or desc.cg_mode != CUDAGraphMode.FULL
            or batch.has_prefill
        ):
            return False
        computed = runner.req_states.num_computed_tokens_np[batch.idx_mapping_np]
        if not np.all(computed >= batch.prefill_len_np):
            return False
        for req_id, upper_bound in zip(batch.req_ids, computed, strict=True):
            if upper_bound < self.known_lengths.get(req_id, 0):
                self.forget_request(req_id)
        return runner.model_state.can_skip_decode_cpu_length_wait(
            batch, desc, runner.cudagraph_manager, known_lengths=self.known_lengths
        )

    def get_logits_metadata(self, num_reqs):
        if self.prefill is not None and num_reqs <= self.prefill.local_positions.numel():
            return self.prefill.logit_offsets[: num_reqs + 1], self.prefill.local_positions[:num_reqs]
        return None

    def prepare_batch(self, *args, **kwargs):
        return None if self.prefill is None else self.prefill.prepare_batch(*args, **kwargs)

    @mask_write_host_scope
    def prepare_positions(self, *args):
        return try_prepare_positions_with_padding(*args)

    def get_padding_mask(self, num_tokens, num_tokens_after_padding):
        if self.prefill is not None and num_tokens == num_tokens_after_padding <= self.prefill.no_padding.numel():
            return self.prefill.no_padding[:num_tokens]
        return None

    def finish_batch(self, batch, prepared, skip_cpu_length_wait):
        batch.prepared_prefill = prepared
        batch.skip_cpu_length_wait = skip_cpu_length_wait

    @staticmethod
    def get_attention_inputs(batch):
        prepared = getattr(batch, "prepared_prefill", None)
        return prepared.attention_inputs if prepared is not None else None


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
