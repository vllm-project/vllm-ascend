# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointBuilder,
    MambaPrefillCheckpointMetadata,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position

from vllm_ascend.gdn_checkpoint_cow import (
    can_reuse_cow_checkpoint,
    get_cow_checkpoint_column,
    supports_gdn_checkpoint_cow,
)

logger = init_logger(__name__)
_fresh_cow_rows = ContextVar("ascend_gdn_fresh_cow_rows", default=None)


@contextmanager
def track_gdn_cow_rows(scheduler_output, req_states, cache_groups):
    """Expose only newly admitted requests with physical CoW destinations."""
    copies = scheduler_output.kv_cache_block_copies
    rows = {}
    if copies and scheduler_output.scheduled_new_reqs:
        groups = [
            (i, group.kv_cache_spec.block_size)
            for i, group in enumerate(cache_groups)
            if supports_gdn_checkpoint_cow(group.kv_cache_spec)
        ]
        destinations = {copy.dst_block_id for copy in copies}
        for req in scheduler_output.scheduled_new_reqs if groups else ():
            start = req.num_computed_tokens
            end = start + scheduler_output.num_scheduled_tokens[req.req_id]
            if end != req.prompt_len or end != len(req.prefill_token_ids):
                continue
            if all(
                (col := get_cow_checkpoint_column(start, end, size)) is not None
                and col < len(req.block_ids[group])
                and req.block_ids[group][col] in destinations
                for group, size in groups
            ):
                rows[req.req_id] = (start, end)
    # MRV2 assigns new request slots inside execute_model, after this scope opens.
    token = _fresh_cow_rows.set((req_states.index_to_req_id, rows) if rows else None)
    try:
        yield
    finally:
        _fresh_cow_rows.reset(token)


def gdn_cow_metadata_callback(req_indices, cache_groups):
    """Forward MRV2 host request slots for GDN groups that may export CoW state."""
    if _fresh_cow_rows.get() is None:
        return None

    def attach(group_idx, metadata):
        if supports_gdn_checkpoint_cow(cache_groups[group_idx].kv_cache_spec):
            metadata.req_idx = req_indices

    return attach


class AscendMambaPrefillCheckpointBuilder(MambaPrefillCheckpointBuilder):
    def build(self, m, request_rows):
        existing = super().build(m, request_rows)
        scope = _fresh_cow_rows.get()
        if scope is None or m.req_idx is None or m.seq_lens_cpu_upper_bound is None:
            return existing
        request_ids, rows = scope
        spec = self.kv_cache_spec
        cache_config = self.vllm_config.cache_config
        hash_size = cache_config.hash_block_size
        hit_alignment = cache_config.cache_hit_alignment_tokens
        if hash_size is None or hit_alignment is None:
            return existing

        ends = m.seq_lens_cpu_upper_bound.tolist()
        lengths = m.query_start_loc_cpu.diff().tolist()
        offsets = list(existing.offsets) if existing is not None else [0] * len(request_rows)
        changed = False
        for i, row in enumerate(request_rows):
            if row >= len(m.req_idx) or offsets[i]:
                continue
            end = ends[row]
            start = end - lengths[row]
            if rows.get(request_ids.get(int(m.req_idx[row]))) != (start, end):
                continue
            position = get_mamba_prefill_checkpoint_position(
                end,
                hit_alignment,
                self.drop_eagle_block,
                num_hash_lookahead_tokens=self.vllm_config.num_hash_lookahead_tokens,
            )
            if can_reuse_cow_checkpoint(
                start,
                end,
                position,
                hash_size,
                spec.block_size,
                spec.prefill_checkpoint_alignment,
            ):
                offsets[i] = position - start
                changed = True
        if not changed:
            return existing

        logger.info_once("Exporting an internal GDN checkpoint to a private prefix-hit CoW page.")
        cols = [cdiv(ends[row], spec.block_size) - 2 if offset else -1 for row, offset in zip(request_rows, offsets)]
        device = m.query_start_loc.device
        rows_device = async_tensor_h2d(request_rows, dtype=torch.int64, device=device)
        cols_device = async_tensor_h2d(cols, dtype=torch.int64, device=device)
        checkpoint = MambaPrefillCheckpointMetadata(
            checkpoint_offsets=async_tensor_h2d(offsets, dtype=torch.int32, device=device),
            state_indices=cols_device,
            offsets=offsets,
            query_lens=[lengths[row] for row in request_rows],
            request_rows=rows_device,
            block_cols=cols_device,
        )
        return checkpoint.regather_state_indices(m.block_table_tensor)
