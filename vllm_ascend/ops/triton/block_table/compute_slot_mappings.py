# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.block_table import _load_ptr

from vllm_ascend.ops.triton.block_table.packed_slots import _store_packed

# vLLM #56734 ([Bugfix][Spec Decode] Stop dummy draft decode steps from writing
# KV through stale block-table rows) marks dummy draft decode runs with
# idx_mapping == -1 and skips the block-table read for those rows, emitting
# PAD_SLOT_ID.


@triton.jit
def _store_group_layouts(layouts, offset, slot_ids, positions, mask, COUNT: tl.constexpr):
    for i in tl.static_range(COUNT):
        descriptor = layouts + 3 * i
        flags = tl.load(descriptor + 2).to(tl.int32)
        if flags > 0:
            coordinates = _load_ptr(descriptor, tl.int32)
            flat = _load_ptr(descriptor + 1, tl.int64)
            _store_packed(coordinates, flat, offset, slot_ids, positions, (flags - 1) >> 1, (flags - 1) & 1, mask)
        elif flags < 0:
            coordinates = _load_ptr(descriptor, tl.int32)
            flat = _load_ptr(descriptor + 1, tl.int32)
            layout = -flags - 1
            _store_packed(coordinates, flat, offset, slot_ids, positions, layout >> 1, layout & 1, mask)


@triton.jit(do_not_specialize=["packed_rows"])
def _compute_slot_mappings_kernel(
    max_num_tokens,
    idx_mapping,
    query_start_loc,
    pos,
    block_table_ptrs,
    block_table_strides,
    block_sizes,
    slot_mappings_ptr,
    slot_mappings_stride,
    cp_rank,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
    BLOCK_TABLE_WINDOW_SIZE: tl.constexpr,
    dcp_sharded,
    slot_mapping_enabled=None,
    HAS_SLOT_MAPPING_ENABLED: tl.constexpr = False,
    PACKED_LAYOUTS=None,
    packed_rows=0,
    WRITE_PACKED: tl.constexpr = False,
    LAYOUTS_PER_GROUP: tl.constexpr = 1,
):
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)
    slot_mapping_ptr = slot_mappings_ptr + group_id * slot_mappings_stride

    if WRITE_PACKED:
        layouts = PACKED_LAYOUTS + group_id * (3 * LAYOUTS_PER_GROUP)

    if batch_idx == tl.num_programs(1) - 1:
        actual_num_tokens = tl.load(query_start_loc + batch_idx)
        for i in range(actual_num_tokens, max_num_tokens, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < max_num_tokens)
        if WRITE_PACKED:
            for i in range(actual_num_tokens, packed_rows, TRITON_BLOCK_SIZE):
                tokens = i + tl.arange(0, TRITON_BLOCK_SIZE)
                _store_group_layouts(layouts, tokens, -1, 0, tokens < packed_rows, LAYOUTS_PER_GROUP)
        return

    if HAS_SLOT_MAPPING_ENABLED:
        if not tl.load(slot_mapping_enabled + group_id):
            # Circular-buffer groups have state slots, not token-position
            # block tables. Do not index their rows using token positions.
            start_idx = tl.load(query_start_loc + batch_idx)
            end_idx = tl.load(query_start_loc + batch_idx + 1)
            for i in range(start_idx, end_idx, TRITON_BLOCK_SIZE):
                offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
                tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < end_idx)
                if WRITE_PACKED:
                    _store_group_layouts(
                        layouts, offset, -1, 0, (offset < end_idx) & (offset < packed_rows), LAYOUTS_PER_GROUP
                    )
            return

    block_table_ptr = _load_ptr(block_table_ptrs + group_id, tl.int32)
    block_table_stride = tl.load(block_table_strides + group_id)
    kv_block_size = tl.load(block_sizes + group_id)
    req_state_idx = tl.load(idx_mapping + batch_idx)
    # vLLM #56734: idx_mapping == -1 marks a dummy (or CUDA-graph padding)
    # request that owns no blocks: never read its block-table row and emit
    # PAD for its tokens.
    is_real_req = req_state_idx >= 0
    start_idx = tl.load(query_start_loc + batch_idx)
    end_idx = tl.load(query_start_loc + batch_idx + 1)

    group_dcp_sharded = tl.load(dcp_sharded + group_id).to(tl.int1)

    lane_offsets = tl.arange(0, TRITON_BLOCK_SIZE)
    block_table_offsets = tl.arange(0, BLOCK_TABLE_WINDOW_SIZE)
    for i in range(start_idx, end_idx, TRITON_BLOCK_SIZE):
        offset = i + lane_offsets
        valid = offset < end_idx
        positions = tl.load(pos + offset, mask=valid, other=0).to(tl.int32)

        if CP_SIZE == 1:
            local_positions = positions
            is_local = True
        else:
            virtual_block_size = kv_block_size * CP_SIZE
            virtual_block_indices = positions // virtual_block_size
            virtual_block_offsets = positions - virtual_block_indices * virtual_block_size
            is_local = virtual_block_offsets // CP_INTERLEAVE % CP_SIZE == cp_rank
            rounds = virtual_block_offsets // (CP_INTERLEAVE * CP_SIZE)
            remainder = virtual_block_offsets % CP_INTERLEAVE
            local_offsets = rounds * CP_INTERLEAVE + remainder
            local_positions = virtual_block_indices * kv_block_size + local_offsets
            local_positions = tl.where(group_dcp_sharded, local_positions, positions)
            is_local = tl.where(group_dcp_sharded, is_local, True)

        # Public block tables and flat slots use manager-block units.
        block_indices = local_positions // kv_block_size
        # Replace the remainder with multiply/subtract to avoid scalar fallback
        # on Ascend.
        block_offsets = local_positions - kv_block_size * block_indices

        # Stage only the contiguous portion of this request row used by the
        # current token tile. The window bound is selected at launch from the
        # smallest group block size.
        INT32_MAX = 2147483647
        valid_block_indices = tl.where(valid, block_indices, INT32_MAX)
        block_idx_base = tl.min(valid_block_indices, axis=0)
        window_offsets = block_idx_base + block_table_offsets
        block_table_window = tl.load(
            block_table_ptr + req_state_idx * block_table_stride + window_offsets,
            mask=(window_offsets < block_table_stride) & is_real_req,
            other=0,
        ).to(tl.float32)
        relative_block_indices = tl.where(valid & is_local, block_indices - block_idx_base, 0)
        block_numbers = tl.gather(block_table_window, relative_block_indices, 0).to(tl.int32)

        slot_ids = block_numbers * kv_block_size + block_offsets
        if CP_SIZE != 1:
            slot_ids = tl.where(is_local, slot_ids, PAD_ID)
        slot_ids = tl.where(is_real_req, slot_ids, PAD_ID)

        tl.store(slot_mapping_ptr + offset, slot_ids, mask=valid)
        if WRITE_PACKED:
            _store_group_layouts(
                layouts, offset, slot_ids, positions, valid & (offset < packed_rows), LAYOUTS_PER_GROUP
            )
