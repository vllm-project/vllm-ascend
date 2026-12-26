# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed Cube/Vector TileLang QKV preparation for Ascend 950."""

# TileLang uses tensor constructors as parameter annotations.
# mypy: disable-error-code=valid-type

from functools import cache, lru_cache
from typing import Any, NamedTuple

import torch

from vllm_ascend.ops.tilelang import HAS_TILELANG

_CacheTensorSpec = tuple[tuple[Any, ...], tuple[Any, ...], str]

_CACHE_LAYOUTS = ("PA_NZ", "PA_BBND", "PA_BNBD")
_SLOT_TYPES = {torch.int32: "int32", torch.int64: "int64"}
_VECTOR_SUBBLOCKS_PER_CORE = 2
_Q_LANE = 0
_K_LANE = 1
_V_LANE = 2


class _CompileKey(NamedTuple):
    """Only values that specialize the PrimFunc belong here."""

    tile_rows: int
    kv_layout: str
    rotate_v: bool
    slot_dtype_name: str
    q_heads: int
    kv_heads: int
    head_size: int


def _make_kernel(
    tile_rows: int,
    kv_layout: str,
    rotate_v: bool,
    slot_dtype_name: str,
    q_heads: int,
    kv_heads: int,
    head_size: int,
) -> Any:
    """Build one mixed Cube/Vector kernel with dynamic token and page counts.

    Cube publishes rotated rows to paired Vector subblocks through Fixpipe.
    Keep tensor annotations eager so they can resolve factory-local dimensions.
    """
    import tilelang.ascend.language as T

    num_tokens = T.dynamic("num_tokens")
    q_rows, kv_rows = T.dynamic("q_rows, kv_rows")
    q_packed_bytes = T.dynamic("q_packed_bytes", "int64")

    # Each row represents one (token, head). Two Vector subblocks split a tile
    # along the row axis. Only valid_rows are processed in a partial tile.
    rows_per_subblock = tile_rows // _VECTOR_SUBBLOCKS_PER_CORE
    buffer_count = 2  # Alternate buffers across successive tiles on the same core.

    # Smaller tiles can start their first MMAD while the second half of
    # the rotation matrix is still in flight. Keep long prefills contiguous.
    rotation_slices = 2 if head_size == 256 and tile_rows <= 64 else 1
    slice_width = head_size // rotation_slices
    packed_row_bytes = head_size // 2
    scale_row_bytes = head_size // 32
    # One 32-byte NZ column holds 64 E2M1 channels or one padded scale pair.
    nz_cols_per_head = head_size // 64
    words_per_row = packed_row_bytes // 8
    scale_word_dtype = "uint32" if head_size == 128 else "uint64"
    prefetch_v = not rotate_v
    is_nz = kv_layout == "PA_NZ"
    is_bbnd = kv_layout == "PA_BBND"
    is_bnbd = kv_layout == "PA_BNBD"

    # Cross-core mode 4 uses flag IDs 0/1 for ready buffers and 2/3 for
    # released buffers. The second Vector subblock uses the same IDs plus 16.
    @T.macro
    def send_rotated_tile(accumulator_l0c, vector_input_ub, buffer_idx):
        # Fixpipe can round to BF16 on single-destination transfers. TileLang
        # requires a zero-origin L0C matrix. Give AIV0 the leading half and
        # AIV1 the full tile so it can consume the trailing half.
        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", buffer_idx + 2)
        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", buffer_idx + 18)
        T.copy(accumulator_l0c[buffer_idx, :, :], vector_input_ub[buffer_idx, 0:rows_per_subblock, :], sub_blockid=0)
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", buffer_idx)
        T.copy(accumulator_l0c[buffer_idx, :, :], vector_input_ub[buffer_idx, :, :], sub_blockid=1)
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", buffer_idx + 16)

    @T.macro
    def scale_and_pack_fp4(packed_ub, byte_offset, values, scale_reciprocal, mask):
        scaled_values = T.simd.vmul(
            T.reinterpret("bfloat16x128", values), T.reinterpret("bfloat16x128", scale_reciprocal), mask
        )
        fp4_values = T.simd.vcvt(scaled_values, "float4_e2m1fn", mask)
        T.simd.vsts(packed_ub[byte_offset], T.reinterpret("uint8x256", fp4_values), mask, dist="PK4_B32")

    # Pair two D128 rows so the same reduction computes eight MX scales
    # as for one D256 row. An even head count also makes every tail even.
    pair_q_rows = head_size == 128 and q_heads % 2 == 0
    pair_k_rows = head_size == 128 and kv_heads % 2 == 0 and is_nz
    pair_v_rows = head_size == 128 and kv_heads == 2

    @T.macro
    def quantize_v_pair(vector_input_ub, packed_ub, v_scale_reciprocal_ub, row_start, valid_rows, buffer_idx):
        # Each row pair is a complete token. Reuse both per-head multipliers.
        with T.SimdVF():
            bf16_mask = T.simd.pset(16)
            head0_reciprocal = T.simd.vld(v_scale_reciprocal_ub[0])
            head1_reciprocal = T.simd.vld(v_scale_reciprocal_ub[128])
            for pair_index in T.serial(valid_rows // 2):
                row_offset = 2 * pair_index
                ub_row = row_start % tile_rows + row_offset if rotate_v else row_offset
                first_values = T.reinterpret("uint16x128", T.simd.vld(vector_input_ub[buffer_idx, ub_row, 0]))
                second_values = T.reinterpret("uint16x128", T.simd.vld(vector_input_ub[buffer_idx, ub_row + 1, 0]))
                byte_offset = (buffer_idx * rows_per_subblock + row_offset) * packed_row_bytes
                scale_and_pack_fp4(packed_ub, byte_offset, first_values, head0_reciprocal, bf16_mask)
                scale_and_pack_fp4(packed_ub, byte_offset + 64, second_values, head1_reciprocal, bf16_mask)

    @T.macro
    def quantize_rows(
        lane_id,
        vector_input_ub,
        packed_ub,
        qk_scales_ub,
        v_scale_reciprocal_ub,
        row_start,
        valid_rows,
        buffer_idx,
        num_kv_heads,
    ):
        pair_rows = (lane_id == _Q_LANE and pair_q_rows) or (lane_id == _K_LANE and pair_k_rows)
        with T.SimdVF():
            bf16_mask = T.simd.pset(16)
            row_scale_mask = T.simd.pset(16, "PAT_VL4" if head_size == 128 else "PAT_VL8")
            scale_mask = T.simd.pset(16, "PAT_VL8") if pair_rows else row_scale_mask
            pair_mask = T.simd.pset(16, "PAT_VL2")
            zero_bits = T.simd.vdup(0, T.uint16, bf16_mask)
            abs_mask = T.simd.vdup(32767, T.uint16, bf16_mask)
            scale_group_idx = T.simd.vshrs(T.reinterpret("uint16x128", T.simd.vci(0, T.int16)), 5, bf16_mask)
            for step_idx in T.serial(valid_rows // 2 if pair_rows else valid_rows):
                row_offset = step_idx * 2 if pair_rows else step_idx
                ub_row = row_offset if lane_id == _V_LANE and not rotate_v else row_start % tile_rows + row_offset
                first_values = T.reinterpret("uint16x128", T.simd.vld(vector_input_ub[buffer_idx, ub_row, 0]))
                # The second SIMD register holds channels 128-255 or the next D128 row.
                if head_size == 256:
                    second_values = T.reinterpret("uint16x128", T.simd.vld(vector_input_ub[buffer_idx, ub_row, 128]))
                elif pair_rows:
                    second_values = T.reinterpret("uint16x128", T.simd.vld(vector_input_ub[buffer_idx, ub_row + 1, 0]))
                else:
                    # The lower four reductions use only first_values. Reuse the register
                    # for the masked lanes without reading beyond a 128-wide row.
                    second_values = first_values
                byte_offset = (buffer_idx * rows_per_subblock + row_offset) * packed_row_bytes
                if lane_id == _V_LANE:
                    kv_head = T.alloc_var("int32", T.truncmod(row_start + row_offset, kv_heads))
                    first_reciprocal = T.simd.vld(v_scale_reciprocal_ub[kv_head * head_size])
                    scale_and_pack_fp4(packed_ub, byte_offset, first_values, first_reciprocal, bf16_mask)
                    if head_size == 256:
                        second_reciprocal = T.simd.vld(v_scale_reciprocal_ub[kv_head * head_size + 128])
                        scale_and_pack_fp4(packed_ub, byte_offset + 64, second_values, second_reciprocal, bf16_mask)
                else:
                    # Each 32-byte reduction block covers 32 original BF16 values.
                    even_values, odd_values = T.simd.vdintlv(first_values, second_values)
                    pair_max = T.simd.vmax(
                        T.simd.vand(even_values, abs_mask, bf16_mask),
                        T.simd.vand(odd_values, abs_mask, bf16_mask),
                        bf16_mask,
                    )
                    group_absmax = T.simd.vcgmax(pair_max, bf16_mask)
                    # 7.25 = 2**2 * (1 + 104/128). Carry only above mantissa 104.
                    if pair_rows:
                        # Fold the exponent bias into the rounding offset. Peaks
                        # below 488 are masked out before using the result.
                        adjusted_absmax_bits = T.simd.vsub(
                            group_absmax, T.simd.vdup(2 * 128 - 23, T.uint16, bf16_mask), scale_mask
                        )
                        scale_exponent = T.simd.vshrs(adjusted_absmax_bits, 7, scale_mask)
                    else:
                        rounded_exponent = T.simd.vshrs(T.simd.vadds(group_absmax, 23, scale_mask), 7, scale_mask)
                        scale_exponent = T.simd.vsub(
                            T.simd.vmaxs(rounded_exponent, 2, scale_mask),
                            T.simd.vdup(2, T.uint16, bf16_mask),
                            scale_mask,
                        )
                    underflow_mask = T.simd.vcmps(group_absmax, 488, scale_mask, op="lt")
                    nonfinite_mask = T.simd.vcmps(group_absmax, 32640, scale_mask, op="ge")
                    finite_scale = T.simd.vsel(zero_bits, scale_exponent, underflow_mask)
                    scale_codes = T.simd.vsel(T.simd.vdup(255, T.uint16, bf16_mask), finite_scale, nonfinite_mask)
                    if lane_id == _K_LANE and is_nz:
                        for pair_index in T.unroll(2 * nz_cols_per_head if pair_rows else nz_cols_per_head):
                            scale_pair = T.simd.vselr(scale_codes, T.simd.vci(pair_index * 2, T.int16))
                            T.simd.vsts(
                                qk_scales_ub[
                                    buffer_idx * rows_per_subblock + row_offset + pair_index // nz_cols_per_head,
                                    pair_index % nz_cols_per_head * 32,
                                ],
                                scale_pair,
                                pair_mask,
                                dist="PK_B16",
                                extent=2,
                            )
                    else:
                        T.simd.vsts(
                            qk_scales_ub[buffer_idx * rows_per_subblock + row_offset, 0],
                            scale_codes,
                            row_scale_mask,
                            dist="PK_B16",
                            extent=scale_row_bytes,
                        )
                        if pair_rows:
                            second_row_scales = T.simd.vselr(scale_codes, T.simd.vci(4, T.int16))
                            T.simd.vsts(
                                qk_scales_ub[buffer_idx * rows_per_subblock + row_offset + 1, 0],
                                second_row_scales,
                                row_scale_mask,
                                dist="PK_B16",
                                extent=scale_row_bytes,
                            )
                    scale_reciprocal = T.simd.vshls(
                        T.simd.vsub(T.simd.vdup(254, T.uint16, bf16_mask), scale_codes, scale_mask), 7, scale_mask
                    )
                    safe_reciprocal = T.simd.vsel(zero_bits, scale_reciprocal, nonfinite_mask)
                    first_mx_reciprocal = T.simd.vselr(safe_reciprocal, scale_group_idx)
                    masked_first = T.simd.vsel(
                        zero_bits, first_values, T.simd.vcmps(first_mx_reciprocal, 0, bf16_mask, op="eq")
                    )
                    scale_and_pack_fp4(packed_ub, byte_offset, masked_first, first_mx_reciprocal, bf16_mask)
                    if head_size == 256 or pair_rows:
                        second_mx_reciprocal = T.simd.vselr(
                            safe_reciprocal, T.simd.vadds(scale_group_idx, 4, bf16_mask)
                        )
                        masked_second = T.simd.vsel(
                            zero_bits, second_values, T.simd.vcmps(second_mx_reciprocal, 0, bf16_mask, op="eq")
                        )
                        scale_and_pack_fp4(packed_ub, byte_offset + 64, masked_second, second_mx_reciprocal, bf16_mask)

    @T.macro
    def load_rotation_inputs(
        activations, rotation_t, activation_l1, rotation_l1, row_start, valid_rows, buffer_idx, load_weights
    ):
        for slice_idx in T.unroll(rotation_slices):
            if load_weights:
                T.copy(
                    rotation_t[:, slice_idx * slice_width : (slice_idx + 1) * slice_width], rotation_l1[slice_idx, :, :]
                )
            T.copy(
                activations[
                    row_start : row_start + valid_rows, slice_idx * slice_width : (slice_idx + 1) * slice_width
                ],
                activation_l1[buffer_idx, slice_idx, 0:valid_rows, :],
            )
            T.ascend_set_flag("MTE2_MTE1", buffer_idx * rotation_slices + slice_idx)

    @T.macro
    def rotate_tile(activation_l1, rotation_l1, accumulator_l0c, buffer_idx):
        # Keep accumulation in FP32 until the last slice has completed.
        for slice_idx in T.unroll(rotation_slices):
            T.ascend_wait_flag("MTE2_MTE1", buffer_idx * rotation_slices + slice_idx)
            T.gemm(
                activation_l1[buffer_idx, slice_idx, :, :],
                rotation_l1[slice_idx, :, :],
                accumulator_l0c[buffer_idx, :, :],
                transpose_B=True,
                clear_accum=(slice_idx == 0),
            )

    @T.macro
    def run_cube_pipeline(
        activations,
        rotation_t,
        activation_l1,
        rotation_l1,
        accumulator_l0c,
        vector_input_ub,
        total_rows,
        tile_start,
        tile_end,
    ):
        first_tile_rows = T.min(tile_rows, total_rows - tile_start * tile_rows)
        load_rotation_inputs(
            activations, rotation_t, activation_l1, rotation_l1, tile_start * tile_rows, first_tile_rows, 0, True
        )
        for tile_offset in T.serial(tile_end - tile_start):
            buffer_idx = tile_offset % buffer_count
            next_buffer_idx = (tile_offset + 1) % buffer_count
            if tile_start + tile_offset + 1 < tile_end:
                if tile_offset > 0:
                    T.ascend_wait_flag("MTE1_MTE2", next_buffer_idx)
                next_tile_row = (tile_start + tile_offset + 1) * tile_rows
                load_rotation_inputs(
                    activations,
                    rotation_t,
                    activation_l1,
                    rotation_l1,
                    next_tile_row,
                    T.min(tile_rows, total_rows - next_tile_row),
                    next_buffer_idx,
                    False,
                )
            if tile_offset >= buffer_count:
                T.ascend_wait_flag("FIX_M", buffer_idx)
            rotate_tile(activation_l1, rotation_l1, accumulator_l0c, buffer_idx)
            if tile_start + tile_offset + buffer_count < tile_end:
                T.ascend_set_flag("MTE1_MTE2", buffer_idx)
            T.ascend_set_flag("M_FIX", buffer_idx)
            T.ascend_wait_flag("M_FIX", buffer_idx)
            send_rotated_tile(accumulator_l0c, vector_input_ub, buffer_idx)
            T.ascend_set_flag("FIX_M", buffer_idx)
        T.ascend_wait_flag("FIX_M", 0)
        if tile_end - tile_start > 1:
            T.ascend_wait_flag("FIX_M", 1)
        for sync_buffer_idx in T.unroll(buffer_count):
            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", sync_buffer_idx + 2)
            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", sync_buffer_idx + 18)

    @T.macro
    def write_q_outputs(
        packed_ub, qk_scales_ub, q_packed, q_scales, row_start, valid_rows, buffer_idx, num_kv_heads, n2tgd
    ):
        buffer_row = buffer_idx * rows_per_subblock
        T.copy(
            packed_ub[buffer_row * packed_row_bytes : (buffer_row + valid_rows) * packed_row_bytes],
            q_packed[row_start * packed_row_bytes : (row_start + valid_rows) * packed_row_bytes],
        )
        # With a singleton token dimension the two scale orders coincide.
        if num_tokens > 1 and n2tgd != 0 and num_kv_heads > 1:
            q_heads_per_kv = q_heads // kv_heads
            for q_group_idx in T.serial(
                T.truncdiv(row_start, q_heads_per_kv), T.truncdiv(row_start + valid_rows - 1, q_heads_per_kv) + 1
            ):
                group_row_start = T.max(row_start, q_group_idx * q_heads_per_kv)
                group_rows = T.min(row_start + valid_rows, (q_group_idx + 1) * q_heads_per_kv) - group_row_start
                dst_row = (
                    (q_group_idx % num_kv_heads * num_tokens + T.truncdiv(q_group_idx, num_kv_heads)) * q_heads_per_kv
                    + group_row_start
                    - q_group_idx * q_heads_per_kv
                )
                src_row = buffer_row + group_row_start - row_start
                T.copy(
                    qk_scales_ub[src_row : src_row + group_rows, 0:scale_row_bytes],
                    q_scales[dst_row : dst_row + group_rows, :],
                )
        else:
            T.copy(
                qk_scales_ub[buffer_row : buffer_row + valid_rows, 0:scale_row_bytes],
                q_scales[row_start : row_start + valid_rows, :],
            )

    @T.macro
    def scatter_kv_rows(
        lane_id,
        packed_ub,
        qk_scales_ub,
        kv_cache,
        k_scale_cache,
        slot_mapping_ub,
        valid_rows,
        first_kv_head,
        buffer_idx,
        block_size,
        page_shift,
        slot_capacity,
    ):
        # All cache addresses and page strides are 32-byte aligned. Each
        # thread moves eight packed bytes. NZ scales use one 16-bit pair.
        packed_words_ub = T.view(packed_ub, (buffer_count, rows_per_subblock * words_per_row), "uint64")
        if is_nz:
            kv_cache_words = T.view(
                kv_cache,
                (kv_cache.shape[0], kv_cache.shape[1], kv_cache.shape[2], 4),
                "uint64",
                strides=(kv_cache.strides[0] // 8, kv_cache.shape[2] * 4, 4, 1),
            )
        elif is_bbnd:
            kv_cache_words = T.view(
                kv_cache,
                (kv_cache.shape[0], kv_cache.shape[1], words_per_row),
                "uint64",
                strides=(kv_cache.strides[0] // 8, words_per_row, 1),
            )
        else:
            kv_cache_words = T.view(
                kv_cache,
                (kv_cache.shape[0], kv_cache.shape[1], kv_cache.shape[2], words_per_row),
                "uint64",
                strides=(kv_cache.strides[0] // 8, kv_cache.shape[2] * words_per_row, words_per_row, 1),
            )
        T.ascend_pipe_barrier("PIPE_V")
        T.ascend_set_flag("MTE2_V", 2)
        T.ascend_wait_flag("MTE2_V", 2)
        if lane_id == _K_LANE:
            if is_nz:
                scale_words_ub = T.view(
                    qk_scales_ub, (buffer_count, rows_per_subblock * nz_cols_per_head, 16), "uint16"
                )
                k_cache_scale_words = T.view(
                    k_scale_cache,
                    (k_scale_cache.shape[0], k_scale_cache.shape[1], nz_cols_per_head, 16),
                    "uint16",
                    strides=(k_scale_cache.strides[0] // 2, nz_cols_per_head * 16, 16, 1),
                )
            else:
                scale_words_ub = T.view(
                    qk_scales_ub,
                    (buffer_count, rows_per_subblock, packed_row_bytes // scale_row_bytes),
                    scale_word_dtype,
                )
                if is_bbnd:
                    k_cache_scale_words = T.view(
                        k_scale_cache,
                        (k_scale_cache.shape[0], k_scale_cache.shape[1]),
                        scale_word_dtype,
                        strides=(k_scale_cache.strides[0] // scale_row_bytes, 1),
                    )
                else:
                    k_cache_scale_words = T.view(
                        k_scale_cache,
                        (k_scale_cache.shape[0], k_scale_cache.shape[1], k_scale_cache.shape[2]),
                        scale_word_dtype,
                        strides=(k_scale_cache.strides[0] // scale_row_bytes, k_scale_cache.shape[2], 1),
                    )
        # Give each NZ payload word its own thread. The first threads
        # per head also write one scale pair each using the same slot.
        with T.SimtVF(threads=rows_per_subblock * words_per_row if is_nz else 256):
            for word_idx in T.Parallel(rows_per_subblock * words_per_row):
                kv_row = first_kv_head + word_idx // words_per_row
                token_idx = kv_row // kv_heads
                if word_idx // words_per_row < valid_rows:
                    slot = slot_mapping_ub[token_idx]
                    if slot >= 0 and slot < slot_capacity:
                        page_offset = T.Cast("int32", slot) & (block_size - 1)
                        if is_nz:
                            kv_cache_words[
                                slot >> page_shift,
                                (first_kv_head * nz_cols_per_head + word_idx // 4) % (nz_cols_per_head * kv_heads),
                                page_offset,
                                word_idx % 4,
                            ] = packed_words_ub[buffer_idx, word_idx]
                        elif is_bbnd:
                            kv_cache_words[
                                slot >> page_shift, page_offset * kv_heads + kv_row % kv_heads, word_idx % words_per_row
                            ] = packed_words_ub[buffer_idx, word_idx]
                        else:
                            kv_cache_words[
                                slot >> page_shift, kv_row % kv_heads, page_offset, word_idx % words_per_row
                            ] = packed_words_ub[buffer_idx, word_idx]
                        if lane_id == _K_LANE and is_nz and word_idx % words_per_row < nz_cols_per_head:
                            k_cache_scale_words[
                                slot >> page_shift,
                                (kv_row % kv_heads) * (block_size // 16) + page_offset // 16,
                                word_idx % words_per_row,
                                page_offset % 16,
                            ] = scale_words_ub[
                                buffer_idx, word_idx // words_per_row * nz_cols_per_head + word_idx % words_per_row, 0
                            ]
            if lane_id == _K_LANE and not is_nz:
                for scale_row in T.Parallel(rows_per_subblock):
                    if scale_row < valid_rows:
                        scale_slot = slot_mapping_ub[(first_kv_head + scale_row) // kv_heads]
                        if scale_slot >= 0 and scale_slot < slot_capacity:
                            scale_page_offset = T.Cast("int32", scale_slot) & (block_size - 1)
                            if is_bbnd:
                                k_cache_scale_words[
                                    scale_slot >> page_shift,
                                    scale_page_offset * kv_heads + (first_kv_head + scale_row) % kv_heads,
                                ] = scale_words_ub[buffer_idx, scale_row, 0]
                            else:
                                k_cache_scale_words[
                                    scale_slot >> page_shift, (first_kv_head + scale_row) % kv_heads, scale_page_offset
                                ] = scale_words_ub[buffer_idx, scale_row, 0]
        T.ascend_pipe_barrier("PIPE_V")
        T.ascend_set_flag("V_MTE2", 2)
        T.ascend_wait_flag("V_MTE2", 2)

    @T.macro
    def write_kv_cache(
        lane_id,
        packed_ub,
        qk_scales_ub,
        kv_cache,
        k_scale_cache,
        slot_mapping_ub,
        row_start,
        valid_rows,
        buffer_idx,
        num_kv_heads,
        block_size,
        page_shift,
        slot_capacity,
    ):
        # A full tile of consecutive slots can use one strided transfer per
        # column, replacing small per-token writes with long runs.
        if rows_per_subblock % kv_heads == 0:
            token_count = T.alloc_var("int32", T.truncdiv(valid_rows, num_kv_heads))
            first_slot = T.alloc_var("int64", T.Cast("int64", slot_mapping_ub[0]))
            page_offset = T.Cast("int32", first_slot & T.Cast("int64", block_size - 1))
            # Reject scattered tiles with one probe. Prove contiguity before any bulk write.
            slots_contiguous = T.alloc_var("int32", 0)
            if first_slot >= 0 and first_slot < slot_capacity and page_offset + token_count <= block_size:
                if T.Cast("int64", slot_mapping_ub[token_count - 1]) == first_slot + token_count - 1:
                    slots_contiguous = 1
                    for token_idx in T.serial(1, T.max(1, token_count - 1)):
                        if T.Cast("int64", slot_mapping_ub[token_idx]) != first_slot + token_idx:
                            slots_contiguous = 0
            if slots_contiguous != 0:
                page_idx = first_slot >> page_shift
                if is_bbnd:
                    packed_rows = T.reshape(packed_ub, (buffer_count * rows_per_subblock, packed_row_bytes))
                    buffer_row = buffer_idx * rows_per_subblock
                    cache_row = page_offset * kv_heads
                    T.copy(
                        packed_rows[buffer_row : buffer_row + valid_rows, :],
                        kv_cache[page_idx, cache_row : cache_row + valid_rows, :],
                    )
                    if lane_id == _K_LANE:
                        T.copy(
                            qk_scales_ub[buffer_row : buffer_row + valid_rows, 0:scale_row_bytes],
                            k_scale_cache[page_idx, cache_row : cache_row + valid_rows, :],
                        )
                elif is_bnbd:
                    packed_rows = T.reshape(
                        packed_ub, (buffer_count, rows_per_subblock // kv_heads, kv_heads, packed_row_bytes)
                    )
                    k_scale_rows = T.reshape(
                        qk_scales_ub, (buffer_count, rows_per_subblock // kv_heads, kv_heads, packed_row_bytes)
                    )
                    for kv_head in T.serial(kv_heads):
                        T.copy(
                            packed_rows[buffer_idx, 0:token_count, kv_head, :],
                            kv_cache[page_idx, kv_head, page_offset : page_offset + token_count, :],
                        )
                        if lane_id == _K_LANE:
                            T.copy(
                                k_scale_rows[buffer_idx, 0:token_count, kv_head, 0:scale_row_bytes],
                                k_scale_cache[page_idx, kv_head, page_offset : page_offset + token_count, :],
                            )
                else:
                    nz_payload = T.reshape(
                        packed_ub, (buffer_count, rows_per_subblock // kv_heads, kv_heads * nz_cols_per_head, 32)
                    )
                    for nz_col in T.serial(kv_heads * nz_cols_per_head):
                        T.copy(
                            nz_payload[buffer_idx, 0:token_count, nz_col, :],
                            kv_cache[page_idx, nz_col, page_offset : page_offset + token_count, :],
                        )
                    if lane_id == _K_LANE:
                        k_scale_pairs = T.reshape(
                            qk_scales_ub, (buffer_count, rows_per_subblock // kv_heads, kv_heads, nz_cols_per_head, 32)
                        )
                        first_token_offset = page_offset % 16
                        for chunk_idx in T.serial((token_count + first_token_offset + 15) // 16):
                            token_start = T.max(chunk_idx * 16 - first_token_offset, 0)
                            token_end = T.min(token_count, (chunk_idx + 1) * 16 - first_token_offset)
                            chunk_offset = T.max(first_token_offset - chunk_idx * 16, 0)
                            for kv_head in T.serial(kv_heads):
                                k_scale_block = kv_head * (block_size // 16) + page_offset // 16 + chunk_idx
                                for nz_col in T.serial(nz_cols_per_head):
                                    T.copy(
                                        k_scale_pairs[buffer_idx, token_start:token_end, kv_head, nz_col, 0:2],
                                        k_scale_cache[
                                            page_idx,
                                            k_scale_block,
                                            nz_col,
                                            chunk_offset : chunk_offset + token_end - token_start,
                                            :,
                                        ],
                                    )
            else:
                scatter_kv_rows(
                    lane_id,
                    packed_ub,
                    qk_scales_ub,
                    kv_cache,
                    k_scale_cache,
                    slot_mapping_ub,
                    valid_rows,
                    0,
                    buffer_idx,
                    block_size,
                    page_shift,
                    slot_capacity,
                )
        else:
            # A subblock may begin or end inside a token. Each row owns one KV head.
            first_kv_head = T.truncmod(row_start, kv_heads)
            scatter_kv_rows(
                lane_id,
                packed_ub,
                qk_scales_ub,
                kv_cache,
                k_scale_cache,
                slot_mapping_ub,
                valid_rows,
                first_kv_head,
                buffer_idx,
                block_size,
                page_shift,
                slot_capacity,
            )

    @T.macro
    def process_qkv_lane(
        lane_id,
        activations,
        rotation_t,
        packed_output,
        q_scales,
        k_scale_cache,
        v_scale_reciprocal,
        slots,
        activation_l1,
        rotation_l1,
        accumulator_l0c,
        vector_input_ub,
        packed_ub,
        qk_scales_ub,
        num_kv_heads,
        block_size,
        page_shift,
        slot_capacity,
        n2tgd,
        lane_block_idx,
        lane_blocks,
    ):
        lane_tiles = T.truncdiv(activations.shape[0] - 1, tile_rows) + 1
        tile_start = T.alloc_var("int32", T.truncdiv(lane_block_idx * lane_tiles, lane_blocks))
        tile_end = T.alloc_var("int32", T.truncdiv((lane_block_idx + 1) * lane_tiles, lane_blocks))
        if lane_id != _V_LANE or rotate_v:
            with T.Cube():
                run_cube_pipeline(
                    activations,
                    rotation_t,
                    activation_l1,
                    rotation_l1,
                    accumulator_l0c,
                    vector_input_ub,
                    activations.shape[0],
                    tile_start,
                    tile_end,
                )
        with T.Vector(_VECTOR_SUBBLOCKS_PER_CORE) as subblock_id:
            v_scale_reciprocal_ub = T.alloc_shared((kv_heads * head_size,), "bfloat16")
            slot_mapping_ub = T.alloc_shared((rows_per_subblock,), slot_dtype_name)
            if lane_id != _V_LANE or rotate_v:
                for sync_buffer_idx in T.unroll(buffer_count):
                    T.ascend_cross_core_set_flag(4, "PIPE_V", sync_buffer_idx + 2)
            if lane_id == _V_LANE:
                T.copy(v_scale_reciprocal[:], v_scale_reciprocal_ub[:])
                T.ascend_set_flag("MTE2_V", 1)
                T.ascend_wait_flag("MTE2_V", 1)
            if lane_id == _V_LANE and prefetch_v:
                # Reuse the unoccupied Fixpipe destination as V input buffers.
                prefetch_row = tile_start * tile_rows + subblock_id * rows_per_subblock
                prefetch_rows = T.min(rows_per_subblock, activations.shape[0] - prefetch_row)
                if prefetch_rows > 0:
                    T.copy(
                        activations[prefetch_row : prefetch_row + prefetch_rows, :],
                        vector_input_ub[0, :prefetch_rows, :],
                    )
                T.ascend_set_flag("MTE2_V", 0)
            for tile_offset in T.serial(tile_end - tile_start):
                buffer_idx = tile_offset % buffer_count
                row_start = T.alloc_var(
                    "int32", (tile_start + tile_offset) * tile_rows + subblock_id * rows_per_subblock
                )
                valid_rows = T.alloc_var("int32", T.max(0, T.min(rows_per_subblock, activations.shape[0] - row_start)))
                if lane_id != _Q_LANE and valid_rows > 0:
                    token_start = T.truncdiv(row_start, num_kv_heads)
                    token_end = T.truncdiv(row_start + valid_rows - 1, num_kv_heads) + 1
                    T.copy(slots[token_start:token_end], slot_mapping_ub[0 : token_end - token_start])
                    T.ascend_set_flag("MTE2_S", 0)
                if lane_id != _V_LANE or rotate_v:
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", buffer_idx)
                else:
                    if tile_offset + 1 < tile_end - tile_start:
                        next_buffer_idx = (tile_offset + 1) % buffer_count
                        if tile_offset > 0:
                            T.ascend_wait_flag("V_MTE2", 0)
                        next_row_start = row_start + tile_rows
                        next_valid_rows = T.min(rows_per_subblock, activations.shape[0] - next_row_start)
                        if next_valid_rows > 0:
                            T.copy(
                                activations[next_row_start : next_row_start + next_valid_rows, :],
                                vector_input_ub[next_buffer_idx, :next_valid_rows, :],
                            )
                        T.ascend_set_flag("MTE2_V", next_buffer_idx)
                    T.ascend_wait_flag("MTE2_V", buffer_idx)
                if tile_offset >= buffer_count:
                    T.ascend_wait_flag("MTE3_V", buffer_idx)
                if valid_rows > 0:
                    if lane_id == _V_LANE and pair_v_rows:
                        quantize_v_pair(
                            vector_input_ub, packed_ub, v_scale_reciprocal_ub, row_start, valid_rows, buffer_idx
                        )
                    else:
                        quantize_rows(
                            lane_id,
                            vector_input_ub,
                            packed_ub,
                            qk_scales_ub,
                            v_scale_reciprocal_ub,
                            row_start,
                            valid_rows,
                            buffer_idx,
                            num_kv_heads,
                        )
                if lane_id != _V_LANE or rotate_v:
                    T.ascend_cross_core_set_flag(4, "PIPE_V", buffer_idx + 2)
                elif tile_offset + buffer_count < tile_end - tile_start:
                    T.ascend_set_flag("V_MTE2", 0)
                if valid_rows > 0:
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    if lane_id == _Q_LANE:
                        write_q_outputs(
                            packed_ub,
                            qk_scales_ub,
                            packed_output,
                            q_scales,
                            row_start,
                            valid_rows,
                            buffer_idx,
                            num_kv_heads,
                            n2tgd,
                        )
                    else:
                        T.ascend_wait_flag("MTE2_S", 0)
                        write_kv_cache(
                            lane_id,
                            packed_ub,
                            qk_scales_ub,
                            packed_output,
                            k_scale_cache,
                            slot_mapping_ub,
                            row_start,
                            valid_rows,
                            buffer_idx,
                            num_kv_heads,
                            block_size,
                            page_shift,
                            slot_capacity,
                        )
                        T.ascend_set_flag("S_MTE2", 0)
                        T.ascend_wait_flag("S_MTE2", 0)
                T.ascend_set_flag("MTE3_V", buffer_idx)
            for sync_buffer_idx in T.unroll(buffer_count):
                if tile_end - tile_start > sync_buffer_idx:
                    T.ascend_wait_flag("MTE3_V", sync_buffer_idx)

    num_pages = T.dynamic("num_pages")
    page_stride_bytes = T.dynamic("page_stride_bytes", "int64")
    kv_cache_spec: _CacheTensorSpec
    k_scale_spec: _CacheTensorSpec
    if is_nz:
        # Flatten each head with its payload columns or 16-token K-scale blocks.
        kv_nz_columns, tokens_per_page, k_scale_blocks = T.dynamic("kv_nz_columns, tokens_per_page, k_scale_blocks")
        kv_cache_spec = (
            (num_pages, kv_nz_columns, tokens_per_page, 32),
            (page_stride_bytes, tokens_per_page * 32, 32, 1),
            "uint8",
        )
        k_scale_spec = (
            (num_pages, k_scale_blocks, nz_cols_per_head, 16, 2),
            (page_stride_bytes, packed_row_bytes, 32, 2, 1),
            "uint8",
        )
    elif is_bbnd:
        # Each page row represents one (token, KV head).
        page_rows = T.dynamic("page_rows")
        kv_cache_spec = ((num_pages, page_rows, packed_row_bytes), (page_stride_bytes, packed_row_bytes, 1), "uint8")
        k_scale_spec = ((num_pages, page_rows, scale_row_bytes), (page_stride_bytes, scale_row_bytes, 1), "uint8")
    else:
        cache_kv_heads, tokens_per_page = T.dynamic("cache_kv_heads, tokens_per_page")
        kv_cache_spec = (
            (num_pages, cache_kv_heads, tokens_per_page, packed_row_bytes),
            (page_stride_bytes, tokens_per_page * packed_row_bytes, packed_row_bytes, 1),
            "uint8",
        )
        k_scale_spec = (
            (num_pages, cache_kv_heads, tokens_per_page, scale_row_bytes),
            (page_stride_bytes, tokens_per_page * scale_row_bytes, scale_row_bytes, 1),
            "uint8",
        )

    @T.prim_func
    def qkv(
        query: T.Tensor((q_rows, head_size), "bfloat16"),
        key: T.Tensor((kv_rows, head_size), "bfloat16"),
        value: T.Tensor((kv_rows, head_size), "bfloat16"),
        qk_rotation_t: T.Tensor((head_size, head_size), "bfloat16"),
        v_rotation_t: T.Tensor((head_size, head_size), "bfloat16"),
        v_scale_reciprocal: T.Tensor((kv_heads * head_size,), "bfloat16"),
        slots: T.Tensor((num_tokens,), slot_dtype_name),
        q_packed: T.Tensor((q_packed_bytes,), "uint8"),
        q_scales: T.Tensor((q_rows, scale_row_bytes), "uint8"),
        k_cache: T.StridedTensor(*kv_cache_spec),
        v_cache: T.StridedTensor(*kv_cache_spec),
        k_scale_cache: T.StridedTensor(*k_scale_spec),
        block_size: T.int32,
        page_shift: T.int32,
        slot_capacity: T.int64,
        n2tgd: T.int32,
        total_blocks: T.int32,
        q_blocks: T.int32,
        k_blocks: T.int32,
    ):
        with T.Kernel(total_blocks) as block_id:
            activation_l1 = T.alloc_l1((buffer_count, rotation_slices, tile_rows, slice_width), "bfloat16")
            rotation_l1 = T.alloc_l1((rotation_slices, head_size, slice_width), "bfloat16")
            accumulator_l0c = T.alloc_l0c((buffer_count, tile_rows, head_size), "float32")
            vector_input_ub = T.alloc_shared((buffer_count, tile_rows, head_size), "bfloat16")
            packed_ub = T.alloc_shared((buffer_count * rows_per_subblock * packed_row_bytes,), "uint8")
            qk_scales_ub = T.alloc_shared((buffer_count * rows_per_subblock, packed_row_bytes), "uint8")
            if block_id < q_blocks:
                process_qkv_lane(
                    _Q_LANE,
                    query,
                    qk_rotation_t,
                    q_packed,
                    q_scales,
                    k_scale_cache,
                    v_scale_reciprocal,
                    slots,
                    activation_l1,
                    rotation_l1,
                    accumulator_l0c,
                    vector_input_ub,
                    packed_ub,
                    qk_scales_ub,
                    kv_heads,
                    block_size,
                    page_shift,
                    slot_capacity,
                    n2tgd,
                    block_id,
                    q_blocks,
                )
            elif block_id < q_blocks + k_blocks:
                process_qkv_lane(
                    _K_LANE,
                    key,
                    qk_rotation_t,
                    k_cache,
                    q_scales,
                    k_scale_cache,
                    v_scale_reciprocal,
                    slots,
                    activation_l1,
                    rotation_l1,
                    accumulator_l0c,
                    vector_input_ub,
                    packed_ub,
                    qk_scales_ub,
                    kv_heads,
                    block_size,
                    page_shift,
                    slot_capacity,
                    n2tgd,
                    block_id - q_blocks,
                    k_blocks,
                )
            else:
                process_qkv_lane(
                    _V_LANE,
                    value,
                    v_rotation_t,
                    v_cache,
                    q_scales,
                    k_scale_cache,
                    v_scale_reciprocal,
                    slots,
                    activation_l1,
                    rotation_l1,
                    accumulator_l0c,
                    vector_input_ub,
                    packed_ub,
                    qk_scales_ub,
                    kv_heads,
                    block_size,
                    page_shift,
                    slot_capacity,
                    n2tgd,
                    block_id - q_blocks - k_blocks,
                    total_blocks - q_blocks - k_blocks,
                )

    return qkv


@lru_cache(maxsize=512)
def _schedule(q_rows: int, kv_rows: int, available_cores: int, n2tgd: bool) -> tuple[int, tuple[int, int, int]]:
    """Split blocks by row count, reserving one extra K block for TND and two for N2TGD."""
    total_rows = q_rows + 2 * kv_rows
    if total_rows <= available_cores * 32 * 2:
        tile_rows = 32
    elif total_rows >= available_cores * 128 * 10:
        tile_rows = 128
    else:
        tile_rows = 64

    q_tiles = (q_rows + tile_rows - 1) // tile_rows
    kv_tiles = (kv_rows + tile_rows - 1) // tile_rows
    if q_tiles + 2 * kv_tiles <= available_cores:
        return tile_rows, (q_tiles, kv_tiles, kv_tiles)

    base_kv_blocks = max(1, round(available_cores * kv_rows / total_rows))
    v_blocks = min(kv_tiles, base_kv_blocks)
    # K also scatters dynamic scales. Take its extra blocks from Q, keeping at least one for Q.
    k_blocks = min(kv_tiles, base_kv_blocks + 1 + int(n2tgd), available_cores - v_blocks - 1)
    q_blocks = available_cores - k_blocks - v_blocks
    return tile_rows, (q_blocks, k_blocks, v_blocks)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _validate_heads(q_heads: int, kv_heads: int) -> None:
    _require(1 <= kv_heads <= 16, f"Expected 1 to 16 KV heads, got {kv_heads}")
    _require(q_heads > 0 and q_heads % kv_heads == 0, "Expected positive Q heads divisible by KV heads")


def _validate_cache_views(
    cache_views: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    kv_layout: str,
    kv_heads: int,
    device: torch.device,
    num_tokens: int,
    head_size: int,
) -> tuple[int, int]:
    """Validate each page payload and its separation from the other strided views."""
    _require(kv_layout in _CACHE_LAYOUTS, f"Unsupported MXFP4 cache layout {kv_layout}")
    k_cache = cache_views[0]
    is_nz = kv_layout == "PA_NZ"
    is_bnbd = kv_layout == "PA_BNBD"
    _require(k_cache.ndim == (5 if is_nz else 4) and k_cache.size(0) > 0, "Expected nonempty paged cache")
    num_pages, page_stride_bytes = k_cache.size(0), k_cache.stride(0)
    block_size = k_cache.shape[3 if is_nz else 2 if is_bnbd else 1]
    _require(block_size in (128, 256, 512, 1024) and page_stride_bytes % 32 == 0, "Invalid MXFP4 cache geometry")
    packed_shape: tuple[int, ...]
    k_scale_shape: tuple[int, ...]
    if is_nz:
        packed_shape = (num_pages, kv_heads, head_size // 64, block_size, 32)
        k_scale_shape = (num_pages, kv_heads, block_size // 16, head_size // 64, 16, 2)
    else:
        page_axes = (num_pages, kv_heads, block_size) if is_bnbd else (num_pages, block_size, kv_heads)
        packed_shape = (*page_axes, head_size // 2)
        k_scale_shape = (*page_axes, head_size // 64, 2)
    page_regions: list[tuple[int, int]] = []

    for cache_view, expected_shape in zip(cache_views, (packed_shape, packed_shape, k_scale_shape), strict=True):
        _require(
            cache_view.shape == expected_shape and cache_view.dtype == torch.uint8 and cache_view.device == device,
            "Expected byte paged views on input device",
        )
        payload_bytes = 1
        for axis in reversed(range(1, len(expected_shape))):
            _require(cache_view.stride(axis) == payload_bytes, "Expected page-contiguous views")
            payload_bytes *= expected_shape[axis]
        base_address = cache_view.data_ptr()
        _require(
            cache_view.stride(0) == page_stride_bytes and page_stride_bytes >= payload_bytes and base_address % 32 == 0,
            "Expected common, aligned page pitch",
        )
        if num_tokens:
            for other_region in page_regions:
                (lower_base, lower_size), (upper_base, upper_size) = sorted(
                    (other_region, (base_address, payload_bytes))
                )
                page_delta, byte_offset = divmod(upper_base - lower_base, page_stride_bytes)
                _require(
                    page_delta >= num_pages
                    or (
                        byte_offset >= lower_size
                        and (page_delta + 1 >= num_pages or byte_offset + upper_size <= page_stride_bytes)
                    ),
                    "MXFP4 cache page payloads must not overlap",
                )
        page_regions.append((base_address, payload_bytes))

    return num_pages, block_size


def _make_cache_views(
    cache_views: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    kv_layout: str,
    num_pages: int,
    kv_heads: int,
    block_size: int,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flatten contiguous axes of the K, V and K-scale views for the kernel."""
    k_cache, v_cache, k_scale_cache = cache_views
    if kv_layout == "PA_NZ":
        k_cache = k_cache.view(num_pages, kv_heads * (head_size // 64), block_size, 32)
        v_cache = v_cache.view(num_pages, kv_heads * (head_size // 64), block_size, 32)
        k_scale_cache = k_scale_cache.view(num_pages, kv_heads * (block_size // 16), head_size // 64, 16, 2)
    elif kv_layout == "PA_BBND":
        k_cache = k_cache.view(num_pages, kv_heads * block_size, head_size // 2)
        v_cache = v_cache.view(num_pages, kv_heads * block_size, head_size // 2)
        k_scale_cache = k_scale_cache.view(num_pages, kv_heads * block_size, head_size // 32)
    else:
        k_scale_cache = k_scale_cache.view(num_pages, kv_heads, block_size, head_size // 32)
    return k_cache, v_cache, k_scale_cache


def _allocate_q_outputs(query: torch.Tensor, key: torch.Tensor, n2tgd: bool) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, q_heads, head_size = query.shape
    kv_heads = key.size(1)
    scale_pairs_per_head = head_size // 64
    q_scale_shape = (
        (kv_heads, num_tokens, q_heads // kv_heads, scale_pairs_per_head, 2)
        if n2tgd
        else (num_tokens, q_heads, scale_pairs_per_head, 2)
    )
    q_packed = query.new_empty((num_tokens * q_heads * (head_size // 2),), dtype=torch.uint8)
    q_scales = query.new_empty((num_tokens * q_heads * (head_size // 32),), dtype=torch.uint8)
    return q_packed.view(num_tokens, q_heads, head_size // 2), q_scales.view(q_scale_shape)


@cache
def _get_device_jit(device_index: int):
    """Keep one lazy TileLang factory per device."""
    if not HAS_TILELANG:
        raise RuntimeError("TileLang with the Ascend backend is required for TileLang QKV preparation")
    import tilelang

    return tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
    )(_make_kernel)


@cache
def _get_kernel(device_index: int, key: _CompileKey):
    # The eager forward before capture must have resolved this executable.
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError(f"MXFP4 QKV kernel missing during ACL Graph capture: {key}")
    return _get_device_jit(device_index)(*key)


def qkv_rotate_quant_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qk_rotation_t: torch.Tensor,
    v_scale_reciprocal: torch.Tensor,
    slots: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    n2tgd: bool,
    kv_layout: str = "PA_NZ",
    *,
    v_rotation_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize V with static reciprocals. Write packed K/V and K scales, and return packed Q and Q scales."""
    device = q.device
    _require(device.type == "npu", "TileLang QKV preparation requires NPU tensors")
    _require(
        all(
            tensor.device == device and tensor.dtype == torch.bfloat16
            for tensor in (q, k, v, qk_rotation_t, v_scale_reciprocal)
        ),
        "Expected BF16 inputs on the same NPU",
    )
    _require(
        q.ndim == k.ndim == 3
        and q.size(-1) == k.size(-1)
        and q.size(-1) in (128, 256)
        and q.size(0) == k.size(0)
        and v.shape == k.shape,
        "Expected TND Q/K/V with equal token counts and head width 128 or 256",
    )
    num_tokens, q_heads, head_size = q.shape
    kv_heads = k.size(1)
    _validate_heads(q_heads, kv_heads)
    _require(max(num_tokens, 1) * q_heads <= 2**32 - 1, "MXFP4 Cube rotation row count exceeds kernel range")
    _require(
        qk_rotation_t.shape == (head_size, head_size)
        and qk_rotation_t.is_contiguous()
        and v_scale_reciprocal.numel() == kv_heads * head_size
        and v_scale_reciprocal.is_contiguous(),
        "Expected contiguous transposed matrix and V scale reciprocals",
    )
    if v_rotation_t is not None:
        _require(
            v_rotation_t.device == device
            and v_rotation_t.dtype == torch.bfloat16
            and v_rotation_t.shape == (head_size, head_size)
            and v_rotation_t.is_contiguous(),
            "V rotation requires a contiguous BF16 [D,D] matrix",
        )
    cache_views = (k_cache, v_cache, k_scale_cache)
    _require(
        slots.device == device
        and slots.shape == (num_tokens,)
        and slots.dtype in _SLOT_TYPES
        and slots.is_contiguous(),
        "Expected contiguous int32 or int64 slots",
    )
    num_pages, block_size = _validate_cache_views(cache_views, kv_layout, kv_heads, device, num_tokens, head_size)
    q_packed, q_scales = _allocate_q_outputs(q, k, n2tgd)
    if not num_tokens:
        return q_packed, q_scales
    with torch.npu.device(device):
        device_props = torch.npu.get_device_properties(device.index)
        _require(device_props.name.startswith("Ascend950"), "TileLang QKV preparation requires Ascend 950")
        available_cores = min(device_props.cube_core_num, device_props.vector_core_num // _VECTOR_SUBBLOCKS_PER_CORE)
        tile_rows, blocks_per_lane = _schedule(num_tokens * q_heads, num_tokens * kv_heads, available_cores, n2tgd)
        compile_key = _CompileKey(
            tile_rows,
            kv_layout,
            v_rotation_t is not None,
            _SLOT_TYPES[slots.dtype],
            q_heads,
            kv_heads,
            head_size,
        )
        launch_kernel = _get_kernel(torch.npu.current_device(), compile_key)
        kernel_cache_views = _make_cache_views(cache_views, kv_layout, num_pages, kv_heads, block_size, head_size)
        launch_kernel(
            *(tensor.contiguous().view(-1, head_size) for tensor in (q, k, v)),
            qk_rotation_t,
            qk_rotation_t if v_rotation_t is None else v_rotation_t,
            v_scale_reciprocal.flatten(),
            slots,
            q_packed.flatten(),
            q_scales.view(-1, head_size // 32),
            *kernel_cache_views,
            block_size,
            block_size.bit_length() - 1,
            num_pages * block_size,
            int(n2tgd),
            sum(blocks_per_lane),
            blocks_per_lane[_Q_LANE],
            blocks_per_lane[_K_LANE],
        )
    return q_packed, q_scales
