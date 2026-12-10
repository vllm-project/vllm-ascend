# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W2A8 routed input sanitization, MXFP8 quantization and output padding."""

import math

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

MX_GROUP = 32
FLOAT32_MAX = 3.4028234663852886e38
FULL_FFN_CHECK_COLUMNS = 4096
FULL_FFN_CHECK_FLAGS = 1024
PERSISTENT_MIN_ROWS = 128
PERSISTENT_TILE_ROWS = 8
PERSISTENT_TILE_COLUMNS = 1024
PREPARE_TILE_COLUMNS = 4096
PREPARE_TILE_ELEMENTS = 8192  # Bound live vectors while widening contiguous row accesses.
# The aligned bitwise specialization is a performance candidate; its actual
# UB allocation must pass the target-device compile smoke, not an input-size estimate.
FINISH_TILE_ELEMENTS = 4096
FINISH_BOUNDARY_TILE_ELEMENTS = 2048  # Preserve the smaller budget for masked boundary/gather temporaries.
FLAG_SLOT_INTS = 8  # One 32-byte output slot per core.


def _persistent_layout(rows, row_bytes, *, tile_rows=PERSISTENT_TILE_ROWS):
    """Partition contiguous rows without sharing partial 32-byte stores."""
    init_device_properties_triton()
    # Flags use four bytes per row; even a two-row data tile must not put
    # different cores' flag writes in the same 32-byte line.
    aligned_rows = max(PERSISTENT_TILE_ROWS, tile_rows, 32 // math.gcd(row_bytes, 32))
    aligned_blocks = aligned_rows // tile_rows
    blocks = triton.cdiv(rows, tile_rows)
    grid = min(triton.cdiv(blocks, aligned_blocks), get_vectorcore_num())
    blocks_per_core = triton.cdiv(triton.cdiv(blocks, grid), aligned_blocks) * aligned_blocks
    return grid, blocks_per_core


def _prepare_tile_shape(width, block_columns=None):
    """Prefer full rows without increasing the tile's vector-element budget."""
    if block_columns is None:
        block_columns = min(PREPARE_TILE_COLUMNS, triton.next_power_of_2(width))
    if (
        type(block_columns) is not int
        or block_columns < MX_GROUP
        or block_columns & (block_columns - 1)
        or block_columns > triton.next_power_of_2(width)
        or block_columns > PREPARE_TILE_ELEMENTS
    ):
        raise ValueError("Prepare column tile must be a power of two between 32 and the bounded padded row width.")
    block_rows = min(PERSISTENT_TILE_ROWS, PREPARE_TILE_ELEMENTS // block_columns)
    return block_rows, block_columns


def _contiguous_finish_layout(rows, width, block_elements):
    """Count full contiguous tiles, without an unrelated row-tile core limit."""
    init_device_properties_triton()
    blocks = triton.cdiv(rows * width, block_elements)
    grid = min(blocks, get_vectorcore_num())
    return grid, triton.cdiv(blocks, grid)


def _finish_tile_shape(width):
    """Keep additional boundary/gather temporaries within the conservative budget."""
    budget = FINISH_TILE_ELEMENTS if width % FINISH_TILE_ELEMENTS == 0 else FINISH_BOUNDARY_TILE_ELEMENTS
    columns = min(PERSISTENT_TILE_COLUMNS, triton.next_power_of_2(width))
    rows = min(PERSISTENT_TILE_ROWS, budget // columns)
    return rows, columns


@triton.jit
def _quantize_groups(values, BLOCK_K: tl.constexpr, GROUP: tl.constexpr):
    grouped = tl.reshape(values, (BLOCK_K // GROUP, GROUP))
    maximum = tl.max(tl.abs(grouped), axis=1)
    bits = maximum.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 255
    codes = exponent - 8 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    codes = tl.where(maximum == 0, 127, tl.maximum(codes, 1))
    inverse = ((254 - codes) << 23).to(tl.float32, bitcast=True)
    scaled = (grouped * inverse[:, None]).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    scaled = tl.minimum(tl.maximum(scaled, -448.0), 448.0)
    return tl.reshape(scaled, (BLOCK_K,)), codes


@triton.jit(do_not_specialize=["INPUT_ROWS"])
def _prepare_activation_kernel(
    hidden_ptr,
    source_row_ptr,
    route_flags_ptr,
    route_metadata_ptr,
    output_ptr,
    output_scale_ptr,
    flags_ptr,
    K: tl.constexpr,
    INPUT_ROWS,
    BLOCK_K: tl.constexpr,
    HAS_SOURCE_ROWS: tl.constexpr,
    HAS_ROUTE_FLAGS: tl.constexpr,
    HAS_ROUTE_METADATA: tl.constexpr,
    GROUP: tl.constexpr,
    FLOAT_MAX: tl.constexpr,
    INITIALIZE_PADDING: tl.constexpr = True,
):
    # Routed inputs can span large expert banks; widen before strides.
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK_K)
    active = columns < K
    if HAS_SOURCE_ROWS:
        source_row = tl.load(source_row_ptr + row)
        source_valid = (source_row >= 0) & (source_row < INPUT_ROWS)
        padding = source_row == -1
    else:
        source_row = row
        source_valid = True
        padding = False
    if HAS_ROUTE_FLAGS:
        route_valid = tl.load(route_flags_ptr) == 1
    else:
        route_valid = True
    if HAS_ROUTE_METADATA:
        live_rows = tl.load(route_metadata_ptr).to(tl.int64)
        route_valid = route_valid & (tl.load(route_metadata_ptr + 1) == 1)
        route_valid = route_valid & (live_rows >= 0) & (live_rows <= INPUT_ROWS)
        source_valid = row < live_rows
        padding = row >= live_rows
    # Padding and invalid routes do not touch BF16 input,
    # and bypass group reductions. Zero has neutral E8M0 code 127.
    if source_valid & route_valid:
        hidden = tl.load(hidden_ptr + source_row * K + columns, mask=active, other=0).to(tl.float32)
        # The wrapper guarantees BF16 input. Keep the *scaled* BF16 RTNE in
        # _quantize_groups, but do not round the unchanged input a second time.
        finite = (hidden == hidden) & (tl.abs(hidden) <= FLOAT_MAX)
        valid = finite
        # Invalid input values must produce finite FP8 bytes.
        safe_rounded = tl.where(active & valid, hidden, 0.0)
        scaled, codes = _quantize_groups(safe_rounded, BLOCK_K, GROUP)
        fp8 = scaled.to(output_ptr.dtype.element_ty, fp_downcast_rounding="rtne")
        tl.store(output_ptr + row * K + columns, fp8, mask=active)
        groups = tl.arange(0, BLOCK_K // GROUP)
        tl.store(output_scale_ptr + row * (K // GROUP) + groups, codes.to(tl.uint8), mask=groups < K // GROUP)
        row_valid = tl.min(tl.where(active, valid, True).to(tl.int32), axis=0)
        tl.store(flags_ptr + row, row_valid)

    elif INITIALIZE_PADDING:
        # Ascend Triton cannot implicitly cast an integer literal to FP8.
        zero_fp8 = tl.full((BLOCK_K,), 0.0, tl.float32).to(output_ptr.dtype.element_ty, fp_downcast_rounding="rtne")
        tl.store(output_ptr + row * K + columns, zero_fp8, mask=active)
        groups = tl.arange(0, BLOCK_K // GROUP)
        tl.store(output_scale_ptr + row * (K // GROUP) + groups, 127, mask=groups < K // GROUP)
        tl.store(flags_ptr + row, (padding & route_valid).to(tl.int32))


@triton.jit(do_not_specialize=["ROWS", "blocks_per_core"])
def _prepare_tiled_kernel(
    hidden_ptr,
    scales_ptr,
    route_flags_ptr,
    route_metadata_ptr,
    output_ptr,
    output_scales_ptr,
    flags_ptr,
    ROWS,
    blocks_per_core,
    K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    QUANTIZED: tl.constexpr,
    HAS_ROUTE_FLAGS: tl.constexpr,
    HAS_ROUTE_METADATA: tl.constexpr,
    FLOAT_MAX: tl.constexpr,
    INITIALIZE_PADDING: tl.constexpr,
    BLOCKS_ALIGNMENT: tl.constexpr,
    IN_PLACE: tl.constexpr = False,
):
    # Bound each core's working set independently of dispatch capacity/K.
    # All partitions start on complete rows and whole scale cache lines.
    route_valid = tl.full((), True, tl.int1)
    if HAS_ROUTE_FLAGS:
        route_valid = tl.load(route_flags_ptr) == 1
    live_rows = ROWS
    if HAS_ROUTE_METADATA:
        live_rows = tl.load(route_metadata_ptr).to(tl.int64)
        route_valid = route_valid & (tl.load(route_metadata_ptr + 1) == 1)
        route_valid = route_valid & (live_rows >= 0) & (live_rows <= ROWS)
    work_rows = ROWS
    if not INITIALIZE_PADDING:
        work_rows = tl.where(route_valid, live_rows, 0)
        # Spread only the live prefix across all cores; partitioning the full
        # capacity would leave most cores idle after EP filters the routes.
        blocks_per_core = (
            tl.cdiv(tl.cdiv(tl.cdiv(work_rows, BLOCK_ROWS), tl.num_programs(0)), BLOCKS_ALIGNMENT) * BLOCKS_ALIGNMENT
        )
    first_block = tl.program_id(0).to(tl.int64) * blocks_per_core
    last_block = tl.minimum(first_block + blocks_per_core, tl.cdiv(work_rows, BLOCK_ROWS))
    for block in range(first_block, last_block):
        rows = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
        present = rows < ROWS
        selected = present & route_valid & (rows < live_rows)
        # Clamp excluded rows as well as masking. Some Ascend lowering paths
        # implement masked row gathers using copies followed by selection.
        source_rows = tl.where(selected, rows, 0)
        row_valid = tl.where(present, route_valid, True).to(tl.int32)
        for column_start in range(0, K, BLOCK_COLUMNS):
            columns = column_start + tl.arange(0, BLOCK_COLUMNS)
            groups = column_start // 32 + tl.arange(0, BLOCK_COLUMNS // 32)
            output_mask = present[:, None] & (columns[None, :] < K)
            scale_mask = present[:, None] & (groups[None, :] < K // 32)
            if not INITIALIZE_PADDING:
                output_mask = output_mask & selected[:, None]
                scale_mask = scale_mask & selected[:, None]
            data = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.uint8)
            codes = tl.full((BLOCK_ROWS, BLOCK_COLUMNS // 32), 127, tl.uint8)
            need_data_store = tl.full((), not IN_PLACE, tl.int1)
            need_scale_store = tl.full((), not IN_PLACE, tl.int1)
            # Entire padding tiles bypass loads, quantization and reductions.
            if route_valid & (block * BLOCK_ROWS < live_rows):
                complete = (block + 1) * BLOCK_ROWS <= live_rows
                if complete:
                    # Interior tiles use affine row addresses and no dynamic
                    # row mask. Only the final column tile may be partial.
                    if K % BLOCK_COLUMNS == 0:
                        values = tl.load(hidden_ptr + rows[:, None] * K + columns[None, :])
                    else:
                        values = tl.load(
                            hidden_ptr + rows[:, None] * K + columns[None, :],
                            mask=columns[None, :] < K,
                            other=0,
                        )
                else:
                    values = tl.load(
                        hidden_ptr + source_rows[:, None] * K + columns[None, :],
                        mask=selected[:, None] & (columns[None, :] < K),
                        other=0,
                    )
                if QUANTIZED:
                    if complete:
                        if K % BLOCK_COLUMNS == 0:
                            scales = tl.load(scales_ptr + rows[:, None] * (K // 32) + groups[None, :])
                        else:
                            scales = tl.load(
                                scales_ptr + rows[:, None] * (K // 32) + groups[None, :],
                                mask=groups[None, :] < K // 32,
                                other=127,
                            )
                    else:
                        scales = tl.load(
                            scales_ptr + source_rows[:, None] * (K // 32) + groups[None, :],
                            mask=selected[:, None] & (groups[None, :] < K // 32),
                            other=127,
                        )
                    finite = (values & 127) != 127
                    scale_finite = scales != 255
                    data_valid_rows = tl.min(finite.to(tl.int32), axis=1)
                    scale_valid_rows = tl.min(scale_finite.to(tl.int32), axis=1)
                    if IN_PLACE:
                        need_data_store = tl.min(data_valid_rows, axis=0) == 0
                        need_scale_store = tl.min(scale_valid_rows, axis=0) == 0
                        if need_data_store:
                            data = tl.where(finite, values, 0).to(tl.uint8)
                        if need_scale_store:
                            codes = tl.where(scale_finite, scales, 127).to(tl.uint8)
                    else:
                        row_valid = row_valid & scale_valid_rows & data_valid_rows
                        data = tl.where(finite, values, 0).to(tl.uint8)
                        codes = tl.where(scale_finite, scales, 127).to(tl.uint8)
                else:
                    values = values.to(tl.float32)
                    finite = (values == values) & (tl.abs(values) <= FLOAT_MAX)
                    safe = tl.where(finite, values, 0.0)
                    scaled, scale_codes = _quantize_groups(
                        tl.reshape(safe, (BLOCK_ROWS * BLOCK_COLUMNS,)), BLOCK_ROWS * BLOCK_COLUMNS, 32
                    )
                    data = (
                        tl.reshape(scaled, (BLOCK_ROWS, BLOCK_COLUMNS))
                        .to(tl.float8e4nv, fp_downcast_rounding="rtne")
                        .to(tl.uint8, bitcast=True)
                    )
                    codes = tl.reshape(scale_codes, (BLOCK_ROWS, BLOCK_COLUMNS // 32)).to(tl.uint8)
                    row_valid = row_valid & tl.min(finite.to(tl.int32), axis=1)
            if route_valid & ((block + 1) * BLOCK_ROWS <= live_rows):
                if need_data_store:
                    if K % BLOCK_COLUMNS == 0:
                        tl.store(output_ptr + rows[:, None] * K + columns[None, :], data)
                    else:
                        tl.store(output_ptr + rows[:, None] * K + columns[None, :], data, mask=columns[None, :] < K)
                if need_scale_store:
                    if K % BLOCK_COLUMNS == 0:
                        tl.store(output_scales_ptr + rows[:, None] * (K // 32) + groups[None, :], codes)
                    else:
                        tl.store(
                            output_scales_ptr + rows[:, None] * (K // 32) + groups[None, :],
                            codes,
                            mask=groups[None, :] < K // 32,
                        )
            else:
                if need_data_store:
                    tl.store(output_ptr + rows[:, None] * K + columns[None, :], data, mask=output_mask)
                if need_scale_store:
                    tl.store(output_scales_ptr + rows[:, None] * (K // 32) + groups[None, :], codes, mask=scale_mask)
        if not IN_PLACE:
            tl.store(flags_ptr + rows, row_valid, mask=present if INITIALIZE_PADDING else selected)


def _launch_tiled_prepare(
    hidden,
    scales,
    route_flags,
    route_metadata,
    output,
    output_scales,
    flags,
    *,
    quantized,
    initialize_padding,
    block_columns=None,
    in_place=False,
):
    rows, width = hidden.shape
    block_rows, block_columns = _prepare_tile_shape(width, block_columns)
    grid, blocks_per_core = _persistent_layout(rows, width // MX_GROUP, tile_rows=block_rows)
    _prepare_tiled_kernel[(grid,)](
        hidden,
        hidden if scales is None else scales,
        hidden if route_flags is None else route_flags,
        hidden if route_metadata is None else route_metadata,
        output,
        output_scales,
        flags,
        ROWS=rows,
        blocks_per_core=blocks_per_core,
        K=width,
        BLOCK_ROWS=block_rows,
        BLOCK_COLUMNS=block_columns,
        QUANTIZED=quantized,
        HAS_ROUTE_FLAGS=route_flags is not None,
        HAS_ROUTE_METADATA=route_metadata is not None,
        FLOAT_MAX=FLOAT32_MAX,
        INITIALIZE_PADDING=initialize_padding,
        BLOCKS_ALIGNMENT=max(PERSISTENT_TILE_ROWS, block_rows, 32 // math.gcd(width // MX_GROUP, 32)) // block_rows,
        IN_PLACE=in_place,
    )


def prepare_activation(hidden, *, source_rows=None, route_flags=None, route_metadata=None, initialize_padding=True):
    if not initialize_padding and (route_metadata is None or source_rows is not None):
        raise ValueError("Skipping activation padding requires identity route metadata without a gather.")
    rows, width = hidden.shape
    output = torch.empty((rows, width), device=hidden.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, width // MX_GROUP), device=hidden.device, dtype=torch.uint8)
    flags = torch.empty((rows,), device=hidden.device, dtype=torch.int32)
    if rows == 0:
        return output.view(torch.uint8), scales, flags
    if rows >= PERSISTENT_MIN_ROWS and source_rows is None:
        _launch_tiled_prepare(
            hidden,
            None,
            route_flags,
            route_metadata,
            output.view(torch.uint8),
            scales,
            flags,
            quantized=False,
            initialize_padding=initialize_padding,
        )
        return output.view(torch.uint8), scales, flags
    _prepare_activation_kernel[(rows,)](
        hidden,
        hidden if source_rows is None else source_rows,
        hidden if route_flags is None else route_flags,
        hidden if route_metadata is None else route_metadata,
        output,
        scales,
        flags,
        K=width,
        INPUT_ROWS=hidden.shape[0],
        BLOCK_K=triton.next_power_of_2(width),
        HAS_SOURCE_ROWS=source_rows is not None,
        HAS_ROUTE_FLAGS=route_flags is not None,
        HAS_ROUTE_METADATA=route_metadata is not None,
        GROUP=MX_GROUP,
        FLOAT_MAX=FLOAT32_MAX,
        INITIALIZE_PADDING=initialize_padding,
    )
    return output.view(torch.uint8), scales, flags


@triton.jit
def _prepare_routed_quantized_kernel(
    data_ptr,
    scales_ptr,
    route_flags_ptr,
    route_metadata_ptr,
    output_ptr,
    output_scales_ptr,
    flags_ptr,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INITIALIZE_PADDING: tl.constexpr = True,
    IN_PLACE: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    live = tl.load(route_metadata_ptr).to(tl.int64)
    route_valid = (tl.load(route_flags_ptr) == 1) & (tl.load(route_metadata_ptr + 1) == 1)
    route_valid = route_valid & (live >= 0) & (live <= ROWS)
    selected = route_valid & (row < live)
    cols = tl.arange(0, BLOCK_K)
    groups = tl.arange(0, BLOCK_K // 32)
    if selected:
        data = tl.load(data_ptr + row * K + cols, mask=cols < K, other=0)
        scales = tl.load(scales_ptr + row * (K // 32) + groups, mask=groups < K // 32, other=127)
        data_valid = (data & 127) != 127
        scale_valid = scales != 255
        row_data_valid = tl.min(tl.where(cols < K, data_valid, True).to(tl.int32), axis=0)
        row_scale_valid = tl.min(tl.where(groups < K // 32, scale_valid, True).to(tl.int32), axis=0)
        if (not IN_PLACE) or (row_data_valid == 0):
            tl.store(output_ptr + row * K + cols, tl.where(data_valid, data, 0), mask=cols < K)
        if (not IN_PLACE) or (row_scale_valid == 0):
            tl.store(
                output_scales_ptr + row * (K // 32) + groups, tl.where(scale_valid, scales, 127), mask=groups < K // 32
            )
        if not IN_PLACE:
            tl.store(flags_ptr + row, (row_data_valid & row_scale_valid).to(tl.int32))
    elif INITIALIZE_PADDING:
        # Do not read stale routed padding. Preserve deterministic safe bytes
        # even when the native projection skips the unused capacity.
        tl.store(output_ptr + row * K + cols, 0, mask=cols < K)
        tl.store(output_scales_ptr + row * (K // 32) + groups, 127, mask=groups < K // 32)
        tl.store(flags_ptr + row, route_valid.to(tl.int32))


def prepare_routed_quantized(hidden, scales, route_flags, route_metadata, *, initialize_padding=True, in_place=False):
    if route_metadata is None:
        raise ValueError("Quantized activation preparation requires identity route metadata.")
    if in_place and initialize_padding:
        raise ValueError("In-place quantized preparation requires initialize_padding=False.")
    rows, width = hidden.shape
    hidden_bytes = hidden.view(torch.uint8)
    scale_bytes = scales.view(torch.uint8)
    if in_place:
        data_out = hidden_bytes
        scales_out = scale_bytes.reshape(rows, width // MX_GROUP)
    else:
        data_out = torch.empty((rows, width), dtype=torch.uint8, device=hidden.device)
        scales_out = torch.empty((rows, width // MX_GROUP), dtype=torch.uint8, device=hidden.device)
    flags = None if in_place else torch.empty((rows,), dtype=torch.int32, device=hidden.device)
    if rows == 0:
        return data_out, scales_out, flags
    if rows >= PERSISTENT_MIN_ROWS or (in_place and (width // MX_GROUP) % 32):
        # In-place scale repair must not race a neighbouring row's read/write
        # in the same 32-byte line. Aligned row partitions also cover small M.
        _launch_tiled_prepare(
            hidden_bytes,
            scale_bytes,
            route_flags,
            route_metadata,
            data_out,
            scales_out,
            flags,
            quantized=True,
            initialize_padding=initialize_padding,
            in_place=in_place,
        )
        return data_out, scales_out, flags
    _prepare_routed_quantized_kernel[(rows,)](
        hidden_bytes,
        scale_bytes,
        route_flags,
        route_metadata,
        data_out,
        scales_out,
        flags,
        ROWS=rows,
        K=width,
        BLOCK_K=triton.next_power_of_2(width),
        INITIALIZE_PADDING=initialize_padding,
        IN_PLACE=in_place,
    )
    return data_out, scales_out, flags


@triton.jit(do_not_specialize=["ROWS"])
def _finish_full_ffn_kernel(
    output_ptr,
    input_flags_ptr,
    route_flags_ptr,
    route_metadata_ptr,
    block_flags_ptr,
    ROWS,
    WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    COLUMN_BLOCKS: tl.constexpr,
    INPUT_FLAGS_LIVE_ONLY: tl.constexpr = False,
    INPUT_FLAGS_SCALAR: tl.constexpr = False,
    FLAG_STRIDE: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    column_block = tl.program_id(1)
    live_rows = tl.load(route_metadata_ptr).to(tl.int64)
    route_valid = (tl.load(route_metadata_ptr + 1) == 1) & (live_rows >= 0) & (live_rows <= ROWS)
    route_valid = route_valid & (tl.load(route_flags_ptr) == 1)
    selected = route_valid & (row < live_rows)
    columns = column_block.to(tl.int64) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK).to(tl.int64)
    active = columns < WIDTH
    # Each program owns one row/column tile. Do not serialize all decode
    # capacity on a single core merely because preparation produced one flag.
    output_valid = tl.full((), True, tl.int1)
    if selected:
        if WIDTH % COLUMN_BLOCK == 0:
            values = tl.load(output_ptr + row * WIDTH + columns)
        else:
            values = tl.load(output_ptr + row * WIDTH + columns, mask=active, other=0)
        # Bitwise BF16 exponent check avoids FP32 conversion and abs/int32 UB bloat.
        # Clearing bit 15 keeps values in [0, 0x7F80]; 0x7F80 iff NaN or ±Inf.
        exp = values.to(tl.int16, bitcast=True) & 0x7F80
        output_valid = tl.max(exp, axis=0) != 0x7F80
        # Finite live output is read-only. The data-dependent store is only
        # compiled into the exceptional path, never issued for normal output.
        if not output_valid:
            tl.store(output_ptr + row * WIDTH + columns, 0, mask=active & (exp == 0x7F80))
    else:
        # Padding is write-only even when it contains stale graph NaNs.
        if WIDTH % COLUMN_BLOCK == 0:
            tl.store(output_ptr + row * WIDTH + columns, 0)
        else:
            tl.store(output_ptr + row * WIDTH + columns, 0, mask=active)
    if INPUT_FLAGS_SCALAR:
        input_valid = tl.load(input_flags_ptr) == 1
    elif INPUT_FLAGS_LIVE_ONLY:
        input_valid = tl.load(input_flags_ptr + row, mask=selected, other=1) == 1
    else:
        input_valid = tl.load(input_flags_ptr + row) == 1
    valid = route_valid & input_valid & output_valid
    slots = tl.arange(0, FLAG_STRIDE)
    address = block_flags_ptr + (row * COLUMN_BLOCKS + column_block) * FLAG_STRIDE + slots
    # Real launches give every program an exclusive 32-byte status slot.
    tl.store(address, tl.where(slots == 0, valid.to(tl.int32), 1))


@triton.jit(do_not_specialize=["ROWS", "blocks_per_core"])
def _finish_full_ffn_tiled_kernel(
    output_ptr,
    input_flags_ptr,
    route_flags_ptr,
    route_metadata_ptr,
    block_flags_ptr,
    ROWS,
    blocks_per_core,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    FLAG_STRIDE: tl.constexpr,
    INPUT_FLAGS_LIVE_ONLY: tl.constexpr,
    BLOCKS_ALIGNMENT: tl.constexpr = 1,
    INPUT_FLAGS_SCALAR: tl.constexpr = False,
    FINAL_VALIDITY: tl.constexpr = False,
    FLAG_BLOCK: tl.constexpr = 1024,
    MAX_TILE_ELEMENTS: tl.constexpr = FINISH_TILE_ELEMENTS,
    ALIGNED_TILE_ELEMENTS: tl.constexpr = FINISH_TILE_ELEMENTS,
    BOUNDARY_TILE_ELEMENTS: tl.constexpr = FINISH_BOUNDARY_TILE_ELEMENTS,
):
    core = tl.program_id(0).to(tl.int64)
    live_rows = tl.load(route_metadata_ptr).to(tl.int64)
    route_valid = (tl.load(route_flags_ptr) == 1) & (tl.load(route_metadata_ptr + 1) == 1)
    route_valid = route_valid & (live_rows >= 0) & (live_rows <= ROWS)
    live_rows = tl.where(route_valid, live_rows, 0)
    core_valid = route_valid.to(tl.int32)
    if INPUT_FLAGS_SCALAR:
        core_valid = core_valid & (tl.load(input_flags_ptr) == 1).to(tl.int32)
    else:
        # Input status is tiny compared with output. Read it independently of
        # output tiles so every flag is checked once, including narrow rows
        # that straddle contiguous output blocks.
        flag_rows = live_rows if INPUT_FLAGS_LIVE_ONLY else ROWS
        flag_rows_per_core = tl.cdiv(flag_rows, tl.num_programs(0))
        first_flag = core * flag_rows_per_core
        last_flag = tl.minimum(first_flag + flag_rows_per_core, flag_rows)
        flag_offsets = tl.arange(0, FLAG_BLOCK).to(tl.int64)
        for flag_start in range(first_flag, last_flag, FLAG_BLOCK):
            flag_indices = flag_start + flag_offsets
            flags = tl.load(input_flags_ptr + flag_indices, mask=flag_indices < last_flag, other=1)
            core_valid = core_valid & tl.min((flags == 1).to(tl.int32), axis=0)

    # blocks_per_core/BLOCKS_ALIGNMENT remain accepted for older diagnostic
    # callers; runtime work is partitioned below by contiguous element blocks.
    # Flatten the physical output so an interior load/store is a single
    # contiguous span, rather than BLOCK_ROWS strided column slices.
    # Finish needs more UB than its input vector alone: conversion, masks,
    # reduction and compiler-generated buffers all contribute. Bound legacy
    # diagnostic callers too, not just the production launcher's tile shape.
    # Host integer constants are valid defaults, but the JIT body must use
    # constexpr parameters instead of reading those globals directly.
    ELEMENTS: tl.constexpr = min(
        BLOCK_ROWS * BLOCK_COLUMNS,
        MAX_TILE_ELEMENTS,
        ALIGNED_TILE_ELEMENTS if WIDTH % ALIGNED_TILE_ELEMENTS == 0 else BOUNDARY_TILE_ELEMENTS,
    )
    # Keep only the scalar base wide. Tile-local offsets are bounded by the
    # compile-time vector size and do not need an extra int64 vector in UB.
    offsets = tl.arange(0, ELEMENTS)
    total_elements = tl.full((), ROWS, tl.int64) * WIDTH
    live_elements = live_rows * WIDTH
    total_blocks = tl.cdiv(total_elements, ELEMENTS)
    live_blocks = tl.cdiv(live_elements, ELEMENTS)
    # The only live/padding boundary block belongs to the live region. All
    # other ownership boundaries are full tiles (and thus 32-byte aligned),
    # even when WIDTH itself is not aligned. Both regions use all cores.
    for region in tl.static_range(0, 2):
        if region == 0:
            region_begin = 0
            region_end = live_blocks
        else:
            region_begin = live_blocks
            region_end = total_blocks
        region_blocks_per_core = tl.cdiv(region_end - region_begin, tl.num_programs(0))
        first_block = region_begin + core * region_blocks_per_core
        last_block = tl.minimum(first_block + region_blocks_per_core, region_end)
        for block in range(first_block, last_block):
            block_start = block * ELEMENTS
            address = output_ptr + block_start + offsets
            if block_start + ELEMENTS <= live_elements:
                values = tl.load(address)
                exp = values.to(tl.int16, bitcast=True) & 0x7F80
                tile_valid = (tl.max(exp, axis=0) != 0x7F80).to(tl.int32)
                if tile_valid == 0:
                    tl.store(address, 0, mask=exp == 0x7F80)
                core_valid = core_valid & tile_valid
            elif block_start >= live_elements:
                # Never load stale/poison padding, even when all routes fail.
                if WIDTH % ELEMENTS == 0:
                    tl.store(address, 0)
                else:
                    if block_start + ELEMENTS <= total_elements:
                        tl.store(address, 0)
                    else:
                        tl.store(address, 0, mask=offsets < total_elements - block_start)
            else:
                # With aligned rows (e.g. WIDTH=4096, ELEMENTS=4096), every
                # live_rows boundary is also a tile boundary. Omit the gather
                # branch and its temporary buffers from that specialization.
                if WIDTH % ELEMENTS != 0:
                    selected = offsets < live_elements - block_start
                    source_offsets = tl.where(selected, offsets, 0)
                    values = tl.load(output_ptr + block_start + source_offsets, mask=selected, other=0)
                    exp = values.to(tl.int16, bitcast=True) & 0x7F80
                    tl.store(
                        address, 0, mask=(offsets < total_elements - block_start) & ((exp == 0x7F80) | (~selected))
                    )
                    core_valid = core_valid & (tl.max(exp, axis=0) != 0x7F80).to(tl.int32)
    if FINAL_VALIDITY:
        # This specialization is launched with exactly one program. It needs
        # neither atomics nor a second global reduction kernel.
        tl.store(block_flags_ptr, core_valid == 1)
    else:
        slots = tl.arange(0, FLAG_STRIDE)
        tl.store(block_flags_ptr + core * FLAG_STRIDE + slots, tl.where(slots == 0, core_valid, 1))


@triton.jit(do_not_specialize=["FLAGS"])
def _reduce_full_ffn_validity_kernel(
    block_flags_ptr, validity_ptr, FLAGS, BLOCK: tl.constexpr, FLAG_STRIDE: tl.constexpr = 1
):
    # A bounded register tile keeps large prefill capacities from generating a
    # capacity-sized reduction vector or a distinct compiled specialization.
    offsets = tl.arange(0, BLOCK).to(tl.int64)
    valid = tl.full((BLOCK,), 1, tl.int32)
    for start in range(0, FLAGS, BLOCK):
        indices = start.to(tl.int64) + offsets
        flags = tl.load(block_flags_ptr + indices * FLAG_STRIDE, mask=indices < FLAGS, other=1)
        valid = valid & (flags == 1).to(tl.int32)
    tl.store(validity_ptr, tl.min(valid, axis=0) == 1)


def finish_full_ffn(
    output,
    input_flags,
    route_flags,
    route_metadata,
    validity,
    *,
    input_flags_live_only=False,
    input_flags_scalar=False,
):
    rows, width = output.shape
    if rows < PERSISTENT_MIN_ROWS and width * output.element_size() % 32:
        # Unaligned physical rows could share a partial 32-byte output store.
        # Keep the serial fallback for these uncommon widths. Model width 4096
        # uses row-parallel checking and a separate final status reduction.
        block_rows, block_columns = _finish_tile_shape(width)
        _finish_full_ffn_tiled_kernel[(1,)](
            output,
            input_flags,
            route_flags,
            route_metadata,
            validity,
            ROWS=rows,
            blocks_per_core=triton.cdiv(rows, block_rows),
            WIDTH=width,
            BLOCK_ROWS=block_rows,
            BLOCK_COLUMNS=block_columns,
            FLAG_STRIDE=1,
            INPUT_FLAGS_LIVE_ONLY=input_flags_live_only,
            INPUT_FLAGS_SCALAR=input_flags_scalar,
            FINAL_VALIDITY=True,
        )
        # No scratch allocation: callers may retain this already-owned status.
        return validity
    if rows >= PERSISTENT_MIN_ROWS:
        block_rows, block_columns = _finish_tile_shape(width)
        grid, blocks_per_core = _contiguous_finish_layout(rows, width, block_rows * block_columns)
        block_flags = torch.empty((grid * FLAG_SLOT_INTS,), dtype=torch.int32, device=output.device)
        _finish_full_ffn_tiled_kernel[(grid,)](
            output,
            input_flags,
            route_flags,
            route_metadata,
            block_flags,
            ROWS=rows,
            blocks_per_core=blocks_per_core,
            WIDTH=width,
            BLOCK_ROWS=block_rows,
            BLOCK_COLUMNS=block_columns,
            FLAG_STRIDE=FLAG_SLOT_INTS,
            INPUT_FLAGS_LIVE_ONLY=input_flags_live_only,
            INPUT_FLAGS_SCALAR=input_flags_scalar,
        )
        _reduce_full_ffn_validity_kernel[(1,)](
            block_flags,
            validity,
            FLAGS=grid,
            BLOCK=triton.next_power_of_2(grid),
            FLAG_STRIDE=FLAG_SLOT_INTS,
        )
        return block_flags
    column_block = min(FULL_FFN_CHECK_COLUMNS, triton.next_power_of_2(width))
    column_blocks = triton.cdiv(width, column_block)
    flag_count = rows * column_blocks
    block_flags = torch.empty((flag_count * FLAG_SLOT_INTS,), dtype=torch.int32, device=output.device)
    _finish_full_ffn_kernel[(rows, column_blocks)](
        output,
        input_flags,
        route_flags,
        route_metadata,
        block_flags,
        ROWS=rows,
        WIDTH=width,
        COLUMN_BLOCK=column_block,
        COLUMN_BLOCKS=column_blocks,
        INPUT_FLAGS_LIVE_ONLY=input_flags_live_only,
        INPUT_FLAGS_SCALAR=input_flags_scalar,
        FLAG_STRIDE=FLAG_SLOT_INTS,
    )
    _reduce_full_ffn_validity_kernel[(1,)](
        block_flags,
        validity,
        FLAGS=flag_count,
        BLOCK=min(FULL_FFN_CHECK_FLAGS, triton.next_power_of_2(flag_count)),
        FLAG_STRIDE=FLAG_SLOT_INTS,
    )
    return block_flags


@triton.jit(do_not_specialize=["ROWS"])
def _clear_output_padding_kernel(output_ptr, metadata_ptr, ROWS, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # Metadata contains the validated live count (zero for invalid routes).
    live_elements = tl.load(metadata_ptr).to(tl.int64) * WIDTH
    total_elements = tl.full((), ROWS, tl.int64) * WIDTH
    first_tile = live_elements // BLOCK + tl.program_id(0).to(tl.int64)
    for tile in range(first_tile, tl.cdiv(total_elements, BLOCK), tl.num_programs(0)):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        tl.store(output_ptr + offsets, 0, mask=(offsets >= live_elements) & (offsets < total_elements))


def clear_output_padding(output, route_metadata):
    if output.numel() == 0:
        return
    block = FINISH_BOUNDARY_TILE_ELEMENTS
    rows, width = output.shape
    grid, _ = _contiguous_finish_layout(rows, width, block)
    _clear_output_padding_kernel[(grid,)](output, route_metadata, ROWS=rows, WIDTH=width, BLOCK=block)
