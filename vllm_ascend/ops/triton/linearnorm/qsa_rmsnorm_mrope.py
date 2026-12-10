import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import extract_slice, get_vectorcore_num, insert_slice


def _validate_rope_positions(
    positions: torch.Tensor,
    cache: torch.Tensor,
    tensor: torch.Tensor,
    rope_dim: int,
) -> None:
    """Check the direct-gather ABI using metadata only (safe during capture)."""
    if positions.ndim not in (1, 2) or (positions.ndim == 2 and positions.shape[0] != 3):
        raise ValueError("QSA positions must have one or three axes")
    if positions.shape[-1] != tensor.shape[0] or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA positions must be integer positions for every token")
    if cache.ndim != 2 or cache.shape[0] == 0 or cache.shape[1] != rope_dim or cache.stride(1) != 1:
        raise ValueError("QSA rotary cache must have nonempty, contiguous rotary rows")
    if tensor.dtype != torch.bfloat16 or cache.dtype != tensor.dtype:
        raise ValueError("QSA direct rotary gathering requires a BF16 cache and input")
    if positions.device != tensor.device or cache.device != tensor.device:
        raise ValueError("QSA positions, rotary cache and input must share a device")


@triton.jit
def _load_qsa_rotary_pair(
    cos_sin_ptr,
    positions_ptr,
    tok_i64,
    cs_axis_stride,
    cs_tok_stride,
    pos_axis_stride,
    pos_tok_stride,
    max_cache_row,
    rotary_offsets,
    h_mask,
    w_mask,
    HALF_ROPE_DIM: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    GATHER_CACHE: tl.constexpr,
):
    """Load one token's FP32 (cos, sin) pair using contiguous 1D rotary DMA."""
    if GATHER_CACHE:
        if HAS_MROPE:
            pos_row = positions_ptr + tok_i64 * pos_tok_stride
            t_pos = tl.minimum(tl.maximum(tl.load(pos_row).to(tl.int64), 0), max_cache_row)
            h_pos = tl.minimum(tl.maximum(tl.load(pos_row + pos_axis_stride).to(tl.int64), 0), max_cache_row)
            w_pos = tl.minimum(tl.maximum(tl.load(pos_row + 2 * pos_axis_stride).to(tl.int64), 0), max_cache_row)
            t_row = cos_sin_ptr + t_pos * cs_tok_stride
            h_row = cos_sin_ptr + h_pos * cs_tok_stride
            w_row = cos_sin_ptr + w_pos * cs_tok_stride
            cos_t = tl.load(t_row + rotary_offsets).to(tl.float32)
            cos_h = tl.load(h_row + rotary_offsets).to(tl.float32)
            cos_w = tl.load(w_row + rotary_offsets).to(tl.float32)
            sin_t = tl.load(t_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
            sin_h = tl.load(h_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
            sin_w = tl.load(w_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
            cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
            sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
        else:
            position = tl.minimum(
                tl.maximum(tl.load(positions_ptr + tok_i64 * pos_tok_stride).to(tl.int64), 0),
                max_cache_row,
            )
            cache_row = cos_sin_ptr + position * cs_tok_stride
            cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
            sin = tl.load(cache_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
    elif HAS_MROPE:
        cache_row = cos_sin_ptr + tok_i64 * cs_tok_stride
        cos_t = tl.load(cache_row + rotary_offsets).to(tl.float32)
        cos_h = tl.load(cache_row + cs_axis_stride + rotary_offsets).to(tl.float32)
        cos_w = tl.load(cache_row + 2 * cs_axis_stride + rotary_offsets).to(tl.float32)
        sin_t = tl.load(cache_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        sin_h = tl.load(cache_row + cs_axis_stride + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        sin_w = tl.load(cache_row + 2 * cs_axis_stride + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
        sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
    else:
        cache_row = cos_sin_ptr + tok_i64 * cs_tok_stride
        cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
        sin = tl.load(cache_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
    return cos, sin


@triton.jit
def _apply_qsa_norm_rope_2d(
    values,
    weight,
    cos_row,
    sin_row,
    TILE_ROWS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    EPS: tl.constexpr,
):
    """Apply 2D axis=1 FP32 RMSNorm and BF16-rounded RoPE on [TILE_ROWS, BLOCK_DIM]."""
    variance = tl.sum(values * values, axis=1) / HEAD_DIM
    reciprocal_std = tl.rsqrt(variance + EPS)
    normalized = (values * reciprocal_std[:, None] * weight[None, :]).to(tl.bfloat16)

    first = extract_slice(normalized, offsets=(0, 0), sizes=(TILE_ROWS, HALF_ROPE_DIM), strides=(1, 1))
    second = extract_slice(
        normalized, offsets=(0, HALF_ROPE_DIM), sizes=(TILE_ROWS, HALF_ROPE_DIM), strides=(1, 1)
    )
    first_cos = (first * cos_row).to(tl.bfloat16)
    second_sin = (second * sin_row).to(tl.bfloat16)
    second_cos = (second * cos_row).to(tl.bfloat16)
    first_sin = (first * sin_row).to(tl.bfloat16)
    rotated_first = (first_cos - second_sin).to(tl.bfloat16)
    rotated_second = (second_cos + first_sin).to(tl.bfloat16)

    output = insert_slice(
        normalized, rotated_first, offsets=(0, 0), sizes=(TILE_ROWS, HALF_ROPE_DIM), strides=(1, 1)
    )
    return insert_slice(
        output, rotated_second, offsets=(0, HALF_ROPE_DIM), sizes=(TILE_ROWS, HALF_ROPE_DIM), strides=(1, 1)
    )


@triton.jit(
    do_not_specialize=[
        "input_stride_token",
        "input_stride_head",
        "cos_sin_stride_axis",
        "cos_sin_stride_token",
        "output_stride_token",
        "output_stride_head",
        "num_tokens",
        "position_stride_axis",
        "position_stride_token",
        "cache_rows",
    ]
)
def _qsa_rmsnorm_mrope_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    output_ptr,
    input_stride_token,
    input_stride_head,
    weight_stride: tl.constexpr,
    cos_sin_stride_axis,
    cos_sin_stride_token,
    output_stride_token,
    output_stride_head,
    num_tokens,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EPS: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    FLAT_HEADS: tl.constexpr,
    SPLIT_HEADS: tl.constexpr,
    positions_ptr,
    position_stride_axis,
    position_stride_token,
    cache_rows,
    GATHER_CACHE: tl.constexpr,
):
    """Persistent 1D-DMA RMSNorm + MRoPE kernel partitioned across AIV cores."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    if BLOCK_T > 1:
        total_work = tl.cdiv(num_tokens, BLOCK_T)
    elif SPLIT_HEADS:
        total_work = num_tokens * NUM_HEADS
    else:
        total_work = num_tokens
    base_work = total_work // num_progs
    remainder = total_work % num_progs
    if pid < remainder:
        loop_work = base_work + 1
        work_start = pid * loop_work
    else:
        loop_work = base_work
        work_start = pid * base_work + remainder

    # Widen outer/middle strides once per physical core to avoid int32 offset
    # overflow on large batches or non-contiguous views while keeping inner
    # vector DMA contiguous with unit stride.
    zero_i64 = tl.zeros((), dtype=tl.int64)
    in_tok_stride = zero_i64 + input_stride_token
    in_head_stride = zero_i64 + input_stride_head
    out_tok_stride = zero_i64 + output_stride_token
    out_head_stride = zero_i64 + output_stride_head
    cs_axis_stride = zero_i64 + cos_sin_stride_axis
    cs_tok_stride = zero_i64 + cos_sin_stride_token
    pos_axis_stride = zero_i64 + position_stride_axis
    pos_tok_stride = zero_i64 + position_stride_token
    max_cache_row = zero_i64 + cache_rows - 1

    # Hoist invariant norm weight and MRoPE lane masks outside the token loop.
    offsets = tl.arange(0, BLOCK_DIM)
    dim_mask = offsets < HEAD_DIM
    weight = tl.load(weight_ptr + offsets * weight_stride, mask=dim_mask, other=0.0).to(tl.float32) + 1.0

    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    rotary_offsets = tl.arange(0, HALF_ROPE_DIM)
    if HAS_MROPE:
        # Pair indices cycle through t/h/w (0/1/2); avoid vector modulo.
        rotary_mod3 = rotary_offsets - (rotary_offsets // 3) * 3
        h_mask = (rotary_mod3 == 1) & (rotary_offsets < MROPE_SECTION_H * 3)
        w_mask = (rotary_mod3 == 2) & (rotary_offsets < MROPE_SECTION_W * 3)
    else:
        h_mask = None
        w_mask = None
    if FLAT_HEADS:
        TOKEN_ELEMS: tl.constexpr = NUM_HEADS * HEAD_DIM
        TILE_ROWS: tl.constexpr = BLOCK_T * NUM_HEADS
        FLAT_SIZE: tl.constexpr = BLOCK_T * TOKEN_ELEMS
        flat_offsets = tl.arange(0, FLAT_SIZE)

    for work_offset in range(loop_work):
        work_id = work_start + work_offset
        if BLOCK_T > 1:
            tok_base = work_id * BLOCK_T
            tok_base_i64 = zero_i64 + tok_base
            valid_t = tl.minimum(BLOCK_T, num_tokens - tok_base)
            # Static-unrolled 1D FP32 rotary loads with clamped tail indices
            # keep every rotary load contiguous and avoid 2D BF16 mask selects.
            cos_tile = tl.zeros((BLOCK_T, HALF_ROPE_DIM), dtype=tl.float32)
            sin_tile = tl.zeros((BLOCK_T, HALF_ROPE_DIM), dtype=tl.float32)
            for t_i in tl.static_range(BLOCK_T):
                tok_i = tok_base_i64 + tl.minimum(t_i, valid_t - 1)
                cos_i, sin_i = _load_qsa_rotary_pair(
                    cos_sin_ptr,
                    positions_ptr,
                    tok_i,
                    cs_axis_stride,
                    cs_tok_stride,
                    pos_axis_stride,
                    pos_tok_stride,
                    max_cache_row,
                    rotary_offsets,
                    h_mask,
                    w_mask,
                    HALF_ROPE_DIM,
                    HAS_MROPE,
                    GATHER_CACHE,
                )
                cos_tile = insert_slice(
                    cos_tile,
                    cos_i.reshape(1, HALF_ROPE_DIM),
                    offsets=(t_i, 0),
                    sizes=(1, HALF_ROPE_DIM),
                    strides=(1, 1),
                )
                sin_tile = insert_slice(
                    sin_tile,
                    sin_i.reshape(1, HALF_ROPE_DIM),
                    offsets=(t_i, 0),
                    sizes=(1, HALF_ROPE_DIM),
                    strides=(1, 1),
                )
            if NUM_HEADS == 1:
                cos_row = cos_tile
                sin_row = sin_tile
            else:
                cos_row = tl.reshape(
                    tl.broadcast_to(cos_tile[:, None, :], (BLOCK_T, NUM_HEADS, HALF_ROPE_DIM)),
                    (TILE_ROWS, HALF_ROPE_DIM),
                )
                sin_row = tl.reshape(
                    tl.broadcast_to(sin_tile[:, None, :], (BLOCK_T, NUM_HEADS, HALF_ROPE_DIM)),
                    (TILE_ROWS, HALF_ROPE_DIM),
                )

            input_token = input_ptr + tok_base_i64 * in_tok_stride
            output_token = output_ptr + tok_base_i64 * out_tok_stride
            valid_elems = valid_t * TOKEN_ELEMS
            flat_mask = flat_offsets < valid_elems
            # Load BLOCK_T contiguous tokens in one 1D DMA burst and unify
            # RMSNorm on 2D axis=1 ([BLOCK_T * NUM_HEADS, HEAD_DIM]).
            values = (
                tl.load(input_token + flat_offsets, mask=flat_mask, other=0.0)
                .to(tl.float32)
                .reshape(TILE_ROWS, HEAD_DIM)
            )
            output = _apply_qsa_norm_rope_2d(
                values, weight, cos_row, sin_row, TILE_ROWS, HEAD_DIM, HALF_ROPE_DIM, EPS
            )
            tl.store(
                output_token + flat_offsets,
                output.reshape(FLAT_SIZE).to(output_ptr.dtype.element_ty),
                mask=flat_mask,
            )
        else:
            token_id = ((work_id // NUM_HEADS) if SPLIT_HEADS else work_id).to(tl.int64)
            split_head_idx = work_id % NUM_HEADS
            cos, sin = _load_qsa_rotary_pair(
                cos_sin_ptr,
                positions_ptr,
                token_id,
                cs_axis_stride,
                cs_tok_stride,
                pos_axis_stride,
                pos_tok_stride,
                max_cache_row,
                rotary_offsets,
                h_mask,
                w_mask,
                HALF_ROPE_DIM,
                HAS_MROPE,
                GATHER_CACHE,
            )

            input_token = input_ptr + token_id * in_tok_stride
            output_token = output_ptr + token_id * out_tok_stride
            if FLAT_HEADS:
                # Load all contiguous heads of the token in one 1D DMA burst and
                # reshape in registers to preserve BF16 norm and RoPE rounding.
                cos_row = tl.broadcast_to(cos[None, :], (NUM_HEADS, HALF_ROPE_DIM))
                sin_row = tl.broadcast_to(sin[None, :], (NUM_HEADS, HALF_ROPE_DIM))
                values = tl.load(input_token + flat_offsets).to(tl.float32).reshape(NUM_HEADS, HEAD_DIM)
                output = _apply_qsa_norm_rope_2d(
                    values, weight, cos_row, sin_row, NUM_HEADS, HEAD_DIM, HALF_ROPE_DIM, EPS
                )
                tl.store(output_token + flat_offsets, output.reshape(FLAT_SIZE).to(output_ptr.dtype.element_ty))
            elif SPLIT_HEADS:
                cos_row = cos.reshape(1, HALF_ROPE_DIM)
                sin_row = sin.reshape(1, HALF_ROPE_DIM)
                values = (
                    tl.load(
                        input_token + split_head_idx * in_head_stride + offsets,
                        mask=dim_mask,
                        other=0.0,
                    )
                    .to(tl.float32)
                    .reshape(1, BLOCK_DIM)
                )
                output = _apply_qsa_norm_rope_2d(values, weight, cos_row, sin_row, 1, HEAD_DIM, HALF_ROPE_DIM, EPS)
                tl.store(
                    output_token + split_head_idx * out_head_stride + offsets,
                    output.reshape(BLOCK_DIM).to(output_ptr.dtype.element_ty),
                    mask=dim_mask,
                )
            else:
                cos_row = cos.reshape(1, HALF_ROPE_DIM)
                sin_row = sin.reshape(1, HALF_ROPE_DIM)
                for head_idx in tl.static_range(NUM_HEADS):
                    values = (
                        tl.load(
                            input_token + head_idx * in_head_stride + offsets,
                            mask=dim_mask,
                            other=0.0,
                        )
                        .to(tl.float32)
                        .reshape(1, BLOCK_DIM)
                    )
                    output = _apply_qsa_norm_rope_2d(
                        values, weight, cos_row, sin_row, 1, HEAD_DIM, HALF_ROPE_DIM, EPS
                    )
                    tl.store(
                        output_token + head_idx * out_head_stride + offsets,
                        output.reshape(BLOCK_DIM).to(output_ptr.dtype.element_ty),
                        mask=dim_mask,
                    )


def triton_qsa_rmsnorm_mrope(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize and rotate, using a full cache when positions are supplied."""
    if tensor.ndim != 3:
        raise ValueError("QSA norm+RoPE input must be [tokens, heads, head_dim]")
    if tensor.dtype != torch.bfloat16 or weight.dtype != tensor.dtype:
        raise ValueError("QSA norm+RoPE requires BF16 input and weight")
    if tensor.stride(-1) != 1 or weight.ndim != 1 or weight.shape[0] != tensor.shape[-1]:
        raise ValueError("QSA norm+RoPE requires contiguous head rows and matching weight")
    if cos_sin.ndim not in (2, 3) or cos_sin.shape[-1] != rope_dim:
        raise ValueError("QSA norm+RoPE received an invalid rotary cache view")
    if rope_dim <= 0 or rope_dim > tensor.shape[-1] or rope_dim % 2:
        raise ValueError("QSA norm+RoPE requires an even rotary width")
    if positions is None and cos_sin.shape[-2] != tensor.shape[0]:
        raise ValueError("QSA norm+RoPE token and rotary rows must match")

    if positions is not None:
        _validate_rope_positions(positions, cos_sin, tensor, rope_dim)
    has_mrope = cos_sin.ndim == 3 if positions is None else positions.ndim == 2
    if has_mrope:
        if (positions is None and cos_sin.shape[0] != 3) or len(mrope_section) != 3:
            raise ValueError("QSA MRoPE requires three position axes and sections")
        cos_sin_stride_axis = cos_sin.stride(0)
    else:
        cos_sin_stride_axis = 0

    output = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    num_tokens, num_heads, head_dim = tensor.shape
    if not num_tokens:
        return output
    try:
        core_num = get_vectorcore_num()
    except AssertionError:
        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

        init_device_properties_triton()
        core_num = get_vectorcore_num()

    # Keep the flattened 1D burst tile within 2048 elements (<=4 KiB BF16) so
    # UB double-buffering retains wide headroom on 192 KiB Ascend cores.
    max_flat_elements = 2048
    token_elements = num_heads * head_dim
    flat_heads = (
        (num_heads & (num_heads - 1)) == 0
        and (head_dim & (head_dim - 1)) == 0
        and token_elements <= max_flat_elements
        and (num_heads == 1 or tensor.stride(1) == head_dim)
    )
    # Batch multiple contiguous tokens per 1D burst for small head counts
    # (e.g. H=1 -> BLOCK_T=8, H=4 -> BLOCK_T=4) while keeping BLOCK_T
    # independent of num_tokens so serving never recompiles on batch changes.
    max_block_t = 8
    cos_sin_tokens_contiguous = positions is not None or (
        cos_sin.stride(-2) == rope_dim and cos_sin.stride(-1) == 1
    )
    tokens_contiguous = flat_heads and tensor.stride(0) == token_elements and cos_sin_tokens_contiguous
    block_t = min(max_flat_elements // token_elements, max_block_t) if tokens_contiguous else 1
    split_heads = (not flat_heads) and num_heads > 1 and num_tokens < core_num
    if block_t > 1:
        grid_progs = min(triton.cdiv(num_tokens, block_t), core_num)
    elif split_heads:
        grid_progs = min(num_tokens * num_heads, core_num)
    else:
        grid_progs = min(num_tokens, core_num)
    _qsa_rmsnorm_mrope_kernel[(grid_progs,)](
        tensor,
        weight,
        cos_sin,
        output,
        tensor.stride(0),
        tensor.stride(1),
        weight.stride(0),
        cos_sin_stride_axis,
        cos_sin.stride(-2),
        output.stride(0),
        output.stride(1),
        num_tokens,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        EPS=eps,
        MROPE_SECTION_H=mrope_section[1] if has_mrope else 0,
        MROPE_SECTION_W=mrope_section[2] if has_mrope else 0,
        ROPE_DIM=rope_dim,
        HAS_MROPE=has_mrope,
        BLOCK_DIM=triton.next_power_of_2(head_dim),
        BLOCK_T=block_t,
        FLAT_HEADS=flat_heads,
        SPLIT_HEADS=split_heads,
        positions_ptr=positions,
        position_stride_axis=positions.stride(0) if positions is not None and positions.ndim == 2 else 0,
        position_stride_token=positions.stride(-1) if positions is not None else 0,
        cache_rows=cos_sin.shape[0],
        GATHER_CACHE=positions is not None,
    )
    return output


def triton_qsa_rmsnorm_mrope_fake(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)


direct_register_custom_op(
    op_name="triton_qsa_rmsnorm_mrope",
    op_func=triton_qsa_rmsnorm_mrope,
    fake_impl=triton_qsa_rmsnorm_mrope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
