import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _rotary_row(cache, position_ptr, token_id, token_stride, max_position, indexed: tl.constexpr):
    if indexed:
        position = tl.load(position_ptr)
        row = tl.maximum(0, tl.minimum(position, max_position))
        return cache + row.to(tl.int64) * token_stride
    return cache + token_id * token_stride


@triton.jit
def _qsa_rmsnorm_mrope_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    output_ptr,
    input_stride_token,
    input_stride_head,
    cos_sin_stride_axis,
    cos_sin_stride_token,
    positions_stride_axis,
    positions_stride_token,
    max_position,
    output_stride_token,
    output_stride_head,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    eps: tl.constexpr,
    mrope_section_h: tl.constexpr,
    mrope_section_w: tl.constexpr,
    rope_dim: tl.constexpr,
    has_mrope: tl.constexpr,
    indexed: tl.constexpr,
    block_dim: tl.constexpr,
):
    token_id = tl.program_id(0)
    head_id = tl.program_id(1)
    offsets = tl.arange(0, block_dim)
    mask = offsets < head_dim
    input_row = input_ptr + token_id * input_stride_token + head_id * input_stride_head
    values = tl.load(input_row + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + 1.0
    variance = tl.sum(values * values, axis=0) / head_dim
    reciprocal_std = tl.rsqrt(variance + eps)
    normalized = (values * reciprocal_std * weight).to(tl.bfloat16)

    half_rope_dim: tl.constexpr = rope_dim // 2
    rotary_offsets = tl.arange(0, half_rope_dim)
    position_ptr = positions_ptr + token_id.to(tl.int64) * positions_stride_token
    cache_row = _rotary_row(cos_sin_ptr, position_ptr, token_id, cos_sin_stride_token, max_position, indexed)
    if has_mrope:
        h_mask = (rotary_offsets % 3 == 1) & (rotary_offsets < mrope_section_h * 3)
        w_mask = (rotary_offsets % 3 == 2) & (rotary_offsets < mrope_section_w * 3)
        cache_row_h = _rotary_row(
            cos_sin_ptr + cos_sin_stride_axis,
            position_ptr + positions_stride_axis,
            token_id,
            cos_sin_stride_token,
            max_position,
            indexed,
        )
        cache_row_w = _rotary_row(
            cos_sin_ptr + cos_sin_stride_axis + cos_sin_stride_axis,
            position_ptr + positions_stride_axis + positions_stride_axis,
            token_id,
            cos_sin_stride_token,
            max_position,
            indexed,
        )
        cos_t = tl.load(cache_row + rotary_offsets).to(tl.float32)
        cos_h = tl.load(cache_row_h + rotary_offsets).to(tl.float32)
        cos_w = tl.load(cache_row_w + rotary_offsets).to(tl.float32)
        sin_t = tl.load(cache_row + rotary_offsets + half_rope_dim).to(tl.float32)
        sin_h = tl.load(cache_row_h + rotary_offsets + half_rope_dim).to(tl.float32)
        sin_w = tl.load(cache_row_w + rotary_offsets + half_rope_dim).to(tl.float32)
        cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
        sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
    else:
        cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
        sin = tl.load(cache_row + rotary_offsets + half_rope_dim).to(tl.float32)
    first = tl.load(input_row + rotary_offsets).to(tl.float32)
    first_weight = tl.load(weight_ptr + rotary_offsets).to(tl.float32) + 1.0
    first = (first * reciprocal_std * first_weight).to(tl.bfloat16)
    second_offsets = rotary_offsets + half_rope_dim
    second = tl.load(input_row + second_offsets).to(tl.float32)
    second_weight = tl.load(weight_ptr + second_offsets).to(tl.float32) + 1.0
    second = (second * reciprocal_std * second_weight).to(tl.bfloat16)
    first_cos = (first * cos).to(tl.bfloat16)
    second_sin = (second * sin).to(tl.bfloat16)
    second_cos = (second * cos).to(tl.bfloat16)
    first_sin = (first * sin).to(tl.bfloat16)
    rotated_first = (first_cos - second_sin).to(tl.bfloat16)
    rotated_second = (second_cos + first_sin).to(tl.bfloat16)

    output_row = output_ptr + token_id * output_stride_token + head_id * output_stride_head
    tl.store(output_row + offsets, normalized, mask=mask)
    tl.store(output_row + rotary_offsets, rotated_first)
    tl.store(output_row + rotary_offsets + half_rope_dim, rotated_second)


def triton_qsa_rmsnorm_mrope(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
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
    if positions is None:
        if cos_sin.shape[-2] != tensor.shape[0]:
            raise ValueError("QSA norm+RoPE token and rotary rows must match")
        rotary_indices = cos_sin
        positions_stride_axis = positions_stride_token = max_position = 0
        rotary_axes = cos_sin
    else:
        if cos_sin.ndim != 2 or not cos_sin.shape[0] or cos_sin.stride(-1) != 1:
            raise ValueError("Indexed QSA norm+RoPE requires a nonempty cache with contiguous rows")
        if positions.ndim not in (1, 2) or positions.shape[-1] != tensor.shape[0]:
            raise ValueError("Indexed QSA norm+RoPE position and token counts must match")
        if positions.dtype not in (torch.int32, torch.int64) or positions.device != tensor.device:
            raise ValueError("Indexed QSA norm+RoPE requires integer positions on the input device")
        rotary_indices = positions
        positions_stride_axis = positions.stride(0) if positions.ndim == 2 else 0
        positions_stride_token = positions.stride(-1)
        max_position = cos_sin.shape[0] - 1
        rotary_axes = positions

    axis_rank = 3 if positions is None else 2
    has_mrope = rotary_axes.ndim == axis_rank
    if has_mrope:
        if rotary_axes.shape[0] != 3 or len(mrope_section) != 3:
            raise ValueError("QSA MRoPE requires three position axes and sections")
    cos_sin_stride_axis = cos_sin.stride(0) if positions is None and has_mrope else 0

    output = torch.empty_like(tensor)
    num_tokens, num_heads, head_dim = tensor.shape
    if not num_tokens:
        return output
    _qsa_rmsnorm_mrope_kernel[(num_tokens, num_heads)](
        tensor,
        weight,
        cos_sin,
        rotary_indices,
        output,
        tensor.stride(0),
        tensor.stride(1),
        cos_sin_stride_axis,
        cos_sin.stride(-2),
        positions_stride_axis,
        positions_stride_token,
        max_position,
        output.stride(0),
        output.stride(1),
        num_heads=num_heads,
        head_dim=head_dim,
        eps=eps,
        mrope_section_h=mrope_section[1] if has_mrope else 0,
        mrope_section_w=mrope_section[2] if has_mrope else 0,
        rope_dim=rope_dim,
        has_mrope=has_mrope,
        indexed=positions is not None,
        block_dim=triton.next_power_of_2(head_dim),
        num_warps=1,
        num_stages=1,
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
    return torch.empty_like(tensor)


direct_register_custom_op(
    op_name="triton_qsa_rmsnorm_mrope",
    op_func=triton_qsa_rmsnorm_mrope,
    fake_impl=triton_qsa_rmsnorm_mrope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
