#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import itertools
import weakref
from typing import Any

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from vllm_ascend.ascend_forward_context import _EXTRA_CTX

try:
    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def bgmv_shrink(
    inputs: torch.Tensor,
    lora_a_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    scaling: float = 1.0,
):
    return torch.ops._C_ascend.bgmv_shrink(
        inputs,
        lora_a_weights,
        lora_indices_tensor,
        output_tensor,
        scaling,
    )


def bgmv_expand(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    add_inputs: bool = True,
):
    torch.ops._C_ascend.bgmv_expand(
        inputs,
        lora_b_weights,
        lora_indices_tensor,
        output_tensor,
        0,
        output_tensor.size(1),
    )
    return output_tensor


def bgmv_expand_slice(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    slice_offset: int,
    slice_size: int,
    add_inputs: bool = True,
):
    torch.ops._C_ascend.bgmv_expand(
        inputs, lora_b_weights, lora_indices_tensor, output_tensor, slice_offset, slice_size
    )
    return output_tensor


def sgmv_shrink(
    inputs: torch.Tensor,
    lora_a_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    batches: int,
    max_seq_length: int,
    token_nums: int,
    scaling: float,
):
    return torch.ops._C_ascend.sgmv_shrink(
        inputs, lora_a_weights, lora_indices_tensor, seq_len_tensor, output_tensor, scaling
    )


def sgmv_expand(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    batches: int,
    max_seq_length: int,
    token_nums: int,
    add_inputs: bool = False,
):
    torch.ops._C_ascend.sgmv_expand(
        inputs,
        lora_b_weights,
        lora_indices_tensor,
        seq_len_tensor,
        output_tensor,
        0,
        output_tensor.size(1),
    )
    return output_tensor


def sgmv_expand_slice(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    batches: int,
    max_seq_length: int,
    token_nums: int,
    slice_offset: int,
    slice_size: int,
    add_inputs: bool = False,
):
    torch.ops._C_ascend.sgmv_expand(
        inputs, lora_b_weights, lora_indices_tensor, seq_len_tensor, output_tensor, slice_offset, slice_size
    )
    return output_tensor


_LORA_TRITON_RANKS = (8, 16, 32, 64)
_LORA_TRITON_MAX_TOKENS = 128
_LORA_TRITON_BLOCK_K = 256
_LORA_TRITON_K_SPLIT = 4

_MOE_LORA_META_SLOTS_PER_ROW = 6
_FUSED_MOE_TRITON_COMBINED_RANKS = (2, 4, 8, 16, 32, 64)
_MAX_FUSED_MOE_COMBINED_RANK = 64


def can_pack_fused_moe_2slice_w13(
    rank: int,
    hidden_in: int,
    dtype: torch.dtype,
    *,
    use_triton_lora: bool,
    use_torch_ops: bool = False,
    out_size: int | None = None,
) -> bool:
    """Return whether 2-slice W13 packing (combined rank ``2 * rank``) runs on a native backend."""
    combined_rank = 2 * rank
    if use_torch_ops or rank <= 0 or dtype not in (torch.float16, torch.bfloat16) or hidden_in <= combined_rank:
        return False
    if out_size is not None and out_size < rank:
        return False
    if use_triton_lora:
        return combined_rank in _FUSED_MOE_TRITON_COMBINED_RANKS
    return combined_rank <= _MAX_FUSED_MOE_COMBINED_RANK


def compute_moe_lora_workspace_rows(
    max_num_batched_tokens: int,
    top_k: int,
    local_num_experts: int,
    *,
    tp_size: int = 1,
    ep_size: int = 1,
    dp_size: int = 1,
    pcp_size: int = 1,
    rank: int = 8,
    num_slices: int = 2,
) -> int:
    """Return a fixed-address row capacity covering global DP/EP/PCP MoE LoRA workspaces."""
    del local_num_experts, rank, num_slices
    effective_k = max(top_k, 1)
    base_rows = max(max_num_batched_tokens, 1) * effective_k * max(pcp_size, 1)
    ep_scale = max(tp_size, ep_size, dp_size, 1)
    return base_rows * ep_scale


def estimate_moe_lora_workspace_bytes(max_rows: int, rank: int, num_slices: int = 2) -> tuple[int, int]:
    """Return ``(shrink_fp32_bytes, meta_int64_bytes)`` for ``max_rows``."""
    shrink_bytes = max(max_rows, 0) * max(rank, 1) * max(num_slices, 1) * 4
    meta_bytes = max(max_rows, 0) * _MOE_LORA_META_SLOTS_PER_ROW * 8
    return shrink_bytes, meta_bytes


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["token_count"])
    def _lora_shrink_splitk_kernel(
        x_ptr,
        a_ptr,
        workspace_ptr,
        token_count,
        hidden_size,
        RANK: tl.constexpr,
        WORKSPACE_TOKENS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        K_SPLIT: tl.constexpr,
    ):
        split_id = tl.program_id(0)
        block_m_id = tl.program_id(1)
        token_offsets = block_m_id * BLOCK_M + tl.arange(0, BLOCK_M)
        token_mask = token_offsets < token_count
        k_per_split = tl.cdiv(hidden_size, K_SPLIT)
        k_start = split_id * k_per_split
        accum = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
        for block_k_id in range(0, tl.cdiv(k_per_split, BLOCK_K)):
            k_offsets = k_start + block_k_id * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = k_offsets < tl.minimum(k_start + k_per_split, hidden_size)
            x = tl.load(
                x_ptr + token_offsets[:, None] * hidden_size + k_offsets[None, :],
                mask=token_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a = tl.load(
                a_ptr + tl.arange(0, RANK)[:, None] * hidden_size + k_offsets[None, :],
                mask=k_mask[None, :],
                other=0.0,
            )
            accum += tl.dot(x, tl.trans(a))
        tl.store(
            workspace_ptr
            + split_id * WORKSPACE_TOKENS * RANK
            + token_offsets[:, None] * RANK
            + tl.arange(0, RANK)[None, :],
            accum.to(workspace_ptr.dtype.element_ty),
            mask=token_mask[:, None],
        )

    @triton.jit(do_not_specialize=["token_count", "scale"])
    def _lora_expand_kernel(
        workspace_ptr,
        b_ptr,
        y_ptr,
        adapter_mask_ptr,
        token_count,
        output_size,
        scale,
        RANK: tl.constexpr,
        WORKSPACE_TOKENS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        K_SPLIT: tl.constexpr,
        B_TRANSPOSED: tl.constexpr,
    ):
        block_n_id = tl.program_id(0)
        block_m_id = tl.program_id(1)
        token_offsets = block_m_id * BLOCK_M + tl.arange(0, BLOCK_M)
        token_mask = token_offsets < token_count
        shrink = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
        for split_id in range(0, K_SPLIT):
            shrink += tl.load(
                workspace_ptr
                + split_id * WORKSPACE_TOKENS * RANK
                + token_offsets[:, None] * RANK
                + tl.arange(0, RANK)[None, :],
                mask=token_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        adapter_mask = tl.load(
            adapter_mask_ptr + token_offsets,
            mask=token_mask,
            other=0.0,
        ).to(tl.float32)
        active_row = adapter_mask != 0.0
        shrink = tl.where(active_row[:, None], shrink * adapter_mask[:, None] * scale, 0.0)
        output_offsets = block_n_id * BLOCK_N + tl.arange(0, BLOCK_N)
        output_mask = output_offsets < output_size
        if B_TRANSPOSED:
            b = tl.load(
                b_ptr + output_offsets[None, :] * RANK + tl.arange(0, RANK)[:, None],
                mask=output_mask[None, :],
                other=0.0,
            )
        else:
            b = tl.load(
                b_ptr + tl.arange(0, RANK)[:, None] * output_size + output_offsets[None, :],
                mask=output_mask[None, :],
                other=0.0,
            )
        delta = tl.dot(shrink.to(b.dtype), b)
        y_ptrs = y_ptr + token_offsets[:, None] * output_size + output_offsets[None, :]
        store_mask = token_mask[:, None] & active_row[:, None] & output_mask[None, :]
        y = tl.load(y_ptrs, mask=store_mask, other=0.0)
        tl.store(y_ptrs, (y.to(tl.float32) + delta).to(y.dtype), mask=store_mask)

    @triton.jit(do_not_specialize=["token_count", "scale"])
    def _lora_expand_sliced_kernel(
        workspace_ptr,
        b_ptr,
        y_ptr,
        adapter_mask_ptr,
        token_count,
        output_size,
        scale,
        TOTAL_RANK: tl.constexpr,
        SLICE_RANK: tl.constexpr,
        WORKSPACE_TOKENS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        K_SPLIT: tl.constexpr,
        TILE_END_0: tl.constexpr,
        TILE_END_1: tl.constexpr,
        TILE_END_2: tl.constexpr,
        OUTPUT_START_1: tl.constexpr,
        OUTPUT_START_2: tl.constexpr,
        OUTPUT_START_3: tl.constexpr,
    ):
        """Expand up to four packed slices without multiplying zero blocks."""
        block_n_id = tl.program_id(0)
        block_m_id = tl.program_id(1)
        slice_id = tl.where(
            block_n_id < TILE_END_0,
            0,
            tl.where(block_n_id < TILE_END_1, 1, tl.where(block_n_id < TILE_END_2, 2, 3)),
        )
        tile_start = tl.where(
            slice_id == 0,
            0,
            tl.where(slice_id == 1, TILE_END_0, tl.where(slice_id == 2, TILE_END_1, TILE_END_2)),
        )
        output_start = tl.where(
            slice_id == 0,
            0,
            tl.where(
                slice_id == 1,
                OUTPUT_START_1,
                tl.where(slice_id == 2, OUTPUT_START_2, OUTPUT_START_3),
            ),
        )
        output_end = tl.where(
            slice_id == 0,
            OUTPUT_START_1,
            tl.where(
                slice_id == 1,
                OUTPUT_START_2,
                tl.where(slice_id == 2, OUTPUT_START_3, output_size),
            ),
        )
        token_offsets = block_m_id * BLOCK_M + tl.arange(0, BLOCK_M)
        token_mask = token_offsets < token_count
        rank_offsets = tl.arange(0, SLICE_RANK)
        rank_start = slice_id * SLICE_RANK
        shrink = tl.zeros((BLOCK_M, SLICE_RANK), dtype=tl.float32)
        for split_id in range(0, K_SPLIT):
            shrink += tl.load(
                workspace_ptr
                + split_id * WORKSPACE_TOKENS * TOTAL_RANK
                + token_offsets[:, None] * TOTAL_RANK
                + rank_start
                + rank_offsets[None, :],
                mask=token_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        adapter_mask = tl.load(adapter_mask_ptr + token_offsets, mask=token_mask, other=0.0).to(tl.float32)
        active_row = adapter_mask != 0.0
        shrink = tl.where(active_row[:, None], shrink * adapter_mask[:, None] * scale, 0.0)
        output_offsets = output_start + (block_n_id - tile_start) * BLOCK_N + tl.arange(0, BLOCK_N)
        output_mask = output_offsets < output_end
        b = tl.load(
            b_ptr + (rank_start + rank_offsets[:, None]) * output_size + output_offsets[None, :],
            mask=output_mask[None, :],
            other=0.0,
        )
        delta = tl.dot(shrink.to(b.dtype), b)
        y_ptrs = y_ptr + token_offsets[:, None] * output_size + output_offsets[None, :]
        store_mask = token_mask[:, None] & active_row[:, None] & output_mask[None, :]
        y = tl.load(y_ptrs, mask=store_mask, other=0.0)
        tl.store(y_ptrs, (y.to(tl.float32) + delta).to(y.dtype), mask=store_mask)


def _lora_is_capturing() -> bool:
    if is_forward_context_available():
        try:
            if getattr(get_forward_context(), "capturing", False) is True:
                return True
        except RuntimeError:
            pass
        try:
            if getattr(_EXTRA_CTX, "capturing", False) is True:
                return True
        except (AssertionError, AttributeError, RuntimeError):
            pass
    try:
        npu = getattr(torch, "npu", None)
        return npu is not None and npu.is_current_stream_capturing() is True
    except (AttributeError, RuntimeError):
        return False


def _get_lora_triton_workspace(wrapper, rank: int, device: torch.device) -> torch.Tensor:
    """Return a preallocated fixed-address split-K workspace; fail fast during graph capture."""
    capturing = _lora_is_capturing()
    pinned = wrapper._pinned_set() if capturing and hasattr(wrapper, "_pinned_set") else None
    workspaces = wrapper._lora_triton_workspaces
    ws_buf = getattr(wrapper, "_lora_triton_workspace_buf", None)
    workspace = workspaces.get(rank)
    if workspace is not None and workspace.device == device:
        if pinned is not None:
            pinned.add(workspace)
        return workspace
    needed = _LORA_TRITON_K_SPLIT * _LORA_TRITON_MAX_TOKENS * rank
    if isinstance(ws_buf, torch.Tensor) and ws_buf.device == device and ws_buf.numel() >= needed:
        workspace = ws_buf[:needed].view(_LORA_TRITON_K_SPLIT, _LORA_TRITON_MAX_TOKENS, rank)
        workspaces[rank] = workspace
        if pinned is not None:
            pinned.add(workspace)
        return workspace
    if capturing:
        raise RuntimeError(
            f"ACLGraph capture requires a preallocated Triton LoRA workspace for rank={rank} on {device}."
        )
    workspace = torch.empty(
        (_LORA_TRITON_K_SPLIT, _LORA_TRITON_MAX_TOKENS, rank),
        dtype=torch.float32,
        device=device,
    )
    workspaces[rank] = workspace
    return workspace


def _launch_lora_expand_sliced(
    workspace: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    single_mask: torch.Tensor,
    token_count: int,
    output_size: int,
    scale: float,
    rank: int,
    slice_rank: int,
    block_m: int,
    block_n: int,
    output_slices: list[int],
) -> None:
    tile_counts = [triton.cdiv(size, block_n) for size in output_slices]
    tile_ends = list(itertools.accumulate(tile_counts))
    output_starts = [0, *itertools.accumulate(output_slices)]
    while len(tile_ends) < 4:
        tile_ends.append(tile_ends[-1])
    while len(output_starts) < 5:
        output_starts.append(output_size)
    _lora_expand_sliced_kernel[(tile_ends[len(output_slices) - 1], triton.cdiv(token_count, block_m))](
        workspace,
        b,
        y,
        single_mask,
        token_count,
        output_size,
        scale,
        TOTAL_RANK=rank,
        SLICE_RANK=slice_rank,
        WORKSPACE_TOKENS=_LORA_TRITON_MAX_TOKENS,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        K_SPLIT=_LORA_TRITON_K_SPLIT,
        TILE_END_0=tile_ends[0],
        TILE_END_1=tile_ends[1],
        TILE_END_2=tile_ends[2],
        OUTPUT_START_1=output_starts[1],
        OUTPUT_START_2=output_starts[2],
        OUTPUT_START_3=output_starts[3],
    )


def _try_lora_linear_triton(
    wrapper,
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: list[torch.Tensor],
    lora_b_stacked: list[torch.Tensor],
    scale: float,
    output_slices: list[int],
    packed_lora_a: torch.Tensor | None,
    packed_lora_b: torch.Tensor | None,
    add_inputs: bool = True,
) -> bool:
    # Triton expand kernels always accumulate into y (y += delta), and stay
    # strictly graph-capture-only so eager prefill uses the faster 2-op addmm path.
    if not (_HAS_TRITON and add_inputs and _lora_is_capturing()):
        return False
    if x.device.type != "npu" or y.device.type != "npu":
        return False
    x = x.view(-1, x.shape[-1])
    y = y.view(-1, y.shape[-1])
    token_count = x.size(0)
    if token_count == 0:
        return True
    if token_count > _LORA_TRITON_MAX_TOKENS or x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16:
        return False
    single_mask = getattr(wrapper, "_single_lora_mask", None)
    if single_mask is None or token_count > single_mask.size(0) or not single_mask.is_contiguous():
        return False

    if len(lora_a_stacked) > 1:
        if packed_lora_a is None or packed_lora_b is None or sum(output_slices) != y.size(1):
            return False
        a = packed_lora_a[0, 0]
        b = packed_lora_b[0, 0]
        b_transposed = False
    else:
        a = lora_a_stacked[0][0, 0]
        if packed_lora_b is not None:
            b = packed_lora_b[0, 0]
            b_transposed = False
        else:
            b = lora_b_stacked[0][0, 0, : output_slices[0]]
            b_transposed = True

    if not (x.is_contiguous() and y.is_contiguous() and a.is_contiguous() and b.is_contiguous()):
        return False
    rank = a.size(0)
    slice_rank = lora_b_stacked[0].size(-1)
    output_size = y.size(1)
    if slice_rank not in _LORA_TRITON_RANKS or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    if output_size >= 8192 and token_count > 64:
        return False
    if output_size >= 5120 and slice_rank >= 16 and token_count > 64:
        return False
    workspace = _get_lora_triton_workspace(wrapper, rank, x.device)
    block_m = 16 if token_count <= 8 else 32
    _lora_shrink_splitk_kernel[(_LORA_TRITON_K_SPLIT, triton.cdiv(token_count, block_m))](
        x,
        a,
        workspace,
        token_count,
        x.size(1),
        RANK=rank,
        WORKSPACE_TOKENS=_LORA_TRITON_MAX_TOKENS,
        BLOCK_M=block_m,
        BLOCK_K=_LORA_TRITON_BLOCK_K,
        K_SPLIT=_LORA_TRITON_K_SPLIT,
    )
    block_n = 1024 if token_count <= 8 and rank <= 48 else 512
    if len(output_slices) > 1 and slice_rank >= 32 and len(output_slices) <= 4:
        _launch_lora_expand_sliced(
            workspace,
            b,
            y,
            single_mask,
            token_count,
            output_size,
            scale,
            rank,
            slice_rank,
            block_m,
            block_n,
            output_slices,
        )
        return True
    _lora_expand_kernel[(triton.cdiv(output_size, block_n), triton.cdiv(token_count, block_m))](
        workspace,
        b,
        y,
        single_mask,
        token_count,
        output_size,
        scale,
        RANK=rank,
        WORKSPACE_TOKENS=_LORA_TRITON_MAX_TOKENS,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        K_SPLIT=_LORA_TRITON_K_SPLIT,
        B_TRANSPOSED=b_transposed,
    )
    return True


_LORA_WRAPPERS: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
_LORA_WRAPPER_IDS = itertools.count()


def _lora_linear_impl(
    wrapper_id: int,
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: list[torch.Tensor],
    lora_b_stacked: list[torch.Tensor],
    scale: float,
    output_slices: list[int],
    packed_lora_a: torch.Tensor | None,
    packed_lora_b: torch.Tensor | None,
    add_inputs: bool,
) -> None:
    wrapper = _LORA_WRAPPERS.get(wrapper_id)
    if wrapper is None:
        raise RuntimeError(
            f"LoRA Punica wrapper id {wrapper_id} is no longer registered "
            "(the PunicaWrapperNPU instance may have been garbage-collected)."
        )
    if getattr(wrapper, "no_lora", False):
        return
    packed = len(lora_a_stacked) == 1 or (packed_lora_a is not None and packed_lora_b is not None)
    # The direct expand kernels require hidden_in (rank) <= hidden_out (slice
    # size). Tensor parallelism can shard an output below max_lora_rank, so
    # fall back to the matmul path when the shape is unsupported and the mask
    # that path needs is available.
    rank = lora_b_stacked[0].size(-1)
    kernel_shape_supported = all(size >= rank for size in output_slices)
    matmul_available = wrapper._single_lora_mask is not None
    use_kernel = (not wrapper._single_lora_slot or not packed) and (kernel_shape_supported or not matmul_available)
    # The single-slot path multiplies without casting and adds the packed
    # delta to the entire output. Use sliced projections for padded outputs.
    if getattr(wrapper, "_use_triton_lora", False):
        use_kernel = not (
            HAS_TRITON
            and wrapper._single_lora_slot
            and packed
            and kernel_shape_supported
            and x.dtype == lora_a_stacked[0].dtype == lora_b_stacked[0].dtype == y.dtype
            and y.size(-1) == sum(output_slices)
            and add_inputs
        )
    if use_kernel:
        wrapper._lora_linear_kernel(y, x, lora_a_stacked, lora_b_stacked, scale, output_slices, add_inputs)
    else:
        if wrapper._single_lora_slot and _try_lora_linear_triton(
            wrapper,
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            packed_lora_a,
            packed_lora_b,
            add_inputs,
        ):
            return
        wrapper._lora_linear_matmul(
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            packed_lora_a,
            packed_lora_b,
            add_inputs,
        )


def _lora_linear_fake(
    wrapper_id,
    y,
    x,
    lora_a_stacked,
    lora_b_stacked,
    scale,
    output_slices,
    packed_lora_a,
    packed_lora_b,
    add_inputs,
) -> None:
    pass


# Retain the graph boundary and the mutation schema. In eager inference vLLM
# can invoke the Python implementation without a dispatcher round trip.
_LORA_LIB = torch.library.Library("_vllm_ascend_lora", "FRAGMENT")
direct_register_custom_op(
    op_name="lora_linear",
    op_func=_lora_linear_impl,
    mutates_args=["y"],
    fake_impl=_lora_linear_fake,
    target_lib=_LORA_LIB,
    dispatch_key="PrivateUse1",
)
lora_linear = eager_bypass_custom_op("lora_linear", _lora_linear_impl, target_lib=_LORA_LIB)
