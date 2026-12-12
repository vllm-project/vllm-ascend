# SPDX-License-Identifier: Apache-2.0
"""Save an aligned KDA checkpoint inside an Ascend prefill step."""

from dataclasses import dataclass
from functools import partial
from itertools import accumulate

import numpy as np
import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.device.device_config import is_310p, is_950
from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.triton.kda.c32_input_pack import pack_c32_inputs


KDA_CHECKPOINT_MAX_TOKENS = 131072


@dataclass(frozen=True)
class C32CheckpointPlan:
    prefix_cu: tuple[int, ...]
    suffix_cu: tuple[int, ...]
    token_order: torch.Tensor
    prefix_rows: torch.Tensor
    suffix_rows: torch.Tensor
    checkpoint_slots: torch.Tensor
    suffix_requests: torch.Tensor
    all_requests_split: bool


def build_plan(checkpoint, prefill_starts, num_decodes, device):
    if checkpoint is None:
        return None
    lengths = [right - left for left, right in zip(prefill_starts, prefill_starts[1:])]
    assert checkpoint.offsets is not None and checkpoint.query_lens is not None
    assert checkpoint.query_lens[num_decodes:] == lengths

    prefix_lengths, suffix_lengths, suffix_requests, checkpoint_rows = [], [], [], []
    prefix_spans, suffix_spans = [], []
    for row, (start, length, offset) in enumerate(zip(prefill_starts, lengths, checkpoint.offsets[num_decodes:])):
        if length == 0:
            assert offset == 0
            continue
        prefix_len = offset or length
        assert 0 < prefix_len <= length
        prefix_spans.append(np.arange(start, start + prefix_len, dtype=np.int32))
        if offset:
            assert 3 <= offset < length
            suffix_requests.append(len(prefix_lengths))
            checkpoint_rows.append(row + num_decodes)
            suffix_lengths.append(length - offset)
            suffix_spans.append(np.arange(start + offset, start + length, dtype=np.int32))
        prefix_lengths.append(prefix_len)
    if not suffix_lengths:
        return None

    def device_index(values):
        return async_tensor_h2d(values, dtype=torch.int64, device=device)

    # Keep one permutation and two non-overlapping views for both packing calls.
    prefixes = np.concatenate(prefix_spans)
    suffixes = np.concatenate(suffix_spans)
    permutation = device_index(np.concatenate((prefixes, suffixes)))
    return C32CheckpointPlan(
        tuple(accumulate(prefix_lengths, initial=0)), tuple(accumulate(suffix_lengths, initial=0)),
        permutation, permutation[:prefixes.size], permutation[prefixes.size:],
        checkpoint.state_indices.index_select(0, device_index(checkpoint_rows)), device_index(suffix_requests),
        len(prefix_lengths) == len(suffix_lengths),
    )


def save_conv_checkpoint(checkpoint, raw_qkv, conv_state, starts, width):
    # The core convolution may reuse its input storage. Save the raw projected
    # values first, through the same export contract as upstream vLLM.
    MambaPrefillCheckpointExporter(state_len=width).export(
        checkpoint, raw_qkv=raw_qkv, conv_state=conv_state.transpose(-1, -2), cu_seqlens=starts,
    )


@triton.jit
def _checkpoint_states(
    prefix, suffix_initial, state_pool, cp_slots, suffix_requests,
    pool_stride, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    request = tl.program_id(1)
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    prefix_request = tl.load(suffix_requests + request).to(tl.int64)
    slot = tl.load(cp_slots + request).to(tl.int64)
    state = tl.load(prefix + prefix_request * WIDTH + columns, columns < WIDTH, other=0)
    rounded = state.to(state_pool.dtype.element_ty)
    tl.store(state_pool + slot * pool_stride + columns, rounded, (slot > 0) & (columns < WIDTH))
    # Match the previous pair of scheduler steps, whose intermediate state was
    # written to the cache dtype and loaded back as float32.
    tl.store(suffix_initial + request.to(tl.int64) * WIDTH + columns, rounded, columns < WIDTH)


def continue_from_checkpoints(prefix_state, state_pool, plan):
    suffix_count = plan.suffix_requests.numel()
    suffix_initial = prefix_state.new_empty((suffix_count, *prefix_state.shape[1:]))
    width = prefix_state[0].numel()
    _checkpoint_states[(triton.cdiv(width, 2048), suffix_count)](
        prefix_state, suffix_initial, state_pool, plan.checkpoint_slots, plan.suffix_requests,
        state_pool.stride(0), WIDTH=width, BLOCK=2048,
    )
    return suffix_initial


def checkpoint_chunk_kda(
    c32, q, k, v, gate, beta, pool, state_indices, has_initial, chunk,
    plan, a_log, dt_bias, lower_bound,
):
    if chunk.keep_meta is not None:
        state_indices = state_indices[chunk.keep_meta]
        has_initial = has_initial[chunk.keep_meta]
    assert plan.prefix_cu[-1] + plan.suffix_cu[-1] == q.shape[1]
    assert len(plan.prefix_cu) == state_indices.numel() + 1
    prefix_inputs = pack_c32_inputs(q, k, v, gate, beta, plan.prefix_rows)
    tail_inputs = pack_c32_inputs(q, k, v, gate, beta, plan.suffix_rows)
    state = gather_initial_states(pool, state_indices, has_initial).float().contiguous()
    prefix_out, prefix_state = c32(prefix_inputs, state, plan.prefix_cu, a_log, dt_bias, lower_bound)
    tail_initial = continue_from_checkpoints(prefix_state, pool, plan)
    tail_out, tail_state = c32(tail_inputs, tail_initial, plan.suffix_cu, a_log, dt_bias, lower_bound)
    if not plan.all_requests_split:
        prefix_state.index_copy_(0, plan.suffix_requests, tail_state)
        tail_state = prefix_state
    scatter_states(pool, tail_state.to(pool.dtype), state_indices)
    output = q.new_empty(q.shape)
    output.index_copy_(1, plan.token_order, torch.cat((prefix_out, tail_out), dim=1))
    return output


def load_stateful_c32():
    """Load the optional stateful C32 backend in the NPU worker."""
    if is_310p() or is_950():
        return None
    try:
        import fla_npu_experimental
    except ModuleNotFoundError as exc:
        if exc.name != "fla_npu_experimental":
            raise
        return None
    return getattr(fla_npu_experimental, "flash_kda_fwd_c32", None)


def _call_c32(c32, inputs, initial, cu, a_log, dt_bias, lower_bound):
    output, final_state, *_ = c32(
        *inputs,
        inputs[0].shape[-1] ** -0.5,
        layout="BSND",
        initial_state=initial,
        output_final_state=True,
        state_v_first=True,
        cu_seqlens=cu,
        chunk_indices=None,
        A_log=a_log.reshape(-1).contiguous(),
        dt_bias=dt_bias.contiguous(),
        safe_gate=True,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    return output, final_state


def chunk_kda_with_checkpoint(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    state_indices,
    has_initial_state,
    metadata,
    a_log,
    dt_bias,
    lower_bound,
    *,
    checkpoint_plan,
):
    """Run both C32 segments and export the aligned checkpoint."""
    c32_prefill = load_stateful_c32()
    if c32_prefill is None:
        raise RuntimeError("GLM KDA prefill checkpoints require the stateful C32 backend")
    return checkpoint_chunk_kda(
        partial(_call_c32, c32_prefill),
        q,
        k,
        v,
        raw_gate,
        raw_beta,
        state,
        state_indices,
        has_initial_state,
        metadata,
        checkpoint_plan,
        a_log,
        dt_bias,
        lower_bound,
    )
