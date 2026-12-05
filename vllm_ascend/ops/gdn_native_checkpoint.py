# SPDX-License-Identifier: Apache-2.0
"""Export FP32 checkpoint states between two native chunk32 prefill calls."""

from itertools import accumulate
from types import SimpleNamespace

import torch


def _chunk_metadata(lengths):
    ends = [0, *accumulate(lengths)]
    chunks = [x for i, length in enumerate(lengths) for j in range((length + 31) // 32) for x in (i, j)]
    return SimpleNamespace(cu_seqlens_host=ends, keep_meta=None, chunk_indices_chunk32_host=chunks)


def _device_indices(values, device):
    return torch.tensor(values, device=device, dtype=torch.long)


def run_native_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial, scale, fused, device_op):
    checkpoint = metadata.checkpoint
    chunk_metadata = metadata.non_spec_prefill_metadata.chunk

    def call(inputs, state, desc):
        return device_op.fla_gdn_prefill(
            q=inputs[0],
            k=inputs[1],
            v=inputs[2],
            g=inputs[3],
            beta=inputs[4],
            initial_state=state,
            scale=scale,
            prebuilt_meta=desc,
            fused_fwd=fused,
        )

    tensors = (q, k, v, g, beta)
    if checkpoint is None:
        return call(tensors, initial, chunk_metadata)
    lengths = checkpoint.query_lens
    offsets = checkpoint.offsets
    assert lengths is not None and offsets is not None and len(lengths) == len(offsets) == initial.shape[0]
    assert sum(lengths) == q.shape[1]
    plan = getattr(checkpoint, "_native_chunk32_plan", None)
    if plan is None:
        prefix_indices = []
        suffix_indices = []
        prefix_rows = []
        suffix_rows = []
        prefix_lengths = []
        suffix_lengths = []
        start = 0
        for i, (length, offset) in enumerate(zip(lengths, offsets)):
            prefix_length = offset or length
            assert 0 <= prefix_length <= length and (offset == 0 or offset % 32 == 0)
            if prefix_length:
                prefix_indices.extend(range(start, start + prefix_length))
                prefix_rows.append(i)
                prefix_lengths.append(prefix_length)
            if prefix_length < length:
                suffix_indices.extend(range(start + prefix_length, start + length))
                suffix_rows.append(i)
                suffix_lengths.append(length - prefix_length)
            start += length
        plan = (
            _device_indices(prefix_indices, q.device),
            _device_indices(suffix_indices, q.device),
            _device_indices(prefix_rows, q.device),
            _device_indices(suffix_rows, q.device),
            _chunk_metadata(prefix_lengths),
            _chunk_metadata(suffix_lengths),
        )
        checkpoint._native_chunk32_plan = plan
    prefix_indices, suffix_indices, prefix_rows, suffix_rows, prefix_metadata, suffix_metadata = plan
    prefix_output, prefix_states = call(
        tuple(x.index_select(1, prefix_indices) for x in tensors), initial.index_select(0, prefix_rows), prefix_metadata
    )
    states = initial.clone()
    states.index_copy_(0, prefix_rows, prefix_states)
    layer._checkpoint_exporter.export(
        checkpoint,
        raw_qkv=raw_qkv,
        conv_state=layer.kv_cache[0].transpose(-1, -2),
        recurrent_checkpoint=states,
        recurrent_state=layer.kv_cache[1],
        cu_seqlens=metadata.prefill_query_start_loc,
    )
    result = q.new_empty((prefix_output.shape[0], q.shape[1], *prefix_output.shape[2:]))
    result.index_copy_(1, prefix_indices, prefix_output)
    if suffix_indices.numel():
        suffix_output, suffix_states = call(
            tuple(x.index_select(1, suffix_indices) for x in tensors),
            states.index_select(0, suffix_rows),
            suffix_metadata,
        )
        result.index_copy_(1, suffix_indices, suffix_output)
        states.index_copy_(0, suffix_rows, suffix_states)
    return result, states
