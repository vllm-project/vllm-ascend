# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNHostMetadataBuilder,
    _build_non_spec_chunked_prefill_metadata,
)
from vllm_ascend.models.glm5next.gdn_metadata import KdaPrefillBuffers
from vllm_ascend.models.glm5next.kda import (
    Glm5NextGDNHostMetadataBuilder,
    Glm5NextPCPMetadataMixin,
)
from vllm_ascend.models.glm5next.recoverssm_metadata import (
    AscendKDARecoverSSMMetadataBuilder,
    Glm5NextRecoverSSMMetadataBuilder,
)
from vllm_ascend.ops.head_parallel import get_head_parallel_size
from vllm_ascend.ops.triton.kda.kda import _packed_bfg_row_width
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


def _make_permutation_builder(builder_cls=Glm5NextPCPMetadataMixin):
    builder = builder_cls.__new__(builder_cls)
    builder._pcp_size = 2
    builder._is_pcp_decode_sharded = True
    builder._pcp_gather_indices = torch.empty(16, dtype=torch.int64)
    return builder


def _make_permutation_context(local_tokens, global_tokens):
    return AscendPCPAttentionContext(
        global_batch=SimpleNamespace(is_dummy=True, num_tokens_after_padding=global_tokens),
        global_block_tables=(),
        global_slot_mappings=torch.empty(0),
        hidden_restore_idx=torch.arange(global_tokens),
        local_num_tokens=local_tokens,
    )


@pytest.mark.parametrize(
    "local_tokens,global_tokens,expected",
    [
        (2, 4, [0, 1, 2, 3]),
        (2, 3, [0, 1, 2, 0]),
        (3, 3, [0, 1, 2, 0, 1, 2]),
    ],
)
def test_glm_metadata_refreshes_capture_indices_without_mutating_pcp(local_tokens, global_tokens, expected):
    builder = _make_permutation_builder()
    capture_context = _make_permutation_context(local_tokens, global_tokens)
    captured = builder._attach_pcp_permutation(SimpleNamespace(pcp_context=capture_context))
    indices = captured.pcp_context.padded_gather_idx
    assert indices.tolist() == expected
    assert capture_context.padded_gather_idx is None
    # The graph keeps this address while subsequent batches change ownership.
    source = torch.arange(2 * local_tokens).flip(0) % global_tokens
    live_context = replace(
        capture_context,
        global_batch=SimpleNamespace(is_dummy=False),
        padded_gather_idx=source,
    )
    live = builder._attach_pcp_permutation(SimpleNamespace(pcp_context=live_context))
    assert live.pcp_context.padded_gather_idx.data_ptr() == indices.data_ptr()
    assert indices.data_ptr() != source.data_ptr()
    torch.testing.assert_close(indices, source)
    assert live_context.padded_gather_idx is source


@pytest.mark.parametrize("local_tokens", [16_384, 24_576])
def test_glm_pcp16_indexed_norm_fits_int32(local_tokens):
    """Exercise the full PCP permutation without allocating the attention and gate tensors."""
    parallel = SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=16, pcp_shard_decode_requests=True)
    config = SimpleNamespace(
        parallel_config=parallel, scheduler_config=SimpleNamespace(max_num_batched_tokens=local_tokens)
    )
    builder = Glm5NextPCPMetadataMixin()
    builder._init_pcp_permutation(config, device="cpu", decode_cudagraph_max_bs=0)
    global_tokens = local_tokens * parallel.prefill_context_parallel_size
    context = _make_permutation_context(local_tokens, global_tokens)
    metadata = builder._attach_pcp_permutation(SimpleNamespace(pcp_context=context))
    indices = metadata.pcp_context.padded_gather_idx
    max_token = int(indices.max())
    assert max_token == global_tokens - 1

    # GLM-5.3-Flash shards its 64 KDA heads across TP x PCP.
    heads, dim = 64 // get_head_parallel_size(parallel), 128
    max_dense_offset = indices.numel() * heads * dim - 1
    max_gate_offset = max_token * _packed_bfg_row_width(heads, dim) + heads * dim - 1
    assert max(max_token, max_dense_offset, max_gate_offset) <= torch.iinfo(torch.int32).max


@pytest.mark.parametrize("invalid", ["missing-layout", "short-layout", "capacity", "empty-local", "empty-global"])
def test_glm_metadata_rejects_invalid_permutations(invalid):
    builder = _make_permutation_builder()
    context = _make_permutation_context(2, 4)
    if invalid == "missing-layout":
        context.global_batch.is_dummy = False
    elif invalid == "short-layout":
        context = replace(context, padded_gather_idx=torch.arange(3))
    elif invalid == "capacity":
        builder._pcp_gather_indices = torch.empty(3, dtype=torch.int64)
    elif invalid == "empty-local":
        context = replace(context, local_num_tokens=0)
    else:
        context.global_batch.num_tokens_after_padding = 0
    with pytest.raises(ValueError, match="GLM KDA PCP"):
        builder._attach_pcp_permutation(SimpleNamespace(pcp_context=context))


@pytest.mark.parametrize(
    "builder_cls,base_cls",
    [
        pytest.param(Glm5NextGDNHostMetadataBuilder, AscendGDNHostMetadataBuilder, id="gdn"),
        pytest.param(Glm5NextRecoverSSMMetadataBuilder, AscendKDARecoverSSMMetadataBuilder, id="recoverssm"),
    ],
)
def test_glm_build_attaches_permutation_and_kda_offsets(builder_cls, base_cls):
    builder = _make_permutation_builder(builder_cls)
    device = torch.device("cpu")
    buffers = KdaPrefillBuffers(4, device, stage_dense=False)
    builder._kda_prefill_buffers = buffers
    context = _make_permutation_context(2, 4)

    for bounds, active_starts, rows in (
        ((0, 8193, 16400), (0, 8193, 16400), None),
        ((0, 0, 48, 48), (0, 48), [1]),
    ):
        starts = torch.tensor(bounds, dtype=torch.int32)
        slots = torch.arange(10, 10 + len(bounds) - 1, dtype=torch.int32)
        flags = slots % 2 == 1
        chunk = _build_non_spec_chunked_prefill_metadata(
            builder, starts, torch.device("meta"), build_device_metadata=False
        )
        parent_metadata = SimpleNamespace(
            pcp_context=context,
            prefill_query_start_loc=starts,
            prefill_state_indices=slots,
            prefill_has_initial_state=flags,
            non_spec_prefill_metadata=SimpleNamespace(chunk=chunk, causal_conv1d=None),
        )
        with patch.object(base_cls, "build", return_value=parent_metadata):
            metadata = builder.build(0, SimpleNamespace())
        permutation = metadata.pcp_context.padded_gather_idx
        assert permutation.data_ptr() == builder._pcp_gather_indices.data_ptr()
        assert permutation.tolist() == [0, 1, 2, 3]
        assert context.padded_gather_idx is None and metadata.prefill_query_start_loc is starts
        prefill = metadata.non_spec_prefill_metadata
        assert prefill.query_start_loc.tolist() == list(active_starts)
        if rows is None:
            assert prefill.query_start_loc is starts
            assert prefill.state_indices is slots
            assert prefill.has_initial_state is flags
        else:
            assert chunk.keep_meta.device.type == "cpu"
            assert prefill.active_rows.tolist() == rows
            assert prefill.query_start_loc.data_ptr() == buffers.offsets.data_ptr()
            assert prefill.state_indices.data_ptr() == buffers.state_indices.data_ptr()
            assert prefill.has_initial_state.data_ptr() == buffers.has_initial_state.data_ptr()
            slots, flags = slots[rows], flags[rows]
        torch.testing.assert_close(prefill.state_indices, slots)
        torch.testing.assert_close(prefill.has_initial_state, flags)


def test_replicated_decode_skips_permutation_until_prefill():
    builder = _make_permutation_builder()
    builder._is_pcp_decode_sharded = False
    builder._pcp_gather_indices.fill_(-1)
    source = torch.tensor([0, 1, 0, 1])
    context = replace(
        _make_permutation_context(2, 2),
        global_batch=SimpleNamespace(is_dummy=False, is_prefilling_np=torch.tensor([False]), has_prefill=False),
        padded_gather_idx=source,
    )
    metadata = SimpleNamespace(pcp_context=context)
    assert builder._attach_pcp_permutation(metadata) is metadata
    assert metadata.pcp_context is context
    assert metadata.pcp_context.padded_gather_idx is source
    assert torch.all(builder._pcp_gather_indices == -1)

    # A later prefill must still refresh the persistent graph-owned storage.
    context.global_batch.is_prefilling_np[0] = True
    context.global_batch.has_prefill = True
    metadata = builder._attach_pcp_permutation(metadata)
    assert metadata.pcp_context is not context
    assert metadata.pcp_context.padded_gather_idx.data_ptr() == builder._pcp_gather_indices.data_ptr()
    torch.testing.assert_close(metadata.pcp_context.padded_gather_idx, source)
    assert context.padded_gather_idx is source
