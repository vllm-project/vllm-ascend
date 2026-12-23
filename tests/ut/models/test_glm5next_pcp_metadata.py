# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.kda import Glm5NextGDNHostMetadataBuilder, Glm5NextPCPMetadataMixin
from vllm_ascend.models.glm5next.recoverssm_metadata import (
    AscendKDARecoverSSMMetadataBuilder,
    Glm5NextRecoverSSMMetadataBuilder,
)
from vllm_ascend.ops import recurrent_pcp
from vllm_ascend.ops.head_parallel import get_head_parallel_size
from vllm_ascend.ops.recurrent_pcp import PCPRecurrentMetadataBuilderMixin
from vllm_ascend.ops.triton.kda.kda import _packed_bfg_row_width
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


def _make_permutation_builder(builder_cls=Glm5NextPCPMetadataMixin):
    builder = builder_cls.__new__(builder_cls)
    builder.pcp_size = 2
    builder._is_pcp_decode_sharded = True
    builder._init_pcp_buffers(8, torch.device("cpu"))
    return builder


def _make_permutation_context(local_tokens, global_tokens):
    return AscendPCPAttentionContext(
        global_batch=SimpleNamespace(is_dummy=True, num_tokens_after_padding=global_tokens, num_tokens=global_tokens),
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
def test_glm_metadata_refreshes_capture_indices_without_mutating_pcp(
    local_tokens, global_tokens, expected, monkeypatch
):
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    builder = _make_permutation_builder()
    capture_context = _make_permutation_context(local_tokens, global_tokens)
    captured = builder._attach_pcp(SimpleNamespace(pcp_context=capture_context), capture_context)
    indices = captured.pcp_output_indices
    assert indices.tolist() == expected
    assert capture_context.padded_gather_idx is None
    # The graph keeps this address while subsequent batches change ownership.
    source = torch.arange(2 * local_tokens).flip(0) % global_tokens
    live_context = replace(
        capture_context,
        global_batch=SimpleNamespace(is_dummy=False, num_tokens=global_tokens),
        padded_gather_idx=source,
    )
    live = builder._attach_pcp(SimpleNamespace(pcp_context=live_context), live_context)
    assert live.pcp_output_indices.data_ptr() == indices.data_ptr()
    assert live.pcp_context.hidden_restore_idx is live_context.hidden_restore_idx
    assert indices.data_ptr() != source.data_ptr()
    torch.testing.assert_close(indices, source)
    assert live_context.padded_gather_idx is source


@pytest.mark.parametrize("local_tokens", [16_384, 24_576])
def test_glm_pcp16_indexed_norm_fits_int32(local_tokens, monkeypatch):
    """Exercise the full PCP permutation without allocating the attention and gate tensors."""
    parallel = SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=16, pcp_shard_decode_requests=True)
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    builder = _make_permutation_builder()
    builder.pcp_size = parallel.prefill_context_parallel_size
    builder._init_pcp_buffers(local_tokens, torch.device("cpu"))
    global_tokens = local_tokens * parallel.prefill_context_parallel_size
    context = _make_permutation_context(local_tokens, global_tokens)
    metadata = builder._attach_pcp(SimpleNamespace(), context)
    indices = metadata.pcp_output_indices
    max_token = int(indices.max())
    assert max_token == global_tokens - 1

    # GLM-5.3-Flash shards its 64 KDA heads across TP x PCP.
    heads, dim = 64 // get_head_parallel_size(parallel), 128
    max_dense_offset = indices.numel() * heads * dim - 1
    max_gate_offset = max_token * _packed_bfg_row_width(heads, dim) + heads * dim - 1
    assert max(max_token, max_dense_offset, max_gate_offset) <= torch.iinfo(torch.int32).max


@pytest.mark.parametrize("invalid", ["missing-layout", "short-layout", "long-layout", "empty-local"])
def test_glm_metadata_rejects_invalid_permutations(invalid, monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    builder = _make_permutation_builder()
    context = _make_permutation_context(2, 4)
    if invalid == "missing-layout":
        context.global_batch.is_dummy = False
    elif invalid in ("short-layout", "long-layout"):
        context.global_batch.is_dummy = False
        count = 3 if invalid == "short-layout" else 5
        context = replace(context, padded_gather_idx=torch.arange(count))
    else:
        context = replace(context, local_num_tokens=0)
    with pytest.raises(ValueError, match="Recurrent PCP"):
        builder._attach_pcp(SimpleNamespace(pcp_context=context), context)


def test_local_selection_builder_does_not_stage_packed_output(monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    builder = _make_permutation_builder(PCPRecurrentMetadataBuilderMixin)
    context = replace(_make_permutation_context(2, 4), padded_gather_idx=torch.tensor([0, 2, 1]))
    metadata = builder._attach_pcp(SimpleNamespace(), context)
    assert metadata.pcp_local_idx.tolist() == [0, 1]
    assert not hasattr(metadata, "pcp_output_indices")


@pytest.mark.parametrize(
    "builder_cls,base_cls",
    [
        pytest.param(Glm5NextGDNHostMetadataBuilder, AscendGDNHostMetadataBuilder, id="gdn"),
        pytest.param(Glm5NextRecoverSSMMetadataBuilder, AscendKDARecoverSSMMetadataBuilder, id="recoverssm"),
    ],
)
def test_glm_build_attaches_model_owned_permutation(builder_cls, base_cls, monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    builder = _make_permutation_builder(builder_cls)
    context = _make_permutation_context(2, 4)
    common = SimpleNamespace()
    base_metadata = SimpleNamespace(pcp_context=context)
    with patch.object(base_cls, "build", return_value=base_metadata) as build:
        metadata = builder.build(0, common)
    build.assert_called_once_with(0, common)
    assert metadata is base_metadata
    assert metadata.pcp_output_indices.data_ptr() == builder._pcp_gather_indices.data_ptr()
    assert metadata.pcp_output_indices.tolist() == [0, 1, 2, 3]
    assert context.padded_gather_idx is None


def test_replicated_decode_skips_permutation_until_prefill(monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0))
    builder = _make_permutation_builder()
    builder._is_pcp_decode_sharded = False
    builder._pcp_gather_indices.fill_(-1)
    source = torch.tensor([0, 1, 0, 1])
    context = replace(
        _make_permutation_context(2, 2),
        global_batch=SimpleNamespace(
            is_dummy=False, num_tokens=2, is_prefilling_np=torch.tensor([False]), has_prefill=False
        ),
        padded_gather_idx=source,
    )
    metadata = SimpleNamespace(pcp_context=context)
    assert builder._attach_pcp(metadata, context) is metadata
    assert metadata.pcp_context is context
    assert metadata.pcp_context.padded_gather_idx is source
    assert not metadata.pcp_needs_token_gather
    assert metadata.pcp_output_indices is None
    assert torch.all(builder._pcp_gather_indices == -1)

    # A later prefill must still refresh the persistent graph-owned storage.
    context.global_batch.is_prefilling_np[0] = True
    context.global_batch.has_prefill = True
    metadata = builder._attach_pcp(metadata, context)
    assert metadata.pcp_needs_token_gather
    assert metadata.pcp_output_indices.data_ptr() == builder._pcp_gather_indices.data_ptr()
    torch.testing.assert_close(metadata.pcp_output_indices, source)
    assert context.padded_gather_idx is source


@pytest.mark.parametrize(
    ("mode", "shard_decode", "expected_capture_size"),
    [
        (CUDAGraphMode.NONE, True, 4),
        (CUDAGraphMode.PIECEWISE, True, 4),
        (CUDAGraphMode.FULL, False, 4),
        (CUDAGraphMode.FULL, True, 8),
    ],
)
def test_pcp_builder_scales_only_sharded_full_graph_capacity(mode, shard_decode, expected_capture_size):
    parallel = SimpleNamespace(prefill_context_parallel_size=2, pcp_shard_decode_requests=shard_decode)
    graph = SimpleNamespace(cudagraph_mode=mode, max_cudagraph_capture_size=4)
    config = SimpleNamespace(
        parallel_config=parallel, compilation_config=graph, scheduler_config=SimpleNamespace(max_num_batched_tokens=6)
    )

    def init_base(self, spec, layers, vllm_config, device):
        self.supports_update_block_table = False
        self.decode_cudagraph_max_bs = vllm_config.compilation_config.max_cudagraph_capture_size

    with patch.object(AscendGDNHostMetadataBuilder, "__init__", init_base):
        builder = Glm5NextGDNHostMetadataBuilder(None, [], config, torch.device("cpu"))

    assert builder.decode_cudagraph_max_bs == expected_capture_size
    assert builder._uses_fixed_restore == (mode != CUDAGraphMode.NONE)
    assert not hasattr(builder, "_pcp_restore_idx")
    assert builder._pcp_gather_indices.numel() == 2 * max(6, expected_capture_size)
    assert config.compilation_config is graph
    assert graph.max_cudagraph_capture_size == 4


def test_shared_reorder_masks_fixed_input_and_local_padding(monkeypatch):
    rank_input = torch.tensor([[20.0], [99.0]])
    gathered = torch.tensor([[10.0], [30.0], [20.0], [99.0]])
    group = SimpleNamespace(rank_in_group=1, all_gather=lambda values, dim: gathered)
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: group)
    context = replace(
        _make_permutation_context(2, 3),
        global_batch=SimpleNamespace(is_dummy=False, num_tokens=3),
        hidden_restore_idx=torch.tensor([0, 2, 1]),
        local_token_indices=torch.tensor([1]),
        padded_gather_idx=torch.tensor([0, 2, 1, 0]),
    )
    masked = _make_permutation_builder()._attach_pcp(SimpleNamespace(), context)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"kda": masked}))

    masked_tokens = recurrent_pcp.pcp_gather_tokens(rank_input, 2, "kda")
    torch.testing.assert_close(masked_tokens, torch.tensor([[10.0], [20.0], [30.0], [0.0]]))
    expected = torch.tensor([[20.0], [0.0]])
    local = recurrent_pcp.finish_recurrent_pcp_projection(masked_tokens, masked, 2, select_rows=True)
    torch.testing.assert_close(local, expected)

    # A captured output buffer can be larger than the current padded batch.
    out = torch.full((5, 1), -1.0)
    address = out.data_ptr()
    for select_rows, rows in ((True, masked_tokens), (False, rank_input)):
        out.fill_(-1)
        result = recurrent_pcp.finish_recurrent_pcp_projection(rows, masked, 2, select_rows=select_rows, out=out)
        assert result.data_ptr() == address
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(out[2:], torch.full((3, 1), -1.0))
    with pytest.raises(ValueError, match="output buffer"):
        recurrent_pcp.finish_recurrent_pcp_projection(rank_input, masked, 2, select_rows=False, out=out[:1])


def test_select_recurrent_pcp_tokens_masks_output_buffer_in_place():
    tokens = torch.tensor([[10.0], [20.0]])
    indices = torch.tensor([1, 0])
    valid_mask = torch.tensor([True, False])
    out = torch.empty_like(tokens)
    out_address = out.data_ptr()

    selected = recurrent_pcp.select_recurrent_pcp_tokens(tokens, indices, valid_mask, out=out)

    torch.testing.assert_close(out, torch.tensor([[20.0], [0.0]]))
    assert selected is out
    assert selected.data_ptr() == out_address
