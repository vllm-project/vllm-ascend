# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNHostMetadataBuilder,
    GDNCausalConv1dMetadata,
    GDNPrefillMetadata,
)
from vllm_ascend.models.glm5next.gdn_metadata import Glm5NextKDAPrefillBuffers
from vllm_ascend.models.glm5next.kda import Glm5NextGDNHostMetadataBuilder, Glm5NextPCPMetadataMixin
from vllm_ascend.models.glm5next.recoverssm_metadata import (
    AscendKDARecoverSSMMetadataBuilder,
    Glm5NextRecoverSSMMetadataBuilder,
)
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
@pytest.mark.parametrize("offsets", [(0, 64, 129), (0, 64, 64, 129)])
def test_glm_build_attaches_permutation_and_kda_offsets(builder_cls, base_cls, offsets):
    builder = _make_permutation_builder(builder_cls)
    buffers = Glm5NextKDAPrefillBuffers(4, torch.device("cpu"))
    builder._kda_prefill_buffers = buffers
    context = _make_permutation_context(2, 4)
    common = SimpleNamespace()
    compact_offsets = (0, 64, 129) if len(offsets) == 4 else None
    starts = torch.tensor(offsets, dtype=torch.int32)
    indices = torch.arange(1, len(offsets), dtype=torch.int32)
    flags = indices != 1
    base_metadata = SimpleNamespace(
        pcp_context=context,
        prefill_query_start_loc=starts,
        prefill_state_indices=indices,
        prefill_has_initial_state=flags,
        non_spec_prefill_metadata=SimpleNamespace(
            chunk=SimpleNamespace(cu_seqlens_host=offsets, cu_seqlens_kern=compact_offsets)
        ),
    )
    with patch.object(base_cls, "build", return_value=base_metadata) as build:
        metadata = builder.build(0, common)
    build.assert_called_once_with(0, common)
    assert metadata is base_metadata
    assert metadata.pcp_context.padded_gather_idx.data_ptr() == builder._pcp_gather_indices.data_ptr()
    assert metadata.pcp_context.padded_gather_idx.tolist() == [0, 1, 2, 3]
    assert context.padded_gather_idx is None
    assert metadata.prefill_query_start_loc is starts
    if compact_offsets is None:
        torch.testing.assert_close(metadata.kda_prefill_query_start_loc, starts)
        torch.testing.assert_close(metadata.kda_prefill_state_indices, indices)
        torch.testing.assert_close(metadata.kda_prefill_has_initial_state, flags)
    else:
        assert metadata.kda_prefill_query_start_loc.tolist() == list(compact_offsets)
        assert metadata.kda_prefill_state_indices.tolist() == [1, 3]
        assert metadata.kda_prefill_has_initial_state.tolist() == [False, True]
        assert metadata.kda_prefill_rows.data_ptr() == buffers.active_rows.data_ptr()

    updated = SimpleNamespace(
        pcp_context=context,
        prefill_query_start_loc=torch.tensor([0, 0, 48, 48], dtype=torch.int32),
        prefill_state_indices=torch.tensor([11, 12, 13], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([False, True, False]),
        non_spec_prefill_metadata=SimpleNamespace(
            chunk=SimpleNamespace(cu_seqlens_host=(0, 0, 48, 48), cu_seqlens_kern=(0, 48))
        ),
    )
    with patch.object(base_cls, "build", return_value=updated):
        live = builder.build(0, common)
    assert live.kda_prefill_query_start_loc.data_ptr() == metadata.kda_prefill_query_start_loc.data_ptr()
    assert live.kda_prefill_state_indices.data_ptr() == metadata.kda_prefill_state_indices.data_ptr()
    assert live.kda_prefill_has_initial_state.data_ptr() == metadata.kda_prefill_has_initial_state.data_ptr()
    assert live.kda_prefill_rows.data_ptr() == buffers.active_rows.data_ptr()
    assert live.kda_prefill_query_start_loc.tolist() == [0, 48]
    assert live.kda_prefill_rows.tolist() == [1]
    assert live.kda_prefill_state_indices.tolist() == [12]
    assert live.kda_prefill_has_initial_state.tolist() == [True]


def test_glm_follower_compacts_state_after_block_table_update():
    builder = Glm5NextGDNHostMetadataBuilder.__new__(Glm5NextGDNHostMetadataBuilder)
    builder.supports_update_block_table = True
    builder.use_full_cuda_graph = False
    builder._spec_conv_indices = builder._conv_output_buffer = None
    device = torch.device("cpu")
    builder._kda_prefill_buffers = Glm5NextKDAPrefillBuffers(3, device)
    builder.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False, mamba_cache_mode="none")
    )
    starts = torch.tensor([0, 64, 64, 129], dtype=torch.int32)
    slots = torch.tensor([11, 12, 13], dtype=torch.int32)
    flags = torch.tensor([True, False, True])
    chunk = SimpleNamespace(cu_seqlens_host=(0, 64, 64, 129), cu_seqlens_kern=(0, 64, 129))
    batch = SimpleNamespace(
        gdn_num_reqs=3,
        num_prefills=2,
        num_decodes=0,
        prefill_query_start_loc=starts,
        non_spec_query_start_loc=starts,
        prefill_state_indices=slots,
        prefill_has_initial_state=flags,
        spec_sequence_masks=None,
        spec_decode_metadata=None,
        non_spec_decode_metadata=None,
        non_spec_prefill_metadata=GDNPrefillMetadata(GDNCausalConv1dMetadata(starts, slots[:, None], flags), chunk),
    )
    capture_chunk = SimpleNamespace(cu_seqlens_host=(0, 65, 129, 129), cu_seqlens_kern=(0, 65, 129))
    captured = builder._kda_prefill_buffers.prepare(
        SimpleNamespace(
            **(
                vars(batch)
                | {"non_spec_prefill_metadata": replace(batch.non_spec_prefill_metadata, chunk=capture_chunk)}
            )
        )
    )
    metadata = Glm5NextKDAPrefillBuffers(3, device).prepare(batch)
    block_table = torch.tensor([[21], [22], [23]], dtype=torch.int32)
    with (
        patch.object(builder, "_ensure_conv_index_buffers"),
        patch.object(builder, "_ensure_conv_output_buffer"),
    ):
        follower = builder.update_block_table(metadata, block_table, graph_state_updates=[])
        refreshed = builder.update_block_table(metadata, block_table + 10, graph_state_updates=[])

    for field in ("query_start_loc", "rows", "state_indices", "has_initial_state"):
        name = f"kda_prefill_{field}"
        address = getattr(captured, name).data_ptr()
        assert getattr(metadata, name).data_ptr() != address
        assert getattr(follower, name).data_ptr() == getattr(refreshed, name).data_ptr() == address
    assert refreshed.kda_prefill_query_start_loc.tolist() == [0, 64, 129]
    assert refreshed.kda_prefill_rows.tolist() == [0, 2]
    assert refreshed.kda_prefill_state_indices.tolist() == [31, 33]
    assert refreshed.kda_prefill_has_initial_state.tolist() == [True, True]
    assert metadata.kda_prefill_state_indices.tolist() == [11, 13]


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
