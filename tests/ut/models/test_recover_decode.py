# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.gdn_attn_builder import GDNSpecCausalConv1dMetadata, GDNSpecDecodeMetadata
from vllm_ascend.attention.gdn_recoverssm_metadata import (
    AscendGDNRecoverSSMCommitMetadata,
    AscendGDNRecoverSSMMetadataBuilder,
)
from vllm_ascend.ops.triton.mamba.graph_state import GDNGraphStateUpdater
from vllm_ascend.worker.v2.model_states.mamba_hybrid import _partition_gdn_groups


def make_builder():
    builder = AscendGDNRecoverSSMMetadataBuilder.__new__(AscendGDNRecoverSSMMetadataBuilder)
    builder.layer_names = []
    builder.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    builder._context = SimpleNamespace(layer_caches=[])
    builder.spec_state_indices_tensor = torch.full((4, 8), -99, dtype=torch.int32)
    builder.mamba_aligned_state_indices = torch.tensor([[4], [6], [8]], dtype=torch.int32)
    builder.graph_state_updater = GDNGraphStateUpdater()
    builder.share_recover_decode = True
    builder.supports_update_block_table = False
    return builder


def make_leader():
    loc = torch.tensor([0, 8, 16, 16], dtype=torch.int32)
    ids = torch.tensor([[15], [16], [0]], dtype=torch.int32)
    conv = GDNSpecCausalConv1dMetadata(loc, ids[:, 0], torch.ones(3, dtype=torch.int32))
    commit = AscendGDNRecoverSSMCommitMetadata(ids, loc, None, ids, loc[:2], 128)
    return SimpleNamespace(
        num_decodes=0,
        num_prefills=0,
        num_spec_decodes=2,
        recoverssm_commit=commit,
        spec_state_indices_tensor=ids,
        spec_decode_metadata=GDNSpecDecodeMetadata(conv, None),
    )


def test_rebind_and_replay_with_padding():
    leader = make_leader()
    builders = [make_builder(), make_builder()]
    updater = GDNGraphStateUpdater()
    captured = []
    for step in (0, 5):
        writes = []
        for idx, builder in enumerate(builders):
            table = torch.tensor([[12], [13]], dtype=torch.int32)
            builder.mamba_aligned_state_indices.add_(step + idx)
            result = builder.reuse_recover_decode(leader, table, writes)
            assert result.recoverssm_context is builder._context
            assert result.recoverssm_commit.block_table is table
            assert result.recoverssm_commit.state_indices is result.spec_state_indices_tensor
            if not step:
                captured.append(result)
        updater.apply(writes)
        for idx, result in enumerate(captured):
            expected = builders[idx].mamba_aligned_state_indices[:2, 0].tolist() + [
                builders[idx]._SPEC_GRAPH_PAD_SLOT_ID
            ]
            assert result.spec_decode_metadata.spec_causal_conv1d.cache_indices.tolist() == expected
            assert result.recoverssm_commit.state_indices[:, 0].tolist() == expected
            assert builders[idx].spec_state_indices_tensor[-1].tolist() == [-99] * 8
        assert leader.spec_decode_metadata.spec_causal_conv1d.cache_indices.tolist() == [15, 16, 0]


def test_no_mixed_rows():
    leader = make_leader()
    leader.num_prefills = 1
    with pytest.raises(AssertionError):
        make_builder().reuse_recover_decode(leader, None, [])


def test_share_only_compatible_full_decodes():
    def group(name, spec):
        builder = make_builder()
        return SimpleNamespace(
            get_metadata_builder=lambda _: builder, metadata_builders=[builder], layer_names=[name], kv_cache_spec=spec
        )

    groups = [[group("a", 1)], [group("b", 1)], [group("c", 2)]]
    assert not _partition_gdn_groups(groups)[1]
    retained, followers = _partition_gdn_groups(groups, share_recover=True)
    assert retained == [groups[0], [], groups[2]]
    assert len(followers) == 1 and followers[0][3][0] == "a"
