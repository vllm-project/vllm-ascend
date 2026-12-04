# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from tests.ut.ops.test_gdn_attn_builder import BatchSpec, _make_builder, create_common_attn_metadata
from vllm_ascend.models.glm5next.recoverssm_metadata import AscendKDARecoverSSMMetadataBuilder
from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder
from vllm_ascend.ops import recurrent_pcp
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


def test_context_is_reused_only_while_all_layer_buffers_remain_bound(monkeypatch):
    layers = [object(), object()]
    builder = AscendKimiKDARecoverSSMMetadataBuilder.__new__(AscendKimiKDARecoverSSMMetadataBuilder)
    builder.layer_names = ["layer0", "layer1"]
    builder.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=dict(zip(builder.layer_names, layers))),
        num_speculative_tokens=7,
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    builder.recoverssm_context = None
    old_context = SimpleNamespace(is_bound_to=MagicMock(return_value=True))
    new_context = SimpleNamespace(is_bound_to=MagicMock(return_value=True))
    create = MagicMock(side_effect=[old_context, new_context])
    monkeypatch.setattr("vllm_ascend.models.kimi_k3.recoverssm_metadata.KDARecoverSSMCommitContext.create", create)

    assert builder._get_recoverssm_context() is old_context
    create.assert_called_once_with(layers, spec_query_len=8, max_num_reqs=8)
    assert builder._get_recoverssm_context() is old_context
    old_context.is_bound_to.assert_called_once_with(layers)
    old_context.is_bound_to.return_value = False
    assert builder._get_recoverssm_context() is new_context
    assert create.call_count == 2


@pytest.mark.parametrize("pcp_size", [1, 2])
def test_recoverssm_pcp_builder_allocates_buffers_without_mutating_runner_config(pcp_size):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size, pcp_shard_decode_requests=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL, max_cudagraph_capture_size=4),
    )

    def init_base(self, spec, layers, vllm_config, device):
        self.decode_cudagraph_max_bs = vllm_config.compilation_config.max_cudagraph_capture_size

    with patch.object(AscendKDARecoverSSMMetadataBuilder, "__init__", init_base):
        builder = AscendKimiKDARecoverSSMMetadataBuilder(None, [], config, torch.device("cpu"))

    assert config.compilation_config.max_cudagraph_capture_size == 4
    assert builder.decode_cudagraph_max_bs == 4 * pcp_size
    if pcp_size > 1:
        assert builder._pcp_restore_idx.numel() == 16 * pcp_size
        assert builder._pcp_gather_indices.numel() == 16 * pcp_size
    else:
        assert not hasattr(builder, "_pcp_restore_idx")


def test_recoverssm_pcp_build_attaches_runner_layout():
    builder = object.__new__(AscendKimiKDARecoverSSMMetadataBuilder)
    builder.pcp_size = 2
    builder._is_pcp_decode_sharded = True
    builder._pcp_gather_indices = torch.empty(8, dtype=torch.long)
    builder._pcp_restore_idx = torch.empty(8, dtype=torch.long)
    builder._pcp_restore_mask = torch.empty(8, dtype=torch.bool)
    builder._pcp_local_idx = torch.empty(4, dtype=torch.long)
    builder._pcp_local_mask = torch.empty(4, dtype=torch.bool)
    context = AscendPCPAttentionContext(
        local_num_tokens=2,
        hidden_restore_idx=torch.tensor([0, 2, 1]),
        padded_gather_idx=torch.tensor([0, 2, 1, 0]),
        local_token_indices=torch.tensor([0, 2]),
        global_batch=SimpleNamespace(is_dummy=False, has_prefill=False, num_tokens=3),
        global_block_tables=(),
        global_slot_mappings=torch.empty(0),
    )
    common = SimpleNamespace(pcp_context=context)
    metadata = SimpleNamespace(pcp_context=context)

    with patch.object(AscendKDARecoverSSMMetadataBuilder, "build", return_value=metadata) as build_base:
        result = builder.build(0, common, fast_build=True)

    build_base.assert_called_once_with(0, common, fast_build=True)
    assert result.pcp_restore_idx.tolist() == [0, 2, 1, 0]
    assert result.pcp_restore_mask.tolist() == [True, True, True, False]
    assert result.pcp_output_indices.tolist() == [0, 2, 1, 0]


@pytest.mark.parametrize("for_capture", [False, True])
def test_recoverssm_real_builder_propagates_pcp_context(for_capture, monkeypatch):
    device = torch.device("cpu")
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=1))

    def make_recoverssm(spec, layers, config, device):
        config.parallel_config.prefill_context_parallel_size = 2
        config.parallel_config.pcp_shard_decode_requests = True
        config.cache_config.use_kda_recoverssm = True
        config.compilation_config.max_cudagraph_capture_size = 2
        config.compilation_config.static_forward_context = {name: object() for name in layers}
        builder = AscendKimiKDARecoverSSMMetadataBuilder(spec, layers, config, device)
        assert config.compilation_config.max_cudagraph_capture_size == 2
        return builder

    builder = _make_builder(
        device=device,
        num_heads=32,
        num_speculative_tokens=1,
        builder_cls=make_recoverssm,
        cudagraph_mode=CUDAGraphMode.FULL if for_capture else CUDAGraphMode.NONE,
    )
    # Avoid allocating model-layer state; the metadata builders themselves are real.
    recoverssm_context = SimpleNamespace(is_bound_to=lambda layers: True)
    builder.recoverssm_context = recoverssm_context
    common = create_common_attn_metadata(BatchSpec(seq_lens=[8] * 4, query_lens=[1] * 4), 16, device)
    context = AscendPCPAttentionContext(
        local_num_tokens=2,
        hidden_restore_idx=torch.tensor([0, 2, 1, 3]),
        padded_gather_idx=None if for_capture else torch.tensor([0, 2, 1, 3]),
        global_batch=SimpleNamespace(is_dummy=for_capture, num_tokens=4, num_tokens_after_padding=4, has_prefill=False),
        global_block_tables=(),
        global_slot_mappings=torch.empty(0),
    )
    common.pcp_context = context

    assert builder.decode_cudagraph_max_bs == (4 if for_capture else 2)
    if for_capture:
        metadata = builder.build_for_cudagraph_capture(common)
    else:
        metadata = builder.build(0, common, torch.ones(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32))

    assert metadata.pcp_restore_idx.tolist() == [0, 2, 1, 3]
    assert metadata.recoverssm_context is recoverssm_context
    assert metadata.recoverssm_commit is not None
    assert metadata.pcp_output_indices.tolist() == ([0, 1, 2, 3] if for_capture else [0, 2, 1, 3])

    if for_capture:
        assert builder.use_full_cuda_graph
        assert metadata.spec_query_start_loc.data_ptr() == builder.spec_query_start_loc.data_ptr()
        packed_address = metadata.pcp_output_indices.data_ptr()
        context.hidden_restore_idx.copy_(torch.tensor([3, 1, 2, 0]))
        common.pcp_context = replace(context, padded_gather_idx=torch.tensor([2, 1, 0, 0]))
        replay = builder.build(0, common, torch.ones(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32))
        assert replay.pcp_output_indices.data_ptr() == packed_address
        assert replay.pcp_output_indices.tolist() == [2, 1, 0, 0]
        assert replay.pcp_restore_idx.tolist() == [3, 1, 2, 0]


def test_recoverssm_commit_uses_corrected_lengths_across_page_boundary():
    def make_builder(spec, layers, config, device):
        config.cache_config.use_kda_recoverssm = True
        config.compilation_config.static_forward_context = {name: object() for name in layers}
        return AscendKimiKDARecoverSSMMetadataBuilder(spec, layers, config, device)

    device = torch.device("cpu")
    builder = _make_builder(
        device=device,
        num_heads=32,
        num_speculative_tokens=3,
        builder_cls=make_builder,
        mamba_cache_mode="align",
        block_size=16,
    )
    builder.recoverssm_context = SimpleNamespace(is_bound_to=lambda layers: True)
    common = create_common_attn_metadata(BatchSpec(seq_lens=[33, 17], query_lens=[3, 2]), 16, device)
    if not vllm_version_is("0.34.0"):
        # The native Mamba policy reserves draft slots beyond the last live page.
        draft_slots = builder.vllm_config.speculative_config.num_speculative_tokens
        common.block_table_tensor = torch.nn.functional.pad(common.block_table_tensor, (0, draft_slots))
    common.is_prefilling.fill_(False)
    # The optimistic second row points at page 1; the corrected count
    # after rejection puts its last token on page 0.
    common.seq_lens = torch.tensor([33, 16], dtype=torch.int32)
    meta = builder.build(0, common, torch.tensor([2, 1]), torch.tensor([2, 1]))
    align = meta.recoverssm_commit.align
    torch.testing.assert_close(align.num_computed_tokens, torch.tensor([30, 14], dtype=torch.int32))
    assert meta.recoverssm_commit.state_indices[:, 0].tolist() == [
        common.block_table_tensor[0, 2].item(),
        common.block_table_tensor[1, 0].item(),
    ]
