# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from tests.ut.ops.test_gdn_attn_builder import BatchSpec, _make_builder, create_common_attn_metadata
from vllm_ascend.models.glm5next.recoverssm_metadata import AscendKDARecoverSSMMetadataBuilder
from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder
from vllm_ascend.ops import recurrent_pcp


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
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size, tensor_parallel_size=2),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=4),
    )

    def init_base(self, spec, layers, vllm_config, device):
        self.decode_cudagraph_max_bs = vllm_config.compilation_config.max_cudagraph_capture_size

    with (
        patch.object(AscendKDARecoverSSMMetadataBuilder, "__init__", init_base),
        patch.object(recurrent_pcp, "get_pcp_group", return_value=SimpleNamespace(rank_in_group=1)),
    ):
        builder = AscendKimiKDARecoverSSMMetadataBuilder(None, [], config, torch.device("cpu"))

    assert config.compilation_config.max_cudagraph_capture_size == 4
    assert builder.decode_cudagraph_max_bs == 4 * pcp_size
    assert builder.pcp_rank == (1 if pcp_size > 1 else 0)
    assert builder._pcp_restore_idx.numel() == 16 * pcp_size
    assert builder._pcp_local_idx.numel() == 16
    assert builder.head_parallel_size == 2 * pcp_size


def test_recoverssm_pcp_build_attaches_permutations_and_padding_masks():
    builder = object.__new__(AscendKimiKDARecoverSSMMetadataBuilder)
    builder.pcp_size = 2
    builder.pcp_rank = 0
    builder.head_parallel_size = 4
    builder._pcp_scatter_idx = torch.zeros(8, dtype=torch.long)
    builder._pcp_scatter_mask = torch.zeros(8, dtype=torch.bool)
    builder._pcp_logical_idx = torch.arange(8, dtype=torch.long)
    builder._pcp_restore_idx = torch.zeros(8, dtype=torch.long)
    builder._pcp_restore_mask = torch.zeros(8, dtype=torch.bool)
    builder._pcp_local_idx = torch.zeros(4, dtype=torch.long)
    builder._pcp_local_mask = torch.zeros(4, dtype=torch.bool)
    context = SimpleNamespace(
        local_num_tokens=2,
        hidden_restore_idx=torch.tensor([0, 2, 1]),
        local_token_indices=torch.tensor([0, 2]),
        global_batch=SimpleNamespace(num_tokens=3),
    )
    common = SimpleNamespace(pcp_context=context)
    metadata = SimpleNamespace(pcp_context=context)

    with patch.object(AscendKDARecoverSSMMetadataBuilder, "build", return_value=metadata) as build_base:
        result = builder.build(0, common, fast_build=True)

    build_base.assert_called_once_with(0, common, fast_build=True)
    assert result.pcp_restore_idx.tolist() == [0, 2, 1, 0]
    assert result.pcp_restore_mask.tolist() == [True, True, True, False]
    assert result.pcp_local_idx.tolist() == [0, 2]
    assert result.pcp_local_mask.tolist() == [True, True]
    assert result.pcp_scatter_idx.tolist() == [0, 2, 1, 0]
    assert result.pcp_scatter_mask.tolist() == [True, True, True, False]


@pytest.mark.parametrize("for_capture", [False, True])
def test_recoverssm_real_builder_propagates_pcp_context(for_capture):
    device = torch.device("cpu")
    group = SimpleNamespace(rank_in_group=1)

    def make_recoverssm(spec, layers, config, device):
        config.parallel_config.prefill_context_parallel_size = 2
        config.cache_config.use_kda_recoverssm = True
        config.compilation_config.max_cudagraph_capture_size = 2
        config.compilation_config.static_forward_context = {name: object() for name in layers}
        builder = AscendKimiKDARecoverSSMMetadataBuilder(spec, layers, config, device)
        assert config.compilation_config.max_cudagraph_capture_size == 2
        return builder

    with patch.object(recurrent_pcp, "get_pcp_group", return_value=group):
        builder = _make_builder(
            device=device,
            num_heads=32,
            num_speculative_tokens=1,
            builder_cls=make_recoverssm,
            cudagraph_mode=CUDAGraphMode.FULL if for_capture else CUDAGraphMode.NONE,
        )
    # Avoid allocating model-layer state; the metadata builders themselves are real.
    recoverssm_context = SimpleNamespace(is_bound_to=lambda layers: True, deferred_replay=None)
    builder.recoverssm_context = recoverssm_context
    common = create_common_attn_metadata(BatchSpec(seq_lens=[8] * 4, query_lens=[1] * 4), 16, device)
    context = SimpleNamespace(
        local_num_tokens=2,
        hidden_restore_idx=torch.tensor([0, 2, 1, 3]),
        local_token_indices=None if for_capture else torch.tensor([1, 3]),
        global_batch=SimpleNamespace(num_tokens=4),
    )
    common.pcp_context = context

    # Four global tokens exceed the rank-local capture limit of two, but fit
    # the builder's scaled limit. Capture dummies have no local_token_indices.
    assert builder.decode_cudagraph_max_bs == 4
    if for_capture:
        metadata = builder.build_for_cudagraph_capture(common)
    else:
        metadata = builder.build(0, common, torch.ones(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32))

    assert metadata.pcp_context is context
    assert metadata.recoverssm_context is recoverssm_context
    assert metadata.recoverssm_commit is not None
    assert metadata.pcp_restore_idx.tolist() == [0, 2, 1, 3]
    assert metadata.pcp_restore_mask.tolist() == [True, True, True, True]
    assert metadata.pcp_local_idx.tolist() == ([2, 3] if for_capture else [1, 3])
    assert metadata.pcp_local_mask.tolist() == [True, True]

    if for_capture:
        assert builder.use_full_cuda_graph
        assert metadata.spec_query_start_loc.data_ptr() == builder.spec_query_start_loc.data_ptr()
        addresses = [metadata.pcp_restore_idx.data_ptr(), metadata.pcp_local_idx.data_ptr()]
        context.hidden_restore_idx = torch.tensor([3, 1, 2])
        context.local_token_indices = torch.tensor([0])
        replay = builder.build(0, common, torch.ones(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32))
        assert [replay.pcp_restore_idx.data_ptr(), replay.pcp_local_idx.data_ptr()] == addresses
        assert replay.pcp_restore_idx.tolist() == [3, 1, 2, 0]
        assert replay.pcp_restore_mask.tolist() == [True, True, True, False]
        assert replay.pcp_local_idx.tolist() == [0, 0]
        assert replay.pcp_local_mask.tolist() == [True, False]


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
    builder.recoverssm_context = SimpleNamespace(is_bound_to=lambda layers: True, deferred_replay=None)
    common = create_common_attn_metadata(BatchSpec(seq_lens=[33, 17], query_lens=[3, 2]), 16, device)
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


def test_deferred_replay_stages_only_with_a_fused_verify():
    """Only defer when every layer's TileLang fused verify can fold the plan; the Triton verifier ignores it."""
    builder = AscendKimiKDARecoverSSMMetadataBuilder.__new__(AscendKimiKDARecoverSSMMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    builder.layer_names = []
    replay = SimpleNamespace(ready=False, stage=MagicMock())
    context = SimpleNamespace(
        is_bound_to=lambda layers: True,
        deferred_replay=replay,
        spec_query_len=2,
        checkpoints=(torch.zeros(1, 96, 1, 1),),
    )
    builder.recoverssm_context = context
    m = SimpleNamespace(is_prefilling=torch.zeros(2, dtype=torch.bool))
    commit = SimpleNamespace(
        request_indices=torch.tensor([1, 0], dtype=torch.int32),
        state_indices=torch.tensor([[3], [4]], dtype=torch.int32),
    )
    metadata = SimpleNamespace(num_prefills=0, num_spec_decodes=2, recoverssm_commit=commit)

    builder._stage_deferred_replay(m, metadata, None)
    replay.stage.assert_not_called()

    replay.ready = True
    builder._stage_deferred_replay(m, metadata, None)
    replay.stage.assert_called_once()
    count, requests, states, eager = replay.stage.call_args.args
    assert count == 2
    assert eager is None
    torch.testing.assert_close(requests, commit.request_indices)
    torch.testing.assert_close(states, commit.state_indices[:, 0])


def test_prefilling_rows_fold_a_kept_checkpoint_and_drop_a_fresh_one():
    """A continued prefill folds its pending window before the prefill gathers it; a rebuilt state just drops it."""
    builder = AscendKDARecoverSSMMetadataBuilder.__new__(AscendKDARecoverSSMMetadataBuilder)
    builder.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False))
    builder.layer_names = []
    replay = SimpleNamespace(ready=False, pending_possible=True, clear_request_slots=MagicMock())
    flush = MagicMock()
    builder.recoverssm_context = SimpleNamespace(deferred_replay=replay, flush_pending=flush)
    states = torch.tensor([[7], [8]], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_prefills=2,
        num_decodes=0,
        num_spec_decodes=0,
        non_spec_state_indices_tensor=states,
        prefill_has_initial_state=torch.tensor([True, False]),
        recoverssm_commit=None,
    )

    # The prefill-only batch has no commit metadata, yet its continued row still folds.
    builder._stage_deferred_replay(SimpleNamespace(), metadata, None)
    flush.assert_called_once_with(states[:, 0], metadata.prefill_has_initial_state)
    replay.clear_request_slots.assert_called_once_with(states[:, 0])

    # Nothing pending: the slots are only dropped, so a rebuilt state cannot inherit a stale window.
    flush.reset_mock()
    replay.pending_possible = False
    builder._stage_deferred_replay(SimpleNamespace(), metadata, None)
    flush.assert_not_called()
    assert replay.clear_request_slots.call_count == 2

    # A decode-only batch leaves the plan alone.
    replay.clear_request_slots.reset_mock()
    metadata.num_prefills = 0
    builder._stage_deferred_replay(SimpleNamespace(), metadata, None)
    replay.clear_request_slots.assert_not_called()


def test_boundary_crossing_step_falls_back_unless_records_are_pending(monkeypatch):
    """A crossing row takes the stock commit; the step still stages an earlier step's pending records."""
    builder = AscendKimiKDARecoverSSMMetadataBuilder.__new__(AscendKimiKDARecoverSSMMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    builder.layer_names = []
    replay = SimpleNamespace(ready=True, stage=MagicMock(), pending_possible=False)
    builder.recoverssm_context = SimpleNamespace(
        is_bound_to=lambda layers: True,
        deferred_replay=replay,
        spec_query_len=2,
        checkpoints=(torch.zeros(1, 96, 1, 1),),
    )
    m = SimpleNamespace(is_prefilling=torch.zeros(2, dtype=torch.bool))
    commit = SimpleNamespace(
        request_indices=torch.tensor([1, 0], dtype=torch.int32),
        state_indices=torch.tensor([[3], [4]], dtype=torch.int32),
    )
    metadata = SimpleNamespace(num_prefills=0, num_spec_decodes=2, recoverssm_commit=commit)
    monkeypatch.setattr(builder, "_eager_boundary_mask", lambda *_args: torch.tensor([1, 0], dtype=torch.int32))

    # Nothing was deferred: the step runs the stock verify and commit as is.
    builder._stage_deferred_replay(m, metadata, None)
    replay.stage.assert_not_called()

    # A pending count must still fold: the crossing row commits, the clear row keeps its deferral.
    replay.pending_possible = True
    builder._stage_deferred_replay(m, metadata, None)
    assert replay.stage.call_args.args[3].tolist() == [1, 0]

    # Without a crossing row the boundary mask reaches the plan unchanged.
    monkeypatch.setattr(builder, "_eager_boundary_mask", lambda *_args: torch.zeros(2, dtype=torch.int32))
    builder._stage_deferred_replay(m, metadata, None)
    assert replay.stage.call_args.args[3].tolist() == [0, 0]


def test_defer_gate_needs_tasks_and_a_short_window():
    """Defer needs batch x heads >= 192 and window 2..4; below the floor a step only stages pending records."""
    builder = AscendKimiKDARecoverSSMMetadataBuilder.__new__(AscendKimiKDARecoverSSMMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    builder.layer_names = []
    replay = SimpleNamespace(ready=True, stage=MagicMock(), pending_possible=False)
    builder.recoverssm_context = SimpleNamespace(
        is_bound_to=lambda layers: True,
        deferred_replay=replay,
        spec_query_len=4,
        checkpoints=(torch.zeros(1, 8, 1, 1),),
    )
    m = SimpleNamespace(is_prefilling=torch.zeros(2, dtype=torch.bool))
    commit = SimpleNamespace(
        request_indices=torch.tensor([1, 0], dtype=torch.int32),
        state_indices=torch.tensor([[3], [4]], dtype=torch.int32),
    )
    metadata = SimpleNamespace(num_prefills=0, num_spec_decodes=2, recoverssm_commit=commit)

    # 2 rows x 8 heads is below the floor: the stock path handles the step.
    builder._stage_deferred_replay(m, metadata, None)
    replay.stage.assert_not_called()

    # Pending records still fold, with every row committing at once.
    replay.pending_possible = True
    builder._stage_deferred_replay(m, metadata, None)
    assert replay.stage.call_args.args[3].tolist() == [1, 1]

    # A window outside 2..4 never defers, even with enough rows.
    replay.stage.reset_mock()
    replay.pending_possible = False
    builder.recoverssm_context.spec_query_len = 5
    builder.recoverssm_context.checkpoints = (torch.zeros(1, 96, 1, 1),)
    builder._stage_deferred_replay(m, metadata, None)
    replay.stage.assert_not_called()


def test_boundary_mask_keeps_the_step_after_a_deferred_one_clear():
    """A row defers only while this step and the next stay clear of its cache block."""
    builder = AscendKimiKDARecoverSSMMetadataBuilder.__new__(AscendKimiKDARecoverSSMMetadataBuilder)
    builder.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=True))
    builder.kv_cache_spec = SimpleNamespace(block_size=64)
    builder.num_spec = 3
    m = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 4, 8, 12], dtype=torch.int32),
        is_prefilling=torch.zeros(3, dtype=torch.bool),
        # 20 is clear for both steps; 54 reaches the boundary next step; 58 reaches it within this step's margin.
        seq_lens_cpu_upper_bound=torch.tensor([20, 54, 58], dtype=torch.int32),
    )
    metadata = SimpleNamespace(num_spec_decodes=3)

    eager = builder._eager_boundary_mask(m, metadata, torch.tensor([3, 3, 3]))
    assert eager.tolist() == [0, 1, 1]
