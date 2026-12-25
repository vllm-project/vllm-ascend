from contextlib import AbstractContextManager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import set_dummy_context
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.utils import get_uniform_decode_token_count

from vllm_ascend.ascend_forward_context import BF16_LINEAR_CHUNK_ROWS
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


@pytest.fixture
def buffers():
    return AscendInputBuffers(16, 64, torch.device("cpu"))


@pytest.fixture
def runner(buffers):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._uses_flashmla = False
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None)
    runner.input_buffers = buffers
    runner.debugger = None
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.PIECEWISE)
    runner.decode_query_len = 2
    runner.pcp_manager = None
    runner.ubatch_runner = None
    runner.model_config = SimpleNamespace(is_hybrid=False)
    runner.adaptive_verification = None
    runner.max_num_reqs = 16
    runner.max_num_tokens = 64
    runner.speculator = None
    runner.eplb = Mock()
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    return runner


def _make_graph_manager(buffers, mode, uniform, capture_size):
    manager = ModelAclGraphManager.__new__(ModelAclGraphManager)
    manager.vllm_config = SimpleNamespace(
        speculative_config=None, cache_config=SimpleNamespace(use_kda_recoverssm=False)
    )
    manager.compilation_config = SimpleNamespace(cudagraph_capture_sizes=[capture_size], max_cudagraph_capture_size=64)
    manager.cudagraph_mode = mode
    manager.decode_query_len = uniform
    manager.max_num_reqs = len(buffers.seq_lens_cpu)
    manager.varlen_decode = False
    manager.ubatch_runner = None
    manager.lora_capture_cases = [0]
    manager._capture_descs = {}
    manager._candidates = {}
    manager._lora_dispatch_map = {}
    manager._graphs_captured = True
    manager._init_candidates()
    return manager


def _ling_manager(buffers):
    manager = _make_graph_manager(buffers, CUDAGraphMode.FULL_DECODE_ONLY, 6, 6)
    manager._capture_descs.clear()
    manager._candidates.clear()
    manager.compilation_config.cudagraph_capture_sizes = list(range(6, 97, 6))
    manager.compilation_config.max_cudagraph_capture_size = 96
    manager._init_candidates()
    manager._ling_dspark_graph = True
    manager._ling_dual_graph = True
    manager._init_ling_graphs()
    manager.graphs = dict.fromkeys(manager._capture_descs[CUDAGraphMode.FULL])
    return manager


@pytest.mark.parametrize("width", [1, 6])
def test_ling_dspark_graph_dispatch(buffers, width):
    manager = _ling_manager(buffers)
    assert len(manager.graphs) == 32
    computed = np.arange(16, dtype=np.int32) + 100
    # The unscheduled slot must not drive dispatch, even at the context limit.
    computed[0] = 1_048_576
    computed[15] = 984_708
    manager.model_runner = SimpleNamespace(req_states=SimpleNamespace(num_computed_tokens_np=computed))
    for batch in range(1, 17):
        if batch == 16:
            computed[0] -= width
        state = SimpleNamespace(
            idx_mapping_np=np.arange(15, 15 - batch, -1),
            num_scheduled_tokens=np.full(batch, width, dtype=np.int32),
            decode_graph_eligible=True,
        )
        manager.set_ling_batch(state)
        assert manager._ling_required_len == (984_708 + width if batch < 16 else 1_048_576)
        desc = manager.dispatch(batch, width * batch, width, 0)
        assert desc.cg_mode == CUDAGraphMode.FULL and desc in manager.graphs
        assert desc.num_reqs == batch and desc.uniform_token_count == width
        assert desc.indexer_max_seq_len == 1_048_576
    computed[0] += 1
    manager.set_ling_batch(state)
    assert manager.dispatch(16, width * 16, width, 0).cg_mode == CUDAGraphMode.NONE
    manager.set_ling_batch(None)
    assert manager._ling_required_len is None


def test_ling_missing_capture_and_mixed_step_are_rejected(buffers, runner):
    manager = _ling_manager(buffers)
    manager.graphs.clear()
    assert manager.dispatch(1, 6, 6, 0).cg_mode == CUDAGraphMode.NONE
    runner.cudagraph_manager = manager
    runner._finegrained_tp_requires_graph = False
    mixed = manager.dispatch(2, 7, None, 0)
    state = SimpleNamespace(decode_graph_eligible=True, num_scheduled_tokens=[1, 6])
    with pytest.raises(RuntimeError, match="missing FULL graph"):
        runner._prepare_inputs_impl(None, state, mixed)


def test_ling_capture_scopes_width_and_restores_plan(buffers):
    manager = _make_graph_manager(buffers, CUDAGraphMode.FULL_DECODE_ONLY, 6, 6)
    manager._init_ling_graphs()
    manager._max_full_descs_to_capture = None
    plan = manager._capture_descs
    builder = SimpleNamespace(dspark_capture_max_seq_len=40_960)
    groups = [[SimpleNamespace(metadata_builders=[builder, object()])]]
    seen = []

    def capture():
        (desc,) = manager._capture_descs[CUDAGraphMode.FULL]
        assert builder.dspark_capture_max_seq_len == desc.indexer_max_seq_len
        seen.append(desc.indexer_max_seq_len)

    manager._capture_ling_graphs(capture, groups)
    assert seen == [1_048_576]
    assert manager._capture_descs is plan
    manager._max_full_descs_to_capture = 1
    manager._capture_ling_graphs(capture, groups)
    assert seen == [1_048_576, 1_048_576]
    with pytest.raises(RuntimeError, match="capture failed"):
        manager._capture_ling_graphs(Mock(side_effect=RuntimeError("capture failed")), groups)
    assert manager._capture_descs is plan
    assert builder.dspark_capture_max_seq_len == 40_960


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("limit", [None, 0, 1, 12, 13])
def test_ling_linear_chunking_preserves_capture_order_and_profile_limit(buffers, enabled, limit):
    manager = _ling_manager(buffers)
    manager._ling_linear_chunking = enabled
    manager._max_full_descs_to_capture = limit
    plan = manager._capture_descs
    builder = SimpleNamespace(dspark_capture_max_seq_len=None)
    seen = []

    def capture():
        for desc in manager._capture_descs[CUDAGraphMode.FULL]:
            assert builder.dspark_capture_max_seq_len == desc.indexer_max_seq_len
            chunked = enabled and desc.uniform_token_count == 6 and desc.num_reqs > 4
            assert BF16_LINEAR_CHUNK_ROWS.get() == (24 if chunked else 0)
            seen.append(desc)

    manager._capture_ling_graphs(capture, [[SimpleNamespace(metadata_builders=[builder])]])
    assert seen == plan[CUDAGraphMode.FULL][:limit]
    assert manager._capture_descs is plan
    assert builder.dspark_capture_max_seq_len is None
    assert BF16_LINEAR_CHUNK_ROWS.get() == 0


def test_ling_linear_chunking_restores_outer_context_on_capture_error(buffers):
    manager = _ling_manager(buffers)
    manager._ling_linear_chunking = True
    manager._max_full_descs_to_capture = None
    plan = manager._capture_descs
    builder = SimpleNamespace(dspark_capture_max_seq_len=None)

    def fail_capture():
        assert BF16_LINEAR_CHUNK_ROWS.get() == 24
        raise RuntimeError("capture failed")

    token = BF16_LINEAR_CHUNK_ROWS.set(8)
    try:
        with pytest.raises(RuntimeError, match="capture failed"):
            manager._capture_ling_graphs(fail_capture, [[SimpleNamespace(metadata_builders=[builder])]])
        assert BF16_LINEAR_CHUNK_ROWS.get() == 8
    finally:
        BF16_LINEAR_CHUNK_ROWS.reset(token)
    assert manager._capture_descs is plan
    assert builder.dspark_capture_max_seq_len is None


@pytest.mark.parametrize("num_reqs,valid_tokens,padded_tokens", [(1, 2, 16), (3, 6, 8), (3, 7, 16), (2, 4, 4)])
def test_piecewise_dummy_keeps_queries_and_pads_only_inputs(buffers, num_reqs, valid_tokens, padded_tokens):
    buffers.input_ids.fill_(99)
    buffers.positions.fill_(99)
    buffers.is_padding.fill_(False)
    with (
        patch.object(buffers, "dummy_num_tokens", valid_tokens),
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin") as update_rotary,
    ):
        batch = AscendInputBatch.make_dummy(num_reqs, padded_tokens, buffers)

    assert batch.num_tokens == valid_tokens
    assert batch.num_tokens_after_padding == padded_tokens
    assert batch.num_reqs == batch.num_reqs_after_padding == num_reqs
    assert batch.query_start_loc_np[-1] == valid_tokens
    np.testing.assert_array_equal(np.diff(batch.query_start_loc_np), batch.num_scheduled_tokens)
    np.testing.assert_array_equal(batch.seq_lens_np, batch.num_scheduled_tokens)
    np.testing.assert_array_equal(batch.seq_lens.numpy(), batch.num_scheduled_tokens)
    np.testing.assert_array_equal(batch.seq_lens_cpu_upper_bound.numpy(), batch.num_scheduled_tokens)
    torch.testing.assert_close(batch.query_start_loc, torch.from_numpy(batch.query_start_loc_np))
    torch.testing.assert_close(batch.logits_indices, batch.query_start_loc[1:] - 1)
    for name in ("input_ids", "positions", "is_padding"):
        assert len(getattr(batch, name)) == padded_tokens
        assert getattr(batch, name).data_ptr() == getattr(buffers, name).data_ptr()
    assert torch.count_nonzero(batch.input_ids) == torch.count_nonzero(batch.positions) == 0
    assert batch.is_padding.all()
    assert torch.all(buffers.input_ids[padded_tokens:] == 99)
    assert torch.all(buffers.positions[padded_tokens:] == 99)
    assert not buffers.is_padding[padded_tokens:].any()
    update_rotary.assert_called_once_with(batch.positions)
    assert buffers.dummy_num_tokens is None


def test_capture_without_dummy_scope_keeps_existing_layout(buffers):
    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        batch = AscendInputBatch.make_dummy(1, 16, buffers)
    assert batch.num_tokens == batch.num_tokens_after_padding == 16
    assert batch.num_scheduled_tokens.tolist() == [16]


def test_cpp_dummy_is_a_fresh_prefill_request(buffers):
    with (
        patch.object(buffers, "profile_cpp", True),
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
    ):
        batch = AscendInputBatch.make_dummy(1, 16, buffers)

    assert batch.is_dummy
    assert batch.is_cpp_profile
    assert batch.has_prefill
    assert batch.attn_state == AscendAttentionState.PrefillNoCache
    np.testing.assert_array_equal(batch.is_prefilling_np, [True])
    np.testing.assert_array_equal(batch.prefill_len_np, [16])
    np.testing.assert_array_equal(batch.num_computed_tokens_np, [0])
    np.testing.assert_array_equal(batch.num_computed_prefill_tokens_np, [0])
    assert not batch.is_padding.any()
    torch.testing.assert_close(batch.positions, torch.arange(16, dtype=batch.positions.dtype))


@pytest.mark.parametrize("is_hybrid", [False, True])
@pytest.mark.parametrize("draft_mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE])
@pytest.mark.parametrize("capture_size,uniform", [(16, 1), (16, 2), (16, 4), (32, 2), (32, 4)])
def test_mixed_dp_dummy_keeps_graphs_and_reuses_sync(buffers, runner, draft_mode, uniform, capture_size, is_hybrid):
    runner.model_config.is_hybrid = is_hybrid
    runner.decode_query_len = uniform
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"dummy": uniform}, total_num_scheduled_tokens=uniform)
    _, original_uniform = runner.gather_batch_req_state(scheduler_output, dummy_run=True)
    target = _make_graph_manager(buffers, CUDAGraphMode.PIECEWISE, uniform, capture_size)
    draft = _make_graph_manager(buffers, draft_mode, uniform, capture_size)

    cpu_group = object()

    def other_rank_votes(votes, group):
        # v0.32.0 passes ``group=cpu_group``; main's ``cpu_all_reduce_`` does not.
        assert group is None or group is cpu_group
        # The other ranks decode real requests with the same query width.
        votes[0, 1:] = torch.tensor([2 * uniform, 3 * uniform, uniform])
        votes[1, 1:] = CUDAGraphMode.PIECEWISE.value
        votes[2, 1:] = uniform
        votes[3, 1:] = uniform
        votes[5, 1:] = torch.tensor([2, 3, 1])

    def execute_dummy(num_tokens, **kwargs):
        desc, sync = dispatch_cg_and_sync_dp(target, 1, uniform, original_uniform, 4, 0, max_query_len=uniform)
        assert sync is not None
        assert sync.uniform_token_count == uniform
        assert not sync.eager
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
        assert desc.num_tokens == capture_size
        batch = AscendInputBatch.make_dummy(1, desc.num_tokens, buffers, desc.max_query_len)
        actual_uniform = get_uniform_decode_token_count(
            batch.num_reqs, batch.num_tokens, int(batch.num_scheduled_tokens.max()), batch.decode_graph_eligible
        )
        dp_sync_kwarg = "dp_sync_state"
        draft_desc, reused_sync = dispatch_cg_and_sync_dp(
            draft, batch.num_reqs, batch.num_tokens_after_padding, actual_uniform, 4, 0, **{dp_sync_kwarg: sync}
        )
        assert actual_uniform == uniform
        assert draft_desc.cg_mode == draft_mode.decode_mode()
        assert draft_desc.num_tokens == capture_size
        assert reused_sync is sync
        return None, None

    extra_collective_patch: AbstractContextManager[Any]
    if vllm_version_is("0.32.0"):
        # v0.32.0 collects through ``dist.all_reduce(votes, group=cpu_group)``.
        dp_group = SimpleNamespace(cpu_group=cpu_group)
        collective = Mock(side_effect=other_rank_votes)
        extra_collective_patch = patch("vllm.v1.worker.gpu.dp_utils.dist.all_reduce", collective)
    else:
        # vLLM main collects through ``get_dp_group().cpu_all_reduce_(votes)``.
        collective = Mock(side_effect=lambda votes: other_rank_votes(votes, None))
        dp_group = SimpleNamespace(cpu_all_reduce_=collective)
        extra_collective_patch = nullcontext()

    with (
        patch.object(GPUModelRunner, "_dummy_run", side_effect=execute_dummy),
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=False),
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        patch("vllm.v1.worker.gpu.dp_utils.get_dp_group", return_value=dp_group),
        extra_collective_patch,
    ):
        runner._dummy_run(uniform, uniform_decode=True)
    assert collective.call_count == 1
    assert buffers.dummy_num_tokens is None


@pytest.mark.parametrize(
    "kwargs,mode,pcp,is_hybrid,expected",
    [
        ({}, CUDAGraphMode.PIECEWISE, None, False, 1),
        ({"uniform_decode": True}, CUDAGraphMode.PIECEWISE, None, False, 2),
        ({"context_len": 1}, CUDAGraphMode.PIECEWISE, None, False, 1),
        ({"is_profile": True}, CUDAGraphMode.PIECEWISE, None, False, 1),
        ({}, CUDAGraphMode.PIECEWISE, object(), False, None),
        ({}, CUDAGraphMode.PIECEWISE, None, True, 1),
        ({}, CUDAGraphMode.FULL_AND_PIECEWISE, None, False, None),
        ({}, CUDAGraphMode.NONE, None, False, None),
    ],
)
def test_dummy_scope_restores_state_on_exception(buffers, runner, kwargs, mode, pcp, is_hybrid, expected):
    runner.compilation_config.cudagraph_mode = mode
    runner.pcp_manager = pcp
    runner.model_config.is_hybrid = is_hybrid
    buffers.dummy_num_tokens = 7

    def execute_dummy(*args, **kwargs):
        assert buffers.dummy_num_tokens == expected
        raise RuntimeError("test")

    with (
        patch.object(GPUModelRunner, "_dummy_run", side_effect=execute_dummy),
        pytest.raises(RuntimeError, match="test"),
    ):
        runner._dummy_run(1, **kwargs)
    assert buffers.dummy_num_tokens == 7


def test_cpp_dummy_scopes_prefill_marker_and_skips_drafter(buffers, runner):
    speculator = SimpleNamespace(num_query_per_req=8)
    runner.speculator = speculator
    original_max_num_reqs = runner.max_num_reqs

    def execute_dummy(*args, **kwargs):
        assert buffers.profile_cpp
        assert runner.speculator is None
        assert runner.max_num_reqs == 1
        raise RuntimeError("test")

    with (
        patch.object(GPUModelRunner, "_dummy_run", side_effect=execute_dummy),
        pytest.raises(RuntimeError, match="test"),
    ):
        runner._dummy_run(16, profile_cpp=True)

    assert not buffers.profile_cpp
    assert runner.speculator is speculator
    assert runner.max_num_reqs == original_max_num_reqs


def test_disabled_cpp_dummy_context_is_noop(runner):
    class RejectCppStateAccess:
        def __getattr__(self, name):
            raise AssertionError(f"unexpected input buffer access: {name}")

    speculator = object()
    original_max_num_reqs = runner.max_num_reqs
    runner.input_buffers = RejectCppStateAccess()
    runner.speculator = speculator

    with runner._cpp_profile_dummy(False):
        assert runner.speculator is speculator
        assert runner.max_num_reqs == original_max_num_reqs

    assert runner.speculator is speculator
    assert runner.max_num_reqs == original_max_num_reqs


@pytest.mark.parametrize("inner_mode,expected", [(CUDAGraphMode.PIECEWISE, 6), (CUDAGraphMode.NONE, None)])
def test_nested_dummy_runs_restore_outer_query_tokens(buffers, runner, inner_mode, expected):
    buffers.dummy_num_tokens = 7

    def execute_dummy(num_tokens, **kwargs):
        if num_tokens == 2:
            assert buffers.dummy_num_tokens == 2
            with (
                patch.object(runner.compilation_config, "cudagraph_mode", inner_mode),
                pytest.raises(RuntimeError, match="inner dummy"),
            ):
                runner._dummy_run(6)
            assert buffers.dummy_num_tokens == 2
            return None, None
        assert buffers.dummy_num_tokens == expected
        raise RuntimeError("inner dummy")

    with patch.object(GPUModelRunner, "_dummy_run", side_effect=execute_dummy):
        runner._dummy_run(2)
    assert buffers.dummy_num_tokens == 7


@pytest.mark.parametrize("num_tokens,uniform_decode", [(1, False), (1, True), (6, True), (16, False)])
def test_profile_dummy_keeps_eager_layout(buffers, runner, num_tokens, uniform_decode):
    target = _make_graph_manager(buffers, CUDAGraphMode.PIECEWISE, runner.decode_query_len, 16)

    def execute_dummy(num_tokens, **kwargs):
        assert kwargs["is_profile"]
        query_tokens = max(num_tokens, runner.decode_query_len) if uniform_decode else num_tokens
        num_reqs = query_tokens // runner.decode_query_len if uniform_decode else min(query_tokens, runner.max_num_reqs)
        desc, sync = dispatch_cg_and_sync_dp(
            target,
            num_reqs,
            query_tokens,
            runner.decode_query_len if uniform_decode else None,
            1,
            0,
            need_eager=kwargs["is_profile"],
        )
        assert desc.cg_mode == CUDAGraphMode.NONE
        assert sync is None
        batch = AscendInputBatch.make_dummy(num_reqs, desc.num_tokens, buffers)
        assert batch.num_tokens == batch.num_tokens_after_padding == query_tokens
        assert len(batch.input_ids) == len(batch.positions) == query_tokens
        assert batch.query_start_loc_np[-1] == query_tokens
        np.testing.assert_array_equal(batch.seq_lens_np, batch.num_scheduled_tokens)
        return None, None

    with (
        patch.object(GPUModelRunner, "_dummy_run", side_effect=execute_dummy),
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
    ):
        runner._dummy_run(num_tokens, uniform_decode=uniform_decode, is_profile=True)
    assert buffers.dummy_num_tokens is None


@pytest.mark.parametrize("num_tokens,expected_mode", [(16, CUDAGraphMode.PIECEWISE), (32, CUDAGraphMode.NONE)])
def test_context_dummy_keeps_capture_and_tail_layouts(buffers, runner, num_tokens, expected_mode):
    target = _make_graph_manager(buffers, CUDAGraphMode.PIECEWISE, runner.decode_query_len, 16)
    context_len = 8

    def execute_dummy(num_tokens, **kwargs):
        assert buffers.dummy_num_tokens == num_tokens
        num_reqs = min(num_tokens, runner.max_num_reqs)
        desc, _ = dispatch_cg_and_sync_dp(target, num_reqs, num_tokens, None, 1, 0)
        assert desc.cg_mode == expected_mode
        batch = AscendInputBatch.make_dummy(num_reqs, desc.num_tokens, buffers, desc.max_query_len)
        assert batch.num_tokens == batch.num_tokens_after_padding == num_tokens
        blocks = SimpleNamespace(
            input_block_tables=[torch.zeros((num_reqs, 8), dtype=torch.int32)],
            # Upstream reads block_sizes; Ascend also tracks kernel block sizes.
            block_sizes=[16],
            kernel_block_sizes=[16],
            blocks_per_kv_block=[1],
        )
        set_dummy_context(batch, blocks, kwargs["context_len"], 64, 128)
        expected_positions = context_len + np.tile(np.arange(num_tokens // num_reqs), num_reqs)
        np.testing.assert_array_equal(batch.positions.numpy(), expected_positions)
        np.testing.assert_array_equal(batch.seq_lens.numpy(), batch.num_scheduled_tokens + context_len)
        return None, None

    with (
        patch.object(GPUModelRunner, "_dummy_run", side_effect=execute_dummy),
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
    ):
        runner._dummy_run(num_tokens, context_len=context_len)
    assert buffers.dummy_num_tokens is None


def test_dummy_slot_mapping_uses_padded_persistent_buffer(buffers, runner):
    slots = torch.full((1, 32), 99, dtype=torch.int64)

    def get_slots(num_tokens):
        slots.fill_(-1)
        return slots[:, :num_tokens]

    runner.block_tables = SimpleNamespace(
        slot_mappings=slots,
        get_dummy_block_tables=Mock(return_value=()),
        get_dummy_slot_mappings=Mock(side_effect=get_slots),
    )
    batch = SimpleNamespace(num_reqs=1, num_tokens=2, num_tokens_after_padding=16)
    block_tables, actual_slots = runner.prepare_dummy_attn(batch)
    assert block_tables == ()
    assert actual_slots.shape == (1, 16)
    assert actual_slots.data_ptr() == slots.data_ptr()
    assert torch.all(actual_slots == -1)
    runner.block_tables.get_dummy_slot_mappings.assert_called_once_with(2)


@pytest.mark.parametrize("state_type", [AscendModelState, AscendMambaHybridModelState])
@pytest.mark.parametrize(
    "mode,is_dummy,expected_input_tokens",
    [(CUDAGraphMode.PIECEWISE, True, 16), (CUDAGraphMode.PIECEWISE, False, 2), (CUDAGraphMode.NONE, True, 2)],
)
def test_attention_keeps_actual_queries_and_padded_dummy_inputs(
    buffers, mode, is_dummy, expected_input_tokens, state_type
):
    with patch.object(buffers, "dummy_num_tokens", 2), patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        batch = AscendInputBatch.make_dummy(1, 16, buffers)
    batch.is_dummy = is_dummy
    state = state_type.__new__(state_type)
    state.decoder_replay = None
    state.recoverssm = None
    state.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1), num_speculative_tokens=0
    )
    # Since vLLM 0.31 (#58149), max_model_len is exposed as a read-only property backed by
    # model_config.
    state.model_config = SimpleNamespace(max_model_len=128)
    state.pcp_manager = None
    state.kvpp_runtime = None
    state.kvpp_is_dummy_run = False
    state.device_metadata = None
    with patch(f"{state_type.__module__}.build_attn_metadata", return_value={}) as build:
        assert state.prepare_attn(batch, mode, (), torch.full((1, 16), -1), [], None) == {}
    kwargs = build.call_args.kwargs
    assert kwargs["num_input_tokens"] == expected_input_tokens
    assert kwargs.get("num_actual_tokens", kwargs["num_tokens"]) == 2
    assert kwargs["max_query_len"] == 2
    assert kwargs["query_start_loc_cpu"].tolist() == [0, 2]
    assert kwargs["seq_lens_np"].tolist() == [2]
