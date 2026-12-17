from contextlib import AbstractContextManager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.lora.layers import LoRAMappingType
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import set_dummy_context
from vllm.v1.worker.gpu.lora_utils import get_num_active_loras_for_dispatch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.utils import get_uniform_decode_token_count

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
    runner._target_uses_flashmla = False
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


def _make_graph_manager(buffers, mode, uniform, capture_size, max_loras=0):
    manager = ModelAclGraphManager.__new__(ModelAclGraphManager)
    manager.model_runner = SimpleNamespace(model=None)
    manager.vllm_config = SimpleNamespace(
        speculative_config=None,
        cache_config=SimpleNamespace(use_kda_recoverssm=False),
        uniform_decode_query_len=uniform,
    )
    manager.compilation_config = SimpleNamespace(
        cudagraph_capture_sizes=[capture_size],
        max_cudagraph_capture_size=64,
        prefill_cudagraph_capture_token_sizes=[capture_size],
        decode_cudagraph_capture_request_sizes=[(capture_size + uniform - 1) // uniform],
        max_decode_cudagraph_capture_tokens=None,
    )
    manager.decode_request_sizes = None
    manager.cudagraph_mode = mode
    manager.decode_query_len = uniform
    manager.max_num_reqs = len(buffers.seq_lens_cpu)
    manager.decode_max_reqs = {uniform: manager.max_num_reqs}
    manager._decode_descs = {}
    manager.varlen_decode = False
    manager.ubatch_runner = None
    manager.lora_capture_cases = [0, max_loras + 1] if max_loras else [0]
    manager._capture_descs = {}
    manager._candidates = {}
    manager._lora_dispatch_map, manager._max_lora_case = manager._build_lora_dispatch_map()
    manager._graphs_captured = True
    manager._init_candidates()
    return manager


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
        # cpu_all_reduce_ already binds the CPU group.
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


@pytest.mark.parametrize("expert", [False, True])
def test_routed_lora_detected_after_wrapping(runner, expert):
    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity())
    if expert:
        model[1]._ascend_moe_lora_context = object()
    with patch.object(GPUModelRunner, "load_lora_model", return_value=model):
        assert runner.load_lora_model(torch.nn.Identity(), Mock(), torch.device("cpu")) is model
    assert runner.has_routed_expert_lora is expert


def test_failed_lora_reload_invalidates_idle_optimization(runner):
    runner.has_routed_expert_lora = False
    with (
        patch.object(GPUModelRunner, "load_lora_model", side_effect=RuntimeError("reload failed")),
        pytest.raises(RuntimeError, match="reload failed"),
    ):
        runner.load_lora_model(torch.nn.Identity(), Mock(), torch.device("cpu"))
    assert runner.has_routed_expert_lora is None


@pytest.mark.parametrize("skip_attn,context_len,lru", [(True, 0, True), (False, 8, True), (False, 0, False)])
def test_idle_lora_exclusions(runner, skip_attn, context_len, lru):
    runner.lora_config = SimpleNamespace(max_loras=1)
    runner.has_routed_expert_lora = False
    runner.lora_manager = Mock(spec=LRUCacheWorkerLoRAManager) if lru else Mock()
    with (
        patch("vllm_ascend.worker.v2.model_runner.vllm_version_is", return_value=True),
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=False),
    ):
        assert not runner._can_skip_warmup_loras(
            is_idle_dp=True, is_profile=False, skip_attn=skip_attn, context_len=context_len
        )


@pytest.mark.parametrize(
    "idle,profile,expert,release,enabled,lmhead,expected",
    [
        (True, False, False, True, True, False, True),
        (False, False, False, True, True, False, False),
        (True, True, False, True, True, False, False),
        (True, False, True, True, True, False, False),
        (True, False, None, True, True, False, False),
        (True, False, False, False, True, False, False),
        (True, False, False, True, False, False, False),
        (True, False, False, True, True, True, False),
    ],
)
def test_idle_lora_scope(runner, idle, profile, expert, release, enabled, lmhead, expected):
    runner.has_routed_expert_lora = expert
    runner.lora_config = SimpleNamespace(max_loras=4) if enabled else None
    runner.lora_manager = Mock(spec=LRUCacheWorkerLoRAManager)
    runner.eplb.idle_dummy_recording.return_value = nullcontext()

    def execute(*args, **kwargs):
        assert "is_idle_dp" not in kwargs
        assert (runner._idle_lora_shape is not None) is expected
        with runner.maybe_dummy_run_with_lora(runner.lora_config, np.array([1]), None, num_active_loras=4):
            if expected:
                mapping = runner.lora_manager.set_active_adapters.call_args.args
                assert mapping[0] == set() and mapping[1].index_mapping == (0,)
                assert runner._idle_lora_shape == (1, 1)
            with runner._idle_lora_scope(False):
                assert runner._idle_lora_shape is None
            assert (runner._idle_lora_shape is not None) is expected
            raise RuntimeError("test forward failed")

    with (
        patch.object(GPUModelRunner, "_dummy_run", side_effect=execute),
        patch.object(GPUModelRunner, "maybe_dummy_run_with_lora", return_value=nullcontext()) as parent,
        patch("vllm_ascend.worker.v2.model_runner.vllm_version_is", return_value=release),
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=lmhead),
        pytest.raises(RuntimeError, match="test forward failed"),
    ):
        runner._dummy_run(1, uniform_decode=True, is_profile=profile, is_idle_dp=idle, keep_eplb_recording=idle)
    assert runner._idle_lora_shape is None
    assert parent.call_count == int(not expected)
    if not expected:
        assert parent.call_args.args[4] == 4
    runner.lora_manager.add_dummy_lora.assert_not_called()
    runner.lora_manager.remove_all_adapters.assert_not_called()


def test_idle_lora_mapping_covers_padding_and_shrinks(runner):
    runner.lora_config = SimpleNamespace(max_loras=1)
    runner.lora_manager = LRUCacheWorkerLoRAManager.__new__(LRUCacheWorkerLoRAManager)
    manager = Mock(adapter_slots=1, lora_slots=1)
    runner.lora_manager._adapter_manager = manager
    runner.block_tables = SimpleNamespace(
        slot_mappings=torch.zeros(1, 8), get_dummy_block_tables=Mock(return_value=()), get_dummy_slot_mappings=Mock()
    )
    for size in (1, 4, 1):
        batch = SimpleNamespace(num_reqs=1, num_reqs_after_padding=1, num_tokens=1, num_tokens_after_padding=size)
        with runner._idle_lora_scope(True), runner.maybe_dummy_run_with_lora(runner.lora_config, np.array([1]), None):
            runner.prepare_dummy_attn(batch)
            mapping = manager.set_adapter_mapping.call_args.args[0]
            assert mapping.index_mapping == (0,) * size
            assert mapping.prompt_mapping == (0,)
        assert runner._idle_lora_shape is None
    assert manager.set_adapter_mapping.call_count == 4
    manager.remove_all_adapters.assert_not_called()
    manager.activate_adapter.assert_not_called()


@pytest.mark.parametrize("max_loras", [1, 4])
@pytest.mark.parametrize(
    "mode,capture_size,padded_reqs",
    [(CUDAGraphMode.PIECEWISE, 4, 1), (CUDAGraphMode.FULL_DECODE_ONLY, 6, 2)],
)
def test_speculative_idle_lora_mapping(buffers, runner, max_loras, mode, capture_size, padded_reqs):
    # Two draft tokens and one target token still form one idle request.
    runner.decode_query_len = 3
    runner.speculator = Mock(num_query_per_req=3)
    runner.speculative_config = SimpleNamespace(max_num_new_slots_for_drafting=2)
    runner.is_first_pp_rank, runner.is_last_pp_rank = True, False
    runner.kv_connector = Mock()
    runner.eplb.suppress.return_value = nullcontext()
    runner.compilation_config.cudagraph_mode = mode
    runner.lora_config = SimpleNamespace(max_loras=max_loras)
    runner.has_routed_expert_lora = False
    runner.lora_manager = Mock(spec=LRUCacheWorkerLoRAManager)
    runner.block_tables = Mock(slot_mappings=torch.zeros(1, capture_size, dtype=torch.int64))
    graphs = _make_graph_manager(buffers, mode, runner.decode_query_len, capture_size, max_loras)

    def execute(scheduler_output, **kwargs):
        assert list(scheduler_output.num_scheduled_tokens.values()) == [3]
        mapping = runner.lora_manager.set_active_adapters.call_args.args[1]
        assert mapping.prompt_mapping == (0,)
        assert mapping.index_mapping == (0,) * 3
        # The graph key is independent of the adapter IDs in the live mapping.
        bucket = get_num_active_loras_for_dispatch(runner.lora_config, Mock(), [], dummy_run=True)
        desc = graphs.dispatch(1, 3, uniform_token_count=3, num_active_loras=bucket)
        assert desc.num_active_loras == max_loras + 1
        assert desc.cg_mode == mode.decode_mode()
        batch = AscendInputBatch.make_dummy(desc.num_reqs or 1, desc.num_tokens, buffers, desc.max_query_len)
        runner.prepare_dummy_attn(batch)
        mapping = runner.lora_manager.set_active_adapters.call_args.args[1]
        assert mapping.prompt_mapping == (0,) * padded_reqs
        assert mapping.index_mapping == (0,) * capture_size

    # Exercise the upstream dummy scheduler and LoRA mixin, stopping before sampling.
    with (
        patch.object(runner, "execute_model", side_effect=execute) as forward,
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        patch("vllm_ascend.worker.v2.model_runner.vllm_version_is", return_value=True),
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=False),
    ):
        runner._dummy_run(runner.decode_query_len, uniform_decode=True, is_idle_dp=True)
    forward.assert_called_once()
    runner.lora_manager.add_dummy_lora.assert_not_called()
    runner.lora_manager.remove_all_adapters.assert_not_called()
    assert runner._idle_lora_shape is None


@pytest.mark.parametrize(
    "mapping_type,sampled",
    [(LoRAMappingType.LANGUAGE, np.array([3])), (LoRAMappingType.TOWER, None)],
)
def test_idle_lora_fallback_preserves_parent_mapping(runner, mapping_type, sampled):
    runner.lora_manager = Mock(spec=LRUCacheWorkerLoRAManager)
    runner.block_tables = Mock(slot_mappings=torch.zeros(1, 8, dtype=torch.int64))
    batch = SimpleNamespace(num_reqs=1, num_reqs_after_padding=2, num_tokens=3, num_tokens_after_padding=6)
    config = SimpleNamespace(max_loras=4)
    scheduled = np.array([3])
    with (
        runner._idle_lora_scope(True),
        patch.object(GPUModelRunner, "maybe_dummy_run_with_lora", return_value=nullcontext()) as parent,
        patch.object(runner, "_set_active_loras") as set_mapping,
    ):
        with runner.maybe_dummy_run_with_lora(config, scheduled, sampled, False, 4, mapping_type):
            runner.prepare_dummy_attn(batch)
        parent.assert_called_once_with(config, scheduled, sampled, False, 4, mapping_type)
        set_mapping.assert_not_called()
        assert runner._idle_lora_shape == (0, 0)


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
    # The bare instance bypasses __init__, so mirror the upstream default that
    # prepare_attn now consults for the aligned mamba cache path.
    state._align_mode = False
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
