from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import set_dummy_context
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.utils import get_uniform_decode_token_count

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
    runner.kv_block_zeroer = None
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


def _make_graph_manager(buffers, mode, uniform, capture_size):
    manager = ModelAclGraphManager.__new__(ModelAclGraphManager)
    manager.model_runner = SimpleNamespace(model=None)
    manager.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=buffers.input_ids.numel()),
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
    manager.lora_capture_cases = [0]
    manager._capture_descs = {}
    manager._candidates = {}
    manager._lora_dispatch_map = {}
    manager._graphs_captured = True
    manager._init_candidates()
    return manager


@pytest.mark.parametrize("num_reqs,valid_tokens,padded_tokens", [(1, 2, 16), (3, 6, 8), (3, 7, 16), (2, 4, 4)])
def test_piecewise_dummy_keeps_queries_and_pads_only_inputs(buffers, num_reqs, valid_tokens, padded_tokens):
    buffers.input_ids.fill_(99)
    buffers.positions.fill_(99)
    buffers.is_padding.fill_(False)
    with (
        patch.object(buffers, "dummy_batch_shape", (num_reqs, valid_tokens)),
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
    assert buffers.dummy_batch_shape is None


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="PCP profile prefills were added in vLLM #73357")
def test_partitioned_profile_dummy_is_a_fresh_prefill(buffers):
    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        batch = AscendInputBatch.make_dummy(2, 8, buffers, is_padding=False, is_prefill=True)
    assert batch.has_prefill and not batch.decode_graph_eligible
    assert batch.is_prefilling_np.all()
    np.testing.assert_array_equal(batch.prefill_len_np, batch.num_scheduled_tokens)
    assert not batch.num_computed_tokens_np.any()


def test_capture_without_dummy_scope_keeps_existing_layout(buffers):
    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        batch = AscendInputBatch.make_dummy(1, 16, buffers)
    assert batch.num_tokens == batch.num_tokens_after_padding == 16
    assert batch.num_scheduled_tokens.tolist() == [16]


def test_dummy_batch_uses_upstream_active_rows_and_preserves_padding(buffers):
    uniform_kwargs = {} if vllm_version_is("0.35.0") else {"uniform_token_count": 2}
    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        batch = AscendInputBatch.make_dummy(4, 7, buffers, **uniform_kwargs)

    assert (batch.num_reqs, batch.num_tokens) == ((4, 7) if vllm_version_is("0.35.0") else (3, 6))
    assert (batch.num_reqs_after_padding, batch.num_tokens_after_padding) == (4, 7)
    expected_seq_lens = [1, 2, 2, 2] if vllm_version_is("0.35.0") else [2, 2, 2, 0]
    np.testing.assert_array_equal(batch.seq_lens_np, expected_seq_lens)
    np.testing.assert_array_equal(batch.seq_lens.numpy(), expected_seq_lens)
    np.testing.assert_array_equal(batch.num_scheduled_tokens, expected_seq_lens[: batch.num_reqs])


@pytest.mark.parametrize("is_hybrid", [False, True])
@pytest.mark.parametrize("draft_mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE])
@pytest.mark.parametrize("capture_size,uniform", [(16, 1), (16, 2), (16, 4), (32, 2), (32, 4)])
def test_mixed_dp_dummy_keeps_graphs_and_reuses_sync(buffers, runner, draft_mode, uniform, capture_size, is_hybrid):
    runner.model_config.is_hybrid = is_hybrid
    runner.decode_query_len = uniform
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"dummy": uniform}, total_num_scheduled_tokens=uniform)
    runner.max_model_len = capture_size // 2
    runner.cudagraph_manager = _make_graph_manager(buffers, CUDAGraphMode.PIECEWISE, uniform, capture_size)
    runner.parallel_config = SimpleNamespace(data_parallel_size=4, data_parallel_rank=0, enable_fault_tolerance=False)
    runner.lora_config = None
    runner.is_encoder_decoder = False
    runner.kv_connector = Mock()
    runner.model_state = SimpleNamespace()
    scheduler_output.skip_drafts = False
    draft = _make_graph_manager(buffers, draft_mode, uniform, capture_size)
    make_dummy = AscendInputBatch.make_dummy

    def other_rank_votes(votes):
        votes[0, 1:] = torch.tensor([2 * uniform, 3 * uniform, uniform])
        votes[1, 1:] = CUDAGraphMode.PIECEWISE.value
        votes[2, 1:] = uniform
        votes[3, 1:] = uniform
        votes[5, 1:] = torch.tensor([2, 3, 1])

    sync_state = None

    def dispatch_target(*args, **kwargs):
        nonlocal sync_state
        desc, sync_state = dispatch_cg_and_sync_dp(*args, **kwargs)
        assert sync_state is not None
        assert sync_state.uniform_token_count == uniform
        assert not sync_state.eager
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
        assert desc.num_tokens == capture_size
        return desc, sync_state

    class StopBeforeForward(Exception):
        pass

    def check_dummy(num_reqs, num_tokens, input_buffers, **kwargs):
        # Both pins add a request row for the graph width before creating the logical batch.
        assert num_reqs == 2
        batch = make_dummy(num_reqs, num_tokens, input_buffers, **kwargs)
        assert batch.num_reqs == 1
        assert batch.num_scheduled_tokens.tolist() == [uniform]
        assert batch.num_tokens_after_padding == capture_size
        actual_uniform = get_uniform_decode_token_count(
            batch.num_reqs, batch.num_tokens, int(batch.num_scheduled_tokens.max()), batch.decode_graph_eligible
        )
        draft_desc, reused_sync = dispatch_cg_and_sync_dp(
            draft, batch.num_reqs, batch.num_tokens_after_padding, actual_uniform, 4, 0, dp_sync_state=sync_state
        )
        assert actual_uniform == uniform
        assert draft_desc.cg_mode == draft_mode.decode_mode()
        assert draft_desc.num_tokens == capture_size
        assert reused_sync is sync_state
        raise StopBeforeForward

    collective = Mock(side_effect=other_rank_votes)
    dp_group = SimpleNamespace(cpu_all_reduce_=collective)
    # Exercise the parent's request-row calculation without running the model.
    with (
        patch("vllm.v1.worker.gpu.model_runner.dispatch_cg_and_sync_dp", side_effect=dispatch_target),
        patch("vllm.v1.worker.gpu.model_runner.InputBatch", AscendInputBatch),
        patch.object(AscendInputBatch, "make_dummy", side_effect=check_dummy),
        patch("vllm_ascend.worker.v2.model_runner.has_kv_transfer_group", return_value=False),
        patch("vllm_ascend.worker.v2.model_runner.should_skip_allreduce_across_dp_group", return_value=False),
        patch("vllm_ascend.worker.v2.model_runner.d2h_retire"),
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        patch("vllm.v1.worker.gpu.dp_utils.get_dp_group", return_value=dp_group),
        pytest.raises(StopBeforeForward),
    ):
        runner.execute_model(scheduler_output, dummy_run=True)
    assert collective.call_count == 1
    assert buffers.dummy_batch_shape is None


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("nested_pcp", [False, True])
def test_piecewise_dummy_uses_upstream_draft_budget(buffers, runner, fail, nested_pcp):
    previous_shape = (2, 7)
    buffers.dummy_batch_shape = previous_shape
    runner.max_model_len = 64
    runner.speculator = SimpleNamespace(num_query_per_req=2)
    runner.speculative_config = SimpleNamespace(max_num_new_slots_for_drafting=1)
    runner.num_speculative_steps = 1
    runner.kv_connector = Mock()
    runner.kvpp = Mock()
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = False
    runner.lora_config = None
    runner.maybe_dummy_run_with_lora = Mock(return_value=nullcontext())
    runner.model_state = SimpleNamespace(is_runtime_idle_dp_run=False)
    recording = False

    @contextmanager
    def record_idle_work():
        nonlocal recording
        recording = True
        try:
            yield
        finally:
            recording = False

    runner.eplb.idle_dummy_recording.side_effect = record_idle_work
    runner.eplb.suppress.return_value = nullcontext()

    def execute_model(scheduler_output, **kwargs):
        assert scheduler_output.total_num_scheduled_tokens == 48
        assert runner.model_state.is_runtime_idle_dp_run and recording
        batch = AscendInputBatch.make_dummy(16, 48, buffers)
        assert batch.num_tokens == 48
        mode = CUDAGraphMode.PIECEWISE if nested_pcp else CUDAGraphMode.FULL
        with (
            patch.object(runner.compilation_config, "cudagraph_mode", mode),
            patch.object(runner, "pcp_manager", object() if nested_pcp else None),
            patch.object(GPUModelRunner, "execute_model", side_effect=execute_nested_dummy),
            pytest.raises(ValueError, match="nested dummy"),
        ):
            runner.execute_model(scheduler_output, dummy_run=True)
        assert buffers.dummy_batch_shape == (16, 48)
        if fail:
            raise RuntimeError("dummy forward failed")

    def execute_nested_dummy(*args, **kwargs):
        assert buffers.dummy_batch_shape is None
        raise ValueError("nested dummy")

    # Exercise upstream scheduling and Ascend's execute_model, stubbing the forward.
    with (
        patch.object(GPUModelRunner, "execute_model", side_effect=execute_model) as forward,
        patch("vllm_ascend.worker.v2.model_runner.has_kv_transfer_group", return_value=False),
        patch("vllm_ascend.worker.v2.model_runner.should_skip_allreduce_across_dp_group", return_value=False),
        patch("vllm_ascend.worker.v2.model_runner.d2h_retire"),
        patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=False),
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
        pytest.raises(RuntimeError, match="dummy forward failed") if fail else nullcontext(),
    ):
        runner._dummy_run(64, is_idle_dp=True)
    forward.assert_called_once()
    assert buffers.dummy_batch_shape == previous_shape
    assert not runner.model_state.is_runtime_idle_dp_run
    assert not recording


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
        with patch.object(buffers, "dummy_batch_shape", (num_reqs, query_tokens)):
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
    assert buffers.dummy_batch_shape is None


@pytest.mark.parametrize("num_tokens,expected_mode", [(16, CUDAGraphMode.PIECEWISE), (32, CUDAGraphMode.NONE)])
def test_context_dummy_keeps_capture_and_tail_layouts(buffers, runner, num_tokens, expected_mode):
    target = _make_graph_manager(buffers, CUDAGraphMode.PIECEWISE, runner.decode_query_len, 16)
    context_len = 8

    def execute_dummy(num_tokens, **kwargs):
        num_reqs = min(num_tokens, runner.max_num_reqs)
        desc, _ = dispatch_cg_and_sync_dp(target, num_reqs, num_tokens, None, 1, 0)
        assert desc.cg_mode == expected_mode
        with patch.object(buffers, "dummy_batch_shape", (num_reqs, num_tokens)):
            batch = AscendInputBatch.make_dummy(num_reqs, desc.num_tokens, buffers, desc.max_query_len)
        assert batch.num_tokens == batch.num_tokens_after_padding == num_tokens
        blocks = SimpleNamespace(
            input_block_tables=[torch.zeros((num_reqs, 8), dtype=torch.int32)],
            # Upstream reads block_sizes; Ascend also tracks kernel block sizes.
            block_sizes=[16],
            kernel_block_sizes=[16],
            blocks_per_kv_block=[1],
        )
        num_kv_blocks = 64 if vllm_version_is("0.35.0") else [64]
        set_dummy_context(batch, blocks, kwargs["context_len"], num_kv_blocks, 128)
        expected_positions = context_len + np.tile(np.arange(num_tokens // num_reqs), num_reqs)
        np.testing.assert_array_equal(batch.positions.numpy(), expected_positions)
        np.testing.assert_array_equal(batch.seq_lens.numpy(), batch.num_scheduled_tokens + context_len)
        return None, None

    with (
        patch.object(GPUModelRunner, "_dummy_run", side_effect=execute_dummy),
        patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"),
    ):
        runner._dummy_run(num_tokens, context_len=context_len)
    assert buffers.dummy_batch_shape is None


@pytest.mark.parametrize("pcp_size", [1, 2, 4])
def test_dummy_slot_mapping_uses_persistent_buffer(runner, pcp_size):
    slots = torch.full((1, 32 * pcp_size), 99, dtype=torch.int64)

    def get_slots(num_tokens):
        slots.fill_(-1)
        return slots[:, : num_tokens * pcp_size]

    provider = SimpleNamespace(
        get_dummy_block_tables=Mock(return_value=()),
        get_dummy_slot_mappings=Mock(side_effect=get_slots),
    )
    if pcp_size == 1:
        runner.block_tables = provider
    else:
        runner.pcp_manager = provider
    batch = SimpleNamespace(num_reqs=1, num_reqs_after_padding=2, num_tokens=2, num_tokens_after_padding=16)
    block_tables, actual_slots = runner.prepare_dummy_attn(batch)
    assert block_tables == ()
    # v0.35 uses logical dimensions. Verified main requests padded rows and tokens.
    expected_reqs, expected_tokens = (1, 2) if vllm_version_is("0.35.0") else (2, 16)
    assert actual_slots.shape == (1, expected_tokens * pcp_size)
    assert actual_slots.data_ptr() == slots.data_ptr()
    assert torch.all(actual_slots == -1)
    provider.get_dummy_block_tables.assert_called_once_with(expected_reqs)
    provider.get_dummy_slot_mappings.assert_called_once_with(expected_tokens)


@pytest.mark.parametrize("state_type", [AscendModelState, AscendMambaHybridModelState])
@pytest.mark.parametrize(
    "mode,is_dummy,expected_input_tokens",
    [
        (CUDAGraphMode.PIECEWISE, True, 16),
        (CUDAGraphMode.PIECEWISE, False, 2),
        (CUDAGraphMode.NONE, True, 16),
        (CUDAGraphMode.NONE, False, 2),
    ],
)
def test_attention_keeps_actual_queries_and_padded_dummy_inputs(
    buffers, mode, is_dummy, expected_input_tokens, state_type
):
    with patch.object(buffers, "dummy_batch_shape", (1, 2)), patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        batch = AscendInputBatch.make_dummy(1, 16, buffers)
    batch.is_dummy = is_dummy
    state = state_type.__new__(state_type)
    state.decoder_replay = None
    state.recoverssm = None
    if state_type is AscendMambaHybridModelState:
        # The bare instance bypasses the upstream cache-mode initialization.
        state._align_mode = False
        state.prefix_caching = False
    state.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        num_speculative_tokens=0,
        num_scheduled_spec_tokens=0,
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


@pytest.mark.parametrize("force_no_uniform_kwarg", [False, True])
def test_eager_flashcomm1_dummy_preserves_decode_queries(force_no_uniform_kwarg):
    """Eager SP/FlashComm1 dummy padding (100 -> 112 with TP=16) must keep 100x1 decode queries.

    Regression for the Kimi-K3 PD decode-node startup crash: without preserving the
    logical batch shape in CUDAGraphMode.NONE, the 12 padded tokens were distributed
    into 12 requests as 2-token prefills, bypassing MLAPO and touching freed prefill weights.
    """
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata, split_decodes_and_prefills
    from vllm_ascend.patch.worker.patch_model_runner import dispatch_cg_and_sync_dp as patched_dispatch

    eager_buffers = AscendInputBuffers(100, 768, torch.device("cpu"))
    vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=16,
            data_parallel_size=1,
            data_parallel_rank=0,
            prefill_context_parallel_size=1,
            pcp_shard_decode_requests=False,
            enable_fault_tolerance=False,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        num_speculative_tokens=0,
        num_scheduled_spec_tokens=0,
    )
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.kv_block_zeroer = None
    runner._target_uses_flashmla = False
    runner.vllm_config = vllm_config
    runner.parallel_config = vllm_config.parallel_config
    runner.compilation_config = vllm_config.compilation_config
    runner.input_buffers = eager_buffers
    runner.debugger = None
    runner.decode_query_len = 1
    runner.pcp_manager = None
    runner.ubatch_runner = None
    runner.model_config = SimpleNamespace(is_hybrid=False)
    runner.adaptive_verification = None
    runner.max_num_reqs = 100
    runner.max_num_tokens = 768
    runner.max_model_len = 4096
    runner.speculator = None
    runner.num_speculative_steps = 0
    runner.lora_config = None
    runner.is_encoder_decoder = False
    runner.is_first_pp_rank = True
    runner.is_last_pp_rank = False
    runner.kv_connector = Mock()
    runner.kvpp = Mock()
    runner.eplb = Mock()
    runner.eplb.suppress.return_value = nullcontext()
    runner.maybe_dummy_run_with_lora = Mock(return_value=nullcontext())
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.cudagraph_manager = SimpleNamespace(
        vllm_config=vllm_config,
        dispatch=lambda num_reqs, num_tokens, *a, **kw: SimpleNamespace(
            cg_mode=CUDAGraphMode.NONE,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            max_query_len=None,
        ),
    )

    state = AscendModelState.__new__(AscendModelState)
    state.decoder_replay = None
    state.recoverssm = None
    state.vllm_config = vllm_config
    state.model_config = SimpleNamespace(max_model_len=4096)
    state.pcp_manager = None
    state.kvpp_runtime = None
    state.kvpp_is_dummy_run = False
    state.is_runtime_idle_dp_run = False
    state.device_metadata = None
    runner.model_state = state

    class StopBeforeForward(Exception):
        pass

    captured = {}
    orig_make_dummy = AscendInputBatch.make_dummy

    def check_dummy(num_reqs, num_tokens, input_buffers, **kwargs):
        assert num_reqs == 100
        assert num_tokens == 112
        batch = orig_make_dummy(num_reqs, num_tokens, input_buffers, **kwargs)
        captured["batch"] = batch
        with patch("vllm_ascend.worker.v2.model_states.default.build_attn_metadata", return_value={}) as build:
            state.prepare_attn(batch, CUDAGraphMode.NONE, (), torch.full((1, 112), -1), [], None)
        captured["attn_kwargs"] = build.call_args.kwargs
        raise StopBeforeForward

    ascend_cfg = SimpleNamespace(enable_shared_expert_dp=False)
    with ExitStack() as stack:
        if force_no_uniform_kwarg:
            stack.enter_context(patch("vllm_ascend.worker.v2.input_batch.vllm_version_is", return_value=True))
        stack.enter_context(
            patch("vllm.v1.worker.gpu.model_runner.dispatch_cg_and_sync_dp", side_effect=patched_dispatch)
        )
        stack.enter_context(
            patch("vllm_ascend.patch.worker.patch_model_runner.get_ascend_config", return_value=ascend_cfg)
        )
        stack.enter_context(patch("vllm_ascend.utils.enable_sp", return_value=True))
        stack.enter_context(patch("vllm.v1.worker.gpu.model_runner.InputBatch", AscendInputBatch))
        stack.enter_context(patch.object(AscendInputBatch, "make_dummy", side_effect=check_dummy))
        stack.enter_context(patch("vllm_ascend.worker.v2.model_runner.has_kv_transfer_group", return_value=False))
        stack.enter_context(
            patch("vllm_ascend.worker.v2.model_runner.should_skip_allreduce_across_dp_group", return_value=False)
        )
        stack.enter_context(patch("vllm_ascend.worker.v2.model_runner.d2h_retire"))
        stack.enter_context(patch("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", return_value=False))
        stack.enter_context(patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"))
        with pytest.raises(StopBeforeForward):
            runner._dummy_run(100, skip_eplb=True)

    assert eager_buffers.dummy_batch_shape is None
    batch = captured["batch"]
    assert batch.num_reqs == 100
    assert batch.num_tokens == 100
    assert batch.num_tokens_after_padding == 112
    assert batch.num_scheduled_tokens.tolist() == [1] * 100
    assert len(batch.input_ids) == len(batch.positions) == len(batch.is_padding) == 112
    assert torch.all(batch.input_ids[100:] == 0)
    assert torch.all(batch.positions[100:] == 0)
    assert torch.all(batch.is_padding[100:])

    attn_kwargs = captured["attn_kwargs"]
    assert attn_kwargs["num_input_tokens"] == 112
    assert attn_kwargs["num_actual_tokens"] == 100
    assert attn_kwargs["max_query_len"] == 1
    common = AscendCommonAttentionMetadata(
        query_start_loc=batch.query_start_loc,
        query_start_loc_cpu=attn_kwargs["query_start_loc_cpu"],
        seq_lens_cpu=torch.from_numpy(attn_kwargs["seq_lens_np"]),
        seq_lens=batch.seq_lens,
        num_reqs=attn_kwargs["num_reqs"],
        num_actual_tokens=attn_kwargs["num_actual_tokens"],
        max_query_len=attn_kwargs["max_query_len"],
        max_seq_len=attn_kwargs["max_seq_len"],
        num_input_tokens=attn_kwargs["num_input_tokens"],
        block_table_tensor=torch.zeros((100, 1), dtype=torch.int32),
        slot_mapping=torch.full((112,), -1, dtype=torch.int64),
        positions=batch.positions,
        attn_state=batch.attn_state,
    )
    assert split_decodes_and_prefills(common, decode_threshold=1) == (100, 0, 100, 0)
