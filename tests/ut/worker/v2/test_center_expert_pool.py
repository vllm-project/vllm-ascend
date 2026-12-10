# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU tests for TP-sharded verification roles and graph input lifetime."""

import importlib.util
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def pool_module():
    # This metadata module has no vLLM/NPU runtime dependencies.
    path = Path(__file__).resolve().parents[4] / "vllm_ascend/worker/v2/center_expert_pool.py"
    spec = importlib.util.spec_from_file_location("center_expert_pool_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def batch(bounds, drafts, *, prefilling=None, padded=None):
    return SimpleNamespace(
        query_start_loc_np=np.array(bounds),
        num_draft_tokens_per_req=drafts,
        num_draft_tokens=sum(drafts or []),
        is_prefilling_np=np.array(prefilling or [False] * (len(bounds) - 1)),
        num_reqs=len(bounds) - 1,
        num_tokens=bounds[-1],
        num_tokens_after_padding=padded or bounds[-1],
        is_cpp_profile=False,
    )


@pytest.mark.parametrize(
    "bounds,drafts,prefilling,padded,expected",
    [
        ([0, 8, 16], [7, 7], [False, False], 16, [1] + [2] * 7 + [1] + [2] * 7),
        ([0, 5, 9], [0, 3], [True, False], 16, [0] * 5 + [1, 2, 2, 2] + [0] * 7),
        ([0, 1, 5], [0, 3], [False, False], 8, [0, 1, 2, 2, 2, 0, 0, 0]),
        ([0, 4], [3], [True], 8, [0] * 8),
        ([0], None, [], 0, []),
    ],
)
def test_roles_respect_request_boundaries(pool_module, bounds, drafts, prefilling, padded, expected):
    roles = pool_module.build_roles(batch(bounds, drafts, prefilling=prefilling), 1, 8, padded)
    assert roles.tolist() == expected


@pytest.mark.parametrize("bounds,drafts,padded", [([0, 4], [5], 8), ([0, 9], [8], 16), ([0, 8], [7], 4)])
def test_rejects_invalid_verification_metadata(pool_module, bounds, drafts, padded):
    with pytest.raises(ValueError):
        pool_module.build_roles(batch(bounds, drafts), 1, 8, padded)


def test_graph_roles_refresh_at_same_device_address(pool_module):
    config = SimpleNamespace(protected_positions=1, suffix_experts=1)
    pool = pool_module.CenterExpertPool(config, torch.device("cpu"), 24, 8, 8)
    address = pool.roles.data_ptr()
    pool.prepare(batch([0, 8, 16], [7, 7]))
    assert pool.active
    assert pool.roles[:16].tolist() == [1] + [2] * 7 + [1] + [2] * 7
    pool.prepare(batch([0, 1], None, padded=8))
    assert not pool.active
    assert pool.roles.data_ptr() == address
    assert pool.roles[:8].tolist() == [0] * 8


def test_mc2_padding_does_not_contribute(pool_module):
    config = SimpleNamespace(protected_positions=1, suffix_experts=1)
    pool = pool_module.CenterExpertPool(config, torch.device("cpu"), 10, 8, 8)
    pool.prepare(batch([0, 5], [4], padded=10))
    assert pool.roles[:16].tolist() == [1, 2, 2, 2, 2] + [0] * 11
    pool.prepare(batch([0, 18], [7], padded=18))
    assert not pool.active
    assert not pool.roles.any()


@pytest.fixture
def operator_module(monkeypatch):
    path = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/triton/deepseek_expert_pool.py"
    # Only the unavailable compiler is replaced; wrapper validation and real
    # tensor writes below execute unchanged on CPU.
    utils = SimpleNamespace(
        tl=SimpleNamespace(constexpr=int),
        triton=SimpleNamespace(jit=lambda fn: fn, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    )
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", utils)
    spec = importlib.util.spec_from_file_location("center_pool_operator_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PoolKernel:
    def __init__(self, rows, launch):
        self.rows = rows
        self.launch = launch

    def __getitem__(self, grid):
        assert grid == (self.rows,)
        return self.launch


@pytest.mark.parametrize("distributed", [False, True])
def test_global_votes_are_reduced_before_selection(operator_module, monkeypatch, distributed):
    events = []
    logits = torch.zeros((1, 384))
    roles = torch.tensor([2], dtype=torch.int32)
    bias = torch.zeros(384)
    raw = torch.empty_like(logits)
    votes = torch.full((384,), 99, dtype=torch.int32)

    def build(*args, **kwargs):
        events.append("build")
        assert torch.count_nonzero(args[4]) == 0
        args[4][0] = 1

    def reduce(local_votes):
        events.append("reduce")
        assert local_votes[0] == 1
        global_votes = local_votes.clone()
        global_votes[100] = 1  # Candidate provided only by another TP rank.
        return global_votes

    def finish(*args, **kwargs):
        events.append("finish")
        assert args[3][100] == int(distributed)
        args[4].fill_(0.25)
        args[5].fill_(100 if distributed else 0)

    monkeypatch.setattr(operator_module, "_build_pool", PoolKernel(1, build))
    monkeypatch.setattr(operator_module, "_finish_route", PoolKernel(1, finish))
    weights, ids = operator_module.route_experts(
        logits, roles, bias, raw, votes, 1, 1.5, reduce_votes=reduce if distributed else None
    )
    assert events == (["build", "reduce", "finish"] if distributed else ["build", "finish"])
    assert ids.tolist() == [[100 if distributed else 0] * 6]
    assert weights.tolist() == [[0.25] * 6]


@pytest.mark.parametrize("top_k,experts,renormalize", [(8, 256, True), (16, 112, False)])
def test_glm_pool_wrapper_wires_native_routes_and_tp_ballot(operator_module, monkeypatch, top_k, experts, renormalize):
    rows = 3
    logits = torch.zeros((rows, 2 * experts))[:, ::2]
    roles = torch.tensor([1, 2, 0], dtype=torch.int32)
    bias = torch.zeros(experts)
    raw = torch.empty((rows, experts))
    votes = torch.full((experts,), -1, dtype=torch.int32)
    native_ids = torch.arange(top_k, 0, -1, dtype=torch.int64).repeat(rows, 1)
    native_weights = torch.full((rows, top_k), 0.25, dtype=torch.float16)
    peer_id = experts - 1
    events = []

    def build(*args, **kwargs):
        events.append("build")
        assert args[0] is logits and args[1] is roles and args[2] is bias and args[3] is raw
        assert args[4] is votes and torch.count_nonzero(votes) == 0
        assert args[5:8] == (*logits.stride(), experts)
        assert args[12] == top_k
        assert kwargs["native_ids_ptr"] is native_ids
        assert kwargs["IS_SIGMOID"] is True
        votes[native_ids[0]] = 1

    def reduce(local_votes):
        events.append("reduce")
        assert local_votes is votes and local_votes[peer_id].item() == 0
        global_votes = local_votes.clone()
        global_votes[peer_id] = 1
        return global_votes

    def finish(*args, **kwargs):
        events.append("finish")
        assert args[3] is not votes and args[3][peer_id].item() == 1
        assert args[6] == experts and args[9:11] == (top_k, 1.5)
        assert kwargs["native_ids_ptr"] is native_ids and kwargs["native_weights_ptr"] is native_weights
        assert kwargs.get("RENORMALIZE", True) is renormalize
        args[4].copy_(native_weights)
        args[5].copy_(native_ids)
        args[5][1, 0] = peer_id

    monkeypatch.setattr(operator_module, "_build_pool", PoolKernel(rows, build))
    monkeypatch.setattr(operator_module, "_finish_route", PoolKernel(rows, finish))
    weights, ids = operator_module.route_experts(
        logits,
        roles,
        bias,
        raw,
        votes,
        1,
        1.5,
        reduce_votes=reduce,
        top_k=top_k,
        scoring_func="sigmoid",
        renormalize=renormalize,
        native_weights=native_weights,
        native_ids=native_ids,
    )
    assert events == ["build", "reduce", "finish"]
    assert weights.dtype == native_weights.dtype and ids.dtype == native_ids.dtype
    assert weights.shape == ids.shape == (rows, top_k)
    assert ids[1, 0].item() == peer_id and votes[peer_id].item() == 0


def test_glm_pool_wrapper_rejects_an_incomplete_native_route(operator_module):
    logits = torch.zeros((2, 16))
    with pytest.raises(ValueError, match="native"):
        operator_module.route_experts(
            logits,
            torch.tensor([1, 2], dtype=torch.int32),
            torch.zeros(16),
            torch.empty_like(logits),
            torch.empty(16, dtype=torch.int32),
            1,
            1.0,
            top_k=8,
            scoring_func="sigmoid",
            native_ids=torch.empty((2, 8), dtype=torch.int32),
        )


@pytest.fixture
def pool_config_class():
    import ast

    from pydantic import ConfigDict, Field

    root = Path(__file__).resolve().parents[4]
    path = root / "vllm_ascend/config_utils.py"
    spec = importlib.util.spec_from_file_location("center_config_helpers", path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    config_path = root / "vllm_ascend/ascend_config.py"
    tree = ast.parse(config_path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ExpertPoolConfig")
    module = ast.parse("from __future__ import annotations\n")
    module.body.append(cls)
    namespace = {"__name__": __name__, "config": helpers.config, "ConfigDict": ConfigDict, "Field": Field}
    exec(compile(ast.fix_missing_locations(module), str(config_path), "exec"), namespace)
    return namespace["ExpertPoolConfig"]


@pytest.mark.parametrize("options", [{"protected_positions": 0}, {"suffix_experts": -1}, {"zero_suffix_layers": [6]}])
def test_invalid_pool_parameters_are_rejected(pool_config_class, options):
    with pytest.raises(ValueError):
        pool_config_class(**options)


def test_pool_config_is_opt_in_and_typed(pool_config_class):
    config = pool_config_class()
    assert not config.enabled
    assert (config.protected_positions, config.suffix_experts) == (1, 1)
    assert pool_config_class(enabled="false").enabled is False


@pytest.mark.parametrize("width", [1, 3, 7, 16])
def test_pool_admission_only_needs_moe_and_speculation(pool_config_class, width):
    config = pool_config_class(enabled=True)
    vc = SimpleNamespace(model_config=SimpleNamespace(is_moe=True), num_speculative_tokens=width)
    config.validate_runtime(vc)
    vc.num_speculative_tokens = 0
    with pytest.raises(ValueError, match="speculative decoding"):
        config.validate_runtime(vc)
    vc.num_speculative_tokens = width
    vc.model_config.is_moe = False
    with pytest.raises(ValueError, match="MoE target"):
        config.validate_runtime(vc)


@pytest.fixture
def routing_runtime(monkeypatch):
    comm_types = SimpleNamespace(FUSED_MC2=object(), MC2=object(), ALLTOALL=object(), ALLGATHER=object())
    graph_modes = SimpleNamespace(NONE=object(), FULL=object(), PIECEWISE=object())
    forward = SimpleNamespace(cudagraph_runtime_mode=graph_modes.NONE)
    prepare = SimpleNamespace(tp_rank=0, replace_allreduce=False, num_tokens=8)
    context = SimpleNamespace(
        is_draft_model=False,
        in_profile_run=False,
        moe_comm_type=comm_types.FUSED_MC2,
        moe_comm_method=SimpleNamespace(prepare_finalize=prepare),
    )

    class Router:
        eplb_state = e_score_correction_bias = None
        scoring_func = "sigmoid"
        top_k = 6
        num_logical_experts = 16
        renormalize = True
        use_grouped_topk = True
        num_expert_group = topk_group = 1
        routed_scaling_factor = 1.5
        center_expert_pool = None

        def _compute_native_routing(self, hidden_states, logits, indices_type, *, input_ids):
            shape = (logits.shape[0], self.top_k)
            return torch.full(shape, 0.5), torch.full(shape, 7, dtype=torch.int32)

    class FusedRouter(Router):
        tid2eid = bias_vl = custom_routing_function = None

    class Layer:
        mix_placement = False

        def __init__(self, router):
            self.router = router

    votes = []

    def reduce(ballot):
        votes.append(ballot)
        return ballot

    modules = {
        "vllm.config.compilation": SimpleNamespace(CUDAGraphMode=graph_modes),
        "vllm.forward_context": SimpleNamespace(get_forward_context=lambda: forward),
        "vllm.distributed": SimpleNamespace(tensor_model_parallel_all_reduce=reduce),
        "vllm_ascend.ascend_forward_context": SimpleNamespace(_EXTRA_CTX=context, MoECommType=comm_types),
        "vllm_ascend.ops.fused_moe.routed_experts": SimpleNamespace(AscendRoutedExperts=Layer),
        "vllm_ascend.ops.fused_moe.router.grouped_topk_router": SimpleNamespace(AscendGroupedTopKRouter=Router),
        "vllm_ascend.ops.fused_moe.router.fused_topk_router": SimpleNamespace(
            DEEPSEEK_V4_IMAGE_SENTINEL_COUNT=5, AscendFusedTopKRouter=FusedRouter
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(
        router=FusedRouter(),
        layer=Layer,
        comm_types=comm_types,
        graph_modes=graph_modes,
        forward=forward,
        context=context,
        prepare=prepare,
        votes=votes,
    )


def make_pool(pool_module, runtime, *, tp=1, width=4):
    config = SimpleNamespace(protected_positions=1, suffix_experts=1)
    pool = pool_module.CenterExpertPool(config, "cpu", 32, width, tp)
    assert pool.bind(SimpleNamespace(modules=lambda: [runtime.layer(runtime.router)])) == 1
    return pool


def test_binding_uses_per_layer_router_capabilities(pool_module, routing_runtime):
    runtime = routing_runtime
    pool = make_pool(pool_module, runtime)
    mixed = [type(runtime.router)() for _ in range(5)]
    mixed[0].scoring_func = "sqrtsoftplus"
    mixed[1].scoring_func = "softmax"
    mixed[2].tid2eid = object()
    mixed[3].top_k = 0
    mixed[4].eplb_state = object()
    assert pool.bind(SimpleNamespace(modules=lambda: list(map(runtime.layer, mixed)))) == 1
    assert mixed[0].center_expert_pool is pool
    assert all(router.center_expert_pool is None for router in mixed[1:])


@pytest.mark.parametrize("adaptive", [False, True])
def test_vision_rows_stay_native_while_text_rows_use_pool(monkeypatch, pool_module, routing_runtime, adaptive):
    runtime = routing_runtime
    runtime.router.scoring_func = "sqrtsoftplus"
    runtime.router.bias_vl = torch.zeros(runtime.router.num_logical_experts)
    runtime.router.image_sentinel_lo = 1000
    pool = make_pool(pool_module, runtime)
    assert runtime.router.center_expert_pool is pool

    request_batch = batch([0, 4, 8], [3, 3], padded=12)
    request_batch.input_ids = torch.tensor([1000, 1004, 1005, 999, 42, 1002, 7, 8])
    if adaptive:
        monkeypatch.setitem(
            sys.modules,
            "vllm.utils.torch_utils",
            SimpleNamespace(async_tensor_h2d=lambda values, **kwargs: torch.as_tensor(values)),
        )
        request_batch.num_draft_tokens = 4
        request_batch.query_start_loc = torch.tensor([0, 4, 6], dtype=torch.int32)
        request_batch.cu_num_logits = torch.tensor([0, 4, 6], dtype=torch.int32)

    pool.prepare(request_batch)

    assert pool.active
    expected = [0, 0, 2, 2, 1, 0] + ([0, 0] if adaptive else [2, 2])
    assert pool.roles[:12].tolist() == expected + [0] * 4


@pytest.mark.parametrize(
    "backend,rank,rows,total,sharded,expected",
    [
        ("MC2", 0, 6, 4, True, [1, 2, 2, 2, 0, 0]),
        ("FUSED_MC2", 1, 6, 4, True, [0] * 6),
        ("ALLTOALL", 1, 4, 9, False, [1, 2, 2, 2]),
    ],
)
@pytest.mark.parametrize("scoring", ["sigmoid", "sqrtsoftplus"])
def test_backend_layout_aligns_roles_and_joins_tp_reduce(
    monkeypatch, pool_module, routing_runtime, backend, rank, rows, total, sharded, expected, scoring
):
    runtime = routing_runtime
    runtime.context.moe_comm_type = getattr(runtime.comm_types, backend)
    runtime.prepare.tp_rank = rank
    runtime.prepare.replace_allreduce = sharded
    runtime.prepare.num_tokens = total
    runtime.router.scoring_func = scoring
    if scoring == "sqrtsoftplus":
        runtime.router.use_grouped_topk = False
        runtime.router.e_score_correction_bias = torch.zeros(16)
        runtime.router.is_fused_supported = lambda logits: logits.shape[-1] == runtime.router.num_logical_experts
    pool = make_pool(pool_module, runtime, tp=2)
    pool.prepare(batch([0, 4, 5, 9], [3, 0, 3] if not sharded else [3, 0, 0]))

    def route(logits, roles, bias, raw, votes, suffix, scaling, **kwargs):
        assert roles.tolist() == expected
        assert kwargs["scoring_func"] == scoring
        kwargs["reduce_votes"](votes)
        return kwargs["native_weights"], kwargs["native_ids"]

    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.deepseek_expert_pool", SimpleNamespace(route_experts=route)
    )
    logits = torch.zeros((rows, 16))
    assert pool.select(runtime.router, torch.empty(rows, 4096), logits, None) is not None
    assert len(runtime.votes) == 1


@pytest.mark.parametrize("mode", ["FULL", "PIECEWISE"])
def test_capture_and_replay_preserve_native_and_refresh_roles(monkeypatch, pool_module, routing_runtime, mode):
    runtime = routing_runtime
    pool = make_pool(pool_module, runtime)
    observed = []

    def route(logits, roles, bias, raw, votes, suffix, scaling, **kwargs):
        observed.append(roles.tolist())
        return kwargs["native_weights"], kwargs["native_ids"]

    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.deepseek_expert_pool", SimpleNamespace(route_experts=route)
    )
    logits = torch.zeros((4, 16))
    with pool.capture():
        assert pool.select(runtime.router, logits, logits, None) is not None
    assert pool.select(runtime.router, logits, logits, None) is None
    runtime.forward.cudagraph_runtime_mode = getattr(runtime.graph_modes, mode)
    pool.prepare(batch([0, 4], [3]))
    assert pool.select(runtime.router, logits, logits, None) is not None
    pool.clear()
    assert pool.select(runtime.router, logits, logits, None) is not None
    assert observed == [[0] * 4, [1, 2, 2, 2], [0] * 4]


@pytest.mark.parametrize("reason", ["draft", "profile", "gathered", "sharded_alltoall", "width", "capacity"])
def test_unsupported_batches_use_native_fallback(pool_module, routing_runtime, reason):
    runtime = routing_runtime
    pool = make_pool(pool_module, runtime)
    pool.prepare(batch([0, 4], [3]))
    logits = torch.zeros((4, 16))
    if reason == "draft":
        runtime.context.is_draft_model = True
    elif reason == "profile":
        runtime.context.in_profile_run = True
    elif reason == "gathered":
        runtime.context.moe_comm_type = runtime.comm_types.ALLGATHER
        runtime.prepare.moe_config = SimpleNamespace(is_sequence_parallel=False, dp_size=2, pcp_size=1)
    elif reason == "sharded_alltoall":
        runtime.context.moe_comm_type = runtime.comm_types.ALLTOALL
        runtime.prepare.replace_allreduce = True
    elif reason == "width":
        logits = torch.zeros((4, 17))
    else:
        logits = torch.zeros((33, 16))
    assert pool.select(runtime.router, logits, logits, None) is None


def test_adaptive_roles_use_actual_admitted_drafts_without_host_copy(monkeypatch, pool_module, routing_runtime):
    monkeypatch.setitem(
        sys.modules, "vllm.utils.torch_utils", SimpleNamespace(async_tensor_h2d=lambda x, **kwargs: torch.as_tensor(x))
    )
    pool = make_pool(pool_module, routing_runtime)
    request_batch = batch([0, 4, 8, 12], [3, 3, 3], padded=12)
    request_batch.num_draft_tokens = 2
    request_batch.num_admitted_draft_tokens = None
    request_batch.query_start_loc = torch.tensor([0, 1, 4, 5], dtype=torch.int32)
    request_batch.cu_num_logits = torch.tensor([0, 1, 4, 5], dtype=torch.int32)
    pool.prepare(request_batch)
    assert pool.roles[:12].tolist() == [0, 1, 2, 2] + [0] * 8


def test_model_state_prepares_real_batches_and_clears_dummy_roles(monkeypatch):
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda *args: {})
    monkeypatch.setattr(AscendModelState, "prepare_engram_inputs", lambda *args: {})
    state = AscendModelState.__new__(AscendModelState)
    state.center_expert_pool = Mock()
    input_batch = SimpleNamespace(is_dummy=False)
    state.prepare_inputs(input_batch, None)
    state.center_expert_pool.prepare.assert_called_once_with(input_batch)
    input_batch.is_dummy = True
    state.prepare_inputs(input_batch, None)
    state.center_expert_pool.clear.assert_called_once()


def test_target_graph_manager_enters_pool_capture_scope(monkeypatch):
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

    from vllm_ascend.worker.v2 import aclgraph_utils

    events = []

    @contextmanager
    def capture_pool():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def capture_target(*args, **kwargs):
        events.append("capture")

    monkeypatch.setattr(ModelCudaGraphManager, "capture", capture_target)
    monkeypatch.setattr(aclgraph_utils, "communicator_switch", nullcontext)
    manager = aclgraph_utils.ModelAclGraphManager.__new__(aclgraph_utils.ModelAclGraphManager)
    state = SimpleNamespace(center_expert_pool=SimpleNamespace(capture=capture_pool))
    manager.capture(torch.nn.Identity(), state, None, None, None, [], None)
    assert events == ["enter", "capture", "exit"]
