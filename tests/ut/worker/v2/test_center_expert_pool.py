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
    path = Path(__file__).resolve().parents[4] / "vllm_ascend/worker/v2/center_expert_pool.py"
    spec = importlib.util.spec_from_file_location("center_expert_pool_under_test", path)
    assert spec is not None and spec.loader is not None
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


@pytest.mark.parametrize(
    "bounds,drafts,padded", [([0, 4], [5], 8), ([0, 9], [8], 16), ([0, 8], [7], 4), ([0, 4, 8], [3], 8)]
)
def test_rejects_invalid_verification_metadata(pool_module, bounds, drafts, padded):
    with pytest.raises(ValueError):
        pool_module.build_roles(batch(bounds, drafts), 1, 8, padded)


def test_graph_roles_refresh_at_same_device_address(pool_module):
    pool = pool_module.CenterExpertPool("cpu", 24, 8, 8, protected_positions=2, suffix_experts=1)
    address = pool.roles.data_ptr()
    pool.prepare(batch([0, 8, 16], [7, 7]))
    assert pool.active
    assert pool.roles[:16].tolist() == ([1, 1] + [2] * 6) * 2
    # Graph replay still reads the buffer when the entire verification tail is protected.
    pool.prepare(batch([0, 2], [1], padded=8))
    assert not pool.active
    assert pool.roles.data_ptr() == address
    assert pool.roles[:16].tolist() == [1, 1] + [0] * 14
    pool.prepare(batch([0, 1], None, padded=8))
    assert not pool.active
    assert pool.roles.data_ptr() == address
    assert pool.roles[:8].tolist() == [0] * 8


def test_mc2_padding_does_not_contribute(pool_module):
    pool = pool_module.CenterExpertPool("cpu", 10, 8, 8, protected_positions=1, suffix_experts=1)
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
    assert spec is not None and spec.loader is not None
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
def routing_runtime(monkeypatch):
    class MC2Prepare(SimpleNamespace):
        pass

    comm_types = SimpleNamespace(FUSED_MC2=object(), MC2=object(), ALLTOALL=object(), ALLGATHER=object())
    graph_modes = SimpleNamespace(NONE=object(), FULL=object(), PIECEWISE=object())
    forward = SimpleNamespace(cudagraph_runtime_mode=graph_modes.NONE)
    prepare = MC2Prepare(tp_rank=0, replace_allreduce=False, num_tokens=8)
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
        native_only_token_range = None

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
        "vllm.triton_utils": SimpleNamespace(HAS_TRITON=True),
        "vllm_ascend.ops.fused_moe.prepare_finalize": SimpleNamespace(PrepareAndFinalizeWithMC2=MC2Prepare),
        "vllm.config.compilation": SimpleNamespace(CUDAGraphMode=graph_modes),
        "vllm.forward_context": SimpleNamespace(get_forward_context=lambda: forward),
        "vllm.distributed": SimpleNamespace(tensor_model_parallel_all_reduce=reduce),
        "vllm_ascend.ascend_forward_context": SimpleNamespace(_EXTRA_CTX=context, MoECommType=comm_types),
        "vllm_ascend.ops.fused_moe.routed_experts": SimpleNamespace(AscendRoutedExperts=Layer),
        "vllm_ascend.ops.fused_moe.router.grouped_topk_router": SimpleNamespace(AscendGroupedTopKRouter=Router),
        "vllm_ascend.ops.fused_moe.router.fused_topk_router": SimpleNamespace(AscendFusedTopKRouter=FusedRouter),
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
    pool = pool_module.CenterExpertPool("cpu", 32, width, tp, protected_positions=1, suffix_experts=1)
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
    runtime.router.native_only_token_range = (1000, 1005)
    other = type(runtime.router)()
    other.native_only_token_range = (1001, 1006)
    pool = pool_module.CenterExpertPool("cpu", 32, 4, 1, protected_positions=1, suffix_experts=1)
    assert pool.bind(SimpleNamespace(modules=lambda: [runtime.layer(runtime.router), runtime.layer(other)])) == 1
    assert runtime.router.center_expert_pool is pool
    assert other.center_expert_pool is None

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


def test_replicated_tp_without_triton_uses_local_sigmoid_pool(monkeypatch, pool_module):
    from vllm import triton_utils

    from vllm_ascend import ascend_forward_context as ctx
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter

    monkeypatch.setattr(triton_utils, "HAS_TRITON", False)
    moe = SimpleNamespace(tp_size=8, ep_size=1, dp_size=1, pcp_size=1, is_sequence_parallel=False)
    context = SimpleNamespace(
        is_draft_model=False,
        in_profile_run=False,
        moe_comm_type=ctx.MoECommType.ALLGATHER,
        moe_comm_method=SimpleNamespace(prepare_finalize=SimpleNamespace(moe_config=moe)),
    )
    monkeypatch.setattr(ctx, "_EXTRA_CTX", context)
    routers = [AscendGroupedTopKRouter(2, 4, 1, 1, scoring_func=f) for f in ("sigmoid", "sqrtsoftplus")]
    layers = [Mock(spec=AscendRoutedExperts, mix_placement=False, router=r) for r in routers]
    pool = pool_module.CenterExpertPool("cpu", 4, 4, 1, protected_positions=1, suffix_experts=0)
    assert pool.bind(SimpleNamespace(modules=lambda: layers)) == 1
    assert not pool.triton_scratch and routers[1].center_expert_pool is None
    pool.prepare(batch([0, 4], [3]))
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]] + [[1.0, 2.0, 3.0, 4.0]] * 3)
    _, ids = routers[0]._compute_routing(logits, logits, None)
    assert ids.sort(dim=1).values.tolist() == [[0, 1]] * 4
    _, native_ids = routers[1]._compute_routing(logits, logits, None)
    assert native_ids[1:].sort(dim=1).values.tolist() == [[2, 3]] * 3


@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize(
    "suffix,peer_ids,expected_ids",
    [
        pytest.param(1, [1, 4], [0, 1], id="exclude-masked-peer"),
        pytest.param(1, [4, 6], [0, 2], id="too-few-eligible-use-native"),
        pytest.param(0, [1, 3], [1, 3], id="peer-votes-only"),
    ],
)
def test_grouped_sigmoid_pool_across_tp_shards(monkeypatch, pool_module, suffix, peer_ids, expected_ids, renormalize):
    from vllm import distributed

    from vllm_ascend import ascend_forward_context as ctx
    from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithMC2
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter

    # Rank 0 owns the anchor. Rank 1 must reduce even when its suffix casts no votes.
    prepare = Mock(spec=PrepareAndFinalizeWithMC2, replace_allreduce=False, tp_rank=1)
    context = SimpleNamespace(
        is_draft_model=False,
        in_profile_run=False,
        moe_comm_type=ctx.MoECommType.MC2,
        moe_comm_method=SimpleNamespace(prepare_finalize=prepare),
    )
    monkeypatch.setattr(ctx, "_EXTRA_CTX", context)

    def reduce_votes(votes):
        assert votes.tolist() == [suffix] + [0] * 7
        combined = votes.clone()
        combined[peer_ids] += 1
        return combined

    monkeypatch.setattr(distributed, "tensor_model_parallel_all_reduce", reduce_votes)
    # Bias puts expert 0 ahead of 2. Only groups {0, 1} and {2, 3} are eligible.
    scores = torch.tensor([[0.62, 0.31, 0.87, 0.41, 0.75, 0.14, 0.57, 0.11]])
    router = AscendGroupedTopKRouter(
        top_k=2,
        global_num_experts=8,
        num_expert_group=4,
        topk_group=2,
        use_grouped_topk=True,
        scoring_func="sigmoid",
        renormalize=renormalize,
        e_score_correction_bias=torch.tensor([0.3] + [0.0] * 7),
        routed_scaling_factor=1.5,
    )
    pool = pool_module.CenterExpertPool("cpu", 2, 2, token_shards=2, protected_positions=1, suffix_experts=suffix)
    layer = Mock(spec=AscendRoutedExperts, mix_placement=False, router=router)
    assert pool.bind(SimpleNamespace(modules=lambda: [layer])) == 1
    pool.prepare(batch([0, 2], [1]))

    weights, ids = router._compute_routing(torch.zeros(1, 16), scores.logit(), None)
    ids, order = ids.sort(dim=1)
    assert ids.tolist() == [expected_ids]
    expected = scores[:, expected_ids]
    if renormalize:
        expected = expected / expected.sum(dim=1, keepdim=True)
    torch.testing.assert_close(weights.gather(1, order), expected * router.routed_scaling_factor)


def test_deepgemm_without_mega_gate_keeps_native_routes(monkeypatch, pool_module):
    from vllm_ascend import ascend_forward_context as ctx
    from vllm_ascend.ops.fused_moe import moe_comm_method as comm
    from vllm_ascend.ops.fused_moe import prepare_finalize as pf
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter

    monkeypatch.setattr(pf, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(pf, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(pf, "get_dynamic_mx_quant_scale_alg", lambda: 0)
    monkeypatch.setattr(comm, "TokenDispatcherWithMC2", Mock)
    backend = comm.DeepGemmFusedMC2CommImpl(SimpleNamespace())
    context = SimpleNamespace(
        is_draft_model=False, in_profile_run=False, moe_comm_type=ctx.MoECommType.FUSED_MC2, moe_comm_method=backend
    )
    monkeypatch.setattr(ctx, "_EXTRA_CTX", context)
    router = AscendFusedTopKRouter(2, 4, scoring_func="sqrtsoftplus")
    router.center_expert_pool = pool_module.CenterExpertPool("cpu", 2, 2, 1, protected_positions=1, suffix_experts=0)
    router.center_expert_pool.prepare(batch([0, 2], [1]))
    logits = torch.randn(2, 4)
    prepared = backend.prepare(logits, logits)
    native = (torch.ones(2, 2), torch.tensor([[0, 1], [2, 3]], dtype=torch.int32))
    monkeypatch.setattr(router, "_compute_native_routing", lambda *args, **kwargs: native)
    assert router._compute_routing(prepared.hidden_states, prepared.router_logits, None) is native


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize(
    "protected,expected",
    [
        (1, [1, 2, 0, 1, 2, 2, 2]),
        (2, [1, 1, 0, 1, 1, 2, 2]),
        (3, [1, 1, 0, 1, 1, 1, 2]),
    ],
)
def test_roles_use_actual_verification_widths(monkeypatch, pool_module, adaptive, protected, expected):
    monkeypatch.setitem(
        sys.modules, "vllm.utils.torch_utils", SimpleNamespace(async_tensor_h2d=lambda x, **kwargs: torch.as_tensor(x))
    )
    pool = pool_module.CenterExpertPool("cpu", 12, 4, 1, protected_positions=protected, suffix_experts=1)
    # A fully protected block still votes. The adjacent decode-only row never does.
    bounds = [0, 2, 3, 7]
    if adaptive:
        # Only device offsets reflect admitted drafts after reallocation.
        request_batch = batch([0, 4, 8, 12], [3, 3, 3], padded=12)
        request_batch.num_draft_tokens = 4
        request_batch.num_admitted_draft_tokens = None
        request_batch.query_start_loc = torch.tensor(bounds, dtype=torch.int32)
        request_batch.cu_num_logits = request_batch.query_start_loc
    else:
        request_batch = batch(bounds, [1, 0, 3], padded=12)
    pool.prepare(request_batch)
    assert pool.roles[:12].tolist() == expected + [0] * 5


@pytest.mark.parametrize(
    "suffix,ep,dp,capacity",
    [(None, True, 1, 0), (0, True, 1, 4), (1, True, 1, 4), (1, False, 1, 32), (1, False, 2, 0)],
)
def test_model_state_allocates_per_token_shard(monkeypatch, suffix, ep, dp, capacity):
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_ascend.ascend_config import ExpertPoolConfig
    from vllm_ascend.worker.v2.center_expert_pool import CenterExpertPool
    from vllm_ascend.worker.v2.model_states import default

    def init_state(self, vc, model, encoder_cache, device):
        self.vllm_config = vc
        self.device = device
        self.model = model
        self.max_num_tokens = 32

    config = ExpertPoolConfig(protected_positions=1, suffix_experts=suffix) if suffix is not None else None
    ac = SimpleNamespace(
        expert_pool_config=config, sparse_kv_offload_config=SimpleNamespace(enabled=False), enable_force_eplb=False
    )
    parallel = SimpleNamespace(
        tensor_parallel_size=8,
        enable_expert_parallel=ep,
        data_parallel_size=dp,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_dbo=False,
    )
    vc = SimpleNamespace(parallel_config=parallel, speculative_config=SimpleNamespace(), num_speculative_tokens=3)
    monkeypatch.setattr(default, "get_ascend_config", lambda: ac)
    monkeypatch.setattr(DefaultModelState, "__init__", init_state)
    monkeypatch.setattr(CenterExpertPool, "bind", lambda self, model: 1)
    pool = default.AscendModelState(vc, torch.nn.Identity(), None, "cpu").center_expert_pool
    if not capacity:
        assert pool is None
    else:
        assert pool.local_capacity == capacity
        assert (pool.protected_positions, pool.suffix_experts) == (1, suffix)


@pytest.mark.parametrize("dummy,kvpp_dummy", [(True, False), (False, True)])
def test_model_state_prepares_real_batches_and_clears_dummy_roles(monkeypatch, dummy, kvpp_dummy):
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_ascend.worker.v2.center_expert_pool import CenterExpertPool
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda *args: {})
    monkeypatch.setattr(AscendModelState, "prepare_engram_inputs", lambda *args: {})
    state = AscendModelState.__new__(AscendModelState)
    pool = CenterExpertPool("cpu", 4, 4, 1, protected_positions=1, suffix_experts=1)
    state.center_expert_pool = pool
    input_batch = batch([0, 4], [3])
    input_batch.is_dummy = False
    state.prepare_inputs(input_batch, None)
    assert pool.active and pool.roles[:4].tolist() == [1, 2, 2, 2]
    input_batch.is_dummy = dummy
    state.kvpp_is_dummy_run = kvpp_dummy
    state.prepare_inputs(input_batch, None)
    assert not pool.active and not pool.roles.any()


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
