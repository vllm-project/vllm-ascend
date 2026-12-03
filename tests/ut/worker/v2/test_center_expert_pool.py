# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU tests for TP-sharded verification roles and graph input lifetime."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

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


def test_capture_uses_full_verification_segments(pool_module):
    roles = pool_module.build_roles(batch([0, 8, 9], None), 1, 8, 16, for_capture=True)
    assert roles.tolist() == [1] + [2] * 7 + [0] * 8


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
    assert pool.num_rows == 16
    assert pool.roles[:16].tolist() == [1, 2, 2, 2, 2] + [0] * 11
    with pytest.raises(ValueError):
        pool.prepare(batch([0, 18], [7], padded=18))


@pytest.fixture
def operator_module(monkeypatch):
    import sys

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
    # Run the real dependency-light dataclass without importing unrelated
    # AscendConfig services. Full factory coverage remains with normal CPU CI.
    module = ast.parse("from __future__ import annotations\n")
    module.body.append(cls)
    capability = SimpleNamespace(CANN_MEGAMOE=object())
    namespace = {
        "__name__": __name__,
        "config": helpers.config,
        "ConfigDict": ConfigDict,
        "Field": Field,
        "HardwareCapability": capability,
        "get_current_hardware_profile": lambda: SimpleNamespace(
            supports=lambda item: item is capability.CANN_MEGAMOE
        ),
    }
    exec(compile(ast.fix_missing_locations(module), str(config_path), "exec"), namespace)
    return namespace["ExpertPoolConfig"]


@pytest.mark.parametrize(
    "options", [{"protected_positions": 0}, {"suffix_experts": -1}, {"zero_suffix_layers": [6]}]
)
def test_invalid_pool_parameters_are_rejected(pool_config_class, options):
    with pytest.raises(ValueError):
        pool_config_class(**options)


def test_pool_config_is_opt_in_and_typed(pool_config_class):
    config = pool_config_class()
    assert not config.enabled
    assert (config.protected_positions, config.suffix_experts) == (1, 1)
    assert pool_config_class(enabled="false").enabled is False


def test_current_input_batch_needs_no_retired_profile_attribute(pool_module):
    current_batch = batch([0, 8], [7])
    del current_batch.is_cpp_profile
    roles = pool_module.build_roles(current_batch, 1, 8, 8)
    assert roles.tolist() == [1] + [2] * 7


@pytest.fixture
def runtime_config(monkeypatch):
    import sys
    from enum import Enum

    class GraphMode(Enum):
        NONE = 0
        FULL_DECODE_ONLY = 1
        PIECEWISE = 2

    monkeypatch.setitem(sys.modules, "vllm.config.compilation", SimpleNamespace(CUDAGraphMode=GraphMode))
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", SimpleNamespace(is_deepseek_v41=lambda hf: hf == "v41"))
    vc = SimpleNamespace(
        use_v2_model_runner=True,
        model_config=SimpleNamespace(hf_config="v41", get_num_experts_per_tok=lambda: 6),
        speculative_config=SimpleNamespace(
            method="dspark", enable_adaptive_verification=False, num_speculative_tokens=7
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
            enable_dbo=False,
        ),
        lora_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=GraphMode.FULL_DECODE_ONLY),
    )
    ac = SimpleNamespace(
        enable_fused_mc2=1,
        expert_offload_config=SimpleNamespace(enabled=False),
        mix_placement=False,
        enable_force_eplb=False,
        _megamoe_supported=False,
    )
    return vc, ac


@pytest.mark.parametrize(
    "group,key,value",
    [
        ("parallel", "tensor_parallel_size", 4),
        ("parallel", "data_parallel_size", 2),
        ("parallel", "enable_expert_parallel", False),
        ("parallel", "enable_eplb", True),
        ("parallel", "enable_dbo", True),
        ("spec", "enable_adaptive_verification", True),
        ("spec", "method", "mtp"),
        ("ascend", "enable_fused_mc2", 0),
        ("ascend", "_megamoe_supported", True),
        ("ascend", "mix_placement", True),
        ("offload", "enabled", True),
    ],
)
def test_unsupported_runtime_is_rejected(pool_config_class, runtime_config, group, key, value):
    vc, ac = runtime_config
    owners = {
        "parallel": vc.parallel_config,
        "spec": vc.speculative_config,
        "ascend": ac,
        "offload": ac.expert_offload_config,
    }
    setattr(owners[group], key, value)
    with pytest.raises(ValueError):
        pool_config_class(enabled=True).validate_runtime(vc, ac)


def test_supported_runtime_and_all_protected_boundary(pool_config_class, runtime_config):
    vc, ac = runtime_config
    pool_config_class(enabled=True).validate_runtime(vc, ac)
    pool_config_class(enabled=True, protected_positions=8).validate_runtime(vc, ac)
    with pytest.raises(ValueError):
        pool_config_class(enabled=True, protected_positions=9).validate_runtime(vc, ac)
    with pytest.raises(ValueError, match="suffix_experts"):
        pool_config_class(enabled=True, suffix_experts=7).validate_runtime(vc, ac)


def test_runtime_allows_vllm_with_v2_only_runner(pool_config_class, runtime_config):
    vc, ac = runtime_config
    del vc.use_v2_model_runner
    pool_config_class(enabled=True).validate_runtime(vc, ac)


def test_deepseek_runtime_limits_suffix_to_model_top_k(pool_config_class, runtime_config):
    vc, ac = runtime_config
    vc.model_config.get_num_experts_per_tok = lambda: 4
    pool_config_class(enabled=True, suffix_experts=4).validate_runtime(vc, ac)
    with pytest.raises(ValueError, match="suffix_experts"):
        pool_config_class(enabled=True, suffix_experts=5).validate_runtime(vc, ac)


@pytest.fixture
def glm_runtime_config(runtime_config):
    vc, ac = runtime_config
    vc.model_config.hf_text_config = SimpleNamespace(model_type="glm_moe_dsa", scoring_func="sigmoid")
    vc.model_config.get_num_experts_per_tok = lambda: 8
    vc.speculative_config.method = "mtp"
    vc.speculative_config.num_speculative_tokens = 3
    vc.speculative_config.prefill_context_kv_only = False
    ac._megamoe_supported = True
    return vc, ac


@pytest.mark.parametrize("tp,dp", [(1, 16), (2, 8), (16, 1), (16, 4)])
def test_glm_megamoe_allows_supported_topologies(pool_config_class, glm_runtime_config, tp, dp):
    vc, ac = glm_runtime_config
    vc.parallel_config.tensor_parallel_size = tp
    vc.parallel_config.data_parallel_size = dp
    vc.parallel_config.world_size_across_dp = tp * dp
    pool_config_class(enabled=True, suffix_experts=8).validate_runtime(vc, ac)


@pytest.mark.parametrize("ep_size", [1, 128])
def test_glm_megamoe_rejects_unsupported_ep_size(pool_config_class, glm_runtime_config, ep_size):
    vc, ac = glm_runtime_config
    vc.parallel_config.tensor_parallel_size = 1
    vc.parallel_config.data_parallel_size = ep_size
    vc.parallel_config.world_size_across_dp = ep_size
    with pytest.raises(ValueError, match="EP size"):
        pool_config_class(enabled=True).validate_runtime(vc, ac)


@pytest.fixture
def routing_runtime(monkeypatch):
    import sys

    comm = object()
    context = SimpleNamespace(is_draft_model=False, in_profile_run=False, moe_comm_type=comm, use_mega_moe=False)

    class Router:
        tid2eid = bias_vl = custom_routing_function = e_score_correction_bias = None
        scoring_func = "sqrtsoftplus"
        top_k = 6
        num_logical_experts = 384
        renormalize = True
        num_expert_group = topk_group = 1
        routed_scaling_factor = 1.5

        def __init__(self):
            self.native_calls = 0

        def _compute_native_routing(self, hidden_states, logits, indices_type, *, input_ids):
            self.native_calls += 1
            shape = (logits.shape[0], self.top_k)
            return torch.full(shape, 0.5), torch.full(shape, 7, dtype=torch.int32)

    def pooled(logits, roles, bias, raw, votes, suffix, scaling, *, reduce_votes, top_k):
        assert raw.shape == logits.shape and votes.numel() == logits.shape[1]
        shape = (logits.shape[0], top_k)
        return torch.full(shape, 0.25), torch.full(shape, 100, dtype=torch.int32)

    modules = {
        "vllm.distributed": SimpleNamespace(
            get_tensor_model_parallel_rank=lambda: 3, tensor_model_parallel_all_reduce=lambda votes: votes
        ),
        "vllm_ascend.ascend_forward_context": SimpleNamespace(
            _EXTRA_CTX=context, MoECommType=SimpleNamespace(FUSED_MC2=comm)
        ),
        "vllm_ascend.ops.fused_moe.router.fused_topk_router": SimpleNamespace(AscendFusedTopKRouter=Router),
        "vllm_ascend.ops.triton.deepseek_expert_pool": SimpleNamespace(route_experts=pooled),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return Router(), context


@pytest.mark.parametrize("experts,top_k", [(384, 6), (112, 8)])
def test_capture_records_native_merge_for_future_role_zero_rows(pool_module, routing_runtime, experts, top_k):
    router, _ = routing_runtime
    router.num_logical_experts, router.top_k = experts, top_k
    pool = pool_module.CenterExpertPool(SimpleNamespace(protected_positions=1, suffix_experts=1), "cpu", 64, 8, 8)
    assert pool.reserve_triton_scratch(router)
    pool.prepare(batch(list(range(0, 65, 8)), None), for_capture=True)
    logits = torch.zeros((8, experts))
    weights, ids = pool.select(router, logits, logits, None)
    assert router.native_calls == 1  # Native ops must be present in the captured graph.
    assert ids.tolist() == [[100] * top_k] * 8
    pool.roles.zero_()  # Device contents may change without changing captured Python branches.
    weights, ids = pool.select(router, logits, logits, None)
    assert ids.tolist() == [[7] * top_k] * 8
    assert weights.tolist() == [[0.5] * top_k] * 8


@pytest.mark.parametrize("flag", ["is_draft_model", "in_profile_run", "use_mega_moe"])
def test_unsupported_forward_uses_native_fallback(pool_module, routing_runtime, flag):
    router, context = routing_runtime
    pool = pool_module.CenterExpertPool(SimpleNamespace(protected_positions=1, suffix_experts=1), "cpu", 64, 8, 8)
    assert pool.reserve_triton_scratch(router)
    pool.prepare(batch(list(range(0, 65, 8)), [7] * 8))
    setattr(context, flag, True)
    logits = torch.zeros((8, 384))
    assert pool.select(router, logits, logits, None) is None


def test_scratch_is_bounded_across_batch_sizes(pool_module, routing_runtime):
    router, _ = routing_runtime
    router.num_logical_experts = 112
    pool = pool_module.CenterExpertPool(SimpleNamespace(protected_positions=1, suffix_experts=1), "cpu", 128, 8, 8)
    assert pool.reserve_triton_scratch(router)
    scratch = pool.triton_scratch[112]
    for count in (1, 4, 16, 8):
        pool.prepare(batch(list(range(0, count * 8 + 1, 8)), [7] * count))
        assert pool.reserve_triton_scratch(router)
        assert pool.triton_scratch[112] is scratch
        assert scratch[0].shape == (16, 112)
        assert scratch[1].shape == scratch[2].shape == (112,)


def test_deepseek_does_not_use_another_routers_scratch(pool_module, routing_runtime):
    router, _ = routing_runtime
    pool = pool_module.CenterExpertPool(SimpleNamespace(protected_positions=1, suffix_experts=1), "cpu", 64, 8, 8)
    assert pool.reserve_triton_scratch(router)
    router.num_logical_experts = 112
    assert pool.reserve_triton_scratch(router)
    pool.prepare(batch(list(range(0, 65, 8)), [7] * 8))
    logits = torch.zeros((8, 384))
    assert pool.select(router, logits, logits, None) is None


@pytest.mark.parametrize("use_triton", [False, True])
@pytest.mark.parametrize(
    "rank,bounds,contributors,restricted",
    [
        (0, [0, 4, 8], [True, False, False, False, False, False], [False, True, True, True, False, False]),
        (1, [0, 4], [False] * 6, [False] * 6),
    ],
)
def test_glm_sp_shards_mask_local_padding_and_join_vote_reduce(
    monkeypatch, pool_module, routing_runtime, rank, bounds, contributors, restricted, use_triton
):
    import sys

    router, context = routing_runtime
    router.num_logical_experts = 16
    router.scoring_func = "sigmoid"
    context.use_mega_moe = True
    context.moe_comm_method = SimpleNamespace(prepare_finalize=SimpleNamespace(replace_allreduce=True, num_tokens=4))
    ballots = []

    def reduce_votes(votes):
        ballots.append(votes)
        return votes

    def route(logits, weights, ids, suffix, *, contributors, restricted, hidden_states, reduce_votes):
        observed["path"] = "reference"
        observed["contributors"] = contributors.squeeze(-1).tolist()
        observed["restricted"] = restricted.squeeze(-1).tolist()
        reduce_votes(torch.zeros(logits.shape[-1], dtype=torch.int32))
        return weights, ids

    def fused(logits, roles, bias, raw, votes, suffix, scaling, **options):
        observed["path"] = "triton"
        assert options["scoring_func"] == "sigmoid"
        assert options["top_k"] == router.top_k and options["renormalize"]
        assert raw.data_ptr() == pool.triton_scratch[16][0].data_ptr()
        assert votes.data_ptr() == pool.triton_scratch[16][1].data_ptr()
        observed["contributors"] = (roles == pool_module.CONTRIBUTOR).tolist()
        observed["restricted"] = (roles == pool_module.RESTRICTED).tolist()
        options["reduce_votes"](votes)
        return options["native_weights"], options["native_ids"]

    observed = {}
    router._apply_glm_expert_pool = route
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_tensor_model_parallel_rank=lambda: rank, tensor_model_parallel_all_reduce=reduce_votes),
    )
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", SimpleNamespace(CUDAGraphMode=object()))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(get_forward_context=lambda: None))
    pool = pool_module.CenterExpertPool(SimpleNamespace(protected_positions=1, suffix_experts=1), "cpu", 16, 4, 2, glm=True)
    if not use_triton:
        router.num_expert_group = 2
    assert pool.reserve_triton_scratch(router) == use_triton
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.deepseek_expert_pool", SimpleNamespace(route_experts=fused)
    )
    pool.prepare(batch(bounds, [3] * (len(bounds) - 1)))
    logits = torch.zeros((6, 16))
    assert pool.select(router, logits, logits, None) is not None
    assert observed == {
        "path": "triton" if use_triton else "reference",
        "contributors": contributors,
        "restricted": restricted,
    }
    assert len(ballots) == 1
