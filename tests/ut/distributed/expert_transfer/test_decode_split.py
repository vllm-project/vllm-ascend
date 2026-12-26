# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.expert_transfer import expert_offload_method, prefill_borrow
from vllm_ascend.distributed.expert_transfer.decode_groups import (
    DecodeSplitPlan,
    plan_borrow,
    plan_eager_split,
    plan_transfers,
)
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import TorchExpertTransfer
from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy
from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult


@pytest.mark.parametrize("count", [49, 80, 128])
def test_borrow_preserves_hits_and_loads_each_miss_once(count):
    resident = tuple(range(48))
    selected = set(range(20, count + 20))
    plan, extra = plan_borrow(resident, selected)
    assert plan.slots[20:] == resident[20:]
    assert [i for _, i in extra] == list(range(count - 48))
    assert sorted(e for e, _ in plan.loads + extra) == sorted(selected.difference(resident))
    assert set(plan.slots).union(e for e, _ in extra) == selected


@pytest.mark.parametrize(
    ("kind", "slots", "activation"), [("mxfp8", 2, "silu"), ("mxfp4", 128, "silu"), ("mxfp4", 2, "situ")]
)
def test_unsupported_layers_keep_grouped_decode(expert_factory, manager_factory, kind, slots, activation):
    layer, _ = expert_factory(kind, experts=129, slots=slots)
    binding = layer._expert_offload_binding
    binding.adapter.activation = activation
    manager = manager_factory(layer)
    binding.device = SimpleNamespace(type="npu")
    assert not prefill_borrow._supports_lists(binding)
    binding.device = torch.device("cpu")
    manager.prepare_cache_observation(2, has_prefill=False)
    ids = torch.tensor([[0, 1], [2, 3]])
    result = binding.prepare(layer, ids, torch.ones(2, 2), allow_split=True)
    if slots == 128:
        assert torch.equal(result[1], ids)
    else:
        assert isinstance(result, DecodeSplitPlan)


def test_unavailable_nz_views_leave_the_pool_untouched(expert_factory, manager_factory, monkeypatch):
    layer, _ = expert_factory()
    binding = layer._expert_offload_binding
    manager = manager_factory(layer)
    pool = manager.full_pool

    def unavailable(*args):
        raise RuntimeError("unsupported NZ descriptor")

    monkeypatch.setattr(prefill_borrow, "_supports_lists", lambda _: True)
    monkeypatch.setattr(prefill_borrow, "expert_lists", unavailable)
    prefill_borrow.prepare_borrow_weights([binding], pool.buffers[0])
    manager.prepare_cache_observation(2, has_prefill=False)
    ids = torch.tensor([[0, 1], [2, 3]])
    assert isinstance(binding.prepare(layer, ids, torch.ones(2, 2), allow_split=True), DecodeSplitPlan)
    assert pool.owners == [None, None]


@pytest.fixture
def borrow_layers(expert_factory, manager_factory, monkeypatch):
    layers = [expert_factory(experts=10, layer_name=str(i))[0] for i in range(3)]

    # CPU fixtures use ordinary strided tensors in place of packed NZ aliases.
    def cpu_lists(binding, weights, count):
        return {
            name + "_list": [x.transpose(0, 1) for x in tensor.unbind()[:count]] for name, tensor in weights.items()
        }

    monkeypatch.setattr(prefill_borrow, "_supports_lists", lambda _: True)
    monkeypatch.setattr(prefill_borrow, "expert_lists", cpu_lists)
    manager = manager_factory(*layers)
    pool = manager.full_pool
    first, second, target = (layer._expert_offload_binding for layer in layers)
    for binding in (first, second):
        pool.load_layer(binding)
    assert pool.owners == [first, second]
    manager.prepare_cache_observation(2, has_prefill=False)
    return manager, first, second, target, layers[2]


@pytest.mark.parametrize("guard", ["graph", "restricted_routes"])
def test_graph_and_restricted_routes_preserve_full_pool(borrow_layers, guard):
    manager, first, second, target, layer = borrow_layers
    if guard == "graph":
        manager.graph_streams.add(object())
    else:
        target._uses_dspark_expert_pool = True
    ids = torch.tensor([[1, 2], [3, 4]])
    plan = target.prepare(layer, ids, torch.ones(2, 2), allow_split=True)
    assert isinstance(plan, DecodeSplitPlan)
    assert manager.full_pool.owners == [first, second]


def test_failed_borrow_invalidates_only_scratch_and_propagates(borrow_layers, monkeypatch):
    manager, _, second, target, layer = borrow_layers
    pool = manager.full_pool

    def fail_copy(*args, **kwargs):
        assert pool.owners == [None, second]
        raise RuntimeError("copy failed")

    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", fail_copy)
    with pytest.raises(RuntimeError, match="copy failed"):
        target.prepare(layer, torch.tensor([[1, 2], [3, 4]]), torch.ones(2, 2), allow_split=True)
    assert target.slot_to_expert == (0, 1)
    assert pool.owners == [None, second]


def test_borrow_reuses_only_first_pool_prefix(borrow_layers):
    manager, first, second, target, layer = borrow_layers
    pool = manager.full_pool
    reference = target.adapter.load_experts(target.host_store, range(10), "cpu")
    weights = torch.ones(2, 2)
    for routes in ([[1, 2], [3, 4]], [[1, 3], [5, 3]]):
        ids = torch.tensor(routes)
        view, mapped, actual, _ = target.prepare(layer, ids, weights, allow_split=True)
        assert actual is weights
        assert pool.owners == [None, second]
        assert view.scheme.use_expert_weight_list
        assert not target.adapter.quant_scheme.use_expert_weight_list
        assert view.w13_weight_list[2].data_ptr() == pool.buffers[0]["w13_weight"].data_ptr()
        assert manager.get_comm.call_args.args[-1] == ids.unique().numel()
        for name, tensor in reference.items():
            weights_list = getattr(view, name + "_list")
            torch.testing.assert_close(torch.stack(weights_list).transpose(1, 2).float()[mapped], tensor.float()[ids])
        assert target.mapping.host_map[list(target.slot_to_expert)].tolist() == [0, 1]
        assert (target.mapping.host_map >= 0).sum() == 2
    assert target.lrc.layer_step(0) == 4
    assert pool.load_layer(second)[1] == 0
    manager.has_prefill = True
    assert pool.load_layer(first)[1] == first.num_experts - first.num_slots


@pytest.mark.parametrize(("observed", "count"), [(0, 4), (1, 4), (65, 129)])
def test_borrow_skips_unobserved_padded_and_oversized_routes(expert_factory, manager_factory, observed, count):
    layer, _ = expert_factory(experts=135, slots=48 if count > 4 else 2)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.borrow_weights = object()  # Borrowing would fail if this gate were bypassed.
    manager.prepare_cache_observation(observed, has_prefill=False)
    ids = torch.arange(count + count % 2).remainder(count).view(-1, 2)
    assert isinstance(binding.prepare(layer, ids, torch.ones_like(ids).float(), allow_split=True), DecodeSplitPlan)


def test_split_protects_near_use_then_breaks_ties_by_lrc():
    policy = LRCExpertCachePolicy(1, 8, 4, 2)
    policy.observe(0, [[1, 2], [1, 2], [1, 4]])
    # 3 is colder but needed next. Of 1 and 2, evict the less popular 2.
    first, _ = plan_transfers((0, 1, 2, 3), [{0, 4}, {3, 4}], policy)
    assert first.loads == ((4, 2),)
    assert policy.layer_step(0) == 3


def test_eager_split_limits_passes_and_repeated_loads():
    policy = LRCExpertCachePolicy(1, 12, 2, 2)
    rows = [[i, i + 1] for i in range(5)]
    assert plan_eager_split(rows[:4], (0, 1), policy, 10) is not None
    assert plan_eager_split(rows, (0, 1), policy, 10) is None
    # Only two distinct misses, but reloading 0 and 1 reaches the full-pool budget.
    assert plan_eager_split([[2, 3], [0, 1]], (0, 1), policy, 4) is None


@pytest.mark.parametrize(("tail", "sizes"), [([2, 3], [1, 3]), ([4, 5], [1, 2, 1])])
def test_eager_split_executes_original_routes_and_row_metadata(
    expert_factory, manager_factory, monkeypatch, tail, sizes
):
    layer, _ = expert_factory(experts=12)
    manager = manager_factory(layer)
    manager.prepare_cache_observation(4, has_prefill=False)
    binding = layer._expert_offload_binding
    reference = binding.adapter.load_experts(binding.host_store, range(binding.num_experts), "cpu")
    layer.ascend_pertoken_scale = torch.arange(4)
    layer.ascend_mc2_mask = torch.tensor([True, False, False, True])
    ids = torch.tensor([[0, 1], [2, 3], [2, 3], tail])
    hidden = torch.arange(8).view(4, 2)
    weights = torch.arange(8, dtype=torch.float32).view(4, 2)
    calls = []

    def apply(layer, x, topk_weights, topk_ids, **_kwargs):
        logical_ids = torch.tensor(binding.slot_to_expert)[topk_ids]
        for name in binding.adapter.output_names:
            torch.testing.assert_close(getattr(layer, name)[topk_ids].float(), reference[name][logical_ids].float())
        calls.append((x, topk_weights, logical_ids, layer.ascend_pertoken_scale, layer.ascend_mc2_mask))
        return FusedExpertsResult(routed_out=logical_ids + x)

    original_comm = object()
    context = SimpleNamespace(moe_comm_method=original_comm)
    monkeypatch.setattr(expert_offload_method, "_EXTRA_CTX", context)
    method = object.__new__(expert_offload_method.ExpertOffloadMoEMethod)
    method.quant_method = SimpleNamespace(apply=apply)

    result = method.apply(layer, hidden, weights, ids)

    assert binding.lrc.layer_step(0) == 4
    assert context.moe_comm_method is original_comm
    assert [call[0].size(0) for call in calls] == sizes
    for actual, expected in zip(
        zip(*calls), (hidden, weights, ids, layer.ascend_pertoken_scale, layer.ascend_mc2_mask)
    ):
        torch.testing.assert_close(torch.cat(actual), expected)
    torch.testing.assert_close(result.routed_out, ids + hidden)
