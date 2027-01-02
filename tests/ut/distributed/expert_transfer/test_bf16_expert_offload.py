# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for unquantized, gated routed experts."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer import bf16_expert_offload as bf16
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import (
    ExpertOffloadManager,
    LayerOffloadBinding,
)
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import TorchExpertTransfer
from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy


class Native:
    quant_type = "bf16"

    def process_weights_after_loading(self, layer):
        for name in ("w13_weight", "w2_weight"):
            param = getattr(layer, name)
            param.data = param.data.transpose(-1, -2).contiguous()


def make_layer(e=7, k=2, h=16, i=8):
    layer = torch.nn.Module()
    layer.layer_name = "test.mlp.experts"
    layer.local_num_experts = e
    layer.top_k = k
    layer.moe_config = SimpleNamespace(
        num_experts=e,
        num_local_experts=e,
        experts_per_token=k,
        is_sequence_parallel=False,
        has_bias=False,
        hidden_dim=h,
        intermediate_size_per_partition=i,
        is_act_and_mul=True,
        device="cpu",
    )
    layer.activation = "silu"
    for name, shape in (("w13_weight", (e, 2 * i, h)), ("w2_weight", (e, h, i))):
        weights = torch.arange(e, dtype=torch.bfloat16).view(e, 1, 1).expand(shape).contiguous()
        setattr(layer, name, torch.nn.Parameter(weights, requires_grad=False))
    return layer


def make_binding(*, e=7, k=2, h=16, i=8, slots=3, **kwargs):
    layer = make_layer(e, k, h, i)
    bf16.validate_bf16_weights(layer)
    config = ExpertOffloadConfig(enabled=True, num_device_experts=slots)
    binding = LayerOffloadBinding(layer, Native(), config, adapter_cls=bf16.BF16ExpertAdapter, **kwargs)
    layer._expert_offload_binding = binding
    binding.initialize_storage(layer)
    manager = ExpertOffloadManager()
    manager.initialize(layer)
    manager.get_comm = lambda *_: None
    manager.prepare_cache_observation(1, has_prefill=False)
    return layer, binding, manager


@pytest.mark.parametrize("e,k,h,i,slots", [(7, 2, 16, 8, 3), (29, 4, 24, 11, 9)])
def test_binding_and_remap(e, k, h, i, slots):
    layer, binding, manager = make_binding(e=e, k=k, h=h, i=i, slots=slots)
    ids = torch.tensor([[0, *range(e - k + 1, e)]], dtype=torch.int32)
    weights = torch.ones(1, k, dtype=torch.float32)
    view, physical, actual, _ = binding.prepare(layer, ids, weights)
    assert actual is weights
    assert view.w13_weight.shape == (slots, h, 2 * i)
    assert view.w2_weight.shape == (slots, i, h)
    for tensor in (view.w13_weight, view.w2_weight):
        assert torch.equal(tensor[physical.long(), 0, 0].int(), ids)
    assert len(set(binding.slot_to_expert)) == slots
    for n in (slots // k, slots // k + 1):
        descriptor = SimpleNamespace(num_tokens=n, uniform_token_count=1)
        assert manager._supports_graph_descriptor(descriptor) == (n * k <= slots)


@pytest.mark.parametrize("which", ["shape", "type", "bias", "sequence", "activation", "hash", "count"])
def test_unsupported_layer(which):
    layer = make_layer()
    if which == "shape":
        layer.w2_weight = torch.nn.Parameter(layer.w2_weight.transpose(1, 2).contiguous())
    elif which == "type":
        layer.w13_weight = torch.nn.Parameter(layer.w13_weight.half())
    elif which == "bias":
        layer.moe_config.has_bias = True
    elif which == "sequence":
        layer.moe_config.is_sequence_parallel = True
    elif which == "activation":
        layer.activation = "gelu"
    elif which == "hash":
        layer.moe_config.has_hash_routing = True
    else:
        layer.moe_config.num_experts += 1
    with pytest.raises(ValueError):
        bf16.validate_bf16_weights(layer)


@pytest.mark.parametrize("e,size,rows", [(128, 6, 42), (128, 3, 42), (256, 4, 256), (256, 2, 256)])
def test_pinned_bins(e, size, rows):
    adapter = bf16.BF16ExpertAdapter(make_layer(), Native())
    assert adapter.host_chunk_size(e, size << 20) == rows


class LastResident:
    requires_router_scores = False

    def __init__(self):
        self.rows = []

    def observe(self, layer_idx, topk_ids, router_scores=None):
        self.rows.append((topk_ids, router_scores))
        return set().union(*topk_ids)

    def choose_victims(self, layer_idx, slot_owner, protected, count):
        return [v for v in reversed(slot_owner.values()) if v not in protected][:count]

    def layer_step(self, layer_idx):
        return len(self.rows)


def test_default_and_injected_policy():
    _, default, _ = make_binding()
    assert isinstance(default.cache_policy, LRCExpertCachePolicy)
    assert default.transfer is TorchExpertTransfer
    assert default.topk_weights_cpu is not None
    policy = LastResident()
    layer, binding, _ = make_binding(cache_policy=policy)
    assert binding.topk_weights_cpu is None
    routes = torch.tensor([[0, 5], [6, 5]])
    view, ids, _, _ = binding.prepare(layer, routes)
    assert policy.rows == [([[0, 5]], None)]
    assert binding.slot_to_expert == (0, 6, 5)
    assert torch.equal(view.w2_weight[ids, 0, 0].long(), routes)
    assert default.cache_policy.layer_step(0) == 0


@pytest.mark.parametrize("graph", [False, True])
def test_injected_policy_requires_scores_before_observation(graph, native_runtime):
    policy = LastResident()
    policy.requires_router_scores = True
    layer, binding, _ = make_binding(cache_policy=policy)
    routes = torch.tensor([[0, 5]], dtype=torch.int32)
    with pytest.raises(ValueError, match="expert cache policy requires topk_weights"):
        if graph:
            binding.prepare_graph(routes)
        else:
            binding.prepare(layer, routes)
    assert policy.rows == []
    native_runtime.npu._launch_host_func.assert_not_called()


@pytest.mark.parametrize(
    "victims,reason",
    [
        ([0, 1], "invalid resident victims"),
        ([1, 1], "invalid resident victims"),
        ([1, 6], "invalid resident victims"),
        ([1], "invalid victim count: expected 2, got 1"),
        ([1, 2, 0], "invalid victim count: expected 2, got 3"),
    ],
)
def test_invalid_victims_never_reach_transfer(victims, reason):
    policy = LastResident()
    transfer = Mock()
    layer, binding, _ = make_binding(cache_policy=policy, transfer=transfer)
    with patch.object(policy, "choose_victims", return_value=victims), pytest.raises(ValueError, match=reason):
        binding.prepare(layer, torch.tensor([[0, 5], [5, 6]]))
    transfer.copy_experts.assert_not_called()
    assert binding.slot_to_expert == (0, 1, 2)


def test_custom_transfer_resident_and_full_pool():
    transfer = Mock(wraps=TorchExpertTransfer)
    layer, binding, manager = make_binding(transfer=transfer)
    _, ids, _, _ = binding.prepare(layer, torch.tensor([[0, 5]]), torch.ones(1, 2))
    slot = int(ids[0, 1])
    assert transfer.copy_experts.call_args.args[3] == ((5, slot),)
    assert not transfer.copy_experts.call_args.kwargs
    stream = object()
    pool = manager.full_pool
    assert pool._load(binding, 0, stream=stream) == 4
    args, kwargs = transfer.copy_experts.call_args
    assert args[3] == tuple((i, i) for i in range(7) if i not in binding.slot_to_expert)
    assert kwargs["resident_weights"] is binding.resident
    assert kwargs["resident_loads"] == tuple(enumerate(binding.slot_to_expert))
    assert kwargs["stream"] is stream
    for tensor in pool.buffers[0].values():
        assert tensor[:, 0, 0].tolist() == list(range(7))
    assert pool._load(binding, 0) == 0
    assert transfer.copy_experts.call_count == 2


@pytest.mark.parametrize("full_pool", [False, True])
def test_transfer_error_does_not_publish_new_ownership(full_pool):
    transfer = Mock()
    transfer.copy_experts.side_effect = RuntimeError("transfer failed")
    _, binding, manager = make_binding(transfer=transfer)
    before = binding.mapping.host_map.clone()
    pool = manager.full_pool
    pool.owners[0] = object()
    with pytest.raises(RuntimeError, match="transfer failed"):
        if full_pool:
            pool._load(binding, 0)
        else:
            binding.load_resident(*binding.plan_expert_loads({0, 6}))
    if full_pool:
        assert pool.owners[0] is None
    assert binding.slot_to_expert == (0, 1, 2)
    assert torch.equal(binding.mapping.host_map, before)


def test_graph_callback_uses_both_injected_strategies(native_runtime):
    transfer = Mock(wraps=TorchExpertTransfer)
    policy = LastResident()
    _, binding, _ = make_binding(cache_policy=policy, transfer=transfer)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    ids = binding.prepare_graph(torch.tensor([[1, 6]], dtype=torch.int32))
    assert policy.rows == [([[1, 6]], None)]
    assert transfer.copy_experts.call_args.args[3] == ((6, 2),)
    assert ids.tolist() == [[1, 2]]
    assert binding.resident["w2_weight"][2, 0, 0] == 6
