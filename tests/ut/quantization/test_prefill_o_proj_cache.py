# SPDX-License-Identifier: Apache-2.0
"""Persistent PCP O-projection buffers must retain layer ownership and reload semantics."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.weight_switch import ParallelOProjection, WeightSwitchConfig, WeightSwitchGatherSpec, WeightSwitchMixin


class LinearMethod(WeightSwitchMixin):
    supports_weight_switch = True
    weight_switch_gather_specs = (WeightSwitchGatherSpec("weight", gather_dim=1),)

    def __init__(self):
        self.gathers = 0

    def all_gather_weight(self, state, config):
        self.gathers += 1
        part = state.gather_parts["weight"]
        part.full_tensor.copy_(part.local_tensor.repeat(1, config.world_size))


def projection(value, pool, *, cache=True):
    layer = torch.nn.Module()
    layer.input_size, layer.input_size_per_partition = 4, 2
    layer.output_size = layer.output_size_per_partition = 3
    layer.weight = torch.nn.Parameter(torch.full((3, 2), float(value)), requires_grad=False)
    layer.quant_method = LinearMethod()
    group = SimpleNamespace(world_size=2, rank_in_group=0)
    obj = ParallelOProjection(
        4,
        layer,
        config=WeightSwitchConfig.from_group(group, shard_axis="input"),
        tp_group=group,
        pool=pool,
        pool_key="same-shape",
        project_full=lambda x, y: y,
        decode_sharded=False,
    )
    obj.enabled = True
    obj.cache_full_weights = cache
    obj.enable()
    return obj


def consume(obj, value):
    with obj.batch(needs_global_metadata=True, has_prefill=True):
        obj.all_gather_weights()
        with obj.use_full_weights():
            torch.testing.assert_close(obj.o_proj.weight, torch.full((3, 4), float(value)))
    torch.testing.assert_close(obj.o_proj.weight, torch.full((3, 2), float(value)))


def test_cached_weights_are_owned_by_each_layer():
    pool = {}
    first, second = projection(1, pool), projection(2, pool)
    for _ in range(3):
        consume(first, 1)
        consume(second, 2)
    assert first.o_proj.quant_method.gathers == second.o_proj.quant_method.gathers == 1


def test_reload_loader_invalidates_and_refreshes_cached_weights():
    obj = projection(1, {})
    consume(obj, 1)
    obj.o_proj.weight.weight_loader(obj.o_proj.weight, torch.full((3, 2), 7.0))
    assert not obj._full_weights_cached
    consume(obj, 7)
    assert obj.o_proj.quant_method.gathers == 2


def test_custom_loader_keeps_arguments_and_return_value():
    obj = projection(1, {})
    loader = Mock(return_value="loaded")
    obj.o_proj.weight.weight_loader = loader
    obj._install_cache_invalidation()
    obj._full_weights_cached = True
    assert obj.o_proj.weight.weight_loader("tensor", shard_id=3) == "loaded"
    loader.assert_called_once_with("tensor", shard_id=3)
    assert not obj._full_weights_cached


def test_default_shared_pool_still_gathers_every_call():
    obj = projection(1, {}, cache=False)
    consume(obj, 1)
    consume(obj, 1)
    assert obj.o_proj.quant_method.gathers == 2


def test_failed_first_gather_is_not_cached():
    obj = projection(1, {})
    method = obj.o_proj.quant_method
    original = method.all_gather_weight
    method.all_gather_weight = Mock(side_effect=RuntimeError("failed collective"))
    with (
        obj.batch(needs_global_metadata=True, has_prefill=True),
        pytest.raises(RuntimeError, match="failed collective"),
    ):
        obj.all_gather_weights()
    assert not obj._full_weights_cached
    method.all_gather_weight = original
    consume(obj, 1)


def test_failed_wait_does_not_publish_the_cache():
    obj = projection(1, {})
    state = obj._weight_switch_states[0][2]

    def gather(state, config):
        state.handles.append(Mock(wait=Mock(side_effect=RuntimeError("wait failed"))))

    obj.o_proj.quant_method.all_gather_weight = gather
    with (
        obj.batch(needs_global_metadata=True, has_prefill=True),
        pytest.raises(RuntimeError, match="wait failed"),
    ):
        obj.all_gather_weights()
    assert not obj._full_weights_cached
    assert not state.handles


@pytest.mark.parametrize("blocked", ["sleep", "transfer"])
def test_online_transfer_and_sleep_keep_shared_buffers(blocked):
    from unittest.mock import patch

    obj = projection(1, {})
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(),
        model_config=SimpleNamespace(enforce_eager=True, enable_sleep_mode=blocked == "sleep"),
        weight_transfer_config=object() if blocked == "transfer" else None,
    )
    # The checkpoint partition was already prepared for this test instance.
    obj._load_prepared = True
    with patch("vllm_ascend.ops.fused_moe.prefill_graph.prefill_moe_graph_sizes", return_value=(1024, 128)):
        obj.prepare_weight_load(config)
    assert not obj.cache_full_weights
