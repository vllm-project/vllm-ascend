# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware_profile import MoECommPolicy
from vllm_ascend.ops.fused_moe import prefill_graph
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.prefill_graph import PrefillMoEGraphs, prefill_moe_graph_sizes, run_prefill_moe_graph
from vllm_ascend.quantization.quant_type import QuantType


def test_prefill_moe_graph_sizes_guards(monkeypatch):
    no_plan = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True), parallel_config=SimpleNamespace())
    assert prefill_moe_graph_sizes(no_plan) == ()

    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True, prefill_moe_graph_plan=((1024, 128), 20)),
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=4, data_parallel_size=2),
    )
    ascend_cfg = SimpleNamespace(
        multistream_overlap_shared_expert=False,
        rl_config=SimpleNamespace(enabled=True, sleep_mode_extra_cleanup=False),
    )
    monkeypatch.setattr(prefill_graph, "get_ascend_config", lambda: ascend_cfg)
    monkeypatch.setattr(
        prefill_graph,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(moe_comm_policy=MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY),
    )
    assert prefill_moe_graph_sizes(config) == (1024, 128)
    ascend_cfg.rl_config.sleep_mode_extra_cleanup = True
    assert prefill_moe_graph_sizes(config) == ()


def test_replay_clears_idle_padding_and_returns_owned_outputs_and_milestones():
    cache = PrefillMoEGraphs.__new__(PrefillMoEGraphs)
    cache.sizes, cache.cut, cache.buffers = (1024, 128), 20, {}
    layer = SimpleNamespace(
        layer_name="language_model.model.layers.21.mlp.experts",
        quant_type=QuantType.W4A8,
        router=SimpleNamespace(eplb_state=None),
    )
    key = (128, torch.bfloat16, torch.float32, torch.int64)
    scratch = torch.zeros(128, 4, dtype=torch.bfloat16)
    milestones = RoutedMoEMilestones()
    graph = SimpleNamespace(replay=lambda: scratch.copy_(cache.buffers[key][0] * 3))
    cache.graphs = {(layer.layer_name, key): (graph, (scratch, milestones))}
    with patch(
        "vllm_ascend.ops.fused_moe.prefill_graph._EXTRA_CTX",
        SimpleNamespace(
            max_tokens_across_dp=128,
            is_draft_model=False,
            moe_comm_type=MoECommType.ALLGATHER,
            in_profile_run=False,
        ),
    ):
        full, returned_milestones = cache.run(
            layer, torch.ones(128, 4, dtype=torch.bfloat16), torch.ones(128, 2), torch.arange(128)
        )
        short, _ = cache.run(layer, torch.full((3, 4), 2, dtype=torch.bfloat16), torch.zeros(3, 2), torch.arange(3))
        torch.testing.assert_close(full, torch.full_like(full, 3))
        torch.testing.assert_close(short, torch.full_like(short, 6))
        assert all(torch.count_nonzero(buf[3:]) == 0 for buf in cache.buffers[key] if buf is not None)
        assert returned_milestones is not milestones and full.data_ptr() != scratch.data_ptr()
        # A different dtype/ID signature was not profiled and must stay eager.
        assert cache.run(layer, torch.ones(3, 4), torch.ones(3, 2), None) is None
        assert len(cache.buffers) == len(cache.graphs) == 1


def test_capture_enables_super_kernel_optimize():
    cache = PrefillMoEGraphs.__new__(PrefillMoEGraphs)
    cache.sizes, cache.cut, cache.pool, cache.buffers, cache.graphs = (1024, 128), 20, object(), {}, {}
    out = torch.ones(128, 4, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        layer_name="language_model.model.layers.21.mlp.experts",
        quant_type=QuantType.W4A8,
        router=SimpleNamespace(eplb_state=None),
        _forward_with_preselected_comm=Mock(return_value=out),
    )
    graph = Mock()
    fake_npu = SimpleNamespace(
        synchronize=Mock(),
        NPUGraph=Mock(return_value=graph),
        graph=Mock(return_value=Mock(__enter__=Mock(), __exit__=Mock(return_value=False))),
    )
    ctx = SimpleNamespace(
        max_tokens_across_dp=128,
        is_draft_model=False,
        moe_comm_type=MoECommType.ALLGATHER,
        in_profile_run=True,
    )
    with (
        patch("vllm_ascend.ops.fused_moe.prefill_graph._EXTRA_CTX", ctx),
        patch.object(prefill_graph.torch, "npu", fake_npu, create=True),
    ):
        result = cache.run(layer, torch.ones(128, 4, dtype=torch.bfloat16), torch.ones(128, 2), torch.arange(128))
    torch.testing.assert_close(result, out)
    graph.super_kernel_optimize.assert_called_once_with(optimize_options={"dcci_after_kernel_end": [".*"]})
    graph.replay.assert_called_once_with()
    assert ctx.in_profile_run is True


def test_graph_cache_is_model_owned_even_with_a_shared_communicator():
    method, layer = Mock(), Mock()
    first, second = [SimpleNamespace(prefill_moe_graph_plan=((1024, 128), 20)) for _ in range(2)]
    with patch("vllm_ascend.ops.fused_moe.prefill_graph.PrefillMoEGraphs", side_effect=[Mock(), Mock()]) as factory:
        for owner in (first, first, second):
            run_prefill_moe_graph(method, owner, layer, None, None, None)
    assert factory.call_count == 2 and first._prefill_moe_graphs is not second._prefill_moe_graphs
    assert first._prefill_moe_graphs.run.call_count == 2 and second._prefill_moe_graphs.run.call_count == 1
