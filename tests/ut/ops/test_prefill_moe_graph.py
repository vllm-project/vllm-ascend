from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware_profile import MoECommPolicy
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.prefill_graph import PrefillMoEGraphs, graph_pool_slack, prefill_moe_graph_sizes
from vllm_ascend.quantization.quant_type import QuantType


def configuration():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            enforce_eager=True,
            hf_text_config=DeepseekV41Config(text_config={"model_type": "deepseek_v41_text", "sliding_window": 128}),
        ),
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=4,
            data_parallel_size=2,
            use_ubatching=False,
            enable_eplb=False,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        lora_config=None,
    )


def test_memory_budget_counts_private_reserved_slack_only_once():
    segments = [
        dict(device=0, segment_pool_id=[0, 0], total_size=1000, allocated_size=800),
        dict(device=0, segment_pool_id=[0, 1], total_size=900, allocated_size=300),
        dict(device=0, segment_pool_id=[0, 1], total_size=200, allocated_size=100),
        dict(device=1, segment_pool_id=[0, 2], total_size=500, allocated_size=50),
    ]
    assert graph_pool_slack(segments, 0) == 700
    assert graph_pool_slack(segments, 1) == 450


@pytest.mark.parametrize(
    "section,key,value,expected",
    [
        ("parallel_config", "prefill_context_parallel_size", 4, (1024, 128)),
        ("parallel_config", "prefill_context_parallel_size", 1, ()),
        ("parallel_config", "tensor_parallel_size", 2, ()),
        ("parallel_config", "use_ubatching", True, ()),
        ("parallel_config", "enable_eplb", True, ()),
        ("cache_config", "swa_bounded_replay", False, ()),
        ("model_config", "enforce_eager", False, ()),
        ("scheduler_config", "max_num_batched_tokens", 8192, ()),
    ],
)
def test_only_bounded_supported_prefill_shapes(section, key, value, expected):
    config = configuration()
    setattr(getattr(config, section), key, value)
    with (
        patch(
            "vllm_ascend.ops.fused_moe.prefill_graph.get_ascend_config",
            return_value=SimpleNamespace(multistream_overlap_shared_expert=False),
        ),
        patch(
            "vllm_ascend.ops.fused_moe.prefill_graph.get_current_hardware_profile",
            return_value=SimpleNamespace(moe_comm_policy=MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY),
        ),
    ):
        assert prefill_moe_graph_sizes(config) == expected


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
        assert torch.count_nonzero(cache.buffers[key][0][3:]) == 0
        assert torch.count_nonzero(cache.buffers[key][1][3:]) == 0
        assert torch.count_nonzero(cache.buffers[key][2][3:]) == 0
        assert returned_milestones is not milestones
        assert full.data_ptr() != scratch.data_ptr()
