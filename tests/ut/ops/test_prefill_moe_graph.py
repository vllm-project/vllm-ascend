# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.prefill_graph import PrefillMoEGraphs, prefill_moe_graph_sizes
from vllm_ascend.quantization.quant_type import QuantType


def test_model_without_prefill_plan_stays_eager():
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        parallel_config=SimpleNamespace(),
    )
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
        assert torch.count_nonzero(cache.buffers[key][0][3:]) == 0
        assert torch.count_nonzero(cache.buffers[key][1][3:]) == 0
        ids_buf = cache.buffers[key][2]
        assert ids_buf is not None and torch.count_nonzero(ids_buf[3:]) == 0
        assert returned_milestones is not milestones
        assert full.data_ptr() != scratch.data_ptr()

        # A different dtype/ID signature was not profiled and must stay eager.
        assert cache.run(layer, torch.ones(3, 4), torch.ones(3, 2), None) is None
        assert len(cache.buffers) == len(cache.graphs) == 1
