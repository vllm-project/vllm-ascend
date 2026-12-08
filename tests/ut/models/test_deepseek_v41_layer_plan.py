# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# ruff: noqa: E402

from types import SimpleNamespace

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

import torch
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

from vllm_ascend.models.deepseek_v41.model import (
    DeepseekV41SharedAttentionState,
    build_layer_plan,
    build_prefill_moe_graph_plan,
)


@pytest.fixture
def text_config() -> DeepseekV41Config:
    return DeepseekV41Config(
        text_config={
            "num_hidden_layers": 40,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "candidate_source_layer_id": 20,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
            "index_topk": 512,
            "engram_layer_ids": [1, 14],
            "sliding_window": 128,
        }
    )


def test_builds_expected_source_groups(text_config: DeepseekV41Config):
    topology = build_layer_plan(text_config)

    assert topology.kv_consumers(2) == tuple(range(2, 8))
    assert topology.kv_consumers(8) == tuple(range(8, 14))
    assert topology.kv_consumers(14) == tuple(range(14, 20))
    assert topology.kv_consumers(20) == tuple(range(20, 40))

    assert topology.index_consumers(20) == tuple(range(20, 24))
    assert topology.index_consumers(24) == tuple(range(24, 28))
    assert topology.index_consumers(36) == tuple(range(36, 40))


def test_layer_26_resolves_layer_20_kv_and_layer_24_index(text_config: DeepseekV41Config):
    topology = build_layer_plan(text_config)
    role = topology.layer(26)
    assert role.kv_source_layer == 20
    assert role.index_source_layer == 24
    assert topology.candidate_source_layer_id == 20
    assert role.compress_ratio == 1
    assert role.uses_candidate_filter


def test_source_roles_and_engram_slots(text_config: DeepseekV41Config):
    topology = build_layer_plan(text_config)

    assert topology.layer(2).is_kv_source
    assert topology.layer(2).is_index_source
    assert topology.layer(20).is_candidate_source
    assert topology.layer(1).engram_slot == 0
    assert topology.layer(14).engram_slot == 1
    assert topology.layer(0).kv_source_layer is None


def test_prefill_graph_plan_comes_from_v41_adapter(text_config: DeepseekV41Config):
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=4),
    )
    assert build_prefill_moe_graph_plan(text_config, vllm_config) == ((1024, 128), 20)
    vllm_config.scheduler_config.max_num_batched_tokens = 8192
    assert build_prefill_moe_graph_plan(text_config, vllm_config) == ((), 20)
    text_config.kv_source_layer_ids = []
    assert build_prefill_moe_graph_plan(text_config, vllm_config) == ((), -1)


def test_shared_state_resets_sparse_attention_metadata():
    topk_indices = torch.zeros((4, 1, 512), dtype=torch.int32)
    candidates = torch.zeros((4, 1, 16), dtype=torch.int32)
    state = DeepseekV41SharedAttentionState(topk_indices, candidates)

    state.reset()

    assert state.topk_indices is topk_indices
    assert state.candidates is candidates
