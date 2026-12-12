# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Level-2 sleep ownership of the DeepSeek-V4 DSA RoPE tables.

The tables live in the process-global ``rope_dsv4._ROPE_STATE`` cache; see
tests/ut/sleep_utils.py for the ownership contract these tests pin.
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from tests.ut.sleep_utils import buffer_is_visible, level2_discard, level2_restore, level2_save
from vllm_ascend.ops import rope_dsv4

_ROPE_GROUP = "sleep_ownership_test"


def _make_rope_emb(layername: str, base: int) -> rope_dsv4.ComplexExpRotaryEmbedding:
    vllm_config = SimpleNamespace(
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )
    with patch.object(rope_dsv4, "current_platform", SimpleNamespace(device_type="cpu")):
        return rope_dsv4.ComplexExpRotaryEmbedding(
            vllm_config=vllm_config,
            layername=layername,
            head_size=8,
            rotary_dim=8,
            max_position_embeddings=4,
            base=base,
            scaling_factor=1.0,
            beta_fast=7,
            beta_slow=2,
            rope_groups=[_ROPE_GROUP],
            is_neox_style=False,
        )


def test_dsv4_rope_tables_are_visible_to_the_sleep_backup() -> None:
    layername = "test.sleep.ownership.rope.0.attn"
    emb = _make_rope_emb(layername, base=12345)
    config_key, _ = rope_dsv4._ROPE_STATE.layer_info[layername]
    full_rope_cos, full_rope_sin = rope_dsv4._ROPE_STATE.full_rope_cache[config_key]

    model = nn.Module()
    model.rotary_emb = emb

    # The forward path reads the tables through the global cache, so the cached
    # tensors themselves have to be owned by the module tree.
    assert buffer_is_visible(model, full_rope_cos)
    assert buffer_is_visible(model, full_rope_sin)
    assert emb.get_buffer("full_rope_cos") is full_rope_cos
    assert emb.get_buffer("full_rope_sin") is full_rope_sin
    assert "full_rope_cos" not in emb.state_dict()
    assert "full_rope_sin" not in emb.state_dict()


def test_dsv4_rope_tables_survive_level2_sleep() -> None:
    base = 54321
    first_layer = "test.sleep.ownership.rope.1.attn"
    second_layer = "test.sleep.ownership.rope.2.attn"
    first = _make_rope_emb(first_layer, base=base)
    second = _make_rope_emb(second_layer, base=base)

    config_key, _ = rope_dsv4._ROPE_STATE.layer_info[first_layer]
    assert rope_dsv4._ROPE_STATE.layer_info[second_layer][0] == config_key
    full_rope_cos, full_rope_sin = rope_dsv4._ROPE_STATE.full_rope_cache[config_key]
    # Layers sharing one config key share the tables.
    assert second.get_buffer("full_rope_cos") is full_rope_cos

    model = nn.Module()
    model.rotary_emb = first
    model.rotary_emb_draft = second

    saved = level2_save(model)
    # Sharing means the level-2 backup holds a single entry per table.
    assert sum(name.endswith("full_rope_cos") for name in saved) == 1
    assert sum(name.endswith("full_rope_sin") for name in saved) == 1

    expected_cos = full_rope_cos.clone()
    expected_sin = full_rope_sin.clone()
    level2_discard(model)
    assert torch.isnan(full_rope_cos).all()
    level2_restore(model, saved)

    assert torch.equal(full_rope_cos, expected_cos)
    assert torch.equal(full_rope_sin, expected_sin)
