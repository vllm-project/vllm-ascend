# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
from __future__ import annotations

import torch
import torch.nn as nn

import vllm_ascend.ops.rotary_embedding as rope

NUM_POSITIONS = 64
ROTARY_DIM = 64


def _cache(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        NUM_POSITIONS,
        ROTARY_DIM,
        generator=generator,
        dtype=torch.float32,
    ).to(torch.bfloat16)


def _register_interleaved(monkeypatch):
    monkeypatch.setattr(rope, "_cos_cache", None)
    monkeypatch.setattr(rope, "_sin_cache", None)
    monkeypatch.setattr(rope, "_cos_sin_flat", None)
    cache = _cache()
    owner = nn.Module()
    owner.register_buffer("cos_sin_cache", cache, persistent=False)
    rope._record_cos_and_sin_cache_interleaved(owner, cache)
    return cache


def test_clamp_rope_positions_maps_tail_to_last_declared_row():
    positions = torch.tensor([0, 62, 63, 64, 70], dtype=torch.int64)
    clamped = rope.clamp_rope_positions(positions, NUM_POSITIONS)

    assert clamped.tolist() == [0, 62, 63, 63, 63]
    # The caller's position tensor (used for causal masks and KV addressing)
    # must not be modified in place.
    assert positions.tolist() == [0, 62, 63, 64, 70]


def test_mla_rope_gather_keeps_in_range_and_clamps_tail(monkeypatch):
    _register_interleaved(monkeypatch)
    positions = torch.tensor([0, 7, NUM_POSITIONS - 1, NUM_POSITIONS, NUM_POSITIONS + 5], dtype=torch.int64)
    expected_positions = torch.tensor([0, 7, NUM_POSITIONS - 1, NUM_POSITIONS - 1, NUM_POSITIONS - 1])

    cos, sin = rope.get_cos_and_sin_mla(positions)
    expected_cos, expected_sin = rope.get_cos_and_sin_mla(expected_positions)

    assert torch.equal(cos, expected_cos)
    assert torch.equal(sin, expected_sin)


def test_mla_rope_gather_contiguous_cache_also_clamps(monkeypatch):
    monkeypatch.setattr(rope, "_cos_sin_flat", None)
    monkeypatch.setattr(rope, "_cos_cache", _cache(1))
    monkeypatch.setattr(rope, "_sin_cache", _cache(2))
    positions = torch.tensor([3, NUM_POSITIONS + 2], dtype=torch.int64)
    expected_positions = torch.tensor([3, NUM_POSITIONS - 1])

    cos, sin = rope.get_cos_and_sin_mla(positions)
    expected_cos, expected_sin = rope.get_cos_and_sin_mla(expected_positions)

    assert torch.equal(cos, expected_cos)
    assert torch.equal(sin, expected_sin)


def test_try_gather_mla_rope_into_clamps_tail(monkeypatch):
    _register_interleaved(monkeypatch)
    positions = torch.tensor([2, NUM_POSITIONS + 3], dtype=torch.int64)
    expected_positions = torch.tensor([2, NUM_POSITIONS - 1])
    cos = torch.empty(2, 1, 1, ROTARY_DIM, dtype=torch.bfloat16)
    sin = torch.empty(2, 1, 1, ROTARY_DIM, dtype=torch.bfloat16)

    assert rope.try_gather_mla_rope_into(positions, cos, sin)

    expected_cos, expected_sin = rope.get_cos_and_sin_mla(expected_positions)
    assert torch.equal(cos, expected_cos)
    assert torch.equal(sin, expected_sin)


def test_update_cos_sin_clamps_tail_positions(monkeypatch):
    cache = _cache(3)
    monkeypatch.setattr(rope, "_cos_sin_cache", cache)
    monkeypatch.setattr(rope, "_cos", torch.zeros(1, 4, 1, ROTARY_DIM, dtype=torch.bfloat16))
    monkeypatch.setattr(rope, "_sin", torch.zeros(1, 4, 1, ROTARY_DIM, dtype=torch.bfloat16))
    positions = torch.tensor([1, 4, NUM_POSITIONS, NUM_POSITIONS + 9], dtype=torch.int64)

    rope.update_cos_sin(positions)

    clamped = rope.clamp_rope_positions(positions, cache.shape[0])
    half = ROTARY_DIM // 2
    rows = cache[clamped]
    expected_cos = rows[:, :half].repeat(1, 2).view(4, 1, 1, ROTARY_DIM).permute(1, 0, 2, 3)
    expected_sin = rows[:, half:].repeat(1, 2).view(4, 1, 1, ROTARY_DIM).permute(1, 0, 2, 3)
    assert torch.equal(rope._cos[:, :4], expected_cos)
    assert torch.equal(rope._sin[:, :4], expected_sin)
