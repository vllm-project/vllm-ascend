#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import vllm_ascend.ops.rotary_embedding as rope

NUM_POSITIONS = 64
ROTARY_DIM = 64


def _make_cache(num_positions=NUM_POSITIONS, rotary_dim=ROTARY_DIM, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(num_positions, rotary_dim, generator=generator, dtype=torch.float32).to(torch.bfloat16)


def _make_owner(cos_sin_cache):
    owner = nn.Module()
    owner.register_buffer("cos_sin_cache", cos_sin_cache, persistent=False)
    return owner


def _register_interleaved(monkeypatch, cos_sin_cache):
    monkeypatch.setattr(rope, "_cos_cache", None)
    monkeypatch.setattr(rope, "_sin_cache", None)
    monkeypatch.setattr(rope, "_cos_sin_flat", None)
    rope._record_cos_and_sin_cache_interleaved(_make_owner(cos_sin_cache), cos_sin_cache)


class TestFlatRegistration:
    def test_flat_view_row_identity(self, monkeypatch):
        _register_interleaved(monkeypatch, _make_cache())
        assert rope._cos_sin_flat is not None
        assert torch.equal(rope._cos_cache, rope._cos_sin_flat[0::2])
        assert torch.equal(rope._sin_cache, rope._cos_sin_flat[1::2])

    def test_flat_shares_storage_with_half_tables(self, monkeypatch):
        _register_interleaved(monkeypatch, _make_cache())
        assert rope._cos_sin_flat.untyped_storage().data_ptr() == rope._cos_cache.untyped_storage().data_ptr()


class TestFlatGatherEquivalence:
    """The flat fast path must be bitwise identical to the legacy strided-view
    gather, which is exercised through the flat-is-None fallback branch."""

    def _gather(self, positions):
        return rope.get_cos_and_sin_mla(positions)

    def test_bitwise_equal_with_duplicates(self, monkeypatch):
        _register_interleaved(monkeypatch, _make_cache())
        positions = torch.tensor([0, 5, 5, 63, 7, 0], dtype=torch.int64)
        cos_fast, sin_fast = self._gather(positions)
        monkeypatch.setattr(rope, "_cos_sin_flat", None)
        cos_base, sin_base = self._gather(positions)
        assert torch.equal(cos_fast, cos_base)
        assert torch.equal(sin_fast, sin_base)
        assert cos_fast.shape == (6, 1, 1, ROTARY_DIM)
        assert cos_fast.dtype == torch.bfloat16

    def test_bitwise_equal_all_positions(self, monkeypatch):
        _register_interleaved(monkeypatch, _make_cache())
        positions = torch.arange(NUM_POSITIONS, dtype=torch.int64)
        cos_fast, sin_fast = self._gather(positions)
        monkeypatch.setattr(rope, "_cos_sin_flat", None)
        cos_base, sin_base = self._gather(positions)
        assert torch.equal(cos_fast, cos_base)
        assert torch.equal(sin_fast, sin_base)

    def test_bitwise_equal_empty_positions(self, monkeypatch):
        _register_interleaved(monkeypatch, _make_cache())
        positions = torch.empty(0, dtype=torch.int64)
        cos_fast, sin_fast = self._gather(positions)
        monkeypatch.setattr(rope, "_cos_sin_flat", None)
        cos_base, sin_base = self._gather(positions)
        assert cos_fast.shape == (0, 1, 1, ROTARY_DIM)
        assert torch.equal(cos_fast, cos_base)
        assert torch.equal(sin_fast, sin_base)

    def test_bitwise_equal_boundary_position(self, monkeypatch):
        _register_interleaved(monkeypatch, _make_cache())
        positions = torch.tensor([NUM_POSITIONS - 1], dtype=torch.int64)
        cos_fast, sin_fast = self._gather(positions)
        monkeypatch.setattr(rope, "_cos_sin_flat", None)
        cos_base, sin_base = self._gather(positions)
        assert torch.equal(cos_fast, cos_base)
        assert torch.equal(sin_fast, sin_base)

    def test_use_cache_path_bitwise_equal(self, monkeypatch):
        _register_interleaved(monkeypatch, _make_cache())
        monkeypatch.setattr(rope, "_cos_mla", torch.zeros(NUM_POSITIONS, 1, 1, ROTARY_DIM, dtype=torch.bfloat16))
        monkeypatch.setattr(rope, "_sin_mla", torch.zeros(NUM_POSITIONS, 1, 1, ROTARY_DIM, dtype=torch.bfloat16))
        positions = torch.tensor([1, 2, 3], dtype=torch.int64)
        cos_fast = rope.get_cos_and_sin_mla(positions, use_cache=True)[0].clone()
        sin_fast = rope.get_cos_and_sin_mla(positions, use_cache=True)[1].clone()
        monkeypatch.setattr(rope, "_cos_sin_flat", None)
        cos_base = rope.get_cos_and_sin_mla(positions, use_cache=True)[0].clone()
        sin_base = rope.get_cos_and_sin_mla(positions, use_cache=True)[1].clone()
        assert torch.equal(cos_fast, cos_base)
        assert torch.equal(sin_fast, sin_base)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_draft_rope_writes_retained_buffers(monkeypatch, interleaved, dtype):
    monkeypatch.setattr(rope, "_cos_mla", None)
    _register_interleaved(monkeypatch, _make_cache())
    if not interleaved:
        rope._record_cos_and_sin_cache(_make_cache(seed=1), _make_cache(seed=2))
    cos = torch.zeros((4, 1, 1, ROTARY_DIM), dtype=dtype)
    sin = torch.zeros_like(cos)
    addresses = cos.data_ptr(), sin.data_ptr()
    for positions in (torch.tensor([0, 5, 5, 63]), torch.tensor([63, 9, 1, 0])):
        expected = rope.get_cos_and_sin_mla(positions)
        with patch.object(torch, "index_select", wraps=torch.index_select) as gather:
            direct = rope.try_gather_mla_rope_into(positions, cos, sin)
        assert (cos.data_ptr(), sin.data_ptr()) == addresses
        if dtype == torch.bfloat16:
            assert direct and torch.equal(cos, expected[0]) and torch.equal(sin, expected[1])
            assert [call.kwargs["out"].data_ptr() for call in gather.call_args_list] == list(addresses)
        else:
            assert not direct and not cos.any() and not sin.any()
            gather.assert_not_called()


class TestRegistrationOverride:
    def test_non_interleaved_overwrite_disables_fast_path(self, monkeypatch):
        _register_interleaved(monkeypatch, _make_cache())
        assert rope._cos_sin_flat is not None
        new_cos = torch.randn(NUM_POSITIONS, ROTARY_DIM).to(torch.bfloat16)
        new_sin = torch.randn(NUM_POSITIONS, ROTARY_DIM).to(torch.bfloat16)
        rope._record_cos_and_sin_cache(new_cos, new_sin)
        assert rope._cos_sin_flat is None
        assert rope._cos_cache is new_cos
        assert rope._sin_cache is new_sin

    def test_interleaved_registration_is_first_wins(self, monkeypatch):
        _register_interleaved(monkeypatch, _make_cache(seed=1))
        first_cache = rope._cos_cache
        second = _make_cache(seed=2)
        rope._record_cos_and_sin_cache_interleaved(_make_owner(second), second)
        assert rope._cos_cache is first_cache
