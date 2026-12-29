#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""Tests for coalescing non-adjacent same-shape resize runs in Qwen3.5-VL."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import vllm_ascend.models.qwen3_5_vl as qwen3_5_vl
from vllm_ascend.models.qwen3_5_vl import _AscendVLPreprocessMixin

C, PS, TPS, MS = 3, 16, 1, 2


class _StubVLModel(_AscendVLPreprocessMixin):
    def __init__(self):
        self._c, self._ps, self._tps, self._ms = C, PS, TPS, MS
        self.visual = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)


def _make_input(hw_grid):
    torch.manual_seed(0)
    hw = [(h, w) for h, w, _, _ in hw_grid]
    grid = torch.tensor([[1, gh, gw] for _, _, gh, gw in hw_grid], dtype=torch.long)
    flat = (
        torch.cat([torch.randint(0, 256, (C * h * w,), dtype=torch.uint8) for h, w in hw])
        if hw
        else torch.zeros(0, dtype=torch.uint8)
    )
    return {
        "pixel_values": flat,
        "image_hw": torch.tensor(hw, dtype=torch.long),
        "image_grid_thw": grid,
    }


def _per_image_resize(image_input, grid_thw):
    flat = image_input["pixel_values"].float()
    hw_list = image_input["image_hw"].tolist()
    chunks = flat.split([C * h * w for h, w in hw_list]) if hw_list else []
    out = []
    for chunk, (h, w), (_, gh, gw) in zip(chunks, hw_list, grid_thw.tolist()):
        img = chunk.reshape(1, C, h, w)
        img = F.interpolate(img, [gh * PS, gw * PS], mode="bicubic", align_corners=False, antialias=True)
        out.append(img.clamp(0, 255).round().squeeze(0))
    return out


@pytest.mark.parametrize(
    "hw_grid",
    [
        [],
        [(32, 32, 2, 2)],
        [(32, 32, 2, 2), (64, 32, 4, 2)] * 2,
        [(32, 32, 2, 2), (64, 32, 4, 2), (32, 64, 2, 4), (64, 64, 4, 4)] * 2,
        [(32, 32, 2, 2)] * 3 + [(64, 32, 4, 2)] * 2 + [(32, 32, 2, 2)],
    ],
)
def test_coalesced_resize_matches_per_image_reference(hw_grid):
    stub = _StubVLModel()
    image_input = _make_input(hw_grid)
    grid = image_input["image_grid_thw"]
    actual = stub._resize_images(image_input, grid)
    expected = _per_image_resize(image_input, grid)
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_interleaved_runs_are_coalesced_into_one_interpolate_call(monkeypatch):
    stub = _StubVLModel()
    image_input = _make_input([(32, 32, 2, 2), (64, 32, 4, 2)] * 2)
    calls = []
    orig_interpolate = F.interpolate

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return orig_interpolate(*args, **kwargs)

    monkeypatch.setattr(qwen3_5_vl.F, "interpolate", counted)
    resized = stub._resize_images(image_input, image_input["image_grid_thw"])
    assert len(resized) == 4
    assert calls == [2, 2], calls


def test_large_gather_is_skipped_by_byte_budget(monkeypatch):
    stub = _StubVLModel()
    image_input = _make_input([(32, 32, 2, 2), (64, 32, 4, 2)] * 2)
    calls = []
    orig_interpolate = F.interpolate

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return orig_interpolate(*args, **kwargs)

    monkeypatch.setattr(qwen3_5_vl, "_MAX_RESIZE_GATHER_BYTES", 1)
    monkeypatch.setattr(qwen3_5_vl.F, "interpolate", counted)
    resized = stub._resize_images(image_input, image_input["image_grid_thw"])
    assert len(resized) == 4
    assert calls == [1, 1, 1, 1], calls


def test_large_downscale_is_skipped_by_ratio_budget(monkeypatch):
    # 144x144 -> 64x64 gives a 5.06x input/output ratio, above the 4x cap.
    stub = _StubVLModel()
    image_input = _make_input([(144, 144, 4, 4), (32, 32, 2, 2)] * 2)
    calls = []
    orig_interpolate = F.interpolate

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return orig_interpolate(*args, **kwargs)

    monkeypatch.setattr(qwen3_5_vl.F, "interpolate", counted)
    resized = stub._resize_images(image_input, image_input["image_grid_thw"])
    assert len(resized) == 4
    # The two 144x144 runs stay separate (ratio > 4x), while the two 32x32
    # runs are coalesced into one batched call.
    assert calls == [1, 2, 1], calls
