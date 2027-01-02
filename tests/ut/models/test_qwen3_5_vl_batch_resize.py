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
"""Tests for batched device-side resize of Qwen3.5-VL images."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.models.qwen3_5_vl import _AscendVLPreprocessMixin

C, PS, TPS, MS = 3, 16, 1, 2


class _StubVLModel(_AscendVLPreprocessMixin):
    def __init__(self):
        self._c, self._ps, self._tps, self._ms = C, PS, TPS, MS
        self.visual = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)


def _make_input(hw_grid):
    """Build a flat uint8 payload from (h, w, gh, gw) tuples."""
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


def _reference_resize_and_patchify(image_input, grid_thw):
    """Original per-image implementation, kept as the numerical oracle."""
    flat = image_input["pixel_values"].float()
    hw_list = image_input["image_hw"].tolist()
    sizes = [C * h * w for h, w in hw_list]
    chunks = flat.split(sizes) if sizes else []
    patches = []
    for chunk, (h, w), (_, gh, gw) in zip(chunks, hw_list, grid_thw.tolist()):
        img = chunk.reshape(1, C, h, w)
        img = F.interpolate(img, size=[gh * PS, gw * PS], mode="bicubic", align_corners=False, antialias=True)
        img = img.clamp(0, 255).round().squeeze(0)
        x = img.reshape(C, gh // MS, MS, PS, gw // MS, MS, PS)
        x = x.permute(1, 4, 2, 5, 0, 3, 6)
        x = x.unsqueeze(5).expand(-1, -1, -1, -1, -1, TPS, -1, -1)
        patches.append(x.reshape(gh * gw, C * TPS * PS * PS))
    if not patches:
        return flat.new_empty((0, C * TPS * PS * PS))
    return torch.cat(patches)


@pytest.mark.parametrize(
    "hw_grid",
    [
        [],
        [(56, 56, 4, 4)],
        [(56, 56, 4, 4)] * 4,
        [(28, 56, 2, 4), (56, 56, 4, 4), (28, 56, 2, 4)],
        [(28, 56, 2, 4)] * 2 + [(56, 56, 4, 4)] * 3 + [(112, 56, 8, 4)],
    ],
)
def test_resize_and_patchify_matches_per_image_reference(hw_grid):
    stub = _StubVLModel()
    image_input = _make_input(hw_grid)
    grid = image_input["image_grid_thw"]
    actual = stub._resize_and_patchify(image_input, grid)
    expected = _reference_resize_and_patchify(image_input, grid)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_same_shape_group_uses_one_interpolate_call(monkeypatch):
    stub = _StubVLModel()
    image_input = _make_input([(56, 56, 4, 4)] * 4 + [(28, 56, 2, 4)] * 2)
    calls = []
    orig = F.interpolate

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return orig(*args, **kwargs)

    monkeypatch.setattr("vllm_ascend.models.qwen3_5_vl.F.interpolate", counted)
    resized = stub._resize_images(image_input, image_input["image_grid_thw"])
    assert len(resized) == 6
    assert calls == [4, 2]  # one batched kernel per (H, W, rh, rw) group


def test_resize_uses_zero_copy_group_views(monkeypatch):
    """Grouping must slice the contiguous flat buffer directly, never torch.cat."""

    stub = _StubVLModel()
    image_input = _make_input([(56, 56, 4, 4)] * 4)

    def forbidden(*args, **kwargs):
        raise AssertionError("batched resize must not call torch.cat")

    monkeypatch.setattr("vllm_ascend.models.qwen3_5_vl.torch.cat", forbidden)
    resized = stub._resize_images(image_input, image_input["image_grid_thw"])
    assert len(resized) == 4


def test_resize_preserves_input_order_for_interleaved_groups():
    """Grouping must restore the original item order, not group order."""
    stub = _StubVLModel()
    hw_grid = [(28, 56, 2, 4), (56, 56, 4, 4), (28, 56, 2, 4), (56, 56, 4, 4)]
    image_input = _make_input(hw_grid)
    resized = stub._resize_images(image_input, image_input["image_grid_thw"])
    flat = image_input["pixel_values"].float()
    sizes = [C * h * w for h, w, _, _ in hw_grid]
    chunks = flat.split(sizes)
    for idx, (chunk, (h, w, _, _)) in enumerate(zip(chunks, hw_grid)):
        expected = (
            F.interpolate(
                chunk.reshape(1, C, h, w),
                size=[hw_grid[idx][2] * PS, hw_grid[idx][3] * PS],
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            .clamp(0, 255)
            .round()[0]
        )
        torch.testing.assert_close(resized[idx], expected, rtol=0, atol=0)
