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
"""Tests for preallocated batched patchify of Qwen3.5-VL images."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen3_5_vl import _AscendVLPreprocessMixin

C, PS, MS = 3, 16, 2


class _StubVLModel(_AscendVLPreprocessMixin):
    def __init__(self, tps=1):
        self._c, self._ps, self._tps, self._ms = C, PS, tps, MS
        self.visual = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)


def _reference_patchify(resized, grids, tps):
    """Original per-image patchify + torch.cat, kept as the numerical oracle."""
    patch_dim = C * tps * PS * PS
    patches = []
    for img, (_, gh, gw) in zip(resized, grids):
        x = img.reshape(C, gh // MS, MS, PS, gw // MS, MS, PS)
        x = x.permute(1, 4, 2, 5, 0, 3, 6)
        x = x.unsqueeze(5).expand(-1, -1, -1, -1, -1, tps, -1, -1)
        patches.append(x.reshape(gh * gw, patch_dim))
    if not patches:
        return torch.empty((0, patch_dim), dtype=torch.float32)
    return torch.cat(patches)


@pytest.mark.parametrize("tps", [1, 2])
@pytest.mark.parametrize(
    "grids",
    [
        [],
        [(1, 4, 4)],
        [(1, 4, 4)] * 4,
        [(1, 4, 4), (1, 2, 4), (1, 4, 2), (1, 4, 4)],
        [(1, 8, 6), (1, 2, 2), (1, 8, 6)],
    ],
)
def test_patchify_matches_per_image_reference(tps, grids):
    torch.manual_seed(0)
    stub = _StubVLModel(tps=tps)
    resized = [torch.randint(0, 256, (C, gh * PS, gw * PS), dtype=torch.float32) for _, gh, gw in grids]
    grid_thw = torch.tensor(grids, dtype=torch.long).reshape(-1, 3)
    actual = stub._patchify_images(resized, grid_thw)
    expected = _reference_patchify(resized, grids, tps)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_patchify_writes_single_contiguous_buffer():
    """All images must land in one preallocated buffer, not per-image copies."""
    stub = _StubVLModel()
    grids = [(1, 4, 4), (1, 2, 4), (1, 4, 4)]
    resized = [torch.zeros((C, gh * PS, gw * PS), dtype=torch.float32) for _, gh, gw in grids]
    grid_thw = torch.tensor(grids, dtype=torch.long)
    out = stub._patchify_images(resized, grid_thw)
    assert out.is_contiguous()
    assert out.shape == (16 + 8 + 16, C * PS * PS)
