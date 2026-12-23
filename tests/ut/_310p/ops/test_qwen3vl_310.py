# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""310P Qwen3-VL vision rot_pos_emb: synchronous H2D and per-image repeat."""

import torch

from vllm_ascend._310p.ops.qwen3vl_310 import rot_pos_emb_310


class _FakeRotaryPosEmb:
    """A table where row ``i`` is ``[i, i, i, i]`` so selections are readable."""

    def __init__(self, table_size: int):
        self.table = torch.arange(table_size, dtype=torch.float32).reshape(table_size, 1).repeat(1, 4)

    def get_cos_sin(self, length: int):
        return self.table[:length], -self.table[:length]


class _FakeVisionModel:
    """Stand-in for the vision model: upstream id layout, CPU device."""

    device = torch.device("cpu")
    spatial_merge_size = 2
    rotary_pos_emb = _FakeRotaryPosEmb(table_size=64)

    @staticmethod
    def rot_pos_ids(h: int, w: int, spatial_merge_size: int):
        # Mirror the upstream merged (h, w) id pairs, flattened.
        hpos = torch.arange(h).reshape(h, 1).repeat(1, w // spatial_merge_size)
        hpos = hpos.reshape(h // spatial_merge_size, spatial_merge_size, -1).permute(0, 2, 1).reshape(-1)
        wpos = torch.arange(w).reshape(1, w).repeat(h // spatial_merge_size, 1)
        wpos = wpos.reshape(h // spatial_merge_size, spatial_merge_size, -1).permute(0, 2, 1).reshape(-1)
        return torch.stack([hpos, wpos], dim=-1)


def _make_model() -> _FakeVisionModel:
    return _FakeVisionModel()


def test_rot_pos_emb_single_image_copies_synchronously() -> None:
    model = _make_model()
    grid_thw = [[1, 4, 4]]
    pos_ids = torch.cat([model.rot_pos_ids(4, 4, 2)], dim=0)

    cos, sin = rot_pos_emb_310(model, grid_thw)

    assert cos.shape == (pos_ids.shape[0], 8)
    assert torch.equal(cos, model.rotary_pos_emb.table[pos_ids].flatten(1))
    assert torch.equal(sin, -cos)


def test_rot_pos_emb_repeats_tiled_images_and_reads_max_grid() -> None:
    model = _make_model()
    # A t=3 tiled image contributes 3 copies of its grid; the cos/sin table is
    # sized by max(h, w) = 4 even though the other image only needs 2.
    grid_thw = [[3, 2, 2], [1, 4, 4]]
    tiled = model.rot_pos_ids(2, 2, 2)
    pos_ids = torch.cat([tiled.repeat(3, 1), model.rot_pos_ids(4, 4, 2)], dim=0)

    cos, sin = rot_pos_emb_310(model, grid_thw)

    assert cos.shape == (pos_ids.shape[0], 8)
    assert torch.equal(cos, model.rotary_pos_emb.table[pos_ids].flatten(1))
    assert torch.equal(sin, -cos)
