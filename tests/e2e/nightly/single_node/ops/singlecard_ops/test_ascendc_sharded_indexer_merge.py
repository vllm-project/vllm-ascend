#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton import sharded_indexer
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

_SKIP_UNSUPPORTED_DEVICE = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Direct AscendC decode kernels are built only for A2/A3",
)


def _ref_merge_owner_cpu(
    packed: torch.Tensor, rows: int, world: int, owner: int, interleave: int, topk: int
) -> torch.Tensor:
    """Exact CPU reference for presorted owner-sharded Top-K merge."""
    p = packed.cpu().view(world, rows, topk, 2)
    out = torch.full((rows, 1, topk), -1, dtype=torch.int32)
    for r in range(rows):
        cands = []
        for w in range(world):
            ids = p[w, r, :, 0].tolist()
            scores = p[w, r, :, 1].contiguous().view(torch.float32).tolist()
            for gid, sc in zip(ids, scores):
                if gid >= 0 and sc == sc and abs(sc) < float("inf"):
                    sc_norm = 0.0 if sc == 0.0 else sc
                    cands.append((-sc_norm, gid, w))
        cands.sort()
        winners = cands[:topk]
        local_ids = []
        for _, gid, w in winners:
            if w == owner:
                blk = gid // interleave
                loc = (blk // world) * interleave + (gid - blk * interleave)
                local_ids.append(loc)
        if local_ids:
            out[r, 0, : len(local_ids)] = torch.tensor(local_ids, dtype=torch.int32)
    return out


@_SKIP_UNSUPPORTED_DEVICE
@pytest.mark.parametrize(
    "world,owner,interleave,rows,mode",
    [
        (1, 0, 128, 4, "uniform"),
        (3, 1, 64, 5, "uniform"),
        (8, 3, 1, 8, "skewed"),
        (16, 7, 128, 12, "uniform"),
        (16, 2, 128, 6, "ties"),
        (16, 5, 128, 4, "skewed"),
        (32, 15, 64, 4, "uniform"),
        (16, 0, 128, 0, "uniform"),
    ],
)
@torch.inference_mode()
def test_sharded_indexer_merge_owner_exact(world, owner, interleave, rows, mode):
    torch.manual_seed(7)
    topk = sharded_indexer.MAX_FUSED_TOPK
    packed = torch.empty((world * rows, topk, 2), dtype=torch.int32)
    for w in range(world):
        for r in range(rows):
            n_valid = topk if (r % 3 != 2) else (topk // 4)
            local_ids = torch.arange(n_valid, dtype=torch.int32) * 2
            blk = local_ids // interleave
            gids = local_ids + (blk * (world - 1) + w) * interleave
            if mode == "ties":
                scores = torch.full((n_valid,), 1.5 if (r % 2 == 0) else -0.0, dtype=torch.float32)
            elif mode == "skewed":
                base = 10.0 if w == (owner + 1) % world else 0.0
                scores = torch.randn(n_valid, dtype=torch.float32) + base
            else:
                scores = torch.randn(n_valid, dtype=torch.float32)
            # Sort descending by score, ascending by gid.
            order = sorted(range(n_valid), key=lambda i: (-float(scores[i].item()), int(gids[i].item())))
            ids_sorted = torch.full((topk,), -1, dtype=torch.int32)
            sc_sorted = torch.full((topk,), -float("inf"), dtype=torch.float32)
            if n_valid > 0:
                idx_t = torch.tensor(order, dtype=torch.long)
                ids_sorted[:n_valid] = gids[idx_t]
                sc_sorted[:n_valid] = scores[idx_t]
            packed[w * rows + r, :, 0] = ids_sorted
            packed[w * rows + r, :, 1] = sc_sorted.view(torch.int32)

    packed_npu = packed.npu()
    actual = sharded_indexer.merge_packed_candidates(
        packed_npu,
        rows,
        world,
        topk,
        local_rank=owner,
        interleave=interleave,
        presorted=True,
        owner_sharded=True,
    )
    expected = _ref_merge_owner_cpu(packed, rows, world, owner, interleave, topk)
    assert torch.equal(actual.cpu(), expected)
