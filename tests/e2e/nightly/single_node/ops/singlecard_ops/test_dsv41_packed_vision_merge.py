# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm.models.deepseek_v4.common.vision import build_packed_merge_metadata

from vllm_ascend.models.deepseek_v41.vision import DeepseekV41Aligner, _merge_packed_patches


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("grids", [[(24, 24)], [(5, 7), (1, 1), (32, 35)]])
def test_packed_merge_matches_unfold(dtype, grids):
    torch.manual_seed(0)
    device = torch.device("npu")
    images = [torch.randn(h * w, 1024, dtype=dtype) for h, w in grids]
    reference = []
    for image, (h, w) in zip(images, grids, strict=True):
        chw = image.view(h, w, -1).permute(2, 0, 1).float()
        padded = F.pad(chw, (0, -w % 3, 0, -h % 3))
        reference.append(F.unfold(padded.unsqueeze(0), 3, stride=3).squeeze(0).T.to(dtype))
    meta = build_packed_merge_metadata(grids, 3, device=device, dtype=dtype)
    x = torch.cat(images).to(device)
    expected = torch.cat(reference)
    actual = _merge_packed_patches(x, **meta)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    config = SimpleNamespace(vision_downsample_ratio=3, vision_dim=1024, hidden_size=64)
    aligner = DeepseekV41Aligner(config).to(device=device, dtype=dtype)
    with torch.inference_mode():
        expected_output = aligner.w2(F.gelu(aligner.w1(expected.to(device))))
        torch.testing.assert_close(aligner.forward_packed(x, **meta), expected_output, rtol=0, atol=0)


def test_packed_merge_graph_refreshes_indices_and_mask():
    torch.manual_seed(1)
    device = torch.device("npu")
    dtype = torch.bfloat16
    x = torch.randn((31 * 37, 1024), dtype=dtype, device=device)
    meta = build_packed_merge_metadata([(31, 37)], 3, device=device, dtype=dtype)
    indices, mask = meta["merge_idx"], meta["merge_mask"]
    _merge_packed_patches(x, indices, mask)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = _merge_packed_patches(x, indices, mask)
    for flip_indices, flip_mask in [(False, False), (True, False), (False, True)]:
        if flip_indices:
            indices.copy_(x.size(0) - 1 - indices)
            x.neg_()
        if flip_mask:
            mask.copy_(1 - mask)
        graph.replay()
        expected = (x.cpu()[indices.cpu()] * mask.cpu()).transpose(1, 2).flatten(1)
        assert torch.equal(out.cpu().view(torch.int16), expected.view(torch.int16))


def test_packed_merge_strides_and_promoted_mask():
    device = torch.device("npu")
    # Noncontiguous patches and indices use the generic path with dtype promotion.
    x = torch.arange(36, dtype=torch.bfloat16, device=device).view(4, 9).T
    indices = torch.arange(9, device=device).view(1, 9).expand(128, -1)
    mask = torch.ones((128, 9, 1), dtype=torch.float32, device=device)
    expected = x.cpu()[indices.cpu()].float().transpose(1, 2).flatten(1)
    torch.testing.assert_close(_merge_packed_patches(x, indices, mask).cpu(), expected, rtol=0, atol=0)


def test_packed_merge_preserves_host_index_support():
    device = torch.device("npu")
    x = torch.arange(36, dtype=torch.bfloat16, device=device).reshape(9, 4)
    indices = torch.arange(9).repeat(128, 1)
    mask = torch.ones((128, 9, 1), dtype=x.dtype, device=device)
    expected = (x.cpu()[indices] * mask.cpu()).transpose(1, 2).flatten(1)
    torch.testing.assert_close(_merge_packed_patches(x, indices, mask).cpu(), expected, rtol=0, atol=0)
