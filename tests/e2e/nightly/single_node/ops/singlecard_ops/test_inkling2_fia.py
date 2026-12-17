# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.compilation.updatable_graph import ContextSource, UpdatableGraph
from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.inkling2.attention import _paged_fia


@pytest.mark.parametrize("window", [0, 1024])
def test_inkling2_paged_fia_matches_fp32(window):
    if not is_950():
        pytest.skip("Inkling paged FIA is validated on Ascend A5.")

    page_size, num_pages, heads, kv_heads, dim = 128, 66, 24, 8, 128
    context = 8193
    torch.manual_seed(20261216)
    device = torch.device("npu", torch.npu.current_device())
    storage = torch.randn((num_pages, 2, page_size, kv_heads, dim), dtype=torch.bfloat16, device=device) * 0.13
    key, value = storage[:, 0], storage[:, 1]
    blocks = torch.randperm(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    q = torch.randn((1, heads, dim), dtype=torch.bfloat16, device=device)
    bias = torch.randn((1, heads, 1024), dtype=torch.bfloat16, device=device) * 0.2
    sink = torch.randn((1, heads), dtype=torch.float32, device=device)
    positions = torch.tensor([context - 1], device=device)

    def reference(context):
        indices = torch.arange(max(0, context - window) if window else 0, context, device=device)
        physical = blocks[0, indices // page_size].long()
        keys = key[physical, indices % page_size].float().repeat_interleave(heads // kv_heads, dim=1)
        values = value[physical, indices % page_size].float().repeat_interleave(heads // kv_heads, dim=1)
        delta = context - 1 - indices
        relative = bias[0, :, delta.clamp_max(bias.shape[-1] - 1)].float().masked_fill(delta >= bias.shape[-1], 0)
        scores = torch.einsum("hd,khd->hk", q[0].float(), keys) / math.sqrt(dim) + relative
        weights = torch.cat((scores, sink.T), dim=-1).softmax(-1)[:, :-1]
        return torch.einsum("hk,khd->hd", weights, values).unsqueeze(0)

    mask = torch.ones((2048, 2048), dtype=torch.bool, device=device).triu_(1)
    output = _paged_fia(q, bias, sink, key, value, positions, blocks, [context], window, mask)
    torch.testing.assert_close(output, reference(context), atol=5e-4, rtol=0.01)

    graph = UpdatableGraph()
    with torch.npu.graph(graph):
        output = _paged_fia(q, bias, sink, key, value, positions, blocks, [context], window, mask, "attention")
    stream = torch.npu.Stream()
    for length in (context - 17, context):
        positions.fill_(length - 1)
        blocks.copy_(blocks.roll(1, dims=-1))
        sink.add_(0.25)
        resolved = graph.resolve_tasks(ContextSource({"attention": SimpleNamespace(seq_lens_list=[length])}))
        graph.update(stream, resolved)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output, reference(length), atol=5e-4, rtol=0.01)
