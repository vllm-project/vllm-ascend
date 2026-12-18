# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_scores import write_pool_scores

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("ratio,budget", [(4, 511), (8, 255)])
@torch.inference_mode()
def test_six_query_scores_match_paged_reference(ratio, budget):
    # Exercise group-major and query-major kernels through their public wrapper.
    queries, heads, width, page_size = 6, 16, 128, 64
    max_groups = budget + 9
    num_pages = (max_groups * ratio + page_size - 1) // page_size
    table = torch.arange(num_pages - 1, -1, -1)
    generator = torch.Generator().manual_seed(1024)
    keys = (torch.randint(-8, 9, (max_groups, width), generator=generator).float() / 8).bfloat16()
    query = (torch.randint(-8, 9, (queries, heads, width), generator=generator).float() / 8).bfloat16()
    weights = torch.randint(-4, 5, (queries, heads), generator=generator).float() / 8
    visible = torch.arange(queries) + (budget + 1) * ratio
    # Independent CPU construction of the transferable key sidecar, not the production writer.
    storage = torch.zeros(num_pages * page_size, 500, dtype=torch.bfloat16)
    lane = torch.arange(width)
    logical = torch.arange(max_groups)[:, None] * ratio + lane // (width // ratio)
    physical = table[logical // page_size] * page_size + logical % page_size
    storage[physical, 500 - width // ratio + lane % (width // ratio)] = keys
    cache = storage.view(torch.uint8).npu()
    original = cache.clone()
    scores = (query.float().transpose(0, 1) @ keys.float().T).relu().transpose(0, 1)
    reference = (scores * weights[:, :, None]).sum(1)
    live = (visible[:, None] // ratio > budget) & (torch.arange(max_groups) < visible[:, None] // ratio)
    reference.masked_fill_(~live, -torch.inf)
    output = torch.full((queries, max_groups), torch.nan, device="npu")
    q, w, t, v = query.npu(), weights.npu(), table.npu(), visible.npu()
    write_pool_scores(q, w, cache, t, v, page_size, max_groups, ratio, budget, output)
    torch.testing.assert_close(output.cpu(), reference, rtol=2**-10, atol=2**-16)
    finite = torch.isfinite(reference)
    assert (output.cpu()[finite] - reference[finite]).abs().max() <= 0.01
    torch.testing.assert_close(cache, original, rtol=0, atol=0)
    with pytest.raises(ValueError, match="six dense queries"):
        write_pool_scores(q[:5], w[:5], cache, t, v[:5], page_size, max_groups, ratio, budget, output[:5])
    strided = torch.empty(queries, heads, width * 2, dtype=q.dtype, device="npu")[..., ::2]
    strided.copy_(q)
    with pytest.raises(ValueError, match="contiguous"):
        write_pool_scores(strided, w, cache, t, v, page_size, max_groups, ratio, budget, output)
