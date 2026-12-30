# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import assemble_index_pool_groups

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("axes", [3, 1])
@pytest.mark.parametrize(
    "cases",
    [
        [(39019, 16384)],
        [(63, 1), (64, 32), (126, 34), (129, 7)],
        *[[(60 + past, rows - past)] for past in range(4) for rows in (4, 28, 32, 36, 64, 68)],
    ],
)
@torch.inference_mode()
def test_assemble_index_pool_groups(cases, axes):
    # Each pair gives the context length and number of new tokens. Use
    # non-identity page mappings and tightly sized current keys.
    rng = torch.Generator().manual_seed(1224)
    keys = torch.randn(sum(n for _, n in cases), 128, generator=rng).bfloat16()
    table = torch.zeros(len(cases), max(ctx for ctx, _ in cases) // 64 + 1, dtype=torch.int32)
    cache = torch.zeros((len(cases) + 1) * 64, 500, dtype=torch.bfloat16)
    segments, rows, sources, history = [], [], [], []
    start = 0
    for request, (context, count) in enumerate(cases):
        past = context % 4
        first = context - past
        size = (past + count) // 4 * 4
        segments.append((request, first, past, start, size))
        if past:
            page = len(cases) - request
            table[request, first // 64] = page
            slot = page * 64 + first % 64
            old = torch.randn(past, 128, generator=rng).bfloat16()
            cache[slot : slot + past, 328:456] = old
            coords = torch.arange(axes) + first + 100000 * request
            cache.view(torch.int64)[slot, 114 : 114 + axes] = coords
            rows.append(old)
            history.append(coords)
            sources.append(-len(history))
        rows.append(keys[start : start + size - past])
        sources.extend(range(start + (-past) % 4, start + size - past, 4))
        start += count

    actual = assemble_index_pool_groups(cache.npu(), table.npu(), 64, 656, keys.npu(), 1 if axes == 1 else 2, segments)
    coords = torch.stack(history) if history else torch.empty(0, axes, dtype=torch.int64)
    expected = (
        torch.cat(rows).float(),
        torch.tensor(sources, dtype=torch.int32),
        coords[:, 0] if axes == 1 else coords.T,
    )
    for output, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(output.cpu(), reference, atol=0, rtol=0)
