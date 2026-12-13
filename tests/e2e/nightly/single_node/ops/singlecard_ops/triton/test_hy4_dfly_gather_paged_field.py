# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_paged_field

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("shared_table", [False, True])
@torch.inference_mode()
def test_paged_fields_match_exact_bytes_across_updates(shared_table):
    cache = torch.randint(
        256, (16 * 64, C8_ROW_BYTES), dtype=torch.uint8, generator=torch.Generator().manual_seed(1024)
    )
    table = torch.tensor([[0, 7, 3, 9], [15, 4, 12, 2], [8, 1, 5, 6]], dtype=torch.int32)
    if shared_table:
        table = table[0]
    positions = torch.tensor([[0, 63, 64, 191], [255, 65, 128, 63], [64, 192, 0, 255]])
    cache_npu = cache.npu()
    # Gather supports strided request rows, while page columns remain dense.
    table_npu = table.npu()
    if not shared_table:
        table_npu = table_npu.repeat_interleave(2, dim=0)[::2]
    for step in range(2):
        current = positions.roll(step, dims=-1)
        blocks = table[current // 64] if shared_table else table.gather(1, current // 64)
        slots = blocks.long() * 64 + current % 64
        for start, end in ((0, 512), (512, 640), (640, C8_ROW_BYTES)):
            actual = gather_paged_field(cache_npu, table_npu, current.npu(), 64, start, end)
            torch.testing.assert_close(actual.cpu(), cache[slots, start:end], rtol=0, atol=0)
        torch.testing.assert_close(cache_npu.cpu(), cache, rtol=0, atol=0)
        cache.bitwise_xor_(17)
        cache_npu.copy_(cache)
