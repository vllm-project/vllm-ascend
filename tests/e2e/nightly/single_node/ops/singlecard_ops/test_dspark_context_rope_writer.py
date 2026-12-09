# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu


def check_writer(rows, position_dtype, table, rounded_table, weight):
    from vllm_ascend.models.deepseek_v41.flashmla_kv.cache import V41_FORMAT, gather, rope_write, write

    device = table.device
    positions = (torch.arange(rows * 2, dtype=position_dtype, device=device) * 2311 % table.shape[0])[::2]
    slots = torch.arange(rows, dtype=torch.int64, device=device) * 2
    slots[::7] = -1
    pages = (2 * rows + 127) // 128
    old, new = (
        torch.zeros((pages, 128, 1, V41_FORMAT.bytes_per_token), dtype=torch.uint8, device=device) for _ in range(2)
    )
    src = torch.randn((rows, 3, 512), dtype=torch.bfloat16, device=device)[:, 2]

    def norm():
        return torch_npu.npu_rms_norm(src, weight, epsilon=1e-6)[0]

    def baseline():
        values = norm()
        cos, sin = (v.repeat_interleave(2, dim=1)[:, None, None, :] for v in table[positions.long()].chunk(2, dim=1))
        rope = torch_npu.npu_rotary_mul(values[:, None, None, 448:], cos, sin, rotary_mode="interleave")
        write(old, slots, torch.cat((values[:, :448], rope[:, 0, 0]), dim=1))

    def candidate():
        rope_write(new, slots, norm(), positions, rounded_table)

    baseline()
    candidate()
    torch.testing.assert_close(old, new, atol=0, rtol=0)
    segments = torch.tensor([(page, 0, 128, page * 128) for page in range(pages)], dtype=torch.int32, device=device)
    a = torch.empty((pages * 128, 512), dtype=torch.bfloat16, device=device)
    b = torch.empty_like(a)
    gather(old, segments, a)
    gather(new, segments, b)
    torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("rows", (1, 127, 128, 255, 256, 512, 1024))
@pytest.mark.parametrize("position_dtype", (torch.int32, torch.int64))
def test_dspark_context_rope_writer_matches_packed_bytes(rows, position_dtype):
    pytest.importorskip("flash_mla_ascend")
    if "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires the Ascend 950 FlashMLA writer")
    torch.manual_seed(20261210)
    inv = 1 / (10000 ** (torch.arange(0, 64, 2, dtype=torch.float32, device="npu") / 64))
    phase = torch.arange(131072, dtype=torch.float32, device="npu")[:, None] * inv[None, :]
    table = torch.cat((phase.cos(), phase.sin()), dim=1).contiguous()
    weight = torch.linspace(0.85, 1.15, 512, dtype=torch.bfloat16, device="npu")
    check_writer(rows, position_dtype, table, table.to(torch.bfloat16).to(torch.float32), weight)
