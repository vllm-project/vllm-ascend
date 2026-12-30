# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Check MiniMax FP8 wire packing against the compact cache writer on A5."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.msa.minimax_fp8_wire import pack_wire
from vllm_ascend.ops.triton.msa.msa_m3_compact_a8c4_cache import compact_cache_scatter


@pytest.mark.parametrize("interleaved", [False, True])
def test_pack_wire(interleaved):
    if not any(tag in torch.npu.get_device_name(0).lower() for tag in ("950", "910_95")):
        pytest.skip("MiniMax FP8 wire packing requires A5")

    # Exercise a full page and a partial update across the 64-row tile boundary.
    # Slot zero and the gaps must keep the sentinel, including their scale bytes.
    plan = [(2, 1, 0, 128), (0, 3, 61, 69), (1, 4, 127, 128)]
    shape = (3, 2) if interleaved else (2, 3)
    source = torch.randn((*shape, 128, 1, 128), generator=torch.Generator().manual_seed(42))
    source = source.to(torch.float8_e4m3fn)
    plane_dim = 1 if interleaved else 0
    key, value = source.npu().unbind(plane_dim)
    dst = torch.full((5, 2, 128, 1, 80), 0xA5, dtype=torch.uint8, device="npu")
    expected = torch.full((2, 5, 128, 1, 80), 0xA5, dtype=torch.uint8, device="npu")

    # The reference writes separate planes from the same FP8-rounded rows.
    def rows(plane):
        return torch.cat([plane[src, lo:hi] for src, _, lo, hi in plan]).npu()

    k_ref, v_ref = source.to(torch.bfloat16).unbind(plane_dim)
    slots = [slot * 128 + row for _, slot, lo, hi in plan for row in range(lo, hi)]
    compact_cache_scatter(
        rows(k_ref), rows(v_ref), expected.view(torch.float8_e4m3fn).unbind(0), torch.tensor(slots, device="npu")
    )
    pack_wire(key, value, dst, torch.tensor(plan, dtype=torch.int32, device="npu"))
    assert torch.equal(dst.cpu(), expected.cpu().transpose(0, 1))
