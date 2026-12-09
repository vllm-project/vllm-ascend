# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card NPU regressions for 1D and batched packed-cache slot mapping."""

from __future__ import annotations

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.packed_cache_slot_mapping import (
    build_packed_cache_slot_mapping,
    build_packed_cache_slot_mapping_batched,
)

DEVICE = "npu:0"

pytestmark = [
    pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires Ascend NPU"),
    pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    ),
]


@pytest.mark.parametrize("compress_ratio", [1, 2])
@pytest.mark.parametrize("skip_update", [False, True])
@pytest.mark.parametrize("group_id_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_packed_cache_slot_mapping_batched_matches_1d(
    compress_ratio: int,
    skip_update: bool,
    group_id_dtype: torch.dtype,
) -> None:
    """Batched 2D launch matches per-group 1D launches across multi-block strided inputs."""
    num_src_groups = 5
    num_tokens = 263  # Crosses _BLOCK_SIZE (256) boundary.
    max_tokens = 272
    page_size = 64
    num_actual_reqs = 3
    num_actual_tokens = 259

    gen = torch.Generator(device="cpu").manual_seed(2026 + compress_ratio * 17 + int(skip_update))
    # Non-contiguous column stride (stride(1) == 2) exercises strided 2D slot loads.
    slots_backing = torch.randint(-3, 1024, (num_src_groups, max_tokens * 2), dtype=torch.int64, generator=gen)
    slots_npu = slots_backing.to(DEVICE)[:, ::2]
    assert slots_npu.stride() == (max_tokens * 2, 2)

    positions = torch.randint(-4, 64, (max_tokens,), dtype=torch.int64, generator=gen)
    qsl = torch.tensor([0, 64, 193, 258, 258], dtype=torch.int32)
    src_group_ids = [0, 2, 4, 2]

    positions_npu = positions.to(DEVICE)
    qsl_npu = qsl.to(DEVICE)
    row_src_group_ids_npu = torch.tensor(src_group_ids, dtype=group_id_dtype, device=DEVICE)

    coords_pool = torch.full((len(src_group_ids), max_tokens, 2), -2, dtype=torch.int32, device=DEVICE)
    flat_pool = torch.full((len(src_group_ids), max_tokens), -2, dtype=torch.int64, device=DEVICE)
    coords_pool[:, :num_tokens].fill_(99)
    flat_pool[:, :num_tokens].fill_(99)

    c_out, f_out = build_packed_cache_slot_mapping_batched(
        slots_npu,
        row_src_group_ids_npu,
        positions_npu,
        qsl_npu,
        num_tokens,
        num_actual_reqs,
        num_actual_tokens,
        page_size,
        compress_ratio,
        skip_update=skip_update,
        coordinates_output=coords_pool[:, :num_tokens],
        flat_output=flat_pool[:, :num_tokens],
    )
    assert c_out.data_ptr() == coords_pool.data_ptr()
    assert f_out.data_ptr() == flat_pool.data_ptr()

    expected_coords = []
    expected_flat = []
    for gid in src_group_ids:
        ref_c = torch.full((num_tokens, 2), 99, dtype=torch.int32, device=DEVICE)
        ref_f = torch.full((num_tokens,), 99, dtype=torch.int64, device=DEVICE)
        build_packed_cache_slot_mapping(
            slots_npu[gid],
            positions_npu,
            qsl_npu,
            num_tokens,
            num_actual_reqs,
            num_actual_tokens,
            page_size,
            compress_ratio,
            skip_update=skip_update,
            coordinates_output=ref_c,
            flat_output=ref_f,
        )
        expected_coords.append(ref_c)
        expected_flat.append(ref_f)

    torch.npu.synchronize()
    coords_cpu = coords_pool.cpu()
    flat_cpu = flat_pool.cpu()
    for row_idx in range(len(src_group_ids)):
        assert torch.equal(coords_cpu[row_idx, :num_tokens], expected_coords[row_idx].cpu())
        assert torch.equal(flat_cpu[row_idx, :num_tokens], expected_flat[row_idx].cpu())
        assert torch.all(coords_cpu[row_idx, num_tokens:] == -2)
        assert torch.all(flat_cpu[row_idx, num_tokens:] == -2)


@pytest.mark.parametrize("compress_ratio", [1, 2])
@torch.inference_mode()
def test_packed_cache_slot_mapping_batched_int64_wide_oob_group_ids(compress_ratio: int) -> None:
    """Wide int64 out-of-range group IDs fill -1 on NPU, matching the single-group CPU path."""
    num_src_groups = 3
    num_tokens = 260  # Crosses _BLOCK_SIZE (256) boundary.
    max_tokens = 270
    page_size = 64

    # Distinct all-valid odd slots per group so aliasing onto group 0/1 is immediately visible.
    token_offsets = torch.arange(max_tokens, dtype=torch.int64) * 2 + 1
    slots_cpu = torch.stack([token_offsets + g * 1024 for g in range(num_src_groups)], dim=0)
    positions_cpu = torch.arange(max_tokens, dtype=torch.int64) * 2 + 1
    qsl_cpu = torch.tensor([0, num_tokens], dtype=torch.int32)

    slots_npu = slots_cpu.to(DEVICE)
    positions_npu = positions_cpu.to(DEVICE)
    qsl_npu = qsl_cpu.to(DEVICE)

    wide_group_ids = [
        0,
        1 << 32,
        -(1 << 32),
        (1 << 32) + 1,
        1,
        -1,
        num_src_groups,
        -(1 << 31),
        1 << 31,
        (1 << 63) - 1,
        -(1 << 63),
        2,
    ]
    row_src_group_ids_npu = torch.tensor(wide_group_ids, dtype=torch.int64, device=DEVICE)
    coords_pool = torch.full((len(wide_group_ids), max_tokens, 2), -2, dtype=torch.int32, device=DEVICE)
    flat_pool = torch.full((len(wide_group_ids), max_tokens), -2, dtype=torch.int64, device=DEVICE)
    coords_pool[:, :num_tokens].fill_(77)
    flat_pool[:, :num_tokens].fill_(77)

    build_packed_cache_slot_mapping_batched(
        slots_npu,
        row_src_group_ids_npu,
        positions_npu,
        qsl_npu,
        num_tokens,
        1,
        num_tokens,
        page_size,
        compress_ratio,
        coordinates_output=coords_pool[:, :num_tokens],
        flat_output=flat_pool[:, :num_tokens],
    )

    valid_refs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for gid in range(num_src_groups):
        ref_c = torch.full((num_tokens, 2), 77, dtype=torch.int32, device=DEVICE)
        ref_f = torch.full((num_tokens,), 77, dtype=torch.int64, device=DEVICE)
        build_packed_cache_slot_mapping(
            slots_npu[gid],
            positions_npu,
            qsl_npu,
            num_tokens,
            1,
            num_tokens,
            page_size,
            compress_ratio,
            coordinates_output=ref_c,
            flat_output=ref_f,
        )
        valid_refs[gid] = (ref_c, ref_f)

    # Single-group launch on NPU also stays on the 2D batched kernel (no D2H .item() sync).
    single_oob_c_npu = torch.full((1, num_tokens, 2), 77, dtype=torch.int32, device=DEVICE)
    single_oob_f_npu = torch.full((1, num_tokens), 77, dtype=torch.int64, device=DEVICE)
    build_packed_cache_slot_mapping_batched(
        slots_npu,
        torch.tensor([1 << 32], dtype=torch.int64, device=DEVICE),
        positions_npu,
        qsl_npu,
        num_tokens,
        1,
        num_tokens,
        page_size,
        compress_ratio,
        coordinates_output=single_oob_c_npu,
        flat_output=single_oob_f_npu,
    )

    torch.npu.synchronize()
    coords_cpu = coords_pool.cpu()
    flat_cpu = flat_pool.cpu()

    for row_idx, gid in enumerate(wide_group_ids):
        if 0 <= gid < num_src_groups:
            expected_f = torch.div(slots_cpu[gid, :num_tokens], compress_ratio, rounding_mode="floor")
            expected_c = torch.stack(
                (
                    torch.div(expected_f, page_size, rounding_mode="floor"),
                    expected_f % page_size,
                ),
                dim=-1,
            ).to(torch.int32)
            ref_c, ref_f = valid_refs[gid]
            ref_c_cpu, ref_f_cpu = ref_c.cpu(), ref_f.cpu()
            assert torch.equal(coords_cpu[row_idx, :num_tokens], expected_c)
            assert torch.equal(flat_cpu[row_idx, :num_tokens], expected_f)
            assert torch.equal(coords_cpu[row_idx, :num_tokens], ref_c_cpu)
            assert torch.equal(flat_cpu[row_idx, :num_tokens], ref_f_cpu)
        else:
            cpu_c = torch.full((1, num_tokens, 2), 77, dtype=torch.int32)
            cpu_f = torch.full((1, num_tokens), 77, dtype=torch.int64)
            build_packed_cache_slot_mapping_batched(
                slots_cpu,
                torch.tensor([gid], dtype=torch.int64),
                positions_cpu,
                qsl_cpu,
                num_tokens,
                1,
                num_tokens,
                page_size,
                compress_ratio,
                coordinates_output=cpu_c,
                flat_output=cpu_f,
            )
            assert torch.all(cpu_c == -1) and torch.all(cpu_f == -1)
            assert torch.equal(coords_cpu[row_idx, :num_tokens], cpu_c[0])
            assert torch.equal(flat_cpu[row_idx, :num_tokens], cpu_f[0])
        assert torch.all(coords_cpu[row_idx, num_tokens:] == -2)
        assert torch.all(flat_cpu[row_idx, num_tokens:] == -2)

    assert torch.all(single_oob_c_npu.cpu() == -1)
    assert torch.all(single_oob_f_npu.cpu() == -1)
