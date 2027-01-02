# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Single-card Ascend NPU accuracy tests for StateTier Triton kernels."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from vllm.utils.math_utils import round_up

from vllm_ascend.ops.triton.mamba.statetier import (
    _INITIAL_OP_CAP,
    StateTierWorkerContext,
    launch_statetier_restore,
    launch_statetier_snapshot,
)


@pytest.mark.parametrize(
    ("d_v", "d_k", "has_ple", "ple_len"),
    [
        (64, 64, False, 0),
        (128, 128, True, 9),  # exact 2 full r5 pages
        (128, 128, True, 5),  # non-full-page PLE tail across 2 r5 pages
        (128, 256, False, 0),
    ],
)
def test_statetier_triton_snapshot_restore_accuracy(
    d_v: int,
    d_k: int,
    has_ple: bool,
    ple_len: int,
) -> None:
    """Verify N:1 value-axis INT8 snapshot/restore accuracy for GDN SSM (including
    all-zero/subnormal rows), conv, non-full-page PLE, and 0-op batches."""
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU device not available")

    device = torch.device("npu:0")
    num_blocks = 32
    num_slots = 10
    num_gdn_groups = 3
    num_gdn_layers = num_gdn_groups * num_slots
    h_v = 16
    conv_bytes = 4096 * 3 * 2
    ssm_bytes = h_v * d_v * d_k * 4
    ssm_int8_bytes = h_v * d_v * d_k
    scale_fp32_bytes = h_v * d_v * 4
    packed_slot_bytes = round_up(ssm_int8_bytes + scale_fp32_bytes + conv_bytes, 64)
    state_stride = max(4 * packed_slot_bytes, conv_bytes + ssm_bytes)

    r0_offset = 0
    r1_offset = 0
    r2_offset = conv_bytes
    r4_offset = state_stride * num_blocks
    r5_offset = r4_offset + 4096 * num_blocks
    r5_stride = 73728
    r5_page_bytes = 73728
    slot_backing_size = r5_offset + r5_stride * num_blocks

    ple_bytes = (8192 * ple_len * 2) if has_ple else 0
    ple_stride = ple_bytes
    ple_r5_slots = ((ple_bytes + r5_page_bytes - 1) // r5_page_bytes) if has_ple else 1

    backing = torch.zeros(num_slots * slot_backing_size, dtype=torch.uint8, device=device)
    ple_bank = (
        torch.zeros((num_blocks, 8192, ple_len), dtype=torch.bfloat16, device=device)
        if has_ple
        else torch.empty((0,), dtype=torch.bfloat16, device=device)
    )
    layer_group_idx = torch.tensor([i // num_slots for i in range(num_gdn_layers)], dtype=torch.int32, device=device)
    layer_slot_idx = torch.tensor([i % num_slots for i in range(num_gdn_layers)], dtype=torch.int32, device=device)

    ckpt_blocks = (20, 21, 22)
    run_triples = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)]
    dst_triples = [(13, 14, 15), (16, 17, 18), (23, 24, 25), (26, 27, 28)]

    ref_ssm: dict[tuple[int, int], torch.Tensor] = {}
    ref_conv: dict[tuple[int, int], torch.Tensor] = {}
    ref_ple: dict[int, torch.Tensor] = {}

    torch.manual_seed(42)
    v_scales = torch.logspace(-2, 1, d_v, device=device, dtype=torch.float32).view(1, d_v, 1)
    for sub in range(4):
        run_b = run_triples[sub]
        for l_idx in range(num_gdn_layers):
            g = l_idx // num_slots
            s = l_idx % num_slots
            base = s * slot_backing_size + run_b[g] * state_stride
            ssm = torch.randn((h_v, d_v, d_k), dtype=torch.float32, device=device) * v_scales
            # Exercise all-zero and subnormal value rows (scale < 1e-30 -> exact 0, never NaN/Inf).
            if sub == 0:
                ssm[:, 0, :] = 0.0
                ssm[:, 1, :] = 1e-40
                ssm[:, -1, :] = 0.0
            conv = torch.randn((4096, 3), dtype=torch.bfloat16, device=device)
            backing[base + r2_offset : base + r2_offset + ssm_bytes].view(torch.float32).copy_(ssm.reshape(-1))
            backing[base + r1_offset : base + r1_offset + conv_bytes].view(torch.bfloat16).copy_(conv.reshape(-1))
            ref_ssm[(sub, l_idx)] = ssm
            ref_conv[(sub, l_idx)] = conv
        if has_ple:
            ple_t = torch.randn((8192, ple_len), dtype=torch.bfloat16, device=device)
            ple_bank[run_b[0]].copy_(ple_t)
            ref_ple[sub] = ple_t

    common_kwargs: dict[str, Any] = {
        "num_v_heads": h_v,
        "backing_ptr": backing.data_ptr(),
        "slot_backing_size": slot_backing_size,
        "state_stride": state_stride,
        "r0_offset": r0_offset,
        "r1_offset": r1_offset,
        "r2_offset": r2_offset,
        "r5_offset": r5_offset,
        "r5_stride": r5_stride,
        "r5_page_bytes": r5_page_bytes,
        "packed_slot_bytes": packed_slot_bytes,
        "ssm_int8_bytes": ssm_int8_bytes,
        "scale_fp32_bytes": scale_fp32_bytes,
        "conv_bytes": conv_bytes,
        "ple_base_ptr": ple_bank.data_ptr() if has_ple else 0,
        "ple_stride": ple_stride,
        "ple_bytes": ple_bytes,
        "num_gdn_groups": num_gdn_groups,
        "d_v": d_v,
        "d_k": d_k,
        "has_ple": has_ple,
        "ple_r5_slots": ple_r5_slots,
    }

    # Verify 0-op batch is a clean no-op on NPU.
    empty_ops = torch.zeros((0, 2 * num_gdn_groups + 1), dtype=torch.int32, device=device)
    launch_statetier_snapshot(empty_ops, layer_group_idx, layer_slot_idx, **common_kwargs)
    launch_statetier_restore(empty_ops, layer_group_idx, layer_slot_idx, **common_kwargs)

    snap_ops = torch.tensor(
        [[*run_triples[sub], *ckpt_blocks, sub] for sub in range(4)], dtype=torch.int32, device=device
    )
    launch_statetier_snapshot(snap_ops, layer_group_idx, layer_slot_idx, **common_kwargs)
    torch.npu.synchronize()

    rest_ops = torch.tensor(
        [[*dst_triples[sub], *ckpt_blocks, sub] for sub in range(4)], dtype=torch.int32, device=device
    )
    launch_statetier_restore(rest_ops, layer_group_idx, layer_slot_idx, **common_kwargs)
    torch.npu.synchronize()

    fp32_rtol = 2**-10
    fp32_atol = 2**-16
    for sub in range(4):
        dst_b = dst_triples[sub]
        if has_ple:
            assert torch.equal(ple_bank[dst_b[0]], ref_ple[sub])
        for l_idx in range(num_gdn_layers):
            g = l_idx // num_slots
            s = l_idx % num_slots
            base = s * slot_backing_size + dst_b[g] * state_stride
            got_conv = backing[base + r1_offset : base + r1_offset + conv_bytes].view(torch.bfloat16).view(4096, 3)
            got_ssm = backing[base + r2_offset : base + r2_offset + ssm_bytes].view(torch.float32).view(h_v, d_v, d_k)
            assert torch.equal(got_conv, ref_conv[(sub, l_idx)])
            assert torch.isfinite(got_ssm).all()

            orig = ref_ssm[(sub, l_idx)]
            raw_scale_ref = orig.abs().amax(dim=-1, keepdim=True) / 127.0
            valid_ref = raw_scale_ref >= 1e-30
            scale_ref = torch.where(valid_ref, raw_scale_ref, torch.zeros_like(raw_scale_ref))
            inv_ref = torch.where(
                valid_ref, 1.0 / torch.where(valid_ref, raw_scale_ref, torch.ones_like(raw_scale_ref)), 0.0
            )
            q_ref = torch.clamp(torch.trunc(orig * inv_ref + torch.where(orig >= 0, 0.5, -0.5)), -127, 127)
            deq_ref = q_ref * scale_ref
            abs_diff = (got_ssm - deq_ref).abs()
            within = (abs_diff <= (fp32_atol + fp32_rtol * deq_ref.abs())).float().mean().item()
            assert within >= 0.999
            # Tie-breaking on exact half-integer rounding can differ by 1 quantization step
            # (scale_ref, up to ~0.35 for v_scales=logspace(-2, 1)), so bound every element by 1 LSB.
            assert (abs_diff <= (scale_ref + 1e-5)).all()


def test_statetier_worker_context_ring_resize_on_npu() -> None:
    """Verify _stage_ops safely synchronizes and resizes pinned host/NPU ring buffers."""
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU device not available")

    ctx = StateTierWorkerContext.__new__(StateTierWorkerContext)
    ctx.device = torch.device("npu:0")
    ctx._num_gdn_groups = 3
    ctx.op_stride = 7
    ctx._slab_capacity = 4
    ctx._run_block_limits = (256, 256, 256)
    ctx._ckpt_block_limits = (256, 256, 256)
    ctx._layer_group_slots = ((0, 0), (1, 1), (2, 2))
    ctx._kernel_kwargs = {
        "backing_ptr": 0,
        "slot_backing_size": 256 * 2_097_152,
        "state_stride": 2_097_152,
        "r0_offset": 0,
        "r1_offset": 0,
        "r2_offset": 24_576,
        "packed_slot_bytes": 327_680,
        "conv_bytes": 24_576,
        "num_v_heads": 16,
        "d_v": 128,
        "d_k": 128,
        "ssm_int8_bytes": 262_144,
        "scale_fp32_bytes": 8_192,
        "has_ple": False,
        "ple_base_ptr": 0,
        "ple_stride": 0,
        "ple_bytes": 0,
        "ple_r5_slots": 1,
        "r5_offset": 0,
        "r5_stride": 0,
        "r5_page_bytes": 0,
        "r5_slot_backing_size": 0,
    }
    ctx._init_op_buffers()
    ops: list[tuple[int, ...]] = [(i, i + 1, i + 2, 200, 201, 202, i % 4) for i in range(_INITIAL_OP_CAP + 32)]
    staged = ctx._stage_ops(ops, is_restore=True)
    torch.npu.synchronize()
    assert staged.shape == (_INITIAL_OP_CAP + 32, 7)
    assert staged.dtype == torch.int32
    assert staged.cpu().tolist() == [list(row) for row in ops]
