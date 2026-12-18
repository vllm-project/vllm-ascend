#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""StateTier fused Ascend NPU kernels for value-axis INT8 checkpointing & restore.

Implements StateTier ("Run Exact, Rest Compressed", arXiv:2612.07603, Sec. 3.2):
- Value-axis symmetric INT8 quantization of GDN FP32 recurrent state ``S[H_v, D_v, D_k]``:
  ``s_v = max_k |S[h, v, k]| / 127.0``, ``q = clamp(round(S / s_v), -127, 127)``.
- Byte-exact N:1 slab packing inside shared hybrid slabs (``r0`` + optional ``r5``):
  - TP=2 (Atlas A2, H_v=16): ``4 * 294,912 B == 1,179,648 B`` (``r0``).
  - TP=1 (Ascend A5, H_v=32): ``4 * 589,824 B == 2,359,296 B`` (``r0``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts

_OP_RING_SLOTS = 8
_INITIAL_OP_CAP = 128


@dataclass(frozen=True)
class StateTierBackingLayout:
    """Model-agnostic shared-slab backing geometry resolved by a model/cache adapter."""

    slot_backing_size: int
    slot_count: int
    state_stride: int
    r0_offset: int
    r0_page_bytes: int
    r1_offset: int
    r2_offset: int
    r5_offset: int
    r5_stride: int
    r5_page_bytes: int
    gdn_owners: tuple[tuple[str, int, int], ...]  # (layer_name, group_id, slot)
    ple_layer_name: str | None
    supports_r5_ple_checkpoint: bool = True


def _resolve_backing_layout(kv_cache_config: KVCacheConfig) -> StateTierBackingLayout | None:
    """Delegate shared-slab eligibility & geometry resolution to model cache adapters."""
    from vllm_ascend.models.qwen4_exp.cache_config import resolve_qwen4_statetier_backing

    return resolve_qwen4_statetier_backing(kv_cache_config)


@triton.jit(do_not_specialize=["backing_ptr", "ple_base_ptr"])
def statetier_state_transfer_kernel(
    ops_ptr,  # int32 [num_ops, OP_STRIDE]
    layer_group_idx_ptr,  # int32 [num_gdn_layers]
    layer_slot_idx_ptr,  # int32 [num_gdn_layers]
    backing_ptr: tl.int64,
    slot_backing_size: tl.int64,
    state_stride: tl.int64,
    r0_offset: tl.int64,
    r1_offset: tl.int64,
    r2_offset: tl.int64,
    r5_offset: tl.int64,
    r5_stride: tl.int64,
    r5_page_bytes: tl.int64,
    packed_slot_bytes: tl.int64,
    ssm_int8_bytes: tl.int64,
    scale_fp32_bytes: tl.int64,
    conv_bytes: tl.int64,
    ple_base_ptr: tl.int64,
    ple_stride: tl.int64,
    ple_bytes: tl.int64,
    NUM_GDN_GROUPS: tl.constexpr,
    OP_STRIDE: tl.constexpr,
    D_V: tl.constexpr,
    D_K: tl.constexpr,
    ROW_TILE: tl.constexpr,
    COPY_I32_BLOCK: tl.constexpr,
    HAS_PLE: tl.constexpr,
    PLE_R5_SLOTS: tl.constexpr,
    IS_RESTORE: tl.constexpr,
):
    """Fused StateTier snapshot (``IS_RESTORE=False``) or restore (``IS_RESTORE=True``)."""
    op_idx = tl.program_id(0).to(tl.int64)
    layer_idx = tl.program_id(1).to(tl.int64)
    head_idx = tl.program_id(2).to(tl.int64)

    g = tl.load(layer_group_idx_ptr + layer_idx).to(tl.int64)
    s = tl.load(layer_slot_idx_ptr + layer_idx).to(tl.int64)

    op_base = op_idx * OP_STRIDE
    run_blk = tl.load(ops_ptr + op_base + g).to(tl.int64)
    ckpt_blk = tl.load(ops_ptr + op_base + NUM_GDN_GROUPS + g).to(tl.int64)
    sub_slot = tl.load(ops_ptr + op_base + 2 * NUM_GDN_GROUPS).to(tl.int64)

    # Compute and cast all base pointers outside loops (triton-ascend AxisInfo rule).
    slot_base = backing_ptr + s * slot_backing_size
    run_slot_base = slot_base + run_blk * state_stride
    run_ssm_ptr = (run_slot_base + r2_offset + head_idx * (D_V * D_K * 4)).to(tl.pointer_type(tl.float32))

    ckpt_base = slot_base + ckpt_blk * state_stride + r0_offset + sub_slot * packed_slot_bytes
    ckpt_q_ptr = (ckpt_base + head_idx * (D_V * D_K)).to(tl.pointer_type(tl.int8))
    ckpt_s_ptr = (ckpt_base + ssm_int8_bytes + head_idx * (D_V * 4)).to(tl.pointer_type(tl.float32))

    col_offs = tl.arange(0, D_K)
    row_tile_offs = tl.arange(0, ROW_TILE)
    for r in range(0, D_V, ROW_TILE):
        rows = r + row_tile_offs
        offs_2d = rows[:, None] * D_K + col_offs[None, :]
        if IS_RESTORE:
            q = tl.load(ckpt_q_ptr + offs_2d).to(tl.float32)
            scale = tl.load(ckpt_s_ptr + rows)
            tl.store(run_ssm_ptr + offs_2d, (q * scale[:, None]).to(tl.float32))
        else:
            x = tl.load(run_ssm_ptr + offs_2d)
            raw_scale = tl.max(tl.abs(x), axis=1) * (1.0 / 127.0)
            # Clamp subnormal rows (< 1e-30) to exact zero so 1.0 / scale never overflows to Inf/NaN.
            valid = raw_scale >= 1e-30
            scale = tl.where(valid, raw_scale, 0.0)
            safe_scale = tl.where(valid, raw_scale, 1.0)
            inv_scale = tl.where(valid, 1.0 / safe_scale, 0.0)
            q_f = x * inv_scale[:, None]
            q_f = tl.where(q_f >= 0.0, q_f + 0.5, q_f - 0.5)
            q_i32 = tl.maximum(tl.minimum(q_f.to(tl.int32), 127), -127)
            tl.store(ckpt_q_ptr + offs_2d, q_i32.to(tl.int8))
            tl.store(ckpt_s_ptr + rows, scale.to(tl.float32))

    if head_idx == 0:
        run_conv_addr = run_slot_base + r1_offset
        ckpt_conv_addr = ckpt_base + ssm_int8_bytes + scale_fp32_bytes
        if IS_RESTORE:
            conv_src_ptr = ckpt_conv_addr.to(tl.pointer_type(tl.int32))
            conv_dst_ptr = run_conv_addr.to(tl.pointer_type(tl.int32))
        else:
            conv_src_ptr = run_conv_addr.to(tl.pointer_type(tl.int32))
            conv_dst_ptr = ckpt_conv_addr.to(tl.pointer_type(tl.int32))
        conv_i32 = conv_bytes // 4
        i32_offs = tl.arange(0, COPY_I32_BLOCK)
        for i in range(0, conv_i32, COPY_I32_BLOCK):
            mask = (i + i32_offs) < conv_i32
            tl.store(conv_dst_ptr + i + i32_offs, tl.load(conv_src_ptr + i + i32_offs, mask=mask), mask=mask)

        if HAS_PLE and layer_idx == 0:
            run_b0 = tl.load(ops_ptr + op_base).to(tl.int64)
            ckpt_b0 = tl.load(ops_ptr + op_base + NUM_GDN_GROUPS).to(tl.int64)
            ple_run_base = ple_base_ptr + run_b0 * ple_stride
            for k in tl.static_range(PLE_R5_SLOTS):
                chunk_off = k * r5_page_bytes
                chunk_bytes = tl.minimum(r5_page_bytes, ple_bytes - chunk_off)
                if chunk_bytes > 0:
                    ple_ckpt_addr = (
                        backing_ptr
                        + (sub_slot * PLE_R5_SLOTS + k) * slot_backing_size
                        + r5_offset
                        + ckpt_b0 * r5_stride
                    )
                    if IS_RESTORE:
                        ple_src_ptr = ple_ckpt_addr.to(tl.pointer_type(tl.int32))
                        ple_dst_ptr = (ple_run_base + chunk_off).to(tl.pointer_type(tl.int32))
                    else:
                        ple_src_ptr = (ple_run_base + chunk_off).to(tl.pointer_type(tl.int32))
                        ple_dst_ptr = ple_ckpt_addr.to(tl.pointer_type(tl.int32))
                    chunk_i32 = chunk_bytes // 4
                    for i in range(0, chunk_i32, COPY_I32_BLOCK):
                        mask = (i + i32_offs) < chunk_i32
                        tl.store(ple_dst_ptr + i + i32_offs, tl.load(ple_src_ptr + i + i32_offs, mask=mask), mask=mask)


def _is_valid_ssm_head_shape(d_v: int, d_k: int) -> bool:
    return d_v > 0 and d_v % 16 == 0 and d_k in (64, 128, 256)


def _packed_gdn_slot_bytes(num_v_heads: int, d_v: int, d_k: int, conv_bytes: int) -> tuple[int, int, int]:
    ssm_int8_bytes = num_v_heads * d_v * d_k
    scale_fp32_bytes = num_v_heads * d_v * 4
    return ssm_int8_bytes, scale_fp32_bytes, round_up(ssm_int8_bytes + scale_fp32_bytes + conv_bytes, 64)


def _launch_statetier_transfer(
    ops_npu: torch.Tensor,
    layer_group_idx: torch.Tensor,
    layer_slot_idx: torch.Tensor,
    *,
    num_v_heads: int,
    backing_ptr: int,
    slot_backing_size: int,
    state_stride: int,
    r0_offset: int,
    r1_offset: int,
    r2_offset: int,
    r5_offset: int,
    r5_stride: int,
    r5_page_bytes: int,
    packed_slot_bytes: int,
    ssm_int8_bytes: int,
    scale_fp32_bytes: int,
    conv_bytes: int,
    ple_base_ptr: int,
    ple_stride: int,
    ple_bytes: int,
    num_gdn_groups: int,
    d_v: int,
    d_k: int,
    has_ple: bool,
    ple_r5_slots: int,
    is_restore: bool,
) -> None:
    """Validate shapes/alignment and launch ``statetier_state_transfer_kernel``."""
    op_stride = 2 * num_gdn_groups + 1
    if ops_npu.ndim != 2 or ops_npu.shape[1] != op_stride or ops_npu.dtype != torch.int32:
        raise ValueError(f"Expected int32 ops tensor of shape [N, {op_stride}], got {ops_npu.shape} {ops_npu.dtype}")
    if not _is_valid_ssm_head_shape(d_v, d_k):
        raise ValueError(f"Unsupported GDN SSM head shape (d_v={d_v}, d_k={d_k})")
    if conv_bytes % 4 != 0 or (has_ple and (ple_bytes % 4 != 0 or r5_page_bytes % 4 != 0)):
        raise ValueError("StateTier conv and PLE byte sizes must be 4-byte aligned")
    num_ops, num_layers = int(ops_npu.shape[0]), int(layer_group_idx.shape[0])
    if num_ops == 0 or num_layers == 0:
        return
    statetier_state_transfer_kernel[(num_ops, num_layers, num_v_heads)](
        ops_npu,
        layer_group_idx,
        layer_slot_idx,
        backing_ptr,
        slot_backing_size,
        state_stride,
        r0_offset,
        r1_offset,
        r2_offset,
        r5_offset,
        r5_stride,
        r5_page_bytes,
        packed_slot_bytes,
        ssm_int8_bytes,
        scale_fp32_bytes,
        conv_bytes,
        ple_base_ptr,
        ple_stride,
        ple_bytes,
        NUM_GDN_GROUPS=num_gdn_groups,
        OP_STRIDE=op_stride,
        D_V=d_v,
        D_K=d_k,
        ROW_TILE=16,
        COPY_I32_BLOCK=512,
        HAS_PLE=has_ple,
        PLE_R5_SLOTS=ple_r5_slots,
        IS_RESTORE=is_restore,
    )


def launch_statetier_snapshot(
    ops_npu: torch.Tensor,
    layer_group_idx: torch.Tensor,
    layer_slot_idx: torch.Tensor,
    **kwargs: Any,
) -> None:
    """Launch fused StateTier value-axis INT8 snapshot kernel."""
    _launch_statetier_transfer(ops_npu, layer_group_idx, layer_slot_idx, is_restore=False, **kwargs)


def launch_statetier_restore(
    ops_npu: torch.Tensor,
    layer_group_idx: torch.Tensor,
    layer_slot_idx: torch.Tensor,
    **kwargs: Any,
) -> None:
    """Launch fused StateTier INT8-to-FP32 restore kernel."""
    _launch_statetier_transfer(ops_npu, layer_group_idx, layer_slot_idx, is_restore=True, **kwargs)


def compute_statetier_slab_capacity(
    kv_cache_config: KVCacheConfig,
    backing_layout: StateTierBackingLayout | None = None,
) -> int | None:
    """Compute exact INT8 checkpoint packing factor per slab for an eligible hybrid layout."""
    layout = backing_layout if backing_layout is not None else _resolve_backing_layout(kv_cache_config)
    if layout is None or not layout.supports_r5_ple_checkpoint:
        return None

    gdn_spec: MambaSpec | None = None
    ple_spec: MambaSpec | None = None
    for group in kv_cache_config.kv_cache_groups:
        for spec in get_group_layer_layouts(group).values():
            if isinstance(spec, MambaSpec):
                if len(spec.shapes) == 2 and gdn_spec is None:
                    gdn_spec = spec
                elif len(spec.shapes) == 1 and ple_spec is None:
                    ple_spec = spec

    if gdn_spec is None:
        return None
    conv_shape, ssm_shape = gdn_spec.shapes
    conv_dtype, ssm_dtype = gdn_spec.dtypes
    if len(ssm_shape) != 3 or ssm_dtype != torch.float32:
        return None

    h_v, d_v, d_k = ssm_shape
    conv_bytes = math.prod(conv_shape) * get_dtype_size(conv_dtype)
    if not _is_valid_ssm_head_shape(d_v, d_k) or conv_bytes % 4 != 0:
        return None
    _, _, packed_slot_bytes = _packed_gdn_slot_bytes(h_v, d_v, d_k, conv_bytes)

    cap = layout.r0_page_bytes // packed_slot_bytes
    if cap < 1:
        return None
    if ple_spec is not None:
        if layout.r5_page_bytes <= 0 or layout.slot_count <= 0:
            return None
        ple_bytes = math.prod(ple_spec.shapes[0]) * get_dtype_size(ple_spec.dtypes[0])
        if ple_bytes % 4 != 0 or layout.r5_page_bytes % 4 != 0:
            return None
        ple_r5_slots = (ple_bytes + layout.r5_page_bytes - 1) // layout.r5_page_bytes
        if cap * ple_r5_slots > layout.slot_count:
            return None
    return cap


class StateTierWorkerContext:
    """Worker-side NPU context for executing StateTier snapshot & restore ops."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        static_forward_context: dict[str, Any],
        device: torch.device,
        backing_layout: StateTierBackingLayout | None = None,
    ) -> None:
        """Bind physical backing pointers and preallocate pinned op staging rings."""
        self.device = device
        self.enabled = False

        layout = backing_layout if backing_layout is not None else _resolve_backing_layout(kv_cache_config)
        if (
            layout is None
            or not layout.supports_r5_ple_checkpoint
            or not layout.gdn_owners
            or compute_statetier_slab_capacity(kv_cache_config, backing_layout=layout) is None
        ):
            return

        gdn_group_ids = sorted({gid for _, gid, _ in layout.gdn_owners})
        gid_to_idx = {gid: i for i, gid in enumerate(gdn_group_ids)}
        num_gdn_groups = len(gdn_group_ids)
        self.op_stride = 2 * num_gdn_groups + 1

        first_layer, _, first_slot = layout.gdn_owners[0]
        first_conv, first_ssm = static_forward_context[first_layer].kv_cache[:2]
        assert first_ssm.dtype == torch.float32 and first_ssm.ndim == 4
        _, num_v_heads, d_v, d_k = first_ssm.shape
        assert _is_valid_ssm_head_shape(d_v, d_k)

        backing_ptr = int(first_conv.data_ptr()) - first_slot * layout.slot_backing_size - layout.r1_offset
        layer_group_idx: list[int] = []
        layer_slot_idx: list[int] = []
        for layer_name, gid, slot in layout.gdn_owners:
            conv_t, ssm_t = static_forward_context[layer_name].kv_cache[:2]
            slot_addr = backing_ptr + slot * layout.slot_backing_size
            assert int(conv_t.data_ptr()) == slot_addr + layout.r1_offset
            assert int(ssm_t.data_ptr()) == slot_addr + layout.r2_offset
            assert conv_t.stride(0) * conv_t.element_size() == layout.state_stride
            assert ssm_t.stride(0) * ssm_t.element_size() == layout.state_stride
            layer_group_idx.append(gid_to_idx[gid])
            layer_slot_idx.append(slot)

        self.layer_group_idx = torch.tensor(layer_group_idx, dtype=torch.int32, device=device)
        self.layer_slot_idx = torch.tensor(layer_slot_idx, dtype=torch.int32, device=device)

        conv_bytes = int(first_conv[0].numel() * first_conv.element_size())
        assert conv_bytes % 4 == 0
        ssm_int8_bytes, scale_fp32_bytes, packed_slot_bytes = _packed_gdn_slot_bytes(num_v_heads, d_v, d_k, conv_bytes)
        slab_capacity = layout.r0_page_bytes // packed_slot_bytes
        assert slab_capacity >= 1

        has_ple = layout.ple_layer_name is not None
        ple_base_ptr = ple_stride = ple_bytes = 0
        ple_r5_slots = 1
        if layout.ple_layer_name is not None:
            ple_t = static_forward_context[layout.ple_layer_name].kv_cache[0]
            ple_base_ptr = int(ple_t.data_ptr())
            ple_stride = int(ple_t.stride(0) * ple_t.element_size())
            ple_bytes = int(ple_t[0].numel() * ple_t.element_size())
            ple_r5_slots = (ple_bytes + layout.r5_page_bytes - 1) // layout.r5_page_bytes
            assert ple_bytes % 4 == 0 and layout.r5_page_bytes % 4 == 0
            assert slab_capacity * ple_r5_slots <= layout.slot_count

        self._kernel_kwargs: dict[str, Any] = {
            "num_v_heads": num_v_heads,
            "backing_ptr": backing_ptr,
            "slot_backing_size": layout.slot_backing_size,
            "state_stride": layout.state_stride,
            "r0_offset": layout.r0_offset,
            "r1_offset": layout.r1_offset,
            "r2_offset": layout.r2_offset,
            "r5_offset": layout.r5_offset,
            "r5_stride": layout.r5_stride,
            "r5_page_bytes": layout.r5_page_bytes,
            "packed_slot_bytes": packed_slot_bytes,
            "ssm_int8_bytes": ssm_int8_bytes,
            "scale_fp32_bytes": scale_fp32_bytes,
            "conv_bytes": conv_bytes,
            "ple_base_ptr": ple_base_ptr,
            "ple_stride": ple_stride,
            "ple_bytes": ple_bytes,
            "num_gdn_groups": num_gdn_groups,
            "d_v": d_v,
            "d_k": d_k,
            "has_ple": has_ple,
            "ple_r5_slots": ple_r5_slots,
        }
        self._init_op_buffers()
        self.enabled = True
        logger.info(
            "StateTierWorkerContext ready: %d GDN layers (%d groups), SSM=(%d,%d,%d), packed=%dB (%d:1), PLE=%s (%dB)",
            len(layout.gdn_owners),
            num_gdn_groups,
            num_v_heads,
            d_v,
            d_k,
            packed_slot_bytes,
            slab_capacity,
            has_ple,
            ple_bytes,
        )

    def _init_op_buffers(self) -> None:
        """Allocate fixed-depth pinned host/device op staging rings."""
        # 8-slot pinned ring with per-slot completion events prevents overwriting
        # pinned host memory while an earlier async H2D copy is still in flight.
        self._ring_size = _OP_RING_SLOTS
        self._ring_idx = 0
        self._buf_cap = _INITIAL_OP_CAP
        self._ops_slot_events: list[Any] = [None] * self._ring_size
        self._alloc_ring(self._buf_cap)

    def _alloc_ring(self, cap: int) -> None:
        pin = self.device.type != "cpu"
        self._ops_cpu_ring = [
            torch.empty((cap, self.op_stride), dtype=torch.int32, pin_memory=pin) for _ in range(self._ring_size)
        ]
        self._ops_npu_ring = [
            torch.empty((cap, self.op_stride), dtype=torch.int32, device=self.device) for _ in range(self._ring_size)
        ]
        self._ops_slot_events = [None] * self._ring_size

    def _stage_ops(self, ops: list[tuple[int, ...]]) -> torch.Tensor:
        n = len(ops)
        slot = self._ring_idx
        self._ring_idx = (slot + 1) % self._ring_size
        is_npu = self.device.type == "npu" and hasattr(torch, "npu")
        if n > self._buf_cap:
            # Wait for any in-flight async H2D copies from older ring slots before dropping them.
            if is_npu:
                torch.npu.current_stream(self.device).synchronize()
            self._buf_cap = max(n, self._buf_cap * 2)
            self._alloc_ring(self._buf_cap)
        elif is_npu:
            # Guard normal modulo wrap-around: wait until the previous async H2D
            # reading this pinned host slot has finished before overwriting it.
            prev_event = self._ops_slot_events[slot]
            if prev_event is not None:
                prev_event.synchronize()
                self._ops_slot_events[slot] = None
        cpu_view = self._ops_cpu_ring[slot][:n]
        cpu_view.copy_(torch.tensor(ops, dtype=torch.int32))
        npu_view = self._ops_npu_ring[slot][:n]
        npu_view.copy_(cpu_view, non_blocking=self.device.type != "cpu")
        if is_npu:
            event = torch.npu.Event()
            event.record(torch.npu.current_stream(self.device))
            self._ops_slot_events[slot] = event
        return npu_view

    def _launch(self, ops: list[tuple[int, ...]], *, is_restore: bool) -> None:
        if not self.enabled or not ops:
            return
        launcher = launch_statetier_restore if is_restore else launch_statetier_snapshot
        launcher(self._stage_ops(ops), self.layer_group_idx, self.layer_slot_idx, **self._kernel_kwargs)

    def run_snapshots(self, ops: list[tuple[int, ...]]) -> None:
        """Quantize running FP32 states into N:1 packed INT8 resting checkpoints."""
        self._launch(ops, is_restore=False)

    def run_restores(self, ops: list[tuple[int, ...]]) -> None:
        """Dequantize N:1 packed INT8 resting checkpoints into exact FP32 running slots."""
        self._launch(ops, is_restore=True)
