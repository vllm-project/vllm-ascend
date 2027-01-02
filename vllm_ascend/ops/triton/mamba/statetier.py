# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""StateTier fused Ascend NPU kernels for value-axis INT8 checkpointing & restore.

Implements StateTier ("Run Exact, Rest Compressed", arXiv:2612.07603, Sec. 3.2):
- Value-axis symmetric INT8 quantization of GDN FP32 recurrent state ``S[H_v, D_v, D_k]``:
  ``s_v = max_k |S[h, v, k]| / 127.0``, ``q = clamp(round(S / s_v), -127, 127)``.
- Byte-exact N:1 slab packing inside shared hybrid slabs (``r0`` + optional ``r5``).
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
    r5_slot_backing_size: int | None = None

    @property
    def effective_r5_slot_backing_size(self) -> int:
        return self.slot_backing_size if self.r5_slot_backing_size is None else self.r5_slot_backing_size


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
    r5_slot_backing_size: tl.int64,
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
            inv_scale = tl.where(valid, 1.0 / tl.where(valid, raw_scale, 1.0), 0.0)
            q_f = x * inv_scale[:, None]
            q_f = tl.where(q_f >= 0.0, q_f + 0.5, q_f - 0.5)
            q_i32 = tl.maximum(tl.minimum(q_f.to(tl.int32), 127), -127)
            tl.store(ckpt_q_ptr + offs_2d, q_i32.to(tl.int8))
            tl.store(ckpt_s_ptr + rows, scale.to(tl.float32))

    if head_idx == 0:
        run_conv_addr = run_slot_base + r1_offset
        ckpt_conv_addr = ckpt_base + ssm_int8_bytes + scale_fp32_bytes
        src_addr = ckpt_conv_addr if IS_RESTORE else run_conv_addr
        dst_addr = run_conv_addr if IS_RESTORE else ckpt_conv_addr
        conv_src_ptr, conv_dst_ptr = src_addr.to(tl.pointer_type(tl.int32)), dst_addr.to(tl.pointer_type(tl.int32))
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
                        + (sub_slot * PLE_R5_SLOTS + k) * r5_slot_backing_size
                        + r5_offset
                        + ckpt_b0 * r5_stride
                    )
                    p_src = ple_ckpt_addr if IS_RESTORE else (ple_run_base + chunk_off)
                    p_dst = (ple_run_base + chunk_off) if IS_RESTORE else ple_ckpt_addr
                    ple_src_ptr, ple_dst_ptr = p_src.to(tl.pointer_type(tl.int32)), p_dst.to(tl.pointer_type(tl.int32))
                    chunk_i32 = chunk_bytes // 4
                    for i in range(0, chunk_i32, COPY_I32_BLOCK):
                        mask = (i + i32_offs) < chunk_i32
                        tl.store(ple_dst_ptr + i + i32_offs, tl.load(ple_src_ptr + i + i32_offs, mask=mask), mask=mask)


def _is_valid_ssm_head_shape(d_v: int, d_k: int) -> bool:
    return d_v > 0 and d_v % 16 == 0 and d_k in (64, 128, 256)


def _packed_gdn_slot_bytes(num_v_heads: int, d_v: int, d_k: int, conv_bytes: int) -> tuple[int, int, int]:
    ssm_int8_bytes, scale_fp32_bytes = num_v_heads * d_v * d_k, num_v_heads * d_v * 4
    return ssm_int8_bytes, scale_fp32_bytes, round_up(ssm_int8_bytes + scale_fp32_bytes + conv_bytes, 64)


def _is_block_contiguous(t: torch.Tensor) -> bool:
    return t.ndim >= 2 and t.shape[0] > 0 and t[0].is_contiguous()


def _launch_statetier_transfer(
    ops_npu: torch.Tensor, layer_group_idx: torch.Tensor, layer_slot_idx: torch.Tensor, *, is_restore: bool, **kw: Any
) -> None:
    """Validate shapes/alignment and launch ``statetier_state_transfer_kernel``."""
    num_gdn_groups, d_v, d_k = int(kw["num_gdn_groups"]), int(kw["d_v"]), int(kw["d_k"])
    conv_bytes, has_ple = int(kw["conv_bytes"]), bool(kw["has_ple"])
    ple_bytes, r5_page_bytes = int(kw["ple_bytes"]), int(kw["r5_page_bytes"])
    if num_gdn_groups <= 0:
        raise ValueError(f"Expected positive num_gdn_groups, got {num_gdn_groups}")
    op_stride = 2 * num_gdn_groups + 1
    if (
        ops_npu.ndim != 2
        or ops_npu.shape[1] != op_stride
        or ops_npu.dtype != torch.int32
        or not ops_npu.is_contiguous()
    ):
        raise ValueError(
            f"Expected int32 ops tensor of shape [N, {op_stride}] with contiguous layout, "
            f"got {ops_npu.shape} {ops_npu.dtype} (contiguous={ops_npu.is_contiguous()})"
        )
    if (
        layer_group_idx.ndim != 1
        or layer_slot_idx.ndim != 1
        or layer_group_idx.shape != layer_slot_idx.shape
        or layer_group_idx.dtype != torch.int32
        or layer_slot_idx.dtype != torch.int32
        or not layer_group_idx.is_contiguous()
        or not layer_slot_idx.is_contiguous()
        or layer_group_idx.device != ops_npu.device
        or layer_slot_idx.device != ops_npu.device
    ):
        raise ValueError(
            "Expected 1D contiguous int32 layer_group_idx and layer_slot_idx of equal length on the same device "
            "as ops_npu"
        )
    if not _is_valid_ssm_head_shape(d_v, d_k):
        raise ValueError(f"Unsupported GDN SSM head shape (d_v={d_v}, d_k={d_k})")
    if conv_bytes % 4 != 0 or (has_ple and (ple_bytes % 4 != 0 or r5_page_bytes % 4 != 0)):
        raise ValueError("StateTier conv and PLE byte sizes must be 4-byte aligned")
    num_ops, num_layers = int(ops_npu.shape[0]), int(layer_group_idx.shape[0])
    if num_ops == 0 or num_layers == 0:
        return
    r5_bank = kw["slot_backing_size"] if kw.get("r5_slot_backing_size") is None else kw["r5_slot_backing_size"]
    scalars = (
        kw["backing_ptr"],
        kw["slot_backing_size"],
        kw["state_stride"],
        kw["r0_offset"],
        kw["r1_offset"],
        kw["r2_offset"],
        kw["r5_offset"],
        kw["r5_stride"],
        r5_page_bytes,
        r5_bank,
        kw["packed_slot_bytes"],
        kw["ssm_int8_bytes"],
        kw["scale_fp32_bytes"],
        conv_bytes,
        kw["ple_base_ptr"],
        kw["ple_stride"],
        ple_bytes,
    )
    constexprs = {"NUM_GDN_GROUPS": num_gdn_groups, "OP_STRIDE": op_stride, "D_V": d_v, "D_K": d_k, "ROW_TILE": 16}
    constexprs |= {
        "COPY_I32_BLOCK": 512,
        "HAS_PLE": has_ple,
        "PLE_R5_SLOTS": kw["ple_r5_slots"],
        "IS_RESTORE": is_restore,
    }
    statetier_state_transfer_kernel[(num_ops, num_layers, int(kw["num_v_heads"]))](
        ops_npu, layer_group_idx, layer_slot_idx, *scalars, **constexprs
    )


def launch_statetier_snapshot(
    ops_npu: torch.Tensor, layer_group_idx: torch.Tensor, layer_slot_idx: torch.Tensor, **kwargs: Any
) -> None:
    """Launch fused StateTier value-axis INT8 snapshot kernel."""
    _launch_statetier_transfer(ops_npu, layer_group_idx, layer_slot_idx, is_restore=False, **kwargs)


def launch_statetier_restore(
    ops_npu: torch.Tensor, layer_group_idx: torch.Tensor, layer_slot_idx: torch.Tensor, **kwargs: Any
) -> None:
    """Launch fused StateTier INT8-to-FP32 restore kernel."""
    _launch_statetier_transfer(ops_npu, layer_group_idx, layer_slot_idx, is_restore=True, **kwargs)


@dataclass(frozen=True)
class _ResolvedStateTierSpec:
    conv_shape: tuple[int, ...]
    conv_dtype: torch.dtype
    conv_bytes: int
    ssm_shape: tuple[int, int, int]
    ssm_dtype: torch.dtype
    ssm_bytes: int
    ssm_int8_bytes: int
    scale_fp32_bytes: int
    packed_slot_bytes: int
    slab_capacity: int
    ple_shape: tuple[int, ...] | None
    ple_dtype: torch.dtype | None
    ple_bytes: int
    ple_r5_slots: int
    r5_num_blocks: int


def _resolve_statetier_specs(
    kv_cache_config: KVCacheConfig, layout: StateTierBackingLayout | None
) -> _ResolvedStateTierSpec | None:
    """Validate layout geometry and resolve per-layer GDN/PLE specs from ``KVCacheConfig``."""
    if layout is None or not layout.supports_r5_ple_checkpoint or not layout.gdn_owners:
        return None
    if (
        layout.slot_backing_size <= 0
        or layout.slot_count <= 0
        or layout.state_stride <= 0
        or layout.state_stride > layout.slot_backing_size
        or layout.r0_offset < 0
        or layout.r0_page_bytes <= 0
        or layout.r1_offset < 0
        or layout.r2_offset < 0
        or any(slot < 0 or slot >= layout.slot_count for _, _, slot in layout.gdn_owners)
    ):
        return None

    layer_specs: dict[str, MambaSpec] = {}
    for group in kv_cache_config.kv_cache_groups:
        for layer_name, spec in get_group_layer_layouts(group).items():
            if isinstance(spec, MambaSpec):
                layer_specs[layer_name] = spec

    gdn_spec: MambaSpec | None = None
    for layer_name, _, _ in layout.gdn_owners:
        spec = layer_specs.get(layer_name)
        if spec is None or len(spec.shapes) != 2 or len(spec.dtypes) != 2:
            return None
        if gdn_spec is None:
            gdn_spec = spec
        elif spec.shapes != gdn_spec.shapes or spec.dtypes != gdn_spec.dtypes:
            return None

    if gdn_spec is None:
        return None
    conv_shape = tuple(gdn_spec.shapes[0])
    ssm_shape_raw = tuple(gdn_spec.shapes[1])
    conv_dtype, ssm_dtype = gdn_spec.dtypes
    if len(ssm_shape_raw) != 3 or ssm_dtype != torch.float32:
        return None

    h_v, d_v, d_k = ssm_shape_raw
    conv_bytes = math.prod(conv_shape) * get_dtype_size(conv_dtype)
    ssm_bytes = h_v * d_v * d_k * get_dtype_size(ssm_dtype)
    if (
        h_v <= 0
        or not _is_valid_ssm_head_shape(d_v, d_k)
        or conv_bytes <= 0
        or conv_bytes % 4 != 0
        or layout.r1_offset + conv_bytes > layout.state_stride
        or layout.r2_offset + ssm_bytes > layout.state_stride
        or not (layout.r1_offset + conv_bytes <= layout.r2_offset or layout.r2_offset + ssm_bytes <= layout.r1_offset)
        or layout.r0_offset + layout.r0_page_bytes > layout.state_stride
    ):
        return None
    ssm_int8_bytes, scale_fp32_bytes, packed_slot_bytes = _packed_gdn_slot_bytes(h_v, d_v, d_k, conv_bytes)
    if (cap := layout.r0_page_bytes // packed_slot_bytes) < 1:
        return None

    ple_shape: tuple[int, ...] | None = None
    ple_dtype: torch.dtype | None = None
    ple_bytes = 0
    ple_r5_slots = 1
    r5_num_blocks = 0
    if layout.ple_layer_name is not None:
        ple_spec = layer_specs.get(layout.ple_layer_name)
        if ple_spec is None or len(ple_spec.shapes) != 1 or len(ple_spec.dtypes) != 1:
            return None
        ple_shape, ple_dtype = tuple(ple_spec.shapes[0]), ple_spec.dtypes[0]
        ple_bytes = math.prod(ple_shape) * get_dtype_size(ple_dtype)
        if (
            ple_bytes <= 0
            or ple_bytes % 4 != 0
            or layout.r5_page_bytes <= 0
            or layout.r5_page_bytes % 4 != 0
            or layout.r5_stride < layout.r5_page_bytes
            or layout.r5_offset < 0
        ):
            return None
        ple_r5_slots = (ple_bytes + layout.r5_page_bytes - 1) // layout.r5_page_bytes
        if cap * ple_r5_slots > layout.slot_count:
            return None
        r5_local_span = (
            layout.slot_backing_size - layout.r5_offset
            if layout.r5_slot_backing_size is None
            else layout.r5_slot_backing_size
        )
        if r5_local_span < layout.r5_page_bytes:
            return None
        r5_num_blocks = (r5_local_span - layout.r5_page_bytes) // layout.r5_stride + 1

    return _ResolvedStateTierSpec(
        conv_shape=conv_shape,
        conv_dtype=conv_dtype,
        conv_bytes=conv_bytes,
        ssm_shape=(h_v, d_v, d_k),
        ssm_dtype=ssm_dtype,
        ssm_bytes=ssm_bytes,
        ssm_int8_bytes=ssm_int8_bytes,
        scale_fp32_bytes=scale_fp32_bytes,
        packed_slot_bytes=packed_slot_bytes,
        slab_capacity=cap,
        ple_shape=ple_shape,
        ple_dtype=ple_dtype,
        ple_bytes=ple_bytes,
        ple_r5_slots=ple_r5_slots,
        r5_num_blocks=r5_num_blocks,
    )


def compute_statetier_slab_capacity(
    kv_cache_config: KVCacheConfig, backing_layout: StateTierBackingLayout | None = None
) -> int | None:
    """Compute exact INT8 checkpoint packing factor per slab for an eligible hybrid layout."""
    spec = _resolve_statetier_specs(kv_cache_config, backing_layout)
    return None if spec is None else spec.slab_capacity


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
        self.device, self.enabled = device, False
        layout = backing_layout
        spec = _resolve_statetier_specs(kv_cache_config, layout)
        if layout is None or spec is None:
            return

        gdn_group_ids = sorted({gid for _, gid, _ in layout.gdn_owners})
        gid_to_idx = {gid: i for i, gid in enumerate(gdn_group_ids)}
        num_gdn_groups = len(gdn_group_ids)
        self._num_gdn_groups = num_gdn_groups
        self.op_stride = 2 * num_gdn_groups + 1

        num_v_heads, d_v, d_k = spec.ssm_shape
        conv_bytes, ssm_bytes = spec.conv_bytes, spec.ssm_bytes
        first_layer, _, first_slot = layout.gdn_owners[0]
        first_conv = static_forward_context[first_layer].kv_cache[0]
        if first_conv.device != device:
            raise ValueError(f"GDN state tensors for {first_layer} must reside on {device}")
        backing_ptr = int(first_conv.data_ptr()) - first_slot * layout.slot_backing_size - layout.r1_offset
        backing_storage = first_conv.untyped_storage()
        backing_alloc_start = int(backing_storage.data_ptr())
        backing_alloc_end = backing_alloc_start + int(backing_storage.nbytes())
        if backing_ptr < backing_alloc_start:
            raise ValueError(f"GDN backing pointer underflows storage allocation for {first_layer}")

        layer_group_idx, layer_slot_idx = [], []
        group_num_blocks: list[int | None] = [None] * num_gdn_groups
        for layer_name, gid, slot in layout.gdn_owners:
            conv_t, ssm_t = static_forward_context[layer_name].kv_cache[:2]
            if conv_t.device != device or ssm_t.device != device:
                raise ValueError(f"GDN state tensors for {layer_name} must reside on {device}")
            if conv_t.dtype != spec.conv_dtype or ssm_t.dtype != spec.ssm_dtype:
                raise ValueError(f"Mismatched GDN dtypes for {layer_name}: conv={conv_t.dtype}, ssm={ssm_t.dtype}")
            if (
                tuple(conv_t.shape[1:]) != spec.conv_shape
                or tuple(ssm_t.shape[1:]) != spec.ssm_shape
                or conv_t.shape[0] <= 0
                or conv_t.shape[0] != ssm_t.shape[0]
            ):
                raise ValueError(
                    f"Mismatched GDN shapes for {layer_name}: conv={tuple(conv_t.shape)}, ssm={tuple(ssm_t.shape)}"
                )
            if not _is_block_contiguous(conv_t) or not _is_block_contiguous(ssm_t):
                raise ValueError(f"GDN state tensors for {layer_name} must be contiguous within each block")
            if (
                int(conv_t[0].numel() * conv_t.element_size()) != conv_bytes
                or int(ssm_t[0].numel() * ssm_t.element_size()) != ssm_bytes
            ):
                raise ValueError(f"Mismatched GDN effective byte sizes for {layer_name}")
            slot_addr = backing_ptr + slot * layout.slot_backing_size
            if (
                int(conv_t.data_ptr()) != slot_addr + layout.r1_offset
                or int(ssm_t.data_ptr()) != slot_addr + layout.r2_offset
                or conv_t.stride(0) * conv_t.element_size() != layout.state_stride
                or ssm_t.stride(0) * ssm_t.element_size() != layout.state_stride
            ):
                raise ValueError(f"GDN backing address or stride mismatch for {layer_name}")
            num_blocks = int(conv_t.shape[0])
            max_gdn_slot_end = (num_blocks - 1) * layout.state_stride + max(
                layout.r0_offset + layout.r0_page_bytes,
                layout.r1_offset + conv_bytes,
                layout.r2_offset + ssm_bytes,
            )
            if max_gdn_slot_end > layout.slot_backing_size:
                raise ValueError(f"GDN blocks exceed slot_backing_size={layout.slot_backing_size} for {layer_name}")
            conv_alloc_start = int(conv_t.untyped_storage().data_ptr())
            conv_alloc_end = conv_alloc_start + int(conv_t.untyped_storage().nbytes())
            ssm_alloc_start = int(ssm_t.untyped_storage().data_ptr())
            ssm_alloc_end = ssm_alloc_start + int(ssm_t.untyped_storage().nbytes())
            if (
                slot_addr < backing_alloc_start
                or slot_addr + max_gdn_slot_end > backing_alloc_end
                or int(conv_t.data_ptr()) < conv_alloc_start
                or int(conv_t.data_ptr()) + (num_blocks - 1) * layout.state_stride + conv_bytes > conv_alloc_end
                or int(ssm_t.data_ptr()) < ssm_alloc_start
                or int(ssm_t.data_ptr()) + (num_blocks - 1) * layout.state_stride + ssm_bytes > ssm_alloc_end
            ):
                raise ValueError(f"GDN backing allocation out of bounds for {layer_name}")
            g_idx = gid_to_idx[gid]
            if group_num_blocks[g_idx] is None:
                group_num_blocks[g_idx] = num_blocks
            elif group_num_blocks[g_idx] != num_blocks:
                raise ValueError(f"Mismatched block count for {layer_name} in group {gid}")
            layer_group_idx.append(g_idx)
            layer_slot_idx.append(slot)

        self._layer_group_slots = tuple(zip(layer_group_idx, layer_slot_idx))
        self.layer_group_idx = torch.tensor(layer_group_idx, dtype=torch.int32, device=device)
        self.layer_slot_idx = torch.tensor(layer_slot_idx, dtype=torch.int32, device=device)

        ssm_int8_bytes, scale_fp32_bytes, packed_slot_bytes = (
            spec.ssm_int8_bytes,
            spec.scale_fp32_bytes,
            spec.packed_slot_bytes,
        )
        slab_capacity = spec.slab_capacity
        self._slab_capacity = slab_capacity

        run_block_limits = [int(n) for n in group_num_blocks if n is not None]
        ckpt_block_limits = list(run_block_limits)

        has_ple = layout.ple_layer_name is not None
        ple_base_ptr = ple_stride = ple_bytes = 0
        ple_r5_slots = spec.ple_r5_slots
        if layout.ple_layer_name is not None:
            ple_t = static_forward_context[layout.ple_layer_name].kv_cache[0]
            if ple_t.device != device:
                raise ValueError(f"PLE tensor for {layout.ple_layer_name} must reside on {device}")
            if ple_t.dtype != spec.ple_dtype:
                raise ValueError(
                    f"Mismatched PLE dtype for {layout.ple_layer_name}: got {ple_t.dtype}, expected {spec.ple_dtype}"
                )
            if ple_t.shape[0] <= 0 or tuple(ple_t.shape[1:]) != spec.ple_shape:
                raise ValueError(
                    f"Mismatched PLE shape for {layout.ple_layer_name}: "
                    f"got {tuple(ple_t.shape)}, expected (*, *{spec.ple_shape})"
                )
            if not _is_block_contiguous(ple_t):
                raise ValueError(f"PLE tensor for {layout.ple_layer_name} must be contiguous within each block")
            ple_base_ptr = int(ple_t.data_ptr())
            ple_stride = int(ple_t.stride(0) * ple_t.element_size())
            ple_bytes = int(ple_t[0].numel() * ple_t.element_size())
            if ple_bytes != spec.ple_bytes or ple_stride < ple_bytes:
                raise ValueError(
                    f"Invalid PLE layout for {layout.ple_layer_name}: bytes={ple_bytes}, stride={ple_stride}"
                )
            ple_alloc_start = int(ple_t.untyped_storage().data_ptr())
            ple_alloc_end = ple_alloc_start + int(ple_t.untyped_storage().nbytes())
            ple_run_end = ple_base_ptr + (int(ple_t.shape[0]) - 1) * ple_stride + ple_bytes
            if ple_base_ptr < ple_alloc_start or ple_run_end > ple_alloc_end:
                raise ValueError(f"PLE tensor allocation out of bounds for {layout.ple_layer_name}")
            r5_ckpt_blocks = min(ckpt_block_limits[0], spec.r5_num_blocks)
            r5_bank_size = layout.effective_r5_slot_backing_size
            max_r5_slot = slab_capacity * ple_r5_slots - 1
            last_chunk_bytes = ple_bytes - (ple_r5_slots - 1) * layout.r5_page_bytes
            r5_start = backing_ptr + layout.r5_offset
            r5_end = r5_start + max_r5_slot * r5_bank_size + (r5_ckpt_blocks - 1) * layout.r5_stride + last_chunk_bytes
            if r5_start < backing_alloc_start or r5_end > backing_alloc_end:
                raise ValueError(f"R5 backing allocation out of bounds for {layout.ple_layer_name}")
            run_block_limits[0] = min(run_block_limits[0], int(ple_t.shape[0]))
            ckpt_block_limits[0] = r5_ckpt_blocks

        self._run_block_limits = tuple(run_block_limits)
        self._ckpt_block_limits = tuple(ckpt_block_limits)

        kw: dict[str, Any] = {"num_v_heads": num_v_heads, "backing_ptr": backing_ptr, "d_v": d_v, "d_k": d_k}
        kw |= {"slot_backing_size": layout.slot_backing_size, "state_stride": layout.state_stride}
        kw |= {"r0_offset": layout.r0_offset, "r1_offset": layout.r1_offset, "r2_offset": layout.r2_offset}
        kw |= {"r5_offset": layout.r5_offset, "r5_stride": layout.r5_stride, "r5_page_bytes": layout.r5_page_bytes}
        kw |= {"r5_slot_backing_size": layout.effective_r5_slot_backing_size, "packed_slot_bytes": packed_slot_bytes}
        kw |= {"ssm_int8_bytes": ssm_int8_bytes, "scale_fp32_bytes": scale_fp32_bytes, "conv_bytes": conv_bytes}
        kw |= {"ple_base_ptr": ple_base_ptr, "ple_stride": ple_stride, "ple_bytes": ple_bytes}
        kw |= {"num_gdn_groups": num_gdn_groups, "has_ple": has_ple, "ple_r5_slots": ple_r5_slots}
        self._kernel_kwargs = kw
        self._init_op_buffers()
        self.enabled = True
        msg = "StateTierWorkerContext ready: %d GDN layers (%d groups), SSM=%s, packed=%dB (%d:1), PLE=%s (%dB)"
        logger.info(
            msg,
            len(layout.gdn_owners),
            num_gdn_groups,
            (num_v_heads, d_v, d_k),
            packed_slot_bytes,
            slab_capacity,
            has_ple,
            ple_bytes,
        )

    def _init_op_buffers(self) -> None:
        """Allocate fixed-depth pinned host/device op staging rings."""
        self._ring_size, self._ring_idx, self._buf_cap = _OP_RING_SLOTS, 0, _INITIAL_OP_CAP
        self._ops_slot_events: list[Any] = [None] * self._ring_size
        self._alloc_ring(self._buf_cap)

    def _alloc_ring(self, cap: int) -> None:
        pin = self.device.type != "cpu"
        sh = (cap, self.op_stride)
        self._ops_cpu_ring = [torch.empty(sh, dtype=torch.int32, pin_memory=pin) for _ in range(self._ring_size)]
        self._ops_npu_ring = [torch.empty(sh, dtype=torch.int32, device=self.device) for _ in range(self._ring_size)]
        self._ops_slot_events = [None] * self._ring_size

    def _validate_ops(self, ops: list[tuple[int, ...]], *, is_restore: bool) -> None:
        num_groups = self._num_gdn_groups
        run_limits, ckpt_limits, slab_cap = self._run_block_limits, self._ckpt_block_limits, self._slab_capacity
        kw = self._kernel_kwargs
        backing_ptr = int(kw["backing_ptr"])
        slot_backing_size, state_stride = int(kw["slot_backing_size"]), int(kw["state_stride"])
        r0_offset, r1_offset, r2_offset = int(kw["r0_offset"]), int(kw["r1_offset"]), int(kw["r2_offset"])
        packed_slot_bytes = int(kw["packed_slot_bytes"])
        conv_bytes = int(kw["conv_bytes"])
        ssm_bytes = int(kw["num_v_heads"]) * int(kw["d_v"]) * int(kw["d_k"]) * 4
        packed_used_bytes = int(kw["ssm_int8_bytes"]) + int(kw["scale_fp32_bytes"]) + conv_bytes
        has_ple = bool(kw["has_ple"])
        ple_base_ptr, ple_stride, ple_bytes = int(kw["ple_base_ptr"]), int(kw["ple_stride"]), int(kw["ple_bytes"])
        ple_r5_slots = int(kw["ple_r5_slots"])
        r5_offset, r5_stride = int(kw["r5_offset"]), int(kw["r5_stride"])
        r5_page_bytes, r5_bank_size = int(kw["r5_page_bytes"]), int(kw["r5_slot_backing_size"])

        reads: list[tuple[int, int]] = []
        writes: list[tuple[int, int]] = []
        run_dst = writes if is_restore else reads
        ckpt_dst = reads if is_restore else writes
        for idx, op in enumerate(ops):
            if len(op) != self.op_stride:
                raise ValueError(f"Expected op record of width {self.op_stride} at index {idx}, got {len(op)}")
            sub_slot = op[2 * num_groups]
            if not (0 <= sub_slot < slab_cap):
                raise ValueError(f"sub_slot {sub_slot} out of bounds [0, {slab_cap}) at op index {idx}")
            for g in range(num_groups):
                run_blk, ckpt_blk = op[g], op[num_groups + g]
                if not (0 <= run_blk < run_limits[g]):
                    raise ValueError(
                        f"run_blk {run_blk} out of bounds [0, {run_limits[g]}) for group {g} at op index {idx}"
                    )
                if not (0 <= ckpt_blk < ckpt_limits[g]):
                    raise ValueError(
                        f"ckpt_blk {ckpt_blk} out of bounds [0, {ckpt_limits[g]}) for group {g} at op index {idx}"
                    )
            for g, s in self._layer_group_slots:
                slot_base = backing_ptr + s * slot_backing_size
                run_base = slot_base + op[g] * state_stride
                run_dst.append((run_base + r1_offset, run_base + r1_offset + conv_bytes))
                run_dst.append((run_base + r2_offset, run_base + r2_offset + ssm_bytes))
                ckpt_base = slot_base + op[num_groups + g] * state_stride + r0_offset + sub_slot * packed_slot_bytes
                ckpt_dst.append((ckpt_base, ckpt_base + packed_used_bytes))
            if has_ple:
                ple_run = ple_base_ptr + op[0] * ple_stride
                run_dst.append((ple_run, ple_run + ple_bytes))
                ckpt_b0 = op[num_groups]
                for k in range(ple_r5_slots):
                    chunk_bytes = min(r5_page_bytes, ple_bytes - k * r5_page_bytes)
                    if chunk_bytes > 0:
                        r5_addr = (
                            backing_ptr + (sub_slot * ple_r5_slots + k) * r5_bank_size + r5_offset + ckpt_b0 * r5_stride
                        )
                        ckpt_dst.append((r5_addr, r5_addr + chunk_bytes))

        kind = "restore" if is_restore else "snapshot"
        writes.sort()
        for i in range(1, len(writes)):
            if writes[i - 1][1] > writes[i][0]:
                raise ValueError(
                    f"Conflicting {kind} write-write access in batch: {writes[i - 1]} overlaps {writes[i]}"
                )
        reads.sort()
        wi, nw = 0, len(writes)
        for r_start, r_end in reads:
            while wi < nw and writes[wi][1] <= r_start:
                wi += 1
            if wi < nw and writes[wi][0] < r_end:
                raise ValueError(
                    f"Conflicting {kind} read-write access in batch: {(r_start, r_end)} overlaps {writes[wi]}"
                )

    def _stage_ops(self, ops: list[tuple[int, ...]], *, is_restore: bool = False) -> torch.Tensor:
        self._validate_ops(ops, is_restore=is_restore)
        n, slot = len(ops), self._ring_idx
        self._ring_idx = (slot + 1) % self._ring_size
        npu_mod = getattr(torch, "npu", None) if self.device.type == "npu" else None
        if n > self._buf_cap:
            # Wait for any in-flight async H2D copies from older ring slots before dropping them.
            if npu_mod is not None:
                npu_mod.current_stream(self.device).synchronize()
            self._buf_cap = max(n, self._buf_cap * 2)
            self._alloc_ring(self._buf_cap)
        elif npu_mod is not None and (prev_event := self._ops_slot_events[slot]) is not None:
            # Guard modulo wrap-around: wait until the prior async H2D from this pinned slot finishes.
            prev_event.synchronize()
            self._ops_slot_events[slot] = None
        cpu_view, npu_view = self._ops_cpu_ring[slot][:n], self._ops_npu_ring[slot][:n]
        cpu_view.copy_(torch.tensor(ops, dtype=torch.int32))
        npu_view.copy_(cpu_view, non_blocking=self.device.type != "cpu")
        if npu_mod is not None:
            event = npu_mod.Event()
            event.record(npu_mod.current_stream(self.device))
            self._ops_slot_events[slot] = event
        return npu_view

    def _launch(self, ops: list[tuple[int, ...]], *, is_restore: bool) -> None:
        if self.enabled and ops:
            launcher = launch_statetier_restore if is_restore else launch_statetier_snapshot
            launcher(
                self._stage_ops(ops, is_restore=is_restore),
                self.layer_group_idx,
                self.layer_slot_idx,
                **self._kernel_kwargs,
            )

    def run_snapshots(self, ops: list[tuple[int, ...]]) -> None:
        """Quantize running FP32 states into N:1 packed INT8 resting checkpoints."""
        self._launch(ops, is_restore=False)

    def run_restores(self, ops: list[tuple[int, ...]]) -> None:
        """Dequantize N:1 packed INT8 resting checkpoints into exact FP32 running slots."""
        self._launch(ops, is_restore=True)
