#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Direct decode KV outputs and the recent-page region of each request's resident cache.

Each layer reserves three contiguous regions in its HBM topk buffer:
- ordinary LRU slots [0, C) per request,
- recent-page ring [C, C + H) per request (H = block_size),
- shared temporary QKV output bank T at the tail of the buffer.

Current-step decode KV is written directly into T via ``torch.ops.kv_decode.kv_out``,
copied to the request's recent page, and archived asynchronously to Host DDR via
MemFabric D2H. Echo then only allocates ordinary LRU slots and emits historical miss
descriptors for the paged loader.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


if HAS_TRITON:

    @triton.jit
    def writeback_rows(
        owners,
        ids,
        host_slots,
        k_rows,
        v_rows,
        k_cache,
        v_cache,
        src,
        dst,
        sizes,
        count,
        host_k,
        host_v,
        kd: tl.constexpr,
        vd: tl.constexpr,
        stride: tl.constexpr,
        ordinary: tl.constexpr,
        page: tl.constexpr,
        host_rows: tl.constexpr,
        requests: tl.constexpr,
        n: tl.constexpr,
    ):
        row = tl.program_id(0)
        owner = tl.load(owners + row)
        slot = tl.load(host_slots + row).to(tl.int64)
        owner_ok = (owner >= 0) & (owner < requests)
        valid = owner_ok & (tl.load(ids + owner, mask=owner_ok, other=0) != 0)
        valid &= (slot >= 0) & (slot < host_rows)
        if valid:
            # Retain accepted predecessors across the next QKV write. Replayed
            # speculative positions overwrite the same entries before consumption.
            recent = owner * stride + ordinary + slot % page
            kc = tl.arange(0, kd)
            vc = tl.arange(0, vd)
            tl.store(k_cache + recent * kd + kc, tl.load(k_rows + row * kd + kc))
            tl.store(v_cache + recent * vd + vc, tl.load(v_rows + row * vd + vc))
        slot = tl.where(valid, slot, 0)
        tl.store(src + row, (k_rows + row * kd).to(tl.int64))
        tl.store(src + n + row, (v_rows + row * vd).to(tl.int64))
        tl.store(dst + row, host_k + slot * (kd * 2))
        tl.store(dst + n + row, host_v + slot * (vd * 2))
        tl.store(sizes + row, tl.where(valid, kd * 2, 0))
        tl.store(sizes + n + row, tl.where(valid, vd * 2, 0))
        if row == 0:
            tl.store(count, 2 * n)

    @triton.jit
    def advance_recent(
        ids,
        ends,
        stable_by_row,
        last_ids,
        low,
        previous_end,
        reset,
        batch: tl.constexpr,
        rows: tl.constexpr,
        width: tl.constexpr,
        page: tl.constexpr,
        lanes: tl.constexpr,
    ):
        i = tl.arange(0, lanes)
        active = i < batch
        start = tl.load(ends + i - 1, mask=active & (i > 0), other=0)
        end = tl.load(ends + i, mask=active, other=0)
        id_now = tl.load(ids + i, mask=active, other=0)
        same = id_now == tl.load(last_ids + i, mask=active, other=0)
        stable = tl.load(stable_by_row + tl.minimum(tl.maximum(start, 0), rows - 1), mask=active, other=0)
        old_low = tl.load(low + i, mask=active, other=0)
        old_end = tl.load(previous_end + i, mask=active, other=0)
        contiguous = same & (stable >= old_low) & (stable <= old_end)
        length = tl.where(id_now != 0, tl.minimum(tl.maximum(end - start, 0), width), 0)
        high = stable + length
        floor = tl.maximum(tl.where(contiguous, old_low, stable), high - page)
        tl.store(low + i, floor, mask=active)
        tl.store(previous_end + i, high, mask=active)
        tl.store(reset + i, ~contiguous, mask=active)
        tl.store(last_ids + i, id_now, mask=active)

    @triton.jit
    def store_packed_c8(
        owners,
        ids,
        host_slots,
        packed,
        cache,
        src,
        dst,
        sizes,
        count,
        host,
        bank: tl.constexpr,
        stride: tl.constexpr,
        capacity: tl.constexpr,
        page: tl.constexpr,
        host_rows: tl.constexpr,
        requests: tl.constexpr,
        n: tl.constexpr,
    ):
        row = tl.program_id(0)
        owner = tl.load(owners + row)
        slot = tl.load(host_slots + row).to(tl.int64)
        ok = (owner >= 0) & (owner < requests)
        valid = ok & (tl.load(ids + owner, mask=ok, other=0) != 0) & (slot >= 0) & (slot < host_rows)
        # Use int32 views for exact 656-byte (164 x int32) copies, including FP32 scales.
        col = tl.arange(0, 256)
        data = tl.load(packed + row * 164 + col, mask=col < 164, other=0)
        target = cache + (bank + row) * 164
        tl.store(target + col, data, mask=col < 164)
        if valid:
            recent = owner * stride + capacity + slot % page
            tl.store(cache + recent * 164 + col, data, mask=col < 164)
        # MemFabric expects a pair of address lists. Split after the BF16 rope (640 + 16).
        destination = host + tl.where(valid, slot, 0) * 656
        tl.store(src + row, target.to(tl.int64))
        tl.store(src + n + row, (target + 160).to(tl.int64))
        tl.store(dst + row, destination)
        tl.store(dst + n + row, destination + 640)
        tl.store(sizes + row, tl.where(valid, 640, 0))
        tl.store(sizes + n + row, tl.where(valid, 16, 0))
        if row == 0:
            tl.store(count, 2 * n)

    @triton.jit
    def commit_bank_packed_c8(
        owners,
        ids,
        host_slots,
        cache,
        src,
        dst,
        sizes,
        count,
        host,
        bank: tl.constexpr,
        stride: tl.constexpr,
        capacity: tl.constexpr,
        page: tl.constexpr,
        host_rows: tl.constexpr,
        requests: tl.constexpr,
        n: tl.constexpr,
    ):
        row = tl.program_id(0)
        owner = tl.load(owners + row)
        slot = tl.load(host_slots + row).to(tl.int64)
        ok = (owner >= 0) & (owner < requests)
        valid = ok & (tl.load(ids + owner, mask=ok, other=0) != 0) & (slot >= 0) & (slot < host_rows)
        target = cache + (bank + row) * 164
        if valid:
            col = tl.arange(0, 256)
            data = tl.load(target + col, mask=col < 164, other=0)
            recent = owner * stride + capacity + slot % page
            tl.store(cache + recent * 164 + col, data, mask=col < 164)
        destination = host + tl.where(valid, slot, 0) * 656
        tl.store(src + row, target.to(tl.int64))
        tl.store(src + n + row, (target + 160).to(tl.int64))
        tl.store(dst + row, destination)
        tl.store(dst + n + row, destination + 640)
        tl.store(sizes + row, tl.where(valid, 640, 0))
        tl.store(sizes + n + row, tl.where(valid, 16, 0))
        if row == 0:
            tl.store(count, 2 * n)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _load_decode_kv_out_library() -> None:
    if hasattr(torch.ops, "kv_decode") and hasattr(torch.ops.kv_decode, "kv_out"):
        return
    so_path = os.environ.get("KV_DECODE_OUT_SO")
    if not so_path:
        default_so = (
            Path(__file__).resolve().parents[4]
            / "csrc/attention/kv_paged_plan_load_slice/libkv_decode_out.so"
        )
        if default_so.exists():
            so_path = str(default_so)
    if not so_path:
        raise RuntimeError(
            "Direct decode slots requires torch.ops.kv_decode.kv_out or KV_DECODE_OUT_SO to be set."
        )
    if str(so_path) not in torch.ops.loaded_libraries:
        torch.ops.load_library(str(so_path))


class RecentPositions:
    """One page of recent positions, shared by the plan owners and their successors."""

    def __init__(self, plan: Any, page: int):
        self.page = page
        self.low = torch.zeros_like(plan.avail)
        self.end = torch.zeros_like(plan.avail)

    def advance(
        self,
        ids: torch.Tensor,
        ends: torch.Tensor,
        stable_by_row: torch.Tensor,
        previous_ids: torch.Tensor,
        plan: Any,
    ) -> torch.Tensor:
        floor = self.low[: ids.numel()]
        if not HAS_TRITON or ids.device.type == "cpu":
            batch = ids.numel()
            rows = stable_by_row.numel()
            for i in range(batch):
                start = int(ends[i - 1].item()) if i > 0 else 0
                end = int(ends[i].item())
                id_now = int(ids[i].item())
                same = id_now == int(previous_ids[i].item())
                s_idx = min(max(start, 0), rows - 1)
                stable = int(stable_by_row[s_idx].item())
                old_low = int(self.low[i].item())
                old_end = int(self.end[i].item())
                contiguous = same and (stable >= old_low) and (stable <= old_end)
                length = min(max(end - start, 0), plan.width) if id_now != 0 else 0
                high = stable + length
                new_floor = max(old_low if contiguous else stable, high - self.page)
                self.low[i] = new_floor
                self.end[i] = high
                plan.reset[i] = not contiguous
                previous_ids[i] = id_now
            return floor

        lanes = 1 << (ids.numel() - 1).bit_length() if ids.numel() > 0 else 1
        advance_recent[(1,)](
            ids,
            ends,
            stable_by_row,
            previous_ids,
            self.low,
            self.end,
            plan.reset,
            ids.numel(),
            stable_by_row.numel(),
            plan.width,
            self.page,
            lanes,
        )
        return floor


class DirectKV:
    """Manages the [ordinary C | recent H | shared output bank T] resident layout."""

    def __init__(self, manager: Any, *, load_library: bool = True):
        self.manager = manager
        rows, stride = manager.topk_buffers_k[0].shape[:2]
        self.page = manager.block_size
        self.capacity = manager.topk_buffer_size
        if stride != self.capacity + self.page or manager.decode_width > self.page:
            raise ValueError(
                "Direct decode slots requires topk_buffer stride == topk_buffer_size + block_size "
                f"(got stride={stride}, capacity={self.capacity}, page={self.page}, decode_width={manager.decode_width})"
            )
        device = manager.topk_buffers_k[0].device
        self.pages = torch.arange(rows * stride // self.page, device=device, dtype=torch.int32).view(
            rows, stride // self.page
        )
        width = manager.decode_width
        self.bank_pages = _cdiv(rows * width, self.page)
        self.bank_start = rows * stride
        shared_pages = torch.arange(
            self.bank_start // self.page,
            self.bank_start // self.page + self.bank_pages,
            dtype=torch.int32,
            device=device,
        )
        self.pages = torch.cat((self.pages, shared_pages.expand(rows, -1)), dim=1)
        self.stride = stride
        self._bank_slots_i64 = torch.arange(
            self.bank_start,
            self.bank_start + self.bank_pages * self.page,
            dtype=torch.int64,
            device=device,
        )
        if load_library:
            _load_decode_kv_out_library()

    def bank_slots(self, rows: int) -> torch.Tensor:
        if rows > self._bank_slots_i64.numel():
            raise ValueError("decode batch exceeds the reserved QKV output bank")
        return self._bank_slots_i64[:rows]

    def planes(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.manager
        pages = self.bank_start // self.page + self.bank_pages
        planes = []
        for cache in (m.topk_buffers_k[layer], m.topk_buffers_v[layer]):
            heads, dim = cache.shape[-2:]
            planes.append(
                cache.as_strided(
                    (pages, self.page, heads, dim),
                    (self.page * heads * dim, heads * dim, dim, 1),
                )
            )
        return planes[0], planes[1]

    def resident_views(self, layer: int, rows: int, requests: int | None):
        m = self.manager
        k, v = self.planes(layer)
        req_count = rows if requests is None else requests
        return (
            k,
            v,
            m.current_slots_npu[:rows],
            self.pages[:req_count],
            m.resident_query_lens_npu[:rows],
            m.resident_seq_lens_npu[:rows],
        )

    def produce(
        self,
        attention: Any,
        kv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slots: torch.Tensor,
        metadata: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.manager
        layer = m._get_offload_layer_id(attention._offload_layer_name())
        k, v = self.planes(layer)
        rows = kv.size(0)
        if rows > self.bank_pages * self.page:
            raise ValueError("decode batch exceeds the reserved QKV output bank")
        k_rows = k.view(-1, k.size(-1))[self.bank_start : self.bank_start + rows]
        v_rows = v.view(-1, 1, 1, v.size(-1))[self.bank_start : self.bank_start + rows]
        rms, rope = kv.view(rows, 1, 1, -1).split((k.size(-1), v.size(-1)), dim=-1)
        torch.ops.kv_decode.kv_out(
            rms.reshape(rows, -1),
            attention.kv_a_layernorm.weight,
            attention.kv_a_layernorm.variance_epsilon,
            rope,
            cos,
            sin,
            k_rows,
            v_rows,
        )
        count = min(rows, slots.numel(), metadata.token_to_req.numel())
        writeback_rows[(count,)](
            metadata.token_to_req,
            metadata.req_ids_tensor,
            slots,
            k_rows,
            v_rows,
            k,
            v,
            m.d2h_src_ptrs_npu,
            m.d2h_dst_ptrs_npu,
            m.d2h_lengths_npu,
            m.d2h_size_npu,
            m.dvas_k_bases[layer],
            m.dvas_v_bases[layer],
            k.size(-1),
            v.size(-1),
            self.stride,
            self.capacity,
            self.page,
            m.k_caches_cpu[layer].size(0) * self.page,
            metadata.req_ids_tensor.numel(),
            count,
        )
        m._submit_kv_writeback(k.device)
        return v_rows, k_rows.view(rows, 1, 1, -1)


def pack_c8_kv(nope: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Quantize BF16 nope to FP8 E4M3FN and pack [nope(512B), rope(128B), scale(16B)]."""
    import torch_npu
    from vllm_ascend.hisparse.c8 import pack_c8_components

    q, scale = torch_npu.npu_dynamic_block_quant(
        nope.reshape(-1, 1, 512),
        dst_type=torch.float8_e4m3fn,
        row_block_size=1,
        col_block_size=128,
    )
    return pack_c8_components(q, rope.contiguous(), scale.contiguous())


class PackedDirectKV(DirectKV):
    """DirectKV variant storing C8 FP8 packed 656-byte rows in the K plane."""

    def __init__(self, manager: Any, *, load_library: bool = False):
        super().__init__(manager, load_library=load_library)

    def planes(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

        hot = self.manager.topk_buffers_k[layer]
        pages = self.bank_start // self.page + self.bank_pages
        k = hot.as_strided(
            (pages, self.page, 1, C8_ROW_BYTES),
            (self.page * C8_ROW_BYTES, C8_ROW_BYTES, C8_ROW_BYTES, 1),
        )
        return k, k

    def produce(
        self,
        attention: Any,
        kv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slots: torch.Tensor,
        metadata: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.manager
        layer = m._get_offload_layer_id(attention._offload_layer_name())
        k, _ = self.planes(layer)
        nope, rope = attention._compute_kv_only(kv, cos, sin)
        packed = pack_c8_kv(nope, rope)
        count = min(len(kv), slots.numel(), metadata.token_to_req.numel())
        if count <= 0 or count > self.bank_pages * self.page:
            raise ValueError("decode batch exceeds the reserved packed QKV output bank")
        store_packed_c8[(count,)](
            metadata.token_to_req,
            metadata.req_ids_tensor,
            slots,
            packed.view(torch.int32),
            k.view(torch.int32),
            m.d2h_src_ptrs_npu,
            m.d2h_dst_ptrs_npu,
            m.d2h_lengths_npu,
            m.d2h_size_npu,
            m.dvas_k_bases[layer],
            self.bank_start,
            self.stride,
            self.capacity,
            self.page,
            len(m.k_caches_cpu[layer]) * self.page,
            metadata.req_ids_tensor.numel(),
            count,
        )
        m._submit_kv_writeback(k.device)
        return rope, nope

    def commit_bank(self, layer: int, slots: torch.Tensor, metadata: Any, rows: int) -> None:
        m = self.manager
        k, _ = self.planes(layer)
        count = min(rows, slots.numel(), metadata.token_to_req.numel())
        if count <= 0 or count > self.bank_pages * self.page:
            raise ValueError("decode batch exceeds the reserved packed QKV output bank")
        commit_bank_packed_c8[(count,)](
            metadata.token_to_req,
            metadata.req_ids_tensor,
            slots,
            k.view(torch.int32),
            m.d2h_src_ptrs_npu,
            m.d2h_dst_ptrs_npu,
            m.d2h_lengths_npu,
            m.d2h_size_npu,
            m.dvas_k_bases[layer],
            self.bank_start,
            self.stride,
            self.capacity,
            self.page,
            len(m.k_caches_cpu[layer]) * self.page,
            metadata.req_ids_tensor.numel(),
            count,
        )
        m._submit_kv_writeback(k.device)
