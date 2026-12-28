# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.distributed.eplb.tensor_ops import EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

_SMALL_ASSIGNMENT_LIMIT = 2048
_MEDIUM_ASSIGNMENT_LIMIT = 8192
_SMALL_TILE = 64
_MEDIUM_TILE = 128
_LARGE_TILE = 1024
_MAX_RECORD_BLOCK_SIZE = 256


def _mapping_block_size(numel: int) -> int:
    # Small tiles distribute decode and small prefills across more cores.
    # Large tiles amortize launch and memory-access setup in large prefills.
    if numel <= _SMALL_ASSIGNMENT_LIMIT:
        return _SMALL_TILE
    return _MEDIUM_TILE if numel <= _MEDIUM_ASSIGNMENT_LIMIT else _LARGE_TILE


@triton.jit(do_not_specialize=["numel"])
def _map_to_physical_kernel(
    topk_ids_ptr,
    routing_table_ptr,
    physical_ids_ptr,
    num_logical_experts,
    numel,
    routing_table_rows,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    logical_id = tl.load(topk_ids_ptr + offsets, mask=mask, other=-1)
    valid_logical_id = (logical_id >= 0) & (logical_id < num_logical_experts)
    safe_logical_id = tl.where(valid_logical_id, logical_id, 0)
    routing_row = (offsets // TOPK) % routing_table_rows
    routing_index = routing_row * num_logical_experts + safe_logical_id
    physical_id = tl.load(
        routing_table_ptr + routing_index,
        mask=mask & valid_logical_id,
        other=-1,
    )
    tl.store(physical_ids_ptr + offsets, physical_id, mask=mask)


class EplbMapKernel(AscendTritonJitKernel["EplbMapKernel.CompileKey"]):
    kernel = _map_to_physical_kernel
    # Explicit binding avoids Python signature binding on each routing call.
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        num_logical_experts: int
        topk: int
        block_size: int
        ids_dtype: torch.dtype

    def dispatch(self, *, num_logical_experts: int, topk: int, block_size: int, ids_dtype: torch.dtype) -> CompileKey:
        return self.CompileKey(
            num_logical_experts=num_logical_experts,
            topk=topk,
            block_size=block_size,
            ids_dtype=ids_dtype,
        )

    def get_warmup_keys(self, num_logical_experts: int, topk: int) -> list[CompileKey]:
        # Cover eager prefills beyond the graph buckets and both router ID types.
        return self._trace_dispatch(self.dispatch)(
            num_logical_experts=num_logical_experts,
            topk=topk,
            block_size=(_SMALL_TILE, _MEDIUM_TILE, _LARGE_TILE),
            ids_dtype=(torch.int32, torch.int64),
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        return dict(
            topk_ids=TritonWarmupTensor(compile_key.ids_dtype),
            routing_table=TritonWarmupTensor(torch.int32),
            physical_ids=TritonWarmupTensor(compile_key.ids_dtype),
            num_logical_experts=compile_key.num_logical_experts,
            numel=compile_key.block_size,
            routing_table_rows=EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS,
            topk=compile_key.topk,
            block_size=compile_key.block_size,
        )

    @kernel_launcher
    def __call__(
        self,
        topk_ids,
        routing_table,
        physical_ids,
        num_logical_experts: int,
        numel: int,
        routing_table_rows: int,
        topk: int,
        block_size: int,
    ) -> LaunchSpec:
        return (triton.cdiv(numel, block_size),), dict(
            topk_ids_ptr=topk_ids,
            routing_table_ptr=routing_table,
            physical_ids_ptr=physical_ids,
            num_logical_experts=num_logical_experts,
            numel=numel,
            routing_table_rows=routing_table_rows,
            TOPK=topk,
            BLOCK_SIZE=block_size,
        )


_EPLB_MAP_KERNEL = EplbMapKernel()


def map_to_physical_triton(
    topk_ids: torch.Tensor,
    expert_replica_routing_table: torch.Tensor,
) -> torch.Tensor:
    """Map contiguous [T, K] logical expert IDs through the periodic table."""
    numel = topk_ids.numel()
    if numel == 0:
        return topk_ids

    physical_ids = torch.empty_like(topk_ids)
    _EPLB_MAP_KERNEL(
        topk_ids,
        expert_replica_routing_table,
        physical_ids,
        expert_replica_routing_table.shape[1],
        numel,
        expert_replica_routing_table.shape[0],
        topk=topk_ids.shape[1],
        block_size=_mapping_block_size(numel),
    )
    return physical_ids


@triton.jit
def _record_expert_tokens_kernel(
    expert_tokens_ptr,
    expert_load_ptr,
    record_enabled_ptr,
    num_local_experts,
    local_expert_start,
    group_list_type: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if tl.load(record_enabled_ptr) != 0:
        mask = offsets < num_local_experts
        current = tl.load(expert_tokens_ptr + offsets, mask=mask, other=0)
        # Narrow before arithmetic when the destination is narrower: integer
        # add/subtract has the same result modulo the destination width.
        if current.dtype.primitive_bitwidth > expert_load_ptr.dtype.element_ty.primitive_bitwidth:
            current = current.to(expert_load_ptr.dtype.element_ty)
        if group_list_type == 1:
            local_load = current
        else:
            previous_offset = tl.maximum(offsets - 1, 0)
            previous = tl.load(expert_tokens_ptr + previous_offset, mask=mask & (offsets > 0), other=0)
            if previous.dtype.primitive_bitwidth > expert_load_ptr.dtype.element_ty.primitive_bitwidth:
                previous = previous.to(expert_load_ptr.dtype.element_ty)
            local_load = current - previous
        load_offsets = local_expert_start + offsets
        previous_load = tl.load(expert_load_ptr + load_offsets, mask=mask, other=0)
        tl.store(expert_load_ptr + load_offsets, previous_load + local_load, mask=mask)


def record_expert_tokens_triton(
    expert_tokens: torch.Tensor,
    expert_load_view: torch.Tensor,
    record_enabled: torch.Tensor,
    group_list_type: int,
    local_expert_start: int,
) -> None:
    """Accumulate operator-provided local counts when collection is enabled."""
    num_local_experts = expert_tokens.numel()
    if num_local_experts == 0:
        return
    block_size = min(_MAX_RECORD_BLOCK_SIZE, triton.next_power_of_2(num_local_experts))
    _record_expert_tokens_kernel[(triton.cdiv(num_local_experts, block_size),)](
        expert_tokens,
        expert_load_view,
        record_enabled,
        num_local_experts,
        local_expert_start,
        group_list_type=group_list_type,
        BLOCK_SIZE=block_size,
    )


@triton.jit
def _batched_record_and_clear_kernel(
    slab_ptr,
    load_ptr,
    flag_ptr,
    num_layers,
    num_local_experts,
    load_stride_l,
    local_expert_start,
    IS_1D_LOAD: tl.constexpr,
    LOAD_IS_I64: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Accumulate all MoE layers from a slab into expert_load_pass and zero the slab."""
    layer_idx = tl.program_id(0).to(tl.int64)
    if layer_idx >= num_layers:
        return
    offs = tl.arange(0, BLOCK_E).to(tl.int64)
    mask = offs < num_local_experts
    slab_offs = layer_idx * num_local_experts + offs
    flag = tl.load(flag_ptr)
    vals = tl.load(slab_ptr + slab_offs, mask=mask, other=0)
    if flag != 0:
        vals_acc = vals.to(tl.int64) if LOAD_IS_I64 else vals.to(tl.int32)
        if IS_1D_LOAD:
            tl.atomic_add(load_ptr + local_expert_start + offs, vals_acc, mask=mask)
        else:
            dst_offs = layer_idx * load_stride_l + local_expert_start + offs
            prev = tl.load(load_ptr + dst_offs, mask=mask, other=0)
            tl.store(load_ptr + dst_offs, prev + vals_acc, mask=mask)
    tl.store(slab_ptr + slab_offs, tl.zeros((BLOCK_E,), dtype=vals.dtype), mask=mask)


def batched_record_and_clear_triton(
    slab: torch.Tensor,
    expert_load_pass: torch.Tensor,
    record_enabled: torch.Tensor | bool | int = True,
    *,
    local_expert_start: int = 0,
) -> None:
    """Accumulate all layers from ``slab`` into ``expert_load_pass`` and clear ``slab``."""
    if slab.ndim != 2:
        raise ValueError("slab must have shape [num_layers, num_local_experts]")
    if not slab.is_contiguous():
        raise ValueError("slab must be contiguous")
    layers, experts = map(int, slab.shape)
    if expert_load_pass.ndim not in (1, 2):
        raise ValueError("expert_load_pass must be rank 1 or 2")
    if expert_load_pass.ndim == 2 and int(expert_load_pass.shape[0]) != layers:
        raise ValueError("rank-2 expert_load_pass must match slab layers")
    if local_expert_start < 0 or local_expert_start + experts > int(expert_load_pass.shape[-1]):
        raise ValueError("local_expert_start and slab width exceed expert_load_pass")
    if layers == 0 or experts == 0:
        return

    if slab.device.type != "npu":
        if isinstance(record_enabled, (bool, int)):
            flags = torch.full((layers,), bool(record_enabled), dtype=torch.bool, device=slab.device)
        else:
            flags = record_enabled.reshape(-1).to(dtype=torch.bool, device=slab.device)
            if flags.numel() == 1:
                flags = flags.expand(layers)
            elif flags.numel() != layers:
                raise ValueError("record_enabled must be scalar or [num_layers]")
        if bool(flags.any().item()):
            if expert_load_pass.ndim == 1:
                expert_load_pass[local_expert_start : local_expert_start + experts].add_(
                    slab[flags].to(dtype=expert_load_pass.dtype).sum(dim=0)
                )
            else:
                expert_load_pass[:, local_expert_start : local_expert_start + experts].add_(
                    slab.to(dtype=expert_load_pass.dtype) * flags[:, None]
                )
        slab.zero_()
        return

    if isinstance(record_enabled, (bool, int)):
        flag_t = torch.tensor([int(bool(record_enabled))], dtype=torch.uint8, device=slab.device)
    else:
        flag_t = record_enabled.reshape(-1)
        if flag_t.numel() != 1:
            raise ValueError("record_enabled must be scalar on NPU")
        if flag_t.dtype == torch.bool:
            flag_t = flag_t.view(torch.uint8)
    block_e = max(32, triton.next_power_of_2(experts))
    _batched_record_and_clear_kernel[(layers,)](
        slab,
        expert_load_pass,
        flag_t,
        layers,
        experts,
        0 if expert_load_pass.ndim == 1 else int(expert_load_pass.stride(0)),
        int(local_expert_start),
        IS_1D_LOAD=expert_load_pass.ndim == 1,
        LOAD_IS_I64=expert_load_pass.dtype == torch.int64,
        BLOCK_E=block_e,
        multibuffer=True,
    )


@triton.jit(do_not_specialize=("num_layers", "experts_per_rank"))
def _fused_eplb_load_stats_and_zero_kernel(
    expert_load_ptr,
    out_tokens_ptr,
    num_layers,
    experts_per_rank,
    EP_SIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    L_BLK: tl.constexpr,
    ZERO_LOAD: tl.constexpr,
):
    """Compute [avg_tokens, max_tokens] (float32[2]) in one launch with optional zeroing."""
    offs_l = tl.arange(0, L_BLK)[:, None, None]
    offs_r = tl.arange(0, EP_SIZE)[None, :, None]
    offs_e = tl.arange(0, BLOCK_E)[None, None, :]
    layer_stride = (EP_SIZE * experts_per_rank).to(tl.int64)
    inv_ep = 1.0 / EP_SIZE
    avg_total = tl.full((), 0.0, tl.float32)
    max_total = tl.full((), 0.0, tl.float32)
    for l0 in range(0, num_layers, L_BLK):
        ls = l0 + offs_l
        mask = (ls < num_layers) & (offs_e < experts_per_rank)
        idx = ls.to(tl.int64) * layer_stride + (offs_r * experts_per_rank + offs_e).to(tl.int64)
        vals = tl.load(expert_load_ptr + idx, mask=mask, other=0)
        if ZERO_LOAD:
            tl.store(expert_load_ptr + idx, tl.zeros([L_BLK, EP_SIZE, BLOCK_E], dtype=tl.int32), mask=mask)
        r_sums = tl.sum(vals.to(tl.float32), axis=2)
        l_valid = (l0 + tl.arange(0, L_BLK)) < num_layers
        l_avg = tl.where(l_valid, tl.sum(r_sums, axis=1) * inv_ep, 0.0)
        l_max = tl.where(l_valid, tl.max(r_sums, axis=1), 0.0)
        avg_total = avg_total + tl.sum(l_avg, axis=0)
        max_total = max_total + tl.sum(l_max, axis=0)
    tl.store(out_tokens_ptr, avg_total)
    tl.store(out_tokens_ptr + 1, max_total)


def fused_eplb_load_stats_and_zero_triton(
    expert_load_pass: torch.Tensor,
    ep_size: int,
    *,
    zero_after: bool = False,
) -> torch.Tensor:
    """Compute [avg_tokens, max_tokens] (float32[2]) in one launch, optionally zeroing input."""
    if expert_load_pass.ndim != 2:
        raise ValueError(f"Expected 2D expert_load_pass, got {tuple(expert_load_pass.shape)}")
    num_layers, num_phys = int(expert_load_pass.shape[0]), int(expert_load_pass.shape[1])
    if ep_size <= 0 or num_phys % ep_size != 0:
        raise ValueError(f"num_phys ({num_phys}) must be divisible by ep_size ({ep_size})")
    experts_per_rank = num_phys // ep_size
    ep_pow2 = ep_size > 0 and (ep_size & (ep_size - 1)) == 0
    if (
        expert_load_pass.device.type != "npu"
        or not expert_load_pass.is_contiguous()
        or expert_load_pass.dtype != torch.int32
        or not ep_pow2
        or ep_size > 64
        or experts_per_rank > 1024
    ):
        num_tokens_per_rank = expert_load_pass.reshape(num_layers, ep_size, -1).sum(dim=-1).float()
        tokens = torch.stack([num_tokens_per_rank.mean(dim=1).sum(), num_tokens_per_rank.max(dim=1).values.sum()])
        if zero_after:
            expert_load_pass.zero_()
        return tokens
    out = torch.empty((2,), dtype=torch.float32, device=expert_load_pass.device)
    if num_layers == 0:
        out.zero_()
        return out
    block_e = triton.next_power_of_2(max(experts_per_rank, 16))
    # Keep 3D UB tile <= 64 KiB (16384 int32 elements).
    l_blk = 16 if (ep_size * block_e <= 1024) else (4 if (ep_size * block_e <= 4096) else 1)
    _fused_eplb_load_stats_and_zero_kernel[(1,)](
        expert_load_pass,
        out,
        num_layers,
        experts_per_rank,
        EP_SIZE=int(ep_size),
        BLOCK_E=int(block_e),
        L_BLK=int(l_blk),
        ZERO_LOAD=bool(zero_after),
    )
    return out
