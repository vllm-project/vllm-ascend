# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import ForwardContext
from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import RoutedExpertsCapturer


@dataclass(frozen=True, slots=True)
class DeferredRoutingGather:
    """Layout metadata needed to batch per-layer TP routing gathers after forward."""

    comm_type: MoECommType
    tp_size: int
    total_rows: int
    shard_rows: int
    local_rows: int
    replace_allreduce: bool
    prepare_num_tokens: int | None


@dataclass(slots=True)
class DeferredRoutingCaptureState:
    max_buffer_rows: int
    gather: DeferredRoutingGather | None = None


_DEFERRED_CAPTURE_STATE: ContextVar[DeferredRoutingCaptureState | None] = ContextVar(
    "ascend_deferred_routing_capture",
    default=None,
)


def get_routed_experts_capturer(model_runner: object) -> "RoutedExpertsCapturer | None":
    """Return the worker's routed-experts capturer when aux output capture is enabled."""
    connector = getattr(model_runner, "aux_output_connector", None)
    return getattr(connector, "_capturer", None)


@contextmanager
def deferred_routing_capture(*, max_buffer_rows: int) -> Iterator[DeferredRoutingCaptureState]:
    """Defer per-layer sharded TP all_gather calls to one post-forward collective."""
    state = DeferredRoutingCaptureState(max_buffer_rows=max_buffer_rows)
    token = _DEFERRED_CAPTURE_STATE.set(state)
    try:
        yield state
    finally:
        _DEFERRED_CAPTURE_STATE.reset(token)


def _check_restore_capacity_across_tp(restore_rows: int, max_rows: int, device: torch.device) -> None:
    """Ensure every TP rank agrees to raise if any rank's restore exceeds the capture buffer."""
    tp_group = get_tp_group()
    max_restore = torch.tensor([restore_rows], dtype=torch.int64)
    cpu_group = getattr(tp_group, "cpu_group", None)
    if cpu_group is not None:
        dist.all_reduce(max_restore, op=dist.ReduceOp.MAX, group=cpu_group)
    else:
        max_restore = max_restore.to(device)
        dist.all_reduce(max_restore, op=dist.ReduceOp.MAX, group=tp_group.device_group)
    agreed_max = int(max_restore.item())
    if agreed_max > max_rows:
        raise ValueError(f"Cannot restore {agreed_max} routed-expert rows into a capture buffer with {max_rows} rows")


def finalize_deferred_routing_gather(
    capturer: "RoutedExpertsCapturer",
    gather: DeferredRoutingGather,
) -> None:
    """Gather all captured layers' sharded routing rows in one TP all_gather."""
    # Decide on TP-wide values only: skipping on rank-local rows would strand peers in all_gather.
    if gather.total_rows <= 0 or gather.tp_size <= 1:
        return

    buf = capturer.device_buffer
    local_shard = buf[: gather.shard_rows].contiguous()
    gathered = buf.new_empty((gather.total_rows, *buf.shape[1:]))
    dist.all_gather(
        list(torch.tensor_split(gathered, gather.tp_size, dim=0)),
        local_shard,
        get_tp_group().device_group,
    )
    if gather.comm_type != MoECommType.ALLTOALL and gather.replace_allreduce:
        assert gather.prepare_num_tokens is not None
        # Use the pre-MC2 shard length, which can include graph padding.
        gathered = gathered.view(gather.tp_size, -1, *buf.shape[1:])[:, : gather.prepare_num_tokens].reshape(
            -1, *buf.shape[1:]
        )
    restore_rows = min(gather.local_rows, gathered.shape[0])
    # Only when the TP-wide gathered batch exceeds the capture buffer can any rank overflow it.
    # Run the all-rank vote before returning on local_rows <= 0 so all TP peers raise together.
    if gathered.shape[0] > buf.shape[0]:
        _check_restore_capacity_across_tp(restore_rows, buf.shape[0], buf.device)
    if restore_rows <= 0:
        return
    buf[:restore_rows].copy_(gathered[:restore_rows])


def collect_local_routing_rows(
    topk_ids: torch.Tensor, ctx: ForwardContext, *, dp_rank: int, tp_size: int
) -> torch.Tensor:
    """Undo the active Ascend prepare's token layout for capture."""
    counts = ctx.dp_metadata.num_tokens_across_dp_cpu if ctx.dp_metadata is not None else None
    if counts is not None:
        local_rows = int(counts[dp_rank].item())
    else:
        local_rows = _EXTRA_CTX.num_tokens
        if local_rows is None:
            local_rows = ctx.batch_descriptor.num_tokens if ctx.batch_descriptor is not None else topk_ids.shape[0]

    comm_type = _EXTRA_CTX.moe_comm_type
    if comm_type in (MoECommType.ALLTOALL, MoECommType.MC2, MoECommType.FUSED_MC2):
        prepare = _EXTRA_CTX.moe_comm_method.prepare_finalize
        if prepare.replace_allreduce:
            # SP supplies equal shards; MC2 may add padding to EACH shard.
            total_rows = topk_ids.shape[0] * tp_size
        elif comm_type == MoECommType.ALLTOALL:
            total_rows = max(prepare.num_tokens, tp_size)
        else:
            total_rows = max(prepare.num_tokens, _EXTRA_CTX.padded_num_tokens)

        state = _DEFERRED_CAPTURE_STATE.get()
        # Use the TP-wide max shard width so every TP rank makes the same defer decision.
        max_shard_rows = (total_rows + tp_size - 1) // tp_size if tp_size > 0 else 0
        if (
            state is not None
            and tp_size > 1
            and total_rows > 0
            and ctx.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
            and ctx.ubatch_slices is None
            and dbo_current_ubatch_token_offset() == 0
            and max_shard_rows <= state.max_buffer_rows
        ):
            # Record the gather even without local rows, so this rank still joins the post-forward
            # all_gather, as it would in the immediate path below.
            prepare_num_tokens = (
                int(prepare.num_tokens) if comm_type != MoECommType.ALLTOALL and prepare.replace_allreduce else None
            )
            gather = DeferredRoutingGather(
                comm_type=comm_type,
                tp_size=tp_size,
                total_rows=total_rows,
                shard_rows=topk_ids.shape[0],
                local_rows=local_rows,
                replace_allreduce=bool(prepare.replace_allreduce),
                prepare_num_tokens=prepare_num_tokens,
            )
            if state.gather is None:
                state.gather = gather
            elif state.gather != gather:
                raise ValueError(
                    f"Inconsistent deferred Ascend routing layout within one forward: {state.gather} vs {gather}"
                )
            return topk_ids

        if tp_size > 1 and total_rows > 0:
            gathered = topk_ids.new_empty((total_rows, topk_ids.shape[1]))
            dist.all_gather(
                list(torch.tensor_split(gathered, tp_size, dim=0)),
                topk_ids.contiguous(),
                get_tp_group().device_group,
            )
            topk_ids = gathered
        if comm_type != MoECommType.ALLTOALL and prepare.replace_allreduce and total_rows > 0:
            # Use the pre-MC2 shard length, which can include graph padding.
            topk_ids = topk_ids.view(tp_size, -1, topk_ids.shape[1])[:, : prepare.num_tokens].reshape(
                -1, topk_ids.shape[1]
            )
        return topk_ids[:local_rows]

    if counts is None:
        return topk_ids[:local_rows]

    n = topk_ids.shape[0]
    if n == int(counts.sum().item()):
        start = int(counts[:dp_rank].sum().item())
    elif n == local_rows:
        start = 0
    elif ctx.dp_metadata.local_sizes is not None and n == sum(ctx.dp_metadata.local_sizes):
        # ALLGATHER + SP removes EP transport padding but retains SP padding.
        sizes = ctx.dp_metadata.local_sizes
        if len(sizes) % len(counts) != 0:
            raise ValueError(
                f"Ascend gathered routing shard count {len(sizes)} is not divisible by DP rank count {len(counts)}"
            )
        shards_per_dp = len(sizes) // len(counts)
        start = sum(sizes[: dp_rank * shards_per_dp])
    elif n == int(counts.max().item()) * len(counts):
        start = dp_rank * int(counts.max().item())
    else:
        raise AssertionError(f"Unexpected Ascend routing rows: {n}, local_rows={local_rows}, dp_rank={dp_rank}")
    return topk_ids[start : start + local_rows]
