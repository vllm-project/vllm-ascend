"""Buffer-owned operators that submit MoonEP work on the current NPU stream."""

import torch

from .buffer_c import create_vmm_physical, map_to_sym_ptr
from .launchers import (
    launch_dispatch_op,
    launch_planning_op,
    launch_prefetch,
)


def _validate_tensor_inputs(op_name, tensors):
    """Validate the shape and dtype of each supplied kernel input."""
    for name, tensor, shape, dtype in tensors:
        if tensor is None:
            continue
        if shape is not None and tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"{op_name}: {name} expected shape {list(shape)}, got {list(tensor.shape)}")
        if tensor.dtype != dtype:
            raise ValueError(f"{op_name}: {name} expected dtype {dtype}, got {tensor.dtype}")


def _num_valid_tokens(ctx) -> int:
    """A zero token bound selects the entire capacity tier."""
    return int(ctx.get("num_valid_tokens", 0) or 0)


class PlanningOp:
    """Compute expert loads from Top-K expert IDs and build the routing plan."""

    def __init__(self, workspace_bytes: int):
        self.workspace_bytes = workspace_bytes
        self._workspace = create_vmm_physical([workspace_bytes], torch.uint8, torch.npu.current_device())
        self._symmetric_addr = None

    @property
    def allocation_bytes(self) -> int:
        """Include VMM granularity padding in the registered memory footprint."""
        return self._workspace._vmm_allocation.size

    def destroy(self) -> None:
        if self._workspace is not None:
            self._workspace._vmm_allocation.destroy()
            self._workspace = None
            self._symmetric_addr = None

    def compute(self, ctx, topk_flat, cu_seqlens, plan):
        rank = int(ctx["rank"])
        R = int(ctx["R"])
        S = int(ctx["S"])
        K = int(ctx["K"])
        E = int(ctx["E"])
        B = int(ctx["B"])
        N = S * K
        NvS = int(ctx["NvS"])
        _validate_tensor_inputs(
            "PlanningOp",
            tensors=(
                ("topk_flat(topk_idx)", topk_flat, [N], torch.int32),
                ("cu_seqlens", cu_seqlens, [E + B], torch.int32),
                ("plan.dst", plan.dst, [N], torch.int32),
                ("plan.experts_to_copy", plan.experts_to_copy, [R, B], torch.int32),
                ("plan.dup_groups", plan.dup_groups, [NvS, 3], torch.int32),
                ("plan.dup_loffs", plan.dup_loffs, [NvS], torch.int32),
                ("plan.dup_counts", plan.dup_counts, [2], torch.int32),
                ("ctx.planning_workspace", ctx["planning_workspace"], None, torch.int32),
            ),
        )

        # Resolve only after SHMEM has registered all ranks' allocations.
        if self._symmetric_addr is None:
            self._symmetric_addr = map_to_sym_ptr(self._workspace.data_ptr(), "planning_workspace")
        launch_planning_op(
            topk_flat,
            plan.dst,
            cu_seqlens,
            plan.experts_to_copy,
            plan.dup_groups,
            plan.dup_loffs,
            plan.dup_counts,
            ctx["planning_workspace"],
            self._symmetric_addr,
            self.workspace_bytes,
            S,
            _num_valid_tokens(ctx),
            K,
            E,
            NvS,
            B,
            int(ctx["planning_num_sms"]),
            rank,
            R,
            enable_source_deduplication=ctx["config"].enable_source_deduplication,
            load_stats_barrier_mode=ctx["load_stats_barrier_mode"],
            local_counts=plan.local_counts,
        )


class DispatchOp:
    """Scatter activations and optional route weights using the tables produced by planning."""

    def compute(self, ctx, hidden_sh, route_weights_sk, plan):
        weights_buf = ctx["weights_buf"].view(torch.float32) if route_weights_sk is not None else None
        launch_dispatch_op(
            hidden_sh,
            route_weights_sk,
            plan.dst,
            plan.dup_groups,
            plan.dup_loffs,
            plan.dup_counts,
            ctx["hidden_buf"],
            weights_buf,
            ctx["dispatch_sync_buffer"],
            int(ctx["S"]),
            _num_valid_tokens(ctx),
            int(ctx["H"]),
            int(ctx["K"]),
            int(ctx["R"]),
            int(ctx["rank"]),
            use_udma=ctx["use_udma"],
        )


class CombineOp:
    """Gather expert rows and reduce them to token order using the selected transport."""

    def __init__(self):
        self._workspace_tokens = 0
        self._local_workspace = None

    def compute_weighted(self, ctx, output_sh, plan, source_topk_weights_sk):
        hidden = ctx["hidden_buf"]
        h, k, ranks = ctx["H"], ctx["K"], ctx["R"]
        sync = scratch = None
        if ctx["use_udma"]:
            sync = ctx["combine_sync_buffer"]
            # All serial capacity views share the owner's largest allocation so far.
            if ctx["S"] > self._workspace_tokens:
                nbytes = torch.ops._C_ascend.moonep_combine_workspace_bytes(ctx["S"], h, k, ranks)
                if self._local_workspace is not None:
                    torch.npu.current_stream(hidden.device).synchronize()
                self._local_workspace = torch.empty(nbytes, dtype=torch.uint8, device=hidden.device)
                self._workspace_tokens = ctx["S"]
            scratch = self._local_workspace
        torch.ops._C_ascend.moonep_combine_weighted(
            hidden,
            source_topk_weights_sk,
            plan.dst,
            plan.dup_groups,
            plan.dup_loffs,
            plan.dup_counts,
            output_sh,
            ctx["S"],
            _num_valid_tokens(ctx),
            h,
            k,
            ranks,
            ctx["rank"],
            sync,
            scratch,
        )

    def destroy(self):
        # Buffer.destroy synchronizes the device before releasing its operators.
        self._local_workspace = None
        self._workspace_tokens = 0


class PrefetchOp:
    """Fetch selected Home weights into local Slots. An expert ID of -1 leaves its Slot unused."""

    def compute(self, ctx, weight_home, weight_slots, experts_to_copy):
        E = int(ctx["E"])
        B = int(ctx["B"])
        H = int(weight_home.shape[1])
        H_prime = int(weight_home.shape[2])
        _validate_tensor_inputs(
            "PrefetchOp",
            tensors=(
                ("weight_home(remote_expert)", weight_home, [E, H, H_prime], torch.bfloat16),
                ("weight_slots", weight_slots, [B, H, H_prime], torch.bfloat16),
                ("experts_to_copy", experts_to_copy, [B], torch.int32),
            ),
        )
        return launch_prefetch(
            weight_home,
            weight_slots,
            experts_to_copy,
            use_udma=ctx["use_udma"],
        )
