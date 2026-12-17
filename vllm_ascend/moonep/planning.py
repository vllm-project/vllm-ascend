"""Communication plans and tensor layouts shared by the Ascend MoE stages."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class MoonEPCommPlan:
    dst: torch.Tensor
    experts_to_copy: torch.Tensor
    N: int
    R: int
    E: int
    B: int
    NvS: int
    K: int

    # Planning writes the duplicate groups and local offsets. Dispatch and
    # combine read only the prefixes whose lengths are stored in dup_counts.
    dup_groups: torch.Tensor
    dup_loffs: torch.Tensor
    dup_counts: torch.Tensor
    # Expert row counts in local GMM weight order.
    local_counts: torch.Tensor

    def __post_init__(self) -> None:
        N = int(self.N)
        R = int(self.R)
        E = int(self.E)
        B = int(self.B)
        NvS = int(self.NvS)
        assert self.dst.dtype == torch.int32 and self.dst.is_contiguous()
        assert self.dst.numel() == N
        assert self.experts_to_copy.dtype == torch.int32 and self.experts_to_copy.is_contiguous()
        assert tuple(self.experts_to_copy.shape) == (R, B)
        assert self.dup_groups.dtype == torch.int32 and self.dup_groups.is_contiguous()
        assert tuple(self.dup_groups.shape) == (NvS, 3)
        assert self.dup_loffs.dtype == torch.int32 and self.dup_loffs.is_contiguous()
        assert tuple(self.dup_loffs.shape) == (NvS,)
        assert self.dup_counts.dtype == torch.int32 and self.dup_counts.is_contiguous()
        assert tuple(self.dup_counts.shape) == (2,)
        assert self.local_counts.dtype == torch.int64 and self.local_counts.is_contiguous()
        assert tuple(self.local_counts.shape) == (E // R + B,)
        assert self.local_counts.device == self.dst.device

    def clone(self) -> "MoonEPCommPlan":
        """Snapshot the routing plan before its backing tensors are reused."""
        return type(self)(
            dst=self.dst.clone(),
            experts_to_copy=self.experts_to_copy.clone(),
            dup_groups=self.dup_groups.clone(),
            dup_loffs=self.dup_loffs.clone(),
            dup_counts=self.dup_counts.clone(),
            local_counts=self.local_counts.clone(),
            N=self.N,
            R=self.R,
            E=self.E,
            B=self.B,
            NvS=self.NvS,
            K=self.K,
        )


def _round4(n: int) -> int:
    return (n + 3) & ~3


def allocate_planning_outputs(ctx: dict):
    """Allocate a ``(MoonEPCommPlan, cu_seqlens)`` pair on ctx's NPU device.

    The plan-owned dedup tensors are allocated here; the Ascend Planning kernel
    materializes their compact prefixes together with ``dup_counts``.
    """
    E = ctx["E"]
    B = ctx.get("B", 0)
    S = ctx["S"]
    K = ctx["K"]
    N = S * K
    NvS = ctx["NvS"]
    dev = ctx["weights_buf"].device

    # Over-allocate output tensors to a multiple of 4 and then slice, avoiding
    # an out-of-bounds full-vector write at the tail (returned shapes unchanged).
    dst = torch.empty(_round4(N), dtype=torch.int32, device=dev)[:N]
    cu_seqlens = torch.empty(_round4(E + B), dtype=torch.int32, device=dev)[: E + B]
    experts_to_copy = torch.empty(_round4(ctx["R"] * B), dtype=torch.int32, device=dev)[: ctx["R"] * B].view(
        ctx["R"], B
    )
    dup_groups = torch.empty(_round4(NvS * 3), dtype=torch.int32, device=dev)[: NvS * 3].view(NvS, 3)
    dup_loffs = torch.empty(_round4(NvS), dtype=torch.int32, device=dev)[:NvS]
    dup_counts = torch.empty(_round4(2), dtype=torch.int32, device=dev)[:2]

    count_groups = E // ctx["R"] + B
    local_counts = torch.empty(_round4(count_groups), dtype=torch.int64, device=dev)[:count_groups]

    plan = MoonEPCommPlan(
        dst=dst,
        experts_to_copy=experts_to_copy,
        dup_groups=dup_groups,
        dup_loffs=dup_loffs,
        dup_counts=dup_counts,
        local_counts=local_counts,
        N=N,
        R=ctx["R"],
        E=E,
        B=B,
        NvS=NvS,
        K=K,
    )
    return plan, cu_seqlens


def run_dispatch_planning(ctx, topk_flat, cu_seqlens, plan):
    """Issue planning, then invoke the prefetch hook before dispatch starts."""
    ctx["kernels"]["planning"].compute(ctx, topk_flat, cu_seqlens, plan)
    after_planning = ctx.get("after_planning_hook")
    if after_planning is not None:
        after_planning(plan)
