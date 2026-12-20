"""MoonEP Buffer API for planning, dispatch, prefetch, and combine over SHMEM."""

import logging
import os
import warnings
import weakref
from collections.abc import Sequence
from contextlib import suppress

import torch
import torch.distributed as dist
import torch_npu

from vllm_ascend.ascend_config import MoonEPConfig

from .buffer_c import (
    _OWNER_SOURCE_VA_ATTR,
    _SLOT_SOURCE_VA_ATTR,
    create_sym_tensor_from_ptr,
    create_sym_tensor_from_source,
    create_vmm_physical,
    map_to_sym_ptr,
)
from .combine_publish import publish_expert_rows
from .launchers import planning_workspace_sizes
from .ops import (
    CombineOp,
    DispatchOp,
    PlanningOp,
    PrefetchOp,
)
from .planning import MoonEPCommPlan, allocate_planning_outputs, run_dispatch_planning
from .shmem_runtime import ShmemRuntime

logger = logging.getLogger(__name__)

_COMBINE_SYNC_BYTES_PER_RANK = 16 * 2 * 512


def _is_ascend950(device: int, props) -> bool:
    names = [
        os.environ.get("SOC_VERSION", ""),
        os.environ.get("ASCEND_SOC_VERSION", ""),
        getattr(props, "name", ""),
        getattr(props, "soc_name", ""),
    ]
    get_device_name = getattr(torch.npu, "get_device_name", None)
    if get_device_name is not None:
        try:
            names.append(get_device_name(device))
        except TypeError:
            with suppress(Exception):
                names.append(get_device_name())
        except Exception:
            pass
    return any("ascend950" in "".join(c for c in str(name).lower() if c.isalnum()) for name in names)


def _planning_num_sms(default: int, routes: int, override: int | None) -> int:
    """Use fewer blocks for small plans unless the service fixes the core count."""
    if override is not None:
        value = override
    elif routes <= 8192:
        value = 8
    else:
        value = max(8, min(default, 32))
    if not 8 <= value <= 56:
        raise ValueError(f"planning block dim must be in [8, 56], got {value} (the planning kernel validates core_num)")
    return value


def _log_context_buffer_size(ctx: dict) -> None:
    def tensor_nbytes(tensor: torch.Tensor) -> int:
        return int(tensor.numel()) * int(tensor.element_size())

    def format_nbytes(nbytes: int) -> str:
        if nbytes >= 1 << 30:
            return f"{nbytes / (1 << 30):.2f} GiB"
        if nbytes >= 1 << 20:
            return f"{nbytes / (1 << 20):.2f} MiB"
        if nbytes >= 1 << 10:
            return f"{nbytes / (1 << 10):.2f} KiB"
        return f"{nbytes} B"

    if int(ctx["rank"]) != 0:
        return

    hidden_chunk_bytes = tensor_nbytes(ctx["hidden_buf"])
    meta_vars_bytes = sum(
        tensor_nbytes(ctx[name])
        for name in (
            "weights_buf",
            "combine_sync_buffer",
            "dispatch_sync_buffer",
        )
    )
    local_temp_bytes = tensor_nbytes(ctx["planning_workspace"])
    op_workspace_bytes = ctx["kernels"]["planning"].workspace_bytes
    combine_udma_local_workspace_bytes = 0
    if ctx["use_udma"]:
        combine_udma_local_workspace_bytes = torch.ops._C_ascend.moonep_combine_workspace_bytes(
            ctx["S"], ctx["H"], ctx["K"], ctx["R"]
        )

    total_bytes = (
        hidden_chunk_bytes
        + meta_vars_bytes
        + local_temp_bytes
        + op_workspace_bytes
        + combine_udma_local_workspace_bytes
    )
    log_lines = [
        "MoonEP-Ascend comm buffer sizes (per rank):",
        "  config                 : "
        f"R={ctx['R']}, S={ctx['S']}, H={ctx['H']}, E={ctx['E']}, "
        f"K={ctx['K']}, NvS={ctx['NvS']}",
        "  sm_count               : "
        f"num_sms={ctx['num_sms']}, "
        f"planning_num_sms={ctx.get('planning_num_sms', ctx['num_sms'])}",
        f"  hidden_chunk           : {format_nbytes(hidden_chunk_bytes)}",
        f"  meta_vars              : {format_nbytes(meta_vars_bytes)}",
        f"  local_temp             : {format_nbytes(local_temp_bytes)}",
        f"  op_symmetric_workspace : {format_nbytes(op_workspace_bytes)}",
        f"  combine_udma_ws (lazy) : {format_nbytes(combine_udma_local_workspace_bytes)}",
        f"  total_shmem+local      : {format_nbytes(total_bytes)}",
    ]
    logger.info("\n".join(log_lines))


def _create_context(
    S: int,
    H: int,
    K: int,
    E: int,
    num_ep_ranks: int,
    *,
    num_sms: int | None,
    group: "dist.ProcessGroup | None",
    rank: int | None,
    config: MoonEPConfig,
) -> dict:
    """Allocate the registered buffers and the local Planning workspace.

    Each logical receive window has S*K rows. Only the physical allocation
    is rounded to VMM granularity. Remote access uses symmetric addresses.
    """
    if num_sms is None:
        num_sms = 32
    assert isinstance(num_sms, int) and num_sms > 0, f"num_sms must be a positive int, got {num_sms}"
    R = num_ep_ranks
    if E <= 0 or R <= 0 or E % R:
        raise ValueError(f"MoonEP requires E={E} to be positive and divisible by R={R}")
    uses_process_group = rank is None
    if uses_process_group:
        rank = dist.get_rank(group=group)
        assert dist.get_world_size(group=group) == R, (
            f"num_ep_ranks ({R}) must equal group world size ({dist.get_world_size(group=group)})"
        )
    else:
        assert group is None, "group must be None when rank is provided explicitly"
        assert isinstance(rank, int) and 0 <= rank < R, f"rank must be an int in [0, {R}), got {rank}"
    N = S * K
    device = torch.npu.current_device()
    dev = f"npu:{device}"
    props = torch.npu.get_device_properties(device)
    udma_supported = _is_ascend950(device, props)

    use_udma = config.use_udma
    if use_udma and not udma_supported:
        raise RuntimeError("MoonEP UDMA requires Ascend 950")

    # Each routed token occupies one row. VMM rounds only the physical allocation.
    NvS = N

    # Planning int32 range guard (there is no cross-rank contiguous VA).
    int32_max = 2**31 - 1
    assert 0 < N < int32_max, f"planning requires 0 < S*K < int32_max: S={S}, K={K}, S*K={N}, int32_max={int32_max}"
    # The planning workspace layout is derived from the planning block dim, so
    # this must resolve before the sizing call and be reused by PlanningOp.
    planning_num_sms = _planning_num_sms(num_sms, N, config.planning_num_cores)
    planning_local_elems, planning_symmetric_bytes = planning_workspace_sizes(S, K, E, NvS, R, planning_num_sms)
    # Match PlanningLoadStatsBarrierMode in the native tiling descriptor.
    barrier_mode = {"auto": 0, "push": 1, "pull": 2}[config.planning_load_stats_barrier_mode]
    # Register source allocations before collective SHMEM initialization.
    # _ensure_shmem_views translates their addresses after all buffers are registered.
    hidden_buf = create_vmm_physical([NvS, H], torch.bfloat16, device)
    # Cross-rank (symmetric) dispatch metadata.
    weights_buf = create_vmm_physical([NvS], torch.int32, device)
    vmm_chunks = {
        "hidden_buf": hidden_buf._vmm_allocation,
        "weights_buf": weights_buf._vmm_allocation,
    }

    # Keep Combine and Dispatch flags separate so their generations cannot collide.
    combine_sync_buffer = create_vmm_physical([R * _COMBINE_SYNC_BYTES_PER_RANK], torch.uint8, device)
    combine_sync_buffer.zero_()
    vmm_chunks["combine_sync_buffer"] = combine_sync_buffer._vmm_allocation

    # Peer flags are followed by four local barrier rounds for up to 16 token AIVs.
    dispatch_sync_buffer = create_vmm_physical([R * 16 * 6 * 512 + 16 * 4 * 512], torch.uint8, device)
    dispatch_sync_buffer.zero_()
    vmm_chunks["dispatch_sync_buffer"] = dispatch_sync_buffer._vmm_allocation

    planning_workspace = torch.empty(planning_local_elems, dtype=torch.int32, device=dev)

    # Only Planning needs a separate symmetric workspace. Dispatch and Combine
    # use the registered sync buffers above. UDMA Combine allocates local scratch on demand.
    kernels = {
        "planning": PlanningOp(planning_symmetric_bytes),
        "dispatch": DispatchOp(),
        "combine": CombineOp(),
        "prefetch": PrefetchOp(),
    }
    ctx = {
        "rank": rank,
        "group": group,
        "_uses_process_group": uses_process_group,
        "R": R,
        "E": E,
        "S": S,
        "K": K,
        "H": H,
        "B": E // R,  # Planning reserves one remote slot per local expert.
        "N": N,
        "NvS": NvS,
        "num_sms": num_sms,
        "planning_num_sms": planning_num_sms,
        "config": config,
        "load_stats_barrier_mode": barrier_mode,
        "device": device,
        "use_udma": use_udma,
        "hidden_buf": hidden_buf,
        "weights_buf": weights_buf,
        "combine_sync_buffer": combine_sync_buffer,
        "dispatch_sync_buffer": dispatch_sync_buffer,
        # Keep the registered allocations alive until SHMEM finalizes.
        "vmm_chunks": vmm_chunks,
        # One local allocation; C++ slices every 32-byte-aligned subregion.
        "planning_workspace": planning_workspace,
        # Replace these source views with symmetric views after SHMEM initialization.
        "hidden_buf_local": hidden_buf[:NvS],
        "weights_buf_local": weights_buf[:NvS],
        "kernels": kernels,
        "_shmem_views_ready": False,
        # Include allocation padding when accounting for registered memory.
        "shmem_footprint_bytes": sum(a.size for a in vmm_chunks.values()) + kernels["planning"].allocation_bytes,
    }
    _log_context_buffer_size(ctx)
    return ctx


def _validate_weighted_combine_inputs(
    ctx,
    plan,
    hidden_nvsh,
    source_topk_weights_sk,
    *,
    num_tokens,
    fused_publish,
    zero_copy,
    row_counts,
) -> tuple[int, int, int]:
    """Validate the input layout and return capacity, hidden size, and valid token count."""
    capacity = int(ctx["S"])
    hidden_size = int(ctx["H"])
    top_k = int(ctx["K"])
    valid_tokens = int(num_tokens)
    if not 1 <= valid_tokens <= capacity:
        raise ValueError("weighted combine requires explicit real tokens in [1,S]")
    if not isinstance(plan, MoonEPCommPlan):
        raise TypeError("plan must be a MoonEPCommPlan")
    if (capacity * top_k, int(ctx["R"]), top_k) != (plan.N, plan.R, plan.K):
        raise ValueError("weighted plan geometry does not match Buffer")
    weight_stride = ((top_k + 7) // 8) * 8
    if (
        hidden_nvsh.dtype != torch.bfloat16
        or hidden_nvsh.ndim != 2
        or hidden_nvsh.shape[1] != hidden_size
        or not hidden_nvsh.is_contiguous()
    ):
        raise ValueError("hidden_nvsh must be contiguous BF16 [rows,H]")
    if fused_publish:
        if zero_copy:
            raise ValueError("fused_publish and zero_copy are mutually exclusive")
        if hidden_nvsh.shape[0] > capacity * top_k:
            raise ValueError("Fused publish source exceeds Buffer capacity")
    elif tuple(hidden_nvsh.shape) != (capacity * top_k, hidden_size):
        raise ValueError("Weighted combine without fused publication requires [S*K,H]")
    elif row_counts is not None:
        raise ValueError("row_counts requires fused_publish=True")
    if (
        source_topk_weights_sk.dtype != torch.float32
        or tuple(source_topk_weights_sk.shape) != (capacity, weight_stride)
        or not source_topk_weights_sk.is_contiguous()
    ):
        raise ValueError("source_topk_weights_sk must be contiguous FP32 [S,align8(K)]")
    if source_topk_weights_sk.device != hidden_nvsh.device:
        raise ValueError("weighted combine inputs must be on the same device")
    return capacity, hidden_size, valid_tokens


class Buffer:
    """Own VMM buffers and kernel workspaces for the active NPU stream.

    Construct all buffers before collective SHMEM initialization. The first
    operation resolves their symmetric addresses. Finalize SHMEM before
    destroying the buffers and tearing down the process group.
    """

    def __init__(
        self,
        S: int,
        H: int,
        K: int,
        E: int,
        num_ep_ranks: int,
        num_sms: int | None = None,
        *,
        group: "dist.ProcessGroup | None" = None,
        explicitly_destroy: bool = False,
        rank: int | None = None,
        config: MoonEPConfig,
    ):
        """Allocate and hold all communication buffers.

        ``rank`` may be supplied by bootstrap paths that do not create a
        torch.distributed process group.
        """
        self.explicitly_destroy = explicitly_destroy
        self._destroyed = False
        self._ctx = _create_context(
            S,
            H,
            K,
            E,
            num_ep_ranks,
            num_sms=num_sms,
            group=group,
            rank=rank,
            config=config,
        )

    @classmethod
    def create_capacity_pool(
        cls, capacities: Sequence[int], H: int, K: int, E: int, num_ep_ranks: int, **kwargs
    ) -> dict[int, "Buffer"]:
        """Create capacity-specific Buffers backed by one symmetric allocation set.

        All ranks must select the same capacity and finish consuming one dispatch
        and combine before reusing the storage on another stream. The largest
        Buffer owns the storage. Destroying it invalidates every smaller view.
        """
        tiers = sorted(set(capacities))
        if not tiers or any(type(cap) is not int or cap <= 0 for cap in tiers):
            raise ValueError("capacity tiers must be positive integers")
        owner = cls(tiers[-1], H, K, E, num_ep_ranks, **kwargs)
        owner._capacity_views = weakref.WeakSet()
        return {cap: owner if cap == tiers[-1] else _CapacityView(owner, cap) for cap in tiers}

    @property
    def destroyed(self) -> bool:
        return self._destroyed

    @property
    def symmetric_footprint(self) -> int:
        """Bytes registered for the communication buffers and kernel workspaces."""
        ctx = self._ctx
        assert ctx is not None, "Buffer is destroyed"
        return int(ctx["shmem_footprint_bytes"])

    @property
    def combine_output(self) -> torch.Tensor:
        """BF16 GMM2 destination on the current stream after GMM1 consumes Dispatch."""
        self._ensure_shmem_views()
        return self._require_ctx()["hidden_buf_local"]

    def _require_ctx(self) -> dict:
        assert not self._destroyed, "MoonEP-Ascend Buffer has been destroyed"
        assert self._ctx is not None, "MoonEP-Ascend Buffer is not initialized"
        return self._ctx

    def _ensure_shmem_views(self) -> None:
        """Resolve registered source addresses once per buffer after SHMEM initialization."""
        ctx = self._require_ctx()
        if ctx.get("_shmem_views_ready"):
            return
        if not ShmemRuntime.is_initialized():
            raise RuntimeError(
                "MoonEP-Ascend Buffer requires the buffer-backed shmem heap "
                "(ShmemRuntime.init_with_buffer) before dispatch/combine/"
                "prefetch; construct all Buffers first, then call "
                "ShmemRuntime.init_with_buffer"
            )
        for name in (
            "hidden_buf",
            "weights_buf",
            "combine_sync_buffer",
            "dispatch_sync_buffer",
        ):
            allocation = ctx["vmm_chunks"][name]
            sym = map_to_sym_ptr(allocation.source_va, name)
            src = ctx[name]
            ctx[name] = create_sym_tensor_from_ptr(sym, src.shape, src.dtype, src.device)
        ctx["hidden_buf_local"] = ctx["hidden_buf"][: ctx["NvS"]]
        ctx["weights_buf_local"] = ctx["weights_buf"][: ctx["NvS"]]
        ctx["_shmem_views_ready"] = True

    def destroy(self) -> None:
        """Synchronize and release all shmem symmetric resources.

        Collective: every rank must call ``destroy`` together. Must be called
        before tearing down the process group. Idempotent.

        Call ShmemRuntime.finalize() first. The registered VMM handles must stay
        valid until collective SHMEM finalization completes.
        """
        if self._destroyed:
            return
        ctx = self._ctx
        if ctx is None:
            self._destroyed = True
            return

        torch_npu.npu.synchronize()
        group = ctx.get("group")
        uses_process_group = bool(ctx.get("_uses_process_group", True))
        if uses_process_group and dist.is_initialized():
            dist.barrier(group=group)

        for view in tuple(getattr(self, "_capacity_views", ())):
            view.destroy()

        # The caller has finalized SHMEM. Release workspaces before their communication buffers.
        ctx["kernels"]["planning"].destroy()
        ctx["kernels"]["combine"].destroy()
        for name in (
            "hidden_buf",
            "weights_buf",
            "combine_sync_buffer",
            "dispatch_sync_buffer",
        ):
            allocation = ctx["vmm_chunks"].get(name)
            if allocation is not None:
                allocation.destroy()
        if uses_process_group:
            dist.barrier(group=group)

        # The VMM owners above have released their storage. Discard the remaining aliases.
        ctx.clear()
        self._ctx = None
        self._destroyed = True

    def __del__(self):
        if getattr(self, "_destroyed", True):
            return
        if getattr(self, "explicitly_destroy", False):
            warnings.warn(
                "MoonEP-Ascend Buffer was not destroyed explicitly; resources may leak.",
                ResourceWarning,
                stacklevel=2,
            )
            return
        try:
            self.destroy()
        except Exception as exc:
            warnings.warn(
                f"MoonEP-Ascend Buffer destructor failed to destroy resources: {exc!r}",
                ResourceWarning,
                stacklevel=2,
            )

    def _run_dispatch_on_current_stream(
        self,
        ctx: dict,
        hidden_sh: torch.Tensor,
        route_weights_sk: torch.Tensor | None,
        planning_args,
        plan: MoonEPCommPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: torch.Tensor | None,
        *,
        zero_copy: bool,
    ) -> None:
        if planning_args is not None:
            topk_flat, cu_seqlens = planning_args
            run_dispatch_planning(ctx, topk_flat, cu_seqlens, plan)

        ctx["kernels"]["dispatch"].compute(
            ctx,
            hidden_sh,
            route_weights_sk,
            plan,
        )
        if not zero_copy:
            hidden_nvsh.copy_(ctx["hidden_buf_local"])
            if route_weights_nvs is not None:
                route_weights_nvs.copy_(ctx["weights_buf_local"].view(torch.float32))

    def _run_prefetch_weight_on_current_stream(
        self,
        ctx: dict,
        experts_to_copy: torch.Tensor,
        weight_prefetch_args,
    ) -> None:
        """Resolve local Home/Slot addresses and prefetch this rank's selected experts."""
        self._ensure_shmem_views()
        # The kernel uses global E to find the owner of an expert. The Home
        # pointer, however, starts at this rank's first physical expert row.
        E = int(ctx["E"])
        experts_to_fetch = experts_to_copy[int(ctx["rank"])]
        B = int(ctx["B"])
        for full_weight in weight_prefetch_args:
            H = int(full_weight.shape[1])
            Hp = int(full_weight.shape[2])
            home_source_va = getattr(full_weight, _OWNER_SOURCE_VA_ATTR, None)
            slot_source_va = getattr(full_weight, _SLOT_SOURCE_VA_ATTR, None)
            if home_source_va is None or slot_source_va is None:
                raise RuntimeError(
                    "full_weight is missing _moonep_owner_source_va / "
                    "_moonep_slot_source_va: the framework must attach this "
                    "rank's local Home and Slot source addresses (buffer_c."
                    "attach_local_source_addresses) so the Buffer can translate them "
                    "via get_buffer_ptr"
                )
            weight_home = create_sym_tensor_from_source(
                home_source_va, [E, H, Hp], torch.bfloat16, full_weight.device, "weight_home", allow_logical_extent=True
            )
            weight_slots = create_sym_tensor_from_source(
                slot_source_va, [B, H, Hp], torch.bfloat16, full_weight.device, "weight_slots"
            )
            ctx["kernels"]["prefetch"].compute(
                ctx,
                weight_home,
                weight_slots,
                experts_to_fetch,
            )

    def _reused_cache(self) -> dict:
        cache = getattr(self, "_output_cache", None)
        if cache is None:
            cache = self._output_cache = {}
        return cache

    def _reused_output(self, key, like_tensor=None, *, shape=None, dtype=None, device=None):
        cache = self._reused_cache()
        tensor = cache.get(key)
        if tensor is None:
            tensor = (
                torch.empty_like(like_tensor)
                if like_tensor is not None
                else torch.empty(shape, dtype=dtype, device=device)
            )
            cache[key] = tensor
        return tensor

    def _reused_plan_outputs(self, ctx):
        cache = self._reused_cache()
        pair = cache.get("plan_outputs")
        if pair is None:
            pair = allocate_planning_outputs(ctx)
            cache["plan_outputs"] = pair
        return pair

    def dispatch_mxfp8(
        self,
        hidden_sh,
        route_weights_sk,
        topk_experts_sk,
        *,
        num_tokens=None,
        quantize=None,
        wire_storage=None,
        zero_copy=False,
    ):
        """Dispatch FP8 activations and group scales to separate contiguous receive planes.

        By default outputs survive combine publication and are reused on the next dispatch.
        With zero_copy=True they alias the symmetric window until combine or its next use.
        """
        from .mxfp8_transport import Mxfp8Transport

        transport = getattr(self, "_mxfp8_transport", None)
        if transport is None:
            transport = Mxfp8Transport(self, wire_storage=wire_storage)
            self._mxfp8_transport = transport
        return transport.dispatch(
            hidden_sh,
            route_weights_sk,
            topk_experts_sk,
            num_tokens=num_tokens,
            quantize=quantize,
            zero_copy=zero_copy,
        )

    def dispatch(
        self,
        hidden_sh: torch.Tensor,
        route_weights_sk: torch.Tensor | None = None,
        topk_experts_sk: torch.Tensor | None = None,
        *,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        zero_copy: bool = False,
        reuse_outputs: bool = False,
        num_tokens: int | None = None,
    ):
        """dispatch fwd: run planning (unless reusing a plan) and scatter tokens
        to their expert-grouped positions on remote ranks.

        ``zero_copy`` returns
        views of the local symmetric shard (which remote ranks have written
        into via the peer address).

        ``reuse_outputs`` keeps the plan/cu_seqlens and the non-zero-copy output
        tensors on the Buffer instead of allocating them per call: the host-side
        allocator traffic disappears from the per-layer path. The returned
        objects are then only valid until the next ``dispatch`` on this Buffer
        (a single in-flight call per Buffer, which is how the engine drives it),
        and the tensor tails past the dispatched rows are stale by design --
        consumers must key off ``group_list``/``cu_seqlens`` rather than read
        the whole tensor.
        """
        ctx = self._require_ctx()
        self._ensure_shmem_views()
        # A zero bound selects all rows in the current capacity tier.
        ctx["num_valid_tokens"] = int(num_tokens) if num_tokens else 0

        if plan is None:
            assert topk_experts_sk is not None
            topk_flat = topk_experts_sk.reshape(-1)
            assert topk_flat.dtype == torch.int32 and topk_flat.numel() == int(ctx["N"])
            if reuse_outputs:
                plan, cu_seqlens = self._reused_plan_outputs(ctx)
            else:
                plan, cu_seqlens = allocate_planning_outputs(ctx)
            planning_args = (topk_flat, cu_seqlens)
        else:
            cu_seqlens = None
            planning_args = None
            assert isinstance(plan, MoonEPCommPlan)

        if zero_copy:
            hidden_nvsh = ctx["hidden_buf_local"]
            route_weights_nvs = ctx["weights_buf_local"].view(torch.float32) if route_weights_sk is not None else None
        elif reuse_outputs:
            hidden_nvsh = self._reused_output("hidden_nvsh", ctx["hidden_buf_local"])
            route_weights_nvs = (
                self._reused_output(
                    "route_weights_nvs",
                    None,
                    shape=(int(ctx["NvS"]),),
                    dtype=torch.float32,
                    device=ctx["weights_buf"].device,
                )
                if route_weights_sk is not None
                else None
            )
        else:
            hidden_nvsh = torch.empty_like(ctx["hidden_buf_local"])
            route_weights_nvs = (
                torch.empty(ctx["NvS"], dtype=torch.float32, device=ctx["weights_buf"].device)
                if route_weights_sk is not None
                else None
            )

        # Both modes submit on the current stream. The optional event marks completion.
        self._run_dispatch_on_current_stream(
            ctx,
            hidden_sh,
            route_weights_sk,
            planning_args,
            plan,
            hidden_nvsh,
            route_weights_nvs,
            zero_copy=zero_copy,
        )
        if async_finish:
            done = torch_npu.npu.current_stream().record_event()
            return hidden_nvsh, route_weights_nvs, cu_seqlens, plan, done
        return hidden_nvsh, route_weights_nvs, cu_seqlens, plan

    def prefetch_projections(
        self,
        plan: MoonEPCommPlan | None,
        projections: Sequence[torch.Tensor],
        async_finish: bool = False,
    ):
        """Prefetch an arbitrary non-empty sequence of expert projections.

        Every projection is a contiguous bf16 ``[E+B, M, N]`` tensor with
        ``_moonep_owner_source_va`` and ``_moonep_slot_source_va`` attached.
        ``M`` and ``N`` are derived per projection, so FC1 ``[hidden, ffn]``
        and FC2 ``[ffn, hidden]`` may be supplied in the same call.

        Source home weights must be published before this call and remain
        unchanged until the returned event/current-stream work completes.
        Prefetch inserts no cross-rank barriers. Cross-stream consumers and
        slot reuse require explicit event dependencies from the caller.
        """
        ctx = self._require_ctx()
        assert isinstance(plan, MoonEPCommPlan), "Buffer.prefetch_projections: plan is required"
        assert isinstance(projections, Sequence) and len(projections) > 0, (
            "prefetch_projections requires a non-empty projection sequence"
        )
        projections = tuple(projections)
        for projection in projections:
            assert projection.dtype == torch.bfloat16 and projection.is_contiguous()
            assert projection.ndim == 3
            assert int(projection.shape[0]) == int(ctx["E"]) + int(ctx["B"])
            assert all(int(dimension) > 0 for dimension in projection.shape[1:])

        self._run_prefetch_weight_on_current_stream(
            ctx,
            plan.experts_to_copy,
            projections,
        )
        if async_finish:
            return torch_npu.npu.current_stream().record_event()
        return None

    def combine_weighted(
        self,
        plan,
        hidden_nvsh,
        source_topk_weights_sk,
        *,
        num_tokens,
        zero_copy=False,
        fused_publish=False,
        row_counts=None,
        clear_publish_tail=True,
    ):
        """FP32 multiply/accumulate, one final BF16 cast (MTE/UDMA).
        source weights are local to the original token rank; no weight RMA.
        Calls and scratch reuse must remain ordered on the current NPU stream.
        Fused publication copies valid BF16 rows to SHMEM. Optional int64
        row_counts stay on the device. clear_publish_tail=False permits
        leaving the remaining capacity unchanged. Use it only with plans
        whose reads are confined to the published prefix on every rank.
        zero_copy=True consumes the BF16 shard directly after its producer
        finishes on this stream. The inter-rank synchronization still applies.
        """
        ctx = self._require_ctx()
        self._ensure_shmem_views()
        capacity, hidden_size, valid_tokens = _validate_weighted_combine_inputs(
            ctx,
            plan,
            hidden_nvsh,
            source_topk_weights_sk,
            num_tokens=num_tokens,
            fused_publish=fused_publish,
            zero_copy=zero_copy,
            row_counts=row_counts,
        )
        ctx["num_valid_tokens"] = valid_tokens
        if fused_publish:
            publish_expert_rows(
                hidden_nvsh,
                ctx["hidden_buf_local"],
                row_counts,
                clear_tail=clear_publish_tail,
            )
        elif zero_copy:
            if hidden_nvsh.data_ptr() != ctx["hidden_buf_local"].data_ptr():
                raise ValueError("zero_copy hidden input must alias the symmetric local shard")
        else:
            ctx["hidden_buf_local"].copy_(hidden_nvsh)
        output = torch.empty(capacity, hidden_size, dtype=torch.bfloat16, device=hidden_nvsh.device)
        ctx["kernels"]["combine"].compute_weighted(ctx, output, plan, source_topk_weights_sk)
        return output, None, None


class _CapacityView(Buffer):
    """A serial-use logical tier with its own plan, outputs and prefetch state."""

    def __init__(self, owner: Buffer, capacity: int):
        physical = owner._require_ctx()
        rows = capacity * physical["K"]
        blocks = _planning_num_sms(physical["num_sms"], rows, physical["config"].planning_num_cores)
        local_elems, symmetric_bytes = planning_workspace_sizes(
            capacity, physical["K"], physical["E"], rows, physical["R"], blocks
        )
        if (
            local_elems > physical["planning_workspace"].numel()
            or symmetric_bytes > physical["kernels"]["planning"].workspace_bytes
        ):
            raise ValueError("planning workspace exceeds the maximum tier allocation")

        # This context is copied at pool construction, before any dispatch.
        # The owner provides shared storage and operators, including Combine scratch.
        # Each view keeps its own output cache and per-call hooks.
        hidden = physical["hidden_buf"][:rows]
        weights = physical["weights_buf"][:rows]
        self._ctx = dict(
            physical,
            S=capacity,
            N=rows,
            NvS=rows,
            planning_num_sms=blocks,
            planning_workspace=physical["planning_workspace"][:local_elems],
            hidden_buf=hidden,
            hidden_buf_local=hidden,
            weights_buf=weights,
            weights_buf_local=weights,
            shmem_footprint_bytes=0,
        )
        self._owner = owner
        self.explicitly_destroy = owner.explicitly_destroy
        self._destroyed = False
        owner._capacity_views.add(self)

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self._ctx = None
        self._owner._capacity_views.discard(self)
        self._owner = None
