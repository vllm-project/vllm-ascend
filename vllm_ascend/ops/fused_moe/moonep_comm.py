# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
"""MoonEP communication backend for expert-parallel MoE.

Planning assigns routed rows to local Home experts or redundant Slots.
MoonEP dispatches activations over SHMEM and the weight manager prefetches
remote experts into the selected Slots. Grouped MLP consumes Home rows
followed by Slot rows. Weighted combine uses the source rank's FP32 Top-K
weights and group counts to gather valid expert results.

Model Runner V2 initializes the SHMEM buffer pools and publishes weights
after model loading. Each step selects a capacity shared by all EP ranks,
and kernels use the real token count to exclude unused capacity.

MoonEP requires eager execution, contiguous expert sharding, and more than
one EP rank. Dynamic EPLB, expert maps, mixed placement, and LoRA are
unsupported. The runtime loads when the backend is first used.
"""

from __future__ import annotations

import ipaddress
import threading
from dataclasses import dataclass

import torch
import torch_npu  # noqa: F401
from vllm.distributed.parallel_state import get_dp_group, get_ep_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger

from vllm_ascend.ascend_config import MoonEPConfig, get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, get_moonep_tokens_capacity
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoETokenDispatchInput,
    MoETokenDispatchOutput,
    TMoECombineMetadata,
)
from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult, MoECommMethod
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAll2All
from vllm_ascend.ops.fused_moe.token_dispatcher import MoETokenDispatcher


@dataclass
class MoonEPCombineMetadata:
    """Plan, weights, and row counts shared by one dispatch, MLP, and combine."""

    plan: object  # MoonEPCommPlan
    buffer: object  # MoonEP Buffer used for this call
    num_tokens: int  # actual (pre-pad) token count of this MoE call
    hidden_shape: torch.Size  # original hidden_states shape (for restore)
    group_list: torch.Tensor  # Home and Slot row counts for fused publication
    source_topk_weights_sk: torch.Tensor  # FP32 Top-K weights on the source rank


# AscendRoutedExperts registers each layer when MoonEP is enabled.
# V2 load_model then initializes the pools and publishes weights after loading.
# Collective SHMEM initialization needs the full set of descriptors up front.
_moonep_layer_registry: list[dict] = []
_registry_lock = threading.Lock()


def _moonep_pool_capacities(s_max: int, cost_per_token: int, config: MoonEPConfig) -> list[int]:
    """Build the capacity ladder for one buffer pool.

    Each rung fixes receive capacity at S*K rows, independently of the real
    token count used for planning, routing and expert computation. Powers of
    two cover small steps through 512; uniformly spaced rungs cover larger
    steps. The tier count and memory budget guide automatic spacing.

    ``cost_per_token`` estimates hidden-buffer bytes per token of capacity
    (K*H*2). The budget guides rung spacing, not a hard cap on total memory:
    operator workspaces and other buffers also occupy device memory. Every
    rung is created before collective SHMEM initialization.
    """
    if config.pool_token_capacity_tiers:
        return [c for c in config.pool_token_capacity_tiers if c < s_max] + [s_max]
    s_max = int(s_max)
    caps: list[int] = []

    def _add(c: int) -> None:
        c = int(c)
        if 0 < c <= s_max and c not in caps:
            caps.append(c)

    # Powers of two up to 512, then uniform spacing up to s_max. This keeps
    # the gap between selected capacity and the real step size bounded by
    # the uniform step; unused capacity does not become expert token load.
    #
    # Keep the existing spacing heuristic for shape-specific plans and outputs.
    # All tiers in this geometry share the largest tier's SHMEM allocation.
    max_rungs = config.pool_max_tier_count
    budget = config.pool_memory_budget_mib * 2**20
    base = [c for c in (16, 32, 64, 128, 256, 512) if c <= s_max]
    for c in base:
        _add(c)
    top = base[-1] if base else s_max
    if s_max > top:
        # smallest uniform step that fits both caps
        step = 128
        while step < s_max:
            count = (s_max - top) // step
            span = (top + s_max) / 2.0 * count * cost_per_token
            if count + len(base) <= max_rungs and (budget <= 0 or span <= budget):
                break
            step *= 2
        c = top + step
        while c <= s_max:
            _add(c)
            c += step
    _add(s_max)
    return sorted(caps)


def _step_token_count() -> int | None:
    """Rank-symmetric token count for this step, or None when unknown.

    The forward context takes the maximum from DP token-count metadata,
    or the local count without DP. Missing context or DP metadata returns
    None so every EP rank falls back to the full capacity.
    """
    try:
        forward_context = get_forward_context()
    except Exception:  # noqa: BLE001
        return None
    if get_dp_group().world_size > 1 and forward_context.dp_metadata is None:
        return None
    return _EXTRA_CTX.max_tokens_across_dp


def register_moonep_layer(*, E: int, K: int, H: int, nle: int, layer=None) -> None:
    """Record one MoE layer for MoonEP. Cheap; only called when enabled."""
    with _registry_lock:
        _moonep_layer_registry.append({"E": int(E), "K": int(K), "H": int(H), "nle": int(nle), "layer": layer})


def _registry_keys() -> set[tuple]:
    with _registry_lock:
        return {(e["E"], e["K"], e["H"], e["nle"]) for e in _moonep_layer_registry}


_AICPU_WARMUP_OP = "npu_vllm_quant_lightning_indexer_metadata"


def _warmup_aicpu_custom_scheduler() -> bool:
    """Start the AICPU custom scheduler before SHMEM maps peer memory.

    The driver can reject scheduler startup after cross-device mappings
    exist (error 22201), stalling subsequent attention metadata operations.
    Submitting one small metadata task triggers startup when available.
    """
    rank = get_ep_group().rank_in_group
    try:
        # Model loading may finish before a forward context exists.
        capturing = bool(_EXTRA_CTX.capturing)
    except Exception:  # noqa: BLE001
        capturing = False
    if capturing:
        # Warmup submits work and synchronizes the host, both unsafe during capture.
        logger.info("[moonep-init r%s] stage=aicpu-warmup skipped (capturing)", rank)
        return False
    try:
        op = getattr(torch.ops._C_ascend, _AICPU_WARMUP_OP)
    except Exception:  # noqa: BLE001 - The metadata operator may be unavailable.
        logger.info("[moonep-init r%s] stage=aicpu-warmup skipped (op %s not registered)", rank, _AICPU_WARMUP_OP)
        return False
    dev = f"npu:{torch.npu.current_device()}"
    lens = torch.ones(1, dtype=torch.int32, device=dev)
    try:
        op(
            num_heads_q=64,
            num_heads_k=1,
            head_dim=128,
            query_quant_mode=0,
            key_quant_mode=0,
            actual_seq_lengths_query=lens.clone(),
            actual_seq_lengths_key=lens.clone(),
            batch_size=1,
            max_seqlen_q=1,
            max_seqlen_k=1,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=512,
            sparse_mode=3,
            pre_tokens=(1 << 63) - 1,
            next_tokens=(1 << 63) - 1,
            cmp_ratio=4,
            device=dev,
        )
        torch.npu.synchronize()
    except Exception as exc:  # noqa: BLE001 - Warmup is best effort.
        logger.warning(
            "[moonep-init r%s] stage=aicpu-warmup FAILED (%s: %s). "
            "The AICPU scheduler may not have started. A5 attention metadata operations may stall.",
            rank,
            type(exc).__name__,
            exc,
        )
        return False
    logger.info("[moonep-init r%s] stage=aicpu-warmup done op=%s", rank, _AICPU_WARMUP_OP)
    return True


def _check_moonep_rank_config(config: MoonEPConfig, ep_group) -> None:
    """Check the collective settings once, before any symmetric allocations."""
    configs = [None] * ep_group.world_size
    torch.distributed.all_gather_object(configs, config, group=ep_group.cpu_group)
    if any(other != config for other in configs):
        raise ValueError("All EP ranks must use the same moonep_config.")


def _bootstrap_shmem(shmem_runtime, group, config: MoonEPConfig) -> None:
    """Bootstrap SHMEM through the rank-zero config store or a UID broadcast."""
    bootstrap = config.shmem_bootstrap_type
    use_udma = config.use_udma
    prefetch_overlap = config.requires_prefetch_queue
    logger.info(
        "[moonep-init r%s] stage=shmem-init-enter bootstrap_type=%s",
        get_ep_group().rank_in_group,
        bootstrap,
    )
    if bootstrap == "ipport":
        from vllm.config import get_current_vllm_config

        from vllm_ascend.moonep.buffer_c import symmetric_descriptors

        port = config.shmem_bootstrap_port
        parallel = get_current_vllm_config().parallel_config
        bootstrap_ip = parallel.data_parallel_master_ip
        local_dp = parallel.data_parallel_size_local or parallel.data_parallel_size
        if not bootstrap_ip:
            raise RuntimeError("MoonEP ipport bootstrap requires a DP master address")
        # Every node must be able to reach the same rank-zero store.
        if parallel.data_parallel_size > local_dp:
            try:
                loopback = ipaddress.ip_address(bootstrap_ip).is_loopback
            except ValueError:
                loopback = bootstrap_ip.lower() == "localhost"
            if loopback:
                raise RuntimeError(
                    "Multi-node MoonEP requires --data-parallel-address to be reachable from every node, not loopback"
                )
        shmem_runtime.init_with_ip_port(
            group=group,
            ip_port=f"tcp://{bootstrap_ip}:{port}",
            descriptors=symmetric_descriptors(),
            enable_udma=use_udma,
            qp_count=0,
            prefetch_overlap=prefetch_overlap,
        )
    else:
        shmem_runtime.init_with_buffer(group=group, enable_udma=use_udma, prefetch_overlap=prefetch_overlap)
    logger.info("[moonep-init r%s] stage=shmem-init-done", get_ep_group().rank_in_group)


class _MoonEPRuntime:
    """Build all capacity pools before registering their VMM descriptors collectively."""

    def __init__(self):
        self._lock = threading.Lock()
        self._ready = False
        self._fail: Exception | None = None
        self._buffers: dict[tuple, object] = {}
        self._pads: dict[tuple, dict] = {}
        self._state_by_w13: dict = {}

    def lookup_slot_state(self, weight_id: int):
        return self._state_by_w13.get(weight_id)

    def _ensure_initialized(self):
        with self._lock:
            if self._ready:
                return
            if self._fail is not None:
                raise RuntimeError(f"MoonEP runtime failed to initialize: {self._fail}") from self._fail
            try:
                self._initialize_locked()
            except Exception as exc:  # noqa: BLE001 - keep the first failure
                self._fail = exc
                raise
            self._ready = True

    def _initialize_locked(self):
        # Initialize the native MoonEP package only when the runtime is selected.
        from vllm_ascend.moonep import Buffer, ShmemRuntime
        from vllm_ascend.ops.fused_moe.moonep_weight_manager import _build_slot_states

        if ShmemRuntime.is_initialized():
            raise RuntimeError("MoonEP: ShmemRuntime already initialized outside the MoonEP runtime.")
        ep_group = get_ep_group()
        group = ep_group.device_group
        R = ep_group.world_size
        if R <= 1:
            raise RuntimeError("MoonEP requires expert parallelism (EP world size > 1).")
        capacity = get_moonep_tokens_capacity()
        if capacity is None or capacity <= 0:
            raise RuntimeError("MoonEP: token capacity S was not configured (set_moonep_tokens_capacity).")
        # Fix the transport once before creating Buffers and SHMEM contexts.
        config = get_ascend_config().moonep_config
        _check_moonep_rank_config(config, ep_group)
        use_udma = config.use_udma

        keys = sorted(_registry_keys())
        if not keys:
            raise RuntimeError(
                "MoonEP: no MoE layers registered (register_moonep_layer). "
                "MoE layers must be created before the first forward."
            )
        logger.info("[moonep-init r%s] stage=creating-buffers nkeys=%s", get_ep_group().rank_in_group, len(keys))
        # Validate + create every Buffer *before* the single collective init.
        for E, K, H, nle in keys:
            if E % R != 0:
                raise ValueError(f"MoonEP: num_experts E={E} must be divisible by EP size R={R}.")
            if nle != E // R:
                raise NotImplementedError(
                    f"MoonEP: local experts {nle} != E/R = {E // R}; only plain contiguous "
                    "expert sharding is supported (no dynamic EPLB / expert maps)."
                )
            if K > 16:
                raise ValueError(f"MoonEP: combine supports K <= 16, got K={K}.")
            if H % 16 != 0:
                raise ValueError(f"MoonEP: combine requires H % 16 == 0, got H={H}.")
            if K * H * capacity >= 2**31:
                raise ValueError("MoonEP requires S*K*H < 2^31.")
            capacities = _moonep_pool_capacities(int(capacity), cost_per_token=K * H * 2, config=config)
            self._buffers[(E, K, H)] = Buffer.create_capacity_pool(
                capacities,
                H,
                K,
                E,
                R,
                group=group,
                explicitly_destroy=True,
                config=config,
            )
            logger.info(
                "[moonep-init r%s] stage=pool-ready E=%s K=%s H=%s capacities=%s",
                get_ep_group().rank_in_group,
                E,
                K,
                H,
                capacities,
            )
            # Static [S_max, *] workspace shared across layers of one shape.
            # Each call overwrites the real prefix; kernels ignore the tail.
            dev = f"npu:{torch.npu.current_device()}"
            self._pads[(E, K, H)] = {
                "hidden": torch.zeros(capacity, H, dtype=torch.bfloat16, device=dev),
                "topk": torch.zeros(capacity, K, dtype=torch.int32, device=dev),
                "combine_route": torch.zeros(capacity, ((K + 7) // 8) * 8, dtype=torch.float32, device=dev),
            }
        dev = int(torch.npu.current_device())
        ep_grp = get_ep_group()
        rank = ep_grp.rank_in_group
        with _registry_lock:
            entries = list(_moonep_layer_registry)
        # All loaded payload layouts and per-pool counts are known before
        # allocating caches; no new descriptors may be added after SHMEM init.
        self._states = states = _build_slot_states(entries, rank, dev, config.cached_expert_count)
        self._state_by_w13 = {id(st._w13_src): st for st in states}

        prefetch_overlap = config.requires_prefetch_queue
        if prefetch_overlap:
            ShmemRuntime.validate_udma_prefetch_overlap()
        if not ShmemRuntime.is_initialized():
            # Bootstrap maps peer memory, so the AICPU scheduler must start first.
            _warmup_aicpu_custom_scheduler()
            _bootstrap_shmem(ShmemRuntime, group, config)
        qp_layout = ShmemRuntime.require_udma_prefetch_overlap() if prefetch_overlap else None
        if qp_layout is not None:
            logger.info(
                "[moonep-udma-qp] allocated=%s dispatch_count=%s prefetch_qp=%s",
                qp_layout[0],
                qp_layout[1],
                qp_layout[2],
            )
        self._validate_buffer_backends(use_udma, prefetch_overlap_ready=qp_layout is not None)
        dev = torch.npu.current_device()
        torch.npu.synchronize(dev)
        torch.npu.empty_cache()
        allocated_before = torch.npu.memory_allocated(dev)
        free_before, _ = torch.npu.mem_get_info(dev)
        for st in self._states:
            st.publish()
        torch.npu.synchronize(dev)
        torch.npu.empty_cache()
        free_after, _ = torch.npu.mem_get_info(dev)
        released_layers = sum(bool(getattr(st, "_released", False)) for st in self._states)
        logger.info(
            "[moonep-release r%s] home_backed_layers=%s/%s torch_allocated_released_bytes=%s "
            "device_free_delta_bytes=%s device_free_bytes=%s",
            ep_group.rank_in_group,
            released_layers,
            len(self._states),
            allocated_before - torch.npu.memory_allocated(dev),
            free_after - free_before,
            free_after,
        )

    def _validate_buffer_backends(self, use_udma: bool, *, prefetch_overlap_ready: bool) -> None:
        """Record queue readiness and check the effective transport of each pooled buffer."""
        transport = "udma" if use_udma else "mte"
        for (experts, topk, hidden), pool in self._buffers.items():
            for cap, buffer in pool.items():
                ctx = buffer._require_ctx()
                ctx["udma_prefetch_overlap_ready"] = prefetch_overlap_ready
                if ctx["use_udma"] != use_udma:
                    raise RuntimeError("MoonEP Buffer transport does not match SHMEM initialization")
                logger.info(
                    "[moonep-backend r%s] E=%s K=%s H=%s S=%s planning=mte dispatch=%s combine=%s prefetch=%s",
                    get_ep_group().rank_in_group,
                    experts,
                    topk,
                    hidden,
                    cap,
                    transport,
                    transport,
                    transport,
                )


_MOONEP_RUNTIME = _MoonEPRuntime()


def ensure_runtime_initialized() -> None:
    """Initialize the registered layers after weight loading and before the first forward.

    Warm up the AICPU scheduler before establishing cross-device mappings.
    All EP ranks must enter SHMEM initialization with the same buffer layout.
    """
    if not get_ascend_config().moonep_config.enable_moonep:
        return
    if get_ep_group().world_size <= 1:
        return
    _MOONEP_RUNTIME._ensure_initialized()


# Cache the capacity ladder for each initialized buffer pool.
_GEO_CACHE: dict = {}


def _geometry(E: int, K: int, H: int) -> dict:
    """Cache the sorted capacities and upper bound of an (E, K, H) pool."""
    geo = _GEO_CACHE.get((E, K, H))
    if geo is None:
        caps = sorted(_MOONEP_RUNTIME._buffers[(E, K, H)])
        geo = {"caps": caps, "s_max": caps[-1]}
        _GEO_CACHE[(E, K, H)] = geo
    return geo


def _select_buffer_for_step(E: int, K: int, H: int, tokens: int):
    """Return the selected Buffer, its capacity, and the workspace shared by its pool."""
    _MOONEP_RUNTIME._ensure_initialized()
    pool_key = (E, K, H)
    pool = _MOONEP_RUNTIME._buffers[pool_key]
    geo = _geometry(E, K, H)
    s_max = geo["s_max"]
    step_tokens = _step_token_count()
    if step_tokens is None or step_tokens > s_max:
        capacity = s_max
    else:
        capacity = next(c for c in geo["caps"] if c >= step_tokens)
    if capacity < tokens:
        raise RuntimeError(f"MoonEP: step has {tokens} tokens but the selected capacity is {capacity} (s_max={s_max}).")
    return pool[capacity], capacity, _MOONEP_RUNTIME._pads[pool_key]


def _moonep_dispatch_transport(quant, hidden_states) -> str:
    """Select from per-layer quant metadata; never reinterpret quantized input."""
    from vllm_ascend.quantization.quant_type import QuantType

    if quant.quant_type != QuantType.W4A8MXFP:
        return "bf16"
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        raise ValueError("MXFP8 transport expects contiguous original BF16 activations")
    mxfp = quant.mxfp
    if mxfp is None:
        raise ValueError("W4A8MXFP dispatch requires MXFP quantization parameters")
    if mxfp.act_quant_type not in (None, torch.float8_e4m3fn):
        raise NotImplementedError("W4A8MXFP dispatch requires E4M3 activations")

    # BF16 dispatch does not need the MXFP8 layout helpers.
    FLOAT8_E8M0FNU_DTYPE = getattr(torch, "float8_e8m0fnu", None)
    from vllm_ascend.moonep.mxfp8_transport import wire_geometry

    if FLOAT8_E8M0FNU_DTYPE is None:
        raise NotImplementedError("MXFP8 dispatch requires E8M0 scale dtype support")
    # torch-npu quant methods pass the backend's format identifier, whereas
    # tensor-facing callers may use the native torch dtype. Both denote E8M0;
    # an arbitrary uint8 carrier dtype alone does not declare a scale format.

    npu_e8m0_format = getattr(torch_npu, "float8_e8m0fnu", None)
    if mxfp.per_token_scale_dtype not in (None, FLOAT8_E8M0FNU_DTYPE, npu_e8m0_format):
        raise NotImplementedError("W4A8MXFP dispatch requires group32 E8M0 activation scales")
    # Validate the activation layout before launching MXFP8 Dispatch.
    wire_geometry(int(hidden_states.shape[1]))
    return "mxfp8"


class TokenDispatcherWithMoonEP(MoETokenDispatcher[TMoECombineMetadata]):
    """Dispatch home/Slot rows and combine using source-rank FP32 route weights."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_k = int(kwargs.get("top_k", 0))
        self.num_experts = int(kwargs.get("num_experts", 0))
        self.num_local_experts = int(kwargs.get("num_local_experts", 0))
        self._logged_transports: set[tuple] = set()

    def token_dispatch(
        self,
        token_dispatch_input: MoETokenDispatchInput,
    ) -> MoETokenDispatchOutput[TMoECombineMetadata]:
        if _EXTRA_CTX.capturing:
            raise RuntimeError(
                "MoonEP dispatch cannot run inside captured graphs; "
                "run with --enforce-eager (or disable graph capture) when MoonEP is enabled."
            )
        if token_dispatch_input.routing.apply_router_weight_on_input:
            raise NotImplementedError(
                "MoonEP applies routing weights at Combine and does not support apply_router_weight_on_input"
            )
        hidden_states = token_dispatch_input.hidden_states
        topk_weights = token_dispatch_input.topk_weights
        topk_ids = token_dispatch_input.topk_ids
        if hidden_states.dim() != 2:
            raise ValueError(f"MoonEP dispatch expects 2D hidden_states, got shape {tuple(hidden_states.shape)}")
        T, H = hidden_states.shape
        E, K = self.num_experts, self.top_k
        transport = _moonep_dispatch_transport(token_dispatch_input.quant, hidden_states)
        use_mxfp8 = transport == "mxfp8"
        if K <= 0 or E <= 0:
            raise ValueError(f"MoonEP: invalid geometry K={K}, E={E}")

        s_max = get_moonep_tokens_capacity()
        if s_max is None or T > s_max:  # noqa: SIM300 - retain the original token-bound check
            raise RuntimeError(
                f"MoonEP: step has {T} tokens > static capacity S={s_max}. "
                "Raise --max-num-batched-tokens or disable MoonEP."
            )
        # Every EP rank picks the same pooled capacity (see _step_token_count).
        # Kernels bound their row loops by the real T (num_valid_tokens), so
        # planning, balancing and computation exclude the unused capacity.
        buffer, capacity, pads = _select_buffer_for_step(E, K, H, T)
        hidden_c = pads["hidden"][:capacity]
        topk_c = pads["topk"][:capacity]
        dispatch_route_weights = None
        if buffer._require_ctx()["config"].enable_source_deduplication:
            if "route" not in pads:
                pads["route"] = torch.zeros_like(pads["topk"], dtype=torch.float32)
            dispatch_route_weights = pads["route"][:capacity]
            dispatch_route_weights[:T].copy_(topk_weights)
        if hidden_states.dtype != torch.bfloat16:
            hidden_states = hidden_states.to(torch.bfloat16)
        if not use_mxfp8:
            hidden_c[:T].copy_(hidden_states)
        topk_c[:T].copy_(topk_ids)
        # Weighted combine reads the original FP32 Top-K weights on the source rank.
        source_topk_weights_sk = pads["combine_route"][:capacity]
        source_topk_weights_sk[:T, :K].copy_(topk_weights)

        dispatch_scale = None
        if use_mxfp8:
            h_nvs, dispatch_scale, _, _, plan = buffer.dispatch_mxfp8(
                hidden_states,
                dispatch_route_weights,
                topk_c,
                num_tokens=T,
                wire_storage=hidden_c,
                zero_copy=True,
            )
        else:
            # GMM1 consumes the symmetric shard in place. GMM2 may reuse it on the same stream.
            h_nvs, _, _, plan = buffer.dispatch(
                hidden_c,
                dispatch_route_weights,
                topk_c,
                zero_copy=True,
                num_tokens=T,
                reuse_outputs=True,
            )
        quant_type = token_dispatch_input.quant.quant_type
        log_key = (quant_type, H)
        if log_key not in self._logged_transports:
            reason = "W4A8MXFP_E4M3_group32" if use_mxfp8 else "existing_BF16_dispatch_path"
            logger.info(
                "[moonep-dispatch-auto] quant_type=%s transport=%s H=%s reason=%s",
                quant_type,
                transport,
                H,
                reason,
            )
            self._logged_transports.add(log_key)

        local_counts = plan.local_counts
        # group_list bounds GMM work within the full dispatch shard. Give the MLP
        # a separate view because dispose_tensor() can repoint its Tensor object.
        dispatched_view = h_nvs[:]
        return MoETokenDispatchOutput(
            hidden_states=dispatched_view,
            dynamic_scale=dispatch_scale[: dispatched_view.shape[0]] if dispatch_scale is not None else None,
            group_list=local_counts,
            group_list_type=1,  # count mode
            combine_metadata=MoonEPCombineMetadata(
                plan=plan,
                buffer=buffer,
                num_tokens=T,
                hidden_shape=hidden_states.shape,
                group_list=local_counts,
                source_topk_weights_sk=source_topk_weights_sk,
            ),
        )

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        assert bias is None, "Bias is not supported in TokenDispatcherWithMoonEP."
        assert isinstance(combine_metadata, MoonEPCombineMetadata)
        T = combine_metadata.num_tokens
        # Slot applies source-rank FP32 route weights inside combine, retaining
        # FP32 products until the final BF16 output cast. Grouped matmul keeps
        # the MLP output rows in the dispatched shard order.
        if combine_metadata.source_topk_weights_sk is None:
            raise ValueError("MoonEP Slot combine requires source-rank route weights")
        buffer = combine_metadata.buffer
        row_counts = combine_metadata.group_list
        destination = buffer.combine_output
        if (
            destination is not None
            and hidden_states.shape == destination.shape
            and hidden_states.data_ptr() == destination.data_ptr()
        ):
            publish_options = {"zero_copy": True}
        else:
            if row_counts is None:
                raise ValueError("Fused publish requires counts for a masked tail")
            publish_options = {"fused_publish": True, "row_counts": row_counts, "clear_publish_tail": False}
        out, _, _ = buffer.combine_weighted(
            plan=combine_metadata.plan,
            hidden_nvsh=hidden_states,
            source_topk_weights_sk=combine_metadata.source_topk_weights_sk,
            num_tokens=T,
            **publish_options,
        )
        return out[:T].view(combine_metadata.hidden_shape)


class MoonEPCommImpl(MoECommMethod):
    """Expert-parallel MoE over MoonEP SHMEM dispatch, reusing the all-to-all
    prepare/finalize (TP slicing/unpadding semantics) and the standard MLP."""

    def pad_and_split_input_ids(self, input_ids):
        return self.prepare_finalize.pad_and_split_input_ids(input_ids)  # type: ignore[attr-defined]

    def _get_token_dispatcher(self):
        return TokenDispatcherWithMoonEP(
            top_k=self.moe_config.experts_per_token,
            num_experts=self.moe_config.num_experts,
            num_local_experts=self.moe_config.num_local_experts,
        )

    def _get_prepare_finalize(self):
        return PrepareAndFinalizeWithAll2All(self.moe_config)

    def fused_experts(self, fused_experts_input, quant_method=None):
        from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
        from vllm_ascend.ops.fused_moe.moonep_weight_manager import run_slot_forward

        layer = fused_experts_input.layer
        if layer is None or quant_method is None:
            raise RuntimeError("MoonEP requires the routed-expert layer and quant method")
        if fused_experts_input.lora_context is not None:
            raise NotImplementedError("MoonEP Slot does not support MoE LoRA")
        lookup_slot_state = _MOONEP_RUNTIME.lookup_slot_state
        state = lookup_slot_state(id(layer.w13_weight))
        if state is None:
            raise RuntimeError("MoonEP balance state missing: initialize after expert weight loading")
        from vllm_ascend.ops.fused_moe.moonep_weight_manager import select_prefetch_layer

        select_prefetch_layer(layer)
        record_stage_events = bool(getattr(layer, "return_with_event", False))
        if record_stage_events:
            from vllm_ascend.ascend_config import get_ascend_config

            record_stage_events = bool(get_ascend_config().multistream_overlap_shared_expert)
        before_dispatch_evt = torch.npu.current_stream().record_event() if record_stage_events else None
        disp = self.token_dispatcher.token_dispatch(build_token_dispatch_input(fused_experts_input=fused_experts_input))
        meta = disp.combine_metadata
        mlp_rows, before_gmm2_evt = run_slot_forward(
            state=state,
            lookup_slot_state=lookup_slot_state,
            buffer=meta.buffer,
            plan=meta.plan,
            token_dispatch_output=disp,
            fused_experts_input=fused_experts_input,
            use_fusion_ops=None,
            moe_config=self.moe_config,
            quant_method=quant_method,
            record_before_gmm2=record_stage_events,
        )
        before_combine_evt = torch.npu.current_stream().record_event() if record_stage_events else None
        routed_out = self.token_dispatcher.token_combine(mlp_rows, meta)
        return FusedExpertsResult(
            routed_out=routed_out,
            before_dispatch_evt=before_dispatch_evt,
            before_gmm2_evt=before_gmm2_evt,
            before_combine_evt=before_combine_evt,
            shared_activation_overlap_start_evt=before_gmm2_evt,
            group_list_type=disp.group_list_type,
            expert_tokens=disp.group_list,
        )
