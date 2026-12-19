# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.config import LoadConfig, ModelConfig
from vllm.distributed.eplb.eplb_state import EplbModelState
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_ep_group,
    get_tp_group,
)
from vllm.distributed.utils import set_gloo_backend_timeout
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.model_executor.models.interfaces import get_mixture_of_experts_model
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest
from vllm.v1.worker.sentinel.eplb_redistribute import (
    mark_dead_expert_slots_inplace,
    redistribute_expert_placement,
)
from vllm.v1.worker.sentinel.gpu_worker_sentinel import (
    WorkerSentinel as GPUWorkerSentinel,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import (
    MoECommType,
    get_mc2_tokens_capacity,
    select_moe_comm_method,
    use_cann_megamoe,
)
from vllm_ascend.device.device_config import get_ascend_device_type, is_950
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.eplb.eplb_state import refresh_model_routing_tables
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.sentinel import WorkerRecoveryResult, mooncake_recovery
from vllm_ascend.worker.sentinel.eplb_redistribute import (
    densify_routing_tables,
    reload_experts_from_disk,
    validate_expert_checkpoint_layout,
    validate_expert_reload_methods,
)
from vllm_ascend.worker.sentinel.graph_recovery import (
    recover_acl_graphs,
    validate_graph_recovery,
)
from vllm_ascend.worker.sentinel.uce_fault import (
    HbmUceNonKvFault,
    classify_uce_after_stop,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker


_sentinel: "WorkerSentinel | None" = None


def _agree_fault_classification(
    store: torch.distributed.Store,
    rank_key: str,
    members: list[str],
    report: str,
    timeout: timedelta,
) -> bytes:
    """Classify faults across workers before device restart."""
    store.set(rank_key, report)
    if store.check(members):
        reports = store.multi_get(members)
        if b"non_kv" in reports:
            result = "non_kv"
        else:
            statuses = [json.loads(value) for value in reports]
            if not any(hit for hit, _ in statuses):
                result = "normal"
            elif all(abort for _, abort in statuses):
                result = "kv"
            else:
                result = "HBM prefix recovery requires retry with abort=True on every worker"
        return store.compare_set("decision", "", result)
    return _wait_recovery_decision(store, timeout, "HBM retry classification timed out")


def _agree_recovery_ready(store, rank_key, members, timeout) -> bytes:
    """Wait for every worker to finish transfer teardown before reset."""
    store.set(rank_key, "ready")
    if store.check(members):
        return store.compare_set("decision", "", "ready")
    return _wait_recovery_decision(store, timeout, "Timed out waiting for KV transfer teardown")


def _wait_recovery_decision(store, timeout, timeout_message) -> bytes:
    # A late participant cannot overwrite an earlier failure or timeout.
    try:
        store.wait(["decision"], timeout)
    except torch.distributed.DistStoreError:
        return store.compare_set("decision", "", timeout_message)
    return store.get("decision")


def _num_local_experts(model_state: EplbModelState) -> int:
    """How many per-expert weight tensors each original EP rank hosts (dead ranks keep theirs)."""
    return model_state.physical_to_logical_map.shape[1] // get_ep_group().world_size


def _pause_faulted_worker_watchdogs() -> None:
    """Pause local NPU group watchdogs without stopping device tasks.

    STOP cannot interrupt an event query already sleeping in PTA. The existing
    restart_device recovery path restores RUN after clearing each work list.
    """
    try:
        from torch.distributed.distributed_c10d import _pg_map
        from torch_npu.npu._recovery import WATCHDOG_STATUS_STOP

        npu_device = torch.device("npu")
        groups = tuple(_pg_map)
    except Exception:
        logger.exception("[FT] Cannot enumerate NPU watchdogs; preserving original worker fault")
        return

    stopped = 0
    failed = 0
    for pg in groups:
        try:
            if npu_device not in pg._device_types:
                continue
            pg._get_backend(npu_device).set_watchdog_status(WATCHDOG_STATUS_STOP)
            stopped += 1
        except Exception:
            failed += 1
            logger.exception("[FT] Cannot pause NPU watchdog; continuing with remaining groups")
    logger.warning("[FT] Fault-time watchdog pause: stopped=%s failed=%s", stopped, failed)


def fault_barrier_wrapper(method: Callable):
    """Mark the worker faulted and report it; reset only after a recovery command."""

    def wrapped(self, *args, **kwargs):
        sentinel = _sentinel
        if sentinel is None:
            return method(self, *args, **kwargs)
        if sentinel.worker_faulted:
            raise RuntimeError(f"[FT] worker is faulted and will not use the device until retry: {sentinel.fault_info}")
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            rank = getattr(self, "rank", None)
            rank_desc = f"rank {rank}" if isinstance(rank, int) else "worker"
            # Serialize fault marking; device recovery belongs to the command path.
            with sentinel._fault_lock:
                if sentinel.worker_faulted:
                    exc.__traceback__ = None
                    raise exc
                sentinel.worker_faulted = True
                sentinel.fault_info = f"{type(exc).__name__}: {exc}"
                _pause_faulted_worker_watchdogs()
                logger.warning("[FT] Marking %s faulted after: %s", rank_desc, exc)
                # Drop the frames that pin device tensors of the broken stream.
                exc.__traceback__ = None
                raise RuntimeError(f"[FT] worker faulted: {sentinel.fault_info}")

    return wrapped


class WorkerSentinel(GPUWorkerSentinel):
    """Per-worker sentinel for fault tolerance on Ascend NPU.

    Handles commands dispatched from EngineCoreSentinel via collective_rpc,
    including device restart and DP group re-initialization on retry, and
    MC2 or MegaMoe rank masking and expert redistribution on scale_down.
    """

    def __init__(self, worker: "Worker", device: torch.device):
        # PCP is not supported yet.
        if worker.parallel_config.prefill_context_parallel_size > 1:
            raise ValueError("[FT] fault tolerance on Ascend NPU does not support PCP yet.")
        global _sentinel
        self.device = device
        self.worker = worker
        # Set when a device-touching method fails; cleared by retry. While set,
        # wrapped methods fail fast instead of using the device.
        self.worker_faulted = False
        self.fault_info: str | None = None
        self._fault_lock = threading.Lock()
        # Set before mutating recovery state; only a fully successful recovery clears it.
        self._requires_restart = False
        if not vllm_version_is("0.35.0"):
            # NPU uses its own backend validation but inherits Core's scale-down cleanup.
            self._device_cleanup_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="FTDeviceCleanup")
        _sentinel = self

    def query_mask(self, ft_request: FaultToleranceRequest) -> dict:
        """Report the dead-rank mask (upstream convention: 0=live, 1=dead)."""
        return {"mask": get_ep_all2all_manager().query_active_mask().tolist()}

    def reset_device(self) -> None:
        """Stop and restart the NPU, then rebuild the process groups."""
        NPUPlatform.set_device(self.device)
        torch_npu.npu.stop_device(self.device.index)
        torch_npu.npu.restart_device(self.device.index)
        torch_npu.distributed.reinit_process_group(None, False)
        torch.npu.synchronize()

    def retry(self, ft_request: FaultToleranceRequest):
        """Coordinate device, worker and transfer recovery before leaving quarantine."""
        if self._requires_restart:
            raise RuntimeError("Previous recovery incomplete; engine restart required")
        self.worker_faulted = True
        logger.info(
            "[FT] Worker recovery received: request_id=%s instruction=%s rank=%s",
            ft_request.request_id,
            ft_request.instruction,
            self.worker.rank,
        )
        # Upstream scale_down also calls retry with its original instruction.
        is_retry = ft_request.instruction == "retry"
        if is_retry:
            preparation = self._agree_retry_and_release_transfers(ft_request)
            if isinstance(preparation, WorkerRecoveryResult):
                return preparation
            local_kv_uce, transfer_state, recover_graphs = preparation
        self._requires_restart = True
        self.reset_device()
        super().retry(ft_request)
        if use_cann_megamoe(self.worker.vllm_config):
            # Publish mask and buffer cleanup before graph replay on another stream.
            torch.npu.synchronize()
        logger.info("[FT] Recovery groups rebuilt: request_id=%s rank=%s", ft_request.request_id, self.worker.rank)
        if is_retry:
            self._restore_after_retry(ft_request.request_id, transfer_state, recover_graphs)
        self._requires_restart = False
        self.fault_info = None
        self.worker_faulted = False
        logger.info("[FT] Worker recovery complete: request_id=%s rank=%s", ft_request.request_id, self.worker.rank)
        if is_retry:
            return WorkerRecoveryResult(
                reset_prefix_cache=local_kv_uce,
                kv_transfer_recovered=bool(transfer_state[0]),
            )

    def _agree_retry_and_release_transfers(self, ft_request: FaultToleranceRequest):
        """Validate and classify, agree on recovery, then release transfers and agree on readiness.

        EngineCore separately votes on recovery completion and prefix reset.
        """
        params = ft_request.params
        round_id = params["recovery_round"]
        dp_rank, dp_size = int(params["dp_group_rank"]), int(params["dp_group_size"])
        parallel = self.worker.parallel_config
        timeout = timedelta(seconds=parallel.fault_tolerance_config.engine_recovery_timeout_sec)
        if not round_id or round_id != ft_request.request_id or not 0 <= dp_rank < dp_size or timeout <= timedelta(0):
            raise ValueError("Invalid HBM retry round, membership or timeout")
        client = torch.distributed.TCPStore(
            params["dp_master_ip"],
            params["recovery_store_port"],
            is_master=False,
            wait_for_workers=False,
            timeout=timeout,
        )
        store = torch.distributed.PrefixStore(f"ascend_hbm/{round_id}", client)
        local_size = parallel.world_size
        rank_key = f"{dp_rank}/{self.worker.rank % local_size}"
        members = [f"{dp}/{rank}" for dp in range(dp_size) for rank in range(local_size)]
        try:
            NPUPlatform.set_device(self.device)
            if torch_npu.npu.stop_device(self.device.index) != 0:
                raise RuntimeError("Failed to stop device tasks before UCE classification")
            local_kv_uce = classify_uce_after_stop(self.worker.model_runner.kv_caches, self.device)
            report = json.dumps((local_kv_uce, bool(params.get("abort"))))
        except HbmUceNonKvFault:
            report = "non_kv"
        except Exception as exc:
            store.compare_set("decision", "", f"Worker {rank_key}: {exc}")
            raise

        decision = _agree_fault_classification(store, rank_key, members, report, timeout)
        if rank_key == "0/0":
            logger.info(
                "[FT] HBM retry decision: request_id=%s classification=%s retry_allowed=%s",
                ft_request.request_id,
                decision.decode(),
                decision in (b"normal", b"kv"),
            )
        if decision == b"non_kv":
            return self._repair_non_kv_fault(store, dp_rank, local_size, rank_key, members, timeout)
        if decision not in (b"normal", b"kv"):
            raise RuntimeError(f"HBM retry classification failed: {decision.decode()}")
        recover_graphs = decision == b"kv" or get_ascend_device_type() != AscendDeviceType.A3
        if recover_graphs:
            validate_graph_recovery(self.worker, params.get("dead_dp_ranks", ()))
        transfer_state = self._prepare_retry_transfers(store, rank_key, members, timeout, decision == b"kv")
        return local_kv_uce, transfer_state, recover_graphs

    def _repair_non_kv_fault(self, store, dp_rank, local_size, rank_key, members, timeout):
        """Repair devices before exiting every worker of a non-KV-faulted DP."""
        self._requires_restart = True
        self.reset_device()
        # A worker exit shuts down its executor. Let every participant finish
        # device/group repair before any faulty DP can tear down its processes.
        store.set(f"repaired/{rank_key}", "1")
        store.wait([f"repaired/{member}" for member in members], timeout)
        reports = store.multi_get([f"{dp_rank}/{rank}" for rank in range(local_size)])
        if b"non_kv" in reports:
            logger.error("[FT] Non-KV UCE repaired; exiting DP%d worker %s", dp_rank, rank_key)
            raise SystemExit(1)
        self._requires_restart = False
        return WorkerRecoveryResult(
            reset_prefix_cache=any(json.loads(report)[0] for report in reports),
            kv_transfer_recovered=False,
            error="Peer DP has non-KV UCE; this worker remains quarantined",
        )

    def _prepare_retry_transfers(self, store, rank_key, members, timeout, require_supported=True):
        """Release transfers on every retry participant before any rank restarts."""
        ready_store = torch.distributed.PrefixStore("transfers/", store)
        try:
            transfer_state = self._release_kv_transfer_resources(
                timeout.total_seconds(), require_supported=require_supported
            )
        except Exception as exc:
            ready_store.compare_set("decision", "", f"Worker {rank_key}: {exc}")
            raise
        decision = _agree_recovery_ready(ready_store, rank_key, members, timeout)
        if decision != b"ready":
            raise RuntimeError(f"KV transfer teardown failed: {decision.decode()}")
        return transfer_state

    def _release_kv_transfer_resources(self, timeout: float, require_supported: bool = True):
        connectors = mooncake_recovery.get_connector_workers(self.worker.model_runner, require_supported)
        self._requires_restart = True
        regions = mooncake_recovery.release_kv_transfer_resources(connectors, timeout)
        return connectors, regions

    def _restore_after_retry(self, request_id: str, transfer_state, recover_graphs: bool) -> None:
        """Restore transfers before MC2/ACL graph recovery can issue dummy forwards."""
        mooncake_recovery.restore_kv_transfer_resources(self.worker.model_runner, *transfer_state)
        if recover_graphs:
            recover_acl_graphs(self.worker, request_id)

    def _clean_worker_state(self):
        """Reset device metadata and delegate remaining worker cleanup to the existing FT implementation."""
        metadata = getattr(self.worker.model_runner.model_state, "device_metadata", None)
        if metadata is not None:
            metadata.reset_after_recovery()
        super()._clean_worker_state()

    def init_num_local_experts(self) -> None:
        """Record how many per-expert weight tensors this rank hosts after model load."""
        if self.worker.model_runner.eplb_state is None:
            return
        get_ep_all2all_manager().set_num_local_physical_experts(_num_local_experts(self._eplb_model_state()))
        # The MC2 token capacity is known only after model load, so check it
        # now and warn if scale_down would be rejected at recovery time.
        self._check_comm_method_supports_scale_down(raise_on_error=False)

    def scale_down(self, ft_request: FaultToleranceRequest):
        """Remove dead DP ranks and recover.

        Runs the upstream scale-down flow with Ascend preconditions and a
        dummy-batch runnability check on top.
        """
        self._validate_scale_down_preconditions()
        super().scale_down(ft_request)

        # Verify the redistributed model is runnable before reporting healthy.
        parallel_config = self.worker.parallel_config
        timeout = timedelta(seconds=self.worker.parallel_config.fault_tolerance_config.engine_recovery_timeout_sec)
        # cpu_all_reduce_ uses the cached GroupCoordinator.cpu_timeout instead
        # of the gloo backend timeout, so update both.
        if parallel_config.data_parallel_size > 1:
            dp_group = get_dp_group()
            set_gloo_backend_timeout(dp_group.cpu_group, timeout)
            dp_group.cpu_timeout = timeout
        if parallel_config.tensor_parallel_size > 1:
            tp_group = get_tp_group()
            set_gloo_backend_timeout(tp_group.cpu_group, timeout)
            tp_group.cpu_timeout = timeout
        self.worker.execute_dummy_batch()
        self.activate_cpu_group_timeouts(ft_request)
        torch.npu.synchronize()

    def _validate_scale_down_preconditions(self) -> None:
        """Validate scale-down support before the worker starts recovery."""
        if is_950():
            # TODO: Enable A5 scale-down once CANN supports rank masks and the shared MegaMoE buffer owner is bound.
            raise ValueError("[FT] Fault-tolerant scale-down is not supported on Ascend 950 (A5).")

        config = self.worker.vllm_config
        model_runner = self.worker.model_runner
        eplb_config = self.worker.parallel_config.eplb_config
        if model_runner.eplb_state is None or eplb_config.num_redundant_experts <= 0:
            raise ValueError(
                "[FT] scale_down requires EPLB with num_redundant_experts > 0 to re-host the dead rank's experts."
            )

        self._check_comm_method_supports_scale_down(raise_on_error=True)

        use_megamoe = use_cann_megamoe(config)
        if use_megamoe:
            if not get_ep_all2all_manager().has_mega_moe_buffer:
                raise ValueError("[FT] MegaMoe fault-tolerance buffer was not initialized during warmup.")
        else:
            ascend_config = get_ascend_config()
            # Fused MC2 can change the loaded weight layout even when the selector falls back to MC2.
            if ascend_config.enable_fused_mc2:
                raise ValueError(
                    "[FT] scale_down with MC2 requires enable_fused_mc2=0. "
                    "Expert reload does not support the fused MC2 weight layout in this fallback."
                )
            if ascend_config.get_mc2_comm_alg() == "hierarchy":
                raise ValueError("[FT] scale_down with MC2 does not support hierarchy communication.")
            if not hasattr(torch_npu, "npu_moe_distribute_dispatch_v2"):
                raise ValueError(
                    "[FT] scale_down with MC2 requires npu_moe_distribute_dispatch_v2 (aclnn V3+). "
                    "Please upgrade the CANN/torch_npu version."
                )

        drafter_info = self._get_drafter_reload_info()
        target_state = self._eplb_model_state()
        target_model = target_state.model
        validate_expert_reload_methods(target_model.moe_layers)
        if drafter_info is not None:
            draft_state, _, _ = drafter_info
            if not use_megamoe:
                # MC2 shares elastic_info across models, so both need the same expert slots per EP rank.
                draft_num_physical_experts = draft_state.physical_to_logical_map.shape[1]
                target_num_physical_experts = target_state.physical_to_logical_map.shape[1]
                if draft_num_physical_experts != target_num_physical_experts:
                    raise ValueError(
                        f"[FT] MC2 scale_down requires the drafter's physical expert count "
                        f"({draft_num_physical_experts}) to match the target's ({target_num_physical_experts})."
                    )
            validate_expert_reload_methods(draft_state.model.moe_layers)
        validate_expert_checkpoint_layout(
            target_model,
            config.model_config,
            config.load_config,
        )
        if drafter_info is not None:
            draft_state, draft_model_config, draft_load_config = drafter_info
            validate_expert_checkpoint_layout(draft_state.model, draft_model_config, draft_load_config)

    def _max_reachable_num_tokens(self) -> int:
        """Largest batch in tokens: max_num_batched_tokens or the largest graph capture size."""
        capture_sizes = self.worker.vllm_config.compilation_config.cudagraph_capture_sizes or [0]
        return max(self.worker.vllm_config.scheduler_config.max_num_batched_tokens, max(capture_sizes))

    def _check_comm_method_supports_scale_down(self, *, raise_on_error: bool) -> None:
        """Check that every reachable batch uses a MoE communication method that scale-down supports.

        Dead ranks stay in the device EP group. MC2 skips them through
        ``elastic_info`` and MegaMoe uses its symmetric buffer's rank mask.
        """
        capacity = get_mc2_tokens_capacity()
        if capacity is None:
            message = "[FT] scale_down requires the MC2 token capacity to be initialized."
        else:
            max_tokens = self._max_reachable_num_tokens()
            comm_type = select_moe_comm_method(max_tokens, self.worker.vllm_config)
            expected_comm_type = MoECommType.FUSED_MC2 if use_cann_megamoe(self.worker.vllm_config) else MoECommType.MC2
            if comm_type is expected_comm_type:
                return
            if comm_type is MoECommType.FUSED_MC2:
                message = (
                    "[FT] scale_down does not support fused MC2 without MegaMoe: "
                    "dispatch_ffn_combine does not accept elastic_info. "
                    "Set enable_fused_mc2=0 for MC2 or enable_fused_mc2=2 with a compatible cann_ops_transformer build."
                )
            else:
                message = (
                    f"[FT] scale_down requires MC2 or MegaMoe for every reachable batch, but a "
                    f"{max_tokens}-token batch selects {comm_type} (MC2 capacity: {capacity}); "
                    f"lower --max-num-batched-tokens."
                )
        if raise_on_error:
            raise ValueError(message)
        logger.warning("[FT] scale_down will be rejected at recovery time: %s", message)

    def _redistribute_experts(self, dead_ep_ranks: set[int]) -> None:
        """Redistribute the dead ranks' experts onto the surviving ranks' per-expert tensors.

        Runs the upstream redistribution steps, then reloads the dead-rank
        experts' weights through the Ascend reloader and renumbers the routing
        tables the kernels read so dead ranks are skipped. Each EPLB-registered
        model (main model and drafter) is redistributed against its own
        placement and reloaded from its own checkpoint.
        """
        vllm_config = self.worker.vllm_config

        eplb_model_state = self._eplb_model_state()
        models: list[tuple[torch.nn.Module, EplbModelState, ModelConfig, LoadConfig]] = [
            (eplb_model_state.model, eplb_model_state, vllm_config.model_config, vllm_config.load_config)
        ]
        drafter_info = self._get_drafter_reload_info()
        if drafter_info is not None:
            drafter_state, draft_model_config, draft_load_config = drafter_info
            models.append((drafter_state.model, drafter_state, draft_model_config, draft_load_config))

        for model, model_state, model_config, load_config in models:
            self._redistribute_model(model, model_state, model_config, load_config, dead_ep_ranks)

    def _redistribute_model(
        self,
        model: torch.nn.Module,
        model_state: EplbModelState,
        model_config: ModelConfig,
        load_config: LoadConfig,
        dead_ep_ranks: set[int],
    ) -> None:
        """Redistribute one model and reload through its own checkpoint config."""
        physical_to_logical = model_state.physical_to_logical_map
        num_logical = model_state.logical_replica_count.shape[1]
        num_local_experts = _num_local_experts(model_state)

        mark_dead_expert_slots_inplace(physical_to_logical, dead_ep_ranks, num_local_experts)
        dead_rank_experts = redistribute_expert_placement(physical_to_logical, num_logical, num_local_experts)
        logger.info(
            "[FT] %s expert redistribution: moe_layers=%d, num_logical=%d, dead_rank_experts=%d",
            type(model).__name__,
            physical_to_logical.shape[0],
            num_logical,
            len(dead_rank_experts),
        )
        new_map = physical_to_logical.cpu()
        model_state._commit_eplb_maps(new_map)
        # The model's expert map is indexed by physical expert id and no id
        # changes here; the logical-id map must not overwrite it.
        if dead_rank_experts:
            reload_experts_from_disk(model, model_state.model.moe_layers, model_config, load_config, dead_rank_experts)
        refresh_model_routing_tables(model_state)
        manager = get_ep_all2all_manager()
        if not manager.has_mega_moe_buffer:
            densify_routing_tables(
                model_state.model.moe_layers,
                manager.orig_to_dense_rank_table(),
                num_local_experts,
            )

    def _get_drafter_reload_info(self) -> tuple[EplbModelState, ModelConfig, LoadConfig] | None:
        """Return the MoE drafter's EPLB state and checkpoint configs, or None if there is no MoE drafter.

        Raise ValueError if the drafter is missing EPLB registration or a draft model config.
        MC2 checks physical expert counts in _validate_scale_down_preconditions before recovery starts.
        """
        model_runner = self.worker.model_runner
        drafter = getattr(getattr(model_runner, "speculator", None), "model", None)
        draft_moe = get_mixture_of_experts_model(drafter)
        if draft_moe is None and not getattr(drafter, "moe_layers", None):
            return None
        state = next((s for s in model_runner.eplb_state.model_states.values() if s.model is draft_moe), None)
        spec = self.worker.vllm_config.speculative_config
        if state is None:
            raise ValueError(
                "[FT] scale_down requires the MoE drafter to be registered with EPLB; "
                "otherwise its expert placement would keep pointing at dead ranks."
            )
        if spec is None or spec.draft_model_config is None:
            raise ValueError("[FT] scale_down requires draft_model_config for an EPLB-registered drafter.")
        return state, spec.draft_model_config, get_draft_load_config(self.worker.vllm_config)
