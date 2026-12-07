# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING, Any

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
from vllm_ascend.device.device_config import is_950
from vllm_ascend.distributed.eplb.eplb_state import refresh_model_routing_tables
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    MOONCAKE_RECEIVE_MAX_WORKERS,
    global_te,
)
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.sentinel.eplb_redistribute import (
    densify_routing_tables,
    reload_experts_from_disk,
    validate_expert_checkpoint_layout,
    validate_expert_reload_methods,
)
from vllm_ascend.worker.sentinel.graph_recovery import recover_acl_graphs
from vllm_ascend.worker.sentinel.uce_fault import (
    HbmUceNonKvFault,
    HbmUceUnrecoverableFault,
    classify_uce_after_stop,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker


_sentinel: "WorkerSentinel | None" = None


def _agree_retry(
    store: torch.distributed.Store, rank_key: str, members: list[str], report: str, timeout: timedelta
) -> bytes:
    """Agree before restart so no rank rebuilds collectives while a peer rejects retry.

    All DP/TP participants also need the same graph-recapture decision.
    compare_set prevents late reports from reversing a timeout or rejection.
    """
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
    try:
        store.wait(["decision"], timeout)
    except torch.distributed.DistStoreError:
        return store.compare_set("decision", "", "HBM retry classification timed out")
    return store.get("decision")


def _num_local_experts(model_state: EplbModelState) -> int:
    """How many per-expert weight tensors each original EP rank hosts (dead ranks keep theirs)."""
    return model_state.physical_to_logical_map.shape[1] // get_ep_group().world_size


def _restore_receiver_transfers(worker, tracker_factory: Callable) -> None:
    """Restore shared Hybrid/V1 receive state using the connector's tracker type."""
    recv = worker.kv_recv_thread
    restore_mooncake_transfer_resources(
        worker,
        recv,
        lambda: ThreadPoolExecutor(
            max_workers=MOONCAKE_RECEIVE_MAX_WORKERS,
            initializer=torch.npu.set_device,
            initargs=(next(iter(recv.kv_caches.values()))[0].device,),
        ),
    )
    worker.xfer_handshake_metadata.te_rpc_port = worker.te_rpc_port
    if recv is not None:
        recv.task_tracker = tracker_factory()
        recv.request_task_counts.clear()
        recv.finished_request_markers.clear()
        with recv.proc_not_transfer_request_lock:
            recv.proc_not_transfer_request.clear()


def _restore_hybrid_transfers(self) -> None:
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import KVCacheTaskTracker

    _restore_receiver_transfers(self, KVCacheTaskTracker)


def _restore_v1_transfers(self) -> None:
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import KVCacheTaskTracker

    _restore_receiver_transfers(self, KVCacheTaskTracker)
    recv = self.kv_recv_thread
    if recv is not None:
        with recv.pending_reformat_lock:
            recv.pending_reformat.clear()
        recv.failed_recv_requests.clear()
        recv.invalid_block_ids.clear()


def _release_receiver_transfers(self, timeout: float) -> None:
    """Release Hybrid/V1 transport references after interrupted receives finish."""
    release_mooncake_transfer_resources(self, self.kv_recv_thread, timeout)


def _restore_pull_transfers(self) -> None:
    recv = self._recving_thread
    restore_mooncake_transfer_resources(
        self,
        recv,
        lambda: ThreadPoolExecutor(
            max_workers=self._get_transfer_max_workers(self.vllm_config),
            initializer=torch.npu.set_device,
            initargs=(recv.device,),
        ),
    )
    self.transfer_metadata = replace(self.transfer_metadata, te_rpc_port=self.te_rpc_port)
    self.xfer_handshake_metadata = self.transfer_metadata
    if recv is not None:
        recv.local_metadata = self.transfer_metadata
        recv.get_and_clear_finished_requests()
        recv.get_and_clear_invalid_block_ids()
        recv.remote_metadata.clear()
        recv.remote_tp_rank_groups.clear()
        recv.remote_layer_index_pairs.clear()


def _release_pull_transfers(self, timeout: float) -> None:
    """Drain ordinary Mooncake pull I/O on either P or D before reset."""
    release_mooncake_transfer_resources(self, self._recving_thread, timeout)


def _restore_pool_transfers(self) -> None:
    """Rebind pool buffers and threads to the rebuilt backend."""
    self.m_store.ensure_initialized()
    self.m_store.register_buffer(self._registered_buffers)
    self._start_kv_transfer_threads()


def _release_pool_transfers(self, timeout: float) -> None:
    """Stop pool I/O before releasing a store that may share the PD engine."""
    threads = [thread for thread in (self.kv_send_thread, self.kv_recv_thread) if thread is not None]
    for thread in threads:
        thread.stop()
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(timeout=max(0, deadline - time.monotonic()))
        if thread.is_alive():
            raise RuntimeError("KV pool transfers did not exit after device stop")
    self.m_store.close()
    self.kv_send_thread = self.kv_recv_thread = None
    self._transfer_threads_started = False
    self._previous_save_batch = None


def restore_mooncake_transfer_resources(worker: Any, receiver: Any, executor_factory: Callable) -> None:
    """Rebind a drained worker and publish its new transfer endpoint."""
    engine = global_te.transfer_engine
    if engine is None or worker.engine is not None:
        raise RuntimeError("Expected a rebuilt Mooncake engine and a released connector")
    worker.engine = engine
    worker.te_rpc_port = engine.get_rpc_port()
    if receiver is not None:
        receiver.engine = engine
        receiver.executor = executor_factory()


def release_mooncake_transfer_resources(worker: Any, receiver: Any, timeout: float) -> None:
    """Drain queue submissions and executor callbacks before dropping the shared engine."""
    if worker.engine is not global_te.transfer_engine:
        raise RuntimeError("Recovery requires the shared Mooncake transfer engine")
    if receiver is not None:
        deadline = time.monotonic() + timeout
        pending = receiver.request_queue
        with pending.all_tasks_done:
            if not pending.all_tasks_done.wait_for(lambda: pending.unfinished_tasks == 0, timeout=timeout):
                raise RuntimeError("Mooncake KV receives did not exit after device stop")
        # V2 queue completion only fences submission; its futures and callbacks
        # must finish too. A stalled native transfer must fail recovery on timeout.
        drain = threading.Thread(target=receiver.executor.shutdown, kwargs={"wait": True}, daemon=True)
        drain.start()
        drain.join(timeout=max(0, deadline - time.monotonic()))
        if drain.is_alive():
            raise RuntimeError("Mooncake KV transfer executor did not exit after device stop")
        receiver.engine = None
    worker.engine = None


def _transfer_recovery_handlers(worker, require_supported: bool = True):
    """Select recovery for supported workers without importing unused connectors."""
    module = type(worker).__module__
    if module.endswith(".mooncake_hybrid_connector"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import MooncakeConnectorWorker

        if type(worker) is MooncakeConnectorWorker:
            return _release_receiver_transfers, _restore_hybrid_transfers
    elif module.endswith(".mooncake_connector"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import MooncakeConnectorWorker

        if type(worker) is MooncakeConnectorWorker:
            return _release_receiver_transfers, _restore_v1_transfers
    elif module.endswith(".mooncake.pull_worker"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker

        if type(worker) is MooncakePullConnectorWorker:
            return _release_pull_transfers, _restore_pull_transfers
    elif any(cls.__module__.endswith(".ascend_store.pool_worker") for cls in type(worker).__mro__):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker

        if isinstance(worker, BaseKVPoolWorker):
            return _release_pool_transfers, _restore_pool_transfers
    if require_supported:
        raise RuntimeError(f"Transfer recovery is unsupported for {type(worker).__name__}")
    return None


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
        # Remains set on any recovery failure, including connector or graph failure.
        self._recovery_in_progress = False
        self._recovery_connectors = []
        self._recovery_regions = []
        self.prefix_reset_required = False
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

    def _recovery_connector_workers(self, require_supported: bool = True):
        # The runner retains its connector even if a failed dummy batch disabled it.
        runner_connector = getattr(self.worker.model_runner, "kv_connector", None)
        # MRv2 may wrap the runner connector for Mamba copies or C8 scales.
        while hasattr(runner_connector, "_connector"):
            runner_connector = runner_connector._connector
        connector = getattr(runner_connector, "kv_connector", None)
        if connector is None:
            from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

            connector = get_kv_transfer_group() if has_kv_transfer_group() else None
        workers = []
        for child in getattr(connector, "sub_connectors", (connector,)):
            worker = getattr(child, "connector_worker", None)
            if child is None:
                continue
            if _transfer_recovery_handlers(worker, require_supported=require_supported) is None:
                # Preserve ordinary retry for unsupported combinations; do not
                # rebuild an engine that an unhandled client may still own.
                return []
            workers.append(worker)
        # Pool clients must release their shared engine before the PD owner.
        return sorted(workers, key=lambda worker: not hasattr(worker, "m_store"))

    def clear_cancelled_transfer_requests(self):
        """Drop producer completions after an abort retry has drained old I/O."""
        for worker in self._recovery_connector_workers(require_supported=False):
            sender = getattr(worker, "kv_send_thread", None)
            if sender is None or not hasattr(sender, "task_tracker"):
                continue
            tracker = sender.task_tracker
            with sender.recovery_lock, tracker.done_task_lock:
                tracker.reqs_to_process.clear()
                tracker.finished_requests.clear()
                tracker.delayed_free_requests.clear()
                sender.port_send_num.clear()

    def retry(self, ft_request: FaultToleranceRequest):
        """Coordinate device, worker and transfer recovery before leaving quarantine."""
        if self._recovery_in_progress:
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
        hbm_detected = False
        if is_retry:
            hbm_detected = self._prepare_retry(ft_request)
        self._recovery_in_progress = True
        self.reset_device()
        super().retry(ft_request)
        if use_cann_megamoe(self.worker.vllm_config):
            # Publish mask and buffer cleanup before graph replay on another stream.
            torch.npu.synchronize()
        logger.info("[FT] Recovery groups rebuilt: request_id=%s rank=%s", ft_request.request_id, self.worker.rank)
        if is_retry:
            self._restore_after_retry(ft_request.request_id, hbm_detected)
        self._complete_worker_recovery(ft_request.request_id)

    def _prepare_retry(self, ft_request: FaultToleranceRequest) -> bool:
        """Classify UCE and agree on recovery before restarting devices.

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
            # A rejected round must not lose an outstanding cache invalidation.
            self.prefix_reset_required = local_kv_uce or self.prefix_reset_required
            report = json.dumps((self.prefix_reset_required, bool(params.get("abort"))))
        except HbmUceNonKvFault:
            report = "non_kv"
        except Exception as exc:
            store.compare_set("decision", "", f"Worker {rank_key}: {exc}")
            raise

        decision = _agree_retry(store, rank_key, members, report, timeout)
        if rank_key == "0/0":
            logger.info(
                "[FT] HBM retry decision: request_id=%s classification=%s retry_allowed=%s",
                ft_request.request_id,
                decision.decode(),
                decision in (b"normal", b"kv"),
            )
        if decision == b"non_kv":
            self._recovery_in_progress = True
            self.reset_device()
            # Keep the faulty rank quarantined; healthy survivors may scale down.
            self._recovery_in_progress = report == "non_kv"
            raise HbmUceUnrecoverableFault("Non-KV UCE repair completed; engine restart required")
        if decision not in (b"normal", b"kv"):
            raise RuntimeError(f"HBM retry classification failed: {decision.decode()}")
        self._prepare_retry_transfers(store, dp_rank, local_size, rank_key, members, timeout, decision == b"kv")
        return decision == b"kv"

    def _prepare_retry_transfers(
        self, store, dp_rank, local_size, rank_key, members, timeout, require_supported=True
    ) -> None:
        """Release transfers on every retry participant before any rank restarts."""
        reports = store.multi_get([f"{dp_rank}/{rank}" for rank in range(local_size)])
        self.prefix_reset_required = any(json.loads(report)[0] for report in reports)
        ready_store = torch.distributed.PrefixStore("transfers/", store)
        try:
            self._release_kv_transfer_resources(timeout.total_seconds(), require_supported=require_supported)
        except Exception as exc:
            ready_store.compare_set("decision", "", f"Worker {rank_key}: {exc}")
            raise
        # Classification is complete, but a peer can still fail transport teardown.
        decision = _agree_retry(ready_store, rank_key, members, "[false,false]", timeout)
        if decision != b"normal":
            raise RuntimeError(f"KV transfer teardown failed: {decision.decode()}")

    def _release_kv_transfer_resources(self, timeout: float, require_supported: bool = True) -> None:
        """Release clients before their shared engine, retaining regions for registration."""
        self._recovery_connectors = self._recovery_connector_workers(require_supported=require_supported)
        self._recovery_in_progress = True
        for connector in self._recovery_connectors:
            release, _ = _transfer_recovery_handlers(connector)
            release(connector, timeout)
        self._recovery_regions = []
        if self._recovery_connectors and global_te.transfer_engine is not None:
            self._recovery_regions = global_te.release_engine_and_registrations()

    def _restore_kv_connector_after_retry(self) -> None:
        if self._recovery_regions:
            global_te.get_transfer_engine(*global_te.initialization_args)
            ptrs, lengths = zip(*self._recovery_regions)
            global_te.register_buffer(list(ptrs), list(lengths))
        for connector in reversed(self._recovery_connectors):
            _, restore = _transfer_recovery_handlers(connector)
            restore(connector)
        # An interrupted dummy run can disable any V2 connector.
        runner_connector = getattr(self.worker.model_runner, "kv_connector", None)
        if hasattr(runner_connector, "set_disabled"):
            runner_connector.set_disabled(False)

    def _restore_after_retry(self, request_id: str, hbm_detected: bool) -> None:
        """Restore transfers before HBM graph capture can issue dummy forwards."""
        self._restore_kv_connector_after_retry()
        # All participants use the agreed decision to preserve MC2 collective order.
        if hbm_detected:
            recover_acl_graphs(self.worker, request_id)

    def _complete_worker_recovery(self, request_id: str) -> None:
        """Clear temporary recovery state and leave quarantine after all stages succeed."""
        self._recovery_connectors = []
        self._recovery_regions = []
        self._recovery_in_progress = False
        self.fault_info = None
        self.worker_faulted = False
        # EngineCore still needs prefix_reset_required for its post-worker vote.
        logger.info("[FT] Worker recovery complete: request_id=%s rank=%s", request_id, self.worker.rank)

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

        if use_cann_megamoe(config):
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
        target_model = self._eplb_model_state().model
        validate_expert_reload_methods(target_model.moe_layers)
        if drafter_info is not None:
            draft_state, _, _ = drafter_info
            validate_expert_reload_methods(draft_state.model.moe_layers)
        validate_expert_checkpoint_layout(
            target_model,
            config.model_config,
            config.load_config,
        )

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
            draft_layer = drafter_state.model.moe_layers[0]
            draft_ep_size = getattr(draft_layer, "routed_experts", draft_layer).moe_config.ep_size
            target_ep_size = get_ep_group().world_size
            if draft_ep_size != target_ep_size:
                raise ValueError(
                    f"[FT] scale_down requires the drafter's EP size ({draft_ep_size}) to match the "
                    f"target's ({target_ep_size}); otherwise expert weights are reloaded into the "
                    f"wrong physical slots."
                )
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
        if vllm_version_is("0.34.0"):
            from vllm.distributed.eplb.eplb_state import _commit_eplb_maps

            _commit_eplb_maps(model_state, new_map)
        else:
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
        """Return the drafter's EPLB state and draft checkpoint config; reject an unregistered drafter."""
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
