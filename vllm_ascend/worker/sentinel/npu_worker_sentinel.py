# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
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
)
from vllm_ascend.distributed.eplb.eplb_state import refresh_model_routing_tables
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.sentinel.eplb_redistribute import (
    densify_routing_tables,
    reload_experts_from_disk,
    validate_expert_checkpoint_layout,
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
_RETRY_CLASSIFICATION_POLL_SEC = 0.05
_RETRY_CLASSIFICATION_NON_KV = b"non_kv"


@dataclass(frozen=True)
class _RetryContext:
    round_id: str
    dp_size: int
    dp_rank: int
    local_size: int
    local_rank: int
    timeout: float
    prefix: str
    store: Any


def _num_local_experts(model_state: EplbModelState) -> int:
    """How many per-expert weight tensors each original EP rank hosts (dead ranks keep theirs)."""
    return model_state.physical_to_logical_map.shape[1] // get_ep_group().world_size


def fault_barrier_wrapper(func: Callable):
    """Barrier between device faults and the async step loop.

    On the first fault, quarantine the worker and propagate the original
    exception to EngineCore. Do not reset the device here: recovery starts
    only when EngineCore dispatches the FT command selected by Motor.
    While quarantined, wrapped methods raise without touching the device.
    """

    def wrapped(self, *args, **kwargs):
        sentinel = getattr(self, "worker_sentinel", _sentinel)
        if sentinel is None:
            return func(self, *args, **kwargs)
        if sentinel.worker_faulted:
            # Pending async outputs can own tensors allocated on other streams.
            # Dropping them on a faulted device may record an allocator event.
            sentinel._fault_keepalive.append((self, args, kwargs))
            raise RuntimeError("worker quarantined after device fault") from None
        # Retire completed outputs on the worker thread only after a later
        # forward succeeds. Never let the output thread destroy pinned buffers
        # while the worker is discovering a device fault. Outputs completed
        # during this forward stay owned until the next successful forward.
        completed = getattr(sentinel, "_completed_async_outputs", None)
        retire_count = (
            len(completed) if completed is not None and getattr(func, "__name__", None) == "execute_model" else 0
        )
        try:
            result = func(self, *args, **kwargs)
            if retire_count and not sentinel.worker_faulted:
                del completed[:retire_count]
            return result
        except SystemExit:
            raise
        except Exception as exc:
            # Keep traceback locals alive until device restart. Converting this
            # exception to a string in WorkerProc otherwise destroys tensors
            # while the allocator cannot safely record stream events.
            with sentinel._fault_lock:
                sentinel._fault_keepalive.append(exc)
                if sentinel.worker_faulted:
                    raise RuntimeError("worker quarantined after device fault") from None
                sentinel.worker_faulted = True
            logger.warning(
                "[FT] Quarantining %s after fault; awaiting FT command: %s",
                getattr(self, "rank", "worker"),
                exc,
                exc_info=True,
            )
            raise

    return wrapped


def retain_completed_async_output(output: object) -> None:
    """Transfer completed output ownership to the worker/recovery thread.

    Native get_output may succeed just as another thread observes UCE. Keep
    its pinned NumPy backing storage alive across that race without polling
    device events or retaining every output for the lifetime of the worker.
    """
    if _sentinel is not None:
        _sentinel._completed_async_outputs.append(output)


class WorkerSentinel(GPUWorkerSentinel):
    """Per-worker sentinel for fault tolerance on Ascend NPU.

    Handles commands dispatched from EngineCoreSentinel via collective_rpc,
    including device restart and DP group re-initialization on retry, and
    MC2 elastic_info masking + expert redistribution on scale_down.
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
        self._fault_lock = threading.Lock()
        self._unrecoverable_uce = None
        self._non_kv_repair_attempted = False
        self._hbm_recovery_pending = False
        self.retry_cache_plan = None
        self._fault_keepalive: list[object] = []
        self._completed_async_outputs: list[object] = []
        _sentinel = self

    def query_mask(self, ft_request: FaultToleranceRequest) -> dict:
        """Report the dead-rank mask (upstream convention: 0=live, 1=dead)."""
        return {"mask": get_ep_all2all_manager().query_active_mask().tolist()}

    def _stop_device(self) -> None:
        """Stop this worker device before querying and classifying UCE memory."""
        NPUPlatform.set_device(self.device)
        torch_npu.npu.stop_device(self.device.index)

    def _classify_uce(self) -> None:
        """Classify current UCE ranges, mark recoverable KV tensors safe, and retain unrecoverable faults."""
        if self._unrecoverable_uce is not None:
            raise self._unrecoverable_uce
        registry = getattr(self.worker.model_runner, "kv_cache_region_registry", None)
        if registry is not None:
            registry.hit_blocks.clear()
            registry.refresh_pointers()
        try:
            fault = classify_uce_after_stop(registry, self.device.index)
        except HbmUceUnrecoverableFault as fault:
            self._unrecoverable_uce = fault
            raise
        if isinstance(fault, HbmUceUnrecoverableFault):
            self._unrecoverable_uce = fault
            raise fault

    def _restart_device(self) -> None:
        """Restart the device, reinitialize its process groups, and wait for completion."""
        torch_npu.npu.restart_device(self.device.index)
        torch_npu.distributed.reinit_process_group(None, False)
        torch.npu.synchronize()

    def reset_device(self) -> None:
        # Keep the supplied scale-down path unchanged.
        self._stop_device()
        self._restart_device()

    @staticmethod
    def _wait_for_retry_decision(store, decision_key, ready_keys, deadline, timeout_reason) -> bytes:
        """Use one immutable decision even when readiness races a timeout."""
        while True:
            if store.check([decision_key]):
                return store.get(decision_key)
            if store.check(ready_keys):
                return store.compare_set(decision_key, "", "approved")
            if time.monotonic() >= deadline:
                return store.compare_set(decision_key, "", f"rejected: {timeout_reason}")
            time.sleep(_RETRY_CLASSIFICATION_POLL_SEC)

    def _build_retry_context(self, ft_request: FaultToleranceRequest) -> _RetryContext:
        """Validate retry membership and connect to the store for this recovery round."""
        params = ft_request.params
        round_id = params["recovery_round"]
        if not round_id or round_id != ft_request.request_id:
            raise ValueError("HBM retry requires the current recovery request_id")
        parallel = self.worker.parallel_config
        dp_size = int(params["dp_group_size"])
        dp_rank = int(params["dp_group_rank"])
        local_size = parallel.world_size
        local_rank = self.worker.rank % local_size
        if dp_size < 1 or not 0 <= dp_rank < dp_size:
            raise ValueError("Invalid HBM retry DP membership")
        timeout = float(parallel.fault_tolerance_config.engine_recovery_timeout_sec)
        if timeout <= 0:
            raise ValueError("HBM retry classification timeout must be positive")
        store = torch.distributed.TCPStore(
            params["dp_master_ip"],
            params["recovery_store_port"],
            is_master=False,
            wait_for_workers=False,
            timeout=timedelta(seconds=timeout),
        )
        prefix = f"ascend_hbm_retry_classification/{round_id}"
        return _RetryContext(
            round_id=round_id,
            dp_size=dp_size,
            dp_rank=dp_rank,
            local_size=local_size,
            local_rank=local_rank,
            timeout=timeout,
            prefix=prefix,
            store=store,
        )

    def _mooncake_decode_worker(self):
        # A fault in a dummy batch can leave the global connector disabled.
        # The runner still owns the registered connector on every TP rank.
        runner_connector = getattr(self.worker.model_runner, "kv_connector", None)
        # MRv2 may wrap the runner connector for Mamba copies or C8 scales.
        while hasattr(runner_connector, "_connector"):
            runner_connector = runner_connector._connector
        connector = getattr(runner_connector, "kv_connector", None)
        if connector is None:
            from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

            connector = get_kv_transfer_group() if has_kv_transfer_group() else None
        worker = getattr(connector, "connector_worker", None)
        if hasattr(worker, "prepare_hbm_retry") and worker.kv_recv_thread is not None:
            return worker
        return None

    def _classify_and_report_local_blocks(self, context: _RetryContext, abort: bool) -> None:
        """Classify UCE, mark recoverable KV tensors safe, and publish worker-local affected blocks to the store."""
        decision_key = f"{context.prefix}/decision"
        registry = getattr(self.worker.model_runner, "kv_cache_region_registry", None)
        try:
            if getattr(self, "_hbm_recovery_pending", False):
                raise RuntimeError("Previous HBM recovery failed; engine restart required")
            if getattr(self, "_non_kv_repair_attempted", False):
                raise RuntimeError("Non-KV UCE repair already attempted; engine restart required")
            connector_worker = self._mooncake_decode_worker()
            if connector_worker is not None:
                connector_worker.prepare_hbm_retry()
            self._stop_device()
            self._classify_uce()
            if registry is None or not registry.regions:
                raise RuntimeError("HBM retry requires registered KV cache regions")
            report = json.dumps((registry.num_blocks, sorted(registry.hit_blocks), abort))
        except HbmUceNonKvFault as exc:
            report = _RETRY_CLASSIFICATION_NON_KV
            logger.error("[FT] Non-KV UCE requires device repair and engine restart: %s", exc)
        except Exception as exc:
            reason = f"DP{context.dp_rank}/worker{context.local_rank}: {type(exc).__name__}: {exc}"
            context.store.compare_set(decision_key, "", f"rejected: {reason}")
            logger.error("[FT] HBM retry classification rejected: %s", reason)
            return
        context.store.set(f"{context.prefix}/ready/{context.dp_rank}/{context.local_rank}", report)

    def _wait_for_classification(self, context: _RetryContext, deadline: float) -> None:
        decision_key = f"{context.prefix}/decision"
        ready_keys = [
            f"{context.prefix}/ready/{dp}/{rank}" for dp in range(context.dp_size) for rank in range(context.local_size)
        ]
        decision = self._wait_for_retry_decision(
            context.store,
            decision_key,
            ready_keys,
            deadline,
            f"HBM retry classification timed out after {context.timeout}s: request_id={context.round_id}",
        )
        if decision != b"approved":
            raise RuntimeError(f"HBM retry classification failed: {decision.decode()}")
        reports = context.store.multi_get(ready_keys)
        if _RETRY_CLASSIFICATION_NON_KV in reports:
            # Every worker has stopped and classified before any rank enters
            # the collective device repair. Never repeat it on another retry.
            self._non_kv_repair_attempted = True
            logger.warning(
                "[FT] Non-KV UCE: repairing device before failing retry; request_id=%s rank=%s",
                context.round_id,
                self.worker.rank,
            )
            self._restart_device()
            raise HbmUceUnrecoverableFault(
                region="non_kv_cache",
                address=None,
                reason="device repair completed; engine restart required",
            )

        # Every worker validates the same immutable reports before entering device collectives.
        local_blocks = set()
        hbm_detected = False
        all_aborted = True
        for dp in range(context.dp_size):
            first = dp * context.local_size
            block_count = None
            for report in reports[first : first + context.local_size]:
                count, blocks, abort = json.loads(report)
                all_aborted &= abort
                if block_count is not None and count != block_count:
                    raise ValueError("KV allocations disagree on DP-local block count")
                if any(type(block) is not int or not 0 <= block < count for block in blocks):
                    raise RuntimeError("Invalid DP-local KV block ID")
                block_count = count
                hbm_detected |= bool(blocks)
                if dp == context.dp_rank:
                    local_blocks.update(blocks)
        if hbm_detected and not all_aborted:
            raise RuntimeError("HBM prefix recovery requires retry with abort=True on every worker")
        self.retry_cache_plan = {
            "request_id": context.round_id,
            "blocks": sorted(local_blocks),
            "hbm_detected": hbm_detected,
        }

    def _prepare_retry(self, ft_request: FaultToleranceRequest) -> None:
        context = self._build_retry_context(ft_request)
        self.worker_faulted = True
        self.retry_cache_plan = None
        self._classify_and_report_local_blocks(context, bool(ft_request.params.get("abort", False)))
        self._wait_for_classification(context, time.monotonic() + context.timeout)

    def retry(self, ft_request: FaultToleranceRequest):
        """Restore worker state and recapture graphs for HBM retry."""
        logger.info(
            "[FT] Worker recovery received: request_id=%s instruction=%s rank=%s",
            ft_request.request_id,
            ft_request.instruction,
            self.worker.rank,
        )
        if ft_request.instruction == "retry":
            self._prepare_retry(ft_request)
            self._hbm_recovery_pending = self.retry_cache_plan["hbm_detected"]
            self._restart_device()
            logger.info("[FT] Retry device restarted: request_id=%s rank=%s", ft_request.request_id, self.worker.rank)
        else:
            # scale_down must not resume a worker with partially rebuilt graphs.
            if getattr(self, "_hbm_recovery_pending", False):
                raise RuntimeError("Previous HBM recovery failed; engine restart required")
            self.reset_device()
        super().retry(ft_request)
        logger.info("[FT] Recovery groups rebuilt: request_id=%s rank=%s", ft_request.request_id, self.worker.rank)
        if ft_request.instruction == "retry":
            self.worker.model_runner.kv_cache_region_registry.refresh_pointers()
            self._restore_kv_connector_after_retry()
            # The flag is agreed across DP/TP, unlike the local damaged blocks.
            # Every participant must recapture in the same collective order.
            if self._hbm_recovery_pending:
                recover_acl_graphs(self.worker, ft_request.request_id)
                self._hbm_recovery_pending = False
        self._release_fault_state()
        self.worker_faulted = False
        logger.info("[FT] Worker recovery complete: request_id=%s rank=%s", ft_request.request_id, self.worker.rank)

    def _restore_kv_connector_after_retry(self) -> None:
        worker = self._mooncake_decode_worker()
        if worker is not None:
            worker.finish_hbm_retry()
        # An interrupted dummy run can disable any V2 connector.
        runner_connector = getattr(self.worker.model_runner, "kv_connector", None)
        if hasattr(runner_connector, "set_disabled"):
            runner_connector.set_disabled(False)

    def _release_fault_state(self) -> None:
        """Only called after device recovery and worker state cleanup succeed."""
        for obj in self._fault_keepalive:
            if isinstance(obj, BaseException):
                traceback.clear_frames(obj.__traceback__)
        self._fault_keepalive.clear()
        if completed := getattr(self, "_completed_async_outputs", None):
            completed.clear()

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
        """Check the config and kernel preconditions scale_down requires."""
        model_runner = self.worker.model_runner
        eplb_config = self.worker.parallel_config.eplb_config
        if model_runner.eplb_state is None or eplb_config.num_redundant_experts <= 0:
            raise ValueError(
                "[FT] scale_down requires EPLB with num_redundant_experts > 0 to re-host the dead rank's experts."
            )
        self._get_drafter_reload_info()
        ascend_config = get_ascend_config()
        if ascend_config.enable_fused_mc2:
            raise ValueError(
                "[FT] scale_down is not supported with enable_fused_mc2: the "
                "fused dispatch_ffn_combine operators take no elastic_info."
            )
        if ascend_config.get_mc2_comm_alg() == "hierarchy":
            raise ValueError(
                "[FT] scale_down (elastic_info) is mutually exclusive with mc2 hierarchy comm (comm_alg='hierarchy')."
            )
        self._check_comm_method_supports_scale_down(raise_on_error=True)
        if not hasattr(torch_npu, "npu_moe_distribute_dispatch_v2"):
            raise ValueError(
                "[FT] scale_down requires npu_moe_distribute_dispatch_v2 "
                "(aclnn V3+); please upgrade the CANN/torch_npu version."
            )
        validate_expert_checkpoint_layout(
            self._eplb_model_state().model,
            self.worker.vllm_config.model_config,
            self.worker.vllm_config.load_config,
        )

    def _max_reachable_num_tokens(self) -> int:
        """Largest batch in tokens: max_num_batched_tokens or the largest graph capture size."""
        capture_sizes = self.worker.vllm_config.compilation_config.cudagraph_capture_sizes or [0]
        return max(self.worker.vllm_config.scheduler_config.max_num_batched_tokens, max(capture_sizes))

    def _check_comm_method_supports_scale_down(self, *, raise_on_error: bool) -> None:
        """Check that every reachable batch uses a MoE communication method that scale-down supports.

        Scale-down currently supports MC2 (MegaMoE is planned): the MC2
        dispatch/combine kernels take the ``elastic_info`` tensor (a per-EP-rank
        live/dead mask passed on every call) and skip dead ranks. Dead ranks
        stay in the device EP group, so AllToAll/AllGather would keep targeting
        the stopped rank.
        """
        capacity = get_mc2_tokens_capacity()
        if capacity is None:
            message = "[FT] scale_down requires the MC2 token capacity to be initialized."
        else:
            max_tokens = self._max_reachable_num_tokens()
            comm_type = select_moe_comm_method(max_tokens, self.worker.vllm_config)
            if comm_type is MoECommType.MC2:
                return
            # TODO: accept MegaMoE/fused MC2 once dispatch_ffn_combine takes elastic_info.
            message = (
                f"[FT] scale_down requires MC2 for every reachable batch, but a "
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
        densify_routing_tables(
            model_state.model.moe_layers,
            get_ep_all2all_manager().orig_to_dense_rank_table(),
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
