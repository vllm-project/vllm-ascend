#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
# Adapted from vllm-project/vllm/vllm/worker/gpu_worker.py
#

import atexit
import copy
import gc
import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from datetime import timedelta
from types import NoneType
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import psutil
import torch
import torch.distributed
import torch_npu
from torch_npu.op_plugin.atb._atb_ops import _register_atb_extensions
from torch_npu.profiler import dynamic_profile as dp
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.config.profiler import validate_profile_prefix
from vllm.distributed import ensure_model_parallel_initialized, get_pcp_group, init_distributed_environment
from vllm.distributed.ec_transfer import (
    ensure_ec_transfer_initialized,
    get_ec_transfer,
    has_ec_transfer,
)
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorHandshakeMetadata
from vllm.distributed.parallel_state import Handle, get_pp_group, get_tp_group, get_world_group
from vllm.distributed.pp_transport import AsyncIntermediateTensors
from vllm.distributed.utils import all_reduce_int
from vllm.logger import logger
from vllm.model_executor.model_loader import get_model_loader
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.gc_utils import freeze_gc_heap
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import MemorySnapshot, format_gib, memory_profiling
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.utils.watch_dog import get_watch_dog
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_planning import unify_hybrid_kv_cache_specs
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheSpec,
)
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu_worker import Worker as GPUWorker
from vllm.v1.worker.startup_plan import (
    maybe_apply_startup_plan,
    maybe_save_startup_plan,
)
from vllm.v1.worker.utils import request_memory
from vllm.v1.worker.worker_base import CompilationTimes
from vllm.v1.worker.workspace import init_workspace_manager  # noqa: F401  (re-exported for _310p)

import vllm_ascend.device_allocator.sleep_mode_backend  # noqa: F401  (registers camem)
import vllm_ascend.envs as envs_ascend
from vllm_ascend.ascend_config import KVPPConfig, get_ascend_config, init_ascend_config
from vllm_ascend.attention.mxfp_v_scale import refresh_mxfp_v_scales, restore_mxfp_v_scales
from vllm_ascend.batch_invariant import init_batch_invariance
from vllm_ascend.compilation.static_kernel import initialize_static_kernel_runtime, release_static_kernels
from vllm_ascend.core import kv_cache_dtype_handlers  # noqa: F401
from vllm_ascend.core.kv_cache_placement import (
    KVPPPhysicalCachePlan,
    apply_kvpp_kv_cache_plan,
    create_kvpp_cache_allocation_plan,
    register_kvpp_draft_layers,
)
from vllm_ascend.cpu_binding import bind_cpus
from vllm_ascend.device.device_config import is_950
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.device_allocator.camem import CaMemAllocator
from vllm_ascend.device_allocator.sleep_mem_optimized import SleepWakeupManager
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbState
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import uses_sfa_dspark_kv_transfer
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import DEVICE_BUFFER_ALIGNMENT
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_layerwise_ascend_store_config,
    get_layerwise_gva_config,
    plan_layerwise_cache_reuse,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    apply_layerwise_kv_cache_plan,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    plan_sparse_kv_offload_memory,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te
from vllm_ascend.distributed.parallel_state import init_ascend_model_parallel
from vllm_ascend.model_loader.preload.config import require_private_weights
from vllm_ascend.observability.runtime_guard.hooks import runtime_guard_idle_step
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.patch.worker.patch_async_output import AscendAsyncOutput
from vllm_ascend.platform import NPUPlatform, _force_fx_aot_cache
from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper
from vllm_ascend.utils import (
    check_ascend_device_type,
    enable_custom_op,
    enable_sp,
    register_ascend_customop,
    register_ascend_fla_customop,
    register_device_print,
    set_potential_max_tokens,
    setup_ascend_local_comm_res,
    shared_expert_tp_enable,
    speculator_uses_target_hidden_states,
)
from vllm_ascend.worker.sentinel.npu_worker_sentinel import WorkerSentinel, fault_barrier_wrapper

if TYPE_CHECKING:
    from vllm.model_executor.model_loader.tensorizer import TensorizerConfig


_STATIC_KERNEL_SHUTDOWN_TIMEOUT = timedelta(seconds=3)
_NPU_SMI_TIMEOUT_SECONDS = timedelta(seconds=10).total_seconds()


torch._dynamo.trace_rules.clear_lru_cache()  # noqa: E402
from torch._dynamo.variables import TorchInGraphFunctionVariable  # noqa: E402
from vllm.utils.torch_utils import set_random_seed  # noqa: E402

torch_non_c_binding_in_graph_functions_npu = dict.fromkeys(
    ["torch.npu.current_stream"],
    TorchInGraphFunctionVariable,
)  # noqa: E402
torch_non_c_binding_in_graph_functions_npu["torch.npu.stream"] = TorchInGraphFunctionVariable  # noqa: E402
torch._dynamo.trace_rules.torch_name_rule_map.append(torch_non_c_binding_in_graph_functions_npu)  # noqa: E402

# if true, allow tensor initialization and casting with internal format (e.g., NZ)
torch.npu.config.allow_internal_format = True


def _min_free_bytes_across_ranks(free_bytes: int) -> int:
    """Return the smallest warmup memory budget among the ranks running the batch.

    The V2 warmup builds synthetic batches and runs them through the model on every
    rank. Shapes must match across TP/PP/DP ranks because the forwards contain
    collectives, so the batch may only be scaled by a budget that all ranks agree
    on. A rank-local reading makes ``max_num_tokens`` rank-dependent (observed on
    A2: 147 vs 151 tokens -> 29 vs 30 warmup requests), which deadlocks the
    collectives inside the warmup and leaves the device idle until the sync
    watchdog fires (507034).

    The reduction must stay on the existing gloo CPU group: issuing the first
    collective on the default/NPU HCCL group at this point lazily allocates a
    multi-GiB HCCL buffer while the device is already nearly full, which OOMs
    engine startup.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return free_bytes
    world = get_world_group()
    if world.world_size <= 1:
        return free_bytes
    budget = torch.tensor([free_bytes], dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(budget, op=torch.distributed.ReduceOp.MIN, group=world.cpu_group)
    return int(budget.item())


def _release_warmup_requests(runner) -> None:
    """Return any synthetic slots left in the request pool by interrupted warmup."""
    states = getattr(runner, "req_states", None)
    registered = getattr(states, "req_id_to_index", None)
    if not isinstance(registered, dict):
        return
    prefixes = ("_warmup", "_context_warmup", "_v2_mixed_warmup")
    for req_id in list(registered):
        if req_id.startswith(prefixes):
            try:
                states.remove_request(req_id)
            except Exception:
                logger.warning("Failed to release V2 warmup request slot %s.", req_id, exc_info=True)


def _warmup_token_budget(free_bytes: int, headroom: int, max_num_tokens: int) -> int:
    """Scale the warmup token budget down when free memory is below ``headroom``."""
    if free_bytes >= headroom:
        return max_num_tokens
    scale = max(free_bytes, 0) / float(headroom)
    return max(1, int(max_num_tokens * scale))


class NPUWorker(GPUWorker):
    # A weights-only wake can leave bound KV views pointing at unmapped memory.
    _kv_cache_suspended = False
    # Exit-reporting state. ``__init__`` sets both on every real worker; the
    # class-level defaults also cover workers created without ``__init__`` so
    # ``shutdown()`` never trips over a missing attribute.
    # TODO(RonnieWang0223): this will be proposed upstream to vLLM; once that
    # PR is merged, remove these two class-level defaults (and their
    # ``__init__`` copies).
    _clean_shutdown = True
    _unclean_exit_reporter_armed = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
        # Additional parameters for compatibility with vllm
        **kwargs,
    ):
        """Initialize the worker for Ascend."""
        # Lifecycle state for the ``atexit`` abnormal-exit reporter. Initialize
        # it here so it is set even if construction fails later, and so readers
        # can find where it is defined without chasing ``getattr`` fallbacks.
        self._clean_shutdown = True
        self._unclean_exit_reporter_armed = False

        # Ray workers keep the environment they were started with, so the
        # driver-side reset does not reach them.
        _force_fx_aot_cache()

        if not envs_ascend.COMPILE_CUSTOM_KERNELS:
            logger.warning(
                "COMPILE_CUSTOM_KERNELS is set to False. "
                "In most scenarios, without custom kernels, vllm-ascend will not function correctly."
            )

        from vllm_ascend.utils import adapt_patch

        adapt_patch()

        # Register ops when worker init.
        from vllm_ascend import ops

        ops.register_dummy_fusion_op()
        if get_current_hardware_profile().supports(HardwareCapability.ATB_EXTENSIONS):
            _register_atb_extensions()
        register_ascend_customop(vllm_config)
        # init ascend config and soc version
        ascend_config = init_ascend_config(vllm_config)
        from vllm_ascend.logger import configure_ascend_file_logging

        configure_ascend_file_logging(ascend_config.ascend_log_config, ascend_config.ascend_log_path)
        check_ascend_device_type()

        # FusedMoE may read the decode capacity during model runner construction.
        # XLite can also build sharded token embeddings on encoder-only workers.
        if not vllm_config.is_mm_encoder_only or ascend_config.xlite_graph_config.enabled:
            set_potential_max_tokens(vllm_config)

        # Keep FT off around super(): GPUWorker builds a GPU sentinel that rejects
        # Ascend.
        ft_enabled = vllm_config.parallel_config.enable_fault_tolerance
        vllm_config.parallel_config.enable_fault_tolerance = False

        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        vllm_config.parallel_config.enable_fault_tolerance = ft_enabled

        # Ascend's worker still owns the HCCL pipeline sends and their handles.
        self._pp_send_work: list[Handle] = []

        if self.cache_config.cache_dtype == "auto":
            self.cache_dtype = self.model_config.dtype
        else:
            self.cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[self.cache_config.cache_dtype]

        self.npugraph_memory_bytes = 0
        # Set once the RL extra cleanup has torn down HCCL groups and ACL graphs,
        # cleared when the KV cache wakes and the graphs are recaptured.
        self._extra_cleanup_pending = False
        self.sleep_wakeup_manager = SleepWakeupManager(vllm_config, self, lambda: getattr(self, "model_runner", None))

        # FixMe: this is a patch to fix the issue cause by https://github.com/vllm-project/vllm/commit/de94289a98d7ec52a5ef02719e01a1db8b505170
        from vllm.model_executor.layers.linear import WEIGHT_LOADER_V2_SUPPORTED

        if "UnquantizedLinearMethod" in WEIGHT_LOADER_V2_SUPPORTED:
            WEIGHT_LOADER_V2_SUPPORTED.remove("UnquantizedLinearMethod")

        self.worker_sentinel: WorkerSentinel | None = None

        self._static_kernel_runtime_initialized = False
        self._kvpp_cache_allocation_plan: KVPPPhysicalCachePlan | None = None

        ascend_compilation_config = get_ascend_config().ascend_compilation_config
        if ascend_compilation_config.enable_npugraph_ex and ascend_compilation_config.enable_static_kernel:
            # Prevent duplicate triggers, execute the exit logic only once
            shutdown_request = False

            def signal_handler(signum, frame):
                nonlocal shutdown_request
                if not shutdown_request:
                    shutdown_request = True
                    self.uninstall_static_kernel()
                    raise SystemExit()

            # Either SIGTERM or SIGINT will terminate the worker
            import signal

            signal.signal(signal.SIGTERM, signal_handler)
            signal.signal(signal.SIGINT, signal_handler)

    def _validate_triton(self) -> None:
        """Ascend workers (e.g. 310P) can run Model Runner V2 without Triton."""

    def checkpoint_prepare(self) -> None:
        raise NotImplementedError("GPUWorker.checkpoint_prepare is not validated on Ascend.")

    def checkpoint_restore(self, kv_engine_id: str | None = None) -> None:
        raise NotImplementedError("GPUWorker.checkpoint_restore is not validated on Ascend.")

    def _compile_or_warm_up_model(self) -> CompilationTimes:
        raise NotImplementedError("GPUWorker._compile_or_warm_up_model is not validated on Ascend.")

    def _maybe_activate_jit_monitor(self) -> None:
        raise NotImplementedError("GPUWorker._maybe_activate_jit_monitor is not validated on Ascend.")

    def _get_cudagraph_capture_context(self) -> AbstractContextManager[None]:
        raise NotImplementedError("GPUWorker._get_cudagraph_capture_context is not validated on Ascend.")

    def annotate_profile(self, scheduler_output):
        raise NotImplementedError("GPUWorker.annotate_profile is not validated on Ascend.")

    def save_sharded_state(
        self,
        path: str,
        pattern: str | None = None,
        max_size: int | None = None,
    ) -> None:
        raise NotImplementedError("GPUWorker.save_sharded_state is not validated on Ascend.")

    def save_tensorized_model(self, tensorizer_config: "TensorizerConfig") -> None:
        raise NotImplementedError("GPUWorker.save_tensorized_model is not validated on Ascend.")

    def elastic_ep_execute(self, execute_method: str, *args, **kwargs):
        raise NotImplementedError("GPUWorker.elastic_ep_execute is not validated on Ascend.")

    def uninstall_static_kernel(self):
        import fcntl
        import os
        import subprocess

        ascend_home_path = os.environ["ASCEND_HOME_PATH"]
        static_kernel_dir_path = os.path.join(ascend_home_path, "opp/static_kernel")
        uninstall_script_path = os.path.join(static_kernel_dir_path, "ai_core/uninstall.sh")
        lock_file_path = os.path.join(static_kernel_dir_path, "uninstall.lock")

        if not os.path.exists(uninstall_script_path):
            return
        with open(lock_file_path, "w") as lock_fd:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                subprocess.Popen(
                    ["bash", uninstall_script_path],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except (BlockingIOError, OSError):
                return
            finally:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    if os.path.exists(lock_file_path):
                        os.remove(lock_file_path)
                except Exception:
                    return

    def set_metrics_level(self, level: str) -> str:
        """Set this worker process's MS metric level. Called by collective RPC."""
        from vllm_ascend.observability.ms_metrics.control import apply_process_metrics_level

        return apply_process_metrics_level(level)

    def sleep(self, level: int = 1) -> None:
        require_private_weights(self._loaded_model(), "sleep")
        rl_config = get_ascend_config().rl_config
        if rl_config.enabled and rl_config.sleep_mode_extra_cleanup:
            self.synchronize_device()
            self._extra_cleanup_pending = True
            self.sleep_wakeup_manager.sleep()

        super().sleep(level)
        self._kv_cache_suspended = True

    def disconnect_kv_transfer_peers(self) -> None:
        self._drain_store_send_queues()
        global_te.disconnect_all_peers()

    def _drain_store_send_queues(self) -> None:
        if not has_kv_transfer_group():
            return
        connector = get_kv_transfer_group()
        children = getattr(connector, "_connectors", None)
        targets = children if children is not None else (connector,)
        for target in targets:
            drain = getattr(target, "drain_queued_saves", None)
            if drain is not None:
                drain()

    def _forward_context_layers(self) -> Iterator[Any]:
        config = getattr(self.model_runner, "compilation_config", None)
        if config is not None:
            yield from config.static_forward_context.values()

    def wake_up(self, tags: list[str] | None = None) -> None:
        from vllm_ascend.worker.v2.model_runner import NPUModelRunner
        from vllm_ascend.worker.v2.utils import MXFPVScaleBlockZeroer

        # Weights stay resident across a KV-only release/wake, so FRACTAL_NZ
        # weights are unaffected and only weight-bearing wakes reject NZ.
        wake_weights = tags is None or "weights" in tags
        if wake_weights:
            self._check_nz_disabled()
        super().wake_up(tags)
        wake_kv = tags is None or "kv_cache" in tags
        clear_null_block = wake_kv and isinstance(self.model_runner, NPUModelRunner)
        if clear_null_block and not wake_weights:
            zeroer = self.model_runner.kv_block_zeroer
            if isinstance(zeroer, MXFPVScaleBlockZeroer):
                # A KV-only wake can leave weights unmapped. Clear block 0 before
                # restoring all scales from the CPU snapshot, without a live refill.
                zeroer.delegate.zero_block_ids([0])
                clear_null_block = False
        restore_mxfp_v_scales(self._forward_context_layers(), tags)
        if wake_kv:
            self._kv_cache_suspended = False
            if clear_null_block:
                self.model_runner._zero_null_block()

        # Restore only what a sleep tore down: a discard releases the KV pool
        # but leaves HCCL groups and ACL graphs valid.
        if self._extra_cleanup_pending:
            self.sleep_wakeup_manager.wakeup(tags)
            # A weights-only wake restores HCCL but leaves graph recapture to
            # the KV-cache wake, so the restore is complete only then.
            if wake_kv:
                self._extra_cleanup_pending = False
        self.synchronize_device()

    def discard(self, tags: tuple[str, ...]) -> None:
        if "weights" in tags:
            # Fail before unregistering buffers or releasing memory if the
            # matching weights wake would reject FRACTAL_NZ.
            self._check_nz_disabled()
        if "kv_cache" in tags:
            self.synchronize_device()
        super().discard(tags)
        if "kv_cache" in tags:
            self._kv_cache_suspended = True

    def _check_nz_disabled(self) -> None:
        if get_ascend_config().weight_nz_mode:
            raise ValueError(
                "FRACTAL_NZ mode is enabled. This may cause model parameter "
                "precision issues in the RL scenarios. Please set weight_nz_mode=0 "
                "via --additional-config, or enable additional_config.rl_config "
                "(enabled: true) which disables NZ automatically."
            )

    def _start_weight_update(self, is_draft: bool = False) -> None:
        require_private_weights(self._loaded_model(), "start_weight_update")
        self._check_nz_disabled()
        # TODO: remove this local preflight when the pinned vLLM includes
        # vllm-project/vllm#75256 (WeightReloadValidator in the weight-update
        # lifecycle). This vLLM does not call validate_weight_reload() from
        # start_reload()/_start_weight_update(), so the worker runs it here before
        # the engine starts the update.
        from vllm.model_executor.model_loader.reload.types import WeightReloadValidator

        model = self.get_draft_model() if is_draft else self.get_model()
        if model is not None:
            for module in model.modules():
                if isinstance(module, WeightReloadValidator):
                    module.validate_weight_reload()
        super()._start_weight_update(is_draft=is_draft)

    def finish_weight_update(self) -> None:
        super().finish_weight_update()
        self._refresh_after_weight_update()

    def update_weights(self, update_info: dict | list[dict]) -> None:
        require_private_weights(self._loaded_model(), "update_weights")
        super().update_weights(update_info)

    def shutdown(self) -> None:
        from vllm_ascend.hisparse.urma.prefetch import has_active_resources

        if has_active_resources():
            from vllm_ascend.hisparse.urma.prefetch import shutdown

            # Finish graph reads and descriptor work before KV transfer frees the pool.
            shutdown()
        model = getattr(getattr(self, "model_runner", None), "model", None)
        close_engram = getattr(model, "close_shared_engram", None)
        engram_error = None
        if callable(close_engram):
            try:
                close_engram()
            except Exception as exc:
                engram_error = exc
        state = getattr(getattr(self, "model_runner", None), "eplb_state", None)
        if isinstance(state, AscendEplbState):
            state.close()
        super().shutdown()
        # All runners must release their graphs before the static kernel barrier.
        if self._static_kernel_runtime_initialized:
            self._release_static_kernel_runtime()
        self._clean_shutdown = True
        self._disarm_unclean_exit_reporter()
        if engram_error is not None:
            raise engram_error

    def _release_static_kernel_runtime(self) -> None:
        world_group = get_world_group()
        try:
            # Bound the collective itself so group teardown can finish after the local wait times out.
            work = world_group.cpu_group.barrier(timeout=_STATIC_KERNEL_SHUTDOWN_TIMEOUT)
            work.wait(timeout=_STATIC_KERNEL_SHUTDOWN_TIMEOUT)
        except RuntimeError as exc:
            logger.warning(
                "Rank %d could not confirm graph release. Static kernel packages may remain under "
                "static_kernel_install/ in the worker's working directory. After all workers in this instance "
                "have exited, remove only its <timestamp>_<pid> subdirectory. Gloo reported: %s",
                world_group.rank,
                exc,
            )
            return

        release_static_kernels()
        self._static_kernel_runtime_initialized = False

    def _get_gpu_memory_utilization(self) -> float:
        utilization = self.cache_config.gpu_memory_utilization
        # vLLM #56492 defers the default until the KV allocation mode is known.
        if utilization is None:
            return self.cache_config.resolved_gpu_memory_utilization
        return utilization

    def _init_device(self):
        # vLLM v0.24.0 (PR #45026) removed automatic per-process device
        # isolation for DP workers. Mirror gpu_worker.py::init_device:
        # shift self.local_rank by dp_local_rank * tp_pp_world_size so
        # that each DP group binds to a distinct set of NPUs.
        parallel_config = self.parallel_config
        if self.parallel_config.enable_fault_tolerance:
            NPUPlatform.apply_fault_tolerance_comm_settings(parallel_config)
        if (
            parallel_config.distributed_executor_backend not in ("ray", "external_launcher")
            and parallel_config.data_parallel_backend != "ray"
            and parallel_config.nnodes_within_dp == 1
            # vllm-ascend: when the user pre-shards devices via
            # --device-ids (which becomes assigned_physical_gpu_ids),
            # each child process already binds to its own NPU(s); the
            # DP local_rank shift below would push local_rank past the
            # length of the per-rank device list and trip the assert
            # in this same method. Skip the shift in that case.
            and parallel_config.assigned_physical_gpu_ids is None
        ):
            dp_local_rank = parallel_config.data_parallel_rank_local
            if dp_local_rank is None:
                dp_local_rank = parallel_config.data_parallel_index
            tp_pp_world_size = parallel_config.pipeline_parallel_size * parallel_config.tensor_parallel_size
            self.local_rank += dp_local_rank * tp_pp_world_size

        # Publish the logical-to-physical mapping for topology queries.
        assigned_physical_gpu_ids = parallel_config.assigned_physical_gpu_ids
        if assigned_physical_gpu_ids is not None:
            from vllm.platforms.interface import set_assigned_physical_gpu_ids

            set_assigned_physical_gpu_ids(assigned_physical_gpu_ids)
            assert self.local_rank < len(assigned_physical_gpu_ids), (
                f"local_rank {self.local_rank} is out of bounds for "
                f"assigned_physical_gpu_ids {assigned_physical_gpu_ids}"
            )
            if parallel_config.distributed_executor_backend not in ("ray", "external_launcher"):
                assert parallel_config.local_world_size <= len(assigned_physical_gpu_ids), (
                    f"local_world_size ({parallel_config.local_world_size}) "
                    f"exceeds assigned_physical_gpu_ids count "
                    f"({len(assigned_physical_gpu_ids)})"
                )
        else:
            visible_device_count = torch.npu.device_count() if torch.npu.is_available() else 0
            assert self.local_rank < visible_device_count, (
                f"DP adjusted local rank {self.local_rank} is out of bounds for {visible_device_count} devices."
            )

        visible_device_index = current_platform.logical_device_id_to_visible_device_id(self.local_rank)
        device = torch.device(f"{current_platform.device_type}:{visible_device_index}")

        torch.npu.set_device(device)

        # TODO: remove once the Step-3.7-Flash performance regression caused by
        # the torch/torch_npu upgrade is fixed upstream. It only reproduces on
        # A5 (12% on 950PR, 20% on 950DT) because that recipe keeps the
        # non-expert linears in fp32; A2/A3 keep their default dispatch.
        # Never override an explicit user configuration: apply only when
        # neither cube_math_type nor allow_hf32 has been set.
        if is_950() and torch.npu.matmul.cube_math_type is None and not torch.npu.matmul.allow_hf32:
            # KEEP_DTYPE selects the cube implementation for fp32/ND matmul
            # while keeping fp32 inputs (no hf32 downcast).
            torch.npu.matmul.cube_math_type = torch.npu.CubeMathType.KEEP_DTYPE
            logger.info_once("A5: forcing fp32/ND matmul to the cube path (KEEP_DTYPE).")

        if self.parallel_config.enable_fault_tolerance:
            npu_op_timeout_seconds = get_ascend_config().npu_op_timeout_seconds
            torch.npu.current_stream()
            torch.npu.set_op_timeout_ms(npu_op_timeout_seconds * 1000)

        if enable_custom_op():
            register_device_print()

        # Import _inductor for graph mode execution with triton
        # This lazy import avoids torch_npu re-initialization in patch
        # Note that this should be imported after torch.npu.set_device
        # to avoid repeated set_device in extra processes
        from vllm.triton_utils import HAS_TRITON

        if HAS_TRITON:
            import torch_npu._inductor  # noqa: F401

        # Skip startup objects in GC scans during weight loading and memory profiling.
        freeze_gc_heap()
        torch.npu.empty_cache()

        if get_current_hardware_profile().supports(HardwareCapability.LOCAL_KV_COMM_RESOURCE):
            setup_ascend_local_comm_res(visible_device_index, self.vllm_config.kv_transfer_config)

        # Wait for externally held weights before taking the snapshot, like
        # upstream GPUWorker. Shared weights consume the utilization budget,
        # but must not be allocated or charged again by this worker.
        loader = get_model_loader(self.load_config)
        query_external_memory = getattr(loader, "get_external_weight_memory", None)
        charges = getattr(self, "_external_weight_charges", None)
        if self.load_config.load_format == "ipc_cache" and charges is None:
            # Platform validation already rejected ipc_cache on unsupported vLLM.
            from vllm.preload.utils import ExternalWeightCharges

            charges = ExternalWeightCharges()
        with charges.track() if charges is not None else nullcontext():
            external_weight_memory = query_external_memory(self.vllm_config) if query_external_memory is not None else 0
        self._external_weight_charges = charges
        self._preload_external_weight_memory = external_weight_memory
        self._preload_daemon_process = getattr(loader, "preload_daemon_process", None)
        self.init_snapshot = MemorySnapshot(device=device)
        if external_weight_memory:
            self.requested_memory = request_memory(self.init_snapshot, self.cache_config, external_weight_memory)
        else:
            self.requested_memory = request_memory(self.init_snapshot, self.cache_config)
        if self.cache_config.enable_extensible_kv_cache is True:
            self.init_free_memory = current_platform.free_device_memory(device)

        if (
            self.parallel_config.data_parallel_size > 1
            and self.parallel_config.data_parallel_size_local > 0
            and self.parallel_config.distributed_executor_backend not in ["ray", "external_launcher"]
            and self.vllm_config.parallel_config.data_parallel_backend != "ray"
            and self.vllm_config.parallel_config.nnodes_within_dp == 1
        ):
            visible_device_count = torch.npu.device_count() if torch.npu.is_available() else 0
            assert self.parallel_config.local_world_size <= visible_device_count, (
                f"local_world_size ({self.parallel_config.local_world_size}) must "
                f"be less than or equal to the number of visible devices "
                f"({visible_device_count})."
            )

        # Initialize the distributed environment.
        self._init_worker_distributed_environment()
        if self.parallel_config.enable_fault_tolerance:
            self.worker_sentinel = WorkerSentinel(worker=self, device=device)
        # Set random seed.
        set_random_seed(self.model_config.seed)
        # Initialize device properties used by triton kernels.
        init_device_properties_triton()
        self._record_preload_init_overhead(device)

        return device

    def init_device(self):
        # NOTE: KEEP device the member of `NPUWorker`, as it will be checked
        # in ray scenario. see https://github.com/vllm-project/vllm/pull/26845
        # for more details
        self.device = self._init_device()
        # Log the worker -> rank -> NPU binding and arm a best-effort
        # abnormal-exit reporter. When a worker process dies the executor only
        # logs the global rank (``Worker proc VllmWorker-<rank> died ...``);
        # pairing that with this binding lets an operator map the dead rank to
        # the physical NPU card that faulted.
        self._clean_shutdown = False
        logger.info("[vllm-ascend][worker-device] %s", self._describe_worker_device())
        if not self._unclean_exit_reporter_armed:
            self._unclean_exit_reporter_armed = True
            atexit.register(self._report_unclean_exit)
        compilation = get_ascend_config().ascend_compilation_config
        static_kernel_compilation = "disabled"
        if compilation.enable_static_kernel:
            static_kernel_compilation = (
                "enabled through model compilation" if compilation.enable_npugraph_ex else "enabled during graph warmup"
            )
        logger.info_once(
            "Static kernel compilation is %s. SuperKernel is %s.",
            static_kernel_compilation,
            "enabled" if compilation.enable_super_kernel else "disabled",
            scope="global",
        )
        # FLA import-time capability queries must run on the selected worker
        # device, and registration must finish before any model is constructed.
        # TODO: Drop this separate call when supported vLLM FLA or Triton Ascend
        # versions fix import-time NPU init and general registration is restored.
        register_ascend_fla_customop()

        self._init_workspace_and_model_runner()

    def _describe_worker_device(self) -> str:
        """Return the worker -> rank -> NPU binding as a single line.

        The executor reports a dead worker as ``Worker proc
        VllmWorker-<global_rank> died``. Emitting the full binding here lets an
        operator map that rank back to the physical NPU card, which is otherwise
        impossible to recover from the process-death message alone.
        """
        parts = [
            f"global_rank={self.rank}",
            f"local_rank={self.local_rank}",
            f"device={self.device}",
        ]
        try:
            physical_npu = current_platform.device_id_to_physical_device_id(self.local_rank)
        except Exception:
            physical_npu = None
        if physical_npu is not None:
            parts.append(f"physical_npu={physical_npu}")
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        if visible is not None:
            parts.append(f"ASCEND_RT_VISIBLE_DEVICES={visible}")
        return " ".join(parts)

    def _report_unclean_exit(self) -> None:
        """Emit the worker -> NPU binding when the process exits without shutdown().

        Best effort: fires for Python-level abnormal exits such as an unhandled
        exception during load or execution. Hard kills (SIGKILL) and native
        aborts that skip ``atexit`` are attributed via the startup
        ``[worker-device]`` line instead.

        When the operator opted into termination stack dumps via
        ``WatchdogConfig.dump_on_termination``, also ask the process-wide
        watchdog to dump every thread's stack. ``WatchdogConfig`` lives on the
        ``VllmConfig`` the base ``Worker`` stores as ``self.vllm_config``;
        ``handle_failure`` is a no-op when no threaded watchdog is running.
        """
        try:
            if self._clean_shutdown:
                return
            logger.warning(
                "[vllm-ascend][worker-device] abnormal exit without shutdown(): %s",
                self._describe_worker_device(),
            )
            reason = "abnormal exit without shutdown()"
            watchdog_config = getattr(self.vllm_config, "watchdog_config", None)
            if getattr(watchdog_config, "dump_on_termination", False):
                get_watch_dog().handle_failure(reason)
        except Exception:
            print(
                "[vllm-ascend][worker-device] failed to report unclean exit",
                file=sys.stderr,
            )

    def _disarm_unclean_exit_reporter(self) -> None:
        """Unregister the ``atexit`` reporter after a clean shutdown.

        ``atexit`` keeps a strong reference to the registered bound method,
        which would otherwise keep the whole ``NPUWorker`` (and its model) alive
        until interpreter exit, and make every worker created/shut down in the
        same process accumulate a stale reporter.
        """
        if not self._unclean_exit_reporter_armed:
            return
        atexit.unregister(self._report_unclean_exit)
        self._unclean_exit_reporter_armed = False

    def _make_model_runner(self):
        if self.vllm_config.is_mm_encoder_only:
            from vllm.v1.worker.mm_encoder_model_runner import MMEncoderModelRunner

            from vllm_ascend.worker.v2.utils import torch_cuda_wrapper

            with torch_cuda_wrapper():
                return MMEncoderModelRunner(self.vllm_config, self.device)
        from vllm_ascend.worker.v2.model_runner import NPUModelRunner

        model_runner = NPUModelRunner(self.vllm_config, self.device)
        compilation = get_ascend_config().ascend_compilation_config
        if compilation.enable_static_kernel and not compilation.enable_npugraph_ex:
            initialize_static_kernel_runtime(self.vllm_config, capture=True)
            self._static_kernel_runtime_initialized = True
        return model_runner

    def _apply_kv_offload_decode_memory_constraints(
        self,
        available_device_memory_bytes: int,
    ) -> int:
        GiB = lambda b: b / GiB_bytes
        sparse_kv_offload_config = get_ascend_config().sparse_kv_offload_config
        if not sparse_kv_offload_config.enabled:
            return int(available_device_memory_bytes)

        kv_cache_spec = getattr(self, "kv_cache_spec", None) or self.get_kv_cache_spec()
        dram_limit_bytes = int(sparse_kv_offload_config.dram_size_per_dp_GB * GiB_bytes)
        budget = plan_sparse_kv_offload_memory(
            kv_cache_spec=kv_cache_spec,
            vllm_config=self.vllm_config,
            available_device_memory_bytes=available_device_memory_bytes,
            dram_limit_bytes=dram_limit_bytes,
            keep_device_kv_cache=sparse_kv_offload_config.keep_device_kv_cache,
        )
        logger.info_once(
            "Sparse KV offload memory plan: npu_limit=%d blocks, "
            "dram_limit=%d blocks, workload_limit=%d blocks, "
            "final=%d blocks (%s limited), planner=%.2f GiB, "
            "host=%.2f GiB, device=%.2f GiB, alignment_reserve=%.2f GiB.",
            budget.npu_limit_blocks,
            budget.dram_limit_blocks,
            budget.workload_limit_blocks,
            budget.final_num_blocks,
            budget.limiting_factor,
            GiB(budget.final_planner_bytes),
            GiB(budget.planned_host_bytes),
            GiB(budget.planned_device_bytes),
            GiB(budget.host_alignment_reserve_bytes),
            scope="local",
        )
        return int(budget.final_planner_bytes)

    def _apply_kvpp_memory_budget(self, available_bytes: int) -> int:
        self.available_kv_cache_memory_bytes = available_bytes
        plan = self._kvpp_cache_allocation_plan
        if plan is None:
            return available_bytes
        physical_budget = available_bytes
        if self.vllm_config.kv_transfer_config is not None:
            physical_budget = max(0, physical_budget - KV_CACHE_BUFFER_ALIGNMENT)
        num_blocks = plan.get_num_blocks(physical_budget)
        return num_blocks * sum(spec.page_size_bytes for spec in plan.logical_cache_spec.values())

    @torch.inference_mode()
    def determine_available_memory(self) -> int:
        """Profiles the peak memory usage of the model to determine how much
        memory can be used for KV cache without OOMs.

        The engine will first conduct a profiling of the existing memory usage.
        Then, it calculates the free memory that can be used for KV cache in
        bytes.
        """
        GiB = lambda b: b / GiB_bytes

        maybe_apply_startup_plan(self)

        if self.vllm_config.attention_config.hisparse_config is not None:
            from vllm_ascend.hisparse.backend import prepare_hisparse_workspaces

            prepare_hisparse_workspaces(
                self.vllm_config.compilation_config.static_forward_context, vllm_config=self.vllm_config
            )

        randomize_inputs = self.randomize_dummy_inputs

        # Fast path: user has explicitly specified KV cache size via
        # --kv-cache-memory. Still run profile_run() to compile the model,
        # but skip the memory profiling calculation entirely.
        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            with set_current_vllm_config(self.vllm_config):
                self.model_runner.profile_run(randomize_inputs=randomize_inputs)
            logger.info(
                "Initial free memory %.2f GiB, reserved %.2f GiB for KV Cache "
                "as specified by kv_cache_memory_bytes, skipping memory profiling. "
                "This does not respect the gpu_memory_utilization config. "
                "Only use kv_cache_memory_bytes when you want manual control of "
                "KV cache memory size. If OOM'ed, check the difference of initial "
                "free memory between the current run and the previous run where "
                "kv_cache_memory_bytes is suggested and update it correspondingly.",
                GiB(self.init_snapshot.free_memory),
                GiB(kv_cache_memory_bytes),
            )
            kv_cache_memory_bytes = self._reserve_hisparse_alignment_budget(kv_cache_memory_bytes)
            return self._apply_kvpp_memory_budget(
                self._apply_kv_offload_decode_memory_constraints(kv_cache_memory_bytes)
            )

        # Execute a forward pass with dummy inputs to profile the memory usage
        # of the model.
        with (
            memory_profiling(
                self.init_snapshot,
                weights_memory=int(self.model_runner.model_memory_usage),
            ) as profile_result,
            set_current_vllm_config(self.vllm_config),
        ):
            self.model_runner.profile_run(randomize_inputs=randomize_inputs)

        preload_disk_fallback = getattr(self, "_preload_disk_fallback", False)
        # Upstream treats a fallen-back charge as free again when it updates
        # the budget; the sanity check below allows for that release as well.
        preload_release_allowance = 0
        if preload_disk_fallback:
            charges = getattr(self, "_external_weight_charges", None)
            if charges is not None:
                preload_release_allowance = charges.fallback_bytes

            # Non-torch memory is measured device-wide, so a producer that
            # exited during loading or profiling hides this worker's overhead.
            # Add the released charge back, and never count less than the
            # overhead already measured at device initialization.
            preload_released = self._preload_producer_released()
            if preload_released:
                # A confirmed exit can also free daemon runtime buffers. Allow
                # the observed non-torch drop only in the sanity check below.
                preload_release_allowance = max(preload_release_allowance, -profile_result.non_torch_increase)

            measured_non_torch = profile_result.non_torch_increase
            profile_result.non_torch_increase = max(
                measured_non_torch + preload_released,
                getattr(self, "_preload_init_overhead", 0),
            )
            # total_consumed is the device-wide drop in free memory, i.e. the
            # torch growth plus the measured non-torch growth. Apply the same
            # correction so the non-KV total no longer absorbs the producer
            # release or loses this worker's own overhead.
            correction = profile_result.non_torch_increase - measured_non_torch
            profile_result.total_consumed += correction
            profile_result.non_kv_cache_memory += correction

        # Save per-category memory for use in compile_or_warm_up_model() (step 5).
        self.peak_activation_memory = (
            max(0, profile_result.transient_peak_headroom)
            if self.cache_config.enable_extensible_kv_cache is True
            else profile_result.torch_peak_increase
        )
        self.non_torch_memory = profile_result.non_torch_increase

        free_gpu_memory = profile_result.after_profile.free_memory
        init_free_memory = self.init_snapshot.free_memory + preload_release_allowance
        assert init_free_memory > free_gpu_memory, (
            "Error in memory profiling. "
            f"Initial free memory {GiB(init_free_memory)} GiB, "
            f"current free memory {GiB(free_gpu_memory)} GiB. "
            "This happens when other processes sharing the same container "
            "release GPU memory while vLLM is profiling during initialization. "
            "To fix this, ensure consistent GPU memory allocation or "
            "isolate vLLM in its own container."
        )
        self._profiled_non_kv_memory = profile_result.non_kv_cache_memory
        self.available_kv_cache_memory_bytes = self.requested_memory - self._profiled_non_kv_memory
        if preload_disk_fallback:
            # A live daemon may still hold the weights. Profile activations
            # have been freed, so leave room for them on the next forward.
            physical_limit = free_gpu_memory - profile_result.transient_peak_headroom
            self.available_kv_cache_memory_bytes = min(self.available_kv_cache_memory_bytes, physical_limit)
        self.available_kv_cache_memory_bytes = self._reserve_hisparse_alignment_budget(
            self.available_kv_cache_memory_bytes,
        )

        logger.debug(profile_result)
        logger.info_once(
            "Available KV cache memory: %.2f GiB", GiB(self.available_kv_cache_memory_bytes), scope="local"
        )
        self.available_kv_cache_memory_bytes = self._apply_kv_offload_decode_memory_constraints(
            self.available_kv_cache_memory_bytes
        )
        return self._apply_kvpp_memory_budget(self.available_kv_cache_memory_bytes)

    def _reserve_hisparse_alignment_budget(self, available_memory: int) -> int:
        """Reserve slab alignment headroom when HiSparse uses AscendStore."""
        if self.vllm_config.attention_config.hisparse_config is not None:
            # The combined worker allocates one shared slab with alignment
            # headroom after Core plans the number of blocks.
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import (
                uses_hisparse_store_views,
            )

            if uses_hisparse_store_views(self.vllm_config.kv_transfer_config):
                return max(0, available_memory - (DEVICE_BUFFER_ALIGNMENT - 1))
        return available_memory

    def log_memory_stats(self) -> None:
        """Profiles the torch reserved memory, torch allocated memory in execute_model()."""
        if not logger.isEnabledFor(logging.DEBUG):
            return
        self.torch_reserved = torch.npu.memory_reserved()
        self.torch_allocated = torch.npu.memory_allocated()
        logger.debug(
            "torch reserved memory: %.2f GiB, torch allocated memory: %.2f GiB",
            self.torch_reserved / GiB_bytes,
            self.torch_allocated / GiB_bytes,
        )

    @fault_barrier_wrapper
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        self.log_memory_stats()
        # enable msMonitor to monitor the performance of vllm-ascend
        if get_ascend_config().msmonitor_use_daemon:
            dp.step()

        if self._pp_send_work:
            for handle in self._pp_send_work:
                handle.wait()
            self._pp_send_work = []

        intermediate_tensors = None
        forward_pass = scheduler_output.total_num_scheduled_tokens > 0
        if forward_pass and not get_pp_group().is_first_rank:
            if enable_sp(self.vllm_config):
                all_gather_group = None
            else:
                all_gather_group = get_tp_group()
            tensor_dict, comm_handles, comm_postprocess = get_pp_group().irecv_tensor_dict(
                all_gather_group=all_gather_group
            )
            assert tensor_dict is not None
            intermediate_tensors = AsyncIntermediateTensors(
                tensor_dict,
                comm_handles=comm_handles,
                comm_postprocess=comm_postprocess,
            )

        if (profiler := self.profiler) is not None:  # type: ignore[has-type]
            profiler.step()

        output = self.model_runner.execute_model(scheduler_output, intermediate_tensors)
        if self.model_runner.is_pooling_model and output is None:
            output = self.model_runner.pool()  # type: ignore
        if isinstance(output, (ModelRunnerOutput, AsyncModelRunnerOutput, NoneType)):
            return output

        assert isinstance(output, IntermediateTensors)
        parallel_config = self.vllm_config.parallel_config
        assert parallel_config.distributed_executor_backend != ("external_launcher") and not get_pp_group().is_last_rank
        if enable_sp(self.vllm_config):
            all_gather_group = None
        else:
            all_gather_group = get_tp_group()
        self._pp_send_work = get_pp_group().isend_tensor_dict(
            output.tensors,
            all_gather_group=all_gather_group,
        )

        if self.model_runner.is_pooling_model:
            return self.model_runner.pool()  # type: ignore

        # Model Runner V2 has no kv_connector_output to propagate from
        # non-last PP ranks.
        return None

    @torch.inference_mode()
    @fault_barrier_wrapper
    def sample_tokens(self, grammar_output: "GrammarOutput") -> ModelRunnerOutput | AsyncModelRunnerOutput:
        output = self.model_runner.sample_tokens(grammar_output)
        # Only the async (MRV2) path returns an AsyncOutput; re-class it so
        # get_output is guarded by the fault barrier.
        if self.parallel_config.enable_fault_tolerance and isinstance(output, AsyncOutput):
            output.__class__ = AscendAsyncOutput
        return output

    def load_model(self) -> None:
        if self.vllm_config.model_config.enable_sleep_mode:
            allocator = CaMemAllocator.get_instance()
            context = allocator.use_memory_pool(tag="weights")
        else:
            context = nullcontext()  # type: ignore

        # vLLM #57516 reclaims cached memory inside `load_model` via
        # `torch.accelerator.empty_cache()`. Inside the sleep-mode pluggable
        # memory pool `torch.npu.empty_cache()` trips "captures_underway.empty()",
        # so neutralize it while weights load on both supported lanes; the pool
        # is reclaimed by sleep()/wake_up().
        empty_cache_context: AbstractContextManager[Any]
        if self.vllm_config.model_config.enable_sleep_mode:
            empty_cache_context = patch("torch.npu.empty_cache", lambda: None)
        else:
            empty_cache_context = nullcontext()

        charges = getattr(self, "_external_weight_charges", None)
        with (
            empty_cache_context,
            set_current_vllm_config(self.vllm_config),
            charges.track() if charges is not None else nullcontext(),
        ):
            if self.vllm_config.model_config.enable_sleep_mode:
                # Runtime state must survive a weights-only reload.
                self.model_runner.load_model(
                    weights_allocation_context=context,
                    runtime_allocation_context=allocator.use_memory_pool(tag="runtime"),
                )
            else:
                with context:
                    self.model_runner.load_model()

        external_weight_memory = getattr(self, "_preload_external_weight_memory", 0)
        if external_weight_memory and charges is not None and charges.fallback_bytes:
            self._preload_disk_fallback = True
            # Keep init_snapshot as the profiling baseline, like upstream, so
            # this worker's own non-torch overhead stays counted. A producer
            # release is reconciled after profiling instead.
            self.requested_memory = self._resolve_requested_memory()

        if shared_expert_tp_enable():
            from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner

            if not any(
                isinstance(module, AscendMoERunner)
                and module.ascend_shared_experts is not None
                and module.ascend_shared_experts.finegrained_tp_group is not None
                for module in self.get_model().modules()
            ):
                raise ValueError("shared_expert_tensor_parallel_size > 1 requires a layer using shared-expert TP.")

        if has_ec_transfer():
            get_ec_transfer().start_worker_services()

        if self.worker_sentinel is not None:
            self.worker_sentinel.init_num_local_experts()

        if self.vllm_config.weight_transfer_config is not None:
            from vllm.distributed.weight_transfer.factory import (
                WeightTransferEngineFactory,
            )

            self.weight_transfer_engine = WeightTransferEngineFactory.create_engine(
                self.vllm_config.weight_transfer_config,
                self.vllm_config,
                self.device,
                self.model_runner.get_model(),
            )

    def _record_preload_init_overhead(self, device: torch.device) -> None:
        # A lower bound on this worker's own non-torch memory, such as HCCL
        # buffers. A producer release in this window can only lower it.
        self._preload_init_overhead = 0
        if self._preload_external_weight_memory:
            current = MemorySnapshot(device=device)
            self._preload_init_overhead = max(0, current.non_torch_memory - self.init_snapshot.non_torch_memory)

    def _preload_producer_released(self) -> int:
        """Charge freed by a preload daemon confirmed to have exited.

        Like upstream's budget update, the removed charge stands for the
        released memory. A live or unobservable producer releases nothing.
        """
        producer = getattr(self, "_preload_daemon_process", None)
        charges = getattr(self, "_external_weight_charges", None)
        if producer is None or charges is None:
            return 0
        try:
            if producer.is_running() and producer.status() != psutil.STATUS_ZOMBIE:
                return 0
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            return 0
        return charges.fallback_bytes

    def compile_or_warm_up_model(self) -> CompilationTimes:
        extensible = getattr(getattr(self, "cache_config", None), "enable_extensible_kv_cache", False) is True
        if extensible:
            torch.accelerator.reset_peak_memory_stats(self.device)
        # Note: need to adapt for graph mode.
        warmup_sizes = (self.vllm_config.compilation_config.compile_sizes or []).copy()
        if not self.model_config.enforce_eager:
            cg_capture_sizes: list[int] = []
            if self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
                cg_sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes
                cg_capture_sizes = [] if cg_sizes is None else cg_sizes
                warmup_sizes = [x for x in warmup_sizes if x not in cg_capture_sizes]

            compile_ranges = self.vllm_config.compilation_config.get_compile_ranges()
            # For each compile_range, if none of the batch sizes
            # in warmup_sizes or cudagraph_capture_sizes are in the range,
            # add the end of the range to ensure compilation/warmup.
            all_sizes = set(cg_capture_sizes)
            all_sizes.update([x for x in warmup_sizes if isinstance(x, int)])
            for compile_range in compile_ranges:
                if not any(x in compile_range for x in all_sizes):
                    warmup_sizes.append(compile_range.end)

        for size in sorted(warmup_sizes, reverse=True):
            logger.info("Compile and warming up model for size %d", size)
            self.model_runner._dummy_run(size)

        # Mirror upstream, which clears the adapters its dummy runs loaded before
        # warming up kernels. The Ascend punica wrapper caches `no_lora` from the
        # last update_metadata instead of deriving it per call, so dummy adapters
        # left behind make a later compute_logits apply LoRA slots that no longer
        # hold weights. Guarded because runners without LoRA support (and the
        # non-NPUModelRunner mocks in the unit tests) do not expose it.
        dummy_lora_config = getattr(self.model_runner, "lora_config", None)
        remove_dummy_loras = getattr(self.model_runner, "maybe_remove_all_loras", None)
        if dummy_lora_config is not None and remove_dummy_loras is not None:
            remove_dummy_loras(dummy_lora_config)

        from vllm_ascend.model_executor.warmup.kernel_warmup import kernel_warmup

        kernel_warmup(self)

        # MRv2 sampling/spec-decode Triton kernels (e.g. _categorical_sample_kernel)
        # are not AscendTritonJitKernel instances, so kernel_warmup prunes them and
        # they compile lazily on the first real request (measured: startup 0 ->
        # +8 compiles after one request). On 128K that pushes TTFT from 8.4s to
        # 17.9s and drops throughput from ~99 to ~86 tokens/s.
        # Reuse upstream dummy prefill/decode to trigger those compiles at startup.
        # Must run before capture_model(): warmup can grow the workspace.
        kernel_config = getattr(self.vllm_config, "kernel_config", None)
        if extensible or getattr(kernel_config, "enable_jit_warmup", True):
            from vllm.triton_utils import HAS_TRITON

            # Guard with HAS_TRITON: on platforms without Triton (such as
            # Ascend 310P) importing or running warmup_kernels crashes at
            # runtime, so the warmup must stay behind the capability gate.
            # An encoder-only worker builds the upstream MMEncoderModelRunner,
            # which has no supports_v2_triton_warmup(); default to not warming.
            supports_v2_triton_warmup = getattr(self.model_runner, "supports_v2_triton_warmup", None)
            can_warm_up = HAS_TRITON and supports_v2_triton_warmup is not None and supports_v2_triton_warmup()
            if extensible and not can_warm_up:
                raise ValueError("Extensible KV cache requires V2 sizing warmup support.")
            if can_warm_up:
                from contextlib import nullcontext

                from vllm.v1.worker.gpu.warmup import warmup_kernels

                logger.info("Warming up V2 prefill/decode Triton kernels.")
                # The dummy forwards below allocate real activation buffers, so
                # they transiently raise the memory watermark. The activation
                # peak used for the --kv-cache-memory suggestion is unaffected:
                # it was frozen during memory profiling (see
                # _determine_available_memory, which snapshots torch_peak_increase
                # before this method runs). A tight budget can nevertheless be
                # pushed over the edge by these buffers, which is another reason
                # to keep the warmup behind enable_jit_warmup.
                # Mirror upstream: hold the EPLB record gate and expert-offload
                # LRC observation closed around the dummy forward. Guarded
                # because a runner that never initialises them (or a
                # non-NPUModelRunner mock) must not raise AttributeError here,
                # before the warmup itself even starts.
                eplb = getattr(self.model_runner, "eplb", None)
                offload_manager = expert_offload.get_manager(getattr(self.model_runner, "model", None))
                # The dummy forwards allocate real activation buffers on top of
                # the already profiled weights and KV cache. On a tight device
                # (measured: A2 single card running MTP spec decode, 57.8 of
                # 61.0 GiB already allocated, a 5.98 GiB transient) that pushes
                # the allocator over the edge and the engine fails to start.
                # Scale the warmup batch to the memory actually free rather than
                # skipping it: every kernel still compiles, so the warmup keeps
                # covering the decode/spec-decode paths; only the largest batch
                # shape is not exercised under pressure.
                # The dummy forwards need their own transient on top of whatever is
                # still free, so the headroom must exceed that transient rather than
                # equal it: a free-memory reading just below the requirement has to
                # scale the batch down too.
                warmup_headroom = 16 << 30  # bytes; transient plus a margin
                # Use one budget for all ranks: the synthetic forwards below run
                # collectives, so a rank that scales differently would hang them.
                original_max_num_tokens = self.model_runner.max_num_tokens
                if not extensible:
                    free_bytes = _min_free_bytes_across_ranks(torch.npu.mem_get_info()[0])
                    scaled_max_num_tokens = _warmup_token_budget(free_bytes, warmup_headroom, original_max_num_tokens)
                    if scaled_max_num_tokens != original_max_num_tokens:
                        self.model_runner.max_num_tokens = scaled_max_num_tokens
                        logger.info(
                            "V2 warmup: %.1f GiB free, scaling the warmup batch to %d of %d tokens.",
                            free_bytes / (1 << 30),
                            self.model_runner.max_num_tokens,
                            original_max_num_tokens,
                        )
                try:
                    torch.npu.empty_cache()
                    with (
                        eplb.suppress() if eplb is not None else nullcontext(),
                        offload_manager.suppress_cache_observation() if offload_manager is not None else nullcontext(),
                    ):
                        warmup_kernels(self.model_runner, self.execute_model, self.sample_tokens)
                except torch.OutOfMemoryError:
                    if extensible:
                        raise
                    # A warmup is an optimization, never a reason to fail engine
                    # startup: fall back to compiling those kernels on first use.
                    logger.warning(
                        "V2 warmup ran out of NPU memory; skipped it. The kernels will compile on first use."
                    )
                finally:
                    self.model_runner.max_num_tokens = original_max_num_tokens
                    # Upstream warmup_kernels disables the KV connector before the
                    # dummy forwards and only re-enables it on the normal path.
                    # If the warmup is skipped after an OOM, workers would return
                    # no handshake metadata and the first request would fail in
                    # the scheduler; restore the connector here as well.
                    kv_connector = getattr(self.model_runner, "kv_connector", None)
                    if kv_connector is not None and hasattr(kv_connector, "set_disabled"):
                        kv_connector.set_disabled(False)
                    # A device fault inside the warmup leaves the ACL context
                    # unusable, and the release below then raises and hides the
                    # traceback that aborted startup. Cleanup must never mask the
                    # original failure. LoRA engines never reach this block: the
                    # capability gate skips the warmup for them.
                    try:
                        torch.npu.empty_cache()
                    except Exception:
                        logger.warning(
                            "V2 warmup: releasing the cache failed after the warmup; ignoring it.",
                            exc_info=True,
                        )
                    _release_warmup_requests(self.model_runner)

                if extensible:
                    from vllm.v1.worker.gpu.warmup import preserve_serving_state, run_kv_cache_sizing_warmup

                    cache = self.model_runner.extensible_kv_cache
                    cache.commit(cache.min_committed_blocks, shrink=True)
                    # The sizing steps run with only the null block mapped.
                    # Redirect synthetic writes and restore the request pool before capture.
                    with (
                        preserve_serving_state(self.model_runner),
                        eplb.suppress() if eplb is not None else nullcontext(),
                        offload_manager.suppress_cache_observation() if offload_manager is not None else nullcontext(),
                    ):
                        run_kv_cache_sizing_warmup(self.model_runner, self.execute_model, self.sample_tokens)
                    cache.record_transient_peak()
                    if not self.model_config.enforce_eager:
                        cache.commit(cache.min_committed_blocks, shrink=True)

        npugraph_memory_bytes = 0
        if not self.model_config.enforce_eager:
            npugraph_memory_bytes = self.model_runner.capture_model()

        # Suggest an optimal --kv-cache-memory value for future runs.
        # Only emitted when we ran full profiling (kv_cache_memory_bytes was not
        # pre-specified) so that peak_activation_memory etc. are available.
        # Add graph memory once to the pre-capture total. Keep a 150 MiB buffer
        # because memory_profiling may slightly underestimate non-torch
        # allocations (ACL context, HCCL buffers, driver layer, etc.).
        if (
            not extensible
            and self.cache_config.kv_cache_memory_bytes is None
            and hasattr(self, "peak_activation_memory")
        ):
            redundancy_buffer = 150 * (1 << 20)  # 150 MiB safety margin
            non_kv_before_capture = getattr(self, "_profiled_non_kv_memory", None)
            if non_kv_before_capture is None:
                # Workers that override profiling may only expose the category totals.
                non_kv_before_capture = (
                    self.model_runner.model_memory_usage + self.peak_activation_memory + self.non_torch_memory
                )
            non_kv_memory = non_kv_before_capture + npugraph_memory_bytes
            self.npugraph_memory_bytes = npugraph_memory_bytes
            suggested_to_requested = int(self.requested_memory) - non_kv_memory - redundancy_buffer
            suggested_to_gpu_limit = int(self.init_snapshot.free_memory) - non_kv_memory - redundancy_buffer
            msg = (
                f"Free memory on device "
                f"({format_gib(self.init_snapshot.free_memory)}/"
                f"{format_gib(self.init_snapshot.total_memory)} GiB) on startup. "
                f"Desired GPU memory utilization is "
                f"({self._get_gpu_memory_utilization()}, "
                f"{format_gib(self.requested_memory)} GiB). "
                f"Actual usage: {format_gib(self.model_runner.model_memory_usage)} GiB "
                f"for weights, {format_gib(self.peak_activation_memory)} GiB for peak "
                f"activation, {format_gib(self.non_torch_memory)} GiB for non-torch "
                f"memory, {format_gib(npugraph_memory_bytes)} GiB for NPU graph memory. "
                f"Non-KV memory used for sizing: {format_gib(non_kv_before_capture)} GiB before graph capture, "
                f"{format_gib(non_kv_memory)} GiB including NPU graph memory. "
                f"Replace gpu_memory_utilization with "
                f"`--kv-cache-memory={suggested_to_requested}` "
                f"({format_gib(suggested_to_requested)} GiB) to fit into requested "
                f"memory, or `--kv-cache-memory={suggested_to_gpu_limit}` "
                f"({format_gib(suggested_to_gpu_limit)} GiB) to fully utilize NPU "
                f"free memory. Current KV cache memory: "
                f"{format_gib(self.available_kv_cache_memory_bytes)} GiB. "
                f"After warmup: torch reserved memory {format_gib(torch.npu.memory_reserved())} GiB, "
                f"torch allocated memory {format_gib(torch.npu.memory_allocated())} GiB."
            )
            logger.info(msg)

            if suggested_to_requested > 0:
                maybe_save_startup_plan(self, suggested_to_requested)

        # Call ATB matmul to warm up; otherwise, the first operation (ReshapeAndCache)
        # may cause performance degradation at runtime.
        if get_current_hardware_profile().supports(HardwareCapability.ATB_WARMUP):
            self._warm_up_atb()
        # Keep thread affinity after warmup and capture. Engram HOST_UVA tables
        # are already registered here; process-wide migration must not revisit
        # their pinned backing, which may also be shared across NUMA nodes.
        if get_ascend_config().enable_cpu_binding:
            engram_config = getattr(self.vllm_config, "engram_config", None)
            try:
                bind_cpus(
                    self.local_rank,
                    npu_id=current_platform.device_id_to_physical_device_id(self.local_rank),
                    migrate_memory=not (engram_config is not None and engram_config.cpu_offload),
                )
            except Exception as e:
                logger.warning("Bind cpus failed in rank%s: %s Skip binding cpu.", self.local_rank, e)

        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(self.model_config.seed)
        # Collect cycles from startup before freezing the live objects for inference.
        gc.unfreeze()
        freeze_gc_heap()
        num_kv_blocks = None
        if extensible:
            num_kv_blocks = gpu_worker._min_across_ranks(
                gpu_worker.measure_kv_cache_blocks(
                    self.model_runner.extensible_kv_cache,
                    self.vllm_config,
                    self.device,
                    init_free_memory=self.init_free_memory,
                    requested_memory=int(self.requested_memory),
                )
            )
        return CompilationTimes(
            num_kv_blocks=num_kv_blocks,
            language_model=self.vllm_config.compilation_config.compilation_time,
            # `encoder_compilation_time` was added after v0.19.1 (vLLM #39240); fall
            # back to 0.0 so the older release still constructs CompilationTimes.
            encoder=getattr(
                self.vllm_config.compilation_config,
                "encoder_compilation_time",
                0.0,
            ),
        )

    def _warm_up_atb(self):
        x = torch.rand((2, 4), dtype=torch.float16).npu()
        weight = torch.rand((2, 4), dtype=torch.float16).npu()
        c = torch.rand((4, 4), dtype=torch.float32).npu()
        torch_npu._npu_matmul_add_fp32(x, weight, c)

    def _loaded_model(self) -> torch.nn.Module | None:
        runner = getattr(self, "model_runner", None)
        if runner is None:
            return None
        if hasattr(runner, "model"):
            return runner.model
        return runner.get_model()

    def reset_weights(self, *args, **kwargs) -> None:
        require_private_weights(self._loaded_model(), "reset_weights")
        super().reset_weights(*args, **kwargs)

    def get_kv_connector_handshake_metadata(
        self,
    ) -> dict[tuple[int, ...], KVConnectorHandshakeMetadata] | None:
        """Get KV connector metadata from this worker if available."""
        if not has_kv_transfer_group():
            return None

        connector = get_kv_transfer_group()

        # Return None for connectors that don't need to exchange handshake
        # metadata across workers.
        if (metadata := connector.get_handshake_metadata()) is None:
            return None
        tp_rank = get_tp_group().rank_in_group
        pp_rank = get_pp_group().rank_in_group
        pcp_size = get_pcp_group().world_size
        if pcp_size > 1:
            pcp_rank = get_pcp_group().rank_in_group
            return {(pp_rank, pcp_rank, tp_rank): metadata}
        return {(pp_rank, tp_rank): metadata}

    def get_kv_cache_layer_configs(self):
        """Return native declarations to Core after Ascend profiles the layouts."""
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

        from vllm_ascend.core.kv_cache_compat import bridge_attention_layout

        configs = super().get_kv_cache_layer_configs()
        layouts = {name: config.spec for name, config in configs.items()}
        if KVPPConfig.from_vllm_config(self.vllm_config).size > 1:
            register_kvpp_draft_layers(
                self.vllm_config, self.model_runner, layouts, is_last_pp_rank=get_pp_group().is_last_rank
            )
            speculative = self.vllm_config.speculative_config
            if (
                speculative is not None
                and speculator_uses_target_hidden_states(speculative)
                and any(config.manager_cls is SlidingWindowManager for config in configs.values())
            ):
                unify_hybrid_kv_cache_specs(configs)
                configs = {
                    name: replace(config, spec=bridge_attention_layout(config)) for name, config in configs.items()
                }
            if any(config.manager_cls is not FullAttentionManager for config in configs.values()):
                raise ValueError("KVPP requires full-attention cache allocation.")
            self._record_kvpp_allocation(configs)
        if get_ascend_config().sparse_kv_offload_config.enabled:
            self.kv_cache_spec = {name: config.spec for name, config in configs.items()}
        return configs

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {name: config.spec for name, config in self.get_kv_cache_layer_configs().items()}

    def _record_kvpp_allocation(self, layer_configs: dict[str, KVCacheLayerConfig]) -> None:
        kvpp_rank = (
            get_pcp_group().rank_in_group * self.vllm_config.parallel_config.tensor_parallel_size
            + get_tp_group().rank_in_group
        )
        self._kvpp_cache_allocation_plan = create_kvpp_cache_allocation_plan(self.vllm_config, layer_configs, kvpp_rank)

    def _maybe_get_memory_pool_context(self, tag: str) -> AbstractContextManager:
        """Return the sleep-mode pool for ``tag``, or a no-op context."""
        if self.vllm_config.model_config.enable_sleep_mode:
            allocator = CaMemAllocator.get_instance()
            return allocator.use_memory_pool(tag=tag)
        return nullcontext()

    def set_kv_cache_layout(self, kv_cache_layout: str, cp_kv_cache_interleave_size: int) -> None:
        """Apply the resolved interleave to draft configs before workspace profiling."""
        super().set_kv_cache_layout(kv_cache_layout, cp_kv_cache_interleave_size)
        speculator = getattr(self.model_runner, "speculator", None)
        if speculator is None:
            return
        for config in (getattr(speculator, "vllm_config", None), getattr(speculator, "draft_vllm_config", None)):
            if config is not None and config.parallel_config.decode_context_parallel_size > 1:
                config.parallel_config.cp_kv_cache_interleave_size = cp_kv_cache_interleave_size

    def extensible_kv_cache_unsupported_reason(self) -> str | None:
        from vllm_ascend.worker.v2.attn_utils import extensible_layers_unsupported_reason

        if reason := super().extensible_kv_cache_unsupported_reason():
            return reason
        reason = extensible_layers_unsupported_reason(self.vllm_config)
        if reason is None:
            supports_warmup = getattr(self.model_runner, "supports_v2_triton_warmup", None)
            if supports_warmup is None or not supports_warmup():
                reason = "the model runner cannot run KV cache sizing warmup"
        if all_reduce_int(get_world_group().cpu_group, int(reason is not None), torch.distributed.ReduceOp.MAX):
            return reason or "another rank cannot use Ascend extensible KV cache"
        return None

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate NPU KV cache with the specified kv_cache_config."""
        speculator = getattr(self.model_runner, "speculator", None)
        if speculator is not None:
            resolved_layout = kv_cache_config.kv_cache_layout or getattr(self.cache_config, "kv_cache_layout", None)
            if isinstance(resolved_layout, str):
                # Draft loaders (DFlash/DSpark/EAGLE/target_dependent_ar) may copy
                # CacheConfig via replace() during load_model(), before the
                # set_kv_cache_layout RPC updates the worker's CacheConfig in place.
                # Mirror the resolved layout onto those detached draft CacheConfig
                # copies before KV cache allocation and attention builder init.
                draft_configs = [getattr(speculator, "draft_vllm_config", None)]
                static_forward_context = getattr(self.vllm_config.compilation_config, "static_forward_context", None)
                if isinstance(static_forward_context, dict):
                    draft_configs.extend(
                        getattr(getattr(layer, "impl", None), "vllm_config", None)
                        for layer in static_forward_context.values()
                    )
                for config in draft_configs:
                    cache_config = getattr(config, "cache_config", None)
                    if cache_config is not None and cache_config is not self.cache_config:
                        record_kv_cache_layout(cache_config, resolved_layout)

        speculative = self.vllm_config.speculative_config
        if (
            speculative is not None
            and speculative.method == "dspark"
            and speculator is not None
            and (
                uses_sfa_dspark_kv_transfer(self.vllm_config)
                or get_layerwise_ascend_store_config(self.vllm_config.kv_transfer_config) is not None
            )
        ):
            # Connector construction must see loader-owned draft caches before
            # planning target layerwise scratch buffers or pool transfers.
            kv_cache_config.dspark_draft_layer_names = tuple(sorted(speculator.draft_attn_layer_names))
        if (
            speculative is not None
            and speculative.method == "dflash"
            and speculator is not None
            and get_layerwise_gva_config(self.vllm_config.kv_transfer_config) is not None
        ):
            kv_cache_config.dflash_draft_layer_names = tuple(sorted(speculator.draft_attn_layer_names))
        # Plan from this rank's native descriptors before connectors bind to the cache.
        reuse_layout = plan_layerwise_cache_reuse(kv_cache_config, self.vllm_config)
        if reuse_layout is not None:
            kv_cache_config = apply_layerwise_kv_cache_plan(
                kv_cache_config, self.vllm_config.kv_transfer_config, reuse_layout
            )
            logger.info(
                "Layerwise reuse uses one %d-byte device backing; independent layers=%s.",
                reuse_layout.kv_cache_tensors[0].size,
                reuse_layout.independent_layers,
            )
        kvpp_plan = self._kvpp_cache_allocation_plan
        if kvpp_plan is not None:
            if reuse_layout is not None:
                raise ValueError("KVPP cannot be combined with layerwise shared-buffer KV reuse.")
            kv_cache_config = apply_kvpp_kv_cache_plan(kv_cache_config, kvpp_plan)
            if kv_cache_config.kv_cache_tensors:
                logger.info(
                    "KVPP uses one %d-byte device backing on kvpp_rank=%d.",
                    kv_cache_config.kv_cache_tensors[0].size,
                    kvpp_plan.kvpp_rank,
                )
        extensible = self.cache_config.enable_extensible_kv_cache is True
        if extensible:
            from vllm_ascend.worker.v2.attn_utils import can_use_extensible_unified_kv_cache

            # Reject rotating slots before upstream padding asserts dense layer strides.
            layout = self.cache_config.get_resolved_kv_cache_layout()
            eligible, reason = can_use_extensible_unified_kv_cache(kv_cache_config, layout, ())
            # PP stages can receive different tensor placements. All ranks must
            # exit before the warmup block-count reduction if any cannot allocate.
            if all_reduce_int(get_world_group().cpu_group, int(not eligible), torch.distributed.ReduceOp.MAX):
                raise ValueError(f"Unsupported extensible KV cache: {reason or 'incompatible layout on another rank'}")
        super().initialize_from_config(kv_cache_config)
        if extensible:
            return

        from vllm_ascend.worker.v2.kv_connector import maybe_wrap_c8_v_scale_connector

        maybe_wrap_c8_v_scale_connector(self.model_runner, kv_cache_config, self.vllm_config.kv_transfer_config)

    def extend_kv_cache(self, num_blocks: int) -> None:
        from vllm_ascend.worker.v2.attn_utils import extend_ascend_kv_cache

        extend_ascend_kv_cache(self.model_runner, num_blocks)
        self.cache_config.num_gpu_blocks = num_blocks
        if getattr(self.model_runner, "adaptive_verification", None) is not None:
            self.model_runner.profile_adaptive_verification()
        if self._kv_cache_config.needs_kv_cache_zeroing and hasattr(self.model_runner, "_init_kv_zero_meta"):
            self.model_runner._init_kv_zero_meta()

    def _validate_profiler_config(self) -> None:
        if self.profiler_config is not None and self.profiler_config.profiler not in (None, "torch"):
            raise ValueError("Ascend supports only the torch NPU profiler.")

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict | None = None,
    ):
        # Check if profiling is enabled (RFC #6954 - align with upstream vLLM)
        if self.profiler_config is None or self.profiler_config.profiler is None:
            raise RuntimeError(
                "Profiling is not enabled. Please set --profiler-config to enable "
                "profiling. Example: "
                "'--profiler-config.profiler=torch --profiler-config.torch_profiler_dir"
                "=YOUR_DIR_PATH_TO_DUMP_TRACE'"
            )

        profiler = self.profiler  # type: ignore[has-type]
        if is_start:
            from vllm.distributed.utils import get_worker_rank_suffix

            validate_profile_prefix(profile_prefix)
            rank_suffix = get_worker_rank_suffix(global_rank=self.rank)
            trace_name = f"{profile_prefix}_{rank_suffix}" if profile_prefix else rank_suffix

            if profiler is None:
                profiler = TorchNPUProfilerWrapper(self.profiler_config, trace_name)
                self.profiler = profiler
                logger.debug("Starting torch profiler with trace name: %s", trace_name)
            profiler.set_output_name(trace_name)
            profiler.set_profiler_kwargs(profiler_kwargs)
            profiler.start(delay_iterations=delay_iterations, max_iterations=max_iterations)
        else:
            if profiler is None:
                logger.warning("Profiler was not started, nothing to stop.")
                return
            profiler.stop()

    def get_encoder_cudagraph_stats(self) -> dict[str, Any] | None:
        """Return serializable encoder graph state for diagnostics.

        Utility RPCs use safe serialization by default, so callers must invoke
        a worker method by name instead of sending a Python callback. Keep the
        result limited to primitive containers supported by that serializer.
        """
        model_state = getattr(self.model_runner, "model_state", None)
        encoder_runner = getattr(model_state, "encoder_runner", None)
        manager = getattr(encoder_runner, "cudagraph_manager", None)
        if manager is None:
            # Model Runner V1 owns the manager directly.
            manager = getattr(self.model_runner, "encoder_cudagraph_manager", None)
        if manager is None:
            return None
        return {
            "manager": type(manager).__name__,
            "captured": manager.is_captured(),
            **manager.get_cumulative_stats(),
        }

    # Lockstep wave sync for idle DP ranks (never burns manual_dump);
    # lives in the runtime_guard hook, see runtime_guard_idle_step.
    @runtime_guard_idle_step
    @fault_barrier_wrapper
    def execute_dummy_batch(self) -> None:
        self.log_memory_stats()
        num_tokens = self.model_runner.decode_query_len
        # Idle DP worker RPCs also need the current config for replay metadata.
        with set_current_vllm_config(self.vllm_config):
            # The dummy forward still dispatches the tokens the busy ranks
            # sent; its experts execute them and the operator counts them.
            # Keeping the record gate alive feeds that load to the
            # rearrangement instead of treating the idle replicas as empty.
            self.model_runner._dummy_run(
                num_tokens,
                uniform_decode=True,
                is_idle_dp=True,
                num_active_loras=0,
                allow_skip_drafts=True,
            )

    def probe_forward(self) -> str | None:
        """Probe a decode forward on the NPU without changing GDN state."""
        try:
            with set_current_vllm_config(self.vllm_config):
                self.model_runner._dummy_run(
                    self.model_runner.decode_query_len,
                    uniform_decode=True,
                    num_active_loras=0,
                    skip_eplb=True,
                )
            self.synchronize_device()
        except Exception as exc:
            logger.exception("Forward probe failed")
            self.model_runner.kv_connector.set_disabled(False)
            return repr(exc)
        return None

    def _init_worker_distributed_environment(self) -> None:
        """Initialize the distributed environment."""
        init_batch_invariance()
        init_distributed_environment(
            self.parallel_config.world_size, self.rank, self.distributed_init_method, self.local_rank, "hccl"
        )
        group_config = self.vllm_config
        if group_config.engram_config is not None and self.parallel_config.prefill_context_parallel_size > 1:
            # Skip upstream's DP-only Engram group so Ascend can create
            # _ENGRAM_DP once with DP x PCP ranks. Copy the config to preserve
            # the original Engram settings for Ascend and model initialization.
            group_config = copy.copy(group_config)
            group_config.engram_config = None
        with set_current_vllm_config(group_config):
            ensure_model_parallel_initialized(
                self.parallel_config.tensor_parallel_size,
                self.parallel_config.pipeline_parallel_size,
                self.parallel_config.prefill_context_parallel_size,
                self.parallel_config.decode_context_parallel_size,
            )
        init_ascend_model_parallel(self.parallel_config, self.vllm_config.engram_config)
        ensure_ec_transfer_initialized(self.vllm_config)

    def _refresh_recurrent_gate_biases(self) -> None:
        # TODO: Once recurrentGDN supports BF16 self.dt_bias and GDN uses it directly,
        # remove the derived FP32 bias refresh hooks from weight updates and reloads.
        if not get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_RECURRENT_FUSION):
            return

        # Workers without FLA_GDN_RECURRENT_FUSION (e.g. 310P) return before
        # importing optional GDN dependencies. Keep this import lazy.
        from vllm_ascend.attention.gdn import refresh_recurrent_gate_biases

        refresh_recurrent_gate_biases(self.model_runner.get_model())

    def _refresh_after_weight_update(self) -> None:
        self._refresh_recurrent_gate_biases()
        refresh_mxfp_v_scales(self._forward_context_layers(), kv_resident=not self._kv_cache_suspended)

    def reload_weights(self, *args, **kwargs) -> None:
        require_private_weights(self._loaded_model(), "reload_weights")
        super().reload_weights(*args, **kwargs)
        self._refresh_after_weight_update()

    def check_health(self) -> None:
        logger.debug("check_health starting for rank %s...", self.local_rank)
        card_id, reason = resolve_card_id_for_health(self.device.index)
        if card_id is None:
            logger.warning("Skipping NPU health query for rank %s: %s", self.local_rank, reason)
            return
        try:
            result = subprocess.run(
                ["npu-smi", "info", "-i", str(card_id), "-t", "health"],
                capture_output=True,
                text=True,
                timeout=_NPU_SMI_TIMEOUT_SECONDS,
            )

            if result.returncode == 0:
                parse_text_output(result.stdout)
                logger.debug("check_health success for rank %s, NPU card %s.", self.local_rank, card_id)
            else:
                logger.warning(
                    "query NPU card %s for rank %s fail (return_code=%s): %s",
                    card_id,
                    self.local_rank,
                    result.returncode,
                    result.stderr,
                )
        except subprocess.TimeoutExpired:
            logger.warning("query NPU card %s for rank %s timeout.", card_id, self.local_rank)
        except FileNotFoundError:
            logger.warning("npu-smi tool not found for rank %s, NPU card %s.", self.local_rank, card_id)
        except Exception as e:
            logger.error("query NPU card %s for rank %s fail: %s", card_id, self.local_rank, e)
        return


def resolve_card_id_for_health(visible_device_id: int) -> tuple[int | None, str | None]:
    """Map the bound device's chip Phy-ID to the card ID used by npu-smi."""
    try:
        chip_phy_id = current_platform.visible_device_id_to_physical_device_id(visible_device_id)
        result = subprocess.run(
            ["npu-smi", "info", "-m"],
            capture_output=True,
            text=True,
            timeout=_NPU_SMI_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            return None, f"npu-smi mapping failed (return_code={result.returncode}): {result.stderr or result.stdout}"
        rows = [line for line in result.stdout.splitlines() if line.strip()]
        header = [column.strip() for column in rows[0].split("  ") if column.strip()]
        card_idx = header.index("NPU ID")
        phy_idx = header.index("Chip Phy-ID")
        for row in rows[1:]:
            parts = row.split()
            if len(parts) > max(card_idx, phy_idx) and parts[phy_idx] == str(chip_phy_id) and parts[card_idx].isdigit():
                return int(parts[card_idx]), None
        return None, f"No npu-smi card mapping for chip Phy-ID {chip_phy_id}"
    except Exception as exc:
        return None, f"Cannot resolve NPU card: {exc}"


def parse_text_output(output) -> None:
    lines = output.strip().split("\n")
    for i, line in enumerate(lines):
        line = line.strip()
        if "Health" in line:
            if line.split(":")[-1].strip() != "OK":
                raise RuntimeError("NPU card health status is not OK")
    return
