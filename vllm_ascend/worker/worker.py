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

import copy
import gc
import logging
import subprocess
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from datetime import timedelta
from threading import RLock
from types import NoneType
from typing import TYPE_CHECKING, Any, NoReturn
from unittest.mock import patch

import torch
import torch.distributed
import torch_npu
from torch_npu.op_plugin.atb._atb_ops import _register_atb_extensions
from torch_npu.profiler import dynamic_profile as dp
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.config.profiler import validate_profile_prefix
from vllm.distributed import (
    ensure_model_parallel_initialized,
    get_pcp_group,
    init_distributed_environment,
    pp_transport,
)
from vllm.distributed.ec_transfer import (
    ensure_ec_transfer_initialized,
    ensure_ec_transfer_shutdown,
    get_ec_transfer,
    has_ec_transfer,
)
from vllm.distributed.kv_transfer import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorHandshakeMetadata
from vllm.distributed.parallel_state import Handle, get_pp_group, get_tp_group, get_world_group
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.gc_utils import freeze_gc_heap
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import MemorySnapshot, format_gib, memory_profiling
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.core.kv_cache_planning import unify_hybrid_kv_cache_specs
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
)
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu_worker import Worker as GPUWorker
from vllm.v1.worker.startup_plan import (
    maybe_apply_startup_plan,
    maybe_save_startup_plan,
)
from vllm.v1.worker.worker_base import CompilationTimes
from vllm.v1.worker.workspace import init_workspace_manager  # noqa: F401  (re-exported for _310p)

import vllm_ascend.device_allocator.sleep_mode_backend  # noqa: F401  (registers camem)
import vllm_ascend.envs as envs_ascend
from vllm_ascend.ascend_config import KVPPConfig, get_ascend_config, init_ascend_config
from vllm_ascend.attention.mxfp_v_scale import refresh_mxfp_v_scales, restore_mxfp_v_scales
from vllm_ascend.batch_invariant import init_batch_invariance
from vllm_ascend.compilation.static_kernel import initialize_static_kernel_runtime, release_static_kernels
from vllm_ascend.core import kv_cache_dtype_handlers  # noqa: F401
from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_interface import get_shared_backing_layers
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
    vllm_version_is,
)
from vllm_ascend.worker.sentinel.npu_worker_sentinel import WorkerSentinel, fault_barrier_wrapper

if vllm_version_is("0.35.0"):
    from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors  # type: ignore[attr-defined]
else:
    from vllm.distributed.pp_transport import AsyncIntermediateTensors


def _build_pp_recv_specs(model_runner: Any) -> dict[str, Any] | None:
    """Build expected PP intermediate-tensor specs from persistent buffers."""
    persistent = getattr(model_runner, "intermediate_tensors", None)
    if not isinstance(persistent, IntermediateTensors):
        return None
    if vllm_version_is("0.35.0"):
        return pp_transport.row_specs(persistent.tensors)  # type: ignore[attr-defined]
    pp_handler = getattr(model_runner, "pp_handler", None)
    return pp_transport.intermediate_tensor_specs(
        persistent,
        getattr(pp_handler, "sequence_parallel", frozenset()),
    )


def _check_pp_tensors(
    tensors: dict[str, torch.Tensor],
    specs: dict[str, Any],
    num_tokens: int,
    *,
    padded_tokens: int | None = None,
    pcp_manager: "AscendPCPManager | None" = None,
) -> int:
    """Check the local PP payload and return the common SP shard length."""
    pp_transport.check_intermediate_tensors(tensors, specs)
    # PCP partitions inputs after posting the receive, before the lazy check.
    if pcp_manager is not None:
        local_batch = pcp_manager._local_batch
        assert local_batch is not None
        num_tokens = local_batch.num_tokens

    # Every plain tensor is sliced to the logical token count. SP keys share
    # one shard length, determined by the *sending* stage's graph padding.
    sp_rows = None
    for key, spec in specs.items():
        shape = tensors[key].shape
        if not shape:
            raise RuntimeError(f"PP intermediate tensors: {key} has no token dimension")
        expected = num_tokens
        if getattr(spec, "sequence_parallel", False):
            if sp_rows is None:
                tp_size = get_tp_group().world_size
                if padded_tokens is not None:
                    sp_rows = min(cdiv(padded_tokens, tp_size), num_tokens)
                else:
                    # Different stages can replay different graph sizes.
                    sp_rows = shape[0]
                    if not cdiv(num_tokens, tp_size) <= sp_rows <= num_tokens:
                        raise RuntimeError(
                            f"PP intermediate tensors: invalid {key} shard of {sp_rows} rows for {num_tokens} tokens"
                        )
            expected = sp_rows
        if shape[0] != expected:
            raise RuntimeError(f"PP intermediate tensors: {key} has {shape[0]} rows, expected {expected}")
    return sp_rows or 0


# Non-tensor entries travel in the existing PP metadata message. A string
# reports a rejected transfer, a pair gives the logical and SP row counts.
_PP_STATUS = "__ascend_pp_status__"
_PP_REJECTED = -1


def _get_pp_send_specs(recv_specs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compare whole PP columns at load time, before any TP data collective."""
    pp = get_pp_group()
    column: list[dict[str, Any] | None] = [None] * pp.world_size
    torch.distributed.all_gather_object(column, recv_specs, group=pp.cpu_group)
    tp = get_tp_group()
    if tp.world_size > 1:
        columns: list[Any] = [None] * tp.world_size
        torch.distributed.all_gather_object(columns, column, group=tp.cpu_group)
        # Dict equality ignores insertion order. A different key, dtype, row
        # shape or SP declaration would change how TP reconstructs the data.
        if any(peer != column for peer in columns):
            raise RuntimeError("PP intermediate tensors: TP ranks disagree on pipeline tensor specs")
    for stage, specs in enumerate(column[1:], start=1):
        if specs is None or _PP_STATUS in specs:
            raise RuntimeError(f"Missing or invalid PP intermediate tensor specs for stage {stage}")
    if pp.is_last_rank:
        return None
    downstream = column[pp.rank_in_group + 1]
    assert downstream is not None
    return dict(sorted(downstream.items()))


def _reject_pp_transfer(message: str) -> NoReturn:
    # MP normally listens only to the last stage's TP0. Wake the next stage
    # even on TP1, and relay the original reason across intermediate stages.
    pp = get_pp_group()
    if not pp.is_last_rank:
        pp.isend_tensor_dict({_PP_STATUS: message})
    raise RuntimeError(message)


class _PPRowCheck:
    """One pair of host counts per TP lane, reused once the previous check has finished."""

    def __init__(self, tp_size: int):
        self.local = torch.tensor([0, 0], dtype=torch.int32, device="cpu")
        rows = torch.empty((tp_size, self.local.numel()), dtype=self.local.dtype, device="cpu")
        self.peers = list(rows.unbind())
        # Host views avoid allocating tensors or dispatching scalar ops per step.
        self.counts = self.local.numpy()
        self.received = rows.numpy()

    def start(self, status: tuple[int, int] | str, *, sending: bool = False) -> Callable[[], None]:
        """Overlap the CPU collective with HCCL sends or input preparation."""
        tp = get_tp_group()
        error = status if isinstance(status, str) else None
        self.counts[:] = (_PP_REJECTED, _PP_REJECTED) if error is not None else status
        work = tp.cpu_group.allgather(self.peers, self.local)

        def finish() -> None:
            work.wait()
            if error is None and (self.received == self.counts).all():
                return
            if sending:
                # This lane already posted its transfer. Receivers relay the reason.
                raise RuntimeError(error or "PP intermediate tensors: TP ranks disagree on outgoing transfers")
            if _PP_REJECTED in self.received[:, 0]:
                errors: list[Any] = [None] * tp.world_size
                torch.distributed.all_gather_object(errors, error, group=tp.cpu_group)
                _reject_pp_transfer(next(reason for reason in errors if reason is not None))
            _reject_pp_transfer(
                f"PP intermediate tensors: TP ranks disagree on token and shard counts: {self.received.tolist()}"
            )

        return finish


if TYPE_CHECKING:
    from vllm.model_executor.model_loader.tensorizer import TensorizerConfig

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager


_STATIC_KERNEL_SHUTDOWN_TIMEOUT = timedelta(seconds=3)
_NPU_SMI_TIMEOUT_SECONDS = timedelta(seconds=10).total_seconds()


# Both supported versions resolve grouping through the platform's builder.
def get_kv_cache_groups(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
) -> list[KVCacheGroupSpec]:
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    builder = get_kv_cache_config_builder(vllm_config)
    if isinstance(builder, AscendKVCacheConfigBuilder):
        # Worker memory profiling groups local layers. Keep the global interleave.
        return builder.get_kv_cache_groups(vllm_config, kv_cache_spec, resolve_dcp_interleave=False)
    return builder.get_kv_cache_groups(vllm_config, kv_cache_spec)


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


_GPU_WORKER_TRITON_LOCK = RLock()


@contextmanager
def allow_v2_model_runner_without_triton() -> Iterator[None]:
    """Relax the GPU worker's Triton check during Ascend construction."""
    # Serialize callers so overlapping constructors cannot restore the flag
    # while another constructor using this context is still running.
    with _GPU_WORKER_TRITON_LOCK:
        has_triton = getattr(gpu_worker, "HAS_TRITON", True)
        if has_triton:
            yield
            return
        gpu_worker.HAS_TRITON = True
        try:
            yield
        finally:
            gpu_worker.HAS_TRITON = has_triton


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


def _warmup_token_budget(free_bytes: int, headroom: int, max_num_tokens: int) -> int:
    """Scale the warmup token budget down when free memory is below ``headroom``."""
    if free_bytes >= headroom:
        return max_num_tokens
    scale = max(free_bytes, 0) / float(headroom)
    return max(1, int(max_num_tokens * scale))


class NPUWorker(GPUWorker):
    # A weights-only wake can leave bound KV views pointing at unmapped memory.
    _kv_cache_suspended = False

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

        configure_ascend_file_logging(ascend_config.ascend_log_path)
        check_ascend_device_type()

        # FusedMoE may read the decode capacity during model runner construction.
        # XLite can also build sharded token embeddings on encoder-only workers.
        if not vllm_config.is_mm_encoder_only or ascend_config.xlite_graph_config.enabled:
            set_potential_max_tokens(vllm_config)

        # Keep FT off around super(): GPUWorker builds a GPU sentinel that rejects
        # Ascend.
        ft_enabled = vllm_config.parallel_config.enable_fault_tolerance
        vllm_config.parallel_config.enable_fault_tolerance = False

        # 310P runs Model Runner V2 without Triton. Replace this context manager
        # with a _validate_triton() override once all supported vLLM versions
        # include the upstream hook.
        # https://github.com/vllm-project/vllm/pull/68320
        with allow_v2_model_runner_without_triton():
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
        # Expected intermediate-tensor specs for non-first PP ranks, checked on every receive.
        self._pp_recv_specs: dict[str, Any] | None = None
        self._pp_send_specs: dict[str, Any] | None = None
        self._pp_recv_check: _PPRowCheck | None = None
        self._pp_send_check: _PPRowCheck | None = None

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

    def shutdown(self) -> None:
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
        if ensure_kv_transfer_shutdown is not None:
            ensure_kv_transfer_shutdown()
        if ensure_ec_transfer_shutdown is not None:
            ensure_ec_transfer_shutdown()

        if (profiler := self.profiler) is not None:  # type: ignore[has-type]
            profiler.shutdown()

        if weight_transfer_engine := getattr(self, "weight_transfer_engine", None):
            weight_transfer_engine.shutdown()

        if model_runner := getattr(self, "model_runner", None):
            shutdown_fn = getattr(model_runner, "shutdown", None)
            if callable(shutdown_fn):
                shutdown_fn()
        if not vllm_version_is("0.35.0"):
            # Release graphs before draining communicator cleanup, as in GPUWorker.
            if (sentinel := getattr(self, "worker_sentinel", None)) is not None:
                sentinel.shutdown()
        if self._static_kernel_runtime_initialized:
            self._release_static_kernel_runtime()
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

        gc.collect()
        torch.npu.empty_cache()

        if get_current_hardware_profile().supports(HardwareCapability.LOCAL_KV_COMM_RESOURCE):
            setup_ascend_local_comm_res(visible_device_index, self.vllm_config.kv_transfer_config)

        # take current memory snapshot
        self.init_snapshot = MemorySnapshot(device=device)
        self.requested_memory = self.init_snapshot.total_memory * self._get_gpu_memory_utilization()
        if self.init_snapshot.free_memory < self.requested_memory:
            GiB = lambda b: round(b / GiB_bytes, 2)
            raise ValueError(
                f"Free memory on device "
                f"({GiB(self.init_snapshot.free_memory)}/"
                f"{GiB(self.init_snapshot.total_memory)} GiB) on startup "
                f"is less than desired GPU memory utilization "
                f"({self._get_gpu_memory_utilization()}, "
                f"{GiB(self.requested_memory)} GiB). Decrease GPU memory "
                f"utilization or reduce GPU memory used by other processes."
            )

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

        return device

    def init_device(self):
        # NOTE: KEEP device the member of `NPUWorker`, as it will be checked
        # in ray scenario. see https://github.com/vllm-project/vllm/pull/26845
        # for more details
        self.device = self._init_device()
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

            prepare_hisparse_workspaces(self.vllm_config.compilation_config.static_forward_context)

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
            # Explicit and startup-plan budgets are physical bytes too. Apply
            # the same private multi-group allocation correction as profiling
            # before the offload and KVPP budget conversions.
            kv_cache_memory_bytes = self._scale_kv_cache_memory_for_multi_group(kv_cache_memory_bytes)
            return self._apply_kvpp_memory_budget(
                self._apply_kv_offload_decode_memory_constraints(kv_cache_memory_bytes)
            )

        # Execute a forward pass with dummy inputs to profile the memory usage
        # of the model.
        release_peak = None
        with (
            memory_profiling(
                self.init_snapshot,
                weights_memory=int(self.model_runner.model_memory_usage),
            ) as profile_result,
            set_current_vllm_config(self.vllm_config),
        ):
            self.model_runner.profile_run(randomize_inputs=randomize_inputs)

            if vllm_version_is("0.35.0"):
                release_peak = torch.npu.memory_stats(self.device).get("allocated_bytes.all.peak", 0)

        # Core tracks peaks across compilation on main. On 0.35.0 keep the
        # in-profile sample, but retain Core's measured total for HiSparse.
        if release_peak is not None:
            profile_result.torch_peak_increase = release_peak - profile_result.before_profile.torch_peak
            if self.vllm_config.attention_config.hisparse_config is None:
                # The physical delta already includes persistent runner buffers.
                profile_result.transient_peak_headroom = max(
                    0, release_peak - profile_result.after_profile.torch_allocated
                )
                profile_result.non_kv_cache_memory = (
                    profile_result.total_consumed + profile_result.transient_peak_headroom
                )

        # Save per-category memory for use in compile_or_warm_up_model() (step 5).
        self.peak_activation_memory = profile_result.torch_peak_increase
        self.non_torch_memory = profile_result.non_torch_increase

        free_gpu_memory = profile_result.after_profile.free_memory
        assert self.init_snapshot.free_memory > free_gpu_memory, (
            "Error in memory profiling. "
            f"Initial free memory {GiB(self.init_snapshot.free_memory)} GiB, "
            f"current free memory {GiB(free_gpu_memory)} GiB. "
            "This happens when other processes sharing the same container "
            "release GPU memory while vLLM is profiling during initialization. "
            "To fix this, ensure consistent GPU memory allocation or "
            "isolate vLLM in its own container."
        )
        self._profiled_non_kv_memory = profile_result.non_kv_cache_memory
        self.available_kv_cache_memory_bytes = self.requested_memory - self._profiled_non_kv_memory
        self.available_kv_cache_memory_bytes = self._scale_kv_cache_memory_for_multi_group(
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

    def _scale_kv_cache_memory_for_multi_group(self, available_memory: int) -> int:
        """Scale the KV cache budget for vllm main's multi-group layout.

        vLLM #51718 derives num_blocks from the largest KV cache group's
        bytes-per-block, but some Ascend runners keep per-layer contiguous
        buffers for every group. Per-layer sizing then totals
        num_blocks * (sum of ALL groups' pages), which exceeds available
        memory whenever more than one group is non-trivial. Scale the
        advertised budget by bytes_per_block / sum(pages) so the engine
        derives a num_blocks (and block pool) small enough for the per-layer
        buffers to fit.
        """
        if self.vllm_config.attention_config.hisparse_config is not None:
            # The combined worker allocates one shared slab with alignment
            # headroom after Core plans the number of blocks.
            transfer = self.vllm_config.kv_transfer_config
            if transfer is not None and transfer.has_connector("AscendStoreConnector"):
                return max(0, available_memory - (DEVICE_BUFFER_ALIGNMENT - 1))
            return available_memory
        configs = self.get_kv_cache_layer_configs()
        if not configs:
            return available_memory
        kv_cache_groups = get_kv_cache_groups(self.vllm_config, configs)
        if not kv_cache_groups or get_shared_backing_layers(kv_cache_groups):
            return available_memory
        # Ascend's DSV4/V4.1 and GLM-Next planners already account for shared
        # physical storage across all groups. Their budgets must not take the
        # generic per-layer scale, including when the runner uses sparse SFA.
        for group in kv_cache_groups:
            specs = get_group_layer_layouts(group).values()
            if any(
                getattr(spec, "model_version", None) in {"deepseek_v4", "deepseek_v41", "glm5_next"} for spec in specs
            ):
                return available_memory

        # vLLM #51718 overlays KV cache groups in one standardized backing
        # allocation. For block-compact layouts, Ascend can
        # preserve that contract for attention/Mamba and eligible full/sliding
        # attention models through supported cache views. Do not
        # shrink the planner budget when the runner can consume that layout.
        per_layer_specs = [spec for group in kv_cache_groups for spec in get_group_layer_layouts(group).values()]
        has_attention = any(isinstance(spec, AttentionSpec) for spec in per_layer_specs)
        has_mamba = any(isinstance(spec, MambaSpec) for spec in per_layer_specs)
        model_runner = getattr(self, "model_runner", None)
        layout = self.vllm_config.cache_config.get_resolved_kv_cache_layout()
        shares_attention_pool = False
        # V2 is the only model runner; its KV-cache helpers apply unconditionally.
        from vllm_ascend.worker.v2.attn_utils import can_share_full_and_sliding_kv_cache, can_use_unified_kv_cache

        shares_attention_pool = can_share_full_and_sliding_kv_cache(self.vllm_config, per_layer_specs)
        # Use the allocator's backend declaration for overlaid group storage;
        # model names alone do not establish that a shared pool is supported.
        declared_shared_pool = can_use_unified_kv_cache(self.vllm_config, kv_cache_groups)
        # TODO: The Step-3.5/3.7 models will be sunset in the future. Once they
        # are, remove this is_step_model exemption: this line and the
        # `or is_step_model` budget gate below.
        is_step_model = self.model_config.hf_text_config.model_type in (
            "step3p5",
            "step3p7",
            "step5",
            "step5_vl",
            "step5_mtp",
        )
        # A backend declaration does not bypass the common runner guards;
        # sparse or compressed runners keep the existing per-layer budget calculation.
        if (
            has_attention
            and (has_mamba or is_step_model or shares_attention_pool or declared_shared_pool)
            and layout.is_block_compact
            and getattr(model_runner, "supports_standardized_shared_kv_backing", False)
            and not getattr(model_runner, "use_sparse", False)
            and not getattr(model_runner, "use_compress", False)
        ):
            return available_memory

        bytes_per_block = 0
        sum_pages = 0
        for group in kv_cache_groups:
            group_pages = sum(spec.page_size_bytes for spec in get_group_layer_layouts(group).values())
            sum_pages += group_pages
            bytes_per_block = max(bytes_per_block, group_pages)
        if bytes_per_block > 0 and sum_pages > bytes_per_block:
            scale = bytes_per_block / sum_pages
            logger.info(
                "Ascend per-layer KV layout scales the multi-group budget by %.4f "
                "(%d bytes/block over %d total page bytes) so per-layer "
                "buffers fit within device memory.",
                scale,
                bytes_per_block,
                sum_pages,
            )
            return int(available_memory * scale)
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
            recv_specs = self._pp_recv_specs
            if recv_specs is None:
                raise RuntimeError("Missing PP intermediate tensor specs on a receiving rank")
            if enable_sp(self.vllm_config):
                all_gather_group = None
            else:
                all_gather_group = get_tp_group()
            tensor_dict, comm_handles, comm_postprocess = get_pp_group().irecv_tensor_dict(
                all_gather_group=all_gather_group
            )
            assert tensor_dict is not None
            # Check the reconstructed tensors after any TP all-gather and reshape.
            comm_postprocess = list(comm_postprocess or ())
            header = tensor_dict.pop(_PP_STATUS, None)
            if self._pp_recv_check is not None:
                if header is None:
                    header = "PP intermediate tensors: missing transfer status"
                comm_postprocess.insert(0, self._pp_recv_check.start(header))
            elif isinstance(header, str):
                _reject_pp_transfer(header)

            def validate_received() -> None:
                try:
                    _check_pp_tensors(
                        tensor_dict,
                        recv_specs,
                        scheduler_output.total_num_scheduled_tokens,
                        pcp_manager=self.model_runner.pcp_manager,
                    )
                except (AttributeError, RuntimeError) as exc:
                    _reject_pp_transfer(str(exc))

            comm_postprocess.append(validate_received)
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
        external = self.vllm_config.parallel_config.distributed_executor_backend == "external_launcher"
        if isinstance(output, (ModelRunnerOutput, AsyncModelRunnerOutput, NoneType)):
            if not forward_pass or get_pp_group().is_last_rank or external:
                return output
            output = None
        else:
            assert isinstance(output, IntermediateTensors) and not external and not get_pp_group().is_last_rank

        # A missing output must follow the same protocol as a malformed one.
        state = self.model_runner.execute_model_state
        status: tuple[int, int] | str
        if output is None:
            status = "PP intermediate tensors: missing output on a sending rank"
        elif self._pp_send_specs is None or state is None:
            status = "PP intermediate tensors: missing send specs or input batch"
        else:
            batch = state.input_batch
            try:
                sp_rows = _check_pp_tensors(
                    output.tensors, self._pp_send_specs, batch.num_tokens, padded_tokens=batch.num_tokens_after_padding
                )
                status = (batch.num_tokens, sp_rows)
            except (AttributeError, RuntimeError) as exc:
                status = str(exc)

        check = self._pp_send_check.start(status, sending=True) if self._pp_send_check is not None else None
        tensors: dict[str, Any]
        if isinstance(status, str):
            tensors = {_PP_STATUS: status}
        else:
            assert output is not None and self._pp_send_specs is not None
            tensors = output.tensors
            if check is not None:
                # Matching order for TP reconstruction without mutating the model output.
                tensors = {key: tensors[key] for key in self._pp_send_specs}
                tensors[_PP_STATUS] = status
        self._pp_send_work = get_pp_group().isend_tensor_dict(
            tensors, all_gather_group=None if enable_sp(self.vllm_config) else get_tp_group()
        )

        # Post the transfer before waiting. A queued sample_tokens must not
        # receive a broadcast from a stage that rejected this step.
        try:
            if check is not None:
                check()
            elif isinstance(status, str):
                raise RuntimeError(status)
        except RuntimeError:
            self.model_runner.execute_model_state = None
            raise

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

        with empty_cache_context, set_current_vllm_config(self.vllm_config):
            if self.vllm_config.model_config.enable_sleep_mode and not vllm_version_is("0.35.0"):
                # Runtime state must survive a weights-only reload.
                self.model_runner.load_model(
                    weights_allocation_context=context,
                    runtime_allocation_context=allocator.use_memory_pool(tag="runtime"),
                )
            else:
                with context:
                    self.model_runner.load_model()

        self._pp_recv_specs = _build_pp_recv_specs(self.model_runner)
        self._pp_send_specs = None
        self._pp_recv_check = self._pp_send_check = None
        if self.vllm_config.parallel_config.pipeline_parallel_size > 1:
            self._pp_send_specs = _get_pp_send_specs(self._pp_recv_specs)
            tp_size = get_tp_group().world_size
            if tp_size > 1:
                if self._pp_recv_specs is not None:
                    self._pp_recv_check = _PPRowCheck(tp_size)
                if self._pp_send_specs is not None:
                    self._pp_send_check = _PPRowCheck(tp_size)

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

    def compile_or_warm_up_model(self) -> CompilationTimes:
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
        if getattr(kernel_config, "enable_jit_warmup", True):
            from vllm.triton_utils import HAS_TRITON

            # Guard with HAS_TRITON: on platforms without Triton (such as
            # Ascend 310P) importing or running warmup_kernels crashes at
            # runtime, so the warmup must stay behind the capability gate.
            # An encoder-only worker builds the upstream MMEncoderModelRunner,
            # which has no supports_v2_triton_warmup(); default to not warming.
            supports_v2_triton_warmup = getattr(self.model_runner, "supports_v2_triton_warmup", None)
            if HAS_TRITON and supports_v2_triton_warmup is not None and supports_v2_triton_warmup():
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
                free_bytes = _min_free_bytes_across_ranks(torch.npu.mem_get_info()[0])
                original_max_num_tokens = self.model_runner.max_num_tokens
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
                    # The synthetic warmup requests share the runner's request-state
                    # pool with real ones. Their release goes through the upstream
                    # scheduler path and can leave slots behind (observed on a2
                    # dflash: the first real step asserted "No free indices").
                    # Dropping whatever is still registered keeps the pool usable;
                    # remove_request is a no-op for ids that are already gone.
                    req_states = getattr(self.model_runner, "req_states", None)
                    # Covers _warmup*, _context_warmup* and _v2_mixed_warmup*,
                    # the prefixes the upstream warmup helpers build.
                    warmup_req_id_prefixes = (
                        "_warmup",
                        "_context_warmup",
                        "_v2_mixed_warmup",
                    )
                    if req_states is not None:
                        registered = getattr(req_states, "req_id_to_index", None)
                        if isinstance(registered, dict):
                            for req_id in [
                                req_id for req_id in registered if req_id.startswith(warmup_req_id_prefixes)
                            ]:
                                try:
                                    req_states.remove_request(req_id)
                                except Exception:
                                    logger.warning(
                                        "Failed to release V2 warmup request slot %s.",
                                        req_id,
                                        exc_info=True,
                                    )

        npugraph_memory_bytes = 0
        if not self.model_config.enforce_eager:
            npugraph_memory_bytes = self.model_runner.capture_model()

        # Suggest an optimal --kv-cache-memory value for future runs.
        # Only emitted when we ran full profiling (kv_cache_memory_bytes was not
        # pre-specified) so that peak_activation_memory etc. are available.
        # Add graph memory once to the pre-capture total. Keep a 150 MiB buffer
        # because memory_profiling may slightly underestimate non-torch
        # allocations (ACL context, HCCL buffers, driver layer, etc.).
        if self.cache_config.kv_cache_memory_bytes is None and hasattr(self, "peak_activation_memory"):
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
        # Skip startup objects in cyclic collections during inference, as GPUWorker does.
        freeze_gc_heap()
        return CompilationTimes(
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

        configs = self.model_runner.get_kv_cache_layer_configs()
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
            self._record_kvpp_allocation({name: config.spec for name, config in configs.items()})
        if get_ascend_config().sparse_kv_offload_config.enabled:
            self.kv_cache_spec = {name: config.spec for name, config in configs.items()}
        return configs

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {name: config.spec for name, config in self.get_kv_cache_layer_configs().items()}

    def _record_kvpp_allocation(self, kv_cache_spec: dict[str, KVCacheSpec]) -> None:
        kvpp_rank = (
            get_pcp_group().rank_in_group * self.vllm_config.parallel_config.tensor_parallel_size
            + get_tp_group().rank_in_group
        )
        self._kvpp_cache_allocation_plan = create_kvpp_cache_allocation_plan(self.vllm_config, kv_cache_spec, kvpp_rank)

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

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate NPU KV cache with the specified kv_cache_config."""
        # EngineCore resolves these after planning the cache groups. Adopt the
        # final values before building worker attention metadata.
        kv_cache_layout = getattr(kv_cache_config, "kv_cache_layout", None)
        if isinstance(kv_cache_layout, str):
            record_kv_cache_layout(self.cache_config, kv_cache_layout)
        self.cache_config.hash_block_size = kv_cache_config.hash_block_size
        self.cache_config.cache_hit_alignment_tokens = kv_cache_config.cache_hit_alignment_tokens

        speculator = getattr(self.model_runner, "speculator", None)
        if speculator is not None:
            resolved_layout = getattr(self.cache_config, "kv_cache_layout", None)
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
        ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
        allocation_context = self._maybe_get_memory_pool_context(tag="kv_cache")
        with self._maybe_get_memory_pool_context(tag="runtime"):
            self.model_runner.initialize_kv_cache(
                kv_cache_config,
                kv_cache_allocation_context=allocation_context,
            )

        from vllm_ascend.worker.v2.kv_connector import maybe_wrap_c8_v_scale_connector

        maybe_wrap_c8_v_scale_connector(self.model_runner, kv_cache_config, self.vllm_config.kv_transfer_config)

        # MRV2's scheduler emits new_block_ids_to_zero whenever this flag is
        # set, so its worker-side consumer must use the same condition.
        should_init_kv_zeroer = kv_cache_config.needs_kv_cache_zeroing
        # Keep bookkeeping buffers outside the sleep-mode KV-cache pool so they
        # survive sleep/wake cycles.
        if should_init_kv_zeroer and hasattr(self.model_runner, "_init_kv_zero_meta"):
            self.model_runner._init_kv_zero_meta()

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
                **({} if vllm_version_is("0.35.0") else {"allow_skip_drafts": True}),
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
        self.model_runner.reload_weights(*args, **kwargs)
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
