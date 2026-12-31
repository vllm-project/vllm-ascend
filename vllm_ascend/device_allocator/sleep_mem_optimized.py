#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import _groups, get_world_group, init_model_parallel_group
from vllm.logger import logger
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

from vllm_ascend.compilation import acl_graph
from vllm_ascend.utils import SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME


class SleepWakeupManager:
    def __init__(self, vllm_config: VllmConfig, worker: Any, model_runner_getter: Callable[[], Any]):
        self.acl_graph = AclGraphSleepWakeupManager(vllm_config, model_runner_getter)
        self.hccl = HcclSleepWakeupManager(vllm_config, worker)
        self._model_runner_getter = model_runner_getter
        self._asleep = False
        # Set before any fallible cleanup so a partial teardown can still be
        # recovered through wakeup().
        self._hccl_needs_restore = False
        # Separate from _hccl_needs_restore: records that HCCL teardown
        # completed, so a sleep() retried after a half-finished attempt tears
        # HCCL down again instead of reusing the failed attempt.
        self._hccl_cleanup_done = False
        # Single source of truth for pool readiness in this sleep cycle.
        self._weights_ready = False
        self._kv_ready = False

    @staticmethod
    def _needs_graph_cleanup(model_runner: Any) -> bool:
        if getattr(model_runner, "use_aclgraph", False):
            return True
        # Encoder-only captures (cudagraph_mode=NONE, cudagraph_mm_encoder=True)
        # have use_aclgraph=False but still own graph managers.
        needs = getattr(model_runner, "needs_cudagraph_capture", None)
        return bool(callable(needs) and needs())

    def sleep(self) -> None:
        """Tear down extra-cleanup state for a sleep cycle.

        Recovery from a partial failure is worker-level: the executor records
        sleeping tags only after its sleep RPC succeeds, so the executor's
        wake_up() returns early and cannot recover this. Calling wakeup() on
        this manager directly (the worker-level recovery path) restores HCCL
        and recaptures graphs from the recorded state.
        """
        model_runner = self._model_runner_getter()
        # Mark the cycle active before any fallible cleanup so a partial
        # teardown is still recoverable through wakeup().
        self._asleep = True
        # Every sleep level unmaps the weights pool: level 1 backs the weights
        # up to CPU before unmapping them, level 2 discards them. Neither pool
        # is resident after sleep(), so a KV-only wake must never recapture
        # graphs over unmapped weights.
        self._weights_ready = False
        self._kv_ready = False
        free_bytes_before_cleanup = torch.npu.mem_get_info()[0]
        if self._needs_graph_cleanup(model_runner):
            # AclGraphSleepWakeupManager.sleep() is idempotent and skips
            # repeated graph cleanup once it is complete for this cycle.
            self.acl_graph.sleep()
        if not self._hccl_cleanup_done:
            # Record the attempted teardown before the call so wakeup() still
            # restores communicators if hccl.sleep() raises halfway. Cleanup
            # completion is tracked separately from the attempt itself.
            self._hccl_needs_restore = True
            self.hccl.sleep()
            self._hccl_cleanup_done = True
        free_bytes_after_cleanup = torch.npu.mem_get_info()[0]
        free_mem = free_bytes_after_cleanup - free_bytes_before_cleanup
        logger.info(
            "Sleep mode released HCCL and attention workspace memory: %.3f GiB.",
            free_mem / GiB_bytes,
        )

    def wakeup(self, tags: list[str] | None = None) -> bool:
        """Advance wake recovery for one wake call.

        Returns True once the whole sleep cycle is recovered: HCCL restored,
        both pools resident and any graph recapture completed. Callers clear
        their pending state from this result instead of from the wake tags.
        """
        if not self._asleep:
            logger.info("wakeup() called without a preceding sleep(); skipping wake recovery.")
            return False
        if tags is None:
            self._weights_ready = True
            self._kv_ready = True
        else:
            if "weights" in tags:
                self._weights_ready = True
            if "kv_cache" in tags:
                self._kv_ready = True
        if self._hccl_needs_restore:
            # If restore fails halfway, keep both flags recoverable: the next
            # wake retries hccl.wakeup() and the next sleep() re-runs teardown.
            self._hccl_cleanup_done = False
            self.hccl.wakeup()
            self._hccl_needs_restore = False
        # Pool readiness is tracked only here, so a raising hccl.wakeup()
        # cannot leave the graph manager on a stale ready set. Recapture runs
        # once both pools are resident regardless of wake order.
        if not (self._weights_ready and self._kv_ready):
            # Either pool is still suspended: no recapture this wake, and the
            # sleep cycle cannot complete yet.
            return False
        self.acl_graph.wakeup()
        # A non-raising acl_graph.wakeup() means recapture is complete (or was
        # never needed); a failure propagates and keeps the cycle recoverable.
        self.hccl.release_lifecycle_anchor()
        self._asleep = False
        self._weights_ready = False
        self._kv_ready = False
        return True


class AclGraphSleepWakeupManager:
    """Release and recapture ACL graphs for one sleep cycle.

    Pool readiness is tracked by SleepWakeupManager, which calls wakeup() only
    after both pools are resident.
    """

    _GRAPH_MANAGER_ATTRS = (
        "cudagraph_manager",
        "prefill_cudagraph_manager",
        "decode_cudagraph_manager",
        "query_cudagraph_manager",
    )

    def __init__(self, vllm_config: VllmConfig, model_runner_getter: Callable[[], Any]):
        self.vllm_config = vllm_config
        self._model_runner_getter = model_runner_getter
        self._needs_recapture = False
        self._cleanup_done = False

    @classmethod
    def reset_graph(cls) -> None:
        for wrapper in list(acl_graph._acl_graph_wrappers):
            wrapper.concrete_aclgraph_entries.clear()
            wrapper.first_run_finished = False

    @classmethod
    def _iter_graph_managers(cls, model_runner: Any):
        """Yield every manager that may own captured ACL graphs."""
        seen: set[int] = set()

        def add(manager: Any):
            if manager is None or id(manager) in seen:
                return None
            release = getattr(manager, "release_graphs", None)
            if callable(release):
                seen.add(id(manager))
                return manager
            clear = getattr(manager, "clear", None)
            # Only EncoderCudaGraphManager is released via clear(); never clear
            # an arbitrary object (e.g. a dict) because it has clear().
            if isinstance(manager, EncoderCudaGraphManager) and callable(clear):
                seen.add(id(manager))
                return manager
            logger.info("Skipping non-graph manager %s", type(manager).__name__)
            return None

        def visit(owner: Any):
            if owner is None:
                return
            for attr in cls._GRAPH_MANAGER_ATTRS:
                manager = add(getattr(owner, attr, None))
                if manager is not None:
                    yield manager

        yield from visit(model_runner)
        speculator = getattr(model_runner, "speculator", None)
        if speculator is not None:
            for attr in vars(speculator).values():
                if isinstance(attr, CudaGraphManager):
                    manager = add(attr)
                    if manager is not None:
                        yield manager
            yield from visit(speculator)
        model_state = getattr(model_runner, "model_state", None)
        yield from visit(getattr(model_state, "encoder_runner", None))

    @classmethod
    def _release_graph_manager(cls, manager: Any) -> None:
        release = getattr(manager, "release_graphs", None)
        if callable(release):
            logger.debug("Releasing graph manager %s via release_graphs()", type(manager).__name__)
            release()
            return
        # _iter_graph_managers() only admits EncoderCudaGraphManager without a
        # release_graphs() contract, so clear() is scoped to that type.
        logger.debug("Releasing graph manager %s via clear()", type(manager).__name__)
        manager.clear()

    @classmethod
    def reset_graph_manager(cls, model_runner: Any) -> None:
        for manager in cls._iter_graph_managers(model_runner):
            cls._release_graph_manager(manager)

    def _cleanup_graphs(self) -> None:
        """Release captured ACL graphs for the current cycle.

        ``_cleanup_done`` is set only after both resets succeed, so a failing
        reset keeps the flags saying graph cleanup still has to run.
        """
        model_runner = self._model_runner_getter()
        self.reset_graph()
        self.reset_graph_manager(model_runner)
        self._cleanup_done = True

    def sleep(self) -> None:
        if self._cleanup_done:
            return
        self._needs_recapture = True
        self._cleanup_graphs()

    def wakeup(self) -> None:
        if not self._needs_recapture:
            return
        if not self._cleanup_done:
            # A previous sleep() failed partway through graph teardown;
            # finish the cleanup before capturing again.
            self._cleanup_graphs()
        # Clear before capture so a rollback that raises leaves the flags
        # saying graph cleanup still needs to run on the next wake.
        self._cleanup_done = False
        try:
            with set_current_vllm_config(self.vllm_config):
                self._model_runner_getter().capture_model()
        except Exception:
            logger.exception("ACL graph recapture failed during wakeup(); rolling back partial graphs.")
            self._cleanup_graphs()
            raise
        self._needs_recapture = False


class HcclSleepWakeupManager:
    def __init__(self, vllm_config: VllmConfig, worker: Any):
        self.vllm_config = vllm_config
        self.worker = worker
        self._lifecycle_anchor_group: Any | None = None
        self._skip_hccl_cleanup_for_cycle = False

    @staticmethod
    def iter_alive_group_coordinators():
        seen: set[int] = set()
        for group_ref in list(_groups.values()):
            group = group_ref()
            if group is None or id(group) in seen:
                continue
            seen.add(id(group))
            yield group

    def _ensure_lifecycle_anchor(self) -> bool:
        """Create and physically initialize the HCCL sleep anchor.

        HCCL process-group creation can be lazy. Running a device barrier is
        therefore required before treating the group as a lifecycle anchor.
        The coordinator is registered with vLLM's normal distributed
        lifecycle. Its HCCL communicator is restored once per sleep cycle and
        released after business groups and ACL graphs are restored. Single-rank
        processes skip the anchor: there is no multi-rank HCCL control plane
        to keep alive.
        """
        try:
            if torch.distributed.get_world_size() <= 1:
                return False
            if self._lifecycle_anchor_group is None:
                world_size = torch.distributed.get_world_size()
                ranks = list(range(world_size))
                self._lifecycle_anchor_group = init_model_parallel_group(
                    [ranks],
                    get_world_group().local_rank,
                    "hccl",
                    use_device_communicator=False,
                    group_name=SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME,
                )

            device_group = getattr(self._lifecycle_anchor_group, "device_group", None)
            if device_group is None:
                if not self._lifecycle_anchor_group.restore_hccl():
                    raise RuntimeError("failed to restore the HCCL lifecycle anchor")
                device_group = getattr(self._lifecycle_anchor_group, "device_group", None)

            torch.distributed.barrier(
                group=device_group,
                device_ids=[torch.npu.current_device()],
            )
            return True
        except Exception:
            logger.exception(
                "Failed to initialize the HCCL sleep lifecycle anchor; sleep_hccl_policy=skip for this sleep cycle."
            )
            return False

    def release_lifecycle_anchor(self) -> bool:
        """Release the temporary anchor after business groups and graphs recover."""
        anchor_group = self._lifecycle_anchor_group
        device_group = getattr(anchor_group, "device_group", None)
        if anchor_group is None or device_group is None:
            return False

        # All ranks must finish recapture before the collective anchor is
        # destroyed. The coordinator remains registered and is restored on the
        # next sleep cycle instead of creating another group with the same name.
        torch.distributed.barrier(
            group=device_group,
            device_ids=[torch.npu.current_device()],
        )
        destroyed = anchor_group.destroy_hccl()
        if destroyed:
            logger.info(
                "Released HCCL sleep lifecycle anchor '%s' after wake-up recovery.",
                SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME,
            )
        return destroyed

    def destroy_hccl(self) -> int:
        groups = list(self.iter_alive_group_coordinators())
        self._skip_hccl_cleanup_for_cycle = False
        if not self._ensure_lifecycle_anchor():
            self._skip_hccl_cleanup_for_cycle = True
            return 0

        if not self.prepare_moe_hccl_teardown():
            self._skip_hccl_cleanup_for_cycle = True
            return 0

        num_destroyed = 0
        for group in groups:
            if group is self._lifecycle_anchor_group:
                continue
            if group.destroy_hccl():
                num_destroyed += 1
        return num_destroyed

    def restore_hccl(self) -> int:
        if self._skip_hccl_cleanup_for_cycle:
            self._skip_hccl_cleanup_for_cycle = False
            return 0

        num_restored = 0
        for group in self.iter_alive_group_coordinators():
            if group is self._lifecycle_anchor_group:
                continue
            if group.restore_hccl():
                num_restored += 1
        return num_restored

    @staticmethod
    def refresh_moe_hccl_groups() -> None:
        from vllm_ascend.ops.fused_moe.moe_comm_method import _MoECommMethods

        for comm_method in _MoECommMethods.values():
            dispatcher = getattr(comm_method, "token_dispatcher", None)
            refresh_fn = getattr(dispatcher, "refresh_hccl_group", None)
            if callable(refresh_fn):
                refresh_fn()

    @staticmethod
    def prepare_moe_hccl_teardown() -> bool:
        """Prepare MoE resources before their HCCL groups are destroyed."""
        from vllm_ascend.ops.fused_moe.moe_comm_method import _MoECommMethods

        try:
            for comm_method in _MoECommMethods.values():
                prepare_fn = getattr(comm_method, "prepare_hccl_teardown", None)
                if callable(prepare_fn):
                    prepare_fn()
            return True
        except Exception:
            logger.exception(
                "Failed to prepare MoE state for HCCL teardown; skipping HCCL cleanup for this sleep cycle."
            )
            return False

    @staticmethod
    def refresh_moe_hccl_runtime_state() -> None:
        """Refresh MoE runtime resources after HCCL groups are restored."""
        from vllm_ascend.ops.fused_moe.moe_comm_method import _MoECommMethods

        for comm_method in _MoECommMethods.values():
            refresh_fn = getattr(comm_method, "refresh_hccl_runtime_state", None)
            if callable(refresh_fn):
                refresh_fn()

    def sleep(self) -> None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            for handle in getattr(self.worker, "_pp_send_work", []):
                handle.wait()
            self.worker._pp_send_work = []
            torch.npu.synchronize()
            num_destroyed = self.destroy_hccl()
            if num_destroyed > 0:
                logger.info("Destroyed %d HCCL process groups for sleep mode.", num_destroyed)

    def wakeup(self) -> None:
        with set_current_vllm_config(self.vllm_config):
            num_restored = self.restore_hccl()
            self.refresh_moe_hccl_groups()
            self.refresh_moe_hccl_runtime_state()
        logger.info("Restored %d HCCL process groups after sleep mode.", num_restored)
