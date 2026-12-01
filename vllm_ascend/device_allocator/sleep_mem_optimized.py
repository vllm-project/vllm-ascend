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

import gc
from collections.abc import Callable, MutableMapping
from dataclasses import fields
from functools import wraps
from threading import RLock
from typing import Any

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.device_allocator import DEFERRABLE_TAGS
from vllm.device_allocator.sleep_mode_backend import SleepModeBackend
from vllm.distributed.parallel_state import _groups, get_world_group, init_model_parallel_group
from vllm.logger import logger
from vllm.utils.mem_constants import GiB_bytes

from vllm_ascend.compilation import acl_graph
from vllm_ascend.device_allocator.camem import ACL_GRAPH_TAG, CaMemAllocator, check_native_free_error
from vllm_ascend.device_allocator.graph_reuse import SleepGraphReuse, release_aclgraph_pool
from vllm_ascend.device_allocator.sleep_mode_backend import CaMemBackend
from vllm_ascend.utils import SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME


def serialized_sleep_transition(method):
    """Serialize control RPCs, including allocator and buffer restoration."""

    @wraps(method)
    def wrapped(worker, *args, **kwargs):
        manager = getattr(worker, "sleep_wakeup_manager", None)
        if not isinstance(manager, SleepWakeupManager) or manager.graph_reuse is None:
            return method(worker, *args, **kwargs)
        with manager.transition_lock:
            try:
                return method(worker, *args, **kwargs)
            except Exception:
                manager.graph_reuse.state = "ERROR"
                raise

    return wrapped


def serialized_model_execution(method):
    """Drain enqueued work before sleep and reject work during partial wake."""

    @wraps(method)
    def wrapped(worker, *args, **kwargs):
        manager = getattr(worker, "sleep_wakeup_manager", None)
        if not isinstance(manager, SleepWakeupManager) or manager.graph_reuse is None:
            # Sleep pools also exist with reuse disabled. Do not instantiate
            # an allocator for ordinary workers, but never continue inference
            # after an existing pool's void deleter reported a terminal error.
            allocator = CaMemAllocator.instance
            if allocator is not None:
                check_native_free_error()
            result = method(worker, *args, **kwargs)
            if allocator is not None:
                check_native_free_error()
            return result
        with manager.transition_lock:
            if manager.graph_reuse.state != "READY":
                raise RuntimeError(f"Inference is unavailable during sleep graph state {manager.graph_reuse.state}")
            try:
                # A native void free callback reports terminal failures via a
                # sticky query instead of unwinding through tensor destruction.
                # No rank collective is added to the per-step hot path.
                check_native_free_error()
                result = method(worker, *args, **kwargs)
                check_native_free_error()
                return result
            except Exception:
                manager.graph_reuse.state = "ERROR"
                raise

    return wrapped


class SleepWakeupManager:
    def __init__(
        self,
        vllm_config: VllmConfig,
        worker: Any,
        model_runner_getter: Callable[[], Any],
        *,
        graph_reuse_enabled: bool = False,
    ):
        self.acl_graph = AclGraphSleepWakeupManager(vllm_config, model_runner_getter)
        self.hccl = HcclSleepWakeupManager(vllm_config, worker)
        self._model_runner_getter = model_runner_getter
        self.transition_lock = RLock()
        self.graph_reuse = SleepGraphReuse(vllm_config, model_runner_getter) if graph_reuse_enabled else None
        self._communicators_need_wake = False

    @staticmethod
    def _measure_memory_released(cleanup: Callable[[], None]) -> int:
        free_bytes_before_cleanup = torch.npu.mem_get_info()[0]
        cleanup()
        free_bytes_after_cleanup = torch.npu.mem_get_info()[0]
        return max(free_bytes_after_cleanup - free_bytes_before_cleanup, 0)

    def _discard_sleep_graphs(self) -> None:
        self.acl_graph.sleep()
        if self.graph_reuse is not None:
            gc.collect()
            self.graph_reuse.resource_owners = ()
        runner = self._model_runner_getter()
        manager = getattr(runner, "cudagraph_manager", None)
        if manager is not None:
            manager.hidden_states = None
            manager.aux_hidden_states = []
            manager.sleep_reuse_capture_ready = False
        release_aclgraph_pool(CaMemAllocator.get_instance())

    def shutdown(self) -> None:
        """Retire captured resources before the worker releases its tensors."""
        if self.graph_reuse is not None:
            self.graph_reuse.state = "CLOSED"
            self.graph_reuse.signature = None
        torch.npu.synchronize()
        self._discard_sleep_graphs()

    def sleep(
        self, level: int = 1, *, backend: SleepModeBackend | None = None, cleanup_communicators: bool = True
    ) -> None:
        model_runner = self._model_runner_getter()
        if self.graph_reuse is not None:
            if not isinstance(backend, CaMemBackend):
                raise RuntimeError("ACL graph offload requires the CaMem sleep backend")
            self._communicators_need_wake = False
            groups = tuple(self.hccl.iter_alive_group_coordinators())
            if not self.graph_reuse.prepare_sleep(level, groups):
                self._discard_sleep_graphs()
            if cleanup_communicators and not (self.graph_reuse.reusing or backend.preserves_communicators()):
                self.hccl.sleep()
                self._communicators_need_wake = True
            return
        free_bytes_before_cleanup = torch.npu.mem_get_info()[0]
        if model_runner.use_aclgraph:
            self.acl_graph.sleep()
        self.hccl.sleep()
        free_bytes_after_cleanup = torch.npu.mem_get_info()[0]
        free_mem = free_bytes_after_cleanup - free_bytes_before_cleanup
        logger.info(
            "Sleep mode released HCCL and attention workspace memory: %.3f GiB.",
            free_mem / GiB_bytes,
        )

    def restore_graph_resources(
        self, backend: SleepModeBackend, tags: list[str] | None, reregister_buffer: Callable[[], None]
    ) -> None:
        reuse = self.graph_reuse
        assert reuse is not None
        if not isinstance(backend, CaMemBackend):
            raise RuntimeError("ACL graph offload requires the CaMem sleep backend")
        final = reuse.complete_after(tags)
        with backend.staged_resume(final=final):
            restore_error = None
            try:
                if reuse.reusing:
                    # Restore ordinary memory first. An untagged wake requests
                    # all deferrable pools; runtime pools restore implicitly.
                    ordinary = DEFERRABLE_TAGS if tags is None else tags
                    backend.resume([tag for tag in ordinary if tag != ACL_GRAPH_TAG])
                    if final:
                        try:
                            backend.resume([ACL_GRAPH_TAG])
                        except RuntimeError:
                            check_native_free_error()
                            reuse.reason = "graph_pool_restore_failed"
                            reuse.signature = None
                else:
                    backend.resume(tags)
                if tags is None or "kv_cache" in tags:
                    reregister_buffer()
            except Exception as error:
                restore_error = error
                logger.exception("Sleep allocation restore failed on this rank")
            if not reuse.unanimous(restore_error is None):
                raise RuntimeError(
                    "Sleep allocation restore failed on at least one rank; restart all workers"
                ) from restore_error
            self.wakeup(tags)
            check_native_free_error()

    def wakeup(self, tags: list[str] | None = None) -> None:
        reuse = self.graph_reuse
        if reuse is not None:
            reuse.note_restored(tags)
            if self._communicators_need_wake:
                self.hccl.wakeup()
            if reuse.pending_tags:
                return
            if reuse.reusing and reuse.can_replay(tuple(self.hccl.iter_alive_group_coordinators())):
                reuse.finish(True)
                return
            if reuse.reusing:
                self._discard_sleep_graphs()
            self.acl_graph.wakeup(None)
            if self._communicators_need_wake:
                self.hccl.release_lifecycle_anchor()
                self._communicators_need_wake = False
            reuse.finish(False)
            return
        self.hccl.wakeup()
        model_runner = self._model_runner_getter()
        if model_runner.use_aclgraph:
            self.acl_graph.wakeup(tags)
        if tags is None or "kv_cache" in tags:
            # Keep the anchor alive until graph recapture is complete. For
            # staged level-2 wakeup, weights are restored first and recapture
            # happens only after the KV cache is restored.
            self.hccl.release_lifecycle_anchor()


class AclGraphSleepWakeupManager:
    def __init__(self, vllm_config: VllmConfig, model_runner_getter: Callable[[], Any]):
        self.vllm_config = vllm_config
        self._model_runner_getter = model_runner_getter

    @staticmethod
    def clear_attention_workspaces(params) -> None:
        if params is None:
            return
        for num_tokens in params.workspaces:
            params.workspaces[num_tokens] = None

    @classmethod
    def clear_all_attention_workspaces(cls) -> None:
        cls.clear_attention_workspaces(acl_graph._graph_params)
        cls.clear_attention_workspaces(acl_graph._draft_graph_params)
        cls.clear_attention_workspaces(acl_graph._draft_graph_prefill_params)

    @staticmethod
    def reset_graph_params(params) -> None:
        if params is None:
            return
        for graph_field in fields(params):
            attr_dict = getattr(params, graph_field.name, None)
            if not isinstance(attr_dict, MutableMapping):
                continue
            for num_tokens, value in attr_dict.items():
                if isinstance(value, list):
                    attr_dict[num_tokens] = []

    @classmethod
    def reset_all_graph_params(cls) -> None:
        cls.reset_graph_params(acl_graph._graph_params)
        cls.reset_graph_params(acl_graph._draft_graph_params)
        cls.reset_graph_params(acl_graph._draft_graph_prefill_params)
        for wrapper in list(acl_graph._acl_graph_wrappers):
            wrapper.concrete_aclgraph_entries.clear()
            wrapper.first_run_finished = False

    @staticmethod
    def reset_model_runner_graph_manager(model_runner: Any) -> None:
        manager = getattr(model_runner, "cudagraph_manager", None)
        if manager is None:
            return
        if hasattr(manager, "graphs"):
            manager.graphs.clear()
        if hasattr(manager, "_graphs_captured"):
            manager._graphs_captured = False

    def sleep(self) -> None:
        self.clear_all_attention_workspaces()
        self.reset_all_graph_params()
        self.reset_model_runner_graph_manager(self._model_runner_getter())

    def wakeup(self, tags: list[str] | None = None) -> None:
        if tags is not None and "kv_cache" not in tags:
            # Level-2 wakeup restores weights before external weight loading;
            # recapture graphs only after KV cache is restored.
            return
        model_runner = self._model_runner_getter()
        with set_current_vllm_config(self.vllm_config):
            model_runner.capture_model()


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
