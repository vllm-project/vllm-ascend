#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
# CANN-mem-based pytorch pluggable allocator to implement sleep mode.
#
import atexit
import gc
import mmap
import os
import threading
from collections.abc import Callable, Collection
from contextlib import contextmanager

import torch
from acl.rt import memcpy  # type: ignore # noqa: F401
from vllm.device_allocator import (  # noqa: F401
    DEFERRABLE_TAGS,
    AllocationData,
    HandleType,
    discardable_allocations,
)
from vllm.device_allocator.cumem import CuMemAllocator
from vllm.logger import logger
from vllm.utils.system_utils import find_loaded_library

camem_available = False
try:
    from vllm_ascend.vllm_ascend_C import (  # type: ignore # noqa: F401
        init_module,
        python_create_and_map,
        python_unmap_and_release,
    )

    lib_name = find_loaded_library("vllm_ascend_C")
    camem_available = True
except ImportError as e:
    logger.warning("Failed to import vllm_ascend_C:%s. Sleep mode will be disabled. ", e)
    init_module = None
    python_create_and_map = None
    python_unmap_and_release = None
    lib_name = None


def create_and_map(allocation_handle: HandleType) -> None:
    python_create_and_map(*allocation_handle)


def unmap_and_release(allocation_handle: HandleType) -> None:
    python_unmap_and_release(*allocation_handle)


def _noop_empty_cache(*args, **kwargs) -> None:
    """Drop-in replacement for empty_cache() while a CaMem pool is active."""


# Marks tensors registered with aclrtHostRegisterV2; is_pinned() does not cover them.
_PINNED_HOST_BACKUP_ATTR = "_camem_host_registered"

# Serializes pool context bookkeeping (active tags and empty_cache hook state).
_POOL_CONTEXT_LOCK = threading.Lock()


def get_pluggable_allocator(
    python_malloc_fn: Callable[[HandleType], None],
    python_free_func: Callable[[int], HandleType],
) -> torch.npu.memory.NPUPluggableAllocator:
    init_module(python_malloc_fn, python_free_func)
    new_alloc = torch.npu.memory.NPUPluggableAllocator(lib_name, "my_malloc", "my_free")
    return new_alloc


@contextmanager
def use_memory_pool_with_allocator(
    python_malloc_fn: Callable[[HandleType], None],
    python_free_func: Callable[[int], HandleType],
):
    new_alloc = get_pluggable_allocator(python_malloc_fn, python_free_func)
    mem_pool = torch.npu.memory.MemPool(new_alloc._allocator)
    with torch.npu.memory.use_mem_pool(mem_pool):
        yield mem_pool, new_alloc


class CaMemAllocator(CuMemAllocator):
    """
    A singleton class that manages a memory pool for CANN tensors.
    The memory in this pool can be offloaded or discarded when the
    allocator sleeps.
    Inside the `use_memory_pool(tag)` context, all tensors created will
    be allocated in the memory pool, and has the same tag as the
    tag passed to the context.
    When we call `sleep`, all tensors with the specified tag will be
    offloaded to CPU memory, and the rest of the tensors will be discarded.
    When we call `wake_up`, all tensors that are previously offloaded
    will be loaded back to GPU memory, and the rest of the tensors will
    have empty memory.
    Why it needs to be a singleton?
    When allocated tensors are garbage collected, PyTorch will call
    the free callback, which will call the `python_free_callback` method.
    The C-extension uses a global variable to store the function of an
    instance of this class. If we create multiple instances of this class,
    the global variable will be overwritten and the free callback will
    not work as expected.
    """

    instance = None
    default_tag: str = "default"

    @staticmethod
    def get_instance() -> "CaMemAllocator":
        """
        CaMemAllocator is a singleton class.
        We cannot call the constructor directly.
        Call this method to get the instance.
        """
        assert camem_available, "camem allocator is not available"
        if CaMemAllocator.instance is None:
            CaMemAllocator.instance = CaMemAllocator()
            # Ensure MemPool/allocator wrappers are released before interpreter
            # finalization tears down PyTorch allocator internals.
            atexit.register(CaMemAllocator._shutdown_singleton)
        return CaMemAllocator.instance

    @staticmethod
    def _shutdown_singleton() -> None:
        instance = CaMemAllocator.instance
        if instance is None:
            return
        try:
            instance.release_pools()
        except Exception:
            logger.exception("CaMemAllocator singleton shutdown failed")

    def __init__(self):
        conf = os.environ.get("PYTORCH_NPU_ALLOC_CONF", "")
        assert "expandable_segments:True" not in conf, (
            "Expandable segments are not compatible with memory pool. "
            "Please track https://github.com/pytorch/pytorch/issues/147851 "
            "for the latest updates."
        )
        super().__init__()
        self.current_tag: str = CaMemAllocator.default_tag
        self._pool_base_tag: str = self.current_tag
        self._active_pool_contexts: list[tuple[object, str, int]] = []
        self._active_pools: set[int] = set()
        self._empty_cache_originals: dict[tuple[int, str], tuple[object, str, object]] = {}

    @staticmethod
    def _create_cpu_backup(size_in_bytes: int) -> torch.Tensor:
        backup = torch.frombuffer(mmap.mmap(-1, size_in_bytes, flags=mmap.MAP_PRIVATE), dtype=torch.uint8)
        try:
            torch.ops._C_ascend.register_pinned_host_mmap(backup)
        except Exception as exc:
            logger.warning_once(
                "aclrtHostRegisterV2 failed for a CaMem CPU backup; sleep mode host "
                "backups fall back to pageable memory: %s",
                str(exc),
            )
        else:
            setattr(backup, _PINNED_HOST_BACKUP_ATTR, True)
        return backup

    @staticmethod
    def _release_cpu_backup(backup: torch.Tensor) -> None:
        if getattr(backup, _PINNED_HOST_BACKUP_ATTR, False):
            setattr(backup, _PINNED_HOST_BACKUP_ATTR, False)
            try:
                torch.ops._C_ascend.unregister_pinned_host_mmap(backup)
            except Exception as exc:
                logger.warning_once("aclrtHostUnregister failed for a CaMem CPU backup: %s", str(exc))

    def _python_free_callback(self, ptr: int) -> HandleType:
        """Internal method to look up the allocation data
        when memory is freed in the memory pool.
        """
        data = self.pointer_to_data.pop(ptr)
        if data.cpu_backup_tensor is not None:
            self._release_cpu_backup(data.cpu_backup_tensor)
            data.cpu_backup_tensor = None
        # Drain pending kernels before the C extension's aclrtUnmapMem.
        # The pluggable allocator path doesn't defer reclaim like the
        # regular caching allocator, so without this, in-flight work
        # (e.g. quant helpers' transient tensors during weight loading)
        # races the unmap and surfaces as ACL error.
        torch.npu.synchronize(data.handle[0])
        logger.debug(
            "Freed %s bytes for %s with address %s from camem allocator",
            data.handle[1],
            data.tag,
            ptr,
        )
        return data.handle

    def sleep(
        self,
        offload_tags: tuple[str, ...] | str | None = None,
        discardable: Collection[int] = (),
    ) -> None:
        """
        Put the allocator in sleep mode.
        All data in the memory allocation with the specified tag will be
        offloaded to CPU memory, and others will be discarded.
        :param offload_tags: The tags of the memory allocation that will be
            offloaded. The rest of the memory allocation will be discarded.
        """
        if offload_tags is None:
            # by default, allocated tensors are offloaded
            # when the allocator sleeps
            offload_tags = (CaMemAllocator.default_tag,)
        elif isinstance(offload_tags, str):
            offload_tags = (offload_tags,)

        assert isinstance(offload_tags, tuple)

        # Workaround for verl v0.8.0: synchronize pending NPU work before
        # unmapping tensor memory. The exact root cause is unclear, but this
        # avoids rtMemcpy errors observed when releasing the mappings too early.
        torch.npu.synchronize()

        total_bytes = 0
        backup_bytes = 0
        has_policy_conflict = False
        discarded = discardable_allocations(self.allocator_and_pools, discardable)

        for ptr, data in self.pointer_to_data.items():
            offload = data.tag in offload_tags and ptr not in discarded
            if data.is_asleep:
                if offload != (data.cpu_backup_tensor is not None):
                    has_policy_conflict = True
                continue
            total_bytes += data.handle[1]
            if offload:
                backup_bytes += data.handle[1]
            self._put_to_sleep(ptr, data, offload)

        logger.info(
            "CaMemAllocator: sleep freed %.2f GiB memory in total, of which "
            "%.2f GiB is backed up in CPU and the rest %.2f GiB is discarded "
            "directly.",
            total_bytes / 1024**3,
            backup_bytes / 1024**3,
            (total_bytes - backup_bytes) / 1024**3,
        )

        if has_policy_conflict:
            logger.warning(
                "CaMemAllocator: sleep cannot change the policy of "
                "already-asleep allocations; the existing policy was kept."
            )

        gc.collect()
        torch.npu.empty_cache()

    def _put_to_sleep(self, ptr: int, data: AllocationData, offload: bool) -> None:
        if offload:
            if data.cpu_backup_tensor is None:
                data.cpu_backup_tensor = self._create_cpu_backup(data.handle[1])
            size_in_bytes = data.handle[1]
            cpu_ptr = data.cpu_backup_tensor.data_ptr()
            ACL_MEMCPY_DEVICE_TO_HOST = 2
            dest_max = cpu_ptr + size_in_bytes * 2
            memcpy(cpu_ptr, dest_max, ptr, size_in_bytes, ACL_MEMCPY_DEVICE_TO_HOST)
        elif data.cpu_backup_tensor is not None:
            self._release_cpu_backup(data.cpu_backup_tensor)
            data.cpu_backup_tensor = None
        try:
            unmap_and_release(data.handle)
        finally:
            data.is_asleep = True

    def wake_up(self, tags: list[str] | None = None) -> None:
        """
        Wake up the allocator from sleep mode.
        All data that is previously offloaded will be loaded back to GPU
        memory, and the rest of the data will have empty memory."""
        gc.collect()
        torch.accelerator.empty_cache()

        for ptr, data in self.pointer_to_data.items():
            if not data.is_asleep:
                continue
            if tags is None or data.tag in tags or data.tag not in DEFERRABLE_TAGS:
                handle = data.handle
                create_and_map(handle)
                data.is_asleep = False
                if data.cpu_backup_tensor is not None:
                    size_in_bytes = handle[1]
                    cpu_ptr = data.cpu_backup_tensor.data_ptr()
                    ACL_MEMCPY_HOST_TO_DEVICE = 1
                    dest_max = ptr + size_in_bytes * 2
                    memcpy(ptr, dest_max, cpu_ptr, size_in_bytes, ACL_MEMCPY_HOST_TO_DEVICE)

    @contextmanager
    def use_memory_pool(self, tag: str | None = None):
        """
        A context manager to use the memory pool.
        All memory allocation created inside the context will be allocated
        in the memory pool, and has the specified tag.
        :param tag: The tag of the memory allocation. If None, the default tag
            will be used.
        """
        if tag is None:
            tag = CaMemAllocator.default_tag

        assert isinstance(tag, str)

        old_tag, token = self._enter_pool_context(tag)
        try:
            if tag != old_tag:
                # Older pools of this tag are never reused, but a pool that is
                # still open by an outer context must not be trimmed.
                with _POOL_CONTEXT_LOCK:
                    active_pools = set(self._active_pools)
                for pool, _ in self.allocator_and_pools.get(tag, []):
                    if id(pool) not in active_pools:
                        self._trim(pool)
            with use_memory_pool_with_allocator(self.python_malloc_callback, self.python_free_callback) as data:
                with _POOL_CONTEXT_LOCK:
                    self._active_pools.add(id(data[0]))
                try:
                    # Keep the pool alive for tensors whose lifetimes outlast this
                    # context; see https://github.com/pytorch/pytorch/issues/146431 .
                    self.allocator_and_pools.setdefault(tag, []).append(data)
                    yield
                    # Pluggable allocators do not release free blocks on
                    # empty_cache(); trim the pool explicitly.
                    self._trim(data[0])
                finally:
                    with _POOL_CONTEXT_LOCK:
                        self._active_pools.discard(id(data[0]))
        finally:
            self._exit_pool_context(token)

    def _enter_pool_context(self, tag: str) -> tuple[str, object]:
        """Enter a pool context and return (previous tag, token).

        Pool contexts may nest on the same thread (vLLM enters ``runtime`` and
        then ``kv_cache`` during KV-cache init) and must exit in reverse order.
        Cross-thread overlap is rejected: the allocation callback reads one
        process-wide ``current_tag``, so a second thread entering a pool would
        relabel the first thread's allocations.
        """
        thread_id = threading.get_ident()
        with _POOL_CONTEXT_LOCK:
            active = self._active_pool_contexts
            if active and active[0][2] != thread_id:
                raise RuntimeError(
                    "CaMemAllocator.use_memory_pool() cannot be entered from another thread while a "
                    f"pool context is active (owner thread: {active[0][2]}, current thread: {thread_id})."
                )
            previous_tag = self.current_tag
            if not active:
                self._pool_base_tag = previous_tag
                self._empty_cache_originals = {
                    (id(module), name): (module, name, getattr(module, name))
                    for module, name in self._empty_cache_targets()
                }
                for module, name in self._empty_cache_targets():
                    setattr(module, name, _noop_empty_cache)
            token = object()
            active.append((token, tag, thread_id))
            self.current_tag = tag
            return previous_tag, token

    def _exit_pool_context(self, token: object) -> None:
        with _POOL_CONTEXT_LOCK:
            active = self._active_pool_contexts
            for index, (entry_token, _tag, _thread) in enumerate(active):
                if entry_token is token:
                    active.pop(index)
                    break
            else:
                return
            if active:
                self.current_tag = active[-1][1]
            else:
                self.current_tag = self._pool_base_tag
                for module, name, original in self._empty_cache_originals.values():
                    setattr(module, name, original)
                self._empty_cache_originals = {}
            if index != len(active):
                raise RuntimeError(
                    "CaMemAllocator.use_memory_pool() contexts must exit in reverse order of entry."
                )

    @staticmethod
    def _empty_cache_targets():
        # vLLM main calls torch.accelerator.empty_cache() directly, and its
        # torch 2.13 implementation goes to C++ without touching the
        # torch.npu/cuda Python functions, so it needs its own entry.
        # transfer_to_npu also exposes *.memory.empty_cache as separate
        # bound aliases; replacing the top-level attribute does not update them.
        targets = []
        for module_name in ("npu", "cuda", "accelerator"):
            module = getattr(torch, module_name, None)
            if module is None:
                continue
            if hasattr(module, "empty_cache"):
                targets.append((module, "empty_cache"))
            memory = getattr(module, "memory", None)
            if memory is not None and hasattr(memory, "empty_cache"):
                targets.append((memory, "empty_cache"))
        return targets

    def _trim(self, pool) -> None:
        for allocation in pool.snapshot():
            data = self.pointer_to_data.get(allocation["address"])
            if allocation["allocated_size"] == 0 and data and not data.is_asleep:
                unmap_and_release(self._python_free_callback(allocation["address"]))

    def cudagraph_pool(self):
        raise NotImplementedError("CaMemAllocator.cudagraph_pool is not supported on Ascend.")
