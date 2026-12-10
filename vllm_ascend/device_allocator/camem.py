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
from collections.abc import Callable, Collection
from contextlib import contextmanager

import torch
from acl.rt import memcpy  # type: ignore # noqa: F401
from vllm.device_allocator import DEFERRABLE_TAGS, AllocationData, HandleType  # noqa: F401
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


# Marks tensors registered with aclrtHostRegisterV2; is_pinned() does not cover them.
_PINNED_HOST_BACKUP_ATTR = "_camem_host_registered"


# TODO: Use the upstream implementation once torch_npu provides the
# required memory-pool snapshot support.
def discardable_allocations(tensors: Collection[int]) -> set[int]:
    """Map parameter storages to allocation addresses, like upstream."""
    if not tensors:
        return set()
    return {
        allocation["address"]
        for allocation in torch.npu.memory_snapshot()
        if all(block["state"] == "inactive" or block["address"] in tensors for block in allocation["blocks"])
    }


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
    graphs_tag: str = "graphs"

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
        # Keep only live weights allocations; the snapshot covers every pool.
        discarded = {
            ptr
            for ptr in discardable_allocations(discardable)
            if ptr in self.pointer_to_data and self.pointer_to_data[ptr].tag == "weights"
        }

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

    def get_graph_pool_handle(self) -> tuple[int, int]:
        """Own a pluggable graph pool without entering use_mem_pool.

        NPUGraph capture enters the pool itself. Nesting use_mem_pool around
        it leaves an allocator capture active during graph-entry empty_cache.
        """
        pools = self.allocator_and_pools.setdefault(self.graphs_tag, [])
        if not pools:
            allocator = get_pluggable_allocator(self.python_malloc_callback, self.python_free_callback)
            pool = torch.npu.memory.MemPool(allocator._allocator)
            # Older torch-npu versions bind the custom allocator on first use.
            # Register it before capture, whose entry clears the default cache.
            with torch.npu.memory.use_mem_pool(pool):
                pass
            pools.append((pool, allocator))
        return pools[0][0].id

    @contextmanager
    def use_graph_memory(self):
        """Allocate persistent inputs in the existing graph pool before capture."""
        self.get_graph_pool_handle()
        previous = self.current_tag
        self.current_tag = self.graphs_tag
        try:
            with torch.npu.memory.use_mem_pool(self.allocator_and_pools[self.graphs_tag][0][0]):
                yield
        finally:
            self.current_tag = previous

    @contextmanager
    def capture_graph_memory(self):
        """Tag graph-capture allocations while preserving the previous tag."""
        pool = self.get_graph_pool_handle()
        previous = self.current_tag
        self.current_tag = self.graphs_tag
        # torch-npu versions with TLS-based pluggable allocation also need
        # the pool context alive during capture, without starting a second
        # allocation scope for the same graph pool.
        context = torch.npu.memory.MemPoolContext(self.allocator_and_pools[self.graphs_tag][0][0])
        try:
            yield pool
        finally:
            del context
            self.current_tag = previous

    def offload(self, tags: tuple[str, ...] | str) -> int:
        """Back up and unmap selected pools without disturbing other tags.

        Captured graphs retain their virtual addresses and Python objects.
        Their live allocation contents must survive sleep, unlike discarded
        weight/KV pools. A failed copy must never release the source mapping.
        """
        if isinstance(tags, str):
            tags = (tags,)
        selected = [(ptr, data) for ptr, data in self.pointer_to_data.items() if data.tag in tags]
        for _, data in selected:
            if data.is_asleep and data.cpu_backup_tensor is None:
                raise RuntimeError("Cannot offload an allocation whose contents were discarded.")
        for device in {data.handle[0] for _, data in selected if not data.is_asleep}:
            torch.npu.synchronize(device)
        released = 0
        for ptr, data in selected:
            if data.is_asleep:
                continue
            size = data.handle[1]
            backup = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
            result = memcpy(backup.data_ptr(), size, ptr, size, 2)
            if result != 0:
                raise RuntimeError(f"CANN pool backup failed with error {result}.")
            data.cpu_backup_tensor = backup
            unmap_and_release(data.handle)
            data.is_asleep = True
            released += size
        return released

    def discard(self, tags: tuple[str, ...] | str) -> None:
        """Discard mapped allocations with the given tags without CPU backup."""
        if isinstance(tags, str):
            tags = (tags,)

        discarded_bytes = 0
        has_policy_conflict = False
        for ptr, data in self.pointer_to_data.items():
            if data.tag not in tags:
                continue
            if data.is_asleep:
                if data.cpu_backup_tensor is not None:
                    has_policy_conflict = True
                continue
            torch.npu.synchronize(data.handle[0])
            self._put_to_sleep(ptr, data, offload=False)
            discarded_bytes += data.handle[1]

        logger.info("CaMemAllocator: discarded %.2f GiB for tags %s.", discarded_bytes / 1024**3, tags)
        if has_policy_conflict:
            logger.warning(
                "CaMemAllocator: discard cannot change the policy of "
                "already-asleep allocations; the existing policy was kept."
            )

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
        torch.npu.empty_cache()

        for ptr, data in self.pointer_to_data.items():
            if not data.is_asleep:
                continue
            if tags is None or data.tag in tags or data.tag not in (*DEFERRABLE_TAGS, self.graphs_tag):
                handle = data.handle
                create_and_map(handle)
                if data.cpu_backup_tensor is not None:
                    backup = data.cpu_backup_tensor
                    size_in_bytes = handle[1]
                    cpu_ptr = backup.data_ptr()
                    ACL_MEMCPY_HOST_TO_DEVICE = 1
                    if data.tag == self.graphs_tag:
                        result = memcpy(ptr, size_in_bytes, cpu_ptr, size_in_bytes, ACL_MEMCPY_HOST_TO_DEVICE)
                        if result != 0:
                            unmap_and_release(handle)
                            raise RuntimeError(f"CANN pool restore failed with error {result}.")
                        self._release_cpu_backup(backup)
                        data.cpu_backup_tensor = None
                    else:
                        dest_max = ptr + size_in_bytes * 2
                        memcpy(ptr, dest_max, cpu_ptr, size_in_bytes, ACL_MEMCPY_HOST_TO_DEVICE)
                data.is_asleep = False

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

        old_tag = self.current_tag
        self.current_tag = tag
        try:
            with use_memory_pool_with_allocator(self.python_malloc_callback, self.python_free_callback) as data:
                # start to hit another PyTorch bug in PyTorch 2.6,
                # possibly because of gc-related issue w.r.t. the allocator and
                # the memory pool.
                # to avoid the issue, we keep a reference of the data.
                # see https://github.com/pytorch/pytorch/issues/146431 .
                self.allocator_and_pools.setdefault(tag, []).append(data)
                yield
        finally:
            # PyTorch's bug, calling torch.cuda.empty_cache() will error
            # when using pluggable allocator, see
            # https://github.com/pytorch/pytorch/issues/145168 .
            # if we have some memory allocated and then freed,
            # the memory will not be released.
            # right now it is fine, because we only use this allocator
            # during weight loading and kv cache creation, where we only
            # allocate memory.
            # TODO: we need to find a way to release the memory,
            # i.e. calling torch.cuda.empty_cache()
            self.current_tag = old_tag

    def _trim(self, pool) -> None:
        raise NotImplementedError("CaMemAllocator._trim is not supported on Ascend.")

    def cudagraph_pool(self):
        raise NotImplementedError("CaMemAllocator.cudagraph_pool is not supported on Ascend.")
