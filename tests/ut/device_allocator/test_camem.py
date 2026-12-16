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

import gc
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from tests.ut.base import PytestBase
from vllm_ascend.device_allocator import camem as camem_module
from vllm_ascend.device_allocator.camem import (
    AllocationData,
    CaMemAllocator,
    create_and_map,
    get_pluggable_allocator,
    unmap_and_release,
)


def dummy_malloc(args):
    pass


def dummy_free(ptr):
    return (0, 0, 0, 0)


class TestCaMem(PytestBase):
    @pytest.fixture(autouse=True)
    def _camem_available(self):
        # get_instance() asserts camem_available, but CPU UTs can run without
        # the vllm_ascend_C extension.
        with patch("vllm_ascend.device_allocator.camem.camem_available", True):
            yield

    @pytest.fixture(autouse=True)
    def _pageable_cpu_backups(self, monkeypatch):
        # CPU UTs must not call aclrtHostRegisterV2; pinning tests opt back in.
        self._real_ascend_ops = getattr(torch.ops, "_C_ascend", None)
        ops = SimpleNamespace(
            register_pinned_host_mmap=Mock(),
            unregister_pinned_host_mmap=Mock(),
        )
        monkeypatch.setattr(camem_module.torch, "ops", SimpleNamespace(_C_ascend=ops))

    @pytest.fixture
    def _npu_camem_allocator(self, monkeypatch):
        if not torch.npu.is_available() or camem_module.python_create_and_map is None:
            pytest.skip("requires an Ascend NPU and the CaMem extension")

        torch.npu.set_device(0)
        allocator = CaMemAllocator.get_instance()
        monkeypatch.setattr(allocator, "pointer_to_data", {})
        monkeypatch.setattr(allocator, "allocator_and_pools", {})
        yield allocator

        if any(data.is_asleep for data in allocator.pointer_to_data.values()):
            allocator.wake_up()
        gc.collect()
        torch.npu.synchronize()
        allocator.release_pools()

    @pytest.mark.parametrize(
        "handle",
        [
            (1, 2, 3),
            ("device", 99),
            (None,),
        ],
    )
    def test_create_and_map_calls_python_create_and_map(self, handle):
        with patch("vllm_ascend.device_allocator.camem.python_create_and_map") as mock_create:
            create_and_map(handle)
            mock_create.assert_called_once_with(*handle)

    @pytest.mark.parametrize(
        "handle",
        [
            (42, "bar"),
            ("foo",),
        ],
    )
    def test_unmap_and_release_calls_python_unmap_and_release(self, handle):
        with patch("vllm_ascend.device_allocator.camem.python_unmap_and_release") as mock_release:
            unmap_and_release(handle)
            mock_release.assert_called_once_with(*handle)

    @patch("vllm_ascend.device_allocator.camem.init_module")
    @patch("vllm_ascend.device_allocator.camem.torch.npu.memory.NPUPluggableAllocator")
    def test_get_pluggable_allocator(self, mock_allocator_class, mock_init_module):
        mock_allocator_instance = MagicMock()
        mock_allocator_class.return_value = mock_allocator_instance

        def side_effect_malloc_and_free(malloc_fn, free_fn):
            malloc_fn((1, 2, 3))
            free_fn(123)

        mock_init_module.side_effect = side_effect_malloc_and_free

        allocator = get_pluggable_allocator(dummy_malloc, dummy_free)
        mock_init_module.assert_called_once_with(dummy_malloc, dummy_free)
        assert allocator == mock_allocator_instance

    def test_singleton_behavior(self):
        instance1 = CaMemAllocator.get_instance()
        instance2 = CaMemAllocator.get_instance()
        assert instance1 is instance2

    def test_release_pools_clears_all_tags(self, monkeypatch):
        allocator = CaMemAllocator.get_instance()
        pools = {
            "weights": [(MagicMock(name="weights_pool"), MagicMock(name="weights_allocator"))],
            "kv_cache": [(MagicMock(name="kv_pool"), MagicMock(name="kv_allocator"))],
        }
        monkeypatch.setattr(allocator, "allocator_and_pools", pools)

        allocator.release_pools()
        assert allocator.allocator_and_pools == {}

        # Cleanup is safe to call repeatedly, including during shutdown.
        allocator.release_pools()

    def test_shutdown_singleton_releases_pools(self, monkeypatch):
        allocator = MagicMock()
        monkeypatch.setattr(CaMemAllocator, "instance", allocator)

        CaMemAllocator._shutdown_singleton()

        allocator.release_pools.assert_called_once_with()

    def test_discard_tags(self, _npu_camem_allocator):
        allocator = _npu_camem_allocator

        def mapped_bytes():
            return sum(data.handle[1] for data in allocator.pointer_to_data.values() if not data.is_asleep)

        with allocator.use_memory_pool("weights"):
            weights = torch.ones(1024, 1024, device="npu")

        with allocator.use_memory_pool("kv_cache"):
            kv_cache = torch.ones(512, 512, device="npu")

        mapped_before = mapped_bytes()
        allocator.discard("kv_cache")
        mapped_after_discard = mapped_bytes()
        assert mapped_before - mapped_after_discard >= kv_cache.nbytes
        assert mapped_after_discard >= weights.nbytes
        assert torch.allclose(weights, torch.ones_like(weights))

        allocator.wake_up()
        assert kv_cache.shape == (512, 512)

        allocator.sleep(offload_tags="weights")
        allocator.wake_up()
        assert torch.allclose(weights, torch.ones_like(weights))

    def test_sleep_with_only_weights_asleep(self, _npu_camem_allocator):
        allocator = _npu_camem_allocator
        with allocator.use_memory_pool("weights"):
            weights = torch.ones(1024, 1024, device="npu")
        with allocator.use_memory_pool("kv_cache"):
            kv_cache = torch.ones(512, 512, device="npu")

        allocator.sleep(offload_tags="weights")
        assert all(data.is_asleep for data in allocator.pointer_to_data.values())
        weights_backup = next(
            data.cpu_backup_tensor for data in allocator.pointer_to_data.values() if data.tag == "weights"
        )
        assert weights_backup is not None

        allocator.wake_up(tags=["kv_cache"])
        assert all(data.is_asleep for data in allocator.pointer_to_data.values() if data.tag == "weights")
        assert all(not data.is_asleep for data in allocator.pointer_to_data.values() if data.tag == "kv_cache")

        allocator.sleep(offload_tags="weights")
        assert all(data.is_asleep for data in allocator.pointer_to_data.values())
        assert (
            next(data.cpu_backup_tensor for data in allocator.pointer_to_data.values() if data.tag == "weights")
            is weights_backup
        )
        allocator.wake_up(tags=["weights"])
        assert all(not data.is_asleep for data in allocator.pointer_to_data.values() if data.tag == "weights")
        assert torch.allclose(weights, torch.ones_like(weights))
        assert all(data.is_asleep for data in allocator.pointer_to_data.values() if data.tag == "kv_cache")

        allocator.wake_up(tags=["kv_cache"])
        assert all(not data.is_asleep for data in allocator.pointer_to_data.values())
        assert kv_cache.shape == (512, 512)

    @pytest.mark.parametrize("tag", ["workspace", None], ids=["workspace", "default"])
    def test_selective_wake_restores_requested_tags(self, _npu_camem_allocator, tag):
        allocator = _npu_camem_allocator
        internal_tag = tag or allocator.default_tag
        with allocator.use_memory_pool(tag):
            internal = torch.empty(16 << 20, dtype=torch.uint8, device="npu")
        with allocator.use_memory_pool("kv_cache"):
            kv_cache = torch.empty(32 << 20, dtype=torch.uint8, device="npu")

        allocator.sleep(offload_tags=())
        assert all(data.is_asleep for data in allocator.pointer_to_data.values())

        allocator.wake_up(tags=[internal_tag])
        assert all(not data.is_asleep for data in allocator.pointer_to_data.values() if data.tag == internal_tag)
        assert all(data.is_asleep for data in allocator.pointer_to_data.values() if data.tag == "kv_cache")
        mapped_internal_bytes = sum(
            data.handle[1]
            for data in allocator.pointer_to_data.values()
            if not data.is_asleep and data.tag == internal_tag
        )
        assert mapped_internal_bytes >= internal.nbytes

        allocator.wake_up(tags=["kv_cache"])
        assert all(not data.is_asleep for data in allocator.pointer_to_data.values())
        assert kv_cache.numel() == 32 << 20

    @patch("vllm_ascend.device_allocator.camem.unmap_and_release")
    def test_trim_releases_idle_pool_segments(self, mock_unmap, _npu_camem_allocator):
        allocator = _npu_camem_allocator
        data = AllocationData((1, 10, 1000, 0), "weights")
        allocator.pointer_to_data = {1000: data}
        allocator._python_free_callback = Mock(return_value=data.handle)
        pool = MagicMock()
        pool.snapshot.return_value = [{"address": 1000, "allocated_size": 0}]

        allocator._trim(pool)

        mock_unmap.assert_called_once_with(data.handle)

    def test_trim_real_pool_release_after_idle_allocation(self, _npu_camem_allocator):
        allocator = _npu_camem_allocator
        with allocator.use_memory_pool("trim_real"):
            tensor = torch.empty(4096, dtype=torch.uint8, device="npu")
            ptr = tensor.data_ptr()
            del tensor
            gc.collect()

        # Exiting the context trims the now-idle segment. Dropping the pool
        # must not invoke a second my_free callback for the trimmed handle.
        assert ptr not in allocator.pointer_to_data
        allocator.release_pools()

    @patch("vllm_ascend.device_allocator.camem.torch.cuda.synchronize")
    @patch("vllm_ascend.device_allocator.camem.torch.npu.synchronize")
    def test_python_malloc_and_free_callback(self, mock_npu_sync, mock_cuda_sync):
        allocator = CaMemAllocator.get_instance()

        # mock allocation_handle
        handle = (1, 100, 1234, 0)
        allocator.current_tag = "test_tag"

        allocator.python_malloc_callback(handle)
        # check pointer_to_data store data
        ptr = handle[2]
        assert ptr in allocator.pointer_to_data
        data = allocator.pointer_to_data[ptr]
        assert data.handle == handle
        assert data.tag == "test_tag"

        # check free callback with cpu_backup_tensor
        data.cpu_backup_tensor = torch.zeros(1)
        result_handle = allocator.python_free_callback(ptr)
        assert result_handle == handle
        mock_npu_sync.assert_called_once_with(handle[0])
        mock_cuda_sync.assert_not_called()
        assert ptr not in allocator.pointer_to_data
        assert data.cpu_backup_tensor is None

    @patch("vllm_ascend.device_allocator.camem.unmap_and_release")
    @patch("vllm_ascend.device_allocator.camem.memcpy")
    def test_sleep_offload_and_discard(self, mock_memcpy, mock_unmap):
        allocator = CaMemAllocator.get_instance()

        # prepare allocation， one tag match，one not match
        handle1 = (1, 10, 1000, 0)
        data1 = AllocationData(handle1, "tag1")
        handle2 = (2, 20, 2000, 0)
        data2 = AllocationData(handle2, "tag2")
        allocator.pointer_to_data = {
            1000: data1,
            2000: data2,
        }

        allocator.sleep(offload_tags="tag1")

        # only offload tag1, other tag2 call unmap_and_release
        assert data1.cpu_backup_tensor is not None
        assert data1.cpu_backup_tensor.nbytes == handle1[1]
        assert data2.cpu_backup_tensor is None
        mock_unmap.assert_any_call(handle1)
        mock_unmap.assert_any_call(handle2)
        assert mock_unmap.call_count == 2
        assert mock_memcpy.called
        # The fixture wakes asleep allocations; these handles are fake.
        allocator.pointer_to_data.clear()

    @patch("vllm_ascend.device_allocator.camem.unmap_and_release")
    @patch("vllm_ascend.device_allocator.camem.memcpy")
    def test_sleep_discards_only_parameter_allocations(self, mock_memcpy, mock_unmap, _npu_camem_allocator):
        allocator = _npu_camem_allocator
        allocator.pointer_to_data = {
            1000: AllocationData((1, 10, 1000, 0), "weights"),
            2000: AllocationData((2, 20, 2000, 0), "weights"),
            3000: AllocationData((3, 30, 3000, 0), "weights"),
        }
        snapshot = [
            {"address": 1000, "blocks": [{"address": 1000, "state": "active"}]},
            {
                "address": 2000,
                "blocks": [
                    {"address": 2000, "state": "active"},
                    {"address": 2001, "state": "active"},
                ],
            },
            {"address": 3000, "blocks": [{"address": 3000, "state": "active"}]},
        ]
        pool = MagicMock()
        pool.snapshot.return_value = snapshot
        allocator.allocator_and_pools = {"weights": [(pool, None)]}

        allocator.sleep(offload_tags=("weights",), discardable={1000, 2000})

        # 1000 is a pure parameter allocation: discard without CPU backup.
        assert allocator.pointer_to_data[1000].cpu_backup_tensor is None
        # 2000 has a non-parameter block and 3000 is not a parameter: back up.
        assert allocator.pointer_to_data[2000].cpu_backup_tensor is not None
        assert allocator.pointer_to_data[3000].cpu_backup_tensor is not None
        assert mock_unmap.call_count == 3
        assert mock_memcpy.call_count == 2
        # The fixture wakes asleep allocations; these handles are fake.
        allocator.pointer_to_data.clear()

    def test_level2_parameter_only_skips_backup_and_preserves_non_parameter(self, _npu_camem_allocator):
        allocator = _npu_camem_allocator
        with allocator.use_memory_pool("weights"):
            parameter = torch.ones(1024, device="npu")
        with allocator.use_memory_pool("weights"):
            non_parameter = torch.arange(1024, device="npu")

        parameter_ptr = parameter.data_ptr()
        non_parameter_data = non_parameter.detach().clone()
        allocator.sleep(offload_tags=("weights",), discardable={parameter_ptr})

        assert allocator.pointer_to_data[parameter_ptr].cpu_backup_tensor is None
        assert any(
            data.cpu_backup_tensor is not None
            for ptr, data in allocator.pointer_to_data.items()
            if ptr != parameter_ptr
        )

        allocator.wake_up(tags=["weights"])
        assert torch.equal(non_parameter, non_parameter_data)

    def test_cpu_backup_is_exact_size_mmap(self, monkeypatch):
        registered = []
        unregistered = []
        ops = SimpleNamespace(
            register_pinned_host_mmap=lambda backup: registered.append(backup),
            unregister_pinned_host_mmap=lambda backup: unregistered.append(backup),
        )
        monkeypatch.setattr(camem_module.torch, "ops", SimpleNamespace(_C_ascend=ops))

        backup = CaMemAllocator._create_cpu_backup(12345)

        assert backup.nbytes == 12345
        assert backup.dtype is torch.uint8
        assert backup.device.type == "cpu"
        assert backup.is_contiguous()
        assert registered == [backup]
        assert getattr(backup, camem_module._PINNED_HOST_BACKUP_ATTR) is True

        CaMemAllocator._release_cpu_backup(backup)
        assert unregistered == [backup]
        assert getattr(backup, camem_module._PINNED_HOST_BACKUP_ATTR) is False
        # Releasing twice must not unregister another allocation.
        CaMemAllocator._release_cpu_backup(backup)
        assert unregistered == [backup]

    def test_cpu_backup_npu_register_and_sleep_wake_roundtrip(self, _npu_camem_allocator, monkeypatch):
        ops = self._real_ascend_ops
        assert ops is not None
        monkeypatch.setattr(camem_module.torch, "ops", SimpleNamespace(_C_ascend=ops))

        # Arbitrary, non-page-multiple sizes and an aligned mmap address.
        for size in (4096, 4096 + 123, 12345):
            backup = CaMemAllocator._create_cpu_backup(size)
            assert backup.nbytes == size
            assert getattr(backup, camem_module._PINNED_HOST_BACKUP_ATTR, False) is True
            backup[0] = 0x5A
            CaMemAllocator._release_cpu_backup(backup)
            assert getattr(backup, camem_module._PINNED_HOST_BACKUP_ATTR) is False
            # The C++ registry must have erased this address; otherwise the
            # second registration raises "already registered as pinned memory".
            ops.register_pinned_host_mmap(backup)
            ops.unregister_pinned_host_mmap(backup)

        # Real D2H/H2D through the CaMem sleep/wake lifecycle.
        allocator = _npu_camem_allocator
        with allocator.use_memory_pool("weights"):
            tensor = torch.arange(4096, dtype=torch.int64, device="npu")
        allocator.sleep(offload_tags="weights")
        data = next(data for data in allocator.pointer_to_data.values() if data.tag == "weights")
        backup = data.cpu_backup_tensor
        assert backup is not None
        assert backup.nbytes == data.handle[1]
        assert getattr(backup, camem_module._PINNED_HOST_BACKUP_ATTR, False) is True

        allocator.wake_up()
        assert torch.equal(tensor, torch.arange(4096, dtype=torch.int64, device="npu"))
        # Wake keeps the backup for reuse; release it before fixture teardown.
        allocator._release_cpu_backup(backup)
        data.cpu_backup_tensor = None

    def test_cpu_backup_npu_pageable_fallback_sleep_wake_roundtrip(self, _npu_camem_allocator, monkeypatch):
        unregister = Mock()
        fake_ops = SimpleNamespace(
            register_pinned_host_mmap=Mock(side_effect=RuntimeError("forced pinning failure")),
            unregister_pinned_host_mmap=unregister,
        )
        monkeypatch.setattr(camem_module.torch, "ops", SimpleNamespace(_C_ascend=fake_ops))

        allocator = _npu_camem_allocator
        with allocator.use_memory_pool("weights"):
            tensor = torch.arange(4096, dtype=torch.int64, device="npu")

        allocator.sleep(offload_tags="weights")
        data = next(data for data in allocator.pointer_to_data.values() if data.tag == "weights")
        backup = data.cpu_backup_tensor
        assert backup is not None
        assert backup.nbytes == data.handle[1]
        assert not getattr(backup, camem_module._PINNED_HOST_BACKUP_ATTR, False)

        allocator.wake_up()
        assert torch.equal(tensor, torch.arange(4096, dtype=torch.int64, device="npu"))
        unregister.assert_not_called()
        data.cpu_backup_tensor = None

    def test_cpu_backup_mock_registration_failure_uses_pageable_memory(self, monkeypatch):
        unregistered = []
        ops = SimpleNamespace(
            register_pinned_host_mmap=Mock(side_effect=RuntimeError("pinning unsupported")),
            unregister_pinned_host_mmap=lambda backup: unregistered.append(backup),
        )
        monkeypatch.setattr(camem_module.torch, "ops", SimpleNamespace(_C_ascend=ops))

        backup = CaMemAllocator._create_cpu_backup(4096)

        assert backup.nbytes == 4096
        assert not getattr(backup, camem_module._PINNED_HOST_BACKUP_ATTR, False)
        CaMemAllocator._release_cpu_backup(backup)
        assert unregistered == []

    @patch("vllm_ascend.device_allocator.camem.unmap_and_release")
    @patch("vllm_ascend.device_allocator.camem.memcpy")
    def test_cpu_backup_reused_on_second_offload_and_released_on_discard(self, mock_memcpy, mock_unmap, monkeypatch):
        unregistered = []
        ops = SimpleNamespace(
            register_pinned_host_mmap=Mock(),
            unregister_pinned_host_mmap=lambda backup: unregistered.append(backup),
        )
        monkeypatch.setattr(camem_module.torch, "ops", SimpleNamespace(_C_ascend=ops))

        allocator = object.__new__(CaMemAllocator)
        data = AllocationData((1, 10, 1000, 0), "weights")
        allocator.pointer_to_data = {1000: data}

        allocator._put_to_sleep(1000, data, offload=True)
        backup = data.cpu_backup_tensor
        assert backup is not None
        assert backup.nbytes == data.handle[1]

        data.is_asleep = False
        allocator._put_to_sleep(1000, data, offload=True)
        assert data.cpu_backup_tensor is backup

        data.is_asleep = False
        allocator._put_to_sleep(1000, data, offload=False)
        assert data.cpu_backup_tensor is None
        assert unregistered == [backup]

    @patch("vllm_ascend.device_allocator.camem.torch.npu.synchronize")
    def test_python_free_callback_releases_cpu_backup(self, _mock_sync, monkeypatch):
        released: list[torch.Tensor] = []
        monkeypatch.setattr(CaMemAllocator, "_release_cpu_backup", staticmethod(released.append))

        allocator = object.__new__(CaMemAllocator)
        backup = torch.zeros(8, dtype=torch.uint8)
        data = AllocationData((1, 8, 1000, 0), "weights", cpu_backup_tensor=backup)
        allocator.pointer_to_data = {1000: data}

        handle = allocator._python_free_callback(1000)

        assert handle == data.handle
        assert released == [backup]
        assert data.cpu_backup_tensor is None

    @patch("vllm_ascend.device_allocator.camem.torch.accelerator.empty_cache")
    @patch("vllm_ascend.device_allocator.camem.create_and_map")
    @patch("vllm_ascend.device_allocator.camem.memcpy")
    def test_wake_up_loads_cpu_backup(self, mock_memcpy, mock_create_and_map, mock_empty_cache):
        allocator = CaMemAllocator.get_instance()

        handle = (1, 10, 1000, 0)
        tensor = torch.zeros(5, dtype=torch.uint8)
        data = AllocationData(handle, "tag1", cpu_backup_tensor=tensor, is_asleep=True)
        allocator.pointer_to_data = {1000: data}

        allocator.wake_up(tags=["tag1"])

        mock_create_and_map.assert_called_once_with(handle)
        assert data.cpu_backup_tensor is tensor
        assert mock_memcpy.called

    def test_use_memory_pool_context_manager(self):
        allocator = CaMemAllocator.get_instance()
        old_tag = allocator.current_tag

        # mock use_memory_pool_with_allocator
        pool = MagicMock()
        pool.snapshot.return_value = []
        mock_ctx = MagicMock()
        mock_ctx.__enter__.return_value = (pool, "allocator")
        mock_ctx.__exit__.return_value = None

        with patch("vllm_ascend.device_allocator.camem.use_memory_pool_with_allocator", return_value=mock_ctx):
            originals = [(m, n, getattr(m, n)) for m, n in allocator._empty_cache_targets()]
            assert len(originals) >= 3
            with allocator.use_memory_pool(tag="my_tag"):
                assert allocator.current_tag == "my_tag"
                for module, name, original in originals:
                    assert getattr(module, name) is not original
                    getattr(module, name)(device="npu:0")
            # restore the allocator hook and tag after the context exits
            for module, name, original in originals:
                assert getattr(module, name) is original
            assert allocator.current_tag == old_tag

    def test_use_memory_pool_restores_empty_cache_on_error(self):
        allocator = CaMemAllocator.get_instance()
        originals = [(m, n, getattr(m, n)) for m, n in allocator._empty_cache_targets()]
        mock_ctx = MagicMock()
        mock_ctx.__enter__.return_value = "data"
        mock_ctx.__exit__.return_value = None

        with (
            patch("vllm_ascend.device_allocator.camem.use_memory_pool_with_allocator", return_value=mock_ctx),
            pytest.raises(RuntimeError, match="test error"),
            allocator.use_memory_pool(tag="my_tag"),
        ):
            raise RuntimeError("test error")

        for module, name, original in originals:
            assert getattr(module, name) is original
        assert getattr(allocator, "_active_pool_contexts", []) == []

    def test_use_memory_pool_nested_contexts_restore_tags(self):
        allocator = CaMemAllocator.get_instance()
        originals = [(m, n, getattr(m, n)) for m, n in allocator._empty_cache_targets()]
        base_tag = allocator.current_tag
        outer_pool, inner_pool = MagicMock(), MagicMock()
        outer_pool.snapshot.return_value = []
        inner_pool.snapshot.return_value = []
        mock_ctx = MagicMock()
        mock_ctx.__enter__.side_effect = [(outer_pool, "allocator"), (inner_pool, "allocator")]
        mock_ctx.__exit__.return_value = None

        with patch("vllm_ascend.device_allocator.camem.use_memory_pool_with_allocator", return_value=mock_ctx):
            with allocator.use_memory_pool(tag="runtime"):
                for module, name, original in originals:
                    assert getattr(module, name) is not original
                with allocator.use_memory_pool(tag="kv_cache"):
                    assert allocator.current_tag == "kv_cache"
                    for module, name, original in originals:
                        assert getattr(module, name) is not original
                assert allocator.current_tag == "runtime"
                for module, name, original in originals:
                    assert getattr(module, name) is not original
            for module, name, original in originals:
                assert getattr(module, name) is original
        assert allocator.current_tag == base_tag
        assert allocator._active_pool_contexts == []
        assert allocator._active_pools == set()

    def test_use_memory_pool_trim_skips_active_outer_pool(self):
        allocator = CaMemAllocator.get_instance()
        weight_pool, runtime_pool, inner_weight_pool = MagicMock(), MagicMock(), MagicMock()
        for pool in (weight_pool, runtime_pool, inner_weight_pool):
            pool.snapshot.return_value = []
        mock_ctx = MagicMock()
        mock_ctx.__enter__.side_effect = [
            (weight_pool, "allocator"),
            (runtime_pool, "allocator"),
            (inner_weight_pool, "allocator"),
        ]
        mock_ctx.__exit__.return_value = None
        trimmed = []
        original_trim = allocator._trim
        allocator._trim = lambda pool: trimmed.append(pool)
        try:
            with (
                patch(
                    "vllm_ascend.device_allocator.camem.use_memory_pool_with_allocator", return_value=mock_ctx
                ),
                allocator.use_memory_pool(tag="weights"),
                allocator.use_memory_pool(tag="runtime"),
                allocator.use_memory_pool(tag="weights"),
            ):
                pass
        finally:
            allocator._trim = original_trim
        # The outer weights pool is still active when the inner weights context opens.
        assert trimmed.count(weight_pool) == 1

    def test_use_memory_pool_rejects_cross_thread_overlap(self):
        allocator = CaMemAllocator.get_instance()
        originals = [(m, n, getattr(m, n)) for m, n in allocator._empty_cache_targets()]
        base_tag = allocator.current_tag
        pool = MagicMock()
        pool.snapshot.return_value = []
        mock_ctx = MagicMock()
        mock_ctx.__enter__.return_value = (pool, "allocator")
        mock_ctx.__exit__.return_value = None
        entered = threading.Event()
        release = threading.Event()
        holder_errors = []

        def hold():
            try:
                with allocator.use_memory_pool(tag="holder"):
                    entered.set()
                    release.wait(timeout=10)
            except Exception as exc:  # noqa: BLE001
                holder_errors.append(exc)

        with patch("vllm_ascend.device_allocator.camem.use_memory_pool_with_allocator", return_value=mock_ctx):
            thread = threading.Thread(target=hold)
            thread.start()
            try:
                assert entered.wait(timeout=10)
                with (
                    pytest.raises(RuntimeError, match="another thread"),
                    allocator.use_memory_pool(tag="intruder"),
                ):
                    pass
            finally:
                release.set()
                thread.join(timeout=15)
        assert not holder_errors
        assert not thread.is_alive()
        for module, name, original in originals:
            assert getattr(module, name) is original
        assert allocator.current_tag == base_tag
        assert allocator._active_pool_contexts == []

    def test_use_memory_pool_rejects_out_of_order_exit(self):
        allocator = CaMemAllocator.get_instance()
        originals = [(m, n, getattr(m, n)) for m, n in allocator._empty_cache_targets()]
        base_tag = allocator.current_tag
        outer_pool, inner_pool = MagicMock(), MagicMock()
        outer_pool.snapshot.return_value = []
        inner_pool.snapshot.return_value = []
        mock_ctx = MagicMock()
        mock_ctx.__enter__.side_effect = [(outer_pool, "allocator"), (inner_pool, "allocator")]
        mock_ctx.__exit__.return_value = None

        with patch("vllm_ascend.device_allocator.camem.use_memory_pool_with_allocator", return_value=mock_ctx):
            outer = allocator.use_memory_pool(tag="outer")
            inner = allocator.use_memory_pool(tag="inner")
            outer.__enter__()
            inner.__enter__()
            try:
                with pytest.raises(RuntimeError, match="reverse order"):
                    outer.__exit__(None, None, None)
                assert allocator.current_tag == "inner"
            finally:
                inner.__exit__(None, None, None)
            for module, name, original in originals:
                assert getattr(module, name) is original
        assert allocator.current_tag == base_tag
        assert allocator._active_pool_contexts == []

    def test_use_memory_pool_keeps_all_pools_per_tag(self, monkeypatch):
        allocator = CaMemAllocator.get_instance()
        monkeypatch.setattr(allocator, "allocator_and_pools", {})
        first_pool, second_pool = MagicMock(), MagicMock()
        first_pool.snapshot.return_value = []
        second_pool.snapshot.return_value = []
        first, second = (first_pool, object()), (second_pool, object())

        mock_ctx = MagicMock()
        mock_ctx.__enter__.side_effect = [first, second]
        mock_ctx.__exit__.return_value = None

        with patch(
            "vllm_ascend.device_allocator.camem.use_memory_pool_with_allocator",
            return_value=mock_ctx,
        ):
            with allocator.use_memory_pool("weights"):
                pass
            with allocator.use_memory_pool(tag="weights"):
                pass

        assert allocator.allocator_and_pools == {"weights": [first, second]}

    def test_get_current_usage(self):
        allocator = CaMemAllocator.get_instance()

        allocator.pointer_to_data = {
            1: AllocationData((0, 100, 1, 0), "tag"),
            2: AllocationData((0, 200, 2, 0), "tag"),
        }

        usage = allocator.get_current_usage()
        assert usage == 300
