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
from unittest.mock import MagicMock, patch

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
from vllm_ascend.device_allocator.host_backup import HostBackupPool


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
        mock_memcpy.return_value = 0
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

        # Mock torch.empty to force pin_memory=False
        original_torch_empty = torch.empty

        def mock_torch_empty(*args, **kwargs):
            # If pin_memory was explicitly set to True, change it to False
            if "pin_memory" in kwargs and kwargs["pin_memory"] is True:
                kwargs["pin_memory"] = False
            return original_torch_empty(*args, **kwargs)

        with patch("vllm_ascend.device_allocator.camem.torch.empty", side_effect=mock_torch_empty):
            allocator.sleep(offload_tags="tag1")

        # only offload tag1, other tag2 call unmap_and_release
        assert data1.cpu_backup_tensor is not None
        assert data2.cpu_backup_tensor is None
        mock_unmap.assert_any_call(handle1)
        mock_unmap.assert_any_call(handle2)
        assert mock_unmap.call_count == 2
        assert mock_memcpy.called
        # The fixture wakes asleep allocations; these handles are fake.
        allocator._release_cpu_backup(data1.cpu_backup_tensor)
        allocator.pointer_to_data.clear()

    @patch("vllm_ascend.device_allocator.camem.unmap_and_release")
    @patch("vllm_ascend.device_allocator.camem.memcpy")
    def test_sleep_discards_only_parameter_allocations(
        self, mock_memcpy, mock_unmap, _npu_camem_allocator, monkeypatch
    ):
        mock_memcpy.return_value = 0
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
        monkeypatch.setattr(camem_module.torch.npu, "memory_snapshot", lambda: snapshot)

        original_torch_empty = torch.empty

        def mock_torch_empty(*args, **kwargs):
            if kwargs.get("pin_memory") is True:
                kwargs["pin_memory"] = False
            return original_torch_empty(*args, **kwargs)

        with patch("vllm_ascend.device_allocator.camem.torch.empty", side_effect=mock_torch_empty):
            allocator.sleep(offload_tags=("weights",), discardable={1000, 2000})

        # 1000 is a pure parameter allocation: discard without CPU backup.
        assert allocator.pointer_to_data[1000].cpu_backup_tensor is None
        # 2000 has a non-parameter block and 3000 is not a parameter: back up.
        assert allocator.pointer_to_data[2000].cpu_backup_tensor is not None
        assert allocator.pointer_to_data[3000].cpu_backup_tensor is not None
        assert mock_unmap.call_count == 3
        assert mock_memcpy.call_count == 2
        # The fixture wakes asleep allocations; these handles are fake.
        for data in allocator.pointer_to_data.values():
            if data.cpu_backup_tensor is not None:
                allocator._release_cpu_backup(data.cpu_backup_tensor)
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

    def test_sleep_pooled_backup_roundtrip(self, _npu_camem_allocator, monkeypatch):
        allocator = _npu_camem_allocator
        slab_bytes = 4 * 1024 * 1024
        monkeypatch.setattr(allocator, "_host_backup_pool", HostBackupPool(slab_bytes))
        monkeypatch.setattr(allocator, "_cpu_backup_chunks", {})
        with allocator.use_memory_pool("weights"):
            weights = torch.arange(18 * 1024 * 1024, dtype=torch.uint8, device="npu")
        expected = weights.cpu()
        allocated_before = None
        for _ in range(2):
            allocator.sleep("weights")
            backups = [data for data in allocator.pointer_to_data.values() if data.cpu_backup_tensor is not None]
            backup_bytes = sum(data.handle[1] for data in backups)
            storage_bytes = sum(tensor.numel() for tensor in allocator._host_backup_pool._slabs.values())
            assert storage_bytes == ((backup_bytes + slab_bytes - 1) // slab_bytes) * slab_bytes
            assert len(allocator._host_backup_pool._slabs) > 1
            if allocated_before is not None:
                assert storage_bytes == allocated_before
            allocated_before = storage_bytes
            allocator.wake_up()
            assert torch.equal(weights.cpu(), expected)
        allocator.discard("weights")
        assert not allocator._cpu_backup_chunks
        assert not allocator._host_backup_pool._slabs
        allocator.wake_up()

    @patch("vllm_ascend.device_allocator.camem.create_and_map")
    @patch("vllm_ascend.device_allocator.camem.memcpy")
    def test_wake_up_loads_cpu_backup(self, mock_memcpy, mock_create_and_map):
        mock_memcpy.return_value = 0
        allocator = CaMemAllocator.get_instance()

        handle = (1, 10, 1000, 0)
        tensor = torch.zeros(handle[1], dtype=torch.uint8)
        data = AllocationData(handle, "tag1", cpu_backup_tensor=tensor, is_asleep=True)
        allocator.pointer_to_data = {1000: data}

        allocator.wake_up(tags=["tag1"])

        mock_create_and_map.assert_called_once_with(handle)
        assert data.cpu_backup_tensor is tensor
        mock_memcpy.assert_called_once_with(handle[2], handle[1], tensor.data_ptr(), handle[1], 1)

    def test_use_memory_pool_context_manager(self):
        allocator = CaMemAllocator.get_instance()
        old_tag = allocator.current_tag

        # mock use_memory_pool_with_allocator
        mock_ctx = MagicMock()
        mock_ctx.__enter__.return_value = "data"
        mock_ctx.__exit__.return_value = None

        with patch("vllm_ascend.device_allocator.camem.use_memory_pool_with_allocator", return_value=mock_ctx):
            with allocator.use_memory_pool(tag="my_tag"):
                assert allocator.current_tag == "my_tag"
            # restore old tag after context manager exits
            assert allocator.current_tag == old_tag

    def test_use_memory_pool_keeps_all_pools_per_tag(self, monkeypatch):
        allocator = CaMemAllocator.get_instance()
        monkeypatch.setattr(allocator, "allocator_and_pools", {})
        first, second = (object(), object()), (object(), object())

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
