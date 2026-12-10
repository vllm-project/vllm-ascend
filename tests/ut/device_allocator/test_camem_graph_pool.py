# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import call, patch

import torch

from tests.ut.base import PytestBase
from vllm_ascend.device_allocator import camem as camem_module
from vllm_ascend.device_allocator.camem import CaMemAllocator


class TestCaMemGraphPool(PytestBase):
    def test_graph_pool_reuses_capture_storage_and_releases_with_regular_pools(self, monkeypatch):
        monkeypatch.setattr(camem_module, "camem_available", True)
        allocator = CaMemAllocator.get_instance()
        monkeypatch.setattr(allocator, "allocator_and_pools", {})
        monkeypatch.setattr(allocator, "current_tag", "outside")
        pool = SimpleNamespace(id=(0, 17))
        wrapper = SimpleNamespace(_allocator=object())
        with (
            patch.object(camem_module, "get_pluggable_allocator", return_value=wrapper) as create,
            patch.object(torch.npu.memory, "MemPool", return_value=pool),
            patch.object(torch.npu.memory, "use_mem_pool", side_effect=lambda value: nullcontext()) as use,
            patch.object(torch.npu.memory, "MemPoolContext") as capture,
        ):
            assert allocator.get_graph_pool_handle() == pool.id
            with allocator.use_graph_memory():
                assert allocator.current_tag == allocator.graphs_tag
            with allocator.capture_graph_memory() as handle:
                assert handle == pool.id
            assert allocator.current_tag == "outside"
            create.assert_called_once()
            assert use.call_args_list == [call(pool), call(pool)]
            capture.assert_called_once_with(pool)
            allocator.allocator_and_pools["weights"] = [(object(), object())]
            allocator.release_pools()
            assert allocator.allocator_and_pools == {}
            allocator.release_pools()
