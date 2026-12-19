# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Where the Ascend HiSparse worker runs an imported page's restore copy.

The module under test is loaded from its file against stub ``torch`` and Core
worker modules, so the stream and mapping choices are checked without an NPU,
torch or vLLM.
"""

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_WORKER_FILE = Path(__file__).resolve().parents[4] / "vllm_ascend" / "hisparse" / "worker.py"
_MAPPING = object()
_TRANSFER = SimpleNamespace(restore=True, deferred=False, transfer_id=1)


class _Stream:
    """A stream stub; entering it makes it the current stream of the torch stub."""

    def __init__(self, torch, name):
        self._torch = torch
        self.name = name
        self.waits = []

    def wait_stream(self, other):
        self.waits.append(other.name)

    def __enter__(self):
        self._torch.current_stream = self

    def __exit__(self, *exc_info):
        self._torch.current_stream = self._torch.compute_stream


class _CoreWorker:
    """Stand-in for Core's HiSparseConnectorWorker; records every restore call."""

    def _restore_pages(self, transfers):
        import torch

        self.restore_calls.append((torch.accelerator.current_stream().name, tuple(transfers)))


def _load_worker_module(monkeypatch):
    # The real ``vllm_ascend`` package imports vLLM at import time; only its
    # ``envs`` module is needed here.
    package = ModuleType("vllm_ascend")
    package.__path__ = [str(_WORKER_FILE.parents[1])]
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    torch = ModuleType("torch")
    torch.compute_stream = _Stream(torch, "compute")
    torch.current_stream = torch.compute_stream
    torch.accelerator = SimpleNamespace(current_stream=lambda: torch.current_stream)
    torch.Stream = lambda device: _Stream(torch, "side")
    monkeypatch.setitem(sys.modules, "torch", torch)
    hisparse_package = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.hisparse")
    monkeypatch.setitem(sys.modules, hisparse_package.__name__, hisparse_package)
    core = ModuleType(hisparse_package.__name__ + ".worker")
    core.HiSparseConnectorWorker = _CoreWorker
    core.get_tp_group = lambda: None
    monkeypatch.setitem(sys.modules, core.__name__, core)
    hisparse_package.worker = core
    backend = ModuleType("vllm_ascend.hisparse.backend")
    backend.initialize_worker_dma = lambda worker: None
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    host_pool = ModuleType("vllm_ascend.hisparse.host_pool")
    host_pool.AscendHiSparseOffloadManager = object
    host_pool.uses_memfabric_pd = lambda config: False
    monkeypatch.setitem(sys.modules, host_pool.__name__, host_pool)

    spec = importlib.util.spec_from_file_location("ascend_hisparse_worker_under_test", _WORKER_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, torch


class _Backend:
    def __init__(self):
        self.mappings = []

    @contextmanager
    def host_to_device_dma(self, mapping=None):
        self.mappings.append(mapping)
        yield


def _make_worker(module):
    worker = module.AscendHiSparseConnectorWorker.__new__(module.AscendHiSparseConnectorWorker)
    worker.restore_calls = []
    worker.backend = _Backend()
    worker.shared_host_region = SimpleNamespace(base_tensor=SimpleNamespace(_hisparse_registration=_MAPPING))
    worker.is_host_writer = True
    worker.cache_handles = [SimpleNamespace(runtime=SimpleNamespace(device="npu:0"))]
    return worker


@pytest.fixture
def ascend_worker(monkeypatch):
    module, torch = _load_worker_module(monkeypatch)
    worker = _make_worker(module)
    worker.torch = torch
    return worker


def test_host_writer_uses_the_mapped_host_memory_by_default(ascend_worker):
    ascend_worker._restore_pages([_TRANSFER])

    assert ascend_worker.backend.mappings == [_MAPPING]
    assert ascend_worker.restore_calls == [("compute", (_TRANSFER,))]


def test_host_writer_keeps_the_descriptor_path_when_disabled(ascend_worker, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_MAPPED_RESTORE_ON_HOST_WRITER", "0")

    ascend_worker._restore_pages([_TRANSFER])

    assert ascend_worker.backend.mappings == [None]
    assert ascend_worker.restore_calls == [("compute", (_TRANSFER,))]


def test_follower_always_uses_the_mapped_host_memory(ascend_worker, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_HISPARSE_MAPPED_RESTORE_ON_HOST_WRITER", "0")
    ascend_worker.is_host_writer = False

    ascend_worker._restore_pages([_TRANSFER])

    assert ascend_worker.backend.mappings == [_MAPPING]


def test_worker_without_a_shared_host_region_keeps_the_descriptor_path(ascend_worker):
    ascend_worker.shared_host_region = None

    ascend_worker._restore_pages([_TRANSFER])

    assert ascend_worker.backend.mappings == [None]
    assert ascend_worker.restore_calls == [("compute", (_TRANSFER,))]
