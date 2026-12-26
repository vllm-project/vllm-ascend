# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


"""Unit tests for raw-NZ host prefetching (CPU-only stubs, no NPU).

NZ-marked weights are converted to FRACTAL_NZ once in ``post_init`` and the
raw padded bytes are kept on host, so the per-step prefetch is a pointer-level
H2D memcpy and avoids the ND->NZ aclop Cast inside ACL graph capture.
"""

from __future__ import annotations

import ctypes
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

PROJECT = Path(__file__).resolve().parents[3]
TARGET = PROJECT / "vllm_ascend" / "model_executor" / "offloader" / "prefetch.py"

_PAD_ELEMS = 32
_LOGS: list[str] = []


@dataclass
class _ParamInfo:
    name: str
    shape: tuple
    stride: tuple
    dtype: torch.dtype

    @property
    def key(self):
        return (self.name, self.shape, self.stride, self.dtype)


class _StaticBufferPool:
    def __init__(self, param_infos, slot_capacity, device):
        self.slot_capacity = slot_capacity
        self.total_bytes = 0
        self._device = device
        self._buffers = {}
        unique = {}
        for info in param_infos:
            unique.setdefault(info.key, info)
        for key, info in unique.items():
            slots = []
            for _ in range(slot_capacity):
                buf = torch.empty_strided(size=info.shape, stride=info.stride, dtype=info.dtype, device=device)
                slots.append(buf)
                self.total_bytes += buf.numel() * buf.element_size()
            self._buffers[key] = slots

    def get_buffer(self, name, shape, stride, dtype, slot_idx):
        return self._buffers[(name, shape, stride, dtype)][slot_idx % self.slot_capacity]


class _VllmModuleOffloader:
    def __init__(self, mode, module, copy_stream, whitelist_param_names, layer_idx):
        self.mode = mode
        self.module = module
        self.copy_stream = copy_stream
        self.layer_idx = layer_idx
        self.offloaded_bytes = 0
        self._param_offloaders = {}

    def post_init(self):
        for offloader in self._param_offloaders.values():
            offloader.post_init()
            self.offloaded_bytes += offloader.offloaded_bytes


class _PrefetchOffloader:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def wrap_modules(self, modules_generator):
        return list(modules_generator)

    def post_init(self):
        return None


class _FakeStream:
    def wait_event(self, event):
        return None

    def record_event(self, event):
        return None

    def synchronize(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeEvent:
    def record(self, stream=None):
        return None


def _npu_format_cast(tensor, fmt):
    numel = tensor.numel()
    base = torch.zeros(numel + _PAD_ELEMS, dtype=tensor.dtype)
    base[:numel] = tensor.reshape(-1)
    view = base[:numel].view(tensor.shape)
    view._fake_nz_format = fmt
    return view


def _get_npu_format(tensor):
    return getattr(tensor, "_fake_nz_format", 2)


def _get_storage_size(tensor):
    return tensor.untyped_storage().nbytes() // tensor.element_size()


@pytest.fixture()
def prefetch():
    names = [
        "torch_npu",
        "vllm",
        "vllm.logger",
        "vllm.config",
        "vllm.forward_context",
        "vllm.model_executor",
        "vllm.model_executor.offloader",
        "vllm.model_executor.offloader.base",
        "vllm.model_executor.offloader.prefetch",
        "vllm_ascend",
        "vllm_ascend.utils",
    ]
    saved = {name: sys.modules.get(name) for name in names}

    tn = types.ModuleType("torch_npu")
    tn.npu_format_cast = _npu_format_cast
    tn.get_npu_format = _get_npu_format
    tn.get_storage_size = _get_storage_size

    logger_mod = types.ModuleType("vllm.logger")

    class _Logger:
        def info(self, msg, *args):
            _LOGS.append(msg % args if args else msg)

        warning = info
        debug = info
        info_once = info
        error = info

    logger_mod.logger = _Logger()

    base_mod = types.ModuleType("vllm.model_executor.offloader.base")
    base_mod.should_pin_memory = lambda: False

    pf_mod = types.ModuleType("vllm.model_executor.offloader.prefetch")
    pf_mod.ParamInfo = _ParamInfo
    pf_mod.StaticBufferPool = _StaticBufferPool
    pf_mod.PrefetchOffloader = _PrefetchOffloader
    pf_mod._ModuleOffloader = _VllmModuleOffloader

    cfg_mod = types.ModuleType("vllm.config")

    class _Cfg:
        class model_config:
            enforce_eager = False

    cfg_mod.get_current_vllm_config = lambda: _Cfg

    fc_mod = types.ModuleType("vllm.forward_context")

    class _ForwardCtx:
        dbo_num_ubatches = 0

    fc_mod.get_forward_context = lambda: _ForwardCtx()

    va_utils = types.ModuleType("vllm_ascend.utils")
    va_utils.ACL_FORMAT_FRACTAL_ND = 2
    va_utils.ACL_FORMAT_FRACTAL_NZ = 29
    va_utils.enable_custom_op = lambda: True

    pkgs = {
        "vllm": types.ModuleType("vllm"),
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.offloader": types.ModuleType("vllm.model_executor.offloader"),
        "vllm_ascend": types.ModuleType("vllm_ascend"),
    }
    for pkg in pkgs.values():
        pkg.__path__ = []
    pkgs["vllm"].logger = logger_mod
    pkgs["vllm.model_executor.offloader"].base = base_mod
    pkgs["vllm.model_executor.offloader"].prefetch = pf_mod

    mods = {
        "torch_npu": tn,
        "vllm": pkgs["vllm"],
        "vllm.logger": logger_mod,
        "vllm.config": cfg_mod,
        "vllm.forward_context": fc_mod,
        "vllm.model_executor": pkgs["vllm.model_executor"],
        "vllm.model_executor.offloader": pkgs["vllm.model_executor.offloader"],
        "vllm.model_executor.offloader.base": base_mod,
        "vllm.model_executor.offloader.prefetch": pf_mod,
        "vllm_ascend": pkgs["vllm_ascend"],
        "vllm_ascend.utils": va_utils,
    }
    sys.modules.update(mods)

    old_cuda = {
        name: getattr(torch.cuda, name)
        for name in ("Stream", "Event", "current_stream", "stream", "is_current_stream_capturing")
    }
    torch.cuda.Stream = _FakeStream
    torch.cuda.Event = _FakeEvent
    torch.cuda.current_stream = lambda: _FakeStream()
    torch.cuda.stream = lambda stream: stream
    torch.cuda.is_current_stream_capturing = lambda: False

    spec = importlib.util.spec_from_file_location("r64_prefetch_under_test", TARGET)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Pin-memory allocation is unavailable on this CPU harness; treat
    # harness host storages as pinned so the pin assertions exercise the guard.
    real_is_pinned = torch.Tensor.is_pinned
    torch.Tensor.is_pinned = lambda self: True

    # Raw memcpy is a real host-to-host byte move in this CPU harness.
    def fake_raw_memcpy(src, dst):
        assert src.numel() == dst.numel()
        ctypes.memmove(dst.data_ptr(), src.data_ptr(), src.numel())

    real_raw_memcpy = module._raw_memcpy
    module._raw_memcpy = fake_raw_memcpy
    try:
        yield module
    finally:
        module._raw_memcpy = real_raw_memcpy
        torch.Tensor.is_pinned = real_is_pinned
        for name, value in old_cuda.items():
            setattr(torch.cuda, name, value)
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


class _ParamOffloader:
    def __init__(self, param, cpu_storage, gpu_buffer):
        self._param = param
        self._cpu_storage = cpu_storage
        self._gpu_buffer = gpu_buffer
        self.offloaded_bytes = 0

    def post_init(self):
        return None


def _make_instance(module, name, shape, is_nz, raw_available=True):
    dtype = torch.int8
    numel = 1
    for dim in shape:
        numel *= dim
    param = torch.nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
    if is_nz:
        module.mark_prefetch_offload_nz_weight(param)
    cpu_storage = torch.arange(numel, dtype=dtype).reshape(shape)
    info = module.ParamInfo(
        name=name,
        shape=shape,
        stride=cpu_storage.stride(),
        dtype=dtype,
        nz_format=29 if is_nz else None,
    )
    pool = module.AscendStaticBufferPool([info], slot_capacity=1, device=torch.device("cpu"))
    gpu_buffer = pool.get_buffer(name=name, shape=shape, stride=cpu_storage.stride(), dtype=dtype, slot_idx=0)

    inst = object.__new__(module._ModuleOffloader)
    inst.module = types.SimpleNamespace()
    inst.device = torch.device("cpu")
    inst.layer_idx = 0
    inst.offloaded_bytes = 0
    inst._param_offloaders = {name: _ParamOffloader(param, cpu_storage, gpu_buffer)}
    inst._buffer_pool = pool
    inst.copy_stream = _FakeStream()
    inst._prefetch_in_capture = False
    inst._copy_done_event = _FakeEvent()
    inst._event_valid_for_eager = False
    inst._nz_host_storages = {}
    inst._nz_src_views = []
    inst._nz_dst_views = []
    inst._nd_copies = []
    module._raw_memcpy_available = lambda: raw_available
    return inst, param, cpu_storage, gpu_buffer


def test_raw_nz_plan_and_prefetch(prefetch):
    inst, param, cpu_storage, gpu_buffer = _make_instance(prefetch, "w13_weight", (2, 4, 4), is_nz=True)
    max_numel = cpu_storage.numel()

    inst.post_init()

    assert len(inst._nz_copy_pairs) == 1
    assert len(inst._nz_src_views) == 0
    assert len(inst._nd_copies) == 0
    assert inst._param_offloaders["w13_weight"]._cpu_storage is None
    host_storage = inst._nz_host_storages["w13_weight"]
    assert host_storage.numel() == max_numel + _PAD_ELEMS
    assert torch.equal(host_storage[:max_numel].reshape(cpu_storage.shape), cpu_storage)

    inst.start_onload_to_static()
    assert torch.equal(gpu_buffer.reshape(-1)[:max_numel].reshape(cpu_storage.shape), cpu_storage)
    assert torch.equal(gpu_buffer.reshape(-1)[:max_numel], host_storage[:max_numel])


def test_static_buffer_pool_casts_nz_only(prefetch):
    shape = (2, 4, 4)
    stride = (16, 4, 1)
    nd_info = prefetch.ParamInfo(name="scale", shape=shape, stride=stride, dtype=torch.int8, nz_format=None)
    nz_info = prefetch.ParamInfo(name="w13_weight", shape=shape, stride=stride, dtype=torch.int8, nz_format=29)
    pool = prefetch.AscendStaticBufferPool([nd_info, nz_info], slot_capacity=2, device=torch.device("cpu"))
    assert prefetch._collect_nz_formats([nd_info, nz_info]) == {nz_info.key: 29}

    nd_buf = pool.get_buffer(name="scale", shape=shape, stride=stride, dtype=torch.int8, slot_idx=0)
    nz_buf = pool.get_buffer(name="w13_weight", shape=shape, stride=stride, dtype=torch.int8, slot_idx=0)
    assert _get_npu_format(nd_buf) == 2
    assert _get_npu_format(nz_buf) == 29
    assert _get_storage_size(nd_buf) == nd_buf.numel()
    assert _get_storage_size(nz_buf) == nz_buf.numel() + _PAD_ELEMS
    # 2 slots x each buffer; NZ slots add _PAD_ELEMS bytes each.
    expected = 4 * (shape[0] * shape[1] * shape[2] * torch.int8.itemsize) + 2 * _PAD_ELEMS
    assert pool.total_bytes == expected


def test_conflicting_nz_key_raises(prefetch):
    shape = (2, 4, 4)
    stride = (16, 4, 1)
    a = prefetch.ParamInfo(name="w", shape=shape, stride=stride, dtype=torch.int8, nz_format=29)
    b = prefetch.ParamInfo(name="w", shape=shape, stride=stride, dtype=torch.int8, nz_format=None)
    with pytest.raises(ValueError, match="Conflicting NZ buffer requirements"):
        prefetch._collect_nz_formats([a, b])


def test_raw_memcpy_path_used_when_view_not_nd(prefetch):
    inst, _, cpu_storage, gpu_buffer = _make_instance(prefetch, "w13_weight", (2, 4, 4), is_nz=True)
    prefetch._is_nd_format = lambda tensor: False
    inst.post_init()
    assert len(inst._nz_copy_pairs) == 0
    assert len(inst._nz_src_views) == 1
    inst.start_onload_to_static()
    assert torch.equal(gpu_buffer.reshape(-1)[: cpu_storage.numel()].reshape(cpu_storage.shape), cpu_storage)


def test_graph_mode_without_raw_memcpy_fails_fast(prefetch):
    inst, _, _, _ = _make_instance(prefetch, "w13_weight", (2, 4, 8), is_nz=True, raw_available=False)
    prefetch._graph_capture_enabled = lambda: True
    with pytest.raises(RuntimeError, match="incompatible with ACL graph capture"):
        inst.post_init()


def test_eager_mode_without_raw_memcpy_keeps_legacy_copy(prefetch):
    inst, _, cpu_storage, _ = _make_instance(prefetch, "w13_weight", (2, 4, 8), is_nz=True, raw_available=False)
    prefetch._graph_capture_enabled = lambda: False
    inst.post_init()
    assert len(inst._nz_src_views) == 0
    assert len(inst._nd_copies) == 1
    assert inst._param_offloaders["w13_weight"]._cpu_storage is cpu_storage


def test_graph_mode_without_pinned_host_fails_fast(prefetch):
    inst, _, _, _ = _make_instance(prefetch, "w13_weight", (2, 4, 8), is_nz=True)
    prefetch._graph_capture_enabled = lambda: True
    torch.Tensor.is_pinned = lambda self: False
    # A non-pinned host storage is unsafe for aclrtMemcpyAsync inside graph capture.
    with pytest.raises(RuntimeError, match="pinned host storage is required"):
        inst.post_init()
