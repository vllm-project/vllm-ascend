# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Barrier, local
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.compilation import static_kernel_batch
from vllm_ascend.patch.worker import patch_v2_static_kernel as capture


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    backend: Any = ModuleType("npugraph_ex._acl_concrete_graph.static_kernel")
    backend._use_process_isolation = True
    backend._current_install_path = None
    backend._owns_install_path = None
    backend._uninstall_paths = []
    backend._installed_run_pkgs = set()
    backend._uninstall_script_locks = {}
    backend._compiled_op_set = set()
    backend.dumps = []
    backend.compilations = []
    backend.cache = {}
    backend.fail_install = False

    def dump(args, fn, kwargs, root):
        fn(*args, **kwargs)
        descriptions = backend.dumps.pop(0)
        for suffix in ("opcompile", "debug"):
            if suffix not in descriptions:
                continue
            directory = root / f"test_{suffix}"
            directory.mkdir()
            for name, contents in descriptions[suffix].items():
                (directory / name).write_text(contents)

    def output_dir(_):
        output = tmp_path / f"output-{len(list(tmp_path.glob('output-*')))}"
        output.mkdir()
        return output

    def compile_ops(output, selected, *, config):
        backend.compilations.append(({p.read_text() for p in selected.glob("*.json")}, config.copy()))
        (output / "kernels.run").write_text("compiled package")
        return True

    def install(directory):
        if not backend.fail_install:
            backend._current_install_path = tmp_path / "isolated"
            backend._installed_run_pkgs.update(backend.get_op_hash(p) for p in directory.glob("*.run"))

    def lock(script):
        backend._uninstall_script_locks[script] = (os.getpid(), 42)

    backend._fx_func_run = dump
    backend._compute_opc_compile_jobs = lambda explicit_jobs, json_count: "2"
    backend._is_in_blacklist = lambda name: name.startswith("blacklisted")
    backend.get_op_hash = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    backend.safe_resolve_output_dir = output_dir
    backend.static_compile = compile_ops
    backend._get_cache_path = lambda output: tmp_path / "cache.json"
    backend._get_static_kernel_cache_key = lambda selected, config: tuple(
        sorted(backend.get_op_hash(p) for p in selected.glob("*.json"))
    )
    backend._get_super_kernel_config_str = lambda config: str(config["super_kernel_optimize"])
    backend._query_static_kernel_cache = lambda path, key: backend.cache.get(key)
    backend._update_static_kernel_cache = lambda path, key, output: backend.cache.update({key: output})
    backend._install_run_packages = install
    backend._acquire_uninstall_script_lock = lock
    monkeypatch.setattr(static_kernel_batch, "static_kernel_compile_options", lambda config: config.copy())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=Mock()), raising=False)
    torch.npu.get_device_name = lambda: "Ascend910B"
    torch.npu._aclnn_reselect_static_kernel_with_path = Mock()
    return backend


def _options():
    return {"super_kernel_optimize": True, "disable_static_kernel_compile_cache": False}


@pytest.fixture
def legacy_runtime(runtime, monkeypatch):
    monkeypatch.delattr(runtime, "_acquire_uninstall_script_lock")
    monkeypatch.delattr(runtime, "_uninstall_script_locks")
    monkeypatch.setattr(runtime, "_compute_opc_compile_jobs", Mock(return_value="64"))
    runtime.static_compile = Mock(side_effect=AssertionError("legacy compiler cannot cap jobs by JSON count"))
    runtime.format_super_kernel_options = Mock(return_value="dcci_after_kernel_end=.*")
    runtime._get_compiler_log_level = Mock(return_value="error")
    torch.npu.get_device_name = lambda: "Ascend910B"
    torch.npu.utils = SimpleNamespace(_is_gte_cann_version=Mock(return_value=True))
    return runtime


@pytest.mark.parametrize("runtime_fixture", ["runtime", "legacy_runtime"])
def test_backend_selection_preserves_installed_module_and_functions(request, monkeypatch, runtime_fixture):
    runtime = request.getfixturevalue(runtime_fixture)
    package: Any = ModuleType("npugraph_ex._acl_concrete_graph")
    package.static_kernel = runtime
    monkeypatch.setitem(sys.modules, package.__name__, package)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1),
        speculative_config=None,
        model_config=SimpleNamespace(supports_multimodal_inputs=False, is_encoder_decoder=False),
        is_mm_encoder_only=False,
    )
    original = runtime.__dict__.copy()
    assert static_kernel_batch.get_static_kernel_batch_backend(config) == (runtime, None)
    assert runtime.__dict__ == original
    assert package.static_kernel is runtime


@pytest.mark.parametrize(("job_budget", "super_kernel", "cann_9"), [(1, False, False), (64, True, True)])
def test_legacy_compiler_caps_jobs_preserves_options_and_reuses_cache(
    legacy_runtime, tmp_path, monkeypatch, job_budget, super_kernel, cann_9
):
    backend = legacy_runtime
    backend._compute_opc_compile_jobs.return_value = str(job_budget)
    torch.npu.utils._is_gte_cann_version.return_value = cann_9
    options = _options() | {
        "super_kernel_optimize": super_kernel,
        "super_kernel_optimize_options": {"dcci_after_kernel_end": [".*"]},
        "super_kernel_debug_options": {"dump": True},
    }

    def compile_ops(cmd, **kwargs):
        (Path(cmd[cmd.index("-o") + 1]) / "kernels.run").write_text("compiled package")
        return subprocess.CompletedProcess(cmd, 0, "compiler stdout", "")

    compiler = Mock(side_effect=compile_ops)
    monkeypatch.setattr(static_kernel_batch.subprocess, "run", compiler)
    original_dump, original_compile = backend._fx_func_run, backend.static_compile
    for name, cache_hit in (("cold", False), ("warm", True)):
        root = tmp_path / name
        root.mkdir()
        backend.dumps = [{"opcompile": {"op.json": "shape 4", "other.json": "shape 1"}}]
        batch = static_kernel_batch.StaticKernelCompileBatch(backend, options, root, set())
        batch.collect(Mock())
        result = batch.flush()
        assert (result.unique_jsons, result.compiler_calls, result.cache_hits) == (2, not cache_hit, cache_hit)
    compiler.assert_called_once()
    cmd = compiler.call_args.args[0]
    assert cmd[0] == "op_compiler"
    assert cmd[cmd.index("-j") + 1] == str(min(job_budget, 2))
    assert cmd[cmd.index("-v") + 1] == "Ascend910B"
    assert cmd[cmd.index("-l") + 1] == "error"
    assert ("--enable_super_kernel" in cmd) == super_kernel
    if super_kernel:
        assert cmd[cmd.index("--super_kernel_options") + 1] == "dcci_after_kernel_end=.*"
        backend.format_super_kernel_options.assert_called_once_with(
            options["super_kernel_optimize_options"], options["super_kernel_debug_options"]
        )
    else:
        backend.format_super_kernel_options.assert_not_called()
    assert ("-f" in cmd) == cann_9
    assert compiler.call_args.kwargs == {"check": True, "capture_output": not cann_9, "text": True}
    assert backend._fx_func_run is original_dump and backend.static_compile is original_compile


def test_legacy_compiler_failure_does_not_install_or_publish_success(legacy_runtime, tmp_path, monkeypatch):
    backend = legacy_runtime
    install = Mock()
    monkeypatch.setattr(backend, "_install_run_packages", install)
    monkeypatch.setattr(
        static_kernel_batch.subprocess,
        "run",
        Mock(side_effect=subprocess.CalledProcessError(1, "op_compiler", output="stdout", stderr="compile error")),
    )
    root = tmp_path / "batch"
    root.mkdir()
    completed: set[str] = set()
    backend.dumps = [{"opcompile": {"op.json": "shape 4"}}]
    batch = static_kernel_batch.StaticKernelCompileBatch(backend, _options(), root, completed)
    batch.collect(Mock())
    with pytest.raises(RuntimeError, match="compile error"):
        batch.flush()
    install.assert_not_called()
    assert not completed and not backend._compiled_op_set and not backend.cache


def test_device_synchronization_stays_outside_dump_capture(runtime, tmp_path):
    capturing = False
    original_dump = runtime._fx_func_run

    def dump(args, forward, kwargs, directory):
        nonlocal capturing
        capturing = True
        try:
            return original_dump(args, forward, kwargs, directory)
        finally:
            capturing = False

    def synchronize():
        assert not capturing, "device synchronization inside dump capture is invalid"

    torch.npu.synchronize.side_effect = synchronize
    runtime._fx_func_run = dump
    runtime.dumps = [{"opcompile": {"op.json": "shape 4"}}]
    forward = Mock()
    directory = tmp_path / "batch"
    directory.mkdir()
    batch = static_kernel_batch.StaticKernelCompileBatch(runtime, _options(), directory, set())
    batch.collect(forward)
    forward.assert_called_once_with(CUDAGraphMode.NONE)
    torch.npu.synchronize.assert_called_once()


def test_batch_deduplicates_across_shapes_and_reuses_cache(runtime, tmp_path):
    dumps = [
        {
            "opcompile": {"same.json": "shape 4", "blacklisted.json": "ignored"},
            "debug": {"ignored.json": "not selected"},
        },
        {"debug": {"same.json": "shape 1", "duplicate.json": "shape 4"}},
    ]
    for name, expect_cache in (("cold", False), ("warm", True)):
        completed: set[str] = set()
        root = tmp_path / name
        root.mkdir()
        runtime.dumps = dumps.copy()
        batch = static_kernel_batch.StaticKernelCompileBatch(runtime, _options(), root, completed)
        for _ in dumps:
            forward = Mock()
            batch.collect(forward)
            forward.assert_called_once_with(CUDAGraphMode.NONE)
        assert not completed
        result = batch.flush()
        assert (result.unique_jsons, result.compiler_calls, result.cache_hits) == (2, not expect_cache, expect_cache)
        assert len(completed) == 2
        assert batch.flush() is result

        next_root = tmp_path / f"{name}-next"
        next_root.mkdir()
        runtime.dumps = dumps.copy()
        next_batch = static_kernel_batch.StaticKernelCompileBatch(runtime, _options(), next_root, completed)
        for _ in dumps:
            next_batch.collect(Mock())
        assert next_batch.flush().unique_jsons == 0
    assert runtime.compilations == [({"shape 4", "shape 1"}, _options())]
    assert torch.npu._aclnn_reselect_static_kernel_with_path.call_count == 2


@pytest.mark.parametrize("stage", ["compile", "install", "lease", "reselect"])
def test_failed_batch_does_not_publish_success(stage, runtime, tmp_path, monkeypatch):
    root = tmp_path / "batch"
    root.mkdir()
    completed: set[str] = set()
    runtime.dumps = [{"opcompile": {"op.json": "shape 4"}}]
    if stage == "compile":
        monkeypatch.setattr(runtime, "static_compile", Mock(return_value=False))
    elif stage == "install":
        runtime.fail_install = True
    elif stage == "lease":
        monkeypatch.setattr(runtime, "_acquire_uninstall_script_lock", Mock())
    else:
        torch.npu._aclnn_reselect_static_kernel_with_path.side_effect = RuntimeError("reselect failed")
    batch = static_kernel_batch.StaticKernelCompileBatch(runtime, _options(), root, completed)
    batch.collect(Mock())
    with pytest.raises(RuntimeError):
        batch.flush()
    assert not completed
    assert not runtime._compiled_op_set
    assert not runtime.cache


def test_capture_batches_and_restores_inputs_in_original_order(runtime):
    descs = [BatchExecutionDescriptor(CUDAGraphMode.FULL, n, num_reqs=n) for n in (32, 4, 1)]
    manager = SimpleNamespace(_capture_descs={CUDAGraphMode.FULL: descs}, _max_full_descs_to_capture=2)
    runtime.dumps = [{"opcompile": {"op.json": str(desc.num_tokens)}} for desc in descs[:2]]
    events: list[object] = []
    shared = None
    torch.npu._aclnn_reselect_static_kernel_with_path.side_effect = lambda path: events.append("selected")

    def factory(desc, warmup):
        nonlocal shared
        token = object()
        shared = token
        events.append(("prepare", desc.num_tokens, warmup))

        def forward(mode):
            assert shared is token
            assert mode == CUDAGraphMode.NONE  # The pinned vLLM also uses NONE to capture FULL graphs.
            events.append(("forward", desc.num_tokens, warmup))

        return forward

    coordinator = capture.CaptureStaticKernelCoordinator(manager, factory, _options(), runtime)
    for desc in descs[:2]:
        coordinator.create_prepared_forward(desc, warmup=True)(CUDAGraphMode.NONE)
        coordinator.create_prepared_forward(desc, warmup=False)(CUDAGraphMode.NONE)

    assert len(runtime.compilations) == 1
    assert events == [
        ("prepare", 32, True),
        ("forward", 32, True),
        ("prepare", 4, True),
        ("forward", 4, True),
        "selected",
        ("prepare", 32, True),
        ("forward", 32, True),
        ("prepare", 32, False),
        ("forward", 32, False),
        ("prepare", 4, True),
        ("forward", 4, True),
        ("prepare", 4, False),
        ("forward", 4, False),
    ]


def test_all_descriptors_share_one_compile_across_graph_modes(runtime):
    piecewise = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 32, num_reqs=None)
    full = [BatchExecutionDescriptor(CUDAGraphMode.FULL, n, num_reqs=n) for n in (4, 1)]
    manager = SimpleNamespace(
        _capture_descs={CUDAGraphMode.PIECEWISE: [piecewise], CUDAGraphMode.FULL: full},
        _max_full_descs_to_capture=None,
    )
    runtime.dumps = [
        # Two JSONs reach the old jobs budget before any FULL descriptor is dumped.
        {"opcompile": {"op.json": "piecewise", "shared.json": "shared op"}},
        {"opcompile": {"op.json": "full 4", "shared.json": "shared op"}},
        {"opcompile": {"op.json": "full 1"}},
    ]
    factory = Mock(side_effect=lambda desc, warmup: Mock())
    coordinator = capture.CaptureStaticKernelCoordinator(manager, factory, _options(), runtime)
    pw_forward = coordinator.create_prepared_forward(piecewise, warmup=True)
    pw_forward(CUDAGraphMode.NONE)
    assert not runtime.dumps
    assert runtime.compilations == [({"piecewise", "shared op", "full 4", "full 1"}, _options())]
    pw_forward(CUDAGraphMode.PIECEWISE)
    for desc in full:
        coordinator.create_prepared_forward(desc, warmup=True)(CUDAGraphMode.NONE)
    assert len(runtime.compilations) == 1


def test_capture_failure_stops_before_ordinary_warmup(runtime):
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 4, num_reqs=4)
    manager = SimpleNamespace(_capture_descs={CUDAGraphMode.FULL: [desc]}, _max_full_descs_to_capture=None)
    runtime.dumps = [{"opcompile": {"op.json": "full 4"}}]
    runtime.fail_install = True
    factory = Mock(return_value=Mock())
    coordinator = capture.CaptureStaticKernelCoordinator(manager, factory, _options(), runtime)
    with pytest.raises(RuntimeError, match="package installation failed"):
        coordinator.create_prepared_forward(desc, warmup=True)(CUDAGraphMode.NONE)
    factory.assert_called_once_with(desc, warmup=True)
    assert not coordinator.descriptors_ready_for_capture


@pytest.mark.parametrize(
    ("batch_enabled", "backend_supported", "world_size"),
    [
        (False, True, 1),
        (True, False, 1),
        (True, True, 1),
        (True, True, 2),
    ],
)
def test_capture_selects_batch_or_per_descriptor_warmup(
    runtime, monkeypatch, batch_enabled, backend_supported, world_size
):
    package: Any = ModuleType("npugraph_ex._acl_concrete_graph")
    package.static_kernel = runtime
    monkeypatch.setitem(sys.modules, package.__name__, package)
    if not backend_supported:
        monkeypatch.setattr(runtime, "_compute_opc_compile_jobs", lambda explicit_jobs: "2")
    config = SimpleNamespace(
        enable_static_kernel=True, enable_static_kernel_batch=batch_enabled, enable_npugraph_ex=False
    )
    monkeypatch.setattr(capture, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=config))
    monkeypatch.setattr(static_kernel_batch, "static_kernel_compile_options", lambda config: _options())
    backend_probe = Mock(wraps=capture.get_static_kernel_batch_backend)
    monkeypatch.setattr(capture, "get_static_kernel_batch_backend", backend_probe)
    if world_size > 1:
        monkeypatch.setattr(static_kernel_batch, "_supports_multi_card_batch", lambda _: True)
        runtime._merge_dump_json = Mock()
    prepare = Mock(side_effect=lambda forward, config: forward(CUDAGraphMode.NONE))
    monkeypatch.setattr(capture, "prepare_static_kernels", prepare)
    manager = object.__new__(capture.ModelAclGraphManager)
    descs = [BatchExecutionDescriptor(CUDAGraphMode.FULL, size, num_reqs=size) for size in (4, 1)]
    manager._capture_descs = {CUDAGraphMode.FULL: descs}
    manager._max_full_descs_to_capture = None
    manager.ubatch_runner = None
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(world_size=world_size, data_parallel_size=1),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        speculative_config=None,
        model_config=SimpleNamespace(supports_multimodal_inputs=False, is_encoder_decoder=False),
        is_mm_encoder_only=False,
    )
    runtime.dumps = [{"opcompile": {"op.json": f"shape {desc.num_tokens}"}} for desc in descs]

    def upstream_capture(manager, factory):
        for desc in descs:
            factory(desc, warmup=True)(CUDAGraphMode.NONE)
            factory(desc, warmup=False)(CUDAGraphMode.NONE)

    warmups = {desc: Mock() for desc in descs}
    formal_captures = {desc: Mock() for desc in descs}
    factory = Mock(side_effect=lambda desc, warmup: warmups[desc] if warmup else formal_captures[desc])
    capture._wrap_capture(upstream_capture)(manager, factory)
    batched = batch_enabled and backend_supported and world_size == 1
    assert len(runtime.compilations) == int(batched)
    assert prepare.call_count == (0 if batched else len(descs))
    for desc in descs:
        assert warmups[desc].call_count == (2 if batched else 1)
        formal_captures[desc].assert_called_once_with(CUDAGraphMode.NONE)
        if not batched:
            prepare.assert_any_call(warmups[desc], config)
    if batch_enabled:
        backend_probe.assert_called_once_with(manager.vllm_config)
    else:
        backend_probe.assert_not_called()


@pytest.mark.parametrize("batch_enabled", [False, True])
@pytest.mark.parametrize("breakable_piecewise", [False, True])
def test_main_capture_restores_inputs_and_prepares_formal_capture_outside_graph(
    runtime, monkeypatch, batch_enabled, breakable_piecewise
):
    config = SimpleNamespace(
        enable_static_kernel=True, enable_static_kernel_batch=batch_enabled, enable_npugraph_ex=False
    )
    monkeypatch.setattr(capture, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=config))
    monkeypatch.setattr(capture, "get_static_kernel_batch_backend", lambda _: (runtime, None))
    monkeypatch.setattr(static_kernel_batch, "static_kernel_compile_options", lambda _: _options())
    prepare = Mock(side_effect=lambda forward, _: forward(CUDAGraphMode.NONE))
    monkeypatch.setattr(capture, "prepare_static_kernels", prepare)
    descs = [BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 32, num_reqs=None)]
    descs.extend(BatchExecutionDescriptor(CUDAGraphMode.FULL, size, num_reqs=size) for size in (4, 1))
    manager = object.__new__(capture.ModelAclGraphManager)
    manager._capture_descs = {
        mode: [d for d in descs if d.cg_mode == mode] for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL)
    }
    manager._max_full_descs_to_capture = None
    manager.ubatch_runner = None
    manager.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1),
    )
    runtime.dumps = [{"opcompile": {"op.json": str(desc.num_tokens)}} for desc in descs]
    shared = None
    capturing = False
    forwards = []

    def factory(desc):
        nonlocal shared
        assert not capturing, "Main must prepare inputs before entering the graph context"
        shared = token = object()

        def forward(mode):
            assert shared is token, "Lookahead collection must not leave stale inputs"
            if capturing:
                assert mode == desc.cg_mode
                assert len(runtime.compilations) == int(batch_enabled)
            forwards.append((desc, mode))

        return forward

    def upstream_capture(manager, create_forward):
        nonlocal capturing
        for desc in descs:
            forward = create_forward(desc)
            forward(CUDAGraphMode.NONE)
            if desc.cg_mode == CUDAGraphMode.FULL or breakable_piecewise:
                forward = create_forward(desc)
            capturing = True
            try:
                forward(desc.cg_mode)
            finally:
                capturing = False

    capture._wrap_capture(upstream_capture)(manager, factory)
    assert len(runtime.compilations) == int(batch_enabled)
    assert prepare.call_count == (0 if batch_enabled else len(descs))
    assert [(desc, mode) for desc, mode in forwards if mode != CUDAGraphMode.NONE] == [
        (desc, desc.cg_mode) for desc in descs
    ]
    assert sum(mode == CUDAGraphMode.NONE for _, mode in forwards) == len(descs) * (2 if batch_enabled else 1)


class _ThreadGroup:
    """Model blocking collectives with independent rank state and finite waits."""

    def __init__(self, monkeypatch, size=2):
        self.state = local()
        self.world_size = size
        self.barrier = Barrier(size, timeout=5)
        self.values = [None] * size
        for name in ("get_world_size", "all_gather_object"):
            monkeypatch.setattr(torch.distributed, name, getattr(self, name))

    def get_world_size(self, group=None):
        return self.world_size

    def rank(self):
        return self.state.rank

    def size(self):
        return self.world_size

    def all_gather_object(self, output, value, group=None):
        assert group is self
        self.values[self.state.rank] = deepcopy(value)
        self.barrier.wait()
        output[:] = deepcopy(self.values)
        self.barrier.wait()


@pytest.mark.parametrize("empty_rank", [None, 0, 1, "all"])
@pytest.mark.parametrize("with_leases", [False, True])
def test_multi_card_flush_merges_once_and_reselects_on_every_rank(
    runtime, tmp_path, monkeypatch, empty_rank, with_leases
):
    group = _ThreadGroup(monkeypatch)
    backends = []
    batches = []
    selected_on = []
    for rank in range(2):
        backend: Any = ModuleType(f"rank{rank}")
        backend.__dict__.update(runtime.__dict__)
        backend._compiled_op_set = set()
        backend._installed_run_pkgs = set()
        backend._uninstall_paths = [f"earlier-rank{rank}/uninstall.sh"]
        backend._uninstall_script_locks = {}
        if not with_leases:
            del backend._uninstall_script_locks
            del backend._acquire_uninstall_script_lock
        backends.append(backend)
        root = tmp_path / f"rank{rank}"
        root.mkdir()
        batch = static_kernel_batch.StaticKernelCompileBatch(backend, _options(), root, set(), group)
        if empty_rank not in (rank, "all"):
            for name, contents in (("op.json", "shared shape"), ("shape.json", f"rank{rank} shape")):
                path = batch.selected_dir / name
                path.write_text(contents)
                batch._compile_keys.add(f"{backend.get_op_hash(path)}:{batch._config_str}")
        batches.append(batch)

    def merge(directories, output):
        # Hash deduplication and collision preservation as in the real backend.
        selected = output / "merged"
        selected.mkdir()
        contents = {path.read_text() for directory in directories for path in directory.glob("*.json")}
        for index, content in enumerate(contents):
            (selected / f"op{index}.json").write_text(content)
        return selected if contents else None

    def lock(script):
        backends[group.state.rank]._uninstall_script_locks[script] = (os.getpid(), 42)

    for backend in backends:
        backend._merge_dump_json = merge
        if with_leases:
            backend._acquire_uninstall_script_lock = lock

    # The root installer in this fixture updates runtime's installation state.
    def install(directory):
        backends[0]._current_install_path = tmp_path / "isolated"
        backends[0]._owns_install_path = os.getpid()
        backends[0]._uninstall_paths.append("isolated/uninstall.sh")
        backends[0]._installed_run_pkgs.update(backends[0].get_op_hash(p) for p in directory.glob("*.run"))

    backends[0]._install_run_packages = install
    backends[1]._install_run_packages = Mock(side_effect=AssertionError("only root may install"))
    torch.npu._aclnn_reselect_static_kernel_with_path.side_effect = lambda path: selected_on.append(group.state.rank)

    def flush(rank):
        group.state.rank = rank
        return batches[rank].flush()

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(flush, rank) for rank in range(2)]
        results = [future.result(timeout=10) for future in futures]
    assert results[0] == results[1]
    if empty_rank == "all":
        assert not runtime.compilations
        assert not selected_on
    else:
        assert len(runtime.compilations) == 1
        assert len(runtime.compilations[0][0]) == (3 if empty_rank is None else 2)
        assert sorted(selected_on) == [0, 1]
        assert all(backend._current_install_path == tmp_path / "isolated" for backend in backends)
        assert backends[0]._owns_install_path == os.getpid()
        assert backends[1]._owns_install_path is None
        assert backends[0]._installed_run_pkgs and not backends[1]._installed_run_pkgs
        assert backends[1]._uninstall_paths == [
            "earlier-rank1/uninstall.sh",
            "earlier-rank0/uninstall.sh",
            "isolated/uninstall.sh",
        ]
        assert not hasattr(backends[1], "_sync_static_kernel_install_info")
        if with_leases:
            assert all(backend._uninstall_script_locks for backend in backends)
        else:
            assert all(not hasattr(backend, "_uninstall_script_locks") for backend in backends)
    assert all(batch._completed_ops == batch._compile_keys for batch in batches)


@pytest.mark.parametrize("stage", ["compile", "install", "peer_lease", "peer_reselect", "merge"])
def test_multi_card_failure_is_reported_to_all_ranks(runtime, tmp_path, monkeypatch, stage):
    group = _ThreadGroup(monkeypatch)
    batches = []
    for rank in range(2):
        root = tmp_path / f"rank{rank}"
        root.mkdir()
        batch = static_kernel_batch.StaticKernelCompileBatch(runtime, _options(), root, set(), group)
        path = batch.selected_dir / "op.json"
        path.write_text("shared shape")
        batch._compile_keys.add(f"{runtime.get_op_hash(path)}:{batch._config_str}")
        batches.append(batch)

    def merge(directories, output):
        selected = output / "merged"
        selected.mkdir()
        (selected / "op.json").write_text("shared shape")
        return selected

    runtime._merge_dump_json = merge
    if stage == "compile":
        runtime.static_compile = Mock(return_value=False)
    elif stage == "install":
        runtime.fail_install = True
    elif stage == "merge":
        runtime._merge_dump_json = Mock(return_value=None)
    elif stage == "peer_lease":
        original_lock = runtime._acquire_uninstall_script_lock

        def lock(script):
            if group.state.rank == 1:
                raise RuntimeError("peer lease failed")
            original_lock(script)

        runtime._acquire_uninstall_script_lock = lock
    else:

        def reselect(path):
            if group.state.rank == 1:
                raise RuntimeError("peer reselect failed")

        torch.npu._aclnn_reselect_static_kernel_with_path.side_effect = reselect

    def flush(rank):
        group.state.rank = rank
        with pytest.raises(RuntimeError, match="failed") as error:
            batches[rank].flush()
        return str(error.value)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(flush, rank) for rank in range(2)]
        errors = [future.result(timeout=10) for future in futures]
    assert errors[0] == errors[1]
    assert not runtime._compiled_op_set
    assert all(not batch._completed_ops and batch._result is None for batch in batches)


@pytest.mark.parametrize(
    ("tp", "dp", "pp", "local_size", "supported"),
    [
        (2, 1, 1, 2, True),
        (4, 1, 1, 4, True),
        (2, 2, 1, 2, True),
        (1, 2, 1, 1, True),
        (2, 1, 2, 4, False),
        (4, 1, 1, 2, False),
    ],
)
def test_multi_card_backend_supports_single_node_tp_dp(runtime, monkeypatch, tp, dp, pp, local_size, supported):
    monkeypatch.setattr(static_kernel_batch, "get_node_count", lambda: 1)
    package: Any = ModuleType("npugraph_ex._acl_concrete_graph")
    package.static_kernel = runtime
    monkeypatch.setitem(sys.modules, package.__name__, package)
    runtime._merge_dump_json = Mock()
    runtime._uninstall_paths = []
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            world_size=tp * pp,
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            pipeline_parallel_size=pp,
            local_world_size=local_size,
        ),
        speculative_config=None,
        model_config=SimpleNamespace(supports_multimodal_inputs=False, is_encoder_decoder=False),
        is_mm_encoder_only=False,
    )
    backend, reason = static_kernel_batch.get_static_kernel_batch_backend(config)
    assert (backend is runtime) == supported
    assert (reason is None) == supported


def test_multi_card_wrapper_checks_capture_plans_before_dump(runtime, monkeypatch):
    group = _ThreadGroup(monkeypatch)
    config = SimpleNamespace(
        enable_static_kernel=True,
        enable_static_kernel_batch=True,
        enable_npugraph_ex=False,
        enable_super_kernel=True,
    )
    monkeypatch.setattr(capture, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=config))
    monkeypatch.setattr(capture, "get_static_kernel_batch_backend", lambda config: (runtime, None))
    monkeypatch.setattr(capture, "static_kernel_compile_options", lambda config: _options())
    monkeypatch.setattr(capture, "get_tp_group", lambda: SimpleNamespace(ranks=[0, 1]))
    torch.npu._get_deterministic_level = lambda: 0
    upstream = Mock()

    def run(rank):
        group.state.rank = rank
        manager = object.__new__(capture.ModelAclGraphManager)
        manager.static_kernel_compile_group = group
        manager.vllm_config = SimpleNamespace(
            compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
            parallel_config=SimpleNamespace(enable_expert_parallel=False),
        )
        manager.ubatch_runner = None
        manager._max_full_descs_to_capture = None
        manager._capture_descs = {
            CUDAGraphMode.FULL: [BatchExecutionDescriptor(CUDAGraphMode.FULL, rank + 1, num_reqs=rank + 1)]
        }
        with pytest.raises(RuntimeError, match="capture plans differ"):
            capture._wrap_capture(upstream)(manager, Mock())

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, rank) for rank in range(2)]
        for future in futures:
            future.result(timeout=10)
    upstream.assert_not_called()
    assert not runtime.compilations


def test_multi_card_collection_failure_does_not_enter_flush(runtime, monkeypatch):
    group = _ThreadGroup(monkeypatch)
    coordinators = []
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 4, num_reqs=4)
    manager = SimpleNamespace(_capture_descs={CUDAGraphMode.FULL: [desc]}, _max_full_descs_to_capture=None)
    flush = Mock(side_effect=AssertionError("must not flush after failed collection"))
    monkeypatch.setattr(static_kernel_batch.StaticKernelCompileBatch, "flush", flush)

    def collect(self, forward):
        if group.state.rank == 1:
            raise RuntimeError("peer dump failed")

    monkeypatch.setattr(static_kernel_batch.StaticKernelCompileBatch, "collect", collect)
    for _ in range(2):
        coordinators.append(capture.CaptureStaticKernelCoordinator(manager, Mock(), _options(), runtime, group))

    def run(rank):
        group.state.rank = rank
        with pytest.raises(RuntimeError, match="peer dump failed"):
            coordinators[rank].create_prepared_forward(desc, warmup=True)(CUDAGraphMode.NONE)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, rank) for rank in range(2)]
        for future in futures:
            future.result(timeout=10)
    flush.assert_not_called()
    assert all(not coordinator.descriptors_ready_for_capture for coordinator in coordinators)


def test_batch_group_covers_all_dp_tp_workers(monkeypatch):
    monkeypatch.setattr(static_kernel_batch, "get_node_count", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 2)
    setup = Mock()
    store = Mock()
    prefix_store = Mock()
    monkeypatch.setattr(static_kernel_batch, "init_gloo_process_group", setup)
    monkeypatch.setattr(static_kernel_batch, "create_tcp_store", store)
    monkeypatch.setattr(torch.distributed, "PrefixStore", prefix_store)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            world_size=2,
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=2,
            local_world_size=2,
        )
    )
    compilation = SimpleNamespace(enable_static_kernel_batch=True, static_kernel_compile_port=34011)
    assert static_kernel_batch.create_static_kernel_batch_group(config, compilation) is setup.return_value
    setup.assert_called_once_with(prefix_store.return_value, 2, 4, static_kernel_batch._COMPILE_GROUP_TIMEOUT)
    assert store.call_args.args == ("127.0.0.1", 34011)
    assert not store.call_args.kwargs["is_master"]
    compilation.static_kernel_compile_port = None
    assert static_kernel_batch.create_static_kernel_batch_group(config, compilation) is None
    compilation.static_kernel_compile_port = 34011
    monkeypatch.setattr(static_kernel_batch, "get_node_count", lambda: 2)
    assert static_kernel_batch.create_static_kernel_batch_group(config, compilation) is None
    monkeypatch.setattr(static_kernel_batch, "get_node_count", lambda: 1)
    config.parallel_config.enable_elastic_ep = True
    assert static_kernel_batch.create_static_kernel_batch_group(config, compilation) is None
    store.assert_called_once()


@pytest.mark.parametrize("expert_parallel", [False, True])
@pytest.mark.parametrize("symlink_cwd", [False, True])
def test_dp_capture_plans_only_need_to_match_within_communicating_groups(
    runtime, monkeypatch, tmp_path, expert_parallel, symlink_cwd
):
    group = _ThreadGroup(monkeypatch, size=4)
    if symlink_cwd:
        shared = tmp_path / "shared"
        shared.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(shared, target_is_directory=True)
        monkeypatch.setattr(
            Path, "cwd", classmethod(lambda cls: alias if getattr(group.state, "rank", 0) % 2 else shared)
        )
    config = SimpleNamespace(
        enable_static_kernel=True,
        enable_static_kernel_batch=True,
        enable_npugraph_ex=False,
        enable_super_kernel=True,
    )
    monkeypatch.setattr(capture, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=config))
    monkeypatch.setattr(capture, "get_static_kernel_batch_backend", lambda config: (runtime, None))
    monkeypatch.setattr(capture, "static_kernel_compile_options", lambda config: _options())
    monkeypatch.setattr(static_kernel_batch, "static_kernel_compile_options", lambda config: _options())
    monkeypatch.setattr(
        capture,
        "get_tp_group",
        lambda: SimpleNamespace(ranks=[0, 1] if group.state.rank < 2 else [2, 3]),
    )
    torch.npu._get_deterministic_level = lambda: 0
    collected = [[] for _ in range(4)]

    def collect(batch, forward):
        forward(CUDAGraphMode.NONE)
        collected[group.state.rank].append(forward.size)

    monkeypatch.setattr(static_kernel_batch.StaticKernelCompileBatch, "collect", collect)
    monkeypatch.setattr(
        static_kernel_batch.StaticKernelCompileBatch,
        "flush",
        lambda batch: static_kernel_batch.StaticKernelBatchResult(0, 0, 0),
    )

    def upstream_capture(manager, factory):
        for desc in manager._capture_descs[CUDAGraphMode.FULL]:
            factory(desc, True)(CUDAGraphMode.NONE)

    upstream = Mock(side_effect=upstream_capture)

    def run(rank):
        group.state.rank = rank
        manager = object.__new__(capture.ModelAclGraphManager)
        manager.static_kernel_compile_group = group
        manager.vllm_config = SimpleNamespace(
            compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
            parallel_config=SimpleNamespace(enable_expert_parallel=expert_parallel),
        )
        manager.ubatch_runner = None
        manager._max_full_descs_to_capture = None
        # Each DP replica has its own list; TP peers share the same list.
        sizes = [4] if rank < 2 else [4, 1]
        manager._capture_descs = {
            CUDAGraphMode.FULL: [BatchExecutionDescriptor(CUDAGraphMode.FULL, n, num_reqs=n) for n in sizes]
        }
        if expert_parallel:
            with pytest.raises(RuntimeError, match="capture plans differ"):
                capture._wrap_capture(upstream)(manager, Mock())
        else:
            capture._wrap_capture(upstream)(manager, lambda desc, warmup: Mock(size=desc.num_tokens))

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(run, rank) for rank in range(4)]
        for future in futures:
            future.result(timeout=10)
    assert upstream.call_count == (0 if expert_parallel else 4)
    assert collected == ([[], [], [], []] if expert_parallel else [[4], [4], [4, 1], [4, 1]])
