# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from threading import Barrier, local
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend import ascend_forward_context
from vllm_ascend.compilation import static_kernel_batch
from vllm_ascend.worker.v2 import aclgraph_utils
from vllm_ascend.worker.v2 import static_kernel_capture as capture


def _backend(tmp_path):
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
            backend._owns_install_path = os.getpid()
            backend._uninstall_paths.append("isolated/uninstall.sh")
            backend._installed_run_pkgs.update(backend.get_op_hash(p) for p in directory.glob("*.run"))

    def lock(script):
        backend._uninstall_script_locks[script] = (os.getpid(), 42)

    backend._fx_func_run = dump
    backend._merge_dump_json = _merge_jsons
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
    return backend


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    backend = _backend(tmp_path)
    package: Any = ModuleType("npugraph_ex._acl_concrete_graph")
    package.static_kernel = backend
    monkeypatch.setitem(sys.modules, package.__name__, package)

    def options(config):
        return config.copy() if isinstance(config, dict) else _options()

    monkeypatch.setattr(static_kernel_batch, "static_kernel_compile_options", options)
    monkeypatch.setattr(capture, "static_kernel_compile_options", options)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            synchronize=Mock(),
            get_device_name=lambda: "Ascend910B",
            _get_deterministic_level=lambda: 0,
            _aclnn_reselect_static_kernel_with_path=Mock(),
        ),
        raising=False,
    )
    return backend


def _options():
    return {"super_kernel_optimize": True, "disable_static_kernel_compile_cache": False}


@pytest.fixture
def capture_config(runtime, monkeypatch):
    config = SimpleNamespace(enable_static_kernel=True, enable_static_kernel_batch=True, enable_npugraph_ex=False)
    ascend = SimpleNamespace(ascend_compilation_config=config)
    for module in (capture, aclgraph_utils):
        monkeypatch.setattr(module, "get_ascend_config", lambda: ascend)
    return config


def _model_config(world_size=1, data_parallel_size=1, **parallel_options):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            world_size=world_size,
            data_parallel_size=data_parallel_size,
            world_size_across_dp=world_size * data_parallel_size,
            **parallel_options,
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        speculative_config=None,
        model_config=SimpleNamespace(
            supports_multimodal_inputs=False, is_encoder_decoder=False, enable_prompt_embeds=False
        ),
        is_mm_encoder_only=False,
    )


def _full_descriptors(*sizes):
    return [BatchExecutionDescriptor(CUDAGraphMode.FULL, size, num_reqs=size) for size in sizes]


def _graph_manager(descriptors, group=None, **parallel_options):
    manager = object.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.static_kernel_compile_group = group
    manager.vllm_config = _model_config(**parallel_options)
    manager._capture_descs = {
        mode: [desc for desc in descriptors if desc.cg_mode == mode]
        for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL)
    }
    manager._max_full_descs_to_capture = None
    manager.ubatch_runner = None
    manager.cudagraph_mode = CUDAGraphMode.FULL
    manager.use_breakable_cg = False
    manager.max_num_reqs = max((desc.num_tokens for desc in descriptors), default=0)
    manager.is_first_pp_rank = manager.is_last_pp_rank = True
    manager.hidden_states = None
    return manager


def test_device_synchronization_stays_outside_dump_capture(runtime, tmp_path):
    events = []

    def dump(args, forward, kwargs, directory):
        events.append("begin dump")
        forward(*args, **kwargs)
        events.append("end dump")

    runtime._fx_func_run = dump
    torch.npu.synchronize.side_effect = lambda: events.append("sync")
    batch = static_kernel_batch.StaticKernelCompileBatch(runtime, _options(), tmp_path)
    batch.collect(events.append)
    assert events == ["sync", "begin dump", CUDAGraphMode.NONE, "end dump"]
    assert batch.flush() == static_kernel_batch.StaticKernelBatchResult(0, 0, 0)
    assert not runtime.compilations


def test_batch_deduplicates_across_shapes_and_reuses_cache(runtime, tmp_path):
    dumps = [
        {
            "opcompile": {"same.json": "shape 4", "blacklisted.json": "ignored"},
            "debug": {"ignored.json": "not selected"},
        },
        {"debug": {"same.json": "shape 1", "duplicate.json": "shape 4"}},
    ]
    # No knowledge of the installed backend's private job-count API is required.
    original = runtime.static_compile
    assert static_kernel_batch.get_static_kernel_batch_backend(_model_config()) == (runtime, None)
    for name, expect_cache in (("cold", False), ("warm", True)):
        runtime._compiled_op_set.clear()
        root = tmp_path / name
        root.mkdir()
        runtime.dumps = dumps.copy()
        batch = static_kernel_batch.StaticKernelCompileBatch(runtime, _options(), root)
        for _ in dumps:
            forward = Mock()
            batch.collect(forward)
            forward.assert_called_once_with(CUDAGraphMode.NONE)
        result = batch.flush()
        assert (result.unique_jsons, result.compiler_calls, result.cache_hits) == (2, not expect_cache, expect_cache)
        assert runtime._compiled_op_set == batch._compile_keys
        assert batch.flush() is result
    assert runtime.static_compile is original
    assert runtime.compilations == [({"shape 4", "shape 1"}, _options())]
    assert torch.npu._aclnn_reselect_static_kernel_with_path.call_count == 2


@pytest.mark.parametrize("stage", ["compile", "install", "lease", "reselect"])
def test_failed_batch_does_not_publish_success(stage, runtime, tmp_path, monkeypatch):
    runtime.dumps = [{"opcompile": {"op.json": "shape 4"}}]
    if stage == "compile":
        monkeypatch.setattr(runtime, "static_compile", Mock(return_value=False))
    elif stage == "install":
        runtime.fail_install = True
    elif stage == "lease":
        monkeypatch.setattr(runtime, "_acquire_uninstall_script_lock", Mock())
    else:
        torch.npu._aclnn_reselect_static_kernel_with_path.side_effect = RuntimeError("reselect failed")
    batch = static_kernel_batch.StaticKernelCompileBatch(runtime, _options(), tmp_path)
    batch.collect(Mock())
    with pytest.raises(RuntimeError):
        batch.flush()
    if stage == "compile":
        assert not runtime._installed_run_pkgs
    assert not runtime._compiled_op_set
    assert not runtime.cache


@pytest.mark.parametrize(
    ("scenario", "breakable", "skip_last_warmup"),
    [
        ("off", False, False),
        ("off", True, True),
        ("missing_backend", False, False),
        ("missing_group", False, False),
        ("install_failure", False, False),
        ("batch", False, False),
        ("batch", True, False),
        ("batch", False, True),
        ("batch", True, True),
    ],
)
def test_capture_restores_inputs_before_recording(
    runtime, capture_config, monkeypatch, scenario, breakable, skip_last_warmup
):
    capture_config.enable_static_kernel_batch = scenario != "off"
    if scenario == "missing_backend":
        del runtime.static_compile
    if scenario == "missing_group":
        monkeypatch.setattr(static_kernel_batch, "_supports_multi_card_batch", lambda _: True)
    runtime.fail_install = scenario == "install_failure"
    batched = scenario == "batch"
    piecewise = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 32, num_reqs=None)
    descs = [piecewise, *_full_descriptors(4, 1)]
    manager = _graph_manager([*descs, *_full_descriptors(2)], world_size=2 if scenario == "missing_group" else 1)
    manager._max_full_descs_to_capture = 2
    manager.run_pw_graph = lambda model, inputs: model(**inputs)
    runtime.dumps = [{"opcompile": {"op.json": str(desc.num_tokens), "shared.json": "shared"}} for desc in descs]
    forwards = []
    shared = None
    context = SimpleNamespace(cudagraph_runtime_mode=None, additional_kwargs={})
    recording = False

    def prepare_inputs(*args):
        nonlocal shared
        assert not recording
        shared = object()
        return {"token": shared}

    @contextmanager
    def forward_context(*args, cudagraph_runtime_mode, **kwargs):
        context.cudagraph_runtime_mode = cudagraph_runtime_mode
        context.additional_kwargs.clear()
        yield

    def model(input_ids, token, **kwargs):
        assert token is shared, "Collection must restore the current descriptor's inputs"
        if recording:
            assert len(runtime.compilations) == int(batched)
        forwards.append((len(input_ids), context.cudagraph_runtime_mode))
        return torch.zeros(len(input_ids), 1)

    def upstream_capture(manager, factory, progress_bar_desc, stream):
        nonlocal recording
        for desc in descs:
            forward = factory(desc)
            if not skip_last_warmup or desc != descs[-1]:
                manager._warmup_for_capture(forward)
                if desc.cg_mode == CUDAGraphMode.FULL or breakable:
                    forward = factory(desc)
            recording = True
            forward(desc.cg_mode)
            recording = False

    prepare = Mock(side_effect=lambda forward, config: forward(CUDAGraphMode.NONE))
    monkeypatch.setattr(aclgraph_utils, "prepare_static_kernels", prepare)
    monkeypatch.setattr(capture.CudaGraphManager, "capture", upstream_capture)
    monkeypatch.setattr(cudagraph_utils, "prepare_inputs_to_capture", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(cudagraph_utils, "set_forward_context", forward_context)
    monkeypatch.setattr(aclgraph_utils, "communicator_switch", nullcontext)
    for module in (aclgraph_utils, ascend_forward_context):
        monkeypatch.setattr(module, "get_forward_context", lambda: context)
    torch.npu.is_current_stream_capturing = lambda: recording
    model_state = SimpleNamespace(prepare_dummy_inputs=prepare_inputs)
    buffers = SimpleNamespace(input_ids=torch.zeros(32), positions=torch.zeros(32), is_padding=torch.zeros(32))
    expected = [(desc.num_tokens, CUDAGraphMode.NONE) for desc in descs] if batched or runtime.fail_install else []
    failure = (
        pytest.raises(RuntimeError, match="package installation failed") if runtime.fail_install else nullcontext()
    )
    with failure:
        manager.capture(model, model_state, buffers, None, Mock(), [], Mock())

    assert not manager.static_kernel_batch_active
    if batched or runtime.fail_install:
        assert runtime.compilations == [({"32", "4", "1", "shared"}, _options())]
        prepare.assert_not_called()
    else:
        assert not runtime.compilations
        assert prepare.call_count == len(descs) - int(skip_last_warmup)
    if not runtime.fail_install:
        for desc in descs:
            if not skip_last_warmup or desc != descs[-1]:
                expected.append((desc.num_tokens, CUDAGraphMode.NONE))
            expected.append((desc.num_tokens, desc.cg_mode))
    assert forwards == expected


class _ThreadGroup:
    """Model blocking collectives with independent rank state and finite waits."""

    def __init__(self, monkeypatch, size=2):
        self.state = local()
        self.world_size = size
        self.barrier = Barrier(size, timeout=5)
        self.values = [None] * size
        monkeypatch.setattr(torch.distributed, "all_gather_object", self.all_gather_object)

    def run(self, work):
        def worker(rank):
            self.state.rank = rank
            return work(rank)

        with ThreadPoolExecutor(max_workers=self.size()) as executor:
            return list(executor.map(worker, range(self.size()), timeout=10))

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


def _rank_batches(group, tmp_path, empty_rank=None, with_leases=True):
    batches = []
    for rank in range(group.size()):
        root = tmp_path / f"rank{rank}"
        root.mkdir()
        backend = _backend(tmp_path)
        backend._uninstall_paths.append(f"earlier-rank{rank}/uninstall.sh")
        if not with_leases:
            del backend._uninstall_script_locks
            del backend._acquire_uninstall_script_lock
        batch = static_kernel_batch.StaticKernelCompileBatch(backend, _options(), root, group)
        if empty_rank not in (rank, "all"):
            backend.dumps = [{"opcompile": {"op.json": "shared shape", "shape.json": f"rank{rank} shape"}}]
            batch.collect(Mock())
        batches.append(batch)
    return batches


def _merge_jsons(directories, output):
    selected = output / "merged"
    selected.mkdir()
    contents = {path.read_text() for directory in directories for path in directory.glob("*.json")}
    for index, content in enumerate(contents):
        (selected / f"op{index}.json").write_text(content)
    return selected if contents else None


@pytest.mark.parametrize("empty_rank", [None, 0, 1, "all"])
@pytest.mark.parametrize("with_leases", [False, True])
def test_multi_card_flush_merges_once_and_reselects_on_every_rank(
    runtime, tmp_path, monkeypatch, empty_rank, with_leases
):
    group = _ThreadGroup(monkeypatch)
    batches = _rank_batches(group, tmp_path, empty_rank, with_leases)
    backends = [batch.backend for batch in batches]
    selected_on = []
    torch.npu._aclnn_reselect_static_kernel_with_path.side_effect = lambda path: selected_on.append(group.state.rank)

    results = group.run(lambda rank: batches[rank].flush())
    assert results[0] == results[1]
    assert not backends[1].compilations
    if empty_rank == "all":
        assert not backends[0].compilations
        assert not selected_on
    else:
        assert len(backends[0].compilations) == 1
        assert len(backends[0].compilations[0][0]) == (3 if empty_rank is None else 2)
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
        if with_leases:
            assert all(backend._uninstall_script_locks for backend in backends)
        else:
            assert all(not hasattr(backend, "_uninstall_script_locks") for backend in backends)
    assert all(batch.backend._compiled_op_set == batch._compile_keys for batch in batches)


@pytest.mark.parametrize("stage", ["compile", "install", "peer_lease", "peer_reselect", "merge", "incomplete_merge"])
def test_multi_card_failure_is_reported_to_all_ranks(runtime, tmp_path, monkeypatch, stage):
    group = _ThreadGroup(monkeypatch)
    batches = _rank_batches(group, tmp_path)
    root, peer = (batch.backend for batch in batches)
    if stage == "compile":
        root.static_compile = Mock(return_value=False)
    elif stage == "install":
        root.fail_install = True
    elif stage == "merge":
        root._merge_dump_json = Mock(return_value=None)
    elif stage == "incomplete_merge":
        root._merge_dump_json = lambda dirs, output: _merge_jsons(dirs[:1], output)
    elif stage == "peer_lease":
        peer._acquire_uninstall_script_lock = Mock(side_effect=RuntimeError("peer lease failed"))
    else:

        def reselect(path):
            if group.rank() == 1:
                raise RuntimeError("peer reselect failed")

        torch.npu._aclnn_reselect_static_kernel_with_path.side_effect = reselect

    def flush(rank):
        with pytest.raises(RuntimeError, match="failed") as error:
            batches[rank].flush()
        return str(error.value)

    errors = group.run(flush)
    assert errors[0] == errors[1]
    if stage == "incomplete_merge":
        assert "do not match" in errors[0] and not root.compilations
    assert not root._compiled_op_set and not peer._compiled_op_set
    assert all(batch._result is None for batch in batches)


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
    config = _model_config(
        world_size=tp * pp,
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        pipeline_parallel_size=pp,
        local_world_size=local_size,
    )
    backend, reason = static_kernel_batch.get_static_kernel_batch_backend(config)
    assert (backend is runtime) == supported
    assert (reason is None) == supported


def test_batch_group_covers_all_dp_tp_workers(monkeypatch):
    monkeypatch.setattr(static_kernel_batch, "get_node_count", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 2)
    setup = Mock()
    store = Mock()
    prefix_store = Mock()
    monkeypatch.setattr(static_kernel_batch, "init_gloo_process_group", setup)
    monkeypatch.setattr(static_kernel_batch.StatelessProcessGroup, "create", store)
    monkeypatch.setattr(torch.distributed, "PrefixStore", prefix_store)
    config = _model_config(
        world_size=2, tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=2, local_world_size=2
    )
    compilation = SimpleNamespace(enable_static_kernel_batch=True, static_kernel_compile_port=34011)
    assert static_kernel_batch.create_static_kernel_batch_group(config, compilation) is setup.return_value
    setup.assert_called_once_with(prefix_store.return_value, 2, 4, static_kernel_batch._COMPILE_GROUP_TIMEOUT)
    assert store.call_args.args == ("127.0.0.1", 34011, 2, 4)
    compilation.static_kernel_compile_port = None
    assert static_kernel_batch.create_static_kernel_batch_group(config, compilation) is None
    compilation.static_kernel_compile_port = 34011
    monkeypatch.setattr(static_kernel_batch, "get_node_count", lambda: 2)
    assert static_kernel_batch.create_static_kernel_batch_group(config, compilation) is None
    monkeypatch.setattr(static_kernel_batch, "get_node_count", lambda: 1)
    config.parallel_config.enable_elastic_ep = True
    assert static_kernel_batch.create_static_kernel_batch_group(config, compilation) is None
    store.assert_called_once()


@pytest.mark.parametrize(
    ("expert_parallel", "plans", "result"),
    [
        (False, ((4,), (4,), (4, 1), (4, 1)), "batch"),
        (True, ((4,), (4,), (4, 1), (4, 1)), "error"),
        (False, ((), (), (4, 1), (4, 1)), "fallback"),
        (False, ((4,), (1,), (4,), (4,)), "error"),
        (False, ((4,), (4,), (4,), (4,)), "dump_failure"),
    ],
)
@pytest.mark.parametrize("symlink_cwd", [False, True])
def test_dp_capture_plans_only_need_to_match_within_communicating_groups(
    runtime, capture_config, monkeypatch, tmp_path, expert_parallel, plans, result, symlink_cwd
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
    monkeypatch.setattr(capture, "get_static_kernel_batch_backend", lambda _: (runtime, None))
    monkeypatch.setattr(
        capture,
        "get_tp_group",
        lambda: SimpleNamespace(ranks=[0, 1] if group.rank() < 2 else [2, 3]),
    )
    collected: list[list[int]] = [[] for _ in range(4)]

    def collect(batch, forward):
        if result == "dump_failure" and group.rank() == 1:
            raise RuntimeError("peer dump failed")
        forward(CUDAGraphMode.NONE)
        collected[group.rank()].append(forward.size)

    monkeypatch.setattr(static_kernel_batch.StaticKernelCompileBatch, "collect", collect)
    flush = Mock(return_value=static_kernel_batch.StaticKernelBatchResult(0, 0, 0))
    monkeypatch.setattr(static_kernel_batch.StaticKernelCompileBatch, "flush", flush)
    upstream = Mock()

    def upstream_capture(manager, factory, progress_bar_desc, stream):
        upstream()
        for desc in manager._capture_descs[CUDAGraphMode.FULL]:
            factory(desc)(CUDAGraphMode.NONE)

    monkeypatch.setattr(capture.CudaGraphManager, "capture", upstream_capture)

    def run(rank):
        manager = _graph_manager(_full_descriptors(*plans[rank]), group, enable_expert_parallel=expert_parallel)
        capture_descriptors = super(aclgraph_utils.ModelCudaGraphManager, manager).capture
        errors = {"error": "capture plans differ", "dump_failure": "peer dump failed"}
        with pytest.raises(RuntimeError, match=errors[result]) if result in errors else nullcontext():
            capture_descriptors(lambda desc: Mock(size=desc.num_tokens))

    group.run(run)
    assert upstream.call_count == (0 if result == "error" else 4)
    assert flush.call_count == (4 if result == "batch" else 0)
    if result != "dump_failure":
        assert [tuple(sizes) for sizes in collected] == (list(plans) if result == "batch" else [()] * 4)
    assert not runtime.compilations
