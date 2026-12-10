# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dependency tests; no model, torch, NPU, or server imports."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER = "vllm_ascend/worker/v2/model_runner.py"
STATE = "vllm_ascend/models/hy_v4_flash/model_state.py"


class Graph:
    def __init__(self, tasks=(), providers=None):
        self.tasks = list(tasks)
        self.provider_sizes = providers or {}


class Base:
    def run_fullgraph(self, desc):
        self.selected = self.graphs[desc]
        if getattr(self, "fail", False):
            raise RuntimeError("replay failed")
        return self.selected

    def prepare_attn(self, batch, mode, *args, **kwargs):
        return batch


def load_class(path, name, methods, env, parent=Base, decorators=()):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    for node in cls.body:
        node.decorator_list = [d for d in node.decorator_list if isinstance(d, ast.Name) and d.id in decorators]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[]
    )
    env.update(Base=parent)
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
    return env[name]


ENV = dict(np=np, CUDAGraphMode=NS(FULL="FULL"), UpdatableGraph=Graph, graph_logger=NS(info_once=lambda *a: None))
ENV["logger"] = ENV["graph_logger"]
Manager = load_class(
    ROOT / STATE,
    "FlashAclGraphManager",
    {"has_device_length_only_graph", "_can_replay_short_graph", "run_fullgraph"},
    ENV,
)
State = load_class(
    ROOT / STATE, "FlashModelState", {"can_skip_decode_cpu_length_wait", "prepare_attn", "_prepare_attn_metadata"}, ENV
)
Runner = load_class(ROOT / RUNNER, "NPUModelRunner", {"_can_skip_decode_cpu_length_wait", "_update_seq_lens_cpu"}, ENV)


def setup():
    state = State()
    state._decode_optimizations = True
    state.kvpp_is_dummy_run = False
    state._flash_model = NS(uses_dfly=True)
    state._skip_decode_cpu_length_wait = False
    manager = Manager()
    manager.graphs = {"full": Graph()}
    manager._short_limit = 2048
    manager._short_limits = {"layer": 2048}
    batch = NS(
        req_ids=["a", "b"],
        has_prefill=False,
        idx_mapping_np=np.array([1, 0]),
        prefill_len_np=np.array([131072, 131072]),
        num_computed_prefill_tokens_np=np.array([131072, 131072]),
    )

    # The real descriptor is a frozen, hashable dataclass.
    class Desc:
        cg_mode = "FULL"
        num_reqs = 2
        num_tokens = 12

    desc = Desc()
    manager.graphs[desc] = manager.graphs.pop("full")
    runner = Runner()
    runner.speculative_config = NS(method="draft_model", custom_method="dfly")
    runner.speculator = object()
    runner.sync_spec_pp_cpu_counts = False
    runner.use_pp = False
    runner.pcp_manager = None
    runner.dcp_size = 1
    runner.adaptive_verification = None
    runner.ascend_config = NS(sparse_kv_offload_config=NS(enabled=False))
    runner._prefill_batch_preparer = None
    runner.model_state = state
    runner.cudagraph_manager = manager
    runner.req_states = NS(num_computed_tokens_np=np.array([131091, 131092]), req_id_to_index={"a": 1, "b": 0})
    runner.req_states.num_computed_tokens_cpu = runner.req_states.num_computed_tokens_np
    runner.input_buffers = NS(seq_lens_cpu=np.zeros(2, dtype=np.int32))
    runner._can_skip_spec_cpu_length_sync = lambda: False
    return runner, state, manager, batch, desc


def test_accepts_only_captured_device_length_graph():
    r, _, m, b, d = setup()
    assert r._can_skip_decode_cpu_length_wait(b, d)
    m.graphs[d].tasks.append(object())
    assert not r._can_skip_decode_cpu_length_wait(b, d)
    m.graphs[d] = Graph(providers={"cpu_length": 1})
    assert not r._can_skip_decode_cpu_length_wait(b, d)
    m.graphs[d] = object()
    assert not r._can_skip_decode_cpu_length_wait(b, d)
    m.graphs.clear()
    assert not r._can_skip_decode_cpu_length_wait(b, d)


def test_custom_method_normalization_and_legacy_dfly():
    r, _, _, b, d = setup()
    assert r._can_skip_decode_cpu_length_wait(b, d)
    r.speculative_config = NS(method="dfly")
    assert r._can_skip_decode_cpu_length_wait(b, d)
    r.speculative_config = NS(method="draft_model", custom_method="other")
    assert not r._can_skip_decode_cpu_length_wait(b, d)


@pytest.mark.parametrize(
    "field,value",
    [
        ("use_pp", True),
        ("sync_spec_pp_cpu_counts", True),
        ("pcp_manager", object()),
        ("dcp_size", 2),
        ("adaptive_verification", object()),
        ("_prefill_batch_preparer", object()),
        ("speculator", None),
    ],
)
def test_runner_fallbacks(field, value):
    r, _, _, b, d = setup()
    setattr(r, field, value)
    assert not r._can_skip_decode_cpu_length_wait(b, d)


def test_phase_and_short_prompt_fallbacks():
    r, s, _, b, d = setup()
    for field, value in [
        ("has_prefill", True),
        ("prefill_len_np", np.array([2048, 131072])),
        ("num_computed_prefill_tokens_np", np.array([131071, 131072])),
    ]:
        old = getattr(b, field)
        setattr(b, field, value)
        assert not r._can_skip_decode_cpu_length_wait(b, d)
        setattr(b, field, old)
    d.cg_mode = "NONE"
    assert not r._can_skip_decode_cpu_length_wait(b, d)
    d.cg_mode = "FULL"
    s.kvpp_is_dummy_run = True
    assert not r._can_skip_decode_cpu_length_wait(b, d)


@pytest.mark.parametrize("rejected", [0, 1, 3, 5])
def test_skip_then_eager_consumes_latest_snapshot_with_reordered_requests(rejected):
    r, _, _, b, d = setup()
    ready, waits, copies = [False], [], []

    class Snapshot:
        def __getitem__(self, i):
            assert ready[0], "reading an in-flight D2H snapshot"
            copies.append(i)
            return [131091 - rejected, 131092 - rejected][i]

    def synchronize():
        waits.append(True)
        ready[0] = True

    r.num_computed_tokens_cpu = Snapshot()
    r.num_computed_tokens_event = NS(synchronize=synchronize)
    scheduler = NS(num_scheduled_tokens={"a": 6, "b": 6}, scheduled_cached_reqs=NS(req_ids=["a", "b"]))
    assert r._can_skip_decode_cpu_length_wait(b, d)
    r._update_seq_lens_cpu(scheduler, b.req_ids, skip_wait=True)
    assert not waits and not copies
    np.testing.assert_array_equal(r.input_buffers.seq_lens_cpu, [131098, 131097])
    # Return to eager/mixed with a newer rejection-corrected snapshot. The
    # retained producer/event must be consumed before any exact CPU length.
    d.cg_mode = "NONE"
    assert not r._can_skip_decode_cpu_length_wait(b, d)
    r._update_seq_lens_cpu(scheduler, ["b", "a"])
    assert len(waits) == 1 and copies == [1, 0]
    np.testing.assert_array_equal(r.input_buffers.seq_lens_cpu, [131097 - rejected, 131098 - rejected])


@pytest.mark.parametrize("fail", [False, True])
def test_forces_long_capture_and_restores_graph_after_failure(fail):
    _, state, manager, _, desc = setup()
    long_graph, short_graph = manager.graphs[desc], Graph()
    manager._short_graphs = {desc: short_graph}
    manager.model_runner = NS(model_state=state)
    state.attn_metadata = {"layer": NS(seq_lens=(1, 2))}
    state._skip_decode_cpu_length_wait = True
    manager.fail = fail
    if fail:
        with pytest.raises(RuntimeError):
            manager.run_fullgraph(desc)
    else:
        assert manager.run_fullgraph(desc) is long_graph
    assert manager.selected is long_graph and manager.graphs[desc] is long_graph
    manager.fail = False
    state._skip_decode_cpu_length_wait = False
    assert manager.run_fullgraph(desc) is short_graph
    assert manager.graphs[desc] is long_graph


def test_eager_clears_previous_batch_flag():
    _, s, _, _, _ = setup()
    s._decode_optimizations = False
    s._skip_decode_cpu_length_wait = True
    s.prepare_attn(NS(), "NONE")
    assert s._skip_decode_cpu_length_wait is False


def test_current_batch_request_state_is_forwarded():
    state = State()
    calls = []
    state.prepare_attn_with_engram = lambda *args, **kwargs: calls.append(args) or "prepared"
    current = object()
    batch = NS(hy4_engram_req_states=current)
    assert state.prepare_attn(batch, "FULL") == "prepared"
    assert calls == [(batch, current, "FULL")]


def test_missing_request_state_uses_metadata_fallback():
    state = State()
    calls = []
    state._prepare_attn_metadata = lambda *args, **kwargs: calls.append(args) or "metadata"
    batch = NS()
    assert state.prepare_attn(batch, "NONE") == "metadata"
    assert calls == [(batch, "NONE")]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("updates", ["none", "tasks", "providers", "unknown"])
@pytest.mark.parametrize("fail", [False, True])
def test_hy4_graph_hooks_preserve_replay_and_scope(enabled, updates, fail):
    spec = importlib.util.spec_from_file_location("graph_mask_scope", ROOT / "vllm_ascend/target_prep_masks.py")
    masks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(masks)
    calls = []

    class Upstream:
        def run_fullgraph(self, desc):
            calls.append(("replay", masks._enabled()))
            if fail:
                raise RuntimeError("replay failed")
            return self.graphs[desc]

    class Common(Upstream):
        def run_fullgraph(self, desc):
            return self._updatable_graph_replay(desc, None)

        def _updatable_graph_replay(self, desc, metadata):
            assert isinstance(self.graphs[desc], Graph)
            calls.append(("update", masks._enabled()))
            return super().run_fullgraph(desc)

    env = dict(ENV, ModelCudaGraphManager=Upstream, mask_write_host_scope=masks.mask_write_host_scope)
    cls = load_class(
        ROOT / STATE,
        "FlashAclGraphManager",
        {"run_fullgraph", "_updatable_graph_replay"},
        env,
        parent=Common,
        decorators=("mask_write_host_scope",),
    )
    manager = cls()
    graph = Graph(
        tasks=[object()] if updates == "tasks" else (), providers={"lengths": 1} if updates == "providers" else {}
    )

    class Desc:
        num_reqs = 8
        num_tokens = 48

    desc = Desc()
    manager.graphs = {desc: object() if updates == "unknown" else graph}
    manager.model_runner = NS(model_state=NS(_decode_optimizations=enabled))
    assert not masks._enabled()
    if updates == "unknown":
        with pytest.raises(AssertionError):
            manager.run_fullgraph(desc)
        assert calls == []
    elif fail:
        with pytest.raises(RuntimeError, match="replay failed"):
            manager.run_fullgraph(desc)
    else:
        assert manager.run_fullgraph(desc) is graph
    if updates != "unknown":
        expected = [("replay", enabled)]
        if updates != "none":
            expected.insert(0, ("update", enabled))
        assert calls == expected
    assert not masks._enabled()
