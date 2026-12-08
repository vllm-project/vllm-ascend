# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the actual candidate's task lifecycle without loading a model."""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load_definition(filename, name, namespace, method=False):
    tree = ast.parse((ROOT / "vllm_ascend/models/hy_v4_flash" / filename).read_text())
    nodes = [n for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body] if method else tree.body
    node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]


MODE = SimpleNamespace(FULL="FULL")


class BaseState:
    def finish_execution(self, *, failed):
        self.events.append(("base_cleanup", failed))


def load_state():
    path = ROOT / "vllm_ascend/models/hy_v4_flash/model_state.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FlashModelState")
    methods = {"prepare_attn_with_engram", "prepare_inputs", "_finish_engram_rows", "finish_execution"}
    cls.bases = [ast.Name(id="BaseState", ctx=ast.Load())]
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    namespace = {
        "BaseState": BaseState,
        "CUDAGraphMode": MODE,
        "ThreadPoolExecutor": ThreadPoolExecutor,
        "graph_logger": SimpleNamespace(info_once=lambda *args: None),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), namespace)
    return namespace["FlashModelState"]


State = load_state()
lookup = load_definition("model_state.py", "_lookup_engram_rows", {})


class Ticket:
    def __init__(self, future, events):
        self.future, self.events = future, events

    def wait(self):
        self.future.result(timeout=3)

    def finish(self):
        self.wait()
        self.events.append("upload_scatter")


def fixture_state(metadata_error=False, lookup_error=False, eligible=True, release_in_metadata=False):
    entered, release = Event(), Event()
    events = []
    pool = ThreadPoolExecutor(max_workers=1)
    state = State()
    state.__dict__.update(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
            )
        ),
        _can_fuse_rope_hash=lambda batch: eligible,
        _reuse_eager_embeddings=False,
        _flash_model=SimpleNamespace(uses_dfly=True),
        prompt_embeds_state=None,
        mm_pruner=None,
        rope_state=SimpleNamespace(get_positions=lambda n: "positions"),
        _engram_lookup_executor=pool,
        events=events,
        release=release,
    )

    def prepare(batch, req_states, rope_state=None):
        assert req_states is REQUESTS

        def native():
            events.append("lookup_begin")
            entered.set()
            assert release.wait(3)
            events.append("lookup_end")
            if lookup_error:
                raise RuntimeError("native failure")

        state._engram_pending_rows = Ticket(pool.submit(native), events)
        return {"prepared_engram": "same_graph_buffers"}

    def metadata(*args, **kwargs):
        if eligible:
            assert entered.wait(3)
            assert not state._engram_pending_rows.future.done()
            events.append("metadata")
            if release_in_metadata or metadata_error:
                release.set()
        if metadata_error:
            raise ValueError("metadata failure")
        return "metadata_result"

    state.prepare_engram_inputs = prepare
    state._prepare_attn_metadata = metadata
    return state, pool, events


REQUESTS = object()


def test_lookup_remains_pending_during_embedding_and_joins_before_model_inputs():
    state, pool, events = fixture_state()
    batch = SimpleNamespace(has_prefill=False, num_tokens_after_padding=48)
    try:
        assert state.prepare_attn_with_engram(batch, REQUESTS, MODE.FULL) == "metadata_result"
        assert events == ["lookup_begin", "metadata"]
        assert batch.hy4_prepared_engram_inputs == {"prepared_engram": "same_graph_buffers"}
        # The paired engine runs embedding preparation between these hooks.
        assert not state._engram_pending_rows.future.done()
        events.append("embedding")
        state.release.set()
        prepared = state.prepare_inputs(batch, REQUESTS)
        assert prepared == {"prepared_engram": "same_graph_buffers", "positions": "positions"}
        events.append("replay")
        assert events == ["lookup_begin", "metadata", "embedding", "lookup_end", "upload_scatter", "replay"]
        assert not hasattr(batch, "hy4_prepared_engram_inputs")
        assert state._engram_pending_rows is None and state._engram_defer_lookup is False
        state.finish_execution(failed=False)
        assert events[-1] == ("base_cleanup", False)
    finally:
        state.release.set()
        pool.shutdown()


@pytest.mark.parametrize("metadata_error,lookup_error", [(True, False), (False, True)])
def test_failure_drains_cpu_task_without_publishing(metadata_error, lookup_error):
    state, pool, events = fixture_state(metadata_error, lookup_error, release_in_metadata=True)
    batch = SimpleNamespace(has_prefill=False, num_tokens_after_padding=48)
    try:
        with pytest.raises((ValueError, RuntimeError)):
            state.prepare_attn_with_engram(batch, REQUESTS, MODE.FULL)
            state.prepare_inputs(batch, REQUESTS)
        assert "lookup_end" in events and "upload_scatter" not in events
        assert not hasattr(batch, "hy4_prepared_engram_inputs")
        assert state._engram_pending_rows is None and not state._engram_defer_lookup
    finally:
        state.release.set()
        pool.shutdown()


def test_unsupported_path_retains_original_metadata_call():
    state, pool, events = fixture_state(eligible=False)
    try:
        assert state.prepare_attn_with_engram(SimpleNamespace(), REQUESTS, MODE.FULL) == "metadata_result"
        assert not events and not hasattr(state, "_engram_pending_rows")
    finally:
        pool.shutdown()


def test_native_error_is_not_swallowed():
    with pytest.raises(RuntimeError, match="contract failed: -2"):
        lookup(lambda *args: -2, (1, 2))


def test_batch_result_is_consumed_once_with_original_positions():
    positions = object()
    state = State()
    state.rope_state = SimpleNamespace(get_positions=lambda n: positions)
    prepared = {"prepared_engram": object()}
    batch = SimpleNamespace(hy4_prepared_engram_inputs=prepared, num_tokens_after_padding=48)
    assert state.prepare_inputs(batch, REQUESTS) is prepared
    assert prepared["positions"] is positions
    assert not hasattr(batch, "hy4_prepared_engram_inputs")


@pytest.mark.parametrize("lookup_error", [False, True])
def test_embedding_failure_drains_lookup_and_always_runs_parent_cleanup(lookup_error):
    state, pool, events = fixture_state(lookup_error=lookup_error)
    batch = SimpleNamespace(has_prefill=False)
    try:
        state.prepare_attn_with_engram(batch, REQUESTS, MODE.FULL)
        state.release.set()
        if lookup_error:
            with pytest.raises(RuntimeError, match="native failure"):
                state.finish_execution(failed=True)
        else:
            state.finish_execution(failed=True)
        assert "lookup_end" in events and "upload_scatter" not in events
        assert events[-1] == ("base_cleanup", True)
        assert state._engram_pending_rows is None
    finally:
        state.release.set()
        pool.shutdown()


def test_position_failure_leaves_lookup_for_execution_cleanup():
    state, pool, events = fixture_state()
    batch = SimpleNamespace(has_prefill=False, num_tokens_after_padding=48)

    def bad_positions(n):
        raise ValueError("positions failed")

    try:
        state.prepare_attn_with_engram(batch, REQUESTS, MODE.FULL)
        state.rope_state.get_positions = bad_positions
        with pytest.raises(ValueError, match="positions failed"):
            state.prepare_inputs(batch, REQUESTS)
        state.release.set()
        state.finish_execution(failed=True)
        assert state._engram_pending_rows is None
        assert "upload_scatter" not in events
    finally:
        state.release.set()
        pool.shutdown()


def test_join_failure_clears_ticket_and_does_not_repeat_upload():
    state = State()

    class BadUpload:
        def finish(self):
            raise RuntimeError("upload failed")

    state._engram_pending_rows = BadUpload()
    with pytest.raises(RuntimeError, match="upload failed"):
        state._finish_engram_rows(upload=True)
    assert state._engram_pending_rows is None
    state._finish_engram_rows(upload=True)


@pytest.mark.parametrize("mapped", [(True, True), (True, False), (False, False)])
def test_prepare_engram_rows_uses_uva_only_when_every_layer_is_mapped(mapped):
    calls = []
    prepare = load_definition(
        "model_state.py",
        "_prepare_engram_rows",
        {
            "logger": SimpleNamespace(info_once=lambda *_: None),
            "try_prepare_engram_rows": lambda *_, **__: calls.append("cpu") or True,
        },
        True,
    )
    embeddings = tuple(
        SimpleNamespace(
            has_decode_bf16_mapping=enabled,
            prefetch_rows=lambda hashes, *, out: calls.append((hashes, out)),
        )
        for enabled in mapped
    )
    state = SimpleNamespace(_engram_embeddings=embeddings, _decode_optimizations=True)
    prepare(state, ("hash0", "hash1"), ("out0", "out1"))
    assert calls == ([("hash0", "out0"), ("hash1", "out1")] if all(mapped) else ["cpu"])
