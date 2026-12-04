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
method = load_definition(
    "model_state.py",
    "prepare_attn_with_engram",
    {
        "CUDAGraphMode": MODE,
        "ThreadPoolExecutor": ThreadPoolExecutor,
        "graph_logger": SimpleNamespace(info_once=lambda *args: None),
    },
    True,
)
lookup = load_definition("model_state.py", "_lookup_engram_rows", {})


class Ticket:
    def __init__(self, future, events):
        self.future, self.events = future, events

    def wait(self):
        self.future.result(timeout=3)

    def finish(self):
        self.wait()
        self.events.append("upload_scatter")


def fixture_state(metadata_error=False, lookup_error=False, eligible=True):
    entered, release = Event(), Event()
    events = []
    pool = ThreadPoolExecutor(max_workers=1)
    state = SimpleNamespace(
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
        rope_state=object(),
        _engram_lookup_executor=pool,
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
            release.set()
        if metadata_error:
            raise ValueError("metadata failure")
        return "metadata_result"

    state.prepare_engram_inputs = prepare
    state._prepare_attn_metadata = metadata
    return state, pool, events


REQUESTS = object()


def test_real_method_overlaps_and_joins_before_publication():
    state, pool, events = fixture_state()
    batch = SimpleNamespace(has_prefill=False)
    try:
        assert method(state, batch, REQUESTS, MODE.FULL) == "metadata_result"
        assert events == ["lookup_begin", "metadata", "lookup_end", "upload_scatter"]
        assert batch.hy4_prepared_engram_inputs == {"prepared_engram": "same_graph_buffers"}
        assert state._engram_pending_rows is None and state._engram_defer_lookup is False
    finally:
        pool.shutdown()


@pytest.mark.parametrize("metadata_error,lookup_error", [(True, False), (False, True)])
def test_failure_drains_cpu_task_without_publishing(metadata_error, lookup_error):
    state, pool, events = fixture_state(metadata_error, lookup_error)
    batch = SimpleNamespace(has_prefill=False)
    try:
        with pytest.raises((ValueError, RuntimeError)):
            method(state, batch, REQUESTS, MODE.FULL)
        assert "lookup_end" in events and "upload_scatter" not in events
        assert not hasattr(batch, "hy4_prepared_engram_inputs")
        assert state._engram_pending_rows is None and not state._engram_defer_lookup
    finally:
        pool.shutdown()


def test_unsupported_path_retains_original_metadata_call():
    state, pool, events = fixture_state(eligible=False)
    try:
        assert method(state, SimpleNamespace(), REQUESTS, MODE.FULL) == "metadata_result"
        assert not events and not hasattr(state, "_engram_pending_rows")
    finally:
        pool.shutdown()


def test_native_error_is_not_swallowed():
    with pytest.raises(RuntimeError, match="contract failed: -2"):
        lookup(lambda *args: -2, (1, 2))


def test_batch_result_is_consumed_once_with_original_positions():
    prepare = load_definition("model_state.py", "prepare_inputs", {}, True)
    positions = object()
    state = SimpleNamespace(rope_state=SimpleNamespace(get_positions=lambda n: positions))
    prepared = {"prepared_engram": object()}
    batch = SimpleNamespace(hy4_prepared_engram_inputs=prepared, num_tokens_after_padding=48)
    assert prepare(state, batch, REQUESTS) is prepared
    assert prepared["positions"] is positions
    assert not hasattr(batch, "hy4_prepared_engram_inputs")
