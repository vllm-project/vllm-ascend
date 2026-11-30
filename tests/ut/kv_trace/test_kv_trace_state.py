# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Public block deltas, copied bindings and logical request removal."""

import pytest

from .test_kv_trace_runtime import message, reasons
from .test_kv_trace_runtime import runtime_fixture as runtime_fixture


def test_new_cached_and_resumed_messages(runtime):
    runtime.state.bind(message())
    cached = message(bindings={}, counts={"r": 1}, cached={"r": ([[2]], 128)})
    runtime.state.bind(cached)
    assert runtime.state.requests["r"] == ((1, 2),)
    # Resumed requests are resent through scheduled_new_reqs, so the fresh
    # binding replaces the blocks held before the pause.
    resumed = message(bindings={"r": [[3]]})
    runtime.state.bind(resumed)
    assert runtime.state.requests["r"] == ((3,),)
    assert not reasons(runtime)


def test_unscheduled_native_binding_is_still_recorded(runtime):
    output = message(counts={})
    output.scheduled_new_reqs[0].replay_start = 16
    assert runtime.state.bind(output) == {}
    event = runtime.events[-1]
    assert event["requests"] == {"r": ((1,),)}
    assert event["replay_starts"] == {"r": 16}
    assert not reasons(runtime)


@pytest.mark.parametrize("kind", ["finished", "preempted"])
def test_finished_or_preempted_removes_only_local_request_binding(runtime, kind):
    runtime.state.bind(message(bindings={"A": [[1]], "B": [[1]]}))
    runtime.state.bind(message(bindings={}, counts={}, **{kind: ["A"]}))
    assert runtime.state.requests == {"B": ((1,),)}
    assert not hasattr(runtime.state, "blocks")


def test_caller_mutation_cannot_change_a_saved_binding(runtime):
    output = message()
    runtime.state.bind(output)
    output.scheduled_new_reqs[0].block_ids[0][0] = 7
    assert runtime.state.requests["r"] == ((1,),)


def test_cached_without_new_blocks_preserves_binding(runtime):
    runtime.state.bind(message())
    assert runtime.state.bind(message(bindings={}, counts={"r": 1}, cached={"r": (None, 1)})) == {"r": (1, 1)}
    assert runtime.state.requests["r"] == ((1,),)


@pytest.mark.parametrize("old", [{}, {"r": [[1], [2]]}])
def test_incomplete_cached_binding_is_unavailable(runtime, old):
    runtime.state.bind(message(bindings=old))
    output = message(bindings={}, counts={"r": 1}, cached={"r": ([[3]], 1)})
    assert runtime.state.bind(output) == {"r": (1, 1)}
    assert "r" not in runtime.state.requests
    assert runtime.events[-2] == {
        "event": "kv_trace.check",
        "status": "unavailable",
        "check": "request_binding",
        "request_ids": ["r"],
        "scheduled_requests": {"r": (1, 1)},
    }
    assert runtime.events[-1]["requests"] == {"r": None}
    assert not reasons(runtime)
