#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""Regression tests for the trace runtime fixes: the VLLM_ASCEND_TRACE=1 import gate, the
fail-open hot path, the one-file-per-process log sink, the read-only chat request id, the
vLLM 0.35.0 hook points and the step key that survives the real EngineCore -> worker IPC.
"""

import asyncio
import importlib
import logging
import os
import re
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from starlette.requests import Request as RawRequest
from vllm import SamplingParams
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata, UsageInfo
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    DeltaMessage,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

import vllm_ascend.trace.utils as trace_utils
from vllm_ascend.trace import patcher
from vllm_ascend.trace.prof_wrapper import CLEANUP_KEY, marker_prof_wrapper

NAMELIST_PATH = Path(trace_utils.__file__).with_name("tracelogger_namelist.yml")
WRAPPED_ATTR = "__vllm_ascend_trace_wrapped__"
_MISSING = object()
DONE_FRAME = "data: [DONE]\n\n"

# Captured at import time, before any test applies a trace patch.
_PRISTINE_STREAM_GENERATOR = OpenAIServingChat.__dict__["chat_completion_stream_generator"]


class ActionLog:
    """Stands in for ``log_action`` and records ``(action, request_id)`` pairs."""

    def __init__(self, fail=False):
        self.actions = []
        self.fail = fail

    def __call__(self, action, request_id, role=None, timestamp=None):
        if self.fail:
            raise OSError("disk full")
        self.actions.append((action, request_id, timestamp))


def _platform_patch():
    return importlib.import_module("vllm_ascend.patch.platform.patch_trace")


def _step_key():
    return importlib.import_module("vllm_ascend.trace.step_key")


def _target(scope, module_suffix, function_name):
    matches = [
        target
        for target in _namelist_targets(scope)
        if target["module"].endswith(module_suffix) and target["function_name"] == function_name
    ]
    assert matches, f"no {scope} trace target {module_suffix}:{function_name} in {NAMELIST_PATH.name}"
    return matches[0]


def _namelist_targets(scope):
    with NAMELIST_PATH.open("r", encoding="utf-8") as file:
        targets = yaml.safe_load(file)["targets"]
    return [target for target in targets if target.get("trace_scope") == scope]


def _params(target):
    return {"entry_operation": target.get("entry_operation"), "exit_operation": target.get("exit_operation")}


def _namespace(obj, args=(), kwargs=None, result=None):
    """The per-call namespace ``prof_wrapper`` hands to the entry / exit snippets of one call."""
    return {"self": obj, "args": args, "kwargs": kwargs or {}, "result": result}


def _exec(snippet, namespace):
    exec(snippet, namespace)


def _raw_request(request_id_header=None):
    headers = [] if request_id_header is None else [(b"x-request-id", request_id_header.encode())]
    return RawRequest({"type": "http", "headers": headers})


def _chat_request():
    return ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], model="m")


def _new_request_step(req_id="chatcmpl-abc"):
    """A real ``SchedulerOutput`` that schedules ``req_id`` as a new request."""
    return SchedulerOutput(
        scheduled_new_reqs=[
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=[1, 2, 3],
                mm_features=[],
                sampling_params=SamplingParams(max_tokens=8),
                pooling_params=None,
                block_ids=([1, 2],),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=[1, 2, 3],
            )
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={req_id: 3},
        total_num_scheduled_tokens=3,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def _sse(delta=None, usage=None):
    """One streamed chunk, serialised the way ``chat_completion_stream_generator`` does it."""
    choices = (
        []
        if usage is not None
        else [ChatCompletionResponseStreamChoice(index=0, delta=delta, logprobs=None, finish_reason=None)]
    )
    chunk = ChatCompletionStreamResponse(model="m", choices=choices, usage=usage)
    return f"data: {chunk.model_dump_json(exclude_unset=True, exclude_none=not chunk.choices)}\n\n"


def _fake_scheduler():
    return SimpleNamespace(
        running=[],
        waiting=[],
        requests={},
        kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 100)),
        kv_cache_config=SimpleNamespace(num_blocks=1000),
    )


def _reset_trace_state():
    _step_key().reset_step_keys()


def _reload_platform_patch(monkeypatch, enabled, original=_PRISTINE_STREAM_GENERATOR):
    """Import the platform patch module the way ``vllm_ascend.patch.platform`` does, under ``enabled``."""
    if enabled:
        monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    else:
        monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    patcher._APPLIED_SCOPES.discard("platform")
    for name in ("status", "_vllm_ascend_trace_status_patched"):
        if name in Request.__dict__:
            delattr(Request, name)
    OpenAIServingChat.chat_completion_stream_generator = original
    return importlib.reload(_platform_patch())


@pytest.fixture(autouse=True)
def _restore_patched_classes():
    """Undo every class attribute and module state a trace test may install."""
    snapshots = []
    for scope in ("platform", "worker"):
        for target in _namelist_targets(scope):
            module_name, _, class_name = target["module"].partition(":")
            try:
                module = importlib.import_module(module_name)
                owner = getattr(module, class_name) if class_name else module
            except (ImportError, AttributeError):
                continue
            snapshots.append((owner, target["function_name"], owner.__dict__.get(target["function_name"], _MISSING)))
    snapshots.append((Request, "status", Request.__dict__.get("status", _MISSING)))
    snapshots.append(
        (
            Request,
            "_vllm_ascend_trace_status_patched",
            Request.__dict__.get("_vllm_ascend_trace_status_patched", _MISSING),
        )
    )
    snapshots.append(
        (
            OpenAIServingChat,
            "chat_completion_stream_generator",
            OpenAIServingChat.__dict__.get("chat_completion_stream_generator", _MISSING),
        )
    )
    applied_scopes = set(patcher._APPLIED_SCOPES)
    yield
    for owner, name, value in snapshots:
        if value is _MISSING:
            if name in owner.__dict__:
                delattr(owner, name)
        else:
            setattr(owner, name, value)
    patcher._APPLIED_SCOPES.clear()
    patcher._APPLIED_SCOPES.update(applied_scopes)
    _reset_trace_state()


@pytest.fixture
def action_log(monkeypatch):
    log = ActionLog()
    monkeypatch.setattr(trace_utils, "log_action", log)
    monkeypatch.setattr(trace_utils, "log_raw", lambda message: None)
    return log


@pytest.fixture
def raw_log(monkeypatch):
    lines = []
    monkeypatch.setattr(trace_utils, "log_raw", lines.append)
    monkeypatch.setattr(trace_utils, "log_action", ActionLog())
    return lines


@contextmanager
def _frozen_time(monkeypatch, now):
    with monkeypatch.context() as patched:
        patched.setattr(time, "time", lambda: now)
        yield


def test_switch_off_leaves_vllm_classes_untouched(monkeypatch):
    _reload_platform_patch(monkeypatch, enabled=False)

    assert "status" not in Request.__dict__
    assert OpenAIServingChat.chat_completion_stream_generator is _PRISTINE_STREAM_GENERATOR
    assert "platform" not in patcher._APPLIED_SCOPES


def test_switch_on_patches_vllm_classes(monkeypatch):
    _reload_platform_patch(monkeypatch, enabled=True)

    assert isinstance(Request.__dict__.get("status"), property)
    patched_generator = OpenAIServingChat.chat_completion_stream_generator
    assert patched_generator is not _PRISTINE_STREAM_GENERATOR
    assert patched_generator.__wrapped__ is _PRISTINE_STREAM_GENERATOR
    assert "platform" in patcher._APPLIED_SCOPES


def test_worker_switch_off_and_on_gate_on_the_environment(monkeypatch):
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    patcher._APPLIED_SCOPES.discard("worker")
    importlib.reload(importlib.import_module("vllm_ascend.patch.worker.patch_trace"))
    assert "worker" not in patcher._APPLIED_SCOPES

    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    patcher._APPLIED_SCOPES.discard("worker")
    importlib.reload(importlib.import_module("vllm_ascend.patch.worker.patch_trace"))
    assert "worker" in patcher._APPLIED_SCOPES
    assert getattr(NPUModelRunner.execute_model, WRAPPED_ATTR, False)


def test_failing_operation_is_logged_once_and_disabled(caplog):
    params = {
        "entry_operation": "raise RuntimeError('broken snippet')\n",
        "exit_operation": "pass\n",
    }

    def original(self, value):
        return value * 2

    wrapped = marker_prof_wrapper(original, params)
    with caplog.at_level(logging.ERROR, logger="vllm_ascend.trace.prof_wrapper"):
        assert wrapped(None, 21) == 42
        assert wrapped(None, 1) == 2
    failures = [record for record in caplog.records if "failed and is disabled" in record.message]
    assert len(failures) == 1

    # a snippet that does not even compile is reported at wrap time and never raises
    marker_prof_wrapper(lambda self: None, {"entry_operation": "def (", "exit_operation": None})
    assert any("does not compile" in record.message for record in caplog.records)


def test_entry_and_exit_operations_share_the_namespace(monkeypatch):
    monkeypatch.delenv("TRACE_NS_TEST", raising=False)
    params = {
        "entry_operation": "trace_marker = 'sent-by-entry'\n",
        "exit_operation": "import os\nos.environ['TRACE_NS_TEST'] = trace_marker\n",
    }

    def original(self):
        return "ok"

    wrapped = marker_prof_wrapper(original, params)
    try:
        assert wrapped(None) == "ok"
        assert os.environ["TRACE_NS_TEST"] == "sent-by-entry"
    finally:
        os.environ.pop("TRACE_NS_TEST", None)


def test_cleanup_runs_on_normal_return_and_on_exception():
    def original(self):
        if self.raise_now:
            raise ValueError("engine failed")
        return "ok"

    params = {"entry_operation": f"{CLEANUP_KEY} = lambda: self.calls.append('cleanup')\n"}
    wrapped = marker_prof_wrapper(original, params)

    caller = SimpleNamespace(raise_now=False, calls=[])
    assert wrapped(caller) == "ok"
    assert caller.calls == ["cleanup"]
    raiser = SimpleNamespace(raise_now=True, calls=[])
    with pytest.raises(ValueError):
        wrapped(raiser)
    assert raiser.calls == ["cleanup"]


def test_schedule_guard_is_released_when_schedule_raises(monkeypatch):
    target = _target("platform", "sched.scheduler:Scheduler", "schedule")

    def original(self, throttle_prefills=False):
        raise RuntimeError("engine step failed")

    wrapped = marker_prof_wrapper(original, _params(target))
    scheduler = _fake_scheduler()
    monkeypatch.setattr(trace_utils, "log_action", ActionLog())

    with pytest.raises(RuntimeError):
        wrapped(scheduler)

    assert not getattr(scheduler, "_vllm_ascend_trace_in_schedule", False)
    namespace = _namespace(_fake_scheduler())
    _exec(target["entry_operation"], namespace)
    assert namespace["self"]._vllm_ascend_trace_in_schedule


def test_get_or_set_chat_request_id_is_read_only():
    request = SimpleNamespace(request_id=None)

    request_id = trace_utils.get_or_set_chat_request_id(request, _raw_request("client-7"))

    assert request_id == "chatcmpl-client-7"
    assert not hasattr(request, "raw_request_id")
    assert "chatcmpl-" in trace_utils.get_or_set_chat_request_id(SimpleNamespace())


@pytest.fixture
def trace_dir(tmp_path, monkeypatch):
    directory = tmp_path / "trace"
    monkeypatch.setattr(trace_utils, "trace_output_directory", str(directory))
    return directory


def test_threads_share_one_file_per_process(trace_dir):
    def worker(index):
        for i in range(20):
            trace_utils.log_action(f"act-{index}", f"req-{i}")

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    files = sorted(p.name for p in trace_dir.iterdir())
    assert files == [f"log_pid_{os.getpid()}.log"]  # one file, not one per thread
    content = (trace_dir / files[0]).read_text(encoding="utf-8")
    assert content.count("<<<Action: act-") == 120
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - <<<Action: .*", content.splitlines()[0])


@pytest.mark.skipif(not any(os.path.isdir(d) for d in ("/proc/self/fd", "/dev/fd")), reason="nowhere to count fds")
def test_fd_count_is_stable_across_thread_churn(trace_dir):
    fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"  # macOS uses /dev/fd
    trace_utils.log_action("warmup", "req-0")
    baseline = len(os.listdir(fd_dir))

    for _ in range(3):
        threads = [threading.Thread(target=lambda: trace_utils.log_action("a", "r")) for _ in range(8)]
        for thread in threads:
            thread.start()
            thread.join()

    assert len(os.listdir(fd_dir)) == baseline


def test_close_trace_writers_closes_and_reopens_the_same_file(trace_dir):
    trace_utils.log_action("first", "req-1")
    trace_utils.close_trace_writers()
    first = (trace_dir / f"log_pid_{os.getpid()}.log").read_text(encoding="utf-8")
    assert "<<<Action: first" in first

    trace_utils.log_action("second", "req-1")
    second = (trace_dir / f"log_pid_{os.getpid()}.log").read_text(encoding="utf-8")
    assert "<<<Action: first" in second and "<<<Action: second" in second


def test_writing_to_an_unusable_directory_is_fail_open(tmp_path):
    not_a_directory = tmp_path / "file.log"
    not_a_directory.write_text("x", encoding="utf-8")

    trace_utils.safe_print(str(not_a_directory), "must not raise")
    trace_utils.log_action("a", "r", role=None)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_forked_child_writes_to_its_own_file(trace_dir):
    trace_utils.log_action("parent", "req-1")

    child_pid = os.fork()
    if child_pid == 0:
        try:
            trace_utils.log_action("child", "req-1")
        finally:
            os._exit(0)
    os.waitpid(child_pid, 0)

    assert {p.name for p in trace_dir.iterdir()} == {
        f"log_pid_{os.getpid()}.log",
        f"log_pid_{child_pid}.log",
    }


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_fork_while_locks_are_held_does_not_deadlock_the_child(trace_dir):
    with trace_utils._HANDLERS_LOCK, _step_key()._LOCK:
        child_pid = os.fork()  # the child rebinds both locks instead of taking the inherited ones
    if child_pid == 0:
        trace_utils.log_action("child", "req-1")
        _step_key().worker_step_key(_new_request_step())
        os._exit(0)
    deadline = time.monotonic() + 10
    while (reaped := os.waitpid(child_pid, os.WNOHANG)) == (0, 0) and time.monotonic() < deadline:
        time.sleep(0.05)
    if reaped == (0, 0):  # regression: do not leave the hung child around
        os.kill(child_pid, signal.SIGKILL)
        reaped = os.waitpid(child_pid, 0)
    assert os.waitstatus_to_exitcode(reaped[1]) == 0


def test_role_is_unknown_and_underscore_free(monkeypatch):
    monkeypatch.delenv("ROLE", raising=False)
    assert trace_utils.get_role() == "unknown"
    monkeypatch.setenv("ROLE", " pre_fill_ ")
    assert trace_utils.get_role() == "pre-fill"


def test_normalize_request_id_keeps_hex_suffixes():
    # vLLM 0.35.0 does not append an engine suffix; a user id must survive normalisation
    assert trace_utils.normalize_request_id("chatcmpl-job-00000001") == "chatcmpl-job-00000001"
    assert trace_utils.request_id_from_obj(SimpleNamespace(raw_request_id="abc-12345678")) == "abc-12345678"


def test_upstream_scheduler_is_vllms_own_base_class(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    patch = _reload_platform_patch(monkeypatch, enabled=False)

    upstream = patch._upstream_scheduler()
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    assert upstream.__module__ == "vllm.v1.core.sched.scheduler"
    assert upstream.__name__ == "Scheduler"
    assert upstream in AsyncScheduler.__mro__


def test_chat_request_id_is_remembered_for_render_and_reset_by_cleanup(monkeypatch, action_log):
    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    patch = _reload_platform_patch(monkeypatch, enabled=False)
    monkeypatch.setenv("ROLE", "prefill")

    chat = _target("platform", "chat_completion.serving:OpenAIServingChat", "create_chat_completion")
    render = _target("platform", "chat_completion.serving:OpenAIServingChat", "render_chat_request")

    request = _chat_request()
    namespace = _namespace(SimpleNamespace(), args=(request, _raw_request("client-9")))
    _exec(chat["entry_operation"], namespace)
    assert ("PD api server get request", "chatcmpl-client-9", None) in action_log.actions
    assert patch.chat_trace_request_id(request) == "chatcmpl-client-9"

    _exec(render["entry_operation"], _namespace(SimpleNamespace(), args=(request,)))
    assert ("Get prefill engine request and start pickle", "chatcmpl-client-9", None) in action_log.actions

    namespace[CLEANUP_KEY]()
    assert patch.chat_trace_request_id(request) is None


def test_create_chat_completion_exit_falls_back_to_the_response_id(monkeypatch, action_log):
    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    _reload_platform_patch(monkeypatch, enabled=False)
    monkeypatch.setenv("ROLE", "prefill")
    raw_request = SimpleNamespace(state=SimpleNamespace())
    raw_request.state.request_metadata = RequestResponseMetadata(request_id="chatcmpl-late")
    # an empty request_id cannot be resolved at the entry: only the response carries the id
    request = _chat_request()
    request.request_id = ""
    namespace = _namespace(SimpleNamespace(), args=(request, raw_request))
    chat = _target("platform", "chat_completion.serving:OpenAIServingChat", "create_chat_completion")

    with _frozen_time(monkeypatch, 100.0):
        _exec(chat["entry_operation"], namespace)
    assert not action_log.actions
    namespace["result"] = SimpleNamespace()

    with _frozen_time(monkeypatch, 200.0):
        _exec(chat["exit_operation"], namespace)

    # the record stands for the arrival (100.0), not the return (200.0)
    assert ("PD api server get request", "chatcmpl-late", 100.0) in action_log.actions


def test_create_chat_completion_cleanup_releases_context_when_the_call_raises(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    patch = _reload_platform_patch(monkeypatch, enabled=False)
    target = _target("platform", "chat_completion.serving:OpenAIServingChat", "create_chat_completion")

    async def original(self, request, raw_request=None):
        raise RuntimeError("client disconnected")

    wrapped = marker_prof_wrapper(original, _params(target))
    server = SimpleNamespace()

    async def scenario():
        with pytest.raises(RuntimeError):
            await wrapped(server, _chat_request(), _raw_request("gone"))
        return patch.chat_trace_request_id(request_after)

    request_after = _chat_request()
    assert asyncio.run(scenario()) is None


def _run_stream(monkeypatch, frames):
    """Drive the patched stream generator over a fake original that yields raw SSE ``frames``."""

    async def original(self, *args, **kwargs):
        for frame in frames:
            yield frame

    patch = _reload_platform_patch(monkeypatch, enabled=True, original=original)
    logged, yielded = [], []

    def log(action, request_id, role=None, timestamp=None):
        logged.append((action, request_id))

    monkeypatch.setattr(patch, "log_action", log)
    stream = OpenAIServingChat.chat_completion_stream_generator(*([None] * 3 + ["req-stream"]))
    asyncio.run(_collect(stream, yielded))
    return yielded, logged


async def _collect(stream, sink):
    async for item in stream:
        sink.append(item)


def test_stream_wrapper_counts_only_chunks_with_generated_content(monkeypatch):
    from vllm.entrypoints.generate.base.protocol import DeltaFunctionCall, DeltaToolCall

    tool_call = DeltaToolCall(index=1, function=DeltaFunctionCall(name="get", arguments='{"q":'))
    frames = [
        _sse(DeltaMessage(role="assistant", content="")),  # role announcement: empty delta
        _sse(usage=UsageInfo(prompt_tokens=3, completion_tokens=1, total_tokens=4)),  # usage-only chunk
        _sse(DeltaMessage(tool_calls=[DeltaToolCall(id="1", type="function", index=0)])),  # tool call id
        _sse(DeltaMessage(tool_calls=[tool_call])),  # tool call arguments
        _sse(DeltaMessage(content="Hello")),  # first generated text token
        _sse(DeltaMessage(content=" world")),  # second
        _sse(DeltaMessage(content=" !")),  # third
        _sse(DeltaMessage(content=" !")),  # fourth: no fourth record exists
        DONE_FRAME,
    ]

    yielded, logged = _run_stream(monkeypatch, frames)

    assert yielded == frames
    assert [action for action, _ in logged] == [
        "First decode output token",
        "Second decode output token",
        "Third decode output token",
        "Finish decode pickle and start response",
    ]


def test_schedule_entry_of_a_super_call_records_each_step_once(monkeypatch):
    monkeypatch.setenv("ROLE", "decode")
    log = ActionLog()
    monkeypatch.setattr(trace_utils, "log_action", log)
    target = _target("platform", "sched.scheduler:Scheduler", "schedule")
    entry, exit_op = target["entry_operation"], target["exit_operation"]

    scheduler = _fake_scheduler()
    scheduler.waiting = [SimpleNamespace(request_id="w1")]
    step = _new_request_step()
    outer_ns = _namespace(scheduler)  # a subclass calling super().schedule(): sets the guard
    _exec(entry, outer_ns)
    inner_ns = _namespace(scheduler, result=step)  # the wrapped base class: must skip
    _exec(entry, inner_ns)
    _exec(exit_op, inner_ns)
    outer_ns["result"] = step
    _exec(exit_op, outer_ns)

    actions = [action for action, _, _ in log.actions]
    assert actions.count("try to schedule in waiting queue") == 1
    assert actions.count("Start to send output") == 1
    assert scheduler._vllm_ascend_trace_in_schedule
    outer_ns[CLEANUP_KEY]()
    assert not scheduler._vllm_ascend_trace_in_schedule


def test_overlapping_execute_model_steps_keep_their_own_timing(monkeypatch, raw_log):
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(trace_utils, "ip_str", "10.0.0.9")
    target = _target("worker", "model_runner:NPUModelRunner", "execute_model")
    step1, step2 = (
        _namespace(SimpleNamespace(), args=(_new_request_step(),)),
        _namespace(SimpleNamespace(), args=(_new_request_step(),)),
    )

    with _frozen_time(monkeypatch, 100.000):
        _exec(target["entry_operation"], step1)
    with _frozen_time(monkeypatch, 100.048):
        _exec(target["entry_operation"], step2)
    with _frozen_time(monkeypatch, 100.080):
        _exec(target["exit_operation"], step1)
        _exec(target["exit_operation"], step2)

    mains = [line.split("|") for line in raw_log if line.startswith("profile_mainmodel:")]
    assert len(mains) == 2
    (start1, end1, cost1, _), (start2, end2, cost2, _) = (fields[1:5] for fields in mains)
    assert (float(start1), float(end1), float(cost1)) == (100.000, 100.080, pytest.approx(80.0))
    assert (float(start2), float(end2), float(cost2)) == (100.048, 100.080, pytest.approx(32.0))


def test_engine_core_queue_hooks_are_fail_open(monkeypatch):
    monkeypatch.setenv("ROLE", "prefill")
    log = ActionLog()
    monkeypatch.setattr(trace_utils, "log_action", log)
    put_calls = []

    entry = _target("platform", "engine.core:EngineCoreProc", "process_input_sockets")["entry_operation"]

    queue = SimpleNamespace(put_nowait=lambda item: put_calls.append(item))
    _exec(entry, _namespace(SimpleNamespace(input_queue=queue)))
    _exec(entry, _namespace(SimpleNamespace(input_queue=queue)))

    queue.put_nowait("not-a-pair")
    assert put_calls == ["not-a-pair"]


def test_step_key_survives_the_real_msgpack_round_trip():
    step_key = _step_key()
    step = _new_request_step("chatcmpl-abc")
    step.engine_core_str = "4711-1700000000.0"

    decoded = MsgpackDecoder().decode(MsgpackEncoder().encode(step))

    assert isinstance(decoded, dict) and "engine_core_str" not in decoded
    assert step_key.scheduler_step_key(step) == step_key.worker_step_key(decoded)
    first, second = step_key.scheduler_step_key(_new_request_step()), step_key.scheduler_step_key(_new_request_step())
    assert first != second and first.rsplit("-", 1)[1] == second.rsplit("-", 1)[1]


def test_empty_and_synthetic_steps_do_not_consume_a_step_index():
    step_key = _step_key()
    empty = SchedulerOutput.make_empty()

    assert step_key.scheduler_step_key(empty) is None
    assert step_key.worker_step_key(MsgpackDecoder().decode(MsgpackEncoder().encode(empty))) is None
    for req_id in ("_warmup-0", "_dummy_req_1", "_context_warmup_x", "_v2_mixed_warmup_y"):
        assert step_key.scheduler_step_key(_new_request_step(req_id)) is None
    assert step_key.scheduler_step_key(_new_request_step()).split("-")[1] == "0000000001"


def test_execute_model_entry_filters_dummy_and_profile_runs(monkeypatch, raw_log):
    monkeypatch.setenv("ROLE", "decode")
    target = _target("worker", "model_runner:NPUModelRunner", "execute_model")
    step_key = _step_key()
    step_key.reset_step_keys()

    dummy_ns = _namespace(SimpleNamespace(), args=(_new_request_step(), None, True))
    _exec(target["entry_operation"], dummy_ns)
    profile_ns = _namespace(SimpleNamespace(), kwargs={"scheduler_output": _new_request_step(), "is_profile": True})
    _exec(target["entry_operation"], profile_ns)
    real_ns = _namespace(SimpleNamespace(), args=(_new_request_step(),))
    _exec(target["entry_operation"], real_ns)
    _exec(target["exit_operation"], real_ns)

    assert dummy_ns["trace_step_key"] is None and profile_ns["trace_step_key"] is None
    assert [line for line in raw_log if "profile_mainmodel:" in line]
    assert step_key.worker_step_key(_new_request_step()).split("-")[1] == "0000000002"


def test_propose_entry_filters_dummy_runs_by_keyword(monkeypatch):
    monkeypatch.setenv("ROLE", "prefill")
    log = ActionLog()
    monkeypatch.setattr(trace_utils, "log_action", log)
    target = _target("worker", "speculator:AscendMultiModuleMTPSpeculator", "propose")
    batch = SimpleNamespace(req_ids=["chatcmpl-mtp"], num_tokens=2)

    dummy_ns = _namespace(SimpleNamespace(), args=(batch,), kwargs={"dummy_run": True})
    _exec(target["entry_operation"], dummy_ns)
    real_ns = _namespace(SimpleNamespace(), args=(batch,))
    _exec(target["entry_operation"], real_ns)

    assert [action for action, _, _ in log.actions] == ["Prefill start execute mtp model"]


def test_mtp_line_carries_the_current_worker_step_key(monkeypatch, raw_log):
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(trace_utils, "ip_str", "10.0.0.9")
    step_key = _step_key()
    key = step_key.worker_step_key(_new_request_step("chatcmpl-mtp"))

    propose = _target("worker", "speculator:AscendTargetDependentARSpeculator", "propose")
    batch = SimpleNamespace(req_ids=["chatcmpl-mtp"], num_tokens=2)
    namespace = _namespace(SimpleNamespace(), args=(batch,))
    with _frozen_time(monkeypatch, 300.0):
        _exec(propose["entry_operation"], namespace)
    with _frozen_time(monkeypatch, 300.5):
        namespace["trace_mtp_model_start_time"] = namespace.get("trace_mtp_model_start_time") or 300.0
        _exec(propose["exit_operation"], namespace)

    assert raw_log == [f"profile_mtpmodel: decode_10.0.0.9|300.0|300.5|500.0|{key}"]


def test_profile_line_of_the_scheduler_joins_the_worker_key(monkeypatch, raw_log):
    """The schedule exit and the worker execute_model entry derive the same key from one step."""
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(trace_utils, "ip_str", "10.0.0.9")
    step_key = _step_key()
    step = _new_request_step("chatcmpl-join")

    schedule = _target("platform", "sched.scheduler:Scheduler", "schedule")
    update = _target("platform", "patch_trace:UpstreamScheduler", "update_from_output")
    scheduler = _fake_scheduler()
    with _frozen_time(monkeypatch, 100.0):
        _exec(schedule["exit_operation"], _namespace(scheduler, result=step))
    with _frozen_time(monkeypatch, 100.5):
        _exec(update["exit_operation"], _namespace(scheduler, args=(step,), result={}))

    profile_lines = [line for line in raw_log if line.startswith("profile:")]
    assert len(profile_lines) == 1
    assert profile_lines[0].rsplit("|", 1)[1] == step.engine_core_str
    decoded = MsgpackDecoder().decode(MsgpackEncoder().encode(step))
    assert step_key.worker_step_key(decoded) == step.engine_core_str
