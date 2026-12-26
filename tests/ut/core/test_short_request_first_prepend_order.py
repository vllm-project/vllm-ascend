# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

import importlib.util
import sys
import types
from collections import deque
from pathlib import Path


def _load_srf_module():
    repo_root = Path(__file__).resolve().parents[3]
    target = repo_root / "vllm_ascend" / "core" / "short_request_first_scheduler.py"

    stubs: dict[str, types.ModuleType] = {}

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        stubs[name] = mod
        return mod

    for name in (
        "vllm",
        "vllm.logger",
        "vllm.v1",
        "vllm.v1.core",
        "vllm.v1.core.sched",
        "vllm.v1.core.sched.async_scheduler",
        "vllm.v1.core.sched.request_queue",
        "vllm.v1.request",
    ):
        _pkg(name)

    class _DummyLogger:
        def isEnabledFor(self, level: int) -> bool:
            return False

        def info(self, *args, **kwargs) -> None:
            pass

        def debug(self, *args, **kwargs) -> None:
            pass

        def warning_once(self, *args, **kwargs) -> None:
            pass

    class _FCFSQueue(deque):
        def add_request(self, request) -> None:
            self.append(request)

        def pop_request(self):
            return self.popleft()

        def peek_request(self):
            return self[0]

        def prepend_request(self, request) -> None:
            self.appendleft(request)

        def prepend_requests(self, requests) -> None:
            self.extendleft(reversed(list(requests)))

        def remove_request(self, request) -> None:
            self.remove(request)

        def remove_requests(self, requests) -> None:
            remove_set = set(requests)
            kept = [r for r in self if r not in remove_set]
            self.clear()
            self.extend(kept)

    stubs["vllm.logger"].logger = _DummyLogger()  # type: ignore[attr-defined]
    stubs["vllm.v1.core.sched.async_scheduler"].AsyncScheduler = object  # type: ignore[attr-defined]
    stubs["vllm.v1.core.sched.request_queue"].RequestQueue = object  # type: ignore[attr-defined]
    stubs["vllm.v1.core.sched.request_queue"].SchedulingPolicy = types.SimpleNamespace(FCFS="fcfs")  # type: ignore[attr-defined]
    stubs["vllm.v1.core.sched.request_queue"].create_request_queue = lambda policy: _FCFSQueue()  # type: ignore[attr-defined]
    stubs["vllm.v1.request"].Request = object  # type: ignore[attr-defined]
    stubs["vllm.v1.request"].RequestStatus = types.SimpleNamespace(PREEMPTED="preempted")  # type: ignore[attr-defined]

    saved = {k: sys.modules.get(k) for k in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location("_test_srf_scheduler", target)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, _FCFSQueue
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _req(rid: str, prompt_len: int):
    return types.SimpleNamespace(request_id=rid, num_prompt_tokens=prompt_len)


def test_prepend_requests_preserves_fifo_order_within_each_lane():
    mod, fcfs_cls = _load_srf_module()
    q = mod.ShortRequestFirstRequestQueue(policy="fcfs", threshold=256, long_max_wait_ms=0.0)
    q.add_request(_req("s_existing", 10))
    q.add_request(_req("l_existing", 500))

    skipped = fcfs_cls([_req("s1", 10), _req("s2", 20), _req("s3", 30), _req("l1", 400), _req("l2", 500)])
    q.prepend_requests(skipped)

    popped = [q.pop_request().request_id for _ in range(len(q))]
    assert popped == ["s1", "s2", "s3", "s_existing", "l1", "l2", "l_existing"]


def test_prepend_requests_preserves_order_with_immediate_lane():
    mod, fcfs_cls = _load_srf_module()
    q = mod.ShortRequestFirstRequestQueue(
        policy="fcfs",
        threshold=256,
        long_max_wait_ms=0.0,
        immediate_predicate=lambda r: r.request_id.startswith("imm"),
    )
    q.add_request(_req("imm_existing", 10))

    skipped = fcfs_cls([_req("imm1", 10), _req("imm2", 10), _req("s1", 10), _req("s2", 10)])
    q.prepend_requests(skipped)

    popped = [q.pop_request().request_id for _ in range(len(q))]
    assert popped == ["imm1", "imm2", "imm_existing", "s1", "s2"]
