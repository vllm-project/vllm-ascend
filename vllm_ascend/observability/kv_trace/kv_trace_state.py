# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-local request bindings reconstructed from native scheduler messages."""

from __future__ import annotations

import threading
from typing import Any

BlockTable = tuple[tuple[int, ...], ...]


class KVCacheState:
    """Keep public binding deltas, without inventing allocation lifetimes."""

    def __init__(self, emit: Any):
        self.emit = emit
        self.requests: dict[str, BlockTable] = {}
        self.group_sizes: dict[int, int] = {}
        self.num_blocks = 0
        self._lock = threading.RLock()

    def configure(self, group_sizes: dict[int, int], num_blocks: int) -> None:
        self.group_sizes = group_sizes
        self.num_blocks = num_blocks

    def bind(self, output: Any) -> dict[str, tuple[int | None, int]]:
        """Apply native new/resumed replacements and cached block appends."""
        with self._lock:
            for request in output.finished_req_ids | set(output.preempted_req_ids or ()):
                self.requests.pop(request, None)
            computed = {}
            for request in output.scheduled_new_reqs:
                self.requests[request.req_id] = tuple(tuple(group) for group in request.block_ids)
                computed[request.req_id] = request.num_computed_tokens
            cached = output.scheduled_cached_reqs
            unavailable = set()
            for request, added, start in zip(cached.req_ids, cached.new_block_ids, cached.num_computed_tokens):
                computed[request] = start
                # Resumed requests are resent through scheduled_new_reqs.
                if added is not None:
                    old = self.requests.get(request)
                    if old is None or len(old) != len(added):
                        self.requests.pop(request, None)
                        unavailable.add(request)
                    else:
                        self.requests[request] = tuple(prior + tuple(extra) for prior, extra in zip(old, added))
            scheduled = {
                request: (computed.get(request), count) for request, count in output.num_scheduled_tokens.items()
            }
            for request, (start, count) in scheduled.items():
                if request not in self.requests or start is None or start < 0 or count <= 0:
                    unavailable.add(request)
            if unavailable:
                request_ids = sorted(unavailable)
                self.emit(
                    "kv_trace.check",
                    status="unavailable",
                    check="request_binding",
                    request_ids=request_ids,
                    scheduled_requests={request: scheduled.get(request) for request in request_ids},
                )
            self.emit(
                "kv_trace.bind",
                boundary="model_runner.execute_model.input",
                requests={request: self.requests.get(request) for request in dict.fromkeys((*computed, *scheduled))},
                scheduled_requests=scheduled,
                replay_starts={request.req_id: request.replay_start for request in output.scheduled_new_reqs},
                finished_request_ids=sorted(output.finished_req_ids),
                preempted_request_ids=sorted(output.preempted_req_ids or ()),
            )
            return scheduled
