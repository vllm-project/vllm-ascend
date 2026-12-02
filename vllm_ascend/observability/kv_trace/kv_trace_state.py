# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side copies of the scheduler's request-to-block bindings."""

from __future__ import annotations

from typing import Any

BlockTable = tuple[tuple[int, ...], ...]


def bind_requests(requests: dict[str, BlockTable], output: Any) -> None:
    for request_id in output.finished_req_ids | set(output.preempted_req_ids or ()):
        requests.pop(request_id, None)
    for request in output.scheduled_new_reqs:
        requests[request.req_id] = tuple(tuple(group) for group in request.block_ids)

    cached = output.scheduled_cached_reqs
    for request_id, added in zip(cached.req_ids, cached.new_block_ids):
        if added is None:
            continue
        old = requests.get(request_id)
        if old is not None and len(old) == len(added):
            requests[request_id] = tuple(prior + tuple(extra) for prior, extra in zip(old, added))
        else:
            requests.pop(request_id, None)
