# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Optional progress notices and allocation rendezvous for a Mooncake Pull pair."""

import asyncio
import queue
import threading
import time
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


@dataclass
class Reservation:
    request: "Request"
    blocks: "KVCacheBlocks"
    external_tokens: int
    started: float
    response: Future


class PullTiming:
    """Only the scheduler thread changes request state. HTTP runs on a private loop."""

    def __init__(self, endpoint: str, *, consumer: bool = False):
        url = httpx.URL(endpoint)
        if url.scheme not in ("http", "https") or not url.host or url.query or url.fragment:
            raise ValueError("pull_timing_endpoint must be a trusted absolute HTTP(S) URL")
        # The trusted endpoint comes from engine config, never a client prompt.
        self.client = httpx.AsyncClient(
            base_url=url,
            trust_env=False,
            limits=httpx.Limits(max_connections=None),
            timeout=httpx.Timeout(60, connect=2),
        )
        self.producing: dict[str, tuple[str, int, float]] = {}
        self.notices: dict[str, Future] = {}
        self.reservations: dict[str, Reservation] = {}
        self.ready: queue.SimpleQueue[tuple[str, Future]] = queue.SimpleQueue()
        self.cancelled: set[str] = set()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="MooncakePullTiming", daemon=True)
        self.thread.start()
        if consumer:
            asyncio.run_coroutine_threadsafe(self._announce(), self.loop)

    async def _announce(self):
        # A proxy may come up after D. Until D is known to support late binding,
        # the proxy must send full Pull metadata to older or unconfigured peers.
        while True:
            with suppress(httpx.HTTPError):
                await self.client.post("consumer-ready", timeout=2)
            await asyncio.sleep(5)

    def _post(self, route: str, body: dict) -> Future:
        async def post():
            response = await self.client.post(route, json=body)
            response.raise_for_status()
            return response.json()

        return asyncio.run_coroutine_threadsafe(post(), self.loop)

    def progress(self, output: "SchedulerOutput") -> None:
        if not self.producing:
            return
        cached = output.scheduled_cached_reqs
        offsets = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
        offsets.update((req.req_id, req.num_computed_tokens) for req in output.scheduled_new_reqs)
        for rid, count in output.num_scheduled_tokens.items():
            if rid not in self.producing or count < 1 or rid not in offsets:
                continue
            previous = self.notices.get(rid)
            if previous is not None:
                if not previous.done():
                    continue
                # Stop only when the proxy acknowledged the first scheduled
                # chunk. Retry on later chunks if it or D was not ready.
                if not previous.cancelled() and previous.exception() is None and previous.result() is True:
                    continue
            key, length, _ = self.producing[rid]
            remaining = length - offsets[rid]
            if remaining > 0:
                self.notices[rid] = self._post(
                    "progress",
                    {
                        "attempt": key,
                        "remaining": remaining,
                        "scheduled": min(count, remaining),
                        "batch": output.total_num_scheduled_tokens,
                    },
                )

    def reserve(self, request: "Request", blocks: "KVCacheBlocks", external: int) -> None:
        params = request.kv_transfer_params
        assert params is not None
        params["do_remote_prefill"] = False
        rid = request.request_id
        start = time.monotonic()
        response = self._post("allocated", {"attempt": params["pull_attempt"]})
        self.reservations[rid] = Reservation(request, blocks, external, start, response)
        response.add_done_callback(lambda done: self.ready.put((rid, done)))

    def finish(self, rid: str) -> float:
        record = self.producing.pop(rid, None)
        self.notices.pop(rid, None)
        pending = self.reservations.pop(rid, None)
        if pending is not None:
            pending.response.cancel()
            # No READ was handed to a worker. Settle Core's pending async load
            # on all ranks before it can reuse the cancelled request's blocks.
            self.cancelled.add(rid)
        return time.monotonic() - record[2] if record else 0.0

    def shutdown(self) -> None:
        async def close():
            tasks = asyncio.all_tasks() - {asyncio.current_task()}
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.client.aclose()

        if self.loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(close(), self.loop).result()
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.loop.close()
            self.reservations.clear()
            self.notices.clear()
            self.producing.clear()
            self.cancelled.clear()
