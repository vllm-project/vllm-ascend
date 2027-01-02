# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Single-pair Mooncake Pull example. Run on a trusted, isolated network."""

import argparse
import asyncio
import statistics
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response

from examples.disaggregated_prefill_v1.load_balance_proxy_server_example import (
    auth_headers,
    build_prefill_request,
    with_cancellation,
)


@dataclass
class Attempt:
    prefill: asyncio.Task
    started: float
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    previous: tuple[int, int, int, float] | None = None
    timer: asyncio.TimerHandle | None = None
    dispatched: float | None = None
    registered: bool = False
    handed_off: bool = False

    def wake(self) -> None:
        if self.timer:
            self.timer.cancel()
        self.ready.set()


class Timing:
    def __init__(self, policy: str):
        self.policy = policy
        self.steps: defaultdict[int, deque[float]] = defaultdict(lambda: deque(maxlen=32))
        self.registration: deque[float] = deque(maxlen=64)
        self.active: dict[str, Attempt] = {}

    def notice(self, item: Attempt, remaining: int, scheduled: int, batch: int) -> None:
        if remaining < 1 or scheduled < 1 or batch < scheduled:
            return
        if self.policy == "prefill_start":
            item.wake()
            return
        loop = asyncio.get_running_loop()
        now = loop.time()
        if item.previous:
            last_remaining, last_chunk, last_bucket, last_time = item.previous
            if remaining >= last_remaining:
                return
            if remaining == last_remaining - last_chunk:
                self.steps[last_bucket].append(now - last_time)
        bucket = batch.bit_length()
        item.previous = (remaining, scheduled, bucket, now)
        if item.ready.is_set():
            return
        samples = self.steps[bucket]
        if not samples or not self.registration:
            item.wake()
            return
        rounds = (remaining + scheduled - 1) // scheduled
        delay = rounds * statistics.median(samples) - statistics.median(self.registration)
        if item.timer:
            item.timer.cancel()
        if delay <= 0:
            item.wake()
        else:
            item.timer = loop.call_later(delay, item.wake)

    async def allocate(self, key: str) -> dict:
        item = self.active.get(key)
        if item is None or item.registered or item.dispatched is None:
            raise HTTPException(409, "Expired or duplicate reservation")
        item.registered = True
        loop = asyncio.get_running_loop()
        arrived = loop.time()
        self.registration.append(arrived - item.dispatched)
        params = await asyncio.shield(item.prefill)
        item.handed_off = True
        now = loop.time()
        return {"attempt": key, "params": params, "elapsed": now - item.started, "wait": now - arrived}

    async def dispatch(self, body: dict, prefill, decode):
        key = uuid.uuid4().hex
        prompt = build_prefill_request(body, "/completions")
        prompt["kv_transfer_params"]["pull_attempt"] = key
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(prefill(prompt, key))
        self.active[key] = item = Attempt(task, loop.time())
        # P can finish before its first notice or after all notices were lost.
        task.add_done_callback(lambda _: item.wake())
        try:
            await item.ready.wait()
            if task.done():
                params = task.result()
                # Direct handoff bypasses the scheduler's reservation age check.
                elapsed = loop.time() - item.started
                lease = params.get("remote_kv_lease_duration")
                prefill_seconds = params.get("pull_prefill_seconds", 0.0)
                if (
                    type(lease) is not int
                    or lease < 6
                    or type(prefill_seconds) not in (int, float)
                    or not 0 <= prefill_seconds <= elapsed
                    or elapsed - prefill_seconds >= lease / 2
                ):
                    raise HTTPException(502, "Invalid or stale prefill lease")
            else:
                item.dispatched = loop.time()
                # Only an upgraded D turns this into an async KV load. Older
                # schedulers must never see a remote read without its block IDs.
                params = {"pull_attempt": key}
            result = await decode(dict(body, kv_transfer_params=params), key)
            if item.dispatched is not None and not item.handed_off:
                raise HTTPException(502, "Decode did not wait for its prefill lease")
            task.result()
            return result
        finally:
            self.active.pop(key)
            item.wake()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def create_app(prefill_url: str, decode_url: str, policy: str) -> FastAPI:
    timing = Timing(policy)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=60, trust_env=False, limits=httpx.Limits(max_connections=None)) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan)
    consumer_until = 0.0

    @app.post("/consumer-ready")
    async def consumer_ready():
        nonlocal consumer_until
        consumer_until = asyncio.get_running_loop().time() + 15
        return {}

    async def prefill(body, key):
        response = await app.state.client.post(prefill_url + "/v1/completions", json=body, headers=auth_headers(key))
        response.raise_for_status()
        params = response.json().get("kv_transfer_params")
        if not params or not params.get("remote_block_ids"):
            raise HTTPException(502, "Producer did not export a KV lease")
        return params

    async def decode(body, key):
        response = await app.state.client.post(decode_url + "/v1/completions", json=body, headers=auth_headers(key))
        response.raise_for_status()
        return Response(response.content, media_type="application/json")

    @app.post("/progress")
    async def progress(request: Request):
        msg = await request.json()
        item = timing.active.get(msg["attempt"])
        if item and asyncio.get_running_loop().time() < consumer_until:
            timing.notice(item, msg["remaining"], msg["scheduled"], msg["batch"])
            return timing.policy == "prefill_start" and item.ready.is_set()
        return False

    @app.post("/allocated")
    async def allocated(request: Request):
        return await timing.allocate((await request.json())["attempt"])

    @app.post("/v1/completions")
    @with_cancellation
    async def completions(request: Request, body: dict):
        # Prompt scoring can bypass external KV loads. Limit the example to
        # one text prompt and explicitly accepted generation parameters.
        if (
            not isinstance(body.get("prompt"), str)
            or body.get("stream")
            or body.get("n", 1) != 1
            or body.keys() - {"model", "prompt", "stream", "n", "max_tokens", "temperature", "top_p", "seed"}
        ):
            raise HTTPException(400, "Expected a single non-streaming text completion")
        try:
            return await timing.dispatch(body, prefill, decode)
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Backend request failed") from exc

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--decode-allocation-policy", required=True, choices=("prefill_start", "just_in_time"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    uvicorn.run(create_app(args.prefill, args.decode, args.decode_allocation_policy), host=args.host, port=args.port)
