# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from examples.disaggregated_prefill_v1.timed_pull import Attempt, Timing


def test_estimate_replaces_timer_and_ignores_stale_progress():
    async def run():
        loop = asyncio.get_running_loop()
        timing = Timing("just_in_time")
        timing.registration.append(0.008)
        timing.steps[(16).bit_length()].append(0.010)
        item = Attempt(asyncio.current_task(), loop.time())
        with patch.object(loop, "call_later", wraps=loop.call_later) as schedule:
            timing.notice(item, 48, 16, 16)
            assert schedule.call_args.args[0] == pytest.approx(0.022)
            first = item.timer
            timing.notice(item, 16, 16, 16)
            assert first.cancelled()
            assert schedule.call_args.args[0] == pytest.approx(0.002)
            timing.notice(item, 32, 16, 16)
            assert schedule.call_count == 2
            item.wake()
            assert item.timer.cancelled()

    asyncio.run(run())


@pytest.mark.parametrize("policy", ["prefill_start", "just_in_time"])
def test_cold_dispatch_waits_for_schedule_and_registers_once(policy):
    async def run():
        timing = Timing(policy)
        finish = asyncio.Event()

        async def prefill(body, key):
            item = timing.active[key]
            assert item.dispatched is None
            timing.notice(item, 32, 16, 16)
            await finish.wait()
            return {"remote_block_ids": [[5, 6]]}

        async def decode(body, key):
            assert body["kv_transfer_params"]["pull_attempt"] == key
            assert not timing.active[key].prefill.done()
            finish.set()
            reply = await timing.allocate(key)
            with pytest.raises(HTTPException, match="duplicate"):
                await timing.allocate(key)
            return reply["params"]

        result = await asyncio.wait_for(timing.dispatch({"prompt": "x"}, prefill, decode), timeout=2)
        assert result["remote_block_ids"] == [[5, 6]]
        assert not timing.active

    asyncio.run(run())


@pytest.mark.parametrize(
    "elapsed,prefill_seconds,lease,accepted",
    [
        (49, 40, 8, False),  # Response arrived after the lease expired.
        (44, 40, 8, False),  # Exactly half the lease has elapsed.
        (44, 40, 10, True),  # Use the producer's advertised duration.
        (3, None, 8, True),
        (4, None, 8, False),
        (3, 4, 8, False),
        (1, 1, None, False),
        (1, 1, 5, False),
        (1, "bad", 8, False),
    ],
)
def test_dispatch_without_progress_checks_lease_age(elapsed, prefill_seconds, lease, accepted):
    async def run():
        timing = Timing("just_in_time")
        params: dict = {"remote_block_ids": [[5, 6]]}
        if prefill_seconds is not None:
            params["pull_prefill_seconds"] = prefill_seconds
        if lease is not None:
            params["remote_kv_lease_duration"] = lease

        async def prefill(body, key):
            timing.active[key].started -= elapsed
            return params

        decode = AsyncMock(return_value="ok")
        with patch.object(asyncio.get_running_loop(), "time", return_value=100.0):
            if accepted:
                assert await timing.dispatch({"prompt": "x"}, prefill, decode) == "ok"
                assert decode.await_args is not None
                assert decode.await_args.args[0]["kv_transfer_params"] == params
            else:
                with pytest.raises(HTTPException, match="lease") as error:
                    await timing.dispatch({"prompt": "x"}, prefill, decode)
                assert error.value.status_code == 502
                decode.assert_not_awaited()
        assert not timing.active

    asyncio.run(run())
