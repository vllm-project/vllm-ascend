# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import patch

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
