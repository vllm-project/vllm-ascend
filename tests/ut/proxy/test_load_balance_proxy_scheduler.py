import asyncio
from contextlib import aclosing

import pytest

from examples.disaggregated_prefill_v1 import load_balance_proxy_server_example as proxy


def test_replayed_first_chunk_closes_preopened_decoder_on_retry():
    async def run():
        closed = False

        async def source():
            nonlocal closed
            try:
                yield b"first"
                yield b"unused"
            finally:
                closed = True

        decoder = source()
        first = await anext(decoder)
        async with aclosing(proxy._replay_first_chunk(first, decoder)) as replay:
            assert await anext(replay) == first
        assert closed

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("retry prefill failed"), asyncio.CancelledError()],
    ids=["prefill-error", "request-cancelled"],
)
def test_failed_reassignment_releases_previous_decoder_once(monkeypatch, failure):
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19001)],
        decoder_instances=[("127.0.0.1", 19002)],
    )
    runtime = proxy.WorkerRuntime(scheduler)
    monkeypatch.setattr(proxy, "runtime", runtime)

    prefiller_score = 100.0
    decoder_score = 1000.0
    prefiller = scheduler.begin_request(prefiller_score)
    decoder = scheduler.pick_decoder(decoder_score)
    previous_instance = proxy.InstanceInfo(
        request_id="request-0",
        prefiller_key=prefiller["key"],
        prefiller_score=prefiller_score,
        decoder_key=decoder["key"],
        decoder_score=decoder_score,
        decoder_host=decoder["host"],
        decoder_port=decoder["port"],
    )

    async def fail_assignment(*args, **kwargs):
        raise failure

    monkeypatch.setattr(proxy, "assign_instances", fail_assignment)

    async def run_reassignment_and_cleanup():
        with pytest.raises(type(failure)):
            await proxy.reassign_instances(
                "/v1/chat/completions",
                {},
                128,
                previous_instance,
                previous_prefiller_kv_released=True,
            )
        await proxy._finish_instance(runtime, previous_instance, release_prefill_kv=False)

    asyncio.run(run_reassignment_and_cleanup())

    decoder_state = scheduler.decoders[decoder["key"]]
    assert decoder_state.active_tokens == 0.0
    assert scheduler.request_num == 0


def test_equal_load_balances_serial_requests_across_heap_rebuilds():
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19001), ("127.0.0.1", 19002)],
        decoder_instances=[("127.0.0.1", 19003), ("127.0.0.1", 19004)],
    )
    ports = []
    for _ in range(8):
        prefill = scheduler.begin_request(100.0)
        decode = scheduler.pick_decoder(1000.0)
        ports.append((prefill["port"], decode["port"]))
        scheduler.finish_request(prefill["key"], 100.0, decode["key"], 1000.0, True)

    assert ports == [(19001, 19003), (19002, 19004)] * 4
