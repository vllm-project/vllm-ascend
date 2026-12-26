import asyncio
import errno
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import msgspec
import pytest
import zmq.asyncio
from zmq.constants import SocketOption, SocketType
from zmq.error import ZMQError

from examples.disaggregated_prefill_v1 import load_balance_proxy_server_example as proxy


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_cancel_before_decode_returns_hybrid_hold_to_producer(monkeypatch, host):
    async def run():
        with zmq.asyncio.Context.instance().socket(SocketType.REP) as producer:
            if host == "::1":
                producer.setsockopt(SocketOption.IPV6, 1)
                try:
                    port = producer.bind_to_random_port("tcp://[::1]")
                except ZMQError as exc:
                    if exc.errno not in (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT):
                        raise
                    pytest.skip("IPv6 loopback unavailable")
            else:
                port = producer.bind_to_random_port("tcp://127.0.0.1")
            params = dict(
                can_abandon_hybrid_prefill=True,
                remote_port=port,
                remote_request_id="internal-p",
                # A malformed peer must not stop the other rank from completing.
                remote_multi_nodes_meta_mapping={"1": {}, "0": {"host": host}},
            )
            response = SimpleNamespace(json=lambda: {"kv_transfer_params": params})
            runtime = SimpleNamespace(
                get_client=AsyncMock(), schedule=AsyncMock(side_effect=[{"key": "p"}, asyncio.CancelledError(), None])
            )
            monkeypatch.setattr(proxy, "get_runtime", lambda: runtime)
            monkeypatch.setattr(
                proxy,
                "get_global_args",
                lambda: SimpleNamespace(enable_prefill_affinity=False, max_retries=1, retry_delay=0),
            )
            monkeypatch.setattr(proxy, "send_request_to_service", AsyncMock(return_value=response))
            task = asyncio.create_task(proxy.assign_instances("/completions", {}, 100, is_initial_request=True))
            payload = await asyncio.wait_for(producer.recv(), 3)
            assert not task.done()
            await producer.send(b"ACK")
            with pytest.raises(asyncio.CancelledError):
                await task
            assert msgspec.msgpack.decode(payload) == [b"abandon_hybrid_prefill", "internal-p"]

    asyncio.run(run())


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
