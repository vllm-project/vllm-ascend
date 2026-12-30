import asyncio
import logging
from contextlib import aclosing

import pytest

from examples.disaggregated_prefill_v1 import decoder_append_prefill_proxy_server as append_proxy
from examples.disaggregated_prefill_v1 import load_balance_proxy_server_example as proxy


@pytest.mark.parametrize("module", [proxy, append_proxy])
def test_remove_pending_instance_during_traffic(module):
    scheduler = module.SharedProxyScheduler([("p1", 8100)], [("d1", 8200)])
    role = module.ServerRole.PREFILL
    active = scheduler.begin_request(10)
    scheduler.add_instances(role, [("p2", 8101)])
    assert not scheduler.remove_instances(module.ServerRole.DECODE, [("p2", 8101)])
    stale = scheduler.get_waiting_nodes()["p2:8101"]

    assert scheduler.remove_instances(role, [("p1", 8100), ("p2", 8101)])
    assert not scheduler.get_waiting_nodes()
    scheduler.apply_probe_result("p2:8101", stale, healthy=True, max_retries=2)
    assert "p2:8101" not in scheduler.prefillers
    assert active["key"] in scheduler.prefillers
    scheduler.finish_request(active["key"], 10, None, 0, release_prefill_kv=True)
    scheduler.finalize_tainted_instances()
    assert not scheduler.prefillers


@pytest.mark.parametrize("module", [proxy, append_proxy])
@pytest.mark.parametrize("healthy, max_retries", [(True, 2), (False, 2), (False, 1)], ids=["success", "retry", "drop"])
def test_stale_probe_cannot_change_readded_instance(module, healthy, max_retries):
    scheduler = module.SharedProxyScheduler([("p1", 8100)], [("d1", 8200)])
    role = module.ServerRole.DECODE
    instances = [("d2", 8201)]
    scheduler.add_instances(role, instances)
    key = module.server_key(*instances[0])
    stale = scheduler.get_waiting_nodes()[key]
    assert not scheduler.remove_instances(role, instances)
    scheduler.add_instances(role, instances)
    current = scheduler.get_waiting_nodes()[key]

    scheduler.apply_probe_result(key, stale, healthy, max_retries)
    assert key not in scheduler.decoders
    assert scheduler.get_waiting_nodes()[key] == current
    scheduler.apply_probe_result(key, current, True, max_retries)
    assert key in scheduler.decoders
    assert not scheduler.get_waiting_nodes()


@pytest.mark.parametrize("module", [proxy, append_proxy])
def test_failed_probes_drop_only_after_retry_limit(module):
    scheduler = module.SharedProxyScheduler([], [])
    scheduler.add_instances(module.ServerRole.DECODE, [("d1", 8200)])
    key = "d1:8200"
    for attempt in range(2):
        node = scheduler.get_waiting_nodes()[key]
        assert node.retries == attempt
        scheduler.apply_probe_result(key, node, healthy=False, max_retries=2)
    assert not scheduler.get_waiting_nodes()
    assert not scheduler.decoders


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
    # Load of another request in flight on the same decoder. The release under
    # test must leave it untouched: now that active_tokens is clamped at 0.0, a
    # zero balance can no longer tell one release from two.
    other_request_load = 500.0
    scheduler.pick_decoder(other_request_load)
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
    assert decoder_state.active_tokens == other_request_load
    assert scheduler.request_num == 0


@pytest.mark.parametrize(
    "release",
    [
        pytest.param(lambda scheduler, key: scheduler.release_decoder(key, 100.0), id="release_decoder"),
        pytest.param(
            lambda scheduler, key: scheduler.finish_request(None, 0.0, key, 100.0, False),
            id="finish_request",
        ),
    ],
)
def test_releasing_more_decoder_load_than_tracked_clamps_active_tokens(release):
    """A decoder load released twice must not leave a negative balance behind.

    A negative ``active_tokens`` made the decoder the most preferred one for
    every following request.
    """
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19001)],
        decoder_instances=[("127.0.0.1", 19002)],
    )
    decoder = scheduler.pick_decoder(100.0)

    release(scheduler, decoder["key"])
    # Nothing tracks this load any more.
    release(scheduler, decoder["key"])

    assert scheduler.decoders[decoder["key"]].active_tokens == 0.0


def test_releasing_more_decoder_load_than_tracked_is_logged(caplog):
    """The clamp hides an over-release from the balance, so the log has to report it."""
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19001)],
        decoder_instances=[("127.0.0.1", 19002)],
    )
    decoder = scheduler.pick_decoder(100.0)
    decoder_state = scheduler.decoders[decoder["key"]]

    with caplog.at_level(logging.WARNING, logger=proxy.logger.name):
        scheduler.release_decoder(decoder["key"], 100.0)
        assert not caplog.records

        # A balance a few rounding steps below the load is not an over-release.
        decoder_state.active_tokens = 100.0 - 1e-12
        scheduler.release_decoder(decoder["key"], 100.0)
        assert not caplog.records

        scheduler.release_decoder(decoder["key"], 100.0)

    assert len(caplog.records) == 1
    assert "more load than it holds" in caplog.records[0].getMessage()
