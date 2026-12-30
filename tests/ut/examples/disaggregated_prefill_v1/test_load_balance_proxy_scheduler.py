import asyncio
import logging
from contextlib import aclosing
from types import SimpleNamespace

import pytest

from examples.disaggregated_prefill_v1 import load_balance_proxy_server_example as proxy


class _RecordingRuntime:
    def __init__(self, scheduler: proxy.SharedProxyScheduler, *, decode_client_error: BaseException | None = None):
        self.scheduler = scheduler
        self.decode_client_error = decode_client_error
        self.scheduled_methods: list[str] = []

    async def schedule(self, method: str, /, *args, **kwargs):
        self.scheduled_methods.append(method)
        return getattr(self.scheduler, method)(*args, **kwargs)

    async def get_client(self, role: proxy.ServerRole, _key: str):
        if role is proxy.ServerRole.DECODE and self.decode_client_error is not None:
            raise self.decode_client_error
        return SimpleNamespace(base_url=f"http://{role.value}/v1")


def _setup_assign(monkeypatch, scheduler: proxy.SharedProxyScheduler, send_fn, *, decode_client_error=None):
    runtime = _RecordingRuntime(scheduler, decode_client_error=decode_client_error)
    monkeypatch.setattr(proxy, "runtime", runtime)
    monkeypatch.setattr(
        proxy, "global_args", SimpleNamespace(max_retries=1, retry_delay=0.0, enable_prefill_affinity=False)
    )
    monkeypatch.setattr(proxy, "send_request_to_service", send_fn)
    return runtime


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
    decoder = scheduler.finish_prefill_and_pick_decoder(prefiller["key"], prefiller_score, decoder_score)
    scheduler.release_prefill_kv(prefiller["key"], prefiller_score)
    assert (
        scheduler.prefillers[prefiller["key"]].active_tokens,
        scheduler.prefillers[prefiller["key"]].active_kv_cache,
    ) == (0.0, 0.0)
    # A second request on the same decoder makes a duplicate release observable even with zero clamping.
    concurrent_decoder_score = 250.0
    concurrent = scheduler.begin_request(prefiller_score)
    scheduler.finish_prefill_and_pick_decoder(concurrent["key"], prefiller_score, concurrent_decoder_score)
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
    assert decoder_state.active_tokens == other_request_load + concurrent_decoder_score
    assert scheduler.request_num == 1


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


def test_prefiller_active_tokens_routing_and_clamping():
    scheduler = proxy.SharedProxyScheduler(
        [("127.0.0.1", 8100), ("127.0.0.1", 8101)],
        [("127.0.0.1", 8200)],
    )

    busy = scheduler.begin_request(10.0)
    kv_only = scheduler.reserve_prefill_kv(10.0)
    assert scheduler.prefillers[kv_only["key"]].active_tokens == 10.0
    assert (scheduler.prefillers[busy["key"]].active_tokens, scheduler.prefillers[busy["key"]].active_kv_cache) == (
        10.0,
        10.0,
    )

    decoder = scheduler.finish_prefill_and_pick_decoder(kv_only["key"], 10.0, 25.0)
    assert (
        scheduler.prefillers[kv_only["key"]].active_tokens,
        scheduler.prefillers[kv_only["key"]].active_kv_cache,
    ) == (0.0, 10.0)
    assert scheduler.decoders[decoder["key"]].active_tokens == 25.0

    # Prefiller holding only KV pressure should be preferred over one still computing.
    assert scheduler.reserve_prefill_kv(10.0)["key"] == kv_only["key"]

    # Repeated releases must clamp at zero.
    for _ in range(2):
        scheduler.release_decoder(decoder["key"], 25.0)
        scheduler.abort_prefill(busy["key"], 10.0, is_initial_request=True)
    assert scheduler.prefillers[busy["key"]].active_tokens == 0.0
    assert scheduler.decoders[decoder["key"]].active_tokens == 0.0
    assert scheduler.request_num == 0


def test_assign_instances_transfers_prefill_tokens_without_extra_rpc(monkeypatch):
    scheduler = proxy.SharedProxyScheduler([("127.0.0.1", 8100)], [("127.0.0.1", 8200)])

    async def send_ok(*_args, **_kwargs):
        return SimpleNamespace(json=lambda: {})

    runtime = _setup_assign(monkeypatch, scheduler, send_ok)
    info = asyncio.run(proxy.assign_instances("/completions", {}, 100, is_initial_request=True))

    assert runtime.scheduled_methods == ["begin_request", "finish_prefill_and_pick_decoder"]
    assert scheduler.prefillers[info.prefiller_key].active_tokens == 0.0
    assert scheduler.prefillers[info.prefiller_key].active_kv_cache == info.prefiller_score
    assert scheduler.decoders[info.decoder_key].active_tokens == info.decoder_score


@pytest.mark.parametrize(
    ("mode", "is_initial_request", "expected_exc"),
    [
        ("prefill-error", True, RuntimeError),
        ("invalid-json", True, ValueError),
        ("no-decoder", True, RuntimeError),
        ("cancelled", False, asyncio.CancelledError),
    ],
    ids=["prefill-error", "invalid-json", "no-decoder", "recompute-cancelled"],
)
def test_assign_instances_aborts_prefill_before_decoder_selection(monkeypatch, mode, is_initial_request, expected_exc):
    decoders = [] if mode == "no-decoder" else [("127.0.0.1", 8200)]
    scheduler = proxy.SharedProxyScheduler([("127.0.0.1", 8100)], decoders)
    if not is_initial_request:
        scheduler.request_num = 1

    async def send_stub(*_args, **_kwargs):
        if mode == "prefill-error":
            raise RuntimeError("prefill failed")
        if mode == "cancelled":
            raise asyncio.CancelledError
        if mode == "invalid-json":
            return SimpleNamespace(json=lambda: (_ for _ in ()).throw(ValueError("invalid JSON")))
        return SimpleNamespace(json=lambda: {})

    runtime = _setup_assign(monkeypatch, scheduler, send_stub)
    with pytest.raises(expected_exc):
        asyncio.run(proxy.assign_instances("/completions", {}, 100, is_initial_request=is_initial_request))

    prefiller = next(iter(scheduler.prefillers.values()))
    assert (prefiller.active_tokens, prefiller.active_kv_cache) == (0.0, 0.0)
    assert scheduler.request_num == (0 if is_initial_request else 1)
    assert runtime.scheduled_methods[-1] == "abort_prefill"


@pytest.mark.parametrize(
    ("is_initial_request", "failure"),
    [
        (True, RuntimeError("decoder client unavailable")),
        (False, asyncio.CancelledError()),
    ],
    ids=["initial-client-error", "recompute-cancelled"],
)
def test_assign_instances_aborts_after_decoder_selection_without_double_release(
    monkeypatch, is_initial_request, failure
):
    scheduler = proxy.SharedProxyScheduler([("127.0.0.1", 8100)], [("127.0.0.1", 8200)])
    # Keep a concurrent in-flight prefill so double-releasing active_tokens would be exposed.
    concurrent = scheduler.begin_request(50.0)

    async def send_ok(*_args, **_kwargs):
        return SimpleNamespace(json=lambda: {})

    _setup_assign(monkeypatch, scheduler, send_ok, decode_client_error=failure)
    with pytest.raises(type(failure)):
        asyncio.run(proxy.assign_instances("/completions", {}, 100, is_initial_request=is_initial_request))

    prefiller = scheduler.prefillers[concurrent["key"]]
    decoder = next(iter(scheduler.decoders.values()))
    assert (prefiller.active_tokens, prefiller.active_kv_cache) == pytest.approx((50.0, 50.0))
    assert decoder.active_tokens == 0.0
    assert scheduler.request_num == 1


@pytest.mark.parametrize(
    ("failure", "expected_exc"),
    [
        (RuntimeError("release prefill kv failed"), RuntimeError),
        (asyncio.CancelledError(), asyncio.CancelledError),
    ],
    ids=["release-error", "release-cancelled"],
)
def test_assign_instances_releases_decoder_when_prefill_kv_cleanup_fails(monkeypatch, failure, expected_exc):
    scheduler = proxy.SharedProxyScheduler([("127.0.0.1", 8100)], [("127.0.0.1", 8200)])
    scheduler.request_num = 1

    async def send_ok(*_args, **_kwargs):
        return SimpleNamespace(json=lambda: {})

    runtime = _setup_assign(
        monkeypatch,
        scheduler,
        send_ok,
        decode_client_error=RuntimeError("decoder client unavailable"),
    )
    base_schedule = runtime.schedule

    async def fail_release_prefill_kv(method: str, /, *args, **kwargs):
        if method == "release_prefill_kv":
            runtime.scheduled_methods.append(method)
            raise failure
        return await base_schedule(method, *args, **kwargs)

    runtime.schedule = fail_release_prefill_kv
    with pytest.raises(expected_exc):
        asyncio.run(proxy.assign_instances("/completions", {}, 100, is_initial_request=False))

    assert runtime.scheduled_methods[-2:] == ["release_prefill_kv", "release_decoder"]
    decoder = next(iter(scheduler.decoders.values()))
    assert decoder.active_tokens == 0.0
    assert scheduler.request_num == 1
