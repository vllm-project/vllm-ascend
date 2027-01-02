import asyncio
import logging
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


def test_prefill_score_prefers_forwarded_token_count():
    """A base64 image inflates the body without inflating the token count."""
    body_bytes = 232 * 1024
    assert proxy.calculate_prefill_score(body_bytes, prompt_tokens=8000) == pytest.approx(
        proxy.calculate_prefill_score(32 * 1024, prompt_tokens=8000)
    )
    assert proxy.calculate_prefill_score(body_bytes, prompt_tokens=8000) < proxy.calculate_prefill_score(body_bytes)


def test_prefill_score_adds_attention_term_for_long_prompts():
    linear_128k = 131072 * 0.0345 + 120.0745
    assert proxy.calculate_prefill_score(0, prompt_tokens=131072) > linear_128k * 1.2
    linear_1k = 1024 * 0.0345 + 120.0745
    assert proxy.calculate_prefill_score(0, prompt_tokens=1024) == pytest.approx(linear_1k, rel=0.01)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("8000", 8000), ("0", None), ("-3", None), ("abc", None), (None, None)],
)
def test_prompt_tokens_header_parsing(raw, expected):
    headers = {} if raw is None else {"X-Prompt-Tokens": raw}
    assert proxy.prompt_tokens_from_headers(headers) == expected
    assert proxy.prompt_tokens_from_headers(None) is None


@pytest.mark.parametrize(
    ("stream", "completion_tokens", "stream_usage_tokens", "expected"),
    [
        (False, 5, None, 8005),
        (True, 3, 24, 8024),
        (True, 3, None, None),
    ],
)
def test_forwarded_prompt_tokens_uses_usage_when_streaming(stream, completion_tokens, stream_usage_tokens, expected):
    assert (
        proxy.forwarded_prompt_tokens(
            8000,
            stream=stream,
            completion_tokens=completion_tokens,
            stream_usage_tokens=stream_usage_tokens,
        )
        == expected
    )
    assert proxy.forwarded_prompt_tokens(None, stream=stream, completion_tokens=1, stream_usage_tokens=2) is None
