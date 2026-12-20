import asyncio
from contextlib import aclosing
from types import SimpleNamespace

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


def test_decode_affinity_routes_conversation_stably_and_skips_tainted():
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19101)],
        decoder_instances=[("127.0.0.1", 19201), ("127.0.0.1", 19202), ("127.0.0.1", 19203)],
    )
    first = scheduler.pick_decoder(100.0, affinity_key="conv-alpha")
    second = scheduler.pick_decoder(100.0, affinity_key="conv-alpha")
    assert first["key"] == second["key"]

    # Taint the chosen decoder while a request is in flight: affinity must fail over.
    scheduler.begin_request(10.0)
    scheduler.remove_instances(proxy.ServerRole.DECODE, [(first["host"], first["port"])])
    failover = scheduler.pick_decoder(100.0, affinity_key="conv-alpha")
    assert failover["key"] != first["key"]


def test_balanced_affinity_eliminates_bucket_skew_on_both_pools():
    prefillers = [("127.0.0.1", 19300 + i) for i in range(4)]
    decoders = [("127.0.0.1", 19400 + i) for i in range(4)]
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=prefillers,
        decoder_instances=decoders,
        affinity_strategy="balanced",
    )

    p_home: dict[str, str] = {}
    d_home: dict[str, str] = {}
    p_counts: dict[str, int] = {}
    d_counts: dict[str, int] = {}

    # 2 rounds across 120 distinct conversations: round 0 places [30, 30, 30, 30]
    # per pool and round 1 verifies 100% stickiness on both pools -> [60, 60, 60, 60].
    for turn in range(2):
        for cid in range(120):
            key = f"tenant-workspace-{cid:03d}"
            p = scheduler.begin_request(100.0, affinity_key=key)
            d = scheduler.pick_decoder(100.0, affinity_key=key)
            scheduler.finish_request(p["key"], 100.0, d["key"], 100.0, release_prefill_kv=True)
            if turn == 0:
                p_home[key] = p["key"]
                d_home[key] = d["key"]
            else:
                assert p["key"] == p_home[key]
                assert d["key"] == d_home[key]
            p_counts[p["key"]] = p_counts.get(p["key"], 0) + 1
            d_counts[d["key"]] = d_counts.get(d["key"], 0) + 1

    assert sorted(p_counts.values()) == [60, 60, 60, 60]
    assert sorted(d_counts.values()) == [60, 60, 60, 60]


def test_balanced_affinity_remaps_removed_endpoint_and_evicts_lru():
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19501), ("127.0.0.1", 19502)],
        decoder_instances=[("127.0.0.1", 19601), ("127.0.0.1", 19602)],
        affinity_strategy="balanced",
        affinity_max_entries=2,
    )
    d1 = scheduler.pick_decoder(10.0, affinity_key="k1")
    d2 = scheduler.pick_decoder(10.0, affinity_key="k2")
    assert d1["key"] != d2["key"]

    # Touch k1 so k2 is the LRU entry, then insert k3 -> k2 evicted, total tracked stays 2.
    assert scheduler.pick_decoder(10.0, affinity_key="k1")["key"] == d1["key"]
    scheduler.pick_decoder(10.0, affinity_key="k3")
    d_pool = scheduler._pool(proxy.ServerRole.DECODE)
    assert list(d_pool.affinity_lru.keys()) == ["k1", "k3"]
    assert sum(d_pool.affinity_counts.values()) == 2

    # Remove d1 while idle: k1 must cleanly remap to the surviving decoder.
    scheduler.remove_instances(proxy.ServerRole.DECODE, [(d1["host"], d1["port"])])
    d1_after = scheduler.pick_decoder(10.0, affinity_key="k1")
    assert d1_after["key"] == d2["key"]


def test_balanced_affinity_validates_init_args():
    with pytest.raises(ValueError, match="affinity_strategy"):
        proxy.SharedProxyScheduler([("127.0.0.1", 19701)], [("127.0.0.1", 19702)], affinity_strategy="invalid")
    with pytest.raises(ValueError, match="affinity_max_entries"):
        proxy.SharedProxyScheduler([("127.0.0.1", 19701)], [("127.0.0.1", 19702)], affinity_max_entries=0)
    with pytest.raises(ValueError, match="decode_affinity_max_slack"):
        proxy.SharedProxyScheduler(
            [("127.0.0.1", 19701)], [("127.0.0.1", 19702)], decode_affinity_max_slack=-1
        )


def test_decode_affinity_bounded_load_overflow_keeps_prefill_strict():
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19711), ("127.0.0.1", 19712)],
        decoder_instances=[("127.0.0.1", 19721), ("127.0.0.1", 19722)],
        affinity_strategy="balanced",
        decode_affinity_max_slack=2,
    )
    hot_key = "viral-tenant-0"
    p_keys = [scheduler.begin_request(100.0, affinity_key=hot_key)["key"] for _ in range(5)]
    # Prefill remains strictly pinned even under heavy skew (zero cold-prefill spills).
    assert len(set(p_keys)) == 1

    # Decode accepts home up to min_active + slack (0 + 2 = 2 -> 3rd triggers active=2<=2, 4th has 3>0+2 -> spills).
    d_picks = [scheduler.pick_decoder(100.0, affinity_key=hot_key)["key"] for _ in range(5)]
    home_d = d_picks[0]
    other_d = next(k for k in scheduler.decoders if k != home_d)
    assert d_picks[:3] == [home_d, home_d, home_d]
    assert d_picks[3] == other_d
    # Home mapping remains intact; once load drains, hot_key returns directly to home_d.
    for dk in d_picks:
        scheduler.release_decoder(dk, 100.0)
    assert all(s.active_requests == 0 for s in scheduler.decoders.values())
    assert scheduler.pick_decoder(100.0, affinity_key=hot_key)["key"] == home_d


@pytest.mark.parametrize("enable_decode_affinity", [False, True])
def test_assign_instances_decode_affinity_flag(monkeypatch, enable_decode_affinity):
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19801), ("127.0.0.1", 19802)],
        decoder_instances=[("127.0.0.1", 19901), ("127.0.0.1", 19902)],
        affinity_strategy="balanced",
    )
    runtime = proxy.WorkerRuntime(scheduler)
    calls: list[tuple[str, tuple]] = []
    orig_schedule = runtime.schedule

    async def spy_schedule(method, *args, **kwargs):
        calls.append((method, args))
        return await orig_schedule(method, *args, **kwargs)

    class _FakeResp:
        def json(self):
            return {"kv_transfer_params": {"remote": True}}

    async def fake_send(*args, **kwargs):
        return _FakeResp()

    async def fake_get_client(role, key):
        return SimpleNamespace(base_url=f"http://{key}/v1")

    monkeypatch.setattr(runtime, "schedule", spy_schedule)
    monkeypatch.setattr(runtime, "get_client", fake_get_client)
    monkeypatch.setattr(proxy, "runtime", runtime)
    monkeypatch.setattr(proxy, "send_request_to_service", fake_send)
    monkeypatch.setattr(
        proxy,
        "global_args",
        SimpleNamespace(
            enable_prefill_affinity=True,
            enable_decode_affinity=enable_decode_affinity,
            max_retries=1,
            retry_delay=0.0,
        ),
    )

    req = {"model": "qwen4", "user": "tenant-42", "messages": [{"role": "user", "content": "hello"}]}
    asyncio.run(proxy.assign_instances("/v1/chat/completions", req, 128, is_initial_request=True))

    pick_dec = [args for method, args in calls if method == "pick_decoder"]
    assert len(pick_dec) == 1
    if enable_decode_affinity:
        assert len(pick_dec[0]) == 2 and pick_dec[0][1] == proxy.conversation_affinity_key(req)
    else:
        assert len(pick_dec[0]) == 1
