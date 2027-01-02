# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import importlib.util
import socket
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import requests
from starlette.testclient import TestClient

from tests.ut.model_loader.rfork.session_test_utils import dummy_model


@pytest.fixture
def live_session(runtime, monkeypatch):
    """Real session, FastAPI/uvicorn listener and HTTP client; native NPU and planner injected."""
    path = Path(__file__).resolve().parents[4] / "vllm_ascend/model_loader/rfork/seed_server.py"
    name = "rfork_live_seed_server_test"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setattr(runtime.session, "start_rfork_server", module.start_rfork_server)
    monkeypatch.setattr(runtime.session, "RForkSeedServerStartupError", module.RForkSeedServerStartupError)
    cfg = replace(
        runtime.config,
        seed_bind_host="127.0.0.1",
        seed_advertise_host="127.0.0.1",
        seed_timeout_sec=3.0,
        request_timeout_sec=1.0,
    )
    session = runtime.session.RForkSession(cfg, runtime.identity)
    session.planner = Mock(seed_key="live-key")
    session.planner.report_seed_once.return_value = True
    session.planner.remove_seed.return_value = True
    session.transfer_backend.transfer_session_id = "native-session"
    session.transfer_backend.weight_manifest = {"weight": [1234, 4, 4, [4], "float32"]}
    session.transfer_backend.weight_formats = {"weight": 2}
    handles = []
    original = module.start_rfork_server

    def start(*args, **kwargs):
        handle = original(*args, **kwargs)
        handles.append(handle)
        return handle

    monkeypatch.setattr(runtime.session, "start_rfork_server", start)
    client = sys.modules["vllm_ascend.model_loader.rfork.seed_client"]
    yield SimpleNamespace(session=session, handles=handles, client=client, server_module=module, runtime=runtime)
    session.planner.remove_seed.side_effect = None
    session.planner.remove_seed.return_value = True
    session.shutdown()
    for handle in handles:
        assert handle.stop(), "live seed server leaked a thread"


def test_session_serves_real_metadata_and_closes_listener(live_session):
    r = live_session
    assert r.session.start_seed_service(dummy_model(), True) is r.runtime.types.RForkSeedServiceStartResult.STARTED
    handle = r.session.seed_server
    assert handle.is_alive
    assert isinstance(handle.seed_token, str) and len(handle.seed_token) >= 32
    assert handle.seed_token != "live-key"
    url = f"http://127.0.0.1:{handle.port}"
    info = r.client.fetch_seed_transfer_info(url, "live-key", 1.0, seed_token=handle.seed_token)
    assert info.session_id == "native-session"
    assert info.weights == r.session.transfer_backend.weight_manifest
    assert info.formats == r.session.transfer_backend.weight_formats
    # Knowing the deterministic seed_key alone (or presenting it as a Bearer token) must fail.
    assert requests.get(f"{url}/health_check_with_key", params={"seed_key": "live-key"}, timeout=1).status_code == 400
    assert (
        requests.get(
            f"{url}/health_check_with_key",
            params={"seed_key": "live-key"},
            headers={"Authorization": "Bearer live-key"},
            timeout=1,
        ).status_code
        == 400
    )
    assert (
        requests.get(
            f"{url}/get_rfork_transfer_engine_info",
            params={"seed_key": "live-key"},
            headers={"Authorization": "Bearer live-key"},
            timeout=1,
        ).status_code
        == 404
    )
    # Wrong key with the real token is also rejected, and interactive docs stay disabled.
    assert (
        requests.get(
            f"{url}/get_rfork_transfer_engine_info",
            params={"seed_key": "wrong"},
            headers={"Authorization": f"Bearer {handle.seed_token}"},
            timeout=1,
        ).status_code
        == 404
    )
    assert requests.get(f"{url}/docs", timeout=1).status_code == 404
    assert requests.get(f"{url}/openapi.json", timeout=1).status_code == 404
    r.session.planner.report_seed_once.assert_called_once_with(
        handle.port, seed_ip="127.0.0.1", seed_token=handle.seed_token
    )
    assert r.session.shutdown()
    assert not handle.is_alive
    assert handle.sock.fileno() == -1
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", handle.port), timeout=0.2)
    r.session.transfer_backend.finalize_transfer_engine.assert_called_once()
    assert r.session.shutdown()
    r.session.transfer_backend.finalize_transfer_engine.assert_called_once()


def test_offline_derived_seed_key_cannot_authenticate_or_enumerate_strategy(live_session, monkeypatch):
    r = live_session
    identity_path = Path(__file__).resolve().parents[4] / "vllm_ascend/model_loader/rfork/identity.py"
    spec = importlib.util.spec_from_file_location("rfork_live_identity_test", identity_path)
    assert spec is not None and spec.loader is not None
    identity_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "rfork_live_identity_test", identity_mod)
    spec.loader.exec_module(identity_mod)

    # Derive the deterministic lookup key offline from public deployment metadata.
    derived_key = identity_mod.build_seed_key(
        tp_rank=2,
        model_url="Qwen/Qwen3-32B",
        model_deploy_strategy_name="rfork-dense-default",
        compatibility_fingerprint="a" * 64,
        structural_digest="b" * 64,
    )
    wrong_strategy_key = identity_mod.build_seed_key(
        tp_rank=2,
        model_url="Qwen/Qwen3-32B",
        model_deploy_strategy_name="other-strategy",
        compatibility_fingerprint="a" * 64,
        structural_digest="b" * 64,
    )
    transfer_info = r.runtime.types.SeedTransferInfo(
        session_id="10.42.3.7:61002",
        weights={"model.layers.0.q_proj.weight": [0x400000000, 6553600, 2, [5120, 6400], "bfloat16"]},
        formats={"model.layers.0.q_proj.weight": 2},
    )

    handle1 = r.server_module.start_rfork_server(derived_key, transfer_info, bind_host="127.0.0.1", port=0)
    r.handles.append(handle1)
    handle2 = r.server_module.start_rfork_server(derived_key, transfer_info, bind_host="127.0.0.1", port=0)
    r.handles.append(handle2)
    try:
        # Each seed session generates an independent high-entropy credential.
        assert handle1.seed_token != handle2.seed_token
        assert handle1.seed_token != derived_key

        url = f"http://127.0.0.1:{handle1.port}"
        # Neither candidate strategy yields 200 without the per-session token; the 200/400 oracle is gone.
        for candidate in (wrong_strategy_key, derived_key):
            assert (
                requests.get(f"{url}/health_check_with_key", params={"seed_key": candidate}, timeout=1).status_code
                == 400
            )
            assert (
                requests.get(
                    f"{url}/get_rfork_transfer_engine_info",
                    params={"seed_key": candidate},
                    headers={"Authorization": f"Bearer {candidate}"},
                    timeout=1,
                ).status_code
                == 404
            )
        # Continuing enumeration probes hits the failure throttle on the live listener
        # for invalid attempts, while valid credentials remain accepted (no unauthenticated DoS).
        assert (
            requests.get(f"{url}/health_check_with_key", params={"seed_key": derived_key}, timeout=1).status_code == 400
        )
        throttled = requests.get(
            f"{url}/health_check_with_key",
            params={"seed_key": derived_key},
            headers={"Authorization": f"Bearer {derived_key}"},
            timeout=1,
        )
        assert throttled.status_code == 429
        assert int(throttled.headers["Retry-After"]) >= 1
        assert (
            requests.get(
                f"{url}/health_check_with_key",
                params={"seed_key": derived_key},
                headers={"Authorization": f"Bearer {handle1.seed_token}"},
                timeout=1,
            ).status_code
            == 200
        )
        # Valid lookup key + per-session token also succeeds on handle2.
        fetched = r.client.fetch_seed_transfer_info(
            f"http://127.0.0.1:{handle2.port}",
            derived_key,
            1.0,
            seed_token=handle2.seed_token,
        )
        assert fetched is not None
        assert fetched.session_id == "10.42.3.7:61002"
        assert fetched.weights == transfer_info.weights
    finally:
        assert handle1.stop()
        assert handle2.stop()


def test_live_seed_server_rejects_non_ascii_and_spoofed_forwarded_headers(live_session, monkeypatch):
    r = live_session
    # Even if the environment sets FORWARDED_ALLOW_IPS=*, proxy_headers=False must keep
    # request.client bound to the real TCP peer address.
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    transfer_info = r.runtime.types.SeedTransferInfo(
        session_id="native-session",
        weights={"w": [1024, 4, 4, [4], "float32"]},
        formats={"w": 2},
    )

    xff_handle = r.server_module.start_rfork_server("live-key", transfer_info, bind_host="127.0.0.1", port=0)
    r.handles.append(xff_handle)
    non_ascii_handle = r.server_module.start_rfork_server("live-key", transfer_info, bind_host="127.0.0.1", port=0)
    r.handles.append(non_ascii_handle)
    try:
        xff_url = f"http://127.0.0.1:{xff_handle.port}"
        xff_statuses = [
            requests.get(
                f"{xff_url}/health_check_with_key",
                params={"seed_key": "wrong"},
                headers={"X-Forwarded-For": f"203.0.113.{idx}"},
                timeout=1,
            ).status_code
            for idx in range(8)
        ]
        assert xff_statuses == [400, 400, 400, 400, 400, 429, 429, 429]
        # Same peer without X-Forwarded-For shares the locked-out bucket for invalid attempts,
        # while a valid credential still succeeds.
        assert (
            requests.get(f"{xff_url}/health_check_with_key", params={"seed_key": "wrong"}, timeout=1).status_code == 429
        )
        assert (
            requests.get(
                f"{xff_url}/health_check_with_key",
                params={"seed_key": "live-key"},
                headers={"Authorization": f"Bearer {xff_handle.seed_token}"},
                timeout=1,
            ).status_code
            == 200
        )

        # Non-ASCII query keys and raw non-ASCII latin-1 Bearer bytes must return 400/404
        # (never HTTP 500) and count toward the failure throttle on the real uvicorn listener.
        non_ascii_url = f"http://127.0.0.1:{non_ascii_handle.port}"
        with httpx.Client(trust_env=False, timeout=2.0) as raw_client:
            non_ascii_statuses = []
            for idx in range(8):
                if idx % 2 == 0:
                    resp = raw_client.get(
                        f"{non_ascii_url}/health_check_with_key",
                        params={"seed_key": f"\u00e9-key-{idx}"},
                    )
                else:
                    resp = raw_client.get(
                        f"{non_ascii_url}/health_check_with_key",
                        params={"seed_key": "live-key"},
                        headers=[(b"authorization", b"Bearer \xe9")],
                    )
                non_ascii_statuses.append(resp.status_code)
            assert non_ascii_statuses == [400, 400, 400, 400, 400, 429, 429, 429]
            meta_resp = raw_client.get(
                f"{non_ascii_url}/get_rfork_transfer_engine_info",
                params={"seed_key": "\u00e9-key"},
                headers=[(b"authorization", b"Bearer \xe9")],
            )
            assert meta_resp.status_code == 429
    finally:
        assert xff_handle.stop()
        assert non_ascii_handle.stop()


def test_seed_server_throttles_auth_failures_across_endpoints_with_backoff(live_session):
    r = live_session
    clock = SimpleNamespace(now=100.0)
    throttle = r.server_module._AuthFailureThrottle(
        window_sec=60.0,
        max_failures_per_client=3,
        base_lockout_sec=30.0,
        max_lockout_sec=90.0,
        global_max_failures=100,
        max_tracked_clients=4,
        time_fn=lambda: clock.now,
    )
    transfer_info = r.runtime.types.SeedTransferInfo(
        session_id="native-session",
        weights={"w": [1024, 4, 4, [4], "float32"]},
        formats={"w": 2},
    )
    app = r.server_module.create_seed_app(
        "live-key",
        transfer_info,
        expected_seed_token="secret-session-token",
        auth_throttle=throttle,
    )
    client = TestClient(app)
    valid_headers = {"Authorization": "Bearer secret-session-token"}
    invalid_headers = {"Authorization": "Bearer wrong-token"}

    # Failures accumulate across both routes, including non-ASCII inputs (no HTTP 500).
    assert client.get("/health_check_with_key", params={"seed_key": "\u00e9-key"}).status_code == 400
    assert (
        client.get(
            "/get_rfork_transfer_engine_info",
            params={"seed_key": "live-key"},
            headers=[(b"authorization", b"Bearer \xe9")],
        ).status_code
        == 404
    )
    assert client.get("/health_check_with_key", params={"seed_key": "wrong"}).status_code == 400

    # Once locked out, invalid attempts on either route receive 429 + Retry-After.
    throttled = client.get("/health_check_with_key", params={"seed_key": "live-key"}, headers=invalid_headers)
    assert throttled.status_code == 429
    assert int(throttled.headers["Retry-After"]) == 30
    assert (
        client.get(
            "/get_rfork_transfer_engine_info", params={"seed_key": "live-key"}, headers=invalid_headers
        ).status_code
        == 429
    )

    # Second lockout doubles to 60s; third clamps at max_lockout_sec (90s).
    clock.now += 30.0
    for _ in range(3):
        assert client.get("/health_check_with_key", params={"seed_key": "wrong"}).status_code == 400
    second_lockout = client.get("/health_check_with_key", params={"seed_key": "live-key"}, headers=invalid_headers)
    assert second_lockout.status_code == 429
    assert int(second_lockout.headers["Retry-After"]) == 60

    clock.now += 60.0
    for _ in range(3):
        assert client.get("/health_check_with_key", params={"seed_key": "wrong"}).status_code == 400
    third_lockout = client.get("/health_check_with_key", params={"seed_key": "live-key"}, headers=invalid_headers)
    assert third_lockout.status_code == 429
    assert int(third_lockout.headers["Retry-After"]) == 90

    # Even while locked out, valid credentials succeed and reset that client's failure state.
    assert (
        client.get("/health_check_with_key", params={"seed_key": "live-key"}, headers=valid_headers).status_code == 200
    )
    assert (
        client.get(
            "/get_rfork_transfer_engine_info", params={"seed_key": "live-key"}, headers=valid_headers
        ).status_code
        == 200
    )

    # Active lockouts must never be evicted by LRU pressure, and saturated tables fall back
    # to the global failure cap while still permitting valid credentials (no unauthenticated DoS).
    sat_clock = SimpleNamespace(now=500.0)
    sat_throttle = r.server_module._AuthFailureThrottle(
        window_sec=60.0,
        max_failures_per_client=2,
        base_lockout_sec=60.0,
        max_lockout_sec=180.0,
        global_max_failures=12,
        max_tracked_clients=3,
        time_fn=lambda: sat_clock.now,
    )
    sat_app = r.server_module.create_seed_app(
        "live-key",
        transfer_info,
        expected_seed_token="secret-session-token",
        auth_throttle=sat_throttle,
    )
    sat_client = TestClient(sat_app)

    # Lock out client A, then flood more than max_tracked_clients unlocked peers.
    sat_throttle.record_failure("10.0.0.1")
    sat_throttle.record_failure("10.0.0.1")
    assert sat_throttle.check_allowed("10.0.0.1") == pytest.approx(60.0)
    for idx in range(2, 8):
        sat_clock.now += 0.1
        sat_throttle.record_failure(f"10.0.0.{idx}")
    assert sat_throttle.check_allowed("10.0.0.1") is not None
    assert sat_throttle._clients["10.0.0.1"].lockout_count == 1
    assert len(sat_throttle._clients) <= 3

    # Fill all 3 table slots with active lockouts; further overflow keeps the table bounded
    # and triggers the global throttle on invalid attempts without blocking valid credentials.
    for locked_ip in ("10.0.1.1", "10.0.1.2"):
        sat_throttle.record_failure(locked_ip)
        sat_throttle.record_failure(locked_ip)
    assert len(sat_throttle._clients) == 3
    sat_throttle.record_failure("10.0.9.1")
    assert len(sat_throttle._clients) == 3
    assert "10.0.0.1" in sat_throttle._clients
    assert sat_throttle.check_allowed("10.0.99.99") is not None
    assert sat_client.get("/health_check_with_key", params={"seed_key": "wrong"}).status_code == 429
    assert (
        sat_client.get(
            "/get_rfork_transfer_engine_info", params={"seed_key": "live-key"}, headers=valid_headers
        ).status_code
        == 200
    )

    for bad_token in ("", "bad token", "bad\r\ntoken"):
        with pytest.raises(ValueError, match="RFork seed token"):
            r.server_module.create_seed_app("live-key", transfer_info, expected_seed_token=bad_token)


@pytest.mark.parametrize(
    ("global_rank", "is_draft_model", "expected_port"),
    [
        (0, False, 20000),
        (0, True, 20001),
        (3, False, 20006),
        (3, True, 20007),
    ],
)
def test_seed_server_port_reserves_main_and_draft_slots(runtime, global_rank, is_draft_model, expected_port):
    config = replace(runtime.config, seed_port_base=20000)
    identity = replace(runtime.identity, global_rank=global_rank, is_draft_model=is_draft_model)

    assert runtime.session._resolve_seed_server_port(config, identity) == expected_port


def test_seed_server_port_zero_keeps_dynamic_allocation(runtime):
    identity = replace(runtime.identity, global_rank=3, is_draft_model=True)

    assert runtime.session._resolve_seed_server_port(runtime.config, identity) == 0


def test_configured_seed_port_falls_back_when_already_in_use(live_session):
    r = live_session
    occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    occupied.bind(("127.0.0.1", 0))
    occupied.listen(1)
    occupied_port = occupied.getsockname()[1]
    r.session.config = replace(r.session.config, seed_port_base=occupied_port)

    try:
        assert r.session.start_seed_service(dummy_model(), True) is r.runtime.types.RForkSeedServiceStartResult.STARTED
        assert r.session.seed_server.port != occupied_port
    finally:
        occupied.close()


def test_rejected_advertisement_cleans_real_server_before_unregister(live_session):
    r = live_session
    r.session.planner.report_seed_once.return_value = r.runtime.types.SeedReportResult(
        r.runtime.types.SeedReportStatus.REJECTED, "status=400"
    )

    def unregister():
        assert r.handles and not r.handles[0].is_alive
        assert r.handles[0].sock.fileno() == -1
        return True

    r.session.transfer_backend.unregister_memory_region.side_effect = unregister
    assert r.session.start_seed_service(dummy_model(), True) is r.runtime.types.RForkSeedServiceStartResult.FAILED
    assert r.session.seed_server is None
    r.session.transfer_backend.unregister_memory_region.assert_called_once()


def test_transient_initial_advertisement_recovers_without_restarting_instance(live_session):
    r = live_session
    r.session.config = replace(r.session.config, heartbeat_interval_sec=0.02)
    recovered = threading.Event()
    retryable = r.runtime.types.SeedReportResult(r.runtime.types.SeedReportStatus.RETRYABLE, "ConnectTimeout")
    accepted = r.runtime.types.SeedReportResult(r.runtime.types.SeedReportStatus.ACCEPTED)

    def report(*_args, **_kwargs):
        if r.session.planner.report_seed_once.call_count == 1:
            return retryable
        recovered.set()
        return accepted

    r.session.planner.report_seed_once.side_effect = report
    assert r.session.start_seed_service(dummy_model(), True) is r.runtime.types.RForkSeedServiceStartResult.STARTED
    handle = r.session.seed_server
    assert handle.is_alive
    assert recovered.wait(2)
    assert r.session.state is r.runtime.types.RForkLifecycleState.SERVING
    assert r.session.shutdown()
    assert not handle.is_alive


@pytest.mark.parametrize("removal_fails", [False, True])
def test_lost_publish_response_cleans_or_retains_live_resources(live_session, monkeypatch, removal_fails):
    r = live_session
    planner = r.runtime.client.RForkPlannerClient(r.session.config, r.runtime.identity)
    planner.bind_structural_digest("digest")
    # Keep the fixture's Mock for teardown, but route planner calls through the real client.
    r.session.planner.report_seed_once.side_effect = planner.report_seed_once
    r.session.planner.remove_seed.side_effect = planner.remove_seed
    remote_seeds = set()

    def post(url, *, headers, **kwargs):
        identity = (headers["SEED_IP"], headers["SEED_PORT"], headers["SEED_RANK"])
        if url.endswith("/add_seed"):
            remote_seeds.add(identity)
            raise requests.Timeout("response lost after commit")
        assert url.endswith("/remove_seed")
        assert r.handles[0].is_alive
        r.session.transfer_backend.unregister_memory_region.assert_not_called()
        if removal_fails:
            return SimpleNamespace(status_code=503)
        remote_seeds.discard(identity)
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(requests, "post", post)
    assert r.session.start_seed_service(dummy_model(), True) is r.runtime.types.RForkSeedServiceStartResult.STARTED
    assert planner.last_advertisement is not None
    assert remote_seeds and r.session.seed_server.is_alive
    r.session.transfer_backend.unregister_memory_region.assert_not_called()
    if removal_fails:
        assert not r.session.prepare_for_fallback().can_schedule_seed
        assert r.session.seed_server.is_alive
        # A later acknowledged removal releases the resources in order.
        removal_fails = False
    assert r.session.prepare_for_fallback().can_schedule_seed
    assert not remote_seeds
    assert planner.last_advertisement is None
    assert r.session.seed_server is None
    assert not r.handles[0].is_alive
    r.session.transfer_backend.unregister_memory_region.assert_called_once()


@pytest.mark.parametrize("phase", ["health", "report"])
def test_start_network_work_does_not_hold_state_lock(live_session, monkeypatch, phase):
    r = live_session
    entered, resume = threading.Event(), threading.Event()
    if phase == "health":
        original = r.runtime.session.start_rfork_server

        def start(*args, **kwargs):
            entered.set()
            assert resume.wait(4)
            return original(*args, **kwargs)

        monkeypatch.setattr(r.runtime.session, "start_rfork_server", start)
    else:

        def report(*args, **kwargs):
            entered.set()
            assert resume.wait(4)
            return True

        r.session.planner.report_seed_once.side_effect = report
    results = []

    def startup():
        results.append(r.session.start_seed_service(dummy_model(), True))

    worker = threading.Thread(target=startup, daemon=True)
    try:
        worker.start()
        assert entered.wait(3)
        assert r.session._lock.acquire(timeout=0.5), f"{phase} I/O still holds session state lock"
        try:
            assert r.session.state is r.runtime.types.RForkLifecycleState.CLEANUP_REQUIRED
            assert not r.session.register_destination(object(), True)
            assert not r.session.acquire_seed()
            # Cancellation during startup must suppress or roll back publication.
            r.session.lease_release_stop_event.set()
        finally:
            r.session._lock.release()
    finally:
        resume.set()
        worker.join(5)
    assert not worker.is_alive()
    assert results == [r.runtime.types.RForkSeedServiceStartResult.FAILED]
    assert r.session.seed_server is None
    assert r.handles and all(not handle.is_alive for handle in r.handles)
    if phase == "health":
        r.session.planner.report_seed_once.assert_not_called()
