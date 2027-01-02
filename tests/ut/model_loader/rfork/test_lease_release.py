# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.model_loader.rfork.session_test_utils import dummy_model, make_session, run_and_join

from .rfork_test_support import _load_module


@pytest.mark.parametrize("tp_rank", [0, 2])
def test_session_passes_tp_rank_to_transfer_backend(runtime, monkeypatch, tp_rank):
    backend_factory = Mock()
    monkeypatch.setattr(runtime.session, "RForkTransferBackend", backend_factory)
    identity = replace(runtime.identity, tp_rank=tp_rank)

    session = runtime.session.RForkSession(runtime.config, identity)

    backend_factory.assert_called_once_with(tp_rank=tp_rank)
    assert session.transfer_backend is backend_factory.return_value


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (200, "RELEASED"),
        (404, "RELEASED"),
        (400, "REJECTED"),
        (408, "RETRYABLE"),
        (429, "RETRYABLE"),
        (503, "RETRYABLE"),
    ],
)
def test_release_classifies_response_without_changing_wire_protocol(runtime, monkeypatch, status, expected):
    post = Mock(return_value=SimpleNamespace(status_code=status, text="rejected"))
    monkeypatch.setattr(runtime.client.requests, "post", post)
    client = runtime.client.RForkPlannerClient(runtime.config, runtime.identity)

    assert client.release_seed_once(runtime.lease).name == expected
    post.assert_called_once_with(
        "http://planner/put_seed",
        headers={"SEED_IP": "127.0.0.1", "SEED_PORT": "1234", "USER_ID": "private-user-id", "SEED_RANK": "0"},
        timeout=0.1,
        allow_redirects=False,
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [(200, "ACCEPTED"), (400, "REJECTED"), (408, "RETRYABLE"), (429, "RETRYABLE"), (503, "RETRYABLE")],
)
def test_seed_report_classifies_response_without_changing_wire_protocol(runtime, monkeypatch, status, expected):
    post = Mock(return_value=SimpleNamespace(status_code=status))
    monkeypatch.setattr(runtime.client.requests, "post", post)
    client = runtime.client.RForkPlannerClient(runtime.config, runtime.identity)
    client.bind_structural_digest("digest")

    assert client.report_seed_once(1234, seed_ip="127.0.0.1", seed_token="session-token").status.name == expected
    post.assert_called_once_with(
        "http://planner/add_seed",
        headers={
            "SEED_KEY": client.seed_key,
            "SEED_IP": "127.0.0.1",
            "SEED_PORT": "1234",
            "SEED_RANK": "0",
            "SEED_REFCNT": "0",
            "SEED_TOKEN": "session-token",
        },
        timeout=0.1,
        allow_redirects=False,
    )


def test_acquire_seed_does_not_swallow_programming_errors(runtime, monkeypatch):
    monkeypatch.setattr(runtime.client.requests, "get", Mock(side_effect=AttributeError("unexpected bug")))
    client = runtime.client.RForkPlannerClient(runtime.config, runtime.identity)
    client.bind_structural_digest("digest")

    with pytest.raises(AttributeError, match="unexpected bug"):
        client.acquire_seed()


def test_shutdown_is_reentrant_safe_and_unregisters_atexit(runtime, monkeypatch):
    session = runtime.session.RForkSession(runtime.config, runtime.identity)
    unregister = Mock()
    monkeypatch.setattr(runtime.session.atexit, "unregister", unregister)
    monkeypatch.setattr(session, "_stop_seed_service", Mock(return_value=True))
    nested_results = []

    def finalize():
        nested_results.append(session.shutdown())
        return True

    session.transfer_backend.finalize_transfer_engine.side_effect = finalize

    assert session.shutdown()
    assert session.shutdown()
    assert nested_results == [False]
    session.transfer_backend.finalize_transfer_engine.assert_called_once_with()
    unregister.assert_called_once_with(session._atexit_callback)


def test_blocked_release_does_not_block_inference_or_shutdown(runtime, monkeypatch):
    session = make_session(runtime)
    entered, resume, startup_done = threading.Event(), threading.Event(), threading.Event()

    def release(_lease):
        entered.set()
        assert resume.wait(3)
        return runtime.types.LeaseReleaseResult.RELEASED

    session.planner.release_seed_once.side_effect = release
    monkeypatch.setattr(
        runtime.session,
        "fetch_seed_transfer_info",
        lambda *args, **kwargs: SimpleNamespace(session_id="seed-session"),
    )
    results = []

    def startup():
        results.append(session.transfer_from_seed(object(), True))
        results.append(session.start_seed_service(dummy_model(), True))
        startup_done.set()

    thread = threading.Thread(target=startup, daemon=True)
    thread.start()
    try:
        assert entered.wait(1)
        assert startup_done.wait(1)
        assert results == [True, runtime.types.RForkSeedServiceStartResult.DEFERRED]
        assert session.shutdown() is False
        session.transfer_backend.finalize_transfer_engine.assert_not_called()
    finally:
        resume.set()
        thread.join(2)
        if session.lease_release_thread is not None:
            session.lease_release_thread.join(2)

    assert session.seed_lease is None
    assert session.shutdown() is True


def test_retry_acknowledgement_promotes_the_model_once(runtime, monkeypatch):
    session = make_session(runtime)
    model = dummy_model()
    session.state = runtime.types.RForkLifecycleState.READY
    session.planner.release_seed_once.side_effect = [
        runtime.types.LeaseReleaseResult.RETRYABLE,
        runtime.types.LeaseReleaseResult.RELEASED,
    ]
    promote = Mock(return_value=True)
    monkeypatch.setattr(session, "_start_seed_service", promote)

    assert session.start_seed_service(model, True) is runtime.types.RForkSeedServiceStartResult.DEFERRED
    session.lease_release_thread.join(2)

    assert session.seed_lease is None
    promote.assert_called_once_with(model, True, None)
    assert session.planner.release_seed_once.call_count == 2


def test_permanent_release_rejection_preserves_the_unresolved_lease(runtime):
    session = make_session(runtime)
    session.planner.release_seed_once.return_value = runtime.types.LeaseReleaseResult.REJECTED

    run_and_join(session)

    assert session.seed_lease is runtime.lease
    assert session._lease_release_exhausted
    assert session.planner.release_seed_once.call_count == 1
    assert session.start_seed_service(dummy_model(), True) is runtime.types.RForkSeedServiceStartResult.FAILED
    assert session.shutdown() is False


def test_transient_release_recovers_after_fast_attempt_budget(runtime, monkeypatch):
    session = make_session(runtime)
    session.config = replace(session.config, lease_release_max_attempts=2, lease_release_retry_interval_sec=0.01)
    monkeypatch.setattr(runtime.session, "LEASE_RELEASE_DEGRADED_RETRY_INTERVAL_SEC", 0.02)
    session.state = runtime.types.RForkLifecycleState.READY
    session.planner.release_seed_once.side_effect = [
        *[runtime.types.LeaseReleaseResult.RETRYABLE] * 4,
        runtime.types.LeaseReleaseResult.RELEASED,
    ]
    promote = Mock(return_value=True)
    monkeypatch.setattr(session, "_start_seed_service", promote)

    assert session.start_seed_service(dummy_model(), True) is runtime.types.RForkSeedServiceStartResult.DEFERRED
    session.lease_release_thread.join(2)

    assert session.seed_lease is None
    assert not session._lease_release_exhausted
    assert session.planner.release_seed_once.call_count == 5
    promote.assert_called_once()


@pytest.mark.parametrize("failure", ["metadata", "read"])
def test_transfer_failure_requires_cleanup_before_publication(runtime, monkeypatch, failure):
    session = make_session(runtime)
    monkeypatch.setattr(
        runtime.session,
        "fetch_seed_transfer_info",
        lambda *args, **kwargs: None if failure == "metadata" else object(),
    )
    session.transfer_backend.read_weights_from_seed.return_value = failure != "read"
    session.planner.release_seed_once.return_value = runtime.types.LeaseReleaseResult.RELEASED

    assert not session.transfer_from_seed(object(), True)
    assert session.state is runtime.types.RForkLifecycleState.CLEANUP_REQUIRED
    run_and_join(session)
    assert session.start_seed_service(dummy_model(), True) is runtime.types.RForkSeedServiceStartResult.FAILED
    assert session.prepare_for_fallback().memory_reset


def test_shutdown_retains_resources_for_an_unresolved_lease(runtime, caplog):
    session = make_session(runtime)

    assert not session.shutdown()
    assert session.seed_lease is runtime.lease
    session.transfer_backend.finalize_transfer_engine.assert_not_called()
    assert "expiry/reclamation policy" in caplog.text


def test_register_destination_binds_structural_digest(runtime, monkeypatch):
    backend = Mock()
    backend.register_memory_region.return_value = True
    backend.registered_structural_digest = "registered-digest"
    monkeypatch.setattr(runtime.session, "RForkTransferBackend", Mock(return_value=backend))
    session = runtime.session.RForkSession(runtime.config, runtime.identity)

    assert session.register_destination(dummy_model(), True)
    assert session.planner.structural_digest == "registered-digest"
    assert session.planner.seed_key == "model-key"


def test_seed_service_refuses_advertisement_after_digest_drift(runtime, monkeypatch, caplog):
    backend = Mock()
    digests = iter(["digest-a", "digest-b"])

    def register(*args):
        backend.registered_structural_digest = next(digests)
        return True

    backend.register_memory_region.side_effect = register
    backend.unregister_memory_region.return_value = True
    monkeypatch.setattr(runtime.session, "RForkTransferBackend", Mock(return_value=backend))
    session = runtime.session.RForkSession(runtime.config, runtime.identity)

    assert session.register_destination(dummy_model(), True)
    assert session.prepare_for_fallback().can_schedule_seed
    assert session.start_seed_service(dummy_model(), True) is runtime.types.RForkSeedServiceStartResult.FAILED
    assert session.planner.structural_digest == "digest-a"
    assert "structure changed" in caplog.text


class _SeedHandle:
    def __init__(self):
        self.is_alive = True

    def stop(self):
        self.is_alive = False
        return True


def _session(runtime):
    session = runtime.session.RForkSession(runtime.config, runtime.identity)
    session.planner.bind_structural_digest("digest")
    session.transfer_backend.finalize_transfer_engine.return_value = True
    session.state = runtime.types.RForkLifecycleState.REGISTERED
    return session


@pytest.mark.parametrize("status", [404, 405, 501])
def test_missing_removal_route_stops_metadata_but_retains_published_memory(runtime, monkeypatch, status):
    session = _session(runtime)
    handle = _SeedHandle()
    session.seed_server = handle
    session.state = runtime.types.RForkLifecycleState.SERVING
    session.planner.last_advertisement = runtime.types.SeedAdvertisement("127.0.0.1", 1234, 0)
    post = Mock(return_value=SimpleNamespace(status_code=status))
    monkeypatch.setattr(runtime.client.requests, "post", post)

    assert not session.shutdown()
    assert not handle.is_alive
    assert session.seed_server is handle
    assert session.planner.last_advertisement is not None
    session.transfer_backend.finalize_transfer_engine.assert_not_called()
    session.transfer_backend.unregister_memory_region.assert_not_called()


@pytest.mark.parametrize("status", [409, 503])
def test_pending_removal_keeps_metadata_available_for_existing_receivers(runtime, monkeypatch, status):
    session = _session(runtime)
    handle = _SeedHandle()
    session.seed_server = handle
    session.state = runtime.types.RForkLifecycleState.SERVING
    session.planner.last_advertisement = runtime.types.SeedAdvertisement("127.0.0.1", 1234, 0)
    monkeypatch.setattr(runtime.client.requests, "post", Mock(return_value=SimpleNamespace(status_code=status)))
    monkeypatch.setattr(runtime.client, "SEED_REMOVAL_RETRY_BACKOFF_SEC", 0)

    assert not session.shutdown()
    assert handle.is_alive
    assert session.seed_server is handle
    assert session.planner.last_advertisement is not None
    session.transfer_backend.finalize_transfer_engine.assert_not_called()


def _configure_real_session(runtime, monkeypatch, model, processed_layout):
    prefix = "vllm_ascend.model_loader.rfork"
    layout = sys.modules[f"{prefix}.tensor_layout"]
    walker = sys.modules["vllm_ascend.model_loader.weight_state"]
    transfer = _load_module(monkeypatch, f"{prefix}.transfer_backend", "transfer_backend.py")
    monkeypatch.setattr(runtime.session, "RForkTransferBackend", transfer.RForkTransferBackend)
    monkeypatch.setattr(
        runtime.client,
        "build_seed_key",
        lambda **kwargs: f"model-key:{kwargs['structural_digest']}",
    )
    monkeypatch.setattr(walker, "is_tensor_on_transfer_device", lambda tensor: True)
    monkeypatch.setattr(layout, "read_npu_format", lambda tensor: 0)
    monkeypatch.setattr(transfer, "read_npu_format", lambda tensor: 0)
    monkeypatch.setattr(sys.modules[f"{prefix}.manifest"], "read_npu_format", lambda tensor: 0)

    def memory_snapshot():
        blocks = [
            {
                "address": tensor.data_ptr(),
                "size": tensor.numel() * tensor.element_size(),
                "state": "active_allocated",
            }
            for _, tensor in layout.collect_transferable_tensors(model, processed_layout)
        ]
        return [{"blocks": blocks}]

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(memory=SimpleNamespace(memory_snapshot=memory_snapshot)),
        raising=False,
    )

    success = SimpleNamespace(is_error=lambda: False, to_string=lambda: "success")
    session = runtime.session.RForkSession(runtime.config, runtime.identity)
    backend = session.transfer_backend
    backend.transfer_engine = SimpleNamespace(
        batch_register_memory_ex=lambda registrations: success,
        batch_unregister_memory=lambda addresses: success,
        batch_transfer_sync_read=lambda *args: success,
        finalize=lambda: success,
    )
    backend._memory_registration_cls = lambda *fields: fields
    backend.transfer_session_id = "receiver-session"
    backend._is_initialized = True

    # Stub external scheduling hooks while exercising real registration and lifecycle logic.
    monkeypatch.setattr(session, "_ensure_lease_release_retry_locked", lambda: None)
    monkeypatch.setattr(session, "_run_seed_heartbeat", lambda *args: None)
    monkeypatch.setattr(session.planner, "report_seed_once", lambda *args, **kwargs: True)
    monkeypatch.setattr(session.planner, "remove_seed", lambda *args, **kwargs: True)
    server = Mock(is_alive=True, port=1234, seed_token="session-token", stop=Mock(return_value=True))
    start_server = Mock(return_value=server)
    monkeypatch.setattr(runtime.session, "start_rfork_server", start_server)
    return session, backend, layout, start_server


def _transfer_model(runtime, monkeypatch, session, backend, model, processed_layout):
    seed_info = runtime.types.SeedTransferInfo(
        "seed-session", dict(backend.weight_manifest), formats=dict(backend.weight_formats)
    )
    monkeypatch.setattr(runtime.session, "fetch_seed_transfer_info", lambda *args, **kwargs: seed_info)
    session.state = runtime.types.RForkLifecycleState.LEASED
    session.seed_lease = runtime.lease
    assert session.transfer_from_seed(model, processed_layout)


@pytest.mark.parametrize("deferred", [False, True])
def test_checkpoint_post_load_rebinds_manifest_without_changing_seed_identity(runtime, monkeypatch, deferred):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
    session, backend, layout, start_server = _configure_real_session(runtime, monkeypatch, model, False)

    try:
        assert session.register_destination(model, False)
        original_digest = session.planner.structural_digest
        original_key = session.planner.seed_key
        _transfer_model(runtime, monkeypatch, session, backend, model, False)
        if not deferred:
            session.seed_lease = None

        model.weight = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(3, 2))
        new_weight = model.weight
        assert session.log_transferred_model_layout(model, False) != original_digest
        compute_digest = Mock(wraps=runtime.session._compute_structural_digest)
        verify_digest = Mock(wraps=session.planner.verify_structural_digest)
        monkeypatch.setattr(runtime.session, "_compute_structural_digest", compute_digest)
        monkeypatch.setattr(session.planner, "verify_structural_digest", verify_digest)

        result = session.start_seed_service(model, False)

        assert result is getattr(runtime.types.RForkSeedServiceStartResult, "DEFERRED" if deferred else "STARTED")
        assert session.planner.structural_digest == original_digest
        assert session.planner.seed_key == original_key
        assert compute_digest.call_count == 0
        assert verify_digest.call_count == 0
        if deferred:
            session.seed_lease = None
            session._promote_deferred_seed()
            assert session.state is runtime.types.RForkLifecycleState.SERVING

        assert backend.weight_manifest["weight"][0] == new_weight.data_ptr()
        assert backend.weight_manifest["weight"][3] == (3, 2)
        if not deferred:
            assert backend.registered_structural_digest == layout.build_structural_digest([("weight", new_weight)])
        assert start_server.call_count == 1
        advertised_info = start_server.call_args.args[1]
        assert start_server.call_args.args[0] == original_key
        assert advertised_info.weights["weight"][0] == new_weight.data_ptr()
        assert advertised_info.weights["weight"][3] == (3, 2)
        assert compute_digest.call_count == 0
        assert verify_digest.call_count == 0
    finally:
        session.seed_lease = None
        assert session.shutdown()


def _published_session(runtime):
    """A SERVING session whose seed server and planner are cheap test doubles."""
    session = runtime.session.RForkSession(runtime.config, runtime.identity)
    session.planner = Mock()
    session.transfer_backend = Mock()
    session.transfer_backend.finalize_transfer_engine.return_value = True
    session.seed_server = SimpleNamespace(stop=lambda: True)
    session.heartbeat_thread = None
    session.state = runtime.types.RForkLifecycleState.SERVING
    return session


def test_final_shutdown_exempts_unsupported_removal(runtime):
    session = _published_session(runtime)
    session.planner.remove_seed.return_value = runtime.types.SeedRemovalResult.UNSUPPORTED

    assert session.shutdown(final=True) is True

    session.transfer_backend.finalize_transfer_engine.assert_called_once()
    assert session.state is runtime.types.RForkLifecycleState.FINALIZED
    assert session.seed_server is None


@pytest.mark.parametrize("outcome", ["UNCONFIRMED", "DRAINING", "RETRYABLE"])
def test_final_shutdown_does_not_exempt_other_removal_outcomes(runtime, outcome):
    session = _published_session(runtime)
    session.planner.remove_seed.return_value = getattr(runtime.types.SeedRemovalResult, outcome)

    assert session.shutdown(final=True) is False

    session.transfer_backend.finalize_transfer_engine.assert_not_called()


def test_explicit_shutdown_keeps_unsupported_as_failure(runtime):
    session = _published_session(runtime)
    session.planner.remove_seed.return_value = runtime.types.SeedRemovalResult.UNSUPPORTED

    assert session.shutdown() is False

    session.transfer_backend.finalize_transfer_engine.assert_not_called()


def test_final_shutdown_still_requires_server_stop_success(runtime):
    session = _published_session(runtime)
    session.planner.remove_seed.return_value = runtime.types.SeedRemovalResult.UNSUPPORTED
    session.seed_server = SimpleNamespace(stop=lambda: False)

    assert session.shutdown(final=True) is False

    session.transfer_backend.finalize_transfer_engine.assert_not_called()


def test_atexit_callback_requests_final_shutdown(runtime, monkeypatch):
    session = _published_session(runtime)
    session.planner.remove_seed.return_value = runtime.types.SeedRemovalResult.UNSUPPORTED
    calls = []

    def record_shutdown(**kwargs):
        calls.append(kwargs)
        return True

    monkeypatch.setattr(session, "shutdown", record_shutdown)

    assert session._atexit_callback() is True

    assert calls == [{"final": True}]


def test_shutdown_releases_legacy_lease_without_ttl(runtime):
    session = make_session(runtime)
    legacy_lease = replace(runtime.lease, lease_ttl_sec=None)
    session.seed_lease = legacy_lease
    session.planner.release_seed_once.return_value = runtime.types.LeaseReleaseResult.RELEASED

    assert session.shutdown()

    session.planner.release_seed_once.assert_called_once_with(legacy_lease)
    assert session.seed_lease is None
    assert session.state is runtime.types.RForkLifecycleState.FINALIZED
    session.transfer_backend.finalize_transfer_engine.assert_called_once_with()


def test_failed_deferred_promotion_cleans_up_seed_start(runtime, monkeypatch):
    session = make_session(runtime)
    session.state = runtime.types.RForkLifecycleState.READY
    session.planner.release_seed_once.side_effect = [
        runtime.types.LeaseReleaseResult.RETRYABLE,
        runtime.types.LeaseReleaseResult.RELEASED,
    ]
    monkeypatch.setattr(session, "_start_seed_service", Mock(return_value=False))
    cleanup = Mock()
    monkeypatch.setattr(session, "_cleanup_failed_seed_start", cleanup)

    assert session.start_seed_service(dummy_model(), True) is runtime.types.RForkSeedServiceStartResult.DEFERRED
    session.lease_release_thread.join(2)

    assert session.seed_lease is None
    cleanup.assert_called_once_with()


def test_seed_service_uses_dynamic_port_when_resolved_port_overflows(runtime, monkeypatch):
    session = make_session(runtime)
    session.seed_lease = None
    session.state = runtime.types.RForkLifecycleState.READY
    session.config = replace(session.config, seed_port_base=20000)
    session.identity = replace(runtime.identity, global_rank=30000)
    session.transfer_backend.transfer_session_id = "native-session"
    session.transfer_backend.weight_manifest = {"weight": [1, 1, 4, [1], "float32"]}
    session.transfer_backend.weight_formats = {"weight": 0}
    start_server = Mock(return_value=Mock(is_alive=True, port=1234, seed_token="session-token"))
    monkeypatch.setattr(runtime.session, "start_rfork_server", start_server)
    monkeypatch.setattr(session, "_run_seed_heartbeat", lambda *args: None)
    session.planner.report_seed_once.return_value = True

    assert session.start_seed_service(dummy_model(), True) is runtime.types.RForkSeedServiceStartResult.STARTED

    assert start_server.call_args.kwargs["port"] == 0
    assert start_server.call_args.kwargs["fallback_to_dynamic_port"] is False
    assert session.state is runtime.types.RForkLifecycleState.SERVING
    session.lease_renew_stop_event.set()
