# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import threading
import unittest
from unittest.mock import MagicMock, patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.circuit_breaker import (  # noqa: E402
    DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S,
    DEFAULT_CIRCUIT_BREAKER_FAILURE_THRESHOLD,
    CircuitBreakerConfig,
    CircuitState,
    StoreCircuitBreaker,
    parse_circuit_breaker_config,
    parse_rpc_timeout_ms,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import (  # noqa: E402
    MooncakeBackend,
    SsdPrefetchConf,
    _inject_store_rpc_timeout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import (  # noqa: E402
    DEFAULT_LOOKUP_RPC_TIMEOUT_MS,
    LookupKeyClient,
)


class _FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestCircuitBreakerConfig(unittest.TestCase):
    def test_parse_circuit_breaker_config_defaults_and_valid_overrides(self):
        cases = [
            (None, DEFAULT_CIRCUIT_BREAKER_FAILURE_THRESHOLD, DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S, True),
            ({}, DEFAULT_CIRCUIT_BREAKER_FAILURE_THRESHOLD, DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S, True),
            ({"circuit_breaker_failure_threshold": 0}, 0, DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S, False),
            ({"circuit_breaker_failure_threshold": 5, "circuit_breaker_cooldown_s": 2.5}, 5, 2.5, True),
            ({"circuit_breaker_cooldown_s": 15}, DEFAULT_CIRCUIT_BREAKER_FAILURE_THRESHOLD, 15.0, True),
        ]
        for extra_config, expected_threshold, expected_cooldown, expected_enabled in cases:
            with self.subTest(extra_config=extra_config):
                cfg = parse_circuit_breaker_config(extra_config)
                self.assertEqual(cfg.failure_threshold, expected_threshold)
                self.assertEqual(cfg.cooldown_s, expected_cooldown)
                self.assertEqual(cfg.enabled, expected_enabled)

    def test_parse_circuit_breaker_config_rejects_invalid_values(self):
        invalid_configs = [
            {"circuit_breaker_failure_threshold": -1},
            {"circuit_breaker_failure_threshold": True},
            {"circuit_breaker_failure_threshold": 1.5},
            {"circuit_breaker_failure_threshold": "3"},
            {"circuit_breaker_cooldown_s": 0},
            {"circuit_breaker_cooldown_s": -5.0},
            {"circuit_breaker_cooldown_s": False},
            {"circuit_breaker_cooldown_s": float("nan")},
            {"circuit_breaker_cooldown_s": float("inf")},
            {"circuit_breaker_cooldown_s": "10"},
        ]
        for extra_config in invalid_configs:
            with self.subTest(extra_config=extra_config), self.assertRaises(ValueError):
                parse_circuit_breaker_config(extra_config)

    def test_parse_rpc_timeout_ms(self):
        self.assertIsNone(parse_rpc_timeout_ms(None))
        self.assertIsNone(parse_rpc_timeout_ms({}))
        self.assertIsNone(parse_rpc_timeout_ms({"rpc_timeout_ms": None}))
        self.assertEqual(parse_rpc_timeout_ms({"rpc_timeout_ms": 2500}), 2500)
        for bad in (0, -100, True, False, 1.5, "1000"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_rpc_timeout_ms({"rpc_timeout_ms": bad})


class TestStoreCircuitBreaker(unittest.TestCase):
    def test_metadata_outage_opens_fast_fails_probes_and_recovers(self):
        clock = _FakeClock()
        breaker = StoreCircuitBreaker(CircuitBreakerConfig(failure_threshold=2, cooldown_s=10.0), clock=clock)

        for _ in range(2):
            token = breaker.acquire("metadata")
            self.assertIsNotNone(token)
            assert token is not None
            breaker.record_failure(token)

        self.assertEqual(breaker.state, CircuitState.OPEN)
        self.assertEqual(breaker.open_reason, "metadata")
        self.assertEqual(breaker.pending_recovery, frozenset({"metadata"}))
        self.assertIsNone(breaker.acquire("metadata"))
        self.assertIsNone(breaker.acquire("transfer"))

        # Failed probe after cooldown keeps circuit open for another full cooldown.
        clock.advance(10.0)
        probe = breaker.acquire("metadata")
        self.assertIsNotNone(probe)
        assert probe is not None
        self.assertTrue(probe.is_probe)
        self.assertIsNone(breaker.acquire("metadata"))
        breaker.record_failure(probe)
        self.assertEqual(breaker.state, CircuitState.OPEN)

        clock.advance(9.9)
        self.assertIsNone(breaker.acquire("metadata"))

        # Successful metadata probe closes the breaker.
        clock.advance(0.1)
        probe2 = breaker.acquire("metadata")
        self.assertIsNotNone(probe2)
        assert probe2 is not None
        breaker.record_success(probe2)
        self.assertEqual(breaker.state, CircuitState.CLOSED)
        self.assertIsNone(breaker.open_reason)
        self.assertIsNotNone(breaker.acquire("transfer"))

    def test_transfer_outage_survives_healthy_metadata_and_requires_transfer_probe(self):
        clock = _FakeClock()
        breaker = StoreCircuitBreaker(CircuitBreakerConfig(failure_threshold=3, cooldown_s=10.0), clock=clock)

        # Interleaved healthy exists() calls must not reset consecutive get() failures.
        for _ in range(3):
            meta_tok = breaker.acquire("metadata")
            assert meta_tok is not None
            breaker.record_success(meta_tok)
            xfer_tok = breaker.acquire("transfer")
            assert xfer_tok is not None
            breaker.record_failure(xfer_tok)

        self.assertEqual(breaker.state, CircuitState.OPEN)
        self.assertEqual(breaker.open_reason, "transfer")
        self.assertIsNone(breaker.acquire("metadata"))
        self.assertIsNone(breaker.acquire("transfer"))

        # After cooldown, a healthy metadata probe must NOT close a transfer-opened circuit;
        # it arms exactly one transfer probe while keeping other lookups short-circuited.
        clock.advance(10.0)
        meta_probe = breaker.acquire("metadata")
        assert meta_probe is not None and meta_probe.is_probe
        breaker.record_success(meta_probe)
        self.assertEqual(breaker.state, CircuitState.OPEN)
        self.assertIsNone(breaker.acquire("metadata"))

        xfer_probe = breaker.acquire("transfer")
        assert xfer_probe is not None and xfer_probe.is_probe
        self.assertIsNone(breaker.acquire("transfer"))
        # Client still dead -> immediately re-opens on 1 failure.
        breaker.record_failure(xfer_probe)
        self.assertEqual(breaker.state, CircuitState.OPEN)
        self.assertIsNone(breaker.acquire("metadata"))

        # After another cooldown, metadata probe + successful transfer probe closes circuit.
        clock.advance(10.0)
        meta_probe2 = breaker.acquire("metadata")
        assert meta_probe2 is not None
        breaker.record_success(meta_probe2)
        xfer_probe2 = breaker.acquire("transfer")
        assert xfer_probe2 is not None and xfer_probe2.is_probe
        breaker.record_success(xfer_probe2)
        self.assertEqual(breaker.state, CircuitState.CLOSED)
        self.assertIsNone(breaker.open_reason)

    def test_neutral_outcome_and_disabled_breaker(self):
        clock = _FakeClock()
        breaker = StoreCircuitBreaker(CircuitBreakerConfig(failure_threshold=2, cooldown_s=5.0), clock=clock)

        # Neutral results (e.g. pool full -200 or key evicted -704) never open a closed circuit.
        for _ in range(5):
            tok = breaker.acquire("transfer")
            assert tok is not None
            breaker.record_neutral(tok)
        self.assertEqual(breaker.state, CircuitState.CLOSED)

        # Neutral probe keeps an open circuit open without wedging probe_in_flight.
        for _ in range(2):
            tok = breaker.acquire("transfer")
            assert tok is not None
            breaker.record_failure(tok)
        clock.advance(5.0)
        probe = breaker.acquire("transfer")
        assert probe is not None and probe.is_probe
        breaker.record_neutral(probe)
        self.assertEqual(breaker.state, CircuitState.OPEN)
        clock.advance(5.0)
        self.assertIsNotNone(breaker.acquire("transfer"))

        disabled = StoreCircuitBreaker(CircuitBreakerConfig(failure_threshold=0, cooldown_s=5.0), clock=clock)
        for _ in range(10):
            tok = disabled.acquire("metadata")
            assert tok is not None
            disabled.record_failure(tok)
        self.assertEqual(disabled.state, CircuitState.CLOSED)
        self.assertIsNotNone(disabled.acquire("metadata"))

    def test_single_probe_under_concurrency(self):
        clock = _FakeClock()
        breaker = StoreCircuitBreaker(CircuitBreakerConfig(failure_threshold=1, cooldown_s=5.0), clock=clock)
        tok = breaker.acquire("metadata")
        assert tok is not None
        breaker.record_failure(tok)
        clock.advance(5.0)

        barrier = threading.Barrier(8)
        acquired = []
        lock = threading.Lock()

        def worker():
            barrier.wait()
            result = breaker.acquire("metadata")
            with lock:
                acquired.append(result)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        probes = [t for t in acquired if t is not None]
        self.assertEqual(len(probes), 1)
        self.assertTrue(probes[0].is_probe)

    def test_failed_metadata_probe_preserves_pending_transfer_recovery(self):
        clock = _FakeClock()
        breaker = StoreCircuitBreaker(CircuitBreakerConfig(failure_threshold=2, cooldown_s=10.0), clock=clock)

        for _ in range(2):
            tok = breaker.acquire("transfer")
            assert tok is not None
            breaker.record_failure(tok)
        self.assertEqual(breaker.state, CircuitState.OPEN)
        self.assertEqual(breaker.pending_recovery, frozenset({"transfer"}))

        # Transient master outage during metadata probe must not erase pending transfer recovery.
        clock.advance(10.0)
        meta_probe_fail = breaker.acquire("metadata")
        assert meta_probe_fail is not None and meta_probe_fail.is_probe
        breaker.record_failure(meta_probe_fail)
        self.assertEqual(breaker.state, CircuitState.OPEN)
        self.assertEqual(breaker.pending_recovery, frozenset({"metadata", "transfer"}))
        self.assertIsNone(breaker.acquire("transfer"))

        # Master recovers on next probe, but circuit must stay open until transfer also passes.
        clock.advance(10.0)
        meta_probe_ok = breaker.acquire("metadata")
        assert meta_probe_ok is not None and meta_probe_ok.is_probe
        breaker.record_success(meta_probe_ok)
        self.assertEqual(breaker.state, CircuitState.OPEN)
        self.assertEqual(breaker.pending_recovery, frozenset({"transfer"}))
        self.assertIsNone(breaker.acquire("metadata"))

        # Transfer probe still failing keeps circuit open.
        xfer_probe_fail = breaker.acquire("transfer")
        assert xfer_probe_fail is not None and xfer_probe_fail.is_probe
        breaker.record_failure(xfer_probe_fail)
        self.assertEqual(breaker.state, CircuitState.OPEN)
        self.assertEqual(breaker.pending_recovery, frozenset({"transfer"}))

        # Next cooldown: metadata probe + transfer probe both succeed -> closes circuit.
        clock.advance(10.0)
        meta_probe_ok2 = breaker.acquire("metadata")
        assert meta_probe_ok2 is not None
        breaker.record_success(meta_probe_ok2)
        xfer_probe_ok = breaker.acquire("transfer")
        assert xfer_probe_ok is not None and xfer_probe_ok.is_probe
        breaker.record_success(xfer_probe_ok)
        self.assertEqual(breaker.state, CircuitState.CLOSED)
        self.assertEqual(breaker.pending_recovery, frozenset())

    def test_transfer_probe_success_arms_metadata_probe_when_metadata_still_pending(self):
        clock = _FakeClock()
        breaker = StoreCircuitBreaker(CircuitBreakerConfig(failure_threshold=1, cooldown_s=10.0), clock=clock)

        tok = breaker.acquire("metadata")
        assert tok is not None
        breaker.record_failure(tok)
        self.assertEqual(breaker.pending_recovery, frozenset({"metadata"}))

        # A transfer probe arriving first clears transfer but still requires metadata recovery.
        clock.advance(10.0)
        xfer_probe = breaker.acquire("transfer")
        assert xfer_probe is not None and xfer_probe.is_probe
        breaker.record_success(xfer_probe)
        self.assertEqual(breaker.state, CircuitState.OPEN)
        self.assertEqual(breaker.pending_recovery, frozenset({"metadata"}))

        # Armed metadata probe runs immediately without waiting another cooldown.
        meta_probe = breaker.acquire("metadata")
        assert meta_probe is not None and meta_probe.is_probe
        breaker.record_success(meta_probe)
        self.assertEqual(breaker.state, CircuitState.CLOSED)
        self.assertEqual(breaker.pending_recovery, frozenset())


class TestMooncakeBackendCircuitBreaker(unittest.TestCase):
    @staticmethod
    def _make_backend(
        threshold: int = 2,
        cooldown_s: float = 10.0,
    ) -> tuple[MooncakeBackend, _FakeClock]:
        clock = _FakeClock()
        backend = MooncakeBackend.__new__(MooncakeBackend)
        backend.device_id = 0
        backend.store = MagicMock()
        backend.config = MagicMock(preferred_segment=False, prefer_alloc_in_same_node=True)
        backend.local_seg = None
        backend._lazy_init = False
        backend._store_initialized = True
        backend._use_fabric_mem = False
        backend._use_store_independent_te = False
        backend._prefetch_conf = SsdPrefetchConf.disabled()
        backend._store_init_lock = threading.Lock()
        backend._device_regions = {}
        backend._released_regions = set()
        backend._circuit_breaker = StoreCircuitBreaker(
            CircuitBreakerConfig(failure_threshold=threshold, cooldown_s=cooldown_s),
            clock=clock,
        )
        return backend, clock

    def test_master_outage_short_circuits_exists_get_put_and_layerwise(self):
        backend, clock = self._make_backend(threshold=2, cooldown_s=10.0)
        backend.store.batch_is_exist.return_value = [-900, -900]

        self.assertEqual(backend.exists(["k1", "k2"]), [-900, -900])
        self.assertEqual(backend.exists(["k1", "k2"]), [-900, -900])
        self.assertEqual(backend.store.batch_is_exist.call_count, 2)

        # Circuit is now open: exists/get/put/layerwise start & copy fast-fail without hitting SDK.
        self.assertEqual(backend.exists(["k1", "k2"]), [0, 0])
        self.assertEqual(backend.store.batch_is_exist.call_count, 2)
        self.assertIsNone(backend.get(["k1"], [[100]], [[64]]))
        backend.store.batch_get_into_multi_buffers.assert_not_called()
        self.assertFalse(backend.put(["k1"], [[100]], [[64]]))
        backend.store.batch_put_from_multi_buffers.assert_not_called()
        self.assertEqual(backend.batch_get_start(["k1", "k2"]), [-900, -900])
        backend.store.batch_get_session_start.assert_not_called()
        self.assertEqual(backend.batch_put_start(["k1"], [64]), [-900])
        backend.store.batch_put_session_start.assert_not_called()

        # Session cleanup operations remain un-gated so open leases can always be released.
        backend.store.batch_put_session_revoke.return_value = [0]
        self.assertEqual(backend.batch_revoke(["k1"]), [0])
        backend.store.batch_put_session_revoke.assert_called_once_with(["k1"])

        # After cooldown + recovery, operations resume.
        clock.advance(10.0)
        backend.store.batch_is_exist.return_value = [1, 0]
        self.assertEqual(backend.exists(["k1", "k2"]), [1, 0])
        self.assertEqual(backend.store.batch_is_exist.call_count, 3)

    def test_standalone_client_outage_short_circuits_lookup_and_recovers(self):
        backend, clock = self._make_backend(threshold=2, cooldown_s=10.0)
        backend.store.batch_is_exist.return_value = [1, 1]
        backend.store.batch_get_into_multi_buffers.return_value = [-800, -800]

        for _ in range(2):
            self.assertEqual(backend.exists(["k1", "k2"]), [1, 1])
            self.assertEqual(backend.get(["k1", "k2"], [[1], [2]], [[8], [8]]), [-800, -800])

        # Breaker opened by transfer failures -> exists() now returns misses immediately.
        self.assertEqual(backend.exists(["k1", "k2"]), [0, 0])
        self.assertEqual(backend.store.batch_is_exist.call_count, 2)
        self.assertFalse(backend.put(["k1"], [[1]], [[8]]))
        backend.store.batch_put_from_multi_buffers.assert_not_called()

        # After cooldown, exists() probe succeeds against live master, then get() probe fails
        # against still-dead client -> immediately re-opens without needing another full threshold.
        clock.advance(10.0)
        self.assertEqual(backend.exists(["k1", "k2"]), [1, 1])
        self.assertEqual(backend.get(["k1", "k2"], [[1], [2]], [[8], [8]]), [-800, -800])
        self.assertEqual(backend.exists(["k1", "k2"]), [0, 0])
        self.assertEqual(backend.store.batch_is_exist.call_count, 3)

        # Standalone client restarts -> next cooldown probe closes the circuit.
        clock.advance(10.0)
        backend.store.batch_get_into_multi_buffers.return_value = [8, 8]
        self.assertEqual(backend.exists(["k1", "k2"]), [1, 1])
        self.assertEqual(backend.get(["k1", "k2"], [[1], [2]], [[8], [8]]), [0, 0])
        self.assertEqual(backend.exists(["k1", "k2"]), [1, 1])
        self.assertEqual(backend.store.batch_is_exist.call_count, 5)

    def test_non_outage_errors_do_not_open_circuit(self):
        backend, _ = self._make_backend(threshold=2, cooldown_s=10.0)
        # Pool full (-200) and duplicate key (-705) on put; evicted key (-704) on get.
        for code in (-200, -705):
            with self.subTest(put_code=code):
                backend.store.batch_put_from_multi_buffers.return_value = [code]
                for _ in range(4):
                    self.assertEqual(backend.put(["k1"], [[1]], [[8]]), [False])
                self.assertEqual(backend._circuit_breaker.state, CircuitState.CLOSED)

        backend.store.batch_get_into_multi_buffers.return_value = [-704]
        for _ in range(4):
            self.assertEqual(backend.get(["k1"], [[1]], [[8]]), [-704])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.CLOSED)

    def test_layerwise_session_start_does_not_mask_range_transfer_failures_or_close_circuit(self):
        backend, clock = self._make_backend(threshold=3, cooldown_s=10.0)
        backend.store.batch_is_exist.return_value = [1]
        backend.store.batch_get_session_start.return_value = [0]
        backend.store.batch_get_into_multi_buffer_ranges.return_value = [-800]
        backend.store.batch_get_session_end.return_value = 0

        # Each request succeeds in batch_get_start, then fails batch_copy_get once
        # (remaining layers drop the row). Session-start success must NOT reset
        # the transfer failure streak, so the 3rd request opens the breaker.
        for _ in range(3):
            self.assertEqual(backend.batch_get_start(["k1"]), [0])
            self.assertEqual(backend.batch_copy_get(["k1"], [[100]], [[64]], [[0]]), [-800])

        assert backend._circuit_breaker is not None
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)
        self.assertEqual(backend._circuit_breaker.pending_recovery, frozenset({"transfer"}))
        self.assertEqual(backend.batch_get_start(["k1"]), [-900])
        self.assertEqual(backend.batch_copy_get(["k1"], [[100]], [[64]], [[0]]), [-900])
        self.assertEqual(backend.batch_get_end(["k1"]), 0)

        # After cooldown: exists() probe succeeds -> allows at most one session_start
        # prelude (second session_start short-circuits) -> session_start success does
        # NOT close the circuit -> range copy failing keeps circuit open.
        clock.advance(10.0)
        self.assertEqual(backend.exists(["k1"]), [1])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)
        self.assertEqual(backend.batch_get_start(["k1"]), [0])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)
        self.assertEqual(backend.batch_get_start(["k2"]), [-900])
        self.assertEqual(backend.batch_copy_get(["k1"], [[100]], [[64]], [[0]]), [-800])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)

        # Direct layerwise probe (without exists): neutral range result (-704)
        # keeps circuit open without wedging future probes.
        clock.advance(10.0)
        backend.store.batch_get_into_multi_buffer_ranges.return_value = [-704]
        self.assertEqual(backend.batch_get_start(["k1"]), [0])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)
        self.assertEqual(backend.batch_copy_get(["k1"], [[100]], [[64]], [[0]]), [-704])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)

        # Actual byte transfer succeeds -> closes the breaker.
        clock.advance(10.0)
        backend.store.batch_get_into_multi_buffer_ranges.return_value = [64]
        self.assertEqual(backend.batch_get_start(["k1"]), [0])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)
        self.assertEqual(backend.batch_copy_get(["k1"], [[100]], [[64]], [[0]]), [64])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.CLOSED)

    def test_session_start_outage_requires_transfer_probe_and_empty_batch_is_neutral(self):
        backend, clock = self._make_backend(threshold=2, cooldown_s=10.0)
        backend.store.batch_is_exist.return_value = [1]
        backend.store.batch_put_session_start.return_value = [-900]
        backend.store.batch_put_from_multi_buffer_ranges.return_value = []

        # Empty range result is neutral and does not reset transfer failure streak.
        self.assertEqual(backend.batch_put_start(["k1"], [64]), [-900])
        self.assertEqual(backend.batch_copy_put([], [], [], []), [])
        self.assertEqual(backend.batch_put_start(["k1"], [64]), [-900])

        assert backend._circuit_breaker is not None
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)
        self.assertEqual(backend._circuit_breaker.pending_recovery, frozenset({"transfer"}))

        # Healthy exists() alone must NOT close a circuit opened by session_start failures.
        clock.advance(10.0)
        self.assertEqual(backend.exists(["k1"]), [1])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)
        # Empty range copy probe is neutral -> still OPEN.
        self.assertEqual(backend.batch_copy_put([], [], [], []), [])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)

        # Full put session_start + non-empty byte copy closes circuit.
        clock.advance(10.0)
        backend.store.batch_put_session_start.return_value = [0]
        backend.store.batch_put_from_multi_buffer_ranges.return_value = [0]
        self.assertEqual(backend.batch_put_start(["k1"], [64]), [0])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)
        self.assertEqual(backend.batch_copy_put(["k1"], [[100]], [[64]], [[0]]), [0])
        self.assertEqual(backend._circuit_breaker.state, CircuitState.CLOSED)

    def test_inject_store_rpc_timeout(self):
        with patch.dict(os.environ, {}, clear=True):
            _inject_store_rpc_timeout(None)
            self.assertNotIn("MC_RPC_TIMEOUT_MS", os.environ)
            self.assertNotIn("MC_RPC_CONNECT_TIMEOUT_MS", os.environ)

            _inject_store_rpc_timeout({"rpc_timeout_ms": 2000})
            self.assertEqual(os.environ["MC_RPC_TIMEOUT_MS"], "2000")
            self.assertEqual(os.environ["MC_RPC_CONNECT_TIMEOUT_MS"], "2000")

        with patch.dict(
            os.environ,
            {"MC_RPC_TIMEOUT_MS": "30000", "MC_RPC_CONNECT_TIMEOUT_MS": "30000"},
            clear=True,
        ):
            _inject_store_rpc_timeout({"rpc_timeout_ms": 1500})
            self.assertEqual(os.environ["MC_RPC_TIMEOUT_MS"], "1500")
            self.assertEqual(os.environ["MC_RPC_CONNECT_TIMEOUT_MS"], "1500")

    def test_create_scheduler_client_wires_extra_config_and_release_resets_breaker(self):
        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend"
        fake_store = MagicMock()
        fake_store.close.return_value = 0
        fake_store.batch_is_exist.side_effect = RuntimeError("master unreachable")
        fake_cfg = MagicMock(protocol="ascend")
        extra_config = {
            "circuit_breaker_failure_threshold": 1,
            "circuit_breaker_cooldown_s": 5.0,
            "rpc_timeout_ms": 1800,
        }
        with (
            patch.dict(os.environ, {}, clear=True),
            patch(f"{module}.set_scheduler_device"),
            patch(f"{module}.MooncakeStoreConfig.load_from_env", return_value=fake_cfg),
            patch.object(MooncakeBackend, "_setup_store", return_value=fake_store),
        ):
            backend = MooncakeBackend.create_scheduler_client(MagicMock(), extra_config=extra_config)
            self.assertEqual(os.environ["MC_RPC_TIMEOUT_MS"], "1800")
            self.assertEqual(os.environ["MC_RPC_CONNECT_TIMEOUT_MS"], "1800")

        with self.assertRaises(RuntimeError):
            backend.exists(["k1"])
        assert backend._circuit_breaker is not None
        self.assertEqual(backend._circuit_breaker.state, CircuitState.OPEN)
        self.assertEqual(backend.exists(["k1"]), [0])
        self.assertEqual(fake_store.batch_is_exist.call_count, 1)

        backend.release_for_recovery()
        self.assertEqual(backend._circuit_breaker.state, CircuitState.CLOSED)

    def test_lookup_key_client_rpc_timeout_ms(self):
        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key"
        cases = [
            (None, DEFAULT_LOOKUP_RPC_TIMEOUT_MS),
            ({}, DEFAULT_LOOKUP_RPC_TIMEOUT_MS),
            ({"rpc_timeout_ms": 3500}, 3500),
        ]
        for extra_config, expected_timeout in cases:
            with (
                self.subTest(extra_config=extra_config),
                patch(module + ".get_zmq_rpc_path_lookup", return_value="ipc:///tmp/test_lookup"),
                patch(module + ".make_zmq_socket") as mock_make_socket,
                patch(module + ".zmq.Context"),
            ):
                if extra_config is None:
                    config = None
                else:
                    config = MagicMock()
                    config.kv_transfer_config.kv_connector_extra_config = extra_config
                client = LookupKeyClient(config)
                mock_make_socket.return_value.setsockopt.assert_called_once()
                _, timeout_arg = mock_make_socket.return_value.setsockopt.call_args.args
                self.assertEqual(timeout_arg, expected_timeout)
                client.close()


if __name__ == "__main__":
    unittest.main()
