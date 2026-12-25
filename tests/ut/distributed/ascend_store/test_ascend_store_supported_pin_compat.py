# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Supported-pin compatibility for the AscendStore load-lifetime layer.

The supported vLLM Core pins predate the selective-recovery evidence contract
(KVLoadAttestation / KVLoadFailureReport and the load_attestations channel)
and the terminal receive attempt-identity contract
(finished_recving_generations / supports_attempt_terminal_identity).  This
module runs on EVERY pin and pins what must hold there:

* the AscendStore modules import and the default fail/recompute paths run;
* an explicit repair policy without the evidence contract fails closed;
* the Mooncake writer-state classifier keeps its duration semantics;
* a receive that failed with an unknown transport writer state on a Core
  that cannot express permanent quarantine fails closed: no finished or
  failed receive record is published and the worker stops the engine, so
  the possibly-live writer's claim blocks stay out of the allocator.
"""

from __future__ import annotations

import importlib
import time
from types import MethodType
from typing import Any

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from tests.ut.distributed.ascend_store.test_ascend_store_async_load_liveness import (
    BLOCK,
    PREFIX_A,
    RequestStatus,
    consumer_tokens,
    expected_block_values,
    seed_store,
)
from tests.ut.distributed.ascend_store.test_ascend_store_async_load_liveness import (
    engine_factory as _engine_factory,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import writer_state_getter
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.contract import (
    evidence_contract_available,
    quarantine_contract_available,
    terminal_identity_contract_available,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.evidence import evidence_enabled

pytestmark = [pytest.mark.cpu_test]

# Re-export the liveness harness fixture (ruff cannot see fixture injection).
engine_factory = _engine_factory

CLAIM_BLOCKS = len(PREFIX_A) // BLOCK

PRODUCTION_MODULES = (
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.contract",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.evidence",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base",
    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend",
)


def test_production_modules_import_on_supported_pins():
    for module in PRODUCTION_MODULES:
        assert importlib.import_module(module) is not None


def test_evidence_gate_on_supported_pins():
    kwargs = dict(
        contract_importable=evidence_contract_available(),
        num_prefix_cacheable_groups=1,
        num_kv_cache_groups=1,
        use_hybrid=False,
        use_layerwise=False,
    )
    # The default fail/recompute policies never activate the evidence path.
    assert evidence_enabled("fail", **kwargs) is False
    assert evidence_enabled("recompute", **kwargs) is False
    if evidence_contract_available():
        assert evidence_enabled("repair", **kwargs) is True
    else:
        with pytest.raises(RuntimeError, match="requires the vLLM v1 structured"):
            evidence_enabled("repair", **kwargs)


def test_terminal_identity_opt_in_matches_the_core_contract():
    connector = AscendStoreConnector.__new__(AscendStoreConnector)
    assert connector.supports_attempt_terminal_identity is terminal_identity_contract_available()


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_default_policies_run_an_async_load(engine_factory, policy):
    engine = engine_factory(policy)
    seed_store(engine)
    request = engine.request("X", consumer_tokens(PREFIX_A, 9001))

    engine.step(track=[request])  # the external load is admitted and completes
    assert len(engine.store.get_calls) == 1
    for block in range(CLAIM_BLOCKS):
        assert engine.block_values(request, block) == expected_block_values(engine, PREFIX_A, block)

    engine.run_until_gone(request)
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert len(engine.store.get_calls) == 1


def _uncertain_writer_get(keys, addrs, sizes, *, memory_location=None):
    """A GET whose transport writer state is unknown (timeout-class)."""
    return [-1102] + [0] * (len(keys) - 1), True


@pytest.mark.skipif(
    quarantine_contract_available(),
    reason="a contract-present Core quarantines the claim instead of stopping the engine",
)
def test_async_receive_with_unknown_writer_fails_closed_without_quarantine(engine_factory):
    engine = engine_factory("recompute")
    seed_store(engine)
    free0 = engine.free_blocks()
    engine.store.get_with_writer_state = MethodType(
        lambda self, keys, addrs, sizes, *, memory_location=None: _uncertain_writer_get(keys, addrs, sizes),
        engine.store,
    )
    request = engine.request("X", consumer_tokens(PREFIX_A, 9001))

    with pytest.raises(RuntimeError, match="unknown transport writer state"):
        engine.step(track=[request])

    # No terminal record may be published for the uncertain receive: neither
    # finished_recving nor failed_recving (the failure arm would release the
    # claim through the scheduler).
    thread = engine.pool.kv_recv_thread
    assert thread.finished_requests == set()
    assert thread.failed_requests == set()
    # The claim still holds its blocks and the request still waits for it.
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS
    assert request.request_id in engine.scheduler.connector.connector_scheduler._async_loading_req_ids

    # The worker keeps failing closed on every later step until a restart.
    with pytest.raises(RuntimeError, match="unknown transport writer state"):
        engine.step(track=[request])
    assert engine.free_blocks() == free0 - CLAIM_BLOCKS


@pytest.mark.parametrize("codes, uncertain, raises", [([-1102], False, False), (None, True, True)])
def test_sync_load_path_fails_the_worker_on_an_unknown_writer_state(engine_factory, codes, uncertain, raises):
    engine = engine_factory("recompute")
    pool = engine.pool
    pool.m_store.get_with_writer_state = lambda keys, addrs, sizes, **_: (codes, uncertain)
    if raises:
        with pytest.raises(RuntimeError, match="Restart the engine"):
            pool._sync_get_or_raise("req-1", ["k"], [[1]], [[8]])
    else:
        assert pool._sync_get_or_raise("req-1", ["k"], [[1]], [[8]]) == codes


class _FakeMooncake:
    def __init__(self, codes, sleep_s=0.0, raises=False):
        self.codes, self.sleep_s, self.raises = codes, sleep_s, raises

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        time.sleep(self.sleep_s)
        if self.raises:
            raise RuntimeError("binding raised")
        return self.codes


def _backend(monkeypatch, fake):
    monkeypatch.setattr(mooncake_backend, "_transfer_timeout_s", lambda: 0.05)
    backend = mooncake_backend.MooncakeBackend.__new__(mooncake_backend.MooncakeBackend)
    backend._lazy_init = False
    backend._store_initialized = True
    backend.store = fake
    return backend


@pytest.mark.parametrize(
    "fake, expected",
    [
        (_FakeMooncake([-1102, 4096]), ([-1102, 0], False)),
        (_FakeMooncake([-1102], sleep_s=0.12), ([-1102], True)),
        (_FakeMooncake([8192, 8192], sleep_s=0.12), ([0, 0], False)),
        (_FakeMooncake([], raises=True), (None, True)),
    ],
    ids=["quick-failure", "slow-failure", "slow-success", "binding-raised"],
)
def test_backend_classifies_a_failed_get_by_its_duration(monkeypatch, fake, expected):
    assert _backend(monkeypatch, fake).get_with_writer_state(["k"], [[1]], [[8]]) == expected


def test_backend_treats_the_store_wait_limit_as_uncertain(monkeypatch):
    monkeypatch.setattr(mooncake_backend, "_transfer_timeout_s", lambda: 3600.0)
    monkeypatch.setattr(mooncake_backend, "MOONCAKE_STORE_WAIT_TIMEOUT_S", 0.05)
    backend = _backend(monkeypatch, _FakeMooncake([-1102], sleep_s=0.12))
    assert backend.get_with_writer_state(["k"], [[1]], [[8]]) == ([-1102], True)


def test_a_store_double_without_the_classifier_takes_the_plain_get_path():
    """A duck-typed store double auto-creates any attribute; the writer-state
    probe must not take that attribute for the real classifier (a MagicMock
    call returns a mock, not a (codes, writer_unknown) tuple). Instance-level
    injection and a class-level declaration must both still be honoured."""
    from unittest.mock import MagicMock

    auto_created = MagicMock()
    assert writer_state_getter(auto_created) is None
    auto_created.get.return_value = [0, 0]

    class Injected:
        get_with_writer_state: Any

        def get(self, keys, addrs, sizes):
            return [0, 0]

    injected = Injected()
    injected.get_with_writer_state = MethodType(lambda self, keys, addrs, sizes: ([0, 0], True), injected)
    assert writer_state_getter(injected) is not None

    class Declared:
        def get(self, keys, addrs, sizes):
            return [0, 0]

        def get_with_writer_state(self, keys, addrs, sizes):
            return [0, 0], False

    assert writer_state_getter(Declared()) is not None


# ---------------------------------------------------------------------------
# AUD-1 (V5): the default-configuration timeout window of the classifier
# ---------------------------------------------------------------------------
# The AscendStore connector never exports ASCEND_TRANSFER_TIMEOUT (only the p2p
# connectors do), so the pinned Mooncake Ascend direct transport keeps its own
# per-attempt default (transfer_executor_base.h:55, 10000 ms) and retries
# kTransferRetryTimes = 2 times: a timeout-class failure returns after about
# 20 s with its native transfer possibly still running. The classifier's bound
# must therefore never exceed that transport default, whatever the HCCL-derived
# fallback of get_transfer_timeout_value() says (33064 ms with default HCCL
# knobs, i.e. above the whole retry budget).
PINNED_MOONCAKE_TRANSFER_TIMEOUT_MS = 10_000.0
PINNED_MOONCAKE_RETRY_ATTEMPTS = 2
DEFAULT_CONFIG_WINDOW_S = (10.0, 20.0, 32.0)


def test_default_configuration_bound_covers_the_transport_timeout_window(monkeypatch):
    """With ASCEND_TRANSFER_TIMEOUT unset the classifier bound must be <= the
    transport's real per-attempt timeout (10 s), and a failed GET that took a
    timeout-window duration must be classified unknown. A definite fast failure
    stays terminal."""
    monkeypatch.delenv("ASCEND_TRANSFER_TIMEOUT", raising=False)
    bound_s = mooncake_backend._transfer_timeout_s()
    retry_budget_s = PINNED_MOONCAKE_TRANSFER_TIMEOUT_MS / 1000.0 * PINNED_MOONCAKE_RETRY_ATTEMPTS
    assert bound_s <= PINNED_MOONCAKE_TRANSFER_TIMEOUT_MS / 1000.0, (
        f"the default classifier bound {bound_s:.3f} s is above the pinned "
        f"transport's per-attempt timeout {PINNED_MOONCAKE_TRANSFER_TIMEOUT_MS / 1000.0:.3f} s"
    )
    for elapsed_s in DEFAULT_CONFIG_WINDOW_S:
        assert mooncake_backend.writer_state_unknown([-800], elapsed_s) is True, (
            f"a failed GET of {elapsed_s:.1f} s (inside the {retry_budget_s:.1f} s "
            "two-attempt transport budget) was classified terminal"
        )
    assert mooncake_backend.writer_state_unknown([-800], 0.05) is False


def test_backend_classifies_a_default_config_timeout_as_unknown(monkeypatch):
    """The real backend path with the environment unset: a failed GET whose
    measured duration is inside the pinned transport's timeout window reports
    the writer state as unknown."""
    monkeypatch.delenv("ASCEND_TRANSFER_TIMEOUT", raising=False)
    backend = mooncake_backend.MooncakeBackend.__new__(mooncake_backend.MooncakeBackend)
    backend._lazy_init = False
    backend._store_initialized = True
    backend.store = _FakeMooncake([-800])
    calls = {"n": 0}

    def fake_clock():
        calls["n"] += 1
        return 100.0 if calls["n"] == 1 else 112.0  # the GET took 12 s

    monkeypatch.setattr(mooncake_backend.time, "perf_counter", fake_clock)
    assert backend.get_with_writer_state(["k"], [[1]], [[8]]) == ([-800], True)
