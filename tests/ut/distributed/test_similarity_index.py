# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU-only index tests; also runnable with pytest --noconftest."""

import importlib.util
import multiprocessing
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import zmq

# Standalone metadata tests bypass only the package's runtime logging setup
# when vLLM is absent. Production package initialization stays unchanged.
if importlib.util.find_spec("vllm") is None and "vllm_ascend" not in sys.modules:
    _test_package = ModuleType("vllm_ascend")
    _test_package.__path__ = [str(Path(__file__).resolve().parents[3] / "vllm_ascend")]
    _test_package.__spec__ = importlib.util.spec_from_loader("vllm_ascend", loader=None, is_package=True)
    sys.modules["vllm_ascend"] = _test_package

from vllm_ascend.distributed.ec_transfer.similarity.cache_statistics import CacheStatistics  # noqa: E402
from vllm_ascend.distributed.ec_transfer.similarity.similarity_cache_config import SimilarityCacheConfig  # noqa: E402
from vllm_ascend.distributed.ec_transfer.similarity.similarity_index import LocalSimilarityIndex  # noqa: E402
from vllm_ascend.distributed.ec_transfer.similarity.similarity_index_service import (  # noqa: E402
    SimilarityIndexClient,
    SimilarityIndexConfigurationError,
    SimilarityIndexServer,
    SimilarityIndexUnavailable,
    create_similarity_index,
)

# "spawn" children re-import this module (and vLLM) before they can answer.
# Cold CI runners need far longer than a warm developer machine; poll()
# returns as soon as the child reports, so this only bounds the worst case.
_CHILD_STARTUP_TIMEOUT_S = 60


def _serve(connection, stop, endpoint="tcp://127.0.0.1:*"):
    with SimilarityIndexServer(endpoint, "test") as server:
        connection.send(server.endpoint)
        connection.close()
        server.serve_forever(stop)


def _client(endpoint, **kwargs):
    config = SimilarityCacheConfig(
        enabled=True,
        shared_index_endpoint=endpoint,
        shared_index_namespace="test",
        shared_index_timeout_ms=200,
        **kwargs,
    )
    return SimilarityIndexClient(config, model_id="model", merge_size=2)


def _scheduler(endpoint, connection, publish):
    client = _client(endpoint)
    try:
        if publish:
            client.batch_register_phashes([("a", 1 << 63, "resized-a"), ("b", (1 << 63) | 1, "resized-b")])
            client.record_similarity_scores("a", [(0.999, "b")])
            connection.send(True)
        else:
            recalled = client.batch_recall([(1 << 63) | 2])[0]
            entries = client.batch_get_entries(["a", "b"])
            connection.send((recalled, [dict(item.ssim_similar_items) for item in entries]))
    finally:
        client.close()
        connection.close()


@pytest.fixture
def server():
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    stop = ctx.Event()
    process = ctx.Process(target=_serve, args=(child, stop))
    process.start()
    child.close()
    try:
        assert parent.poll(_CHILD_STARTUP_TIMEOUT_S), f"index server did not start (exitcode={process.exitcode})"
        yield parent.recv(), process, stop
    finally:
        stop.set()
        process.join(5)
        if process.is_alive():
            process.terminate()
            process.join(5)
        parent.close()


def test_schedulers_in_distinct_processes_share_recall_and_scores(server):
    endpoint, _, _ = server
    ctx = multiprocessing.get_context("spawn")
    results = []
    for publish in (True, False):
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_scheduler, args=(endpoint, child, publish))
        process.start()
        child.close()
        try:
            assert parent.poll(_CHILD_STARTUP_TIMEOUT_S), f"scheduler did not return (exitcode={process.exitcode})"
            results.append(parent.recv())
        finally:
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)
            parent.close()
        assert process.exitcode == 0
    assert results == [True, (["resized-a", "resized-b"], [{"b": 0.999}, {"a": 0.999}])]


def test_registration_eviction_and_snapshots_are_consistent():
    index = LocalSimilarityIndex(SimilarityCacheConfig(max_capacity=20, eviction_threshold=1, lower_watermark=0.5))
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda i: index.batch_register_phashes([(str(i), i % 4, f"key-{i}")]), range(40)))
    assert len(index.similarity_cache) == 10
    surviving_keys = {key for item in index.similarity_cache.values() for key in item.resized_keys}
    assert set(index.batch_recall([0])[0]) == surviving_keys
    assert set(index.phash_to_resized_mm_hashes) == {item.phash for item in index.similarity_cache.values()}
    for bucket in index._phash_band_index.values():
        assert bucket <= set(index.phash_to_resized_mm_hashes)
    name = next(iter(index.similarity_cache))
    entry = index.batch_get_entries([name])[0]
    entry.ssim_similar_items["alien"] = 1.0
    entry.resized_keys.clear()
    assert not index.batch_get_entries([name])[0].ssim_similar_items
    assert index.batch_get_entries([name])[0].resized_keys


def test_clients_do_not_cache_misses_or_share_shutdown(server):
    endpoint, _, _ = server
    first, second = _client(endpoint), _client(endpoint)
    try:
        assert second.batch_recall([0]) == [[]]
        first.batch_register_phashes([("a", 0, "key-a")])
        first.close()
        assert second.batch_recall([0]) == [["key-a"]]
        second.batch_register_phashes([("a", 0, "key-a")])
        assert second.batch_recall([0]) == [["key-a"]]
    finally:
        first.close()
        second.close()


def test_service_rejects_incompatible_clients(server):
    endpoint, _, _ = server
    client = _client(endpoint)
    try:
        with pytest.raises(SimilarityIndexConfigurationError, match="compatibility"):
            _client(endpoint, max_hamming=0)
        config = replace(client.config, shared_index_namespace="another")
        with pytest.raises(SimilarityIndexConfigurationError, match="namespace"):
            SimilarityIndexClient(config, model_id="model", merge_size=2)
        with pytest.raises(SimilarityIndexConfigurationError, match="compatibility"):
            SimilarityIndexClient(client.config, model_id="different-model", merge_size=2)
    finally:
        client.close()


def test_timeout_resets_socket_and_reconnects_after_restart(server):
    endpoint, process, stop = server
    client = _client(endpoint)
    client.batch_register_phashes([("a", 0, "key-a")])
    original_stats = client.report_cache_statistics("surviving-scheduler", CacheStatistics(2, 3, 4))
    stop.set()
    process.join(5)
    assert not process.is_alive()
    started = time.monotonic()
    with pytest.raises(SimilarityIndexUnavailable):
        client.batch_recall([0])
    assert time.monotonic() - started < 2
    with pytest.raises(SimilarityIndexUnavailable):
        client.batch_recall([0])
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    restart_stop = ctx.Event()
    restarted = ctx.Process(target=_serve, args=(child, restart_stop, endpoint))
    restarted.start()
    child.close()
    try:
        assert parent.poll(_CHILD_STARTUP_TIMEOUT_S), f"restart did not start (exitcode={restarted.exitcode})"
        assert parent.recv() == endpoint
        time.sleep(client.config.shared_index_timeout_ms / 1000)
        # Restarted metadata is cold; clients must not keep stale responses.
        assert client.batch_recall([0]) == [[]]
        recovered_stats = client.report_cache_statistics("surviving-scheduler", CacheStatistics(3, 4, 5))
        assert recovered_stats.counts == CacheStatistics(3, 4, 5)
        assert recovered_stats.epoch != original_stats.epoch
        client.batch_register_phashes([("b", 0, "key-b")])
        assert client.batch_recall([0]) == [["key-b"]]
    finally:
        client.close()
        restart_stop.set()
        restarted.join(5)
        if restarted.is_alive():
            restarted.terminate()
            restarted.join(5)
        parent.close()


@pytest.mark.parametrize(
    "settings",
    [
        {"shared_index_endpoint": "http://localhost:9000"},
        {"shared_index_namespace": ""},
        {"shared_index_timeout_ms": 0},
        {"shared_index_timeout_ms": True},
    ],
)
def test_shared_config_rejects_invalid_settings(settings):
    with pytest.raises(ValueError, match="shared_index"):
        SimilarityCacheConfig(**settings)


def test_shared_config_is_read_from_connector_extra_config():
    settings = {
        "enabled": True,
        "shared_index_endpoint": "tcp://localhost:5558",
        "shared_index_namespace": "deployment",
        "shared_index_timeout_ms": 50,
    }
    vllm_config = SimpleNamespace(
        ec_transfer_config=SimpleNamespace(get_from_extra_config=lambda key, default: settings)
    )
    config = SimilarityCacheConfig.from_vllm_config(vllm_config)
    assert config.shared_index_endpoint == settings["shared_index_endpoint"]
    assert config.shared_index_namespace == settings["shared_index_namespace"]
    assert config.shared_index_timeout_ms == 50


def test_embedded_owner_shares_index_and_releases_address():
    # A temporary ZMQ bind chooses a test port; the embedded factory must bind
    # this address itself, without a separate service process.
    with zmq.Context() as context, context.socket(zmq.REP) as reservation:  # type: ignore[attr-defined]
        reservation.bind("tcp://127.0.0.1:*")
        endpoint = reservation.getsockopt_string(zmq.LAST_ENDPOINT)  # type: ignore[attr-defined]
    config = SimilarityCacheConfig(
        enabled=True, shared_index_endpoint=endpoint, shared_index_namespace="test", shared_index_timeout_ms=200
    )
    owner = create_similarity_index(
        config, SimpleNamespace(data_parallel_index=0, data_parallel_rank=0), model_id="model", merge_size=2
    )
    follower = None
    try:
        # Dense models reset compute ranks to zero. The serving index must
        # prevent this follower from trying to bind the owner's address.
        follower = create_similarity_index(
            config, SimpleNamespace(data_parallel_index=1, data_parallel_rank=0), model_id="model", merge_size=2
        )
        owner.batch_register_phashes([("a", 0, "key-a")])
        assert follower.batch_recall([0]) == [["key-a"]]
        follower.close()
        assert owner.batch_recall([0]) == [["key-a"]]
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_scheduler, args=(endpoint, child, True))
        process.start()
        child.close()
        try:
            assert parent.poll(_CHILD_STARTUP_TIMEOUT_S), f"scheduler did not return (exitcode={process.exitcode})"
            assert parent.recv() is True
        finally:
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)
            parent.close()
        assert process.exitcode == 0
        assert owner.batch_get_entries(["b"])[0].ssim_similar_items == {"a": 0.999}
    finally:
        if follower is not None:
            follower.close()
        owner.close()
    # Shutdown joins the thread and closes its socket before returning.
    restarted = create_similarity_index(config, SimpleNamespace(data_parallel_index=0), model_id="model", merge_size=2)
    try:
        assert restarted.batch_recall([0]) == [[]]
    finally:
        restarted.close()


def test_external_mode_does_not_start_a_second_server(server):
    endpoint, _, _ = server
    config = SimilarityCacheConfig(
        enabled=True, shared_index_endpoint=endpoint, shared_index_namespace="test", shared_index_mode="external"
    )
    client = create_similarity_index(config, SimpleNamespace(data_parallel_index=0), model_id="model", merge_size=2)
    try:
        client.batch_register_phashes([("a", 0, "key-a")])
        assert client.batch_recall([0]) == [["key-a"]]
    finally:
        client.close()


def test_statistics_merge_snapshots_without_double_counting():
    index = LocalSimilarityIndex(SimilarityCacheConfig())
    first = CacheStatistics(exact_hits=8, similarity_hits=1, misses=1)
    second = CacheStatistics(exact_hits=0, similarity_hits=2, misses=18)
    index.report_cache_statistics("dp0-instance", first)
    result = index.report_cache_statistics("dp1-instance", second)
    assert result.counts == CacheStatistics(8, 3, 19)
    assert result.reporting_schedulers == 2
    assert result.counts.hit_rate == pytest.approx(11 / 30)
    assert result.counts.similarity_hit_rate == pytest.approx(3 / 30)
    assert result.counts.similarity_lookup_hit_rate == pytest.approx(3 / 22)
    # Replayed and delayed older reports must not add to or reduce totals.
    assert index.report_cache_statistics("dp1-instance", second) == result
    assert index.report_cache_statistics("dp0-instance", CacheStatistics(1, 0, 0)) == result
    assert index.report_cache_statistics("dp0-restarted", CacheStatistics(0, 1, 0)).counts == CacheStatistics(8, 4, 19)
    assert CacheStatistics().hit_rate == 0
    assert CacheStatistics().similarity_hit_rate == 0
    assert CacheStatistics().similarity_lookup_hit_rate == 0


def test_statistics_updates_are_atomic_and_independent_of_eviction():
    index = LocalSimilarityIndex(SimilarityCacheConfig(max_capacity=2))
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda i: index.report_cache_statistics(str(i % 4), CacheStatistics(i, i, i)), range(40)))
    result = index.report_cache_statistics("0", CacheStatistics())
    assert result.counts == CacheStatistics(150, 150, 150)
    assert result.reporting_schedulers == 4
    index.batch_register_phashes([(str(i), i, str(i)) for i in range(10)])
    assert index.report_cache_statistics("0", CacheStatistics()) == result


def _report_statistics(endpoint, reporter, counts, connection):
    client = _client(endpoint)
    try:
        snapshot = client.report_cache_statistics(reporter, CacheStatistics(*counts))
        connection.send(snapshot)
    finally:
        client.close()
        connection.close()


def test_distinct_scheduler_processes_share_statistics(server):
    endpoint, _, _ = server
    ctx = multiprocessing.get_context("spawn")
    results = []
    # The first scheduler exits before the next reports; its counts must remain.
    for reporter, counts in [("dp0", (8, 1, 1)), ("dp1", (0, 2, 18)), ("dp1", (0, 2, 18))]:
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_report_statistics, args=(endpoint, reporter, counts, child))
        process.start()
        child.close()
        try:
            assert parent.poll(_CHILD_STARTUP_TIMEOUT_S), f"reporter did not return (exitcode={process.exitcode})"
            results.append(parent.recv())
        finally:
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)
            parent.close()
        assert process.exitcode == 0
    assert results[1].counts == CacheStatistics(8, 3, 19)
    assert results[1].reporting_schedulers == 2
    assert results[2] == results[1]
    assert results[0].epoch == results[1].epoch


def test_statistics_retry_after_lost_response_is_idempotent(server):
    endpoint, _, _ = server
    client = _client(endpoint)
    try:
        counts = CacheStatistics(5, 3, 2)
        client.report_cache_statistics("scheduler", counts)
        # Discard the connection as on a timeout after the server applied a write.
        client._reset_socket()
        replay = client.report_cache_statistics("scheduler", counts)
        assert replay.counts == counts
        assert replay.reporting_schedulers == 1
        newer = client.report_cache_statistics("scheduler", CacheStatistics(6, 4, 3))
        assert newer.counts == CacheStatistics(6, 4, 3)
        assert newer.epoch == replay.epoch
    finally:
        client.close()


@pytest.mark.parametrize("invalid", [-1, True, 1.5])
def test_statistics_reject_invalid_counters(invalid):
    with pytest.raises(ValueError, match="nonnegative integers"):
        CacheStatistics(similarity_hits=invalid)
