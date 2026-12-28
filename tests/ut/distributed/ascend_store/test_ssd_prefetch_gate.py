from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector as connector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import memcache_backend as mm
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend as mc
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.readiness import (
    LayerwiseKVPoolScheduler,
    ReadinessScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec


@pytest.fixture
def gate():
    store = Mock()

    def init(obj, *args):
        obj.store_scheduler = store
        obj.use_scheduler_lookup = True
        obj.load_specs = {}

    with patch.object(LayerwiseKVPoolScheduler, "__init__", init):
        obj = ReadinessScheduler()
    obj._interval = 0
    obj._scheduler_read_keys = Mock(return_value=["a", "b"])

    def lookup(req, n):
        obj.load_specs["r"] = LoadSpec(n, 64, False)
        return 64 - n, False

    with patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", side_effect=lookup) as base:
        obj.base = base
        yield obj
    obj.stop_prefetch()
    store.batch_add_lease.assert_not_called()
    store.batch_get_replica_desc.assert_not_called()
    store.exists.assert_not_called()


@pytest.mark.parametrize(
    "states,expected,triggers",
    [
        (["READY"], 64, 0),
        (["BYPASS", "BYPASS"], 64, 1),
        (["BYPASS", "READY"], 64, 1),
        (["BYPASS", "PENDING"], None, 1),
        (["PENDING", "PENDING"], None, 0),
        (["PENDING", "READY"], 64, 0),
        (["PENDING", "BYPASS"], 64, 0),
        (["BYPASS", "STALE"], None, 1),
        (["BYPASS", RuntimeError()], 64, 1),
        ([RuntimeError()], 64, 0),
    ],
)
def test_sequence(gate, states, expected, triggers):
    req = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    gate._status.side_effect = states
    step = gate.get_num_new_matched_tokens
    result = step(req, 0)
    if len(states) > 1:
        assert result == (None, False)
        gate._pool.submit(lambda: None).result()
        result = step(req, 0)
    assert result == (expected, False)
    if expected:
        assert step(req, 0) == result
        assert "r" in gate.load_specs
    assert gate.base.call_count == 1
    assert gate.store_scheduler.prefetch_selected.call_count == triggers
    if triggers:
        gate.store_scheduler.prefetch_selected.assert_called_once_with(["a", "b"])
    gate._finish("r")
    assert not gate._checks and not gate._deadlines


def test_timeout(gate):
    assert gate._budget == 30
    req = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    gate._status.return_value = "PENDING"
    assert gate.get_num_new_matched_tokens(req, 0) == (None, False)
    gate._deadlines["r"] = 0
    assert gate.get_num_new_matched_tokens(req, 0) == (64, False)
    gate.store_scheduler.prefetch_selected.assert_not_called()


@pytest.mark.parametrize("backend", ["memcache", "mooncake"])
@pytest.mark.parametrize("lookup", [True, False])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("executor", ["mp", "ray"])
def test_factory(executor, backend, lookup, enabled, monkeypatch):
    extra = dict(backend=backend, use_scheduler_lookup=lookup)
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra),
        parallel_config=SimpleNamespace(distributed_executor_backend=executor),
    )
    monkeypatch.setattr(mc.MooncakeStoreConfig, "load_from_env", lambda: SimpleNamespace(enable_ssd_prefetch=enabled))
    monkeypatch.setattr(mm, "memcache_meta_prefetch_configured", lambda: enabled)
    monkeypatch.setattr(connector, "ReadinessScheduler", lambda *a: True)
    monkeypatch.setattr(connector, "LayerwiseKVPoolScheduler", lambda *a: False)
    assert connector.create_kv_pool_scheduler(config, True) == (enabled and lookup)


@pytest.mark.parametrize("backend", [mc.MooncakeBackend, mm.MemcacheBackend])
def test_probe(backend, monkeypatch):
    import threading

    obj = object.__new__(backend)
    obj._contribute_memory = False
    obj._lazy_init = False
    obj._store_init_lock = threading.RLock()
    obj._prefetch_conf = SimpleNamespace(enabled=True, options=Mock())
    obj.store = Mock()
    monkeypatch.setattr(mm, "memcache_meta_prefetch_configured", lambda: True)
    assert obj.prefetch_reader(True)
    keys = ["local", "remote", "missing"]
    obj.store.batch_probe_key.return_value = [1, 1, 0]
    obj.store.batch_get_key_info.return_value = [Mock(size=lambda: 8), Mock(size=lambda: 8), None]
    assert obj.exists(keys) == [1, 1, 0]
    obj.store.batch_is_exist.assert_not_called()
    if backend is mc.MooncakeBackend:
        assert obj._prefetch_conf.options.grant_read_lease is False
        obj.store.batch_probe_key.assert_called_once_with(keys, "none")
    else:
        obj.store.batch_get_key_info.assert_called_once_with(keys, 0)
    obj.prefetch_selected(["remote"])
    assert obj.store.batch_is_exist.call_count == 1
    assert obj.store.batch_is_exist.call_args.args[0] == ["remote"]


@pytest.mark.parametrize("holder", [True, False])
def test_native_defaults(holder, monkeypatch):
    monkeypatch.setattr(mc, "_mooncake_supports_exist_prefetch", lambda: True)
    monkeypatch.setattr(mc, "_mooncake_setup_has_config_dict", lambda: True)
    monkeypatch.setattr(mc, "_mooncake_exist_options_class", lambda: SimpleNamespace)
    conf = mc._resolve_ssd_prefetch(SimpleNamespace(enable_ssd_prefetch=True, enable_ssd_offload=True), holder)
    assert conf.knobs == {} and conf.options.prefetch_to_memory


def test_mooncake_binding():
    MooncakeDistributedStore = pytest.importorskip("mooncake.store").MooncakeDistributedStore
    for name in ("batch_probe_key", "batch_get_prefetch_status", "batch_is_exist"):
        assert hasattr(MooncakeDistributedStore, name)


def test_stale_rechecks_without_extending_timeout(gate):
    req = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    gate._status.side_effect = ["STALE", "READY"]
    assert gate.get_num_new_matched_tokens(req, 0) == (None, False)
    deadline = gate._deadlines["r"]
    assert "r" not in gate._checks and "r" not in gate.load_specs
    assert gate.get_num_new_matched_tokens(req, 0) == (64, False)
    assert gate._deadlines["r"] == deadline
    assert gate.base.call_count == 2


def test_submit_failure_falls_back_once(gate):
    req = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    gate._status.return_value = "BYPASS"
    gate.store_scheduler.prefetch_selected.side_effect = RuntimeError("unavailable")
    for _ in range(2):
        assert gate.get_num_new_matched_tokens(req, 0) == (64, False)
    gate.store_scheduler.prefetch_selected.assert_called_once_with(["a", "b"])


def test_changed_prefix_discards_old_result(gate):
    req = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    gate._status.side_effect = ["PENDING", "STALE", "READY"]
    assert gate.get_num_new_matched_tokens(req, 0) == (None, False)
    gate._checks["r"].future.result()
    req.block_hashes = [b"b"]
    assert gate.get_num_new_matched_tokens(req, 32) == (32, False)
    assert gate.base.call_count == 2


def test_cancel_pending(gate):
    req = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    gate._status.return_value = "PENDING"
    assert gate.get_num_new_matched_tokens(req, 0) == (None, False)
    with patch.object(LayerwiseKVPoolScheduler, "request_finished", create=True):
        gate.request_finished(req, [])
    assert not gate._checks and not gate._deadlines and not gate._bounds
    assert not gate.load_specs


def test_no_worker_keys_skips_status_and_prefetch(gate):
    req = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    gate._scheduler_read_keys.return_value = []
    assert gate.get_num_new_matched_tokens(req, 0) == (64, False)
    gate._status.assert_not_called()
    gate.store_scheduler.prefetch_selected.assert_not_called()
