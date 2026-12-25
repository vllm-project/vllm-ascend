"""Tests for Ascend-specific MultiConnector allocation fan-out."""

import sys
from contextlib import ExitStack, nullcontext
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.config import KVTransferConfig  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole  # noqa: E402

from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import (  # noqa: E402
    AscendMultiConnector,
    MultiConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_scheduler import (
    MooncakePushConnectorScheduler,  # noqa: E402
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker  # noqa: E402
from vllm_ascend.utils import vllm_version_is  # noqa: E402


@pytest.mark.parametrize(
    ("role", "enable_lookup", "with_mooncake", "expected"),
    [
        ("kv_consumer", False, True, True),
        ("kv_consumer", True, True, False),
        ("kv_consumer", False, False, False),
        ("kv_producer", False, True, False),
    ],
)
def test_divergent_local_hits_require_a_capable_lookup_provider(role, enable_lookup, with_mooncake, expected):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePushConnector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler

    store = AscendStoreConnector.__new__(AscendStoreConnector)
    store.kv_role = role
    store.connector_scheduler = KVPoolScheduler.__new__(KVPoolScheduler)
    store.connector_scheduler.enable_lookup = enable_lookup
    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    multi._kv_transfer_config = KVTransferConfig(kv_connector="MultiConnector", kv_role=role)
    multi._connectors = [store]
    if with_mooncake:
        multi._connectors.append(MooncakePushConnector.__new__(MooncakePushConnector))

    assert multi.supports_divergent_local_hybrid_hits is expected


def _hisparse_store_multi_config(*, with_hisparse=True, nnodes=1):
    children = [
        {"kv_connector": "AscendStoreConnector", "kv_role": "kv_both"},
    ]
    if with_hisparse:
        children.insert(0, {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"})
    return SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"connectors": children},
        ),
        parallel_config=SimpleNamespace(nnodes=nnodes),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        speculative_config=None,
    )


@pytest.mark.parametrize("layerwise", [False, True], ids=["pull", "push"])
@pytest.mark.parametrize("role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER])
def test_memfabric_hisparse_pd_async_restore(layerwise, role):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeConnectorV2
    from vllm_ascend.hisparse.connector import HiSparseConnector

    config = _hisparse_store_multi_config()
    child = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {"transfer_backend": "memfabric", "use_layerwise": layerwise},
    }
    config.kv_transfer_config.kv_connector_extra_config["connectors"][1] = child
    cls = MooncakeConnectorV2._get_connector_cls(KVTransferConfig(**child), use_hisparse=True)
    source = HiSparseConnector.__new__(HiSparseConnector)
    source.connector_worker = SimpleNamespace(async_restore=False) if role == KVConnectorRole.WORKER else None
    children = [source, cls.__new__(cls)]
    with patch.object(MultiConnector, "__init__", lambda self, **_: setattr(self, "_connectors", children)):
        AscendMultiConnector(config, role, None)
    if role == KVConnectorRole.WORKER:
        assert source.connector_worker is not None and source.connector_worker.async_restore
    else:
        assert source._restoring == set()


@pytest.mark.parametrize("child", ["HiSparseConnector", "AscendStoreConnector", "MooncakeConnectorStoreV1"])
def test_hisparse_rejects_duplicate_children_and_legacy_store_alias(child):
    config = _hisparse_store_multi_config()
    children = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    if child == "MooncakeConnectorStoreV1":
        children.pop()
    children.append({"kv_connector": child, "kv_role": "kv_both"})
    with (
        patch.object(MultiConnector, "__init__") as initialize_children,
        pytest.raises(ValueError, match="AscendStoreConnector"),
    ):
        AscendMultiConnector(config, KVConnectorRole.SCHEDULER, None)
    initialize_children.assert_not_called()


@pytest.mark.parametrize("store_name", ["AscendStoreConnector", "MooncakeConnectorStoreV1"])
def test_ordinary_store_connector_creation(store_name):
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    from vllm_ascend.distributed.kv_transfer import register_connector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector

    config = _hisparse_store_multi_config(with_hisparse=False)
    config.kv_transfer_config.kv_connector_extra_config["connectors"][0]["kv_connector"] = store_name
    with (
        patch.object(KVConnectorFactory, "_registry", {}),
        patch.dict(OffloadingSpecFactory._registry),
        patch.object(ascend_store_connector, "create_kv_pool_scheduler") as create_scheduler,
    ):
        register_connector()
        connector = AscendMultiConnector(config, KVConnectorRole.SCHEDULER, SimpleNamespace(kv_cache_groups=[]))

    (store,) = connector._connectors
    assert isinstance(store, ascend_store_connector.AscendStoreConnector)
    assert store.connector_scheduler is create_scheduler.return_value


def _mock_mooncake_engine(monkeypatch, connector):
    # Collection can reload the transfer module. Patch the instance used by this hook.
    global_te = connector.unregister_kv_caches.__globals__["global_te"]
    engine = MagicMock()
    engine.register_memory.return_value = engine.unregister_memory.return_value = 0
    monkeypatch.setattr(global_te, "transfer_engine", engine)
    monkeypatch.setattr(global_te, "registered_buffers", [(0x1000, 64)])
    monkeypatch.setattr(global_te, "_unregistered_ptrs", set())
    return engine


@pytest.mark.parametrize(
    "name",
    [
        "MooncakeConnectorV1",
        "MooncakeD2RHConnectorV1",
        "MooncakeConnectorV2",
        "MooncakePullConnector",
        "MooncakePushConnector",
    ],
)
def test_mooncake_remaps_only_shared_engine_buffers(monkeypatch, name):
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    from vllm_ascend.distributed.kv_transfer import register_connector

    with patch.object(KVConnectorFactory, "_registry", {}), patch.dict(OffloadingSpecFactory._registry):
        register_connector()
        cls = KVConnectorFactory.get_connector_class_by_name(name)

    connector = object.__new__(cls)
    engine = _mock_mooncake_engine(monkeypatch, connector)
    connector.connector_worker = SimpleNamespace(engine=engine)
    connector.unregister_kv_caches()
    connector.restore_kv_caches()
    assert engine.mock_calls == [call.unregister_memory(0x1000), call.register_memory(0x1000, 64)]

    # A MemFabric worker must leave another connector's registrations alone.
    engine.reset_mock()
    connector.connector_worker.engine = object()
    connector.unregister_kv_caches()
    connector.restore_kv_caches()
    assert engine.mock_calls == []


@pytest.mark.parametrize("store_first", [True, False])
def test_pd_and_store_share_one_registration_across_kv_remap(monkeypatch, store_first, mocker):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector

    with patch.dict(sys.modules, {"mooncake.store": SimpleNamespace(ReplicateConfig=MagicMock())}):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend

    pd = object.__new__(MooncakePullConnector)
    engine = _mock_mooncake_engine(monkeypatch, pd)
    pd.connector_worker = SimpleNamespace(engine=engine)
    backend = object.__new__(MooncakeBackend)
    backend._uses_global_te = True
    store = object.__new__(AscendStoreConnector)
    store.connector_worker = SimpleNamespace(m_store=backend)
    multi = object.__new__(AscendMultiConnector)
    multi._connectors = [store, pd] if store_first else [pd, store]

    for hook in ("unregister_kv_caches", "restore_kv_caches"):
        pd_hook = mocker.spy(pd, hook)
        store_hook = mocker.spy(store, hook)
        for count in (1, 2):
            getattr(multi, hook)()
            assert pd_hook.call_count == store_hook.call_count == count
    assert engine.mock_calls == [call.unregister_memory(0x1000), call.register_memory(0x1000, 64)]


@pytest.mark.parametrize("source_first", [True, False])
def test_hisparse_source_outlives_store_receive(source_first):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

    config = _hisparse_store_multi_config()
    if not source_first:
        config.kv_transfer_config.kv_connector_extra_config["connectors"].reverse()
    get_entered = Event()
    release_get = Event()
    host_released = Event()
    host_live_when_get_resumes = []

    class Receiver(Thread):
        def run(self):
            get_entered.set()
            if release_get.wait(timeout=5):
                host_live_when_get_resumes.append(not host_released.is_set())

        def stop(self):
            release_get.set()

    receiver = Receiver()
    store = KVPoolWorker.__new__(KVPoolWorker)
    store.kv_recv_thread = receiver
    store.kv_send_thread = None
    store.m_store = SimpleNamespace(close=MagicMock())
    store._closed = False
    source = SimpleNamespace(shutdown=host_released.set)
    children = [source, store] if source_first else [store, source]
    with patch.object(MultiConnector, "__init__", lambda self, **_: setattr(self, "_connectors", children)):
        connector = AscendMultiConnector(config, KVConnectorRole.SCHEDULER, None)

    receiver.start()
    try:
        assert get_entered.wait(timeout=5)
        connector.shutdown()
        assert host_live_when_get_resumes == [True]
        assert host_released.is_set()
        assert not receiver.is_alive()
        store.m_store.close.assert_called_once_with()
    finally:
        release_get.set()
        receiver.join(timeout=5)


def test_hisparse_source_stays_live_if_store_shutdown_fails():
    source = SimpleNamespace(shutdown=MagicMock())
    store = SimpleNamespace(shutdown=MagicMock(side_effect=RuntimeError("Store could not stop")))
    with patch.object(MultiConnector, "__init__", lambda self, **_: setattr(self, "_connectors", [source, store])):
        connector = AscendMultiConnector(_hisparse_store_multi_config(), KVConnectorRole.SCHEDULER, None)
    with pytest.raises(RuntimeError, match="Store could not stop"):
        connector.shutdown()
    source.shutdown.assert_not_called()


@pytest.mark.parametrize("target", ["outer", "hisparse", "store"])
@pytest.mark.parametrize("pd_role", ["kv_producer", "kv_consumer"])
def test_hisparse_store_rejects_pd_roles_before_constructing_children(target, pd_role):
    config = _hisparse_store_multi_config()
    transfer = config.kv_transfer_config
    if target == "outer":
        transfer.kv_role = pd_role
    else:
        child = transfer.kv_connector_extra_config["connectors"][0 if target == "hisparse" else 1]
        child["kv_role"] = pd_role

    error = "PD transport" if target == "outer" and pd_role == "kv_consumer" else "PD disaggregation is unsupported"
    with (
        patch.object(MultiConnector, "__init__") as initialize_children,
        pytest.raises(ValueError, match=error),
    ):
        AscendMultiConnector(config, KVConnectorRole.SCHEDULER, None)
    initialize_children.assert_not_called()


@pytest.mark.parametrize("name", ["MooncakeConnector", "SfaRemoteD2HConnector", "MultiConnector"])
def test_hisparse_store_rejects_extra_connectors_even_with_both_role(name):
    config = _hisparse_store_multi_config()
    config.kv_transfer_config.kv_connector_extra_config["connectors"].append(
        {"kv_connector": name, "kv_role": "kv_both"}
    )
    with (
        patch.object(MultiConnector, "__init__") as initialize_children,
        pytest.raises(ValueError, match="supports only HiSparseConnector and AscendStoreConnector children"),
    ):
        AscendMultiConnector(config, KVConnectorRole.SCHEDULER, None)
    initialize_children.assert_not_called()


@pytest.mark.parametrize(
    ("role", "configured_nodes", "actual_nodes"),
    [(KVConnectorRole.SCHEDULER, 2, 1), (KVConnectorRole.WORKER, 1, 2)],
    ids=["configured-multi-node", "runtime-multi-node"],
)
def test_hisparse_store_requires_single_node(role, configured_nodes, actual_nodes):
    config = _hisparse_store_multi_config(nnodes=configured_nodes)
    with (
        patch.object(MultiConnector, "__init__") as initialize_children,
        patch("vllm.distributed.parallel_state.get_node_count", return_value=actual_nodes) as count_nodes,
        pytest.raises(ValueError, match="requires single-node colocated Prefill and Decode, got 2 nodes"),
    ):
        AscendMultiConnector(config, role, None)
    initialize_children.assert_not_called()
    assert count_nodes.call_count == int(role == KVConnectorRole.WORKER)


@pytest.mark.parametrize("with_hisparse", [True, False], ids=["single-node-colocated", "ordinary-pd-store"])
def test_hisparse_store_validation_preserves_supported_topologies(with_hisparse):
    config = _hisparse_store_multi_config(with_hisparse=with_hisparse, nnodes=1 if with_hisparse else 2)
    if not with_hisparse:
        transfer = config.kv_transfer_config
        transfer.kv_role = "kv_producer"
        transfer.kv_connector_extra_config["connectors"][0]["kv_role"] = "kv_producer"
    children = [object(), object()] if with_hisparse else []
    with (
        patch.object(MultiConnector, "__init__", lambda self, **_: setattr(self, "_connectors", children)),
        patch("vllm.distributed.parallel_state.get_node_count", return_value=1) as count_nodes,
    ):
        AscendMultiConnector(config, KVConnectorRole.WORKER, None)
    assert count_nodes.call_count == int(with_hisparse)


@pytest.mark.parametrize("order", ["hisparse-first", "store-first", "store-subclass"])
def test_pcp_uses_only_the_exact_hisparse_store_pair(order):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
    from vllm_ascend.hisparse.connector import HiSparseConnector

    class StoreSubclass(AscendStoreConnector):
        pass

    config = _hisparse_store_multi_config()
    source = HiSparseConnector.__new__(HiSparseConnector)
    store_class = StoreSubclass if order == "store-subclass" else AscendStoreConnector
    children = [source, store_class.__new__(store_class)]
    if order == "store-first":
        config.kv_transfer_config.kv_connector_extra_config["connectors"].reverse()
        children.reverse()
    with patch.object(MultiConnector, "__init__", lambda self, **_: setattr(self, "_connectors", children)):
        connector = AscendMultiConnector(config, KVConnectorRole.SCHEDULER, None)
    if order == "store-subclass":
        with pytest.raises(ValueError, match="HiSparse PCP requires the exact"):
            connector.get_hisparse_child()
    else:
        assert connector.get_hisparse_child() is source


def test_load_ready_observer_does_not_advance_child_attention_hooks():
    observer = MagicMock()
    child = SimpleNamespace(wait_for_layer_load_ready=observer, wait_for_layer_load=MagicMock())
    other = SimpleNamespace(wait_for_layer_load=MagicMock())
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [child, other]
    connector.wait_for_layer_load_ready("model.layers.9.self_attn.attn")
    observer.assert_called_once_with("model.layers.9.self_attn.attn")
    child.wait_for_layer_load.assert_not_called()
    other.wait_for_layer_load.assert_not_called()


@pytest.mark.parametrize(
    "kv_role,method,full_prompt",
    [
        ("kv_producer", "dspark", True),
        ("kv_producer", "mtp", False),
        ("kv_producer", None, False),
        ("kv_consumer", "dspark", False),
        ("kv_both", "dspark", False),
    ],
)
@pytest.mark.parametrize("pd_connector", ["SfaRemoteD2HConnector", "MooncakeConnector"])
def test_dspark_full_prompt_policy_is_sfa_producer_only(kv_role, method, full_prompt, pd_connector):
    config = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role=kv_role,
            kv_connector_extra_config={"connectors": [{"kv_connector": pd_connector, "kv_role": kv_role}]},
        ),
        speculative_config=SimpleNamespace(method=method) if method is not None else None,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
    )
    with patch.object(MultiConnector, "__init__", return_value=None):
        connector = AscendMultiConnector.__new__(AscendMultiConnector)
        connector._connectors = []
        AscendMultiConnector.__init__(connector, config, object(), None)
    assert connector._requires_full_dspark_prompt is (full_prompt and pd_connector == "SfaRemoteD2HConnector")


@pytest.mark.parametrize("cached_prefix", [17920, 19042])
def test_dspark_producer_does_not_skip_aux_states_on_repeated_prefix(cached_prefix):
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._requires_full_dspark_prompt = True
    connector._connectors = [SimpleNamespace(has_preempted_request=MagicMock(return_value=False))]
    connector._range_load = False
    connector._requests_to_connector = {}
    request = SimpleNamespace(request_id="repeated-prefix", num_tokens=19043)
    with patch.object(MultiConnector, "get_num_new_matched_tokens", return_value=(cached_prefix, True)) as parent:
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    parent.assert_not_called()
    connector._connectors[0].has_preempted_request.assert_not_called()
    assert connector._requests_to_connector == {}


def _dspark_producer_config():
    return SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "connectors": [{"kv_connector": "SfaRemoteD2HConnector", "kv_role": "kv_producer"}]
            },
        ),
        speculative_config=SimpleNamespace(method="dspark"),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
    )


def test_dspark_complete_prefix_provider_enables_only_its_lookup():
    config = _dspark_producer_config()
    target_only = SimpleNamespace(
        configure_dspark_prefix_cache=MagicMock(return_value=False),
        get_num_new_matched_tokens=MagicMock(return_value=(1024, True)),
        has_preempted_request=MagicMock(return_value=True),
    )
    joint_store = SimpleNamespace(
        configure_dspark_prefix_cache=MagicMock(return_value=True),
        get_num_new_matched_tokens=MagicMock(return_value=(128, False)),
    )
    with patch.object(MultiConnector, "__init__", return_value=None):
        connector = AscendMultiConnector.__new__(AscendMultiConnector)
        connector._connectors = [target_only, joint_store]
        connector._range_load = False
        connector._requests_to_connector = {}
        AscendMultiConnector.__init__(connector, config, object(), None)

    assert connector._requires_full_dspark_prompt is False
    assert connector._dspark_prefix_provider_index == 1
    request = SimpleNamespace(request_id="paired-prefix")
    with patch.object(MultiConnector, "get_num_new_matched_tokens") as parent:
        assert connector.get_num_new_matched_tokens(request, 0) == (128, False)
    joint_store.get_num_new_matched_tokens.assert_called_once_with(request, 0)
    target_only.get_num_new_matched_tokens.assert_not_called()
    target_only.has_preempted_request.assert_not_called()
    parent.assert_not_called()
    assert connector._requests_to_connector == {request.request_id: 1}


@pytest.mark.parametrize("hit", [(0, False), (None, False)])
def test_dspark_missing_joint_prefix_does_not_fall_back_to_target_only_hit(hit):
    target_only = SimpleNamespace(get_num_new_matched_tokens=MagicMock(return_value=(1024, True)))
    joint_store = SimpleNamespace(get_num_new_matched_tokens=MagicMock(return_value=hit))
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._requires_full_dspark_prompt = False
    connector._dspark_prefix_provider_index = 1
    connector._connectors = [target_only, joint_store]
    connector._range_load = False
    connector._requests_to_connector = {}
    request = SimpleNamespace(request_id="incomplete-prefix")
    with patch.object(MultiConnector, "get_num_new_matched_tokens") as parent:
        assert connector.get_num_new_matched_tokens(request, 0) == hit
    target_only.get_num_new_matched_tokens.assert_not_called()
    parent.assert_not_called()
    assert connector._requests_to_connector == {}


def test_nested_dspark_prefix_provider_keeps_exact_metadata_route():
    config = _dspark_producer_config()
    store = SimpleNamespace(
        configure_dspark_prefix_cache=MagicMock(return_value=True),
        get_num_new_matched_tokens=MagicMock(return_value=(128, False)),
    )
    nested = AscendMultiConnector.__new__(AscendMultiConnector)
    nested._connectors = [SimpleNamespace(), store]
    nested._range_load = False
    nested._requests_to_connector = {}
    nested._requires_full_dspark_prompt = True
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [nested, SimpleNamespace()]
    connector._range_load = False
    connector._requests_to_connector = {}
    connector._requires_full_dspark_prompt = True

    assert connector.configure_dspark_prefix_cache(config)
    assert connector._dspark_prefix_provider_index == 0
    assert nested._dspark_prefix_provider_index == 1
    # Configuration is recursive and lookup stays with the matching child;
    # normal MultiConnector metadata nesting need not be flattened.
    connector._requires_full_dspark_prompt = nested._requires_full_dspark_prompt = False
    request = SimpleNamespace(request_id="nested-prefix")
    assert connector.get_num_new_matched_tokens(request, 0) == (128, False)
    assert connector._requests_to_connector == {request.request_id: 0}
    assert nested._requests_to_connector == {request.request_id: 1}


def test_dspark_prefix_provider_must_be_unique():
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [
        SimpleNamespace(configure_dspark_prefix_cache=MagicMock(return_value=True)) for _ in range(2)
    ]
    with pytest.raises(ValueError, match="exactly one"):
        connector.configure_dspark_prefix_cache(_dspark_producer_config())


def test_legacy_prefix_lookup_and_preempted_connector_priority_are_unchanged():
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._requires_full_dspark_prompt = False
    child = SimpleNamespace(has_preempted_request=MagicMock(return_value=False))
    connector._connectors = [child]
    connector._range_load = False
    connector._requests_to_connector = {}
    request = SimpleNamespace(request_id="legacy")
    with patch.object(MultiConnector, "get_num_new_matched_tokens", return_value=(17920, True)) as parent:
        assert connector.get_num_new_matched_tokens(request, 0) == (17920, True)
    parent.assert_called_once_with(request, 0)
    child.has_preempted_request.return_value = True
    child.get_num_new_matched_tokens = MagicMock(return_value=(128, False))
    with patch.object(MultiConnector, "get_num_new_matched_tokens") as parent:
        assert connector.get_num_new_matched_tokens(request, 0) == (128, False)
    parent.assert_not_called()
    assert connector._requests_to_connector == {"legacy": 0}


@pytest.mark.parametrize("num_connectors", [0, 2])
def test_kv_cache_events_without_events(num_connectors):
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [
        SimpleNamespace(get_kv_connector_kv_cache_events=MagicMock(return_value=None)) for _ in range(num_connectors)
    ]

    assert connector.get_kv_connector_kv_cache_events() is None
    for child in connector._connectors:
        child.get_kv_connector_kv_cache_events.assert_called_once_with()


@pytest.mark.parametrize("num_event_sources", [1, 3])
def test_kv_cache_events_combines_child_events_and_workers(num_event_sources):
    event_batches = [MagicMock() for _ in range(num_event_sources)]
    for index, batch in enumerate(event_batches):
        batch.get_all_events.return_value = [object()]
        batch.get_number_of_workers.return_value = index + 1
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [
        SimpleNamespace(get_kv_connector_kv_cache_events=MagicMock(return_value=batch))
        for batch in [None, *event_batches, None]
    ]

    combined = connector.get_kv_connector_kv_cache_events()

    assert combined is event_batches[0]
    assert combined.add_events.call_args_list == [
        call(batch.get_all_events.return_value) for batch in event_batches[1:]
    ]
    assert combined.increment_workers.call_args_list == [
        call(batch.get_number_of_workers.return_value) for batch in event_batches[1:]
    ]
    for child in connector._connectors:
        child.get_kv_connector_kv_cache_events.assert_called_once_with()


class _FakeBlocks:
    def __init__(self) -> None:
        self.empty = object()
        self.new_empty_calls = 0

    def new_empty(self):
        self.new_empty_calls += 1
        return self.empty


def _make_connector(*, requires_full_blocks: bool = False):
    return SimpleNamespace(
        requires_full_blocks_on_update_after_alloc=requires_full_blocks,
        update_state_after_alloc=MagicMock(),
    )


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Range loading was introduced by vLLM #54240")
def test_range_load_retains_exclusive_provider_and_async_completion():
    chosen, sibling = _make_connector(), _make_connector()
    chosen.get_num_new_matched_tokens = MagicMock(return_value=(32, True))
    chosen.get_loaded_kv_cache_group_ids_for_prefix = MagicMock(return_value=(0,))
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._range_load = True
    connector._load_plans = {}
    connector._async_load_connectors_to_send = {}
    connector._connectors = [sibling, chosen]
    connector._dspark_prefix_provider_index = 1
    request = SimpleNamespace(request_id="range")
    blocks = _FakeBlocks()
    assert connector.get_num_new_matched_tokens(request, 16) == (32, True)
    assert connector.get_loaded_kv_cache_group_ids_for_prefix(request, 48) == (0,)
    connector.update_state_after_alloc(request, blocks, 32)
    chosen.update_state_after_alloc.assert_called_once_with(request, blocks, 32)
    sibling.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    assert connector._async_load_connectors_to_send == {"range": (1,)}


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Range loading was introduced by vLLM #54240")
def test_range_load_observer_sees_adopted_prefix_without_joining_async_loads():
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVLoadRange
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import ConnectorLoad, RequestLoadPlan
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    first, second = _make_connector(), _make_connector()
    for provider in (first, second):
        provider.update_state_after_alloc_for_range = MagicMock()
        provider.get_loaded_kv_cache_group_ids = MagicMock(return_value=(0,))
    observer = _make_connector(requires_full_blocks=True)
    unrelated = _make_connector()
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._range_load = True
    connector._connectors = [first, second, observer, unrelated]
    connector._async_load_connectors_to_send = {}
    connector._kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(manager_cls=FullAttentionManager)])
    connector._load_plans = {
        "range": RequestLoadPlan(
            assignments=(ConnectorLoad(0, KVLoadRange(16, 32), True), ConnectorLoad(1, KVLoadRange(32, 64), True)),
            is_async=True,
            fallback_index=1,
            load_modes=(True, True, False, False),
        )
    }
    request = SimpleNamespace(request_id="range")
    blocks = _FakeBlocks()
    # Only 32 of the 48 matched external tokens were adopted.
    connector.update_state_after_alloc(request, blocks, 32)
    first.update_state_after_alloc_for_range.assert_called_once_with(request, blocks, KVLoadRange(16, 32))
    second.update_state_after_alloc_for_range.assert_called_once_with(request, blocks, KVLoadRange(32, 48))
    first.update_state_after_alloc.assert_not_called()
    second.update_state_after_alloc.assert_not_called()
    observer.update_state_after_alloc.assert_called_once_with(request, blocks, 32)
    unrelated.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    assert connector._async_load_connectors_to_send == {"range": (0, 1)}


def test_update_state_after_alloc_forwards_full_blocks_to_observer():
    chosen = _make_connector()
    full_blocks_observer = _make_connector(requires_full_blocks=True)
    unrelated = _make_connector()
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [chosen, full_blocks_observer, unrelated]
    connector._range_load = False
    connector._requests_to_connector = {"req-0": 0}
    request = SimpleNamespace(request_id="req-0")
    blocks = _FakeBlocks()

    connector.update_state_after_alloc(request, blocks, num_external_tokens=16)

    chosen.update_state_after_alloc.assert_called_once_with(request, blocks, 16)
    full_blocks_observer.update_state_after_alloc.assert_called_once_with(
        request,
        blocks,
        16,
    )
    # Upstream forwards the request's real blocks to every child connector and
    # only the external token count differs (vllm-project/vllm#46865).
    unrelated.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    assert blocks.new_empty_calls == 0


def test_update_state_after_alloc_forwards_observer_without_chosen_connector():
    full_blocks_observer = _make_connector(requires_full_blocks=True)
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [full_blocks_observer]
    connector._range_load = False
    connector._requests_to_connector = {}
    connector._requires_full_dspark_prompt = True
    request = SimpleNamespace(request_id="req-0")
    blocks = _FakeBlocks()

    connector.update_state_after_alloc(request, blocks, num_external_tokens=0)

    full_blocks_observer.update_state_after_alloc.assert_called_once_with(
        request,
        blocks,
        0,
    )
    assert blocks.new_empty_calls == 0


def test_layerwise_store_does_not_receive_sibling_hit_length():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import BaseKVPoolScheduler

    request = SimpleNamespace(request_id="req-0")
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([7, 8],)
    load_spec = SimpleNamespace(vllm_cached_tokens=0, kvpool_cached_tokens=16, can_load=False)
    scheduler = SimpleNamespace(
        kv_cache_group_ids=[0],
        _unfinished_requests={},
        _newly_allocated_req_ids=set(),
        load_specs={request.request_id: load_spec},
    )
    update = BaseKVPoolScheduler.update_state_after_alloc
    scheduler.update_state_after_alloc = MagicMock(wraps=lambda *args: update(scheduler, *args))
    store = AscendStoreConnector.__new__(AscendStoreConnector)
    store.use_layerwise = True
    store.connector_scheduler = scheduler
    chosen = _make_connector()
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [chosen, store]
    connector._range_load = False
    connector._requests_to_connector = {request.request_id: 0}

    connector.update_state_after_alloc(request, blocks, num_external_tokens=32)

    chosen.update_state_after_alloc.assert_called_once_with(request, blocks, 32)
    scheduler.update_state_after_alloc.assert_called_once_with(request, blocks, 0)
    assert scheduler.load_specs[request.request_id] is load_spec
    assert not load_spec.can_load


def test_update_state_after_alloc_tracks_offloading_blocks_when_sibling_chosen():
    """A sibling connector's allocation must reach the offloading scheduler.

    The upstream offloading scheduler records the allocated block IDs before
    its ``num_external_tokens == 0`` early return, so the re-allocation flush
    can drop the store jobs that still reference those blocks
    (vllm-project/vllm#47046). It can only see them when the fan-out hands
    over the request's real blocks.

    The regression wires the real upstream ``OffloadingConnectorScheduler``
    as the non-chosen child, which is what ``AscendOffloadingConnector``
    delegates to, so it fails on the pre-fix fan-out (``set()``) and passes
    after it (``{7, 8, 12}``).
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    offloading_scheduler = OffloadingConnectorScheduler.__new__(OffloadingConnectorScheduler)
    recorded_block_ids: set[int] = set()
    # vLLM #68860 renamed the write set on the verified vLLM main pin.
    if vllm_version_is("0.35.0"):
        offloading_scheduler._current_batch_allocated_block_ids = recorded_block_ids
    else:
        offloading_scheduler._current_batch_write_candidate_block_ids = recorded_block_ids
    sibling = SimpleNamespace(update_state_after_alloc=offloading_scheduler.update_state_after_alloc)

    chosen = _make_connector()
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [chosen, sibling]
    connector._range_load = False
    connector._requests_to_connector = {"req-0": 0}
    request = SimpleNamespace(request_id="req-0")
    if vllm_version_is("0.35.0"):
        status = SimpleNamespace(num_locally_computed_tokens=0, req_context=object())
    else:
        from vllm.v1.kv_offload.base import ReqContext

        status = SimpleNamespace(
            num_locally_computed_tokens=0,
            load_sources={},
            make_req_context=lambda: ReqContext(req_id=request.request_id),
        )
    offloading_scheduler._req_status = {request.request_id: status}
    offloading_scheduler._groups_sharing_offload_pool = frozenset({0, 1})
    offloading_scheduler._group_configs_by_id = {
        group_id: SimpleNamespace(
            manager_cls=FullAttentionManager, sliding_window_size_in_chunks=None, tokens_per_block=16
        )
        for group_id in offloading_scheduler._groups_sharing_offload_pool
    }
    offloading_scheduler.manager = SimpleNamespace(lock=nullcontext(), commit_hits=MagicMock())
    blocks = KVCacheBlocks(
        blocks=(
            [KVCacheBlock(block_id=0), KVCacheBlock(block_id=7), KVCacheBlock(block_id=8)],
            [KVCacheBlock(block_id=12)],
        )
    )

    connector.update_state_after_alloc(request, blocks, num_external_tokens=16)

    chosen.update_state_after_alloc.assert_called_once_with(request, blocks, 16)
    # The null block (block_id == 0) is filtered out by the upstream scheduler.
    assert recorded_block_ids == {7, 8, 12}


@pytest.mark.parametrize("role", [KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER])
def test_multi_connector_disables_push_delay_free(role):
    config = _hisparse_store_multi_config(with_hisparse=False)
    config.kv_transfer_config.kv_connector_extra_config["connectors"].append({"kv_connector": "MooncakePushConnector"})
    scheduler = MooncakePushConnectorScheduler.__new__(MooncakePushConnectorScheduler)
    worker = MooncakePushConnectorWorker.__new__(MooncakePushConnectorWorker)
    push = SimpleNamespace(connector_scheduler=scheduler, connector_worker=worker)
    children = [SimpleNamespace(), push]
    assert scheduler.delay_free and worker.delay_free
    with patch.object(MultiConnector, "__init__", lambda self, **_: setattr(self, "_connectors", children)):
        AscendMultiConnector(config, role, None)
    assert not (scheduler if role == KVConnectorRole.SCHEDULER else worker).delay_free


@pytest.mark.parametrize(("has_layout", "has_fence"), [(True, False), (True, True), (False, False)])
def test_mooncake_shared_buffers_require_a_push_fence(has_layout, has_fence):
    config = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "AscendStoreConnector",
                        "kv_role": "kv_producer",
                        "kv_connector_extra_config": {"use_layerwise": True},
                    },
                    {"kv_connector": "MooncakePushConnector", "kv_role": "kv_producer"},
                ]
            },
        ),
        speculative_config=None,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
    )
    layout = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"_layerwise_reuse_layout": object()})
    )
    store = SimpleNamespace(set_external_slot_release_waiter=MagicMock(return_value=True))
    push = SimpleNamespace(
        is_producer=True,
        connector_worker=object(),
        supports_layerwise_buffer_reuse=has_fence,
        wait_for_layer_reuse=MagicMock(),
    )
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [store, push]
    with patch.object(MultiConnector, "__init__", return_value=None):
        if has_layout and not has_fence:
            with pytest.raises(ValueError, match="slot-release fence for every PD connector"):
                connector.__init__(config, KVConnectorRole.WORKER, layout)
        else:
            connector.__init__(config, KVConnectorRole.WORKER, layout if has_layout else None)
    assert store.set_external_slot_release_waiter.called is has_fence


def test_layerwise_reuse_completion_is_wired_and_provider_hooks_run_first():
    call_order = []
    provider = SimpleNamespace(
        is_producer=True,
        connector_worker=object(),
        supports_layerwise_buffer_reuse=True,
        wait_for_layer_reuse=MagicMock(),
        wait_for_layer_load=MagicMock(side_effect=lambda *_: call_order.append("pd-load")),
        save_kv_layer=MagicMock(side_effect=lambda *_args, **_kwargs: call_order.append("pd-save")),
        on_kv_cache_written=MagicMock(side_effect=lambda *_: call_order.append("pd-written")),
    )
    store = SimpleNamespace(
        set_external_slot_release_waiter=MagicMock(return_value=True),
        wait_for_layer_load=MagicMock(side_effect=lambda *_: call_order.append("store-load")),
        save_kv_layer=MagicMock(side_effect=lambda *_args, **_kwargs: call_order.append("store-save")),
        on_kv_cache_written=MagicMock(side_effect=lambda *_: call_order.append("store-written")),
    )
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    # Put the store first to verify the dependency does not rely on config order.
    connector._connectors = [store, provider]

    connector._configure_layerwise_reuse_completion()

    waiter = store.set_external_slot_release_waiter.call_args.args[0]
    waiter(7)
    provider.wait_for_layer_reuse.assert_called_once_with(7)

    connector.wait_for_layer_load("model.layers.7.self_attn")
    connector.save_kv_layer("model.layers.7.self_attn", object(), object())
    connector.on_kv_cache_written("model.layers.7.self_attn")
    assert call_order == [
        "store-load",
        "pd-save",
        "store-save",
        "pd-written",
        "store-written",
    ]
    provider.wait_for_layer_load.assert_not_called()


def test_layerwise_reuse_without_sink_keeps_provider_layer_entry_wait():
    call_order = []
    provider = SimpleNamespace(
        is_producer=True,
        connector_worker=object(),
        supports_layerwise_buffer_reuse=True,
        wait_for_layer_reuse=MagicMock(),
        wait_for_layer_load=MagicMock(side_effect=lambda *_: call_order.append("provider")),
    )
    sibling = SimpleNamespace(
        wait_for_layer_load=MagicMock(side_effect=lambda *_: call_order.append("sibling")),
    )
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [sibling, provider]

    connector._configure_layerwise_reuse_completion()
    connector.wait_for_layer_load("model.layers.7.self_attn")

    assert call_order == ["provider", "sibling"]


def test_v2_mamba_state_copy_runs_after_all_connector_loads():
    call_order = []
    first = SimpleNamespace(wait_for_layer_load=MagicMock(side_effect=lambda *_: call_order.append("first-load")))
    second = SimpleNamespace(wait_for_layer_load=MagicMock(side_effect=lambda *_: call_order.append("second-load")))
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [first, second]
    connector._layerwise_slot_release_providers = []
    connector._non_slot_release_connectors = [first, second]
    connector._external_slot_release_sink_configured = False
    connector._mamba_state = SimpleNamespace(
        do_mamba_copy_for_layer=MagicMock(side_effect=lambda layer: call_order.append("copy:" + layer))
    )

    connector.wait_for_layer_load("model.layers.7.linear_attn")

    assert call_order == ["first-load", "second-load", "copy:model.layers.7.linear_attn"]


def test_mamba_state_copy_rejects_non_model_state():
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector.requires_mamba_state_copy_after_layer_load = True

    with pytest.raises(TypeError, match="expects a mamba hybrid model state"):
        connector.prepare_mamba_state_copy(object())


def test_mamba_state_copy_skipped_without_deferral():
    first = SimpleNamespace(wait_for_layer_load=MagicMock())
    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._connectors = [first]
    connector._layerwise_slot_release_providers = []
    connector._non_slot_release_connectors = [first]
    connector._external_slot_release_sink_configured = False
    connector._mamba_state = None

    connector.wait_for_layer_load("model.layers.7.linear_attn")

    first.wait_for_layer_load.assert_called_once_with("model.layers.7.linear_attn")


def _decode_capacity_config():
    config = _hisparse_store_multi_config()
    transfer = config.kv_transfer_config
    transfer.kv_role = "kv_consumer"
    transfer.kv_connector_extra_config["connectors"] = [
        {
            "kv_connector": "HiSparseConnector",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": {"host_pool_gib": 1},
        },
        {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": {"transfer_backend": "memfabric"},
        },
        {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": {"backend": "memcache", "enable_lookup": False, "save_decode_cache": False},
        },
    ]
    config.cache_config = SimpleNamespace(enable_prefix_caching=False)
    config.attention_config = SimpleNamespace(hisparse_config=SimpleNamespace(eager_host_mirror=True))
    config.additional_config = {}
    return config


@pytest.mark.parametrize(
    ("index", "setting", "value"),
    [
        (1, "transfer_backend", None),
        (1, "transfer_backend", "mooncake"),
        (2, "backend", "mooncake_memfabric"),
        (2, "backend", "yuanrong"),
        (2, "enable_lookup", True),
        (2, "save_decode_cache", True),
        (2, "use_layerwise", True),
        (2, "enable_lookup", "false"),
        (2, "store_tp_size", 1),
        (2, "consumer_is_to_put", False),
        (2, "consumer_is_to_load", False),
        (2, "store_tp_size", None),
    ],
)
def test_decode_capacity_rejects_active_or_incompatible_children(index, setting, value):
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    config = _decode_capacity_config()
    children = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    children[index]["kv_connector_extra_config"][setting] = value
    with (
        patch.object(KVConnectorFactory, "get_connector_class") as factory,
        pytest.raises(ValueError, match="HiSparse Decode"),
    ):
        AscendMultiConnector(config, KVConnectorRole.SCHEDULER, None)
    factory.return_value.assert_not_called()


@pytest.mark.parametrize("name", ["OtherPDConnector", "HiSparseConnector", "AscendStoreConnector"])
def test_decode_capacity_rejects_unsupported_transport_before_creating_children(name):
    config = _decode_capacity_config()
    transfer = config.kv_transfer_config
    transfer.kv_connector_extra_config["connectors"][1]["kv_connector"] = name
    with patch.object(MultiConnector, "__init__") as init, pytest.raises(ValueError, match="supported PD transport"):
        AscendMultiConnector(config, KVConnectorRole.SCHEDULER, None)
    init.assert_not_called()


@pytest.mark.parametrize("store_position", [0, 1, 2])
def test_decode_capacity_rejects_pd_before_hisparse(store_position):
    config = _decode_capacity_config()
    children = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    children[0], children[1] = children[1], children[0]
    children.insert(store_position, children.pop())
    with patch.object(MultiConnector, "__init__") as init, pytest.raises(ValueError, match="must precede"):
        AscendMultiConnector(config, KVConnectorRole.WORKER, None)
    init.assert_not_called()


@pytest.mark.parametrize("index", [0, 1, 2], ids=["hisparse", "pd", "store"])
def test_decode_capacity_rejects_producer_capability(index):
    config = _decode_capacity_config()
    transfer = config.kv_transfer_config
    transfer.kv_connector_extra_config["connectors"][index]["kv_role"] = "kv_both"
    assert transfer.is_kv_consumer and transfer.is_kv_producer
    with patch.object(MultiConnector, "__init__") as init, pytest.raises(ValueError, match="consumer-only"):
        AscendMultiConnector(config, KVConnectorRole.WORKER, None)
    init.assert_not_called()


@pytest.mark.parametrize("invalid", ["duplicate", "custom"])
def test_decode_capacity_rejects_invalid_topology_before_creating_children(invalid):
    config = _decode_capacity_config()
    children = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    if invalid == "duplicate":
        children.append(children[-1])
    else:
        children[2]["kv_connector_module_path"] = "custom"
    with patch.object(MultiConnector, "__init__") as init, pytest.raises(ValueError, match="HiSparse Decode"):
        AscendMultiConnector(config, KVConnectorRole.WORKER, None)
    init.assert_not_called()


def test_decode_capacity_rejects_local_prefix_caching_before_creating_children():
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    config = _decode_capacity_config()
    config.cache_config.enable_prefix_caching = True
    with (
        patch.object(KVConnectorFactory, "get_connector_class") as factory,
        pytest.raises(ValueError, match="--no-enable-prefix-caching"),
    ):
        AscendMultiConnector(config, KVConnectorRole.SCHEDULER, None)
    factory.return_value.assert_not_called()


def _decode_capacity_children(config):
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeConnectorV2
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
    from vllm_ascend.hisparse.connector import HiSparseConnector

    with patch.object(
        KVConnectorFactory,
        "get_connector_class",
        side_effect=[HiSparseConnector, MooncakeConnectorV2, AscendStoreConnector],
    ):
        return AscendMultiConnector._get_connector_classes_and_configs(config)


@pytest.mark.parametrize(
    ("layerwise", "backend"),
    [(False, "memcache"), (False, None), (True, "memcache"), (True, "mooncake")],
    ids=["pull-memcache", "pull-default-mooncake", "push-memcache", "push-mooncake"],
)
def test_decode_capacity_uses_native_pd_without_store_views(layerwise, backend):
    from vllm_ascend.core.kv_cache_config_builder import _apply_hisparse_ascendstore_admission
    from vllm_ascend.distributed.kv_transfer.kv_p2p import hisparse_pd
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import is_hisparse_ascendstore_enabled
    from vllm_ascend.hisparse.connector import HiSparseConnector

    config = _decode_capacity_config()
    entries = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    entries[0]["kv_connector_extra_config"]["transfer_backend"] = "acl"
    if layerwise:
        entries[1]["kv_connector_extra_config"]["use_layerwise"] = True
    store = entries[2]["kv_connector_extra_config"]
    if backend is None:
        store.clear()
    else:
        store["backend"] = backend
        store["load_async"] = True
    groups = [object()]
    assert _apply_hisparse_ascendstore_admission(config, groups) is groups
    assert not is_hisparse_ascendstore_enabled(config, SimpleNamespace(hisparse_host_num_blocks=8))
    children = _decode_capacity_children(config)
    expected = hisparse_pd._HiSparseMooncakePushConnector if layerwise else hisparse_pd._HiSparseMooncakePullConnector
    assert [cls for cls, _ in children] == [HiSparseConnector, expected, AscendStoreConnector]
    assert config.kv_transfer_config.kv_connector == "MultiConnector"
    assert children[-1][1].kv_transfer_config.kv_connector == "AscendStoreConnector"


def test_decode_capacity_forwards_local_decode_benchmark():
    config = _decode_capacity_config()
    entries = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    entries[1]["kv_connector_extra_config"]["local_decode_benchmark"] = True
    pd_cls, pd_config = _decode_capacity_children(config)[1]
    with patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector.MooncakePullConnectorScheduler"):
        mooncake = pd_cls(pd_config, KVConnectorRole.SCHEDULER, SimpleNamespace(kv_cache_groups=[object()]))
        req = SimpleNamespace(request_id="req", num_prompt_tokens=32, kv_transfer_params=None)
        mooncake.on_new_request(req)
        assert req.kv_transfer_params["do_virtual"] is True
        mooncake.shutdown()


@pytest.mark.parametrize("backend", ["memcache", "mooncake"])
@pytest.mark.parametrize("load_async", [False, True])
def test_decode_capacity_store_skips_request_kv(backend, load_async, monkeypatch):
    import torch
    from vllm.config.attention import HiSparseConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheGroupRole

    from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request, create_vllm_config
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import backend_map

    store = _decode_capacity_config().kv_transfer_config.kv_connector_extra_config["connectors"][-1]
    store["kv_connector_extra_config"].update(backend=backend, load_async=load_async)
    config = create_vllm_config()
    config.kv_transfer_config = KVTransferConfig(**store)
    config.attention_config.hisparse_config = HiSparseConfig(eager_host_mirror=False)
    config.cache_config.enable_prefix_caching = False
    # Use a nonzero TP rank to avoid opening the rank-zero lookup socket.
    config.parallel_config.tensor_parallel_size = 2
    config.parallel_config.rank = 1
    source = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    indexer = AscendSFAIndexerCacheSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    groups = [
        KVCacheGroup.from_layers({"layers.0.attn": FullAttentionManager.layer_config(source)}, host_resident=True),
        KVCacheGroup.from_layers(
            {"layers.0.indexer": FullAttentionManager.layer_config(indexer)}, role=KVCacheGroupRole.HISPARSE_INDEXER
        ),
    ]
    cache = KVCacheConfig(4, [], groups, hash_block_size=128, hisparse_host_num_blocks=8)
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    target = backend_map[backend]
    backend_cls = MagicMock()
    monkeypatch.setitem(sys.modules, target["path"], SimpleNamespace(**{target["name"]: backend_cls}))
    with (
        ExitStack() as cleanup,
        patch.object(pool_worker, "get_tensor_model_parallel_rank", return_value=1),
        patch.object(pool_worker, "get_tensor_model_parallel_world_size", return_value=2),
        patch.object(pool_worker, "get_pcp_group", return_value=group),
        patch.object(pool_worker, "get_dcp_group", return_value=group),
    ):
        scheduler = AscendStoreConnector(config, KVConnectorRole.SCHEDULER, cache)
        cleanup.callback(scheduler.shutdown)
        assert not scheduler.can_put
        assert scheduler.backend_name == backend
        assert not scheduler.has_pending_bulk_save()
        assert not scheduler.requires_mamba_state_copy_after_load
        worker = AscendStoreConnector(config, KVConnectorRole.WORKER, cache)
        cleanup.callback(worker.shutdown)

        worker.register_kv_caches({"layers.0.attn": torch.empty(1), "layers.0.indexer": torch.empty(1)})
        assert worker.connector_worker.load_async is load_async
        assert worker.connector_worker._transfer_layout is None
        request = create_request(1, num_tokens=128, block_size=128, do_remote_prefill=True)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([], [])), 0)
        output = SchedulerOutput.make_empty()
        output.preempted_req_ids = set()
        output.scheduled_new_reqs = [NewRequestData.from_request(request, ([1], [1]), list(request.all_token_ids))]
        output.num_scheduled_tokens = {request.request_id: 128}
        output.total_num_scheduled_tokens = 128
        metadata = scheduler.build_connector_meta(output)
        assert not metadata.requests
        worker.bind_connector_metadata(metadata)
        worker.start_load_kv(SimpleNamespace())
        worker.wait_for_save()
        assert worker.get_finished({request.request_id}) == (set(), set())
        # The Store still initializes its capacity, but never registers or transfers request KV.
        assert backend_cls.return_value.method_calls == [call.ensure_initialized()]


@pytest.mark.parametrize("fail_init", [False, True], ids=["shutdown", "rollback"])
@pytest.mark.parametrize(
    ("store_position", "layerwise"),
    [(2, False), (2, True), (1, True), (0, False)],
    ids=["last-pull", "last-push", "middle-push", "first-pull"],
)
def test_decode_capacity_unwinds_pd_before_hisparse(store_position, layerwise, fail_init):
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    from vllm_ascend.distributed.kv_transfer.kv_p2p import hisparse_pd
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeBaseConnector, MooncakeConnectorV2
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector

    config = _decode_capacity_config()
    config.attention_config.hisparse_config.eager_host_mirror = False
    config.model_config = None
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=1)
    entries = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    entries[1]["kv_connector_extra_config"]["use_layerwise"] = layerwise
    entries.insert(store_position, entries.pop())
    cache = SimpleNamespace(
        hisparse_host_num_blocks=8,
        kv_cache_groups=[
            SimpleNamespace(enable_kv_transfer=True, host_resident=True),
            SimpleNamespace(enable_kv_transfer=True, role="hisparse_indexer"),
        ],
    )
    source = MagicMock()
    store = MagicMock(return_value=MagicMock(spec=AscendStoreConnector))
    factories = [source, MooncakeConnectorV2]
    factories.insert(store_position, store)
    calls = []
    source.return_value.shutdown.side_effect = lambda: calls.append("hisparse")
    store.return_value.shutdown.side_effect = lambda: calls.append("store")
    expected_worker = "_HiSparsePushWorker" if layerwise else "_HiSparsePDWorker"
    with (
        patch.object(KVConnectorFactory, "get_connector_class", side_effect=factories),
        patch.object(MultiConnector, "all_children_support_hma", return_value=True),
        patch.object(hisparse_pd, expected_worker, autospec=True) as worker,
        patch.object(AscendMultiConnector, "_configure_draft_host_mirror_save_hook") as configure_hook,
        patch.object(MooncakeBaseConnector, "shutdown", side_effect=lambda: calls.append("pd")),
    ):
        if fail_init:
            # Fail the last constructor after both earlier children are live.
            failing = store if store_position == 2 else worker
            failing.side_effect = RuntimeError("init failed")
            with pytest.raises(RuntimeError, match="init failed"):
                AscendMultiConnector(config, KVConnectorRole.WORKER, cache)
            assert calls == (["pd", "hisparse"] if store_position == 2 else ["store", "hisparse"])
        else:
            connector = AscendMultiConnector(config, KVConnectorRole.WORKER, cache)
            configure_hook.assert_not_called()
            connector.shutdown()
            connector.shutdown()
            assert calls == ["store", "pd", "hisparse"]
        worker.assert_called_once()
        if layerwise and (not fail_init or store_position == 2):
            worker.return_value.shutdown.assert_called_once_with()


@pytest.mark.parametrize(
    ("failures", "first", "retry"),
    [
        (("pd",), ["store", "pd"], ["pd", "hisparse"]),
        (("store",), ["store", "pd", "hisparse"], ["store"]),
        (("store", "pd"), ["store", "pd"], ["store", "pd", "hisparse"]),
        (("store", "hisparse"), ["store", "pd", "hisparse"], ["store", "hisparse"]),
    ],
)
def test_decode_capacity_retries_shutdown_without_freeing_live_host_memory(failures, first, retry):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector

    calls = []
    pending = set(failures)

    def close(name):
        calls.append(name)
        if name in pending:
            pending.remove(name)
            raise RuntimeError(name)

    connector = AscendMultiConnector.__new__(AscendMultiConnector)
    connector._decode_capacity = True
    connector._connectors = []
    for name in ("hisparse", "store", "pd"):
        child = MagicMock(spec=AscendStoreConnector) if name == "store" else MagicMock()
        child.shutdown.side_effect = lambda name=name: close(name)
        connector._connectors.append(child)
    with pytest.raises(RuntimeError, match=failures[-1]) as error:
        connector.shutdown()
    if len(failures) == 2:
        assert str(error.value.__context__) == "store"
    assert calls == first
    calls.clear()
    connector.shutdown()
    connector.shutdown()
    assert calls == retry


def test_decode_capacity_preserves_native_resident_admission():
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from tests.ut.core.test_kv_cache_config_builder import builder_inputs, make_hisparse_runtime, sparse_attention_specs
    from vllm_ascend.core.kv_cache_compat import register_all_kvcache_specs
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    register_all_kvcache_specs(None)
    runtime = make_hisparse_runtime(layout=KVCacheLayout.BLHNC)
    runtime.kv_transfer_config = _decode_capacity_config().kv_transfer_config
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, builder_inputs(sparse_attention_specs()))
    assert not any(
        getattr(spec, "requires_aligned_device_slab", False)
        for group in groups
        for spec in group.kv_cache_specs.values()
    )
    runtime.kv_transfer_config.kv_connector_extra_config["connectors"].pop()
    control = builder.get_kv_cache_groups(runtime, builder_inputs(sparse_attention_specs()))
    assert [group.manager_cls for group in groups] == [group.manager_cls for group in control]
