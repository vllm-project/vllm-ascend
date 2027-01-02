# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from prometheus_client import Counter, Gauge, Histogram
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole, KVConnectorTransferResults

from vllm_ascend.distributed.kv_transfer import register_connector
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p import hisparse_pd
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import connector as connector_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import (
    MooncakeBaseConnector,
    MooncakeConnector,
    MooncakeConnectorV2,
    MooncakePullConnector,
    MooncakePushConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import MooncakeConnectorMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import MooncakeKVConnectorStats
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector import MooncakeSFACompatibleConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.worker import MooncakeSFAConnectorWorker


def make_facade() -> MooncakeBaseConnector:
    connector = MooncakeBaseConnector.__new__(MooncakeBaseConnector)
    connector.connector_scheduler = MagicMock()
    connector.connector_worker = MagicMock()
    connector._connector_metadata = MooncakeConnectorMetadata()
    return connector


def test_mooncake_connector_aliases_pull_connector() -> None:
    assert MooncakeConnector is MooncakePullConnector


@pytest.mark.parametrize("connector_cls", [MooncakeBaseConnector, MooncakePullConnector, MooncakePushConnector])
def test_non_pull_facade_skips_sparse_preparation_hook(connector_cls) -> None:
    connector = connector_cls.__new__(connector_cls)
    connector.connector_worker = connector_module.MooncakePushConnectorWorker.__new__(
        connector_module.MooncakePushConnectorWorker
    )
    # ModelRunner V2 invokes this optional hook before every connector step.
    prepare = getattr(connector, "prepare_sparse_kv_offload", None)
    if prepare is not None:
        prepare(MooncakeConnectorMetadata())
    assert prepare is None


def test_loaded_group_ids_hook_is_version_gated() -> None:
    assert "get_loaded_kv_cache_group_ids" in MooncakeBaseConnector.__dict__


def test_loaded_group_ids_returns_transfer_groups() -> None:
    # A P/D transfer restores the request's own blocks, so the scheduler must
    # skip zeroing (and SWA replay) for every transfer group, not only the
    # prefix-cacheable ones.
    connector = make_facade()
    connector._kv_cache_config = SimpleNamespace(transfer_group_ids=(0, 2))  # type: ignore[attr-defined]
    request = SimpleNamespace(kv_transfer_params={"do_remote_prefill": True})
    assert connector.get_loaded_kv_cache_group_ids(request) == (0, 2)
    request.kv_transfer_params["do_virtual"] = True
    assert connector.get_loaded_kv_cache_group_ids(request) == ()
    request.kv_transfer_params["do_virtual"] = False
    assert connector.get_loaded_kv_cache_group_ids(request) == (0, 2)


def test_required_layout_is_hnd_for_regular_attention_and_none_for_mla() -> None:
    config = SimpleNamespace(model_config=SimpleNamespace(use_mla=False), kv_transfer_config=None)
    assert MooncakeBaseConnector.get_required_kvcache_layout(config) == "HND"  # type: ignore[arg-type]

    config.model_config.use_mla = True
    assert MooncakeBaseConnector.get_required_kvcache_layout(config) is None  # type: ignore[arg-type]

    config.model_config = None
    assert MooncakeBaseConnector.get_required_kvcache_layout(config) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "local_tp,prefill_tp,decode_tp,expected",
    [
        (1, 1, 1, None),
        (1, 1, 2, "HND"),
        (1, 2, 1, "HND"),
        (2, 2, 2, "HND"),
        (1, None, None, "HND"),
    ],
)
def test_required_layout_keeps_backend_default_only_for_declared_tp1_peers(local_tp, prefill_tp, decode_tp, expected):
    config = SimpleNamespace(
        model_config=SimpleNamespace(use_mla=False),
        parallel_config=SimpleNamespace(tensor_parallel_size=local_tp),
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "prefill": {"tp_size": prefill_tp},
                "decode": {"tp_size": decode_tp},
            }
        ),
    )
    assert MooncakeBaseConnector.get_required_kvcache_layout(config) == expected


def test_facade_delegates_scheduler_methods() -> None:
    connector = make_facade()
    scheduler = connector.connector_scheduler
    request = MagicMock()
    blocks = MagicMock()
    output = MagicMock()
    scheduler.get_num_new_matched_tokens.return_value = (8, True)
    scheduler.request_finished.return_value = (True, {"remote": True})

    assert connector.get_num_new_matched_tokens(request, 4) == (8, True)
    connector.update_state_after_alloc(request, blocks, 8)
    connector.update_connector_output(output)
    assert connector.request_finished(request, [1, 2]) == (True, {"remote": True})

    scheduler.update_state_after_alloc.assert_called_once_with(request, blocks, 8)
    scheduler.request_finished.assert_called_once_with(request, ([1, 2],))


def test_facade_delegates_worker_methods_and_metadata() -> None:
    connector = make_facade()
    worker = connector.connector_worker
    worker.get_finished.return_value = ({"sent"}, {"received"})
    results = KVConnectorTransferResults(
        finished_sending={"sent"}, finished_recving={"received", "failed"}, failed_recving={"failed"}
    )
    worker.get_transfer_results.return_value = results
    worker.get_block_ids_with_load_errors.return_value = {10}
    worker.xfer_handshake_metadata = MagicMock()
    connector._connector_metadata.requests["request"] = MagicMock()

    connector.register_kv_caches({})
    connector.start_load_kv(MagicMock())

    assert connector.get_finished(set()) == ({"sent"}, {"received"})
    assert connector.get_transfer_results(set()) is results
    worker.get_transfer_results.assert_called_once_with()
    assert connector.get_block_ids_with_load_errors() == {10}
    assert connector.get_handshake_metadata() is worker.get_handshake_metadata.return_value
    worker.get_handshake_metadata.assert_called_once_with()
    worker.start_load_kv.assert_called_once_with(connector._connector_metadata)


@pytest.mark.parametrize(
    "connector_cls, prefix", [(MooncakePullConnector, "MooncakePull"), (MooncakePushConnector, "MooncakePush")]
)
@pytest.mark.parametrize("extra", [{}, {"transfer_backend": "memfabric"}])
def test_connector_selects_implementation_by_role(connector_cls, prefix, extra) -> None:
    config = MagicMock()
    config.kv_transfer_config.engine_id = "engine"
    config.kv_transfer_config.kv_role = "kv_producer"
    config.kv_transfer_config.kv_connector = connector_cls.__name__
    config.kv_transfer_config.kv_connector_extra_config = extra
    kv_cache_config = MagicMock()

    def initialize_base(self, *_args, **_kwargs) -> None:
        self.engine_id = "engine"
        self.connector_scheduler = None
        self.connector_worker = None

    with (
        patch.object(MooncakeBaseConnector, "__init__", initialize_base),
        patch.object(
            connector_module,
            f"{prefix}ConnectorScheduler",
            return_value=MagicMock(),
        ) as scheduler_cls,
        patch.object(
            connector_module,
            f"{prefix}ConnectorWorker",
            return_value=MagicMock(),
        ) as worker_cls,
    ):
        scheduler_connector = connector_cls(config, KVConnectorRole.SCHEDULER, kv_cache_config)
        worker_connector = connector_cls(config, KVConnectorRole.WORKER, kv_cache_config)

    assert scheduler_connector.connector_scheduler is scheduler_cls.return_value
    assert worker_connector.connector_worker is worker_cls.return_value

    assert scheduler_connector.connector_worker is None
    assert worker_connector.connector_scheduler is None
    scheduler_cls.assert_called_once_with(config, "engine", kv_cache_config)
    worker_cls.assert_called_once_with(config, "engine", kv_cache_config)
    scheduler_connector.shutdown()
    scheduler_cls.return_value.shutdown.assert_called_once_with()


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("connector_cls", [MooncakeConnectorV2, MooncakePullConnector])
def test_memfabric_without_hisparse_uses_ordinary_pull(kv_role, connector_cls):
    config = MagicMock()
    config.kv_transfer_config = KVTransferConfig(
        kv_connector=connector_cls.__name__,
        kv_role=kv_role,
        kv_connector_extra_config={"transfer_backend": "memfabric"},
    )
    cache = MagicMock()

    def initialize_base(self, *_args, **_kwargs):
        self.engine_id = "engine"
        self.connector_worker = self.connector_scheduler = None

    with (
        patch.object(MooncakeBaseConnector, "__init__", initialize_base),
        patch.object(connector_module, "_MemFabricPullWorker") as memfabric_worker,
        patch.object(connector_module, "MooncakePullConnectorWorker") as default_worker,
    ):
        connector = connector_cls(config, KVConnectorRole.WORKER, cache)
    assert type(connector) is MooncakePullConnector
    if connector_cls is MooncakeConnectorV2:
        memfabric_worker.assert_called_once_with(config, "engine", cache)
        default_worker.assert_not_called()
    else:
        default_worker.assert_called_once_with(config, "engine", cache)
        memfabric_worker.assert_not_called()


@pytest.mark.parametrize("layerwise", [False, True], ids=["pull", "push"])
def test_multi_connector_uses_public_stats_key_for_hisparse(monkeypatch, layerwise):
    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    register_connector()
    monkeypatch.setitem(KVConnectorFactory._registry, "HiSparseConnector", lambda: MooncakeBaseConnector)
    config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            engine_id="engine",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "HiSparseConnector", "kv_role": "kv_consumer"},
                    {
                        "kv_connector": "MooncakePullConnector",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                    },
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"transfer_backend": "memfabric", "use_layerwise": layerwise},
                    },
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"use_layerwise": True},
                    },
                ]
            },
        ),
    )
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa import connector as compatible

    pd_cls = hisparse_pd._HiSparseMooncakePushConnector if layerwise else hisparse_pd._HiSparseMooncakePullConnector
    children = AscendMultiConnector._get_connector_classes_and_configs(config)  # type: ignore[arg-type]
    assert [connector_cls for connector_cls, _ in children] == [
        MooncakeBaseConnector,
        compatible.MooncakeSFACompatibleConnector,
        pd_cls,
        MooncakePushConnector,
    ]
    config_without_hisparse = SimpleNamespace(
        additional_config={},
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "connectors": config.kv_transfer_config.kv_connector_extra_config["connectors"][1:]
            },
        ),
    )
    children_without_hisparse = AscendMultiConnector._get_connector_classes_and_configs(config_without_hisparse)  # type: ignore[arg-type]
    assert [connector_cls for connector_cls, _ in children_without_hisparse] == [
        compatible.MooncakeSFACompatibleConnector,
        MooncakePushConnector if layerwise else MooncakePullConnector,
        MooncakePushConnector,
    ]

    selected_cls, child_config = children[2]
    if not layerwise:
        cache = MagicMock(hisparse_host_num_blocks=None)
        with (
            patch.object(MooncakeBaseConnector, "__init__", return_value=None),
            pytest.raises(ValueError, match="requires HiSparse Host Source"),
        ):
            selected_cls(child_config, KVConnectorRole.WORKER, cache)

    transfer_stats = MooncakeKVConnectorStats()
    transfer_stats.record_transfer(0.012, 1024)
    child = object.__new__(pd_cls)
    child.connector_worker = MagicMock()
    child.connector_worker.get_kv_connector_stats.return_value = transfer_stats
    multi = object.__new__(AscendMultiConnector)
    multi._connectors = [child]
    stats = multi.get_kv_connector_stats()
    assert stats is not None
    payload = stats.to_dict()
    assert payload == {"MooncakeConnectorV2": transfer_stats.to_dict()}
    restored = AscendMultiConnector.build_kv_connector_stats(payload)
    assert restored is not None
    assert restored.to_dict() == payload

    recorder = MagicMock()
    with (
        patch.object(MooncakeBaseConnector, "build_prom_metrics", return_value=None),
        patch.object(pd_cls, "build_prom_metrics", return_value=recorder),
    ):
        metrics = AscendMultiConnector.build_prom_metrics(
            config,  # type: ignore[arg-type]
            {Gauge: Gauge, Counter: Counter, Histogram: Histogram},
            [],
            {},
        )
    metrics.observe(payload)
    recorder.observe.assert_called_once_with(transfer_stats.to_dict(), 0)


@pytest.mark.parametrize(
    ("connector_cls", "worker_cls", "kv_role", "has_worker", "expect_sync"),
    [
        (MooncakePullConnector, MooncakePullConnectorWorker, "kv_producer", True, True),
        (MooncakePullConnector, MooncakePullConnectorWorker, "kv_consumer", True, False),
        (MooncakePullConnector, MooncakePullConnectorWorker, "kv_both", True, True),
        (MooncakePullConnector, None, "kv_producer", False, False),
        (MooncakeSFACompatibleConnector, MooncakeSFAConnectorWorker, "kv_producer", True, True),
        (MooncakeSFACompatibleConnector, MooncakeSFAConnectorWorker, "kv_consumer", True, False),
    ],
)
def test_pull_connector_wait_for_save_synchronizes_only_producer_workers(
    connector_cls,
    worker_cls,
    kv_role: str,
    has_worker: bool,
    expect_sync: bool,
) -> None:
    transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role=kv_role)
    connector = object.__new__(connector_cls)
    connector.kv_transfer_config = transfer_config
    if has_worker:
        worker = object.__new__(worker_cls)
        worker.kv_transfer_config = transfer_config
        connector.connector_worker = worker
    else:
        connector.connector_worker = None

    stream = MagicMock()
    with patch.object(torch.npu, "current_stream", return_value=stream):
        connector.wait_for_save()

    assert stream.synchronize.call_count == (1 if expect_sync else 0)


def test_pull_connector_wait_for_save_duck_typed_worker() -> None:
    connector = MooncakePullConnector.__new__(MooncakePullConnector)
    mock_worker = MagicMock()
    connector.connector_worker = mock_worker
    connector.wait_for_save()
    mock_worker.wait_for_save.assert_called_once_with()

    connector.connector_worker = object()
    connector.wait_for_save()
