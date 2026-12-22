# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from prometheus_client import Counter, Gauge, Histogram
from vllm.config import KVTransferConfig, ModelConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole, KVConnectorTransferResults
from vllm.v1.attention.backends import utils as layout_utils
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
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
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import MooncakeKVConnectorStats


def make_facade() -> MooncakeBaseConnector:
    connector = MooncakeBaseConnector.__new__(MooncakeBaseConnector)
    connector._vllm_config = cast(VllmConfig, SimpleNamespace(model_config=None, kv_transfer_config=None))
    connector.connector_scheduler = MagicMock()
    connector.connector_worker = MagicMock()
    connector._kv_cache_config = SimpleNamespace(kv_cache_layout=None, kv_cache_groups=[])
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


def make_producer_layout_config(**overrides):
    options = dict(
        role="kv_producer",
        backend="memfabric",
        connector="MooncakeConnectorV2",
        dtype="bfloat16",
        model_dtype=torch.bfloat16,
        mla=False,
        heads=2,
        tp=1,
        pcp=1,
        dcp=1,
    )
    options.update(overrides)
    model = SimpleNamespace(
        use_mla=options["mla"],
        dtype=options["model_dtype"],
        model_arch_config=SimpleNamespace(total_num_kv_heads=options["heads"]),
    )
    model.get_num_kv_heads = lambda parallel: ModelConfig.get_num_kv_heads(model, parallel)
    return SimpleNamespace(
        model_config=model,
        cache_config=SimpleNamespace(
            cache_dtype=options["dtype"], kv_cache_layout=None, enable_extensible_kv_cache=False
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=options["tp"],
            prefill_context_parallel_size=options["pcp"],
            decode_context_parallel_size=options["dcp"],
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector=options["connector"],
            kv_role=options["role"],
            kv_connector_extra_config={"transfer_backend": options["backend"]},
        ),
    )


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, "BLHNC"),
        ({"heads": 4, "tp": 2}, "BLHNC"),
        ({"tp": 2}, "HND"),
        ({"tp": 4}, "HND"),
        ({"role": "kv_consumer"}, "HND"),
        ({"role": "kv_both"}, "HND"),
        ({"backend": "mooncake"}, "HND"),
        ({"connector": "MooncakePullConnector"}, "HND"),
        ({"dtype": "auto"}, "BLHNC"),
        ({"dtype": "float16"}, "BLHNC"),
        ({"dtype": "mxfp8"}, "HND"),
        ({"model_dtype": torch.float16}, "BLHNC"),
        ({"mla": True}, None),
        ({"pcp": 2}, "BLHNC"),
        ({"dcp": 2}, "BLHNC"),
    ],
)
def test_multihead_producer_layout_scope(overrides, expected):
    config = make_producer_layout_config(**overrides)
    assert MooncakeConnectorV2.get_required_kvcache_layout(config) == expected
    for layerwise in [False, True]:
        config.kv_transfer_config.kv_connector_extra_config["use_layerwise"] = layerwise
        selected = MooncakeConnectorV2._get_connector_cls(config.kv_transfer_config)
        assert selected.get_required_kvcache_layout(config) == expected


@pytest.mark.parametrize(
    "supported,override,expected",
    [
        (["BLNHC", "BLHNC"], None, "BLHNC"),
        (["BLNHC"], None, "BLNHC"),
        (["LBHNC"], None, "LBHNC"),
        (["BLNHC", "BLHNC"], "BLNHC", "BLNHC"),
    ],
)
def test_producer_layout_core_selection_and_registration(supported, override, expected):
    config = make_producer_layout_config()
    with (
        patch.object(layout_utils.envs, "VLLM_KV_CACHE_LAYOUT", override),
        patch.object(layout_utils, "get_kv_connector_cache_layout", MooncakeConnectorV2.get_required_kvcache_layout),
    ):
        resolved = layout_utils.resolve_kv_cache_layout(config, [supported])
    assert resolved.name == expected
    connector = make_facade()
    connector._vllm_config = config
    connector._kv_cache_config = SimpleNamespace(kv_cache_layout=resolved, kv_cache_groups=[])
    if expected in ("BLHNC", "LBHNC"):
        connector.register_kv_caches({})
        connector.connector_worker.register_kv_caches.assert_called_once_with({})
    else:
        with pytest.raises(ValueError, match="requires resolved head-major"):
            connector.register_kv_caches({})
        connector.connector_worker.register_kv_caches.assert_not_called()


@pytest.mark.parametrize("layout", ["BLHNC", KVCacheLayout.BLHNC, "LBHNC", KVCacheLayout.LBHNC, None])
def test_producer_registration_uses_resolved_layout(layout):
    connector = make_facade()
    config = make_producer_layout_config()
    config.cache_config.kv_cache_layout = "BLHNC"
    connector._vllm_config = config
    connector._kv_cache_config = SimpleNamespace(kv_cache_layout=layout, kv_cache_groups=[])
    connector.register_kv_caches({})
    connector.connector_worker.register_kv_caches.assert_called_once_with({})


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("configured_dtype", ["auto", "float16", "bfloat16"])
def test_producer_validates_actual_float_pages(dtype, configured_dtype):
    connector = make_facade()
    connector._vllm_config = make_producer_layout_config(dtype=configured_dtype)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=8, dtype=dtype)
    connector._kv_cache_config = SimpleNamespace(
        kv_cache_layout="BLHNC",
        kv_cache_groups=[SimpleNamespace(layer_names=["attention"], kv_cache_spec=spec)],
    )
    caches = {"attention": torch.empty((2, 2, 16, 8), dtype=dtype)}
    connector.register_kv_caches(caches)
    connector.connector_worker.register_kv_caches.assert_called_once_with(caches)


@pytest.mark.parametrize(
    "spec_dtype,tensor_dtype",
    [(torch.int8, torch.int8), (torch.float32, torch.float32), (torch.bfloat16, torch.float16)],
)
def test_producer_rejects_quantized_auto_and_mismatched_actual_pages(spec_dtype, tensor_dtype):
    connector = make_facade()
    connector._vllm_config = make_producer_layout_config(dtype="auto")
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=8, dtype=spec_dtype)
    connector._kv_cache_config = SimpleNamespace(
        kv_cache_layout="BLHNC",
        kv_cache_groups=[SimpleNamespace(layer_names=["attention"], kv_cache_spec=spec)],
    )
    with pytest.raises(ValueError, match="resolved spec and tensor dtypes must match"):
        connector.register_kv_caches({"attention": torch.empty((2, 2, 16, 8), dtype=tensor_dtype)})
    connector.connector_worker.register_kv_caches.assert_not_called()


@pytest.mark.parametrize("parallel", [{"pcp": 2}, {"dcp": 2}])
def test_plain_producer_layout_does_not_enforce_hisparse_parallelism(parallel):
    config = make_producer_layout_config(**parallel)
    assert MooncakeConnectorV2.get_required_kvcache_layout(config) == "BLHNC"
    config.kv_transfer_config.kv_connector_extra_config["transfer_backend"] = "mooncake"
    assert MooncakeConnectorV2.get_required_kvcache_layout(config) == "HND"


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


def test_multi_connector_uses_public_stats_key_for_hisparse(monkeypatch):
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
                        "kv_connector_extra_config": {"transfer_backend": "memfabric"},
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

    children = AscendMultiConnector._get_connector_classes_and_configs(config)  # type: ignore[arg-type]
    assert [connector_cls for connector_cls, _ in children] == [
        MooncakeBaseConnector,
        compatible.MooncakeSFACompatibleConnector,
        hisparse_pd._HiSparseMooncakePullConnector,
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
        MooncakePullConnector,
        MooncakePushConnector,
    ]

    selected_cls, child_config = children[2]
    cache = MagicMock(hisparse_host_num_blocks=None)
    with (
        patch.object(MooncakeBaseConnector, "__init__", return_value=None),
        pytest.raises(ValueError, match="requires HiSparse Host Source"),
    ):
        selected_cls(child_config, KVConnectorRole.WORKER, cache)

    transfer_stats = MooncakeKVConnectorStats()
    transfer_stats.record_transfer(0.012, 1024)
    child = object.__new__(hisparse_pd._HiSparseMooncakePullConnector)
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
        patch.object(hisparse_pd._HiSparseMooncakePullConnector, "build_prom_metrics", return_value=recorder),
    ):
        metrics = AscendMultiConnector.build_prom_metrics(
            config,  # type: ignore[arg-type]
            {Gauge: Gauge, Counter: Counter, Histogram: Histogram},
            [],
            {},
        )
    metrics.observe(payload)
    recorder.observe.assert_called_once_with(transfer_stats.to_dict(), 0)
