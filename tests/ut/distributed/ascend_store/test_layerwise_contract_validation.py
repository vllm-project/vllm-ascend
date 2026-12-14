# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the initialization-time layerwise support contract."""

from __future__ import annotations

import sys
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
# isort: on

from vllm.config import KVTransferConfig, ModelConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiSparsePageSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)

from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import (
    AscendStoreConnector,
    create_kv_pool_scheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    backend_map,
    get_backend_class,
    resolve_backend,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import (
    config_contract,
    pool_worker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    CacheReusePolicy,
    LayerwiseReuseLayout,
    get_layerwise_reuse_layout,
    parse_layerwise_prefetch_layers,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import (
    LayerwiseKVPoolWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.request_state import (
    RequestTracker,
)

_POLICY_MODULE = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner"
_CONNECTOR_MODULE = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"
_UNSET = object()

# Values the strict parser must reject: bools, floats, empty/blank strings,
# non-decimal strings, zero, negatives, signs, exponents, digit separators,
# Unicode digits, and None.
_INVALID_PREFETCH_VALUES = [
    True,
    False,
    1.0,
    1.5,
    2.0,
    "",
    "   ",
    "abc",
    0,
    "0",
    -1,
    "-1",
    "+1",
    "-2",
    "1.5",
    "1e1",
    "1e2",
    "1_000",
    "１",
    "٢",
    "2layers",
    None,
]

# Explicitly requested resource-level fail-fast cases: every invalid type plus
# illegal backend/data-plane combinations. `expect_resolve` records whether
# the failure happens before or after the backend resolver runs.
_RESOURCE_FAILURE_CASES = [
    pytest.param(
        "memcache",
        "gva",
        {"layerwise_prefetch_layers": value},
        ValueError,
        False,
        id=f"prefetch-{value!r}",
    )
    for value in _INVALID_PREFETCH_VALUES
] + [
    pytest.param("mooncake", "gva", {}, NotImplementedError, True, id="gva-not-memcache"),
    pytest.param("memcache", "block_key", {}, NotImplementedError, True, id="block-key-not-mooncake"),
    pytest.param("mooncake", "unknown", {}, ValueError, True, id="unknown-data-plane"),
    pytest.param("unknown", None, {}, ValueError, True, id="unknown-backend"),
]


@pytest.fixture(autouse=True)
def _mock_scheduler_clients():
    with ExitStack() as stack:
        for backend_name in backend_map:
            backend_class = get_backend_class(backend_name)
            if backend_class is not None:
                stack.enter_context(patch.object(backend_class, "create_scheduler_client"))
        yield


def _make_config(
    *,
    backend: str = "mooncake",
    data_plane: str = "block_key",
    kv_role: str = "kv_producer",
    pcp_size: int = 1,
    dcp_size: int = 1,
    tp_size: int = 1,
    pp_size: int = 1,
    extra_config: dict | None = None,
    use_mla: bool = False,
    compress_ratios: object = None,
    index_topk: int | None = None,
    num_kv_heads: int = 1,
    hybrid: bool = False,
    save_decode_cache: bool = False,
    enable_lookup: bool = True,
    attention_backend: object = _UNSET,
    get_layers_indices: object = _UNSET,
):
    hf_config = SimpleNamespace(
        num_hidden_layers=8,
        compress_ratios=compress_ratios,
        index_topk=index_topk,
    )
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config,
        use_mla=use_mla,
        get_total_num_hidden_layers=lambda: 8,
        get_total_num_kv_heads=lambda: num_kv_heads,
    )
    if get_layers_indices is not _UNSET:
        model_config.get_layers_start_end_indices = get_layers_indices
    transfer_config = SimpleNamespace(
        kv_role=kv_role,
        kv_connector_extra_config=dict(extra_config or {}),
        save_decode_cache=save_decode_cache,
        enable_lookup=enable_lookup,
    )
    config = SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            pipeline_parallel_size=pp_size,
        ),
        kv_transfer_config=transfer_config,
        scheduler_config=object() if hybrid else None,
    )
    if attention_backend is not _UNSET:
        config.attention_config = SimpleNamespace(backend=attention_backend)
    backend_class = None if backend == "unknown" else SimpleNamespace(layerwise_data_plane=data_plane)

    def resolve(_extra_config):
        return backend, backend_class

    return config, resolve


def _make_runtime_config(
    *,
    backend: str = "mooncake",
    data_plane: str = "block_key",
    kv_role: str = "kv_producer",
    pcp_size: int = 1,
    dcp_size: int = 1,
    tp_size: int = 1,
    pp_size: int = 1,
    extra_config: dict | None = None,
    attention_backend: object = _UNSET,
):
    """A synthetic serving config whose model_config is a real ModelConfig.

    The strict runtime-only reuse constraints only apply to real ModelConfig
    instances; the remaining attrs stay lightweight namespaces.
    """
    hf_config = SimpleNamespace(num_hidden_layers=8, model_type="qwen3")
    model_config = ModelConfig.__new__(ModelConfig)
    model_config.hf_config = hf_config
    model_config.hf_text_config = hf_config
    model_config.model_arch_config = SimpleNamespace(is_deepseek_mla=False)
    model_config.get_total_num_hidden_layers = lambda: 8
    model_config.get_total_num_kv_heads = lambda: 1
    transfer_config = SimpleNamespace(
        kv_role=kv_role,
        kv_connector_extra_config=dict(extra_config or {}),
    )
    config = SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            pipeline_parallel_size=pp_size,
        ),
        kv_transfer_config=transfer_config,
        scheduler_config=None,
    )
    if attention_backend is not _UNSET:
        config.attention_config = SimpleNamespace(backend=attention_backend)
    backend_class = SimpleNamespace(layerwise_data_plane=data_plane)

    def resolve(_extra_config):
        return backend, backend_class

    return config, resolve


def _make_scheduler_config(*, kv_role: str = "kv_producer", extra_config: dict | None = None):
    """A config for real scheduler construction, with a real KVTransferConfig.

    The real transfer config is what makes the discard_partial_chunks default
    and override observable instead of mocked.
    """
    config = MagicMock()
    config.num_hash_lookahead_tokens = 0
    config.additional_config = {}
    config.kv_events_config = None
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_role=kv_role,
        kv_connector_extra_config=dict(extra_config or {}),
    )
    config.parallel_config.data_parallel_rank = 0
    config.parallel_config.data_parallel_index = 0
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
    config.parallel_config.tensor_parallel_size = 1
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.rank = 0
    config.parallel_config.world_size = 1
    config.cache_config.block_size = 16
    config.cache_config.hash_block_size = 16
    config.cache_config.prefix_match_unit = None
    config.cache_config.prefix_cache_retention_interval = None
    config.model_config.model = "org/llama-7b"
    config.model_config.use_mla = False
    config.model_config.hf_text_config = MagicMock(spec=[])
    config.model_config.get_total_num_kv_heads.return_value = 1
    config.model_config.get_num_layers.return_value = 2
    config.scheduler_config = None
    return config


def _group_cache(layer_names: list[str]):
    return SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=layer_names)])


def _spec_cache(spec):
    """A real resolved KVCacheConfig holding one group with the given spec."""
    manager_config = (
        MambaManager.config(enable_prefix_caching=True, prefill_checkpoint_alignment=1)
        if isinstance(spec, MambaSpec)
        else FullAttentionManager.config()
    )
    group = KVCacheGroup(
        kv_cache_specs={"model.layers.0.attn": spec},
        manager_config=manager_config,
        block_size=spec.block_size,
    )
    return KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[group])


def _make_reuse_worker(
    *,
    extra_config: dict,
    prefetch_layer_map: dict | None = None,
    num_layers: int = 8,
):
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.use_layerwise = True
    worker.use_layerwise_transfer = False
    worker.num_layers = num_layers
    worker.num_kv_cache_groups = 1
    worker.pp_size = 1
    worker.hf_config = SimpleNamespace(num_hidden_layers=num_layers)
    worker._extra_config = dict(extra_config)
    worker.has_shared_kv = False
    layer_names = [f"model.layers.{index}.attn" for index in range(num_layers)]
    layout = LayerwiseReuseLayout(
        layers=tuple(range(num_layers)),
        cache_layer_indices={name: index for index, name in enumerate(layer_names)},
        kv_cache_tensors=(),
        cache_view_sizes={},
        prefetch_layer_map={4: ()} if prefetch_layer_map is None else prefetch_layer_map,
        independent_layers=[],
        num_prefetch_layers=3,
        reused_cache_names=frozenset(),
        draft_entry_names=frozenset(),
    )
    transfer_config = SimpleNamespace(
        kv_connector_extra_config={
            "_layerwise_reuse_layout": layout,
            **extra_config,
        }
    )
    worker.kv_cache_config = SimpleNamespace(
        kv_transfer_config=transfer_config,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=layer_names,
                kv_cache_spec=FullAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    return worker, layout


def _validate(config, resolver, *, kv_cache_config=None) -> None:
    config_contract.validate_layerwise_configuration(
        config,
        kv_cache_config,
        use_layerwise=True,
        resolve_backend_fn=resolver,
    )


def _install_reuse_policy(monkeypatch, policy_fn) -> None:
    """Install the lazily imported policy provider without importing the planner."""
    module = ModuleType(_POLICY_MODULE)
    module.get_cache_reuse_policy = policy_fn
    monkeypatch.setitem(sys.modules, _POLICY_MODULE, module)


def _make_worker_for_prefetch_defaults(*, gva: bool, num_layers: int, extra_config: dict):
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.use_layerwise = True
    worker.use_layerwise_transfer = gva
    worker.num_layers = num_layers
    worker.num_kv_cache_groups = 1
    worker.kv_cache_config = None
    worker.pp_size = 1
    worker.hf_config = SimpleNamespace(num_hidden_layers=num_layers)
    worker._extra_config = dict(extra_config)
    worker.has_shared_kv = False
    return worker


@pytest.mark.parametrize(
    ("backend", "data_plane"),
    [
        ("mooncake", "block_key"),
        ("memcache", "gva"),
    ],
)
def test_supported_backend_data_plane_combinations(backend, data_plane):
    config, resolver = _make_config(backend=backend, data_plane=data_plane)

    _validate(config, resolver)


@pytest.mark.parametrize(
    ("backend", "data_plane", "error"),
    [
        ("mooncake", "gva", NotImplementedError),
        ("memcache", "block_key", NotImplementedError),
        ("mooncake", "unknown", ValueError),
    ],
)
def test_unsupported_backend_data_plane_combinations(backend, data_plane, error):
    config, resolver = _make_config(backend=backend, data_plane=data_plane)

    with pytest.raises(error):
        _validate(config, resolver)


def test_unknown_backend_is_rejected():
    config, _ = _make_config(backend="unknown", data_plane="block_key")

    with pytest.raises(ValueError, match="unknown backend"):
        _validate(config, lambda _extra: ("unknown", None))


def test_real_yuanrong_backend_is_rejected_by_layerwise_contract():
    config, _ = _make_config(extra_config={"backend": "yuanrong"})
    backend_name, backend_class = resolve_backend(config.kv_transfer_config.kv_connector_extra_config)

    assert backend_name == "yuanrong"
    assert backend_class is not None
    assert backend_class.__name__ == "YuanrongBackend"
    with pytest.raises(ValueError, match="layerwise_data_plane=None"):
        config_contract.validate_layerwise_configuration(config, None, use_layerwise=True)


def test_real_yuanrong_backend_failure_creates_no_transfer_resources():
    config, _ = _make_config(extra_config={"backend": "yuanrong"})
    worker = object.__new__(LayerwiseKVPoolWorker)

    with (
        patch.object(pool_worker.threading, "Thread") as thread_constructor,
        patch.object(pool_worker, "get_backend_class") as get_backend,
        patch.object(pool_worker, "make_data_plane") as make_plane,
        pytest.raises(ValueError, match="layerwise_data_plane=None"),
    ):
        worker._init_kv_transfer_config(
            config,
            config.kv_transfer_config.kv_connector_extra_config,
            True,
            None,
        )

    thread_constructor.assert_not_called()
    get_backend.assert_not_called()
    make_plane.assert_not_called()


@pytest.mark.parametrize("kv_role", ["prefill", "decode", "", None])
def test_invalid_kv_roles_are_rejected(kv_role):
    config, resolver = _make_config(kv_role=kv_role)

    with pytest.raises(ValueError, match="Unsupported layerwise KV role"):
        _validate(config, resolver)


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer", "kv_both"])
def test_valid_kv_roles_are_accepted(kv_role):
    config, resolver = _make_config(kv_role=kv_role)

    _validate(config, resolver)


def test_tp_mismatch_is_rejected(monkeypatch):
    config, resolver = _make_config(tp_size=2)

    def mismatch(*_args, **_kwargs):
        return SimpleNamespace(enabled=True, peer_tp_size=4)

    monkeypatch.setattr(config_contract, "infer_tp_mismatch_info", mismatch)

    with pytest.raises(ValueError, match="TP mismatch"):
        _validate(config, resolver)


def test_real_tp_mismatch_is_rejected():
    config, resolver = _make_config(
        tp_size=2,
        kv_role="kv_consumer",
        num_kv_heads=8,
        extra_config={"prefill_tp_size": 4},
    )

    with pytest.raises(ValueError, match=r"TP mismatch \(local_tp=2, peer_tp=4\)"):
        _validate(config, resolver)


@pytest.mark.parametrize(
    ("use_mla", "hybrid"),
    [(True, False), (False, True), (True, True)],
    ids=["mla", "hybrid", "mla-hybrid"],
)
def test_tp_mismatch_rejection_preserves_mla_and_hybrid_context(monkeypatch, use_mla, hybrid):
    config, resolver = _make_config(tp_size=2, use_mla=use_mla, hybrid=hybrid)
    if hybrid:
        monkeypatch.setattr(config_contract, "uses_hybrid_kv_cache", lambda *_args: True)
    captured = {}

    def mismatch(kv_role, extra_config, tp_size, num_kv_heads, use_mla, *, use_hybrid):
        captured.update(
            kv_role=kv_role,
            extra_config=extra_config,
            tp_size=tp_size,
            num_kv_heads=num_kv_heads,
            use_mla=use_mla,
            use_hybrid=use_hybrid,
        )
        return SimpleNamespace(enabled=True, peer_tp_size=4)

    monkeypatch.setattr(config_contract, "infer_tp_mismatch_info", mismatch)

    with pytest.raises(ValueError, match="TP mismatch"):
        _validate(config, resolver)

    assert captured["use_mla"] is use_mla
    assert captured["use_hybrid"] is hybrid


def test_tp_mismatch_is_rejected_when_head_count_api_is_missing():
    config, resolver = _make_config(
        tp_size=2,
        kv_role="kv_consumer",
        extra_config={"prefill_tp_size": 4},
    )
    del config.model_config.get_total_num_kv_heads

    with pytest.raises(ValueError, match=r"TP mismatch \(local_tp=2, peer_tp=4\)"):
        _validate(config, resolver)


def test_matching_peer_tp_size_is_accepted():
    config, resolver = _make_config(
        tp_size=2,
        kv_role="kv_consumer",
        num_kv_heads=8,
        extra_config={"prefill_tp_size": 2},
    )

    _validate(config, resolver)


@pytest.mark.parametrize(("tp_size", "pcp_size", "dcp_size"), [(4, 2, 8), (2, 8, 16), (2, 4, 4)])
def test_mooncake_mla_stacked_pcp_dcp_is_accepted(tp_size, pcp_size, dcp_size):
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        tp_size=tp_size,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        use_mla=True,
    )

    _validate(config, resolver)


@pytest.mark.parametrize(
    ("tp_size", "pcp_size", "dcp_size"),
    [(4, 2, 4), (2, 8, 4), (2, 8, 32)],
    ids=["mid-span", "smaller-than-pcp", "exceeds-pcp-x-tp"],
)
def test_mooncake_stacked_pcp_dcp_rejects_invalid_span(tp_size, pcp_size, dcp_size):
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        tp_size=tp_size,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        use_mla=True,
    )

    with pytest.raises(ValueError, match="DCP must span"):
        _validate(config, resolver)


def test_mooncake_stacked_pcp_dcp_requires_use_mla():
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        tp_size=4,
        pcp_size=2,
        dcp_size=8,
        use_mla=False,
    )

    with pytest.raises(ValueError, match="use_mla=True"):
        _validate(config, resolver)


def test_non_mooncake_block_key_rejects_simultaneous_pcp_and_dcp(monkeypatch):
    monkeypatch.setattr(config_contract, "_ALLOWED_BLOCK_KEY_BACKENDS", frozenset({"mooncake", "custom_bk"}))
    config, resolver = _make_config(
        backend="custom_bk",
        data_plane="block_key",
        tp_size=4,
        pcp_size=2,
        dcp_size=8,
        use_mla=True,
    )

    with pytest.raises(NotImplementedError, match="PCP and DCP together"):
        _validate(config, resolver)


@pytest.mark.parametrize(("pcp_size", "dcp_size"), [(2, 1), (1, 2)])
def test_block_key_dsa_rejects_context_parallelism(monkeypatch, pcp_size, dcp_size):
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        compress_ratios=[2] * 8,
        hybrid=True,
    )
    monkeypatch.setattr(config_contract, "uses_hybrid_kv_cache", lambda *_args: True)

    with pytest.raises(NotImplementedError, match="DSA compressed-hybrid"):
        _validate(config, resolver)


@pytest.mark.parametrize("use_mla", [False, True], ids=["attention-model", "mla-model"])
@pytest.mark.parametrize(("pcp_size", "dcp_size"), [(2, 1), (1, 2)], ids=["pcp", "dcp"])
def test_dsa_without_scheduler_or_hybrid_groups_rejects_block_key_cp(use_mla, pcp_size, dcp_size):
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        use_mla=use_mla,
        compress_ratios=[2] * 8,
        hybrid=False,
    )
    assert config.scheduler_config is None
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)

    with pytest.raises(NotImplementedError, match="DSA"):
        _validate(config, resolver, kv_cache_config=_spec_cache(spec))


def test_memcache_gva_dsa_allows_pcp(monkeypatch):
    config, resolver = _make_config(
        backend="memcache",
        data_plane="gva",
        pcp_size=2,
        compress_ratios=[2] * 8,
        hybrid=True,
    )
    monkeypatch.setattr(config_contract, "uses_hybrid_kv_cache", lambda *_args: True)

    _validate(config, resolver)


def test_gva_dsa_with_dcp_is_accepted(monkeypatch):
    config, resolver = _make_config(
        backend="memcache",
        data_plane="gva",
        dcp_size=2,
        compress_ratios=[2] * 8,
        hybrid=True,
    )
    monkeypatch.setattr(config_contract, "uses_hybrid_kv_cache", lambda *_args: True)

    _validate(config, resolver)


@pytest.mark.parametrize(("pcp_size", "dcp_size"), [(2, 1), (1, 2)])
def test_mooncake_sfa_rejects_context_parallelism(pcp_size, dcp_size):
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        index_topk=4,
    )

    with pytest.raises(NotImplementedError, match="Mooncake SFA"):
        _validate(config, resolver)


def test_sfa_profile_falls_back_to_hf_config_when_hf_text_config_is_missing():
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        dcp_size=2,
        index_topk=2048,
    )
    config.model_config.hf_text_config = None

    with pytest.raises(NotImplementedError, match="Mooncake SFA"):
        _validate(config, resolver)


@pytest.mark.parametrize(
    ("kv_role", "extra_config", "dimension"),
    [
        ("kv_consumer", {"prefill_dcp_size": 2}, "decode_context_parallel_size mismatch"),
        ("kv_consumer", {"prefill_pcp_size": 2}, "prefill_context_parallel_size mismatch"),
        ("kv_producer", {"decode_dcp_size": 2}, "decode_context_parallel_size mismatch"),
        ("kv_producer", {"decode_pcp_size": 2}, "prefill_context_parallel_size mismatch"),
    ],
    ids=["consumer-dcp", "consumer-pcp", "producer-dcp", "producer-pcp"],
)
def test_pd_context_parallel_mismatch_is_rejected(kv_role, extra_config, dimension):
    config, resolver = _make_config(kv_role=kv_role, extra_config=extra_config)

    with pytest.raises(ValueError, match=dimension):
        _validate(config, resolver)


def test_context_parallel_mismatch_always_has_a_description(monkeypatch):
    config, resolver = _make_config(kv_role="kv_consumer")
    monkeypatch.setattr(config_contract, "infer_dcp_mismatch_info", lambda *_args: SimpleNamespace())

    with pytest.raises(ValueError) as exc_info:
        _validate(config, resolver)

    message = str(exc_info.value)
    assert "prefill/decode CP configuration mismatch" in message
    assert "info=" in message
    assert "transfer: ;" not in message


def test_unknown_explicit_attention_backend_is_rejected():
    config, resolver = _make_config(attention_backend="mystery_backend")

    with pytest.raises(
        NotImplementedError,
        match=r"does not support explicit attention backend\(s\): 'MYSTERY_BACKEND'",
    ):
        _validate(config, resolver)


@pytest.mark.parametrize(
    "backend_name",
    ["ASCEND", "ascend", "ASCEND_ATTN_V1", "ascend_attn_v1"],
    ids=["uppercase-generic", "lowercase-generic", "uppercase-profile", "lowercase-profile"],
)
def test_explicit_attention_backend_names_are_accepted(backend_name):
    config, resolver = _make_config(attention_backend=backend_name)

    _validate(config, resolver)


@pytest.mark.parametrize("enum_value", ["ASCEND", "ascend_attn_v1"])
def test_enum_valued_attention_backend_is_accepted(enum_value):
    # "ASCEND" is the value the plugin registers for AttentionBackendEnum.CUSTOM.
    config, resolver = _make_config(attention_backend=SimpleNamespace(value=enum_value))

    _validate(config, resolver)


@pytest.mark.parametrize(
    "attention_backend",
    [
        None,
        MambaAttentionBackendEnum.MAMBA2,
        MambaAttentionBackendEnum.GDN_ATTN,
        MambaAttentionBackendEnum.LINEAR,
        [None, MambaAttentionBackendEnum.MAMBA2],
    ],
    ids=["none", "mamba2", "gdn-attn", "linear", "none-and-mamba2"],
)
def test_mamba_or_unspecified_attention_backend_is_accepted(attention_backend):
    config, resolver = _make_config(attention_backend=attention_backend)

    _validate(config, resolver)


def test_conflicting_explicit_attention_profiles_are_rejected():
    config, resolver = _make_config(attention_backend=["ASCEND_MLA_V1", "ascend_dsa_v1"])

    with pytest.raises(
        ValueError,
        match=r"conflicting explicit attention profiles: \['dsa', 'mla_v1'\]",
    ):
        _validate(config, resolver)


def test_attention_backend_profile_conflict_is_rejected():
    config, resolver = _make_config(attention_backend="ascend_dsa_v1")

    with pytest.raises(ValueError, match="backend_profile=dsa, model_profile=attention_v1"):
        _validate(config, resolver)


@pytest.mark.parametrize(
    "backend_name",
    ["ASCEND", "ascend", "ASCEND_ATTN", "ascend_attention", "ASCEND_ATTN_V1", "ascend_attn_v1"],
    ids=[
        "uppercase-generic-ascend",
        "lowercase-generic-ascend",
        "generic-attn",
        "generic-attention",
        "matching-attn-v1",
        "matching-attn-v1-lowercase",
    ],
)
def test_generic_attention_backends_are_accepted(backend_name):
    config, resolver = _make_config(attention_backend=backend_name)

    _validate(config, resolver)


def test_matching_profile_backend_is_accepted(monkeypatch):
    config, resolver = _make_config(
        backend="memcache",
        data_plane="gva",
        attention_backend="ascend_dsa_v1",
        compress_ratios=[2] * 8,
        hybrid=True,
    )
    monkeypatch.setattr(config_contract, "uses_hybrid_kv_cache", lambda *_args: True)

    _validate(config, resolver)


def test_dsa_profile_takes_precedence_over_mla(monkeypatch):
    config, resolver = _make_config(
        backend="memcache",
        data_plane="gva",
        attention_backend="ascend_dsa_v1",
        use_mla=True,
        compress_ratios=[2] * 8,
        hybrid=True,
    )
    monkeypatch.setattr(config_contract, "uses_hybrid_kv_cache", lambda *_args: True)

    _validate(config, resolver)


@pytest.mark.parametrize(("pcp_size", "dcp_size"), [(2, 1), (1, 2)])
def test_mla_based_dsa_block_key_still_rejects_context_parallelism(monkeypatch, pcp_size, dcp_size):
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        use_mla=True,
        compress_ratios=[2] * 8,
        hybrid=True,
    )
    monkeypatch.setattr(config_contract, "uses_hybrid_kv_cache", lambda *_args: True)

    with pytest.raises(NotImplementedError, match="DSA compressed-hybrid"):
        _validate(config, resolver)


def test_sfa_profile_takes_precedence_over_mla():
    config, resolver = _make_config(
        backend="memcache",
        data_plane="gva",
        attention_backend="ascend_sfa_v1",
        use_mla=True,
        index_topk=4,
    )

    _validate(config, resolver)


@pytest.mark.parametrize(
    ("tp_size", "pcp_size", "dcp_size"),
    [(8, 1, 8), (4, 2, 1), (4, 2, 8), (2, 8, 16), (2, 4, 4)],
    ids=["standalone-dcp", "standalone-pcp", "stacked-pcp-x-tp-4-2-8", "stacked-pcp-x-tp-2-8-16", "stacked-pcp-2-4-4"],
)
def test_mla_based_sfa_mooncake_accepts_supported_context_parallelism(tp_size, pcp_size, dcp_size):
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        tp_size=tp_size,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        use_mla=True,
        index_topk=4,
    )

    _validate(config, resolver)


def test_mla_based_sfa_mooncake_stacked_rejects_invalid_span():
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        tp_size=4,
        pcp_size=2,
        dcp_size=4,
        use_mla=True,
        index_topk=4,
    )

    with pytest.raises(ValueError, match="DCP must span"):
        _validate(config, resolver)


@pytest.mark.parametrize(("pcp_size", "dcp_size"), [(2, 1), (1, 2), (2, 2)])
def test_non_mla_sfa_mooncake_rejects_context_parallelism(pcp_size, dcp_size):
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        tp_size=2,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        use_mla=False,
        index_topk=4,
    )

    with pytest.raises(NotImplementedError, match="Mooncake SFA layerwise supports PCP=1 and DCP=1 only"):
        _validate(config, resolver)


@pytest.mark.parametrize(
    ("tp_size", "pcp_size", "dcp_size", "use_mla"),
    [(4, 2, 8, True), (2, 2, 2, True), (4, 2, 8, False)],
    ids=["mla-pcp-x-tp", "mla-pcp-eq-dcp", "non-mla-stacked"],
)
def test_dsa_block_key_stacked_pcp_dcp_still_rejected(monkeypatch, tp_size, pcp_size, dcp_size, use_mla):
    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        tp_size=tp_size,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        use_mla=use_mla,
        compress_ratios=[2] * 8,
        hybrid=True,
    )
    monkeypatch.setattr(config_contract, "uses_hybrid_kv_cache", lambda *_args: True)

    with pytest.raises(NotImplementedError, match="DSA compressed-hybrid"):
        _validate(config, resolver)


def test_unrecognized_attention_backend_value_on_runtime_model_config_is_rejected():
    config, resolver = _make_runtime_config(attention_backend=object())

    with pytest.raises(ValueError, match="unsupported explicit attention backend value"):
        _validate(config, resolver)


def test_reuse_policy_accepts_producer_role(monkeypatch):
    config, resolver = _make_config(
        kv_role="kv_producer",
        save_decode_cache=True,
        enable_lookup=True,
        extra_config={
            "layerwise_num_shared_buffers": 1,
            "use_layerwise": True,
            "enable_lookup": True,
        },
    )

    def policy_fn(_config):
        return CacheReusePolicy({}, supported_backends=("mooncake",))

    _install_reuse_policy(monkeypatch, policy_fn)

    _validate(config, resolver)


@pytest.mark.parametrize("kv_role", ["kv_consumer", "kv_both"])
def test_synthetic_reuse_policy_allows_non_producer_roles(monkeypatch, kv_role):
    config, resolver = _make_config(
        kv_role=kv_role,
        extra_config={
            "layerwise_num_shared_buffers": 1,
            "use_layerwise": True,
        },
    )
    _install_reuse_policy(monkeypatch, lambda _config: None)

    _validate(config, resolver)


def test_reuse_policy_backend_mismatch_is_rejected(monkeypatch):
    config, resolver = _make_config(
        extra_config={"layerwise_num_shared_buffers": 1},
    )

    def policy_fn(_config):
        return CacheReusePolicy({}, supported_backends=("memcache",))

    _install_reuse_policy(monkeypatch, policy_fn)

    with pytest.raises(NotImplementedError, match="supported backends"):
        _validate(config, resolver)


def test_runtime_reuse_rejects_missing_policy(monkeypatch):
    config, resolver = _make_runtime_config(extra_config={"layerwise_num_shared_buffers": 1})

    def policy_fn(_config):
        return None

    _install_reuse_policy(monkeypatch, policy_fn)

    with pytest.raises(NotImplementedError, match="requires a registered model reuse policy"):
        _validate(config, resolver)


@pytest.mark.parametrize(
    "dimension",
    [
        "tensor_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
        "pipeline_parallel_size",
    ],
)
@pytest.mark.parametrize("value", ["2", True, 0, -1])
def test_runtime_parallel_size_rejects_invalid_values(dimension, value):
    config, resolver = _make_runtime_config()
    setattr(config.parallel_config, dimension, value)

    with pytest.raises(ValueError, match=rf"{dimension} to be a positive integer"):
        _validate(config, resolver)


def test_runtime_shared_buffer_reuse_requires_model_layer_count():
    config, resolver = _make_runtime_config(extra_config={"layerwise_num_shared_buffers": 1})
    config.model_config.get_total_num_hidden_layers = lambda: None
    config.model_config.hf_config.num_hidden_layers = None
    config.model_config.hf_text_config.num_hidden_layers = None

    with pytest.raises(ValueError, match="requires a resolvable model layer count"):
        _validate(config, resolver)


@pytest.mark.parametrize(
    ("kv_role", "match"),
    [
        ("kv_consumer", r"kv_role='kv_consumer' \(required 'kv_producer'\)"),
        ("kv_both", r"kv_role='kv_both' \(required 'kv_producer'\)"),
    ],
)
def test_runtime_reuse_rejects_non_producer_roles(kv_role, match):
    config, resolver = _make_runtime_config(
        kv_role=kv_role,
        extra_config={"layerwise_num_shared_buffers": 1},
    )

    with pytest.raises(ValueError, match=match):
        _validate(config, resolver)


@pytest.mark.parametrize(
    ("parallel_kwargs", "match"),
    [
        ({"pp_size": 2}, r"pp_size=2 \(required 1\)"),
        ({"pcp_size": 2}, r"pcp_size=2 \(required 1\)"),
        ({"dcp_size": 2}, r"dcp_size=2 \(required 1\)"),
    ],
    ids=["pp", "pcp", "dcp"],
)
def test_runtime_reuse_rejects_parallelism(parallel_kwargs, match):
    config, resolver = _make_runtime_config(
        extra_config={"layerwise_num_shared_buffers": 1},
        **parallel_kwargs,
    )

    with pytest.raises(ValueError, match=match):
        _validate(config, resolver)


def test_runtime_reuse_rejects_unsupported_backend(monkeypatch):
    config, resolver = _make_runtime_config(extra_config={"layerwise_num_shared_buffers": 1})

    def policy_fn(_config):
        return CacheReusePolicy({}, supported_backends=("memcache",))

    _install_reuse_policy(monkeypatch, policy_fn)

    with pytest.raises(NotImplementedError, match="supported backends"):
        _validate(config, resolver)


def test_runtime_reuse_accepts_producer_single_node(monkeypatch):
    config, resolver = _make_runtime_config(extra_config={"layerwise_num_shared_buffers": 1})

    def policy_fn(_config):
        return CacheReusePolicy({}, supported_backends=("mooncake",))

    _install_reuse_policy(monkeypatch, policy_fn)

    _validate(config, resolver)


@pytest.mark.parametrize(
    ("parallel_kwargs", "match"),
    [
        ({"pp_size": 2}, r"pp_size=2 \(required 1\)"),
        ({"pcp_size": 2}, r"pcp_size=2 \(required 1\)"),
        ({"dcp_size": 2}, r"dcp_size=2 \(required 1\)"),
    ],
    ids=["pp", "pcp", "dcp"],
)
def test_shared_buffer_reuse_rejects_parallelism_for_runtime_configs(parallel_kwargs, match):
    config, resolver = _make_runtime_config(extra_config={"layerwise_num_shared_buffers": 1}, **parallel_kwargs)

    with pytest.raises(ValueError, match=match):
        _validate(config, resolver)


@pytest.mark.parametrize("kv_role", ["kv_consumer", "kv_both"])
def test_proxy_runtime_reuse_rejects_non_producer_role(kv_role):
    config, resolver = _make_config(
        kv_role=kv_role,
        extra_config={"layerwise_num_shared_buffers": 1},
    )
    # A serving proxy need not inherit ModelConfig, but it still exposes the
    # concrete model identity and HF configuration.
    config.model_config.model = "org/real-model"
    assert not isinstance(config.model_config, ModelConfig)

    with pytest.raises(ValueError, match=r"kv_role=.*\(required 'kv_producer'\)"):
        _validate(config, resolver)


def test_proxy_runtime_reuse_rejects_missing_policy(monkeypatch):
    config, resolver = _make_config(extra_config={"layerwise_num_shared_buffers": 1})
    config.model_config.model = "org/real-model"

    def policy_fn(_config):
        return None

    _install_reuse_policy(monkeypatch, policy_fn)

    with pytest.raises(NotImplementedError, match="requires a registered model reuse policy"):
        _validate(config, resolver)


def test_model_config_subclass_reuse_rejects_non_producer_role():
    class DerivedModelConfig(ModelConfig):
        pass

    config, resolver = _make_runtime_config(
        kv_role="kv_consumer",
        extra_config={"layerwise_num_shared_buffers": 1},
    )
    derived = DerivedModelConfig.__new__(DerivedModelConfig)
    derived.__dict__.update(config.model_config.__dict__)
    config.model_config = derived

    with pytest.raises(ValueError, match=r"kv_role='kv_consumer' \(required 'kv_producer'\)"):
        _validate(config, resolver)


def test_runtime_reuse_with_missing_hf_config_still_requires_policy(monkeypatch):
    config, resolver = _make_runtime_config(extra_config={"layerwise_num_shared_buffers": 1})
    config.model_config.hf_config = None
    config.model_config.hf_text_config = None

    def policy_fn(_config):
        return None

    _install_reuse_policy(monkeypatch, policy_fn)

    with pytest.raises(NotImplementedError, match="requires a registered model reuse policy"):
        _validate(config, resolver)


def test_unknown_cache_spec_is_rejected():
    cache = _spec_cache(HiSparsePageSpec(block_size=16, page_size=64))
    config, resolver = _make_config()

    with pytest.raises(NotImplementedError, match="does not support cache spec 'HiSparsePageSpec'"):
        _validate(config, resolver, kv_cache_config=cache)


def test_known_cache_specs_are_accepted():
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    cache = _spec_cache(spec)
    config, resolver = _make_config()

    _validate(config, resolver, kv_cache_config=cache)


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            SlidingWindowSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                sliding_window=4,
            ),
            id="sliding-window",
        ),
        pytest.param(
            MambaSpec(
                block_size=16,
                shapes=((1,),),
                dtypes=(torch.float32,),
            ),
            id="mamba-align",
        ),
        pytest.param(
            FullAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                dcp_sharded=False,
            ),
            id="dcp-unsharded",
        ),
    ],
)
def test_mooncake_dcp_rejects_unsupported_cache_specs_at_initialization(spec):
    if isinstance(spec, MambaSpec):
        object.__setattr__(spec, "mamba_cache_mode", "align")

    config, resolver = _make_config(
        backend="mooncake",
        data_plane="block_key",
        dcp_size=2,
    )

    with pytest.raises((NotImplementedError, ValueError)):
        _validate(config, resolver, kv_cache_config=_spec_cache(spec))


class PrivateTailSpec(FullAttentionSpec):
    @property
    def prefix_cacheable(self):
        return False


def test_private_non_prefix_cacheable_tail_spec_is_accepted():
    spec = PrivateTailSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    config, resolver = _make_config()

    _validate(config, resolver, kv_cache_config=_spec_cache(spec))


class UnregisteredCustomAttentionSpec(AttentionSpec):
    pass


def test_unregistered_custom_attention_spec_is_rejected_at_initialization():
    spec = UnregisteredCustomAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    cache = _spec_cache(spec)
    config, resolver = _make_config()

    with pytest.raises(NotImplementedError, match="does not support cache spec 'UnregisteredCustomAttentionSpec'"):
        _validate(config, resolver, kv_cache_config=cache)


def test_hisparse_whole_block_with_layerwise_is_rejected():
    cache = SimpleNamespace(hisparse_host_num_blocks=4, kv_cache_groups=[])
    config, resolver = _make_config()

    with pytest.raises(
        NotImplementedError,
        match="HiSparse whole-block cache layout does not support use_layerwise=True",
    ):
        _validate(config, resolver, kv_cache_config=cache)


def test_hisparse_whole_block_with_layerwise_is_rejected_by_connector():
    config = MagicMock()
    config.kv_transfer_config.kv_role = "kv_both"
    config.kv_transfer_config.kv_connector = "AscendStoreConnector"
    config.kv_transfer_config.kv_connector_extra_config = {
        "use_layerwise": True,
        "backend": "mooncake",
        "load_async": True,
    }
    config.parallel_config.rank = 0
    config.parallel_config.tensor_parallel_size = 1
    config.attention_config.hisparse_config = SimpleNamespace(eager_host_mirror=True)
    cache = SimpleNamespace(hisparse_host_num_blocks=4, kv_cache_groups=[])
    fake_backend = SimpleNamespace(
        validate_hisparse_colocated_config=Mock(),
        layerwise_data_plane="block_key",
    )

    with (
        patch(f"{_CONNECTOR_MODULE}.get_backend_class", return_value=fake_backend),
        pytest.raises(ValueError, match="requires whole-block transfers with kv_role=kv_both"),
    ):
        AscendStoreConnector(config, KVConnectorRole.SCHEDULER, cache)


def test_block_key_pp_requires_layer_index_api():
    config, resolver = _make_config(pp_size=2)

    with pytest.raises(NotImplementedError, match="requires model layer-index APIs"):
        _validate(config, resolver, kv_cache_config=_group_cache(["model.layers.0.attn"]))


def test_block_key_pp_requires_resolvable_stage_range():
    def fail(_parallel_config):
        raise RuntimeError("stage range unavailable")

    config, resolver = _make_config(pp_size=2, get_layers_indices=fail)

    with pytest.raises(NotImplementedError, match="could not resolve the pipeline stage layer range"):
        _validate(config, resolver, kv_cache_config=_group_cache(["model.layers.0.attn"]))


@pytest.mark.parametrize(
    "get_layers_indices",
    [
        lambda pc: ("0", 4),
        lambda pc: (0.0, 4),
        "not callable",
    ],
    ids=["string-bounds", "float-bounds", "not-callable"],
)
def test_block_key_pp_requires_integer_stage_range(get_layers_indices):
    config, resolver = _make_config(pp_size=2, get_layers_indices=get_layers_indices)

    with pytest.raises(
        NotImplementedError,
        match="requires model layer-index APIs|requires an integer pipeline stage layer range",
    ):
        _validate(config, resolver, kv_cache_config=_group_cache(["model.layers.0.attn"]))


@pytest.mark.parametrize(
    ("get_layers_indices", "layer_names"),
    [
        (lambda pc: (0, 4), ["model.layers.5.attn"]),
        (lambda pc: (4, 8), ["attention"]),
    ],
    ids=["stage-before-group", "unparseable-layer-name"],
)
def test_block_key_pp_rejects_stage_without_group_layers(get_layers_indices, layer_names):
    config, resolver = _make_config(pp_size=2, get_layers_indices=get_layers_indices)

    with pytest.raises(NotImplementedError, match="has no layer for group 0"):
        _validate(config, resolver, kv_cache_config=_group_cache(layer_names))


def test_block_key_pp_accepts_fully_covered_stages():
    config, resolver = _make_config(pp_size=2, get_layers_indices=lambda pc: (0, 4))

    _validate(
        config,
        resolver,
        kv_cache_config=_group_cache([f"model.layers.{index}.attn" for index in range(4)]),
    )


def test_gva_pp_is_accepted():
    config, resolver = _make_config(
        backend="memcache",
        data_plane="gva",
        pp_size=2,
        get_layers_indices=lambda pc: (0, 4),
    )

    _validate(config, resolver)


@pytest.mark.parametrize(
    "value",
    _INVALID_PREFETCH_VALUES,
)
def test_prefetch_parser_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        parse_layerwise_prefetch_layers(value, default=1)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, 1),
        (3, 3),
        ("4", 4),
        (" 5 ", 5),
        (" 3 ", 3),
        ("0003", 3),
        ("9" * 30, int("9" * 30)),
    ],
)
def test_prefetch_parser_accepts_positive_decimal_values(value, expected):
    assert parse_layerwise_prefetch_layers(value, default=1) == expected


@pytest.mark.parametrize("default", [0, -1, True, False, 1.0, None, "8"])
def test_prefetch_parser_rejects_invalid_default(default):
    with pytest.raises(ValueError):
        parse_layerwise_prefetch_layers("3", default=default)


@pytest.mark.parametrize("value", _INVALID_PREFETCH_VALUES)
def test_contract_rejects_invalid_prefetch_before_backend_lookup(value):
    config, _ = _make_config(
        backend="memcache",
        data_plane="gva",
        extra_config={"layerwise_prefetch_layers": value},
    )

    with (
        patch.object(config_contract, "resolve_backend") as resolve,
        pytest.raises(ValueError),
    ):
        config_contract.validate_layerwise_configuration(
            config,
            None,
            use_layerwise=True,
        )

    resolve.assert_not_called()


def test_reuse_layout_adopts_layout_prefetch_default():
    worker, layout = _make_reuse_worker(extra_config={})

    worker._init_layerwise_config()

    assert worker.num_prefetch_layers == layout.num_prefetch_layers
    assert worker.layerwise_offload is True
    assert worker.prefetch_layer_map == {4: ()}


def test_real_frozen_reuse_layout_replace_path_applies_explicit_prefetch():
    layout = LayerwiseReuseLayout(
        layers=(0, 1, 2, 3),
        cache_layer_indices={f"model.layers.{index}.attn": index for index in range(4)},
        kv_cache_tensors=(),
        cache_view_sizes={},
        prefetch_layer_map={2: (0,)},
        independent_layers=[0],
        num_prefetch_layers=3,
        reused_cache_names=frozenset(),
        draft_entry_names=frozenset(),
    )
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "_layerwise_reuse_layout": layout,
                "layerwise_prefetch_layers": "5",
            }
        )
    )

    resolved = get_layerwise_reuse_layout(config)

    assert resolved is not layout
    assert resolved.num_prefetch_layers == 5
    assert layout.num_prefetch_layers == 3
    assert resolved.prefetch_layer_map == {2: (0,)}


def test_reuse_layout_without_reuse_disables_offload():
    worker, layout = _make_reuse_worker(extra_config={}, prefetch_layer_map={})

    worker._init_layerwise_config()

    assert worker.num_prefetch_layers == layout.num_prefetch_layers
    assert worker.layerwise_offload is False
    assert worker.prefetch_layer_map == {}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, 1),
        ("2", 2),
        ("0005", 5),
        (" 7 ", 7),
    ],
)
def test_reuse_layout_explicit_prefetch_overrides_layout(value, expected):
    worker, layout = _make_reuse_worker(extra_config={"layerwise_prefetch_layers": value})

    worker._init_layerwise_config()

    assert worker.num_prefetch_layers == expected
    assert worker.layerwise_offload is True


@pytest.mark.parametrize("value", ["abc", 0, True, "1.5", "1_000"])
def test_reuse_layout_rejects_invalid_explicit_prefetch(value):
    worker, layout = _make_reuse_worker(extra_config={"layerwise_prefetch_layers": value})

    with pytest.raises(ValueError):
        worker._init_layerwise_config()


@pytest.mark.parametrize(
    ("gva", "num_layers", "extra_config", "expected"),
    [
        (False, 12, {}, 1),
        (False, 12, {"layerwise_prefetch_layers": "4"}, 4),
        (False, 12, {"layerwise_prefetch_layers": 30}, 30),
        (True, 12, {"layerwise_num_shared_buffers": 3}, 3),
        (True, 12, {"layerwise_num_shared_buffers": 20}, 8),
        (True, 12, {}, 8),
        (True, 3, {}, 3),
        (True, 12, {"discard_partial_chunks": True}, 8),
        (True, 12, {"layerwise_prefetch_layers": "6", "layerwise_num_shared_buffers": 2}, 6),
    ],
)
def test_prefetch_defaults_follow_data_plane_contract(
    gva,
    num_layers,
    extra_config,
    expected,
):
    worker = _make_worker_for_prefetch_defaults(
        gva=gva,
        num_layers=num_layers,
        extra_config=extra_config,
    )

    worker._init_layerwise_config()

    assert worker.num_prefetch_layers == expected


def test_layerwise_shared_buffers_zero_is_rejected_by_gva_config():
    worker = _make_worker_for_prefetch_defaults(
        gva=True,
        num_layers=12,
        extra_config={"layerwise_num_shared_buffers": 0},
    )

    with pytest.raises(ValueError, match="layerwise_num_shared_buffers must be at least 1"):
        worker._init_layerwise_config()


def test_bulk_contract_returns_before_backend_lookup():
    config, _ = _make_config(
        extra_config={"use_layerwise": False, "layerwise_prefetch_layers": None},
    )

    with patch.object(config_contract, "resolve_backend") as resolve:
        config_contract.validate_layerwise_configuration(
            config,
            None,
            use_layerwise=False,
        )

    resolve.assert_not_called()


@pytest.mark.parametrize(
    "extra_config",
    [
        {},
        {"layerwise_prefetch_layers": None},
        {"layerwise_prefetch_layers": "invalid"},
        {"layerwise_prefetch_layers": "+1"},
    ],
    ids=["default", "null-is-ignored", "invalid-is-ignored", "signed-value-is-ignored"],
)
def test_bulk_worker_ignores_layerwise_prefetch_settings(extra_config):
    worker = _make_worker_for_prefetch_defaults(
        gva=False,
        num_layers=12,
        extra_config=extra_config,
    )
    worker.use_layerwise = False

    worker._init_layerwise_config()

    assert worker.num_prefetch_layers == 2


def test_bulk_memcache_worker_ignores_signed_prefetch_value():
    config, _ = _make_config(
        backend="memcache",
        data_plane="gva",
        extra_config={"layerwise_prefetch_layers": "+1"},
    )
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.num_layers = 12
    worker.num_kv_cache_groups = 1
    worker.kv_cache_config = None
    worker.pp_size = 1
    worker.hf_config = SimpleNamespace(num_hidden_layers=12)
    worker.backend_name = "memcache"
    worker.use_hybrid = False
    worker.use_layerwise = False
    worker.cacheable_group_ids = [0]
    worker.original_block_size = [16]
    worker.model_name = "test-model"
    worker.grouped_block_size = [16]
    worker._extra_config = dict(config.kv_transfer_config.kv_connector_extra_config)
    worker._extra_config["backend"] = "memcache"
    backend_class = SimpleNamespace(
        layerwise_data_plane="gva",
        bind_layerwise_keys=Mock(return_value=None),
    )

    with (
        patch.object(pool_worker, "get_backend_class", return_value=backend_class),
        patch.object(pool_worker, "make_data_plane"),
        patch.object(pool_worker.threading, "Thread"),
        patch.object(LayerwiseKVPoolWorker.__base__, "_init_kv_transfer_config", return_value=None),
    ):
        worker._init_kv_transfer_config(
            config,
            config.kv_transfer_config.kv_connector_extra_config,
            False,
            None,
        )

    assert worker.use_layerwise is False
    assert worker.use_block_key_layerwise is False
    assert worker.use_layerwise_transfer is False

    worker._init_layerwise_config()

    assert worker.num_prefetch_layers == 2


@pytest.mark.parametrize("value", [1, 3, "4"])
@pytest.mark.parametrize("gva", [False, True])
def test_explicit_prefetch_values_are_used_by_both_planes(gva, value):
    worker = _make_worker_for_prefetch_defaults(
        gva=gva,
        num_layers=12,
        extra_config={
            "layerwise_prefetch_layers": value,
            "layerwise_num_shared_buffers": 2,
        },
    )

    worker._init_layerwise_config()

    assert worker.num_prefetch_layers == int(value)


@pytest.mark.parametrize(
    ("num_layers", "total_layers", "pp_layer_offset", "extra_config", "expected"),
    [
        (4, 16, 8, {}, 4),
        (12, 24, 12, {}, 8),
        (12, 24, 12, {"layerwise_prefetch_layers": "2"}, 2),
    ],
    ids=["stage-fallback-small", "stage-fallback-capped", "explicit-override"],
)
def test_gva_pp_stage_fallback_caps_prefetch_at_eight(
    num_layers,
    total_layers,
    pp_layer_offset,
    extra_config,
    expected,
):
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.use_layerwise = True
    worker.use_layerwise_transfer = True
    worker.num_layers = num_layers
    worker.num_kv_cache_groups = 1
    worker.kv_cache_config = None
    worker.pp_size = 2
    worker.pp_rank = 0
    worker.pp_layer_offset = pp_layer_offset
    worker.total_layers = total_layers
    worker.hf_config = SimpleNamespace(num_hidden_layers=num_layers)
    worker._extra_config = dict(extra_config)
    worker.has_shared_kv = False

    worker._init_layerwise_config()

    assert worker.num_prefetch_layers == expected


@pytest.mark.parametrize("use_layerwise", [False, True], ids=["bulk", "layerwise"])
@pytest.mark.parametrize(
    ("extra_config", "expected"),
    [({}, True), ({"discard_partial_chunks": False}, False)],
    ids=["default", "override-false"],
)
def test_scheduler_discard_partial_chunks_default_and_override(use_layerwise, extra_config, expected):
    config = _make_scheduler_config(extra_config=extra_config)
    scheduler = create_kv_pool_scheduler(
        config,
        use_layerwise=use_layerwise,
        kv_cache_config=make_resolved_cache_config(config),
    )

    assert scheduler._discard_partial_chunks is expected


@pytest.mark.parametrize("use_layerwise", [False, True], ids=["bulk", "layerwise"])
@pytest.mark.parametrize(
    ("extra_config", "discard"),
    [({}, True), ({"discard_partial_chunks": False}, False)],
    ids=["default", "override-false"],
)
def test_scheduler_discard_partial_chunks_propagation(use_layerwise, extra_config, discard):
    config = _make_scheduler_config(extra_config=extra_config)
    scheduler = create_kv_pool_scheduler(
        config,
        use_layerwise=use_layerwise,
        kv_cache_config=make_resolved_cache_config(config),
    )

    prompt_token_ids = list(range(20))
    granularity = scheduler.cache_transfer_granularity
    last_chunk = scheduler._get_last_chunk_tokens_num(prompt_token_ids)
    assert last_chunk == ((20 // granularity) * granularity if discard else 20)

    tracker = RequestTracker(req_id="r", token_len=20, allocated_block_ids=[])
    request = MagicMock(block_hashes=[b"h1"])
    with patch.object(ReqMeta, "from_request_tracker", return_value=MagicMock()) as from_tracker:
        meta = scheduler._build_req_meta(tracker, request, None, prompt_token_ids, None)

    assert meta is from_tracker.return_value
    from_tracker.assert_called_once()
    assert from_tracker.call_args.kwargs["discard_partial_chunks"] is discard


@pytest.mark.parametrize(
    ("backend", "data_plane", "extra_config", "error", "expect_resolve"),
    _RESOURCE_FAILURE_CASES,
)
def test_validation_failure_creates_no_transfer_resources(
    monkeypatch,
    backend,
    data_plane,
    extra_config,
    error,
    expect_resolve,
):
    config, resolver = _make_config(
        backend=backend,
        data_plane=data_plane,
        extra_config=extra_config,
    )
    resolve = Mock(wraps=resolver)
    monkeypatch.setattr(config_contract, "resolve_backend", resolve)
    worker = object.__new__(LayerwiseKVPoolWorker)

    with (
        patch.object(pool_worker.threading, "Thread") as thread_constructor,
        patch.object(pool_worker, "get_backend_class") as get_backend,
        patch.object(pool_worker, "make_data_plane") as make_plane,
        patch.object(pool_worker, "KVCacheStoreLayerSendingThread") as send_thread,
        patch.object(pool_worker, "KVCacheStoreLayerRecvingThread") as recv_thread,
        patch.object(LayerwiseKVPoolWorker, "wait_for_layer_load") as wait_for_load,
        pytest.raises(error),
    ):
        worker._init_kv_transfer_config(
            config,
            config.kv_transfer_config.kv_connector_extra_config,
            True,
            None,
        )

    thread_constructor.assert_not_called()
    get_backend.assert_not_called()
    make_plane.assert_not_called()
    send_thread.assert_not_called()
    recv_thread.assert_not_called()
    wait_for_load.assert_not_called()
    if expect_resolve:
        resolve.assert_called_once()
    else:
        resolve.assert_not_called()
