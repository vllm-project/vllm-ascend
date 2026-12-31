# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""The fused HiSparse decode decides on its own whether a vLLM config and its layers can take it."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.hisparse import backend, fused_ops
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.fused_ops import (
    fused_decode_enabled,
    fused_decode_unsupported_reason,
    fused_ops_enabled,
    fused_ops_unsupported_reason,
    resolve_fused_decode,
)

HISPARSE = {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"}
MOONCAKE = {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer"}
MULTI = {
    "kv_connector": "MultiConnector",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {"connectors": [HISPARSE, MOONCAKE]},
}
# What an MTP draft model declares when its layers reuse the target's TopK indices.
SHARES_TOPK = SimpleNamespace(
    num_speculative_tokens=3,
    method="mtp",
    draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(index_share_for_mtp_iteration=True)),
)


def _config(dtype: str = "int8", connector: dict | None = None, **overrides) -> SimpleNamespace:
    """A vLLM config the fused decode supports, with `overrides` replacing top-level fields."""
    fields = dict(
        attention_config=SimpleNamespace(hisparse_config={}, indexer_kv_dtype=dtype),
        cache_config=SimpleNamespace(cache_dtype=dtype, block_size=128),
        kv_transfer_config=KVTransferConfig(**(connector if connector is not None else HISPARSE)),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    return SimpleNamespace(**(fields | overrides))


@pytest.fixture(params=[(AscendDeviceType.A3, "int8"), (AscendDeviceType.A5, "fp8")], ids=["A3", "A5"])
def dtype(request):
    """Run on a device that has the fused kernels, and return its QLIH dtype."""
    device, qlih_dtype = request.param
    with patch.object(fused_ops, "get_current_hardware_profile", return_value=get_hardware_profile(device)):
        yield qlih_dtype


@pytest.mark.parametrize("connector", [HISPARSE, MULTI, MOONCAKE], ids=["direct", "multi", "sub_connector"])
def test_supported_config_takes_the_fused_path(dtype, connector):
    # vLLM hands each sub-connector of a MultiConnector a config that lists only itself.
    assert fused_ops_unsupported_reason(_config(dtype, connector)) is None
    assert fused_ops_enabled(_config(dtype, connector))


def test_speculative_tokens_are_capped_at_13(dtype):
    for tokens, enabled in ((13, True), (14, False)):
        config = _config(dtype, speculative_config=SimpleNamespace(num_speculative_tokens=tokens))
        assert fused_ops_enabled(config) is enabled, tokens
    assert fused_ops_enabled(_config(dtype, speculative_config=None))


def test_other_devices_keep_the_default_path():
    profile = get_hardware_profile(AscendDeviceType.A2)
    with patch.object(fused_ops, "get_current_hardware_profile", return_value=profile):
        assert fused_ops_unsupported_reason(_config()) == "an A3 or A5 device"


def test_unsupported_fields_keep_the_default_path(dtype):
    parallel = dict(prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1)
    other = "fp8" if dtype == "int8" else "int8"
    cases = [
        (dict(attention_config=SimpleNamespace(hisparse_config=None, indexer_kv_dtype=dtype)), "HiSparse"),
        (dict(kv_transfer_config=None), "HiSparseConnector"),
        (
            dict(kv_transfer_config=KVTransferConfig(kv_connector="SharedStorageConnector", kv_role="kv_consumer")),
            "HiSparseConnector",
        ),
        (dict(parallel_config=SimpleNamespace(**(parallel | dict(prefill_context_parallel_size=2)))), "PCP=DCP=PP=1"),
        (dict(parallel_config=SimpleNamespace(**(parallel | dict(decode_context_parallel_size=2)))), "PCP=DCP=PP=1"),
        (dict(parallel_config=SimpleNamespace(**(parallel | dict(pipeline_parallel_size=2)))), "PCP=DCP=PP=1"),
        (dict(cache_config=SimpleNamespace(cache_dtype=other)), "kv cache and indexer KV dtype"),
        (
            dict(attention_config=SimpleNamespace(hisparse_config={}, indexer_kv_dtype=other)),
            "kv cache and indexer KV dtype",
        ),
        (dict(speculative_config=SimpleNamespace(num_speculative_tokens=14)), "at most 13 speculative tokens"),
        (dict(cache_config=SimpleNamespace(cache_dtype=dtype, block_size=16)), "block_size 128"),
    ]
    for overrides, reason in cases:
        assert reason in fused_ops_unsupported_reason(_config(dtype, **overrides)), overrides
        assert not fused_ops_enabled(_config(dtype, **overrides))


def test_the_decision_comes_from_the_current_vllm_config(dtype):
    with patch.object(fused_ops, "get_current_vllm_config_or_none", return_value=_config(dtype)):
        assert fused_ops_enabled()
    with (
        patch.object(fused_ops, "get_current_vllm_config_or_none", return_value=None),
        patch("vllm_ascend.ascend_config._INIT_VLLM_CONFIG", None),
    ):
        assert not fused_ops_enabled()


def test_an_automatic_block_size_may_still_end_up_at_128(dtype):
    # vLLM fixes the automatic block size after memory profiling, later than this gate.
    config = _config(dtype, cache_config=SimpleNamespace(cache_dtype=dtype, block_size=None))
    assert fused_ops_enabled(config)


def _impl(**overrides) -> AscendHiSparseImpl:
    """An SFA layer the fused kernels fit, without building a model around it."""
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8, impl.topk, impl.qk_rope_head_dim, impl._fused_enabled = True, 2048, 64, True
    for name, value in overrides.items():
        setattr(impl, name, value)
    return impl


def _layer(impl: Any = None, *, draft: bool = False, runtime: Any = None) -> SimpleNamespace:
    return SimpleNamespace(hisparse_cache=SimpleNamespace(runtime=runtime), impl=impl, is_draft_layer=draft)


@pytest.mark.parametrize(
    "field, value, reason",
    [
        (None, None, "an Ascend HiSparse SFA layer"),
        ("enable_sparse_sfa_c8", False, "a C8 sparse SFA layer"),
        ("topk", 1024, "TopK 2048"),
        ("qk_rope_head_dim", 32, "qk_rope_head_dim 64"),
    ],
    ids=["not_an_ascend_layer", "not_c8", "topk", "rope"],
)
def test_a_layer_the_kernels_do_not_fit_keeps_every_layer_on_the_default_decode(dtype, field, value, reason):
    fitting = _impl()
    unfit = SimpleNamespace() if field is None else _impl(**{field: value})
    layers = {"target": _layer(fitting), "other": _layer(unfit)}
    assert fused_decode_enabled(_config(dtype))  # The config alone knows nothing about layers.

    assert resolve_fused_decode(_config(dtype), layers) == reason
    assert not fitting._fused_enabled
    assert fused_decode_unsupported_reason() == reason
    assert not fused_decode_enabled()


def test_a_draft_model_that_keeps_its_own_topk_keeps_the_default_decode(dtype):
    layers = {"target": _layer(_impl()), "draft": _layer(_impl(), draft=True)}
    assert resolve_fused_decode(_config(dtype, speculative_config=SHARES_TOPK), layers) is None
    reason = "a draft model that shares its TopK indices"
    assert resolve_fused_decode(_config(dtype), layers) == reason
    assert resolve_fused_decode(_config(dtype, speculative_config=None), layers) == reason


def test_more_than_one_draft_layer_keeps_the_default_decode(dtype):
    layers = {name: _layer(_impl(), draft=True) for name in ("mtp.0", "mtp.1")}
    assert resolve_fused_decode(_config(dtype, speculative_config=SHARES_TOPK), layers) == "one HiSparse draft layer"


def test_memory_profiling_follows_the_settled_decision(dtype):
    leader = SimpleNamespace(device=torch.device("cpu"))
    leader.index_group = SimpleNamespace(leader=leader, followers=[])
    layers = {"target": _layer(_impl(), runtime=leader)}
    with (
        patch("vllm.v1.worker.workspace.current_workspace_manager", return_value=WorkspaceManager(torch.device("cpu"))),
        patch("vllm_ascend.hisparse.urma_group.prepare_urma_descriptor_banks"),
        patch.object(backend, "get_aux_stream", return_value=object()),
        patch.object(backend, "_allocate_resolver_workspace", return_value=object()) as allocate,
        patch.object(backend, "_allocate_attention_lengths", return_value=None),
        patch.object(fused_ops, "create_fused_ops", return_value=object()) as create_fused,
    ):
        backend.prepare_hisparse_workspaces(layers, vllm_config=_config(dtype))
        create_fused.assert_called_once_with(runtime=leader, leader_ops=None)
        allocate.assert_not_called()
        assert leader._ascend_profiled_cache_ops[0] is None

        # A follower of the same index group shares the profiled workspace.
        follower = SimpleNamespace(index_group=leader.index_group)
        layers["other"] = _layer(_impl(topk=1024), runtime=follower)
        backend.prepare_hisparse_workspaces(layers, vllm_config=_config(dtype))
        create_fused.assert_called_once()
        allocate.assert_called_once_with(leader)
        assert follower._ascend_profiled_cache_ops == (allocate.return_value, None)


def test_binding_the_caches_again_keeps_the_groups_state_and_resets_it_for_rebinding(monkeypatch):
    """Upstream may initialize the KV caches more than once at startup. Its runner rebinds the fused decode after."""
    monkeypatch.setattr(fused_ops, "_decode_reason", None)
    pages = lambda count: torch.empty((count, 128, C8_ROW_BYTES), dtype=torch.int8)
    lengths = lambda: (None, torch.empty(1, dtype=torch.int32))
    state = fused_ops.AscendHiSparseFusedOps.__new__(fused_ops.AscendHiSparseFusedOps)
    leader = SimpleNamespace(
        index_group=SimpleNamespace(followers=[], _ascend_profiled_fused=state),
        kv_dtype=torch.int8,
        registered_host_pool=SimpleNamespace(_hisparse_registration=object()),
        hot=SimpleNamespace(cache=pages(2), attention_cache=pages(4), block_size=128),
        _ascend_profiled_cache_ops=(None, lengths()),
    )
    leader.index_group.leader = leader
    create = backend.AscendHiSparseBackend().create_cache_ops

    # Views of the caches being replaced must not outlive them.
    stale = state.qlih_fe = Mock()
    state.mtp, state._host_views = object(), {"kv": object()}
    state._group_plan = state._plan_context = object()
    leader.cache_ops = create(leader)
    assert leader.cache_ops.fused is state
    stale.invalidate.assert_called_once_with()
    assert state.qlih_fe is state.mtp is None
    assert state._group_plan is state._plan_context is None
    assert not state._host_views

    # From here the runner's rebinding owns the state: a follower takes it as it is.
    state.qlih_fe = rebound = object()
    follower = SimpleNamespace(**vars(leader), _ascend_profiled_cache_ops=(None, lengths()))
    assert create(follower).fused is state
    assert state.qlih_fe is rebound
