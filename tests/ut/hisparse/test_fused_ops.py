# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""The fused HiSparse decode: what takes it, and what the Copy-SFA operator is called with."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.config import KVTransferConfig

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.hisparse import fused_ops
from vllm_ascend.hisparse.fused_ops import (
    C8_ROW_BYTES,
    LIM_CACHE_BLOCK_SIZE,
    LIM_TOPK,
    LIM_UNION_ROWS,
    AscendHiSparseLIMCopySFA,
    FusedPlan,
)

HISPARSE = {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"}
MOONCAKE = {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer"}
MULTI = {
    "kv_connector": "MultiConnector",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {"connectors": [HISPARSE, MOONCAKE]},
}
OTHER_CONNECTOR = KVTransferConfig(kv_connector="SharedStorageConnector", kv_role="kv_consumer")
# The devices the kernels run on, each with the dtype of the indexer KV they index.
DEVICES = [(AscendDeviceType.A3, "int8"), (AscendDeviceType.A5, "fp8")]
# A speculative config whose draft model keeps its own TopK, and one that shares the target's.
KEEPS_TOPK = NS(num_speculative_tokens=3)
SHARES_TOPK = NS(
    num_speculative_tokens=3,
    method="mtp",
    draft_model_config=NS(hf_config=NS(index_share_for_mtp_iteration=True)),
)
SHARES = dict(speculative_config=SHARES_TOPK)


def _config(dtype, **overrides):
    """A vLLM config the fused decode supports, with `overrides` replacing top-level fields."""
    fields = dict(
        model_config=NS(hf_text_config=NS(model_type="glm_moe_dsa", num_hidden_layers=78, hidden_size=6144)),
        kernel_config=NS(sparse_indexer_topk_backend="auto"),
        attention_config=NS(hisparse_config={}, indexer_kv_dtype=dtype),
        cache_config=NS(cache_dtype=dtype, block_size=LIM_CACHE_BLOCK_SIZE),
        kv_transfer_config=KVTransferConfig(**HISPARSE),
        parallel_config=NS(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
        ),
        speculative_config=KEEPS_TOPK,
    )
    return NS(**(fields | overrides))


def _impl(**overrides):
    """What a HiSparse SFA layer holds, as the kernels need it unless overridden."""
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8, impl.topk, impl.qk_rope_head_dim = True, LIM_TOPK, 64
    impl.__dict__.update(overrides)
    return impl


def _layer(impl=None, *, draft=False):
    """A HiSparse layer around `impl`, a fitting target one unless given."""
    return NS(hisparse_cache=NS(), impl=_impl() if impl is None else impl, is_draft_layer=draft)


def _cases(dtype):
    """The supported setups, then every change to one that must keep upstream's decode.

    Each is (id, config overrides, layers, what the reason must say; None when the decode is taken).
    """
    other = "fp8" if dtype == "int8" else "int8"
    parallel = NS(prefill_context_parallel_size=2, decode_context_parallel_size=1, pipeline_parallel_size=1)
    single, mtp = {"target": _layer()}, {"target": _layer(), "draft": _layer(draft=True)}
    return [
        # Supported. vLLM hands each sub-connector of a MultiConnector a config that lists only itself.
        *[
            (
                c["kv_connector"],
                dict(kv_transfer_config=KVTransferConfig(**c), speculative_config=SHARES_TOPK),
                mtp,
                None,
            )
            for c in (HISPARSE, MULTI, MOONCAKE)
        ],
        ("no_hisparse", dict(attention_config=NS(hisparse_config=None)), single, "HiSparse"),
        ("not_glm53", dict(model_config=NS(hf_text_config=NS(model_type="glm54"))), single, "GLM-5.3"),
        ("mx", dict(kernel_config=NS(sparse_indexer_topk_backend="flashinfer")), single, "native C8"),
        ("empty", {}, {}, "at least one HiSparse layer"),
        ("no_connector", dict(kv_transfer_config=None), single, "HiSparseConnector"),
        ("other_connector", dict(kv_transfer_config=OTHER_CONNECTOR), single, "HiSparseConnector"),
        ("context_parallel", dict(parallel_config=parallel), single, "PCP=DCP=PP=1"),
        ("cache_dtype", dict(cache_config=NS(cache_dtype=other, block_size=LIM_CACHE_BLOCK_SIZE)), single, "KV dtype"),
        ("indexer_dtype", dict(attention_config=NS(hisparse_config={}, indexer_kv_dtype=other)), single, "KV dtype"),
        ("block_size", dict(cache_config=NS(cache_dtype=dtype, block_size=16)), single, "block_size 128"),
        ("speculative_tokens", dict(speculative_config=NS(num_speculative_tokens=14)), single, "speculative tokens"),
        ("not_ascend_impl", SHARES, {"target": _layer(), "other": _layer(NS())}, "Ascend HiSparse SFA layer"),
        ("no_c8", SHARES, {"target": _layer(_impl(enable_sparse_sfa_c8=False))}, "C8 sparse SFA layer"),
        ("topk", SHARES, {"target": _layer(_impl(topk=1024))}, "TopK 2048"),
        ("rope_dim", SHARES, {"target": _layer(_impl(qk_rope_head_dim=32))}, "qk_rope_head_dim 64"),
        ("draft_keeps_topk", {}, mtp, "shares its TopK indices"),
        (
            "two_drafts",
            SHARES,
            {"draft": _layer(draft=True), "draft.1": _layer(draft=True)},
            "one HiSparse draft layer",
        ),
    ]


CASES = [
    pytest.param(device, dtype, overrides, layers, needs, id=f"{device.name}-{case}")
    for device, dtype in DEVICES
    for case, overrides, layers, needs in _cases(dtype)
]
# A device without the kernels keeps upstream's decode, whatever the config says.
CASES.append(pytest.param(AscendDeviceType.A2, "int8", {}, {"target": _layer()}, "an A3 or A5 device", id="A2"))

# One decode step: two tokens of two requests, over pages of packed 656-byte C8 rows.
_TOKENS, _REQUESTS, _PAGES = 2, 2, 2
_PAGE = (LIM_CACHE_BLOCK_SIZE, 1, C8_ROW_BYTES)

# What the compiled Copy-SFA operator is called with: every argument by keyword, tensors by shape.
_COPY_SFA_ARGS = {
    "query": (_TOKENS, 1, 512),
    "query_rope": (_TOKENS, 1, 64),
    "hbm_kv_bytes": (_PAGES, *_PAGE),
    "dram_kv_bytes": (_PAGES, *_PAGE),
    "source_block_table": (_REQUESTS, 4),
    "resident_block_table": (_REQUESTS, 4),
    "hot_block_table": (_REQUESTS, 4),
    "actual_seq_lengths_query": (_REQUESTS,),
    "actual_seq_lengths_key": (_REQUESTS,),
    "is_first_fill": (_REQUESTS,),
    "topk_src_ids": (_TOKENS, 1, LIM_TOPK),
    "topk_dst_slots": (_TOKENS, 1, LIM_TOPK),
    "topk_miss_counts": (_TOKENS,),
    "copy_src_ids": (_REQUESTS, 1, LIM_UNION_ROWS),
    "copy_dst_slots": (_REQUESTS, 1, LIM_UNION_ROWS),
    "copy_counts": (_REQUESTS,),
    "scale_value": 0.125,
    "resident_block_null_value": 0,
}


def _adapter():
    """A Copy-SFA adapter on the CPU with room for more than one step, its two operators replaced."""
    operator = Mock(return_value=torch.zeros(_TOKENS, 1, 512))
    host_view = Mock(return_value=torch.zeros(_PAGES, *_PAGE, dtype=torch.int8))
    ops = AscendHiSparseLIMCopySFA(device=torch.device("cpu"), max_num_reqs=_REQUESTS + 1, max_rows=_TOKENS + 2)
    ops._native = NS(
        hisparse_fused_scatter_copy_quant_sparse_flash_attention=operator,
        hisparse_mapped_host_view=host_view,
    )
    return ops, host_view, operator


def _decode_step():
    """One decode step: two tokens of two requests, each with a page in the hot cache and in the host pool."""
    int32 = torch.int32
    plan = FusedPlan(
        num_decode_tokens=_TOKENS,
        num_prefill_tokens=0,
        num_decodes=_REQUESTS,
        block_size=LIM_CACHE_BLOCK_SIZE,
        shared_rows=slice(0, _TOKENS),
        num_valid_rows=torch.tensor([_REQUESTS], dtype=int32),
        copy_is_first_fill=torch.zeros(_REQUESTS, dtype=int32),
        query_ends=torch.arange(1, _REQUESTS + 1, dtype=int32),
        seq_lens=torch.full((_REQUESTS,), LIM_CACHE_BLOCK_SIZE, dtype=int32),
        source_table=torch.zeros(_REQUESTS, 4, dtype=int32),
        resident_table=torch.zeros(_REQUESTS, 4, dtype=int32),
        hot_table=torch.zeros(_REQUESTS, 4, dtype=int32),
    )
    rows = (LIM_CACHE_BLOCK_SIZE, C8_ROW_BYTES)
    cache = NS(
        runtime=NS(
            hot=NS(block_size=LIM_CACHE_BLOCK_SIZE, attention_cache=torch.zeros(_PAGES, *rows, dtype=torch.int8)),
            host_cache=torch.zeros(_PAGES * LIM_CACHE_BLOCK_SIZE, C8_ROW_BYTES, dtype=torch.int8),
            cache_ops=NS(host_mapping=Mock(address_of=Mock(return_value=0))),
        )
    )
    return plan, cache, torch.zeros(_TOKENS, 1, 512), torch.zeros(_TOKENS, 1, 64)


@pytest.fixture(autouse=True)
def _unsettled(monkeypatch):
    """A worker settles the decision once: every case starts and ends with it unsettled."""
    monkeypatch.setenv("GLM53_FI_FUSED_D", "1")
    fused_ops._decode_reason = fused_ops._UNRESOLVED
    yield
    fused_ops._decode_reason = fused_ops._UNRESOLVED


@pytest.mark.parametrize("device, dtype, overrides, layers, needs", CASES)
def test_fused_decode(device, dtype, overrides, layers, needs, monkeypatch):
    """Only what the kernels fit takes the fused decode, and Copy-SFA is called as the operator takes it."""
    monkeypatch.setattr(fused_ops, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    reason = fused_ops.resolve_fused_decode(_config(dtype, **overrides), layers)
    assert fused_ops.fused_decode_enabled() == (needs is None)
    impls = [layer.impl for layer in layers.values() if isinstance(layer.impl, AscendHiSparseImpl)]
    assert all(impl._fused_enabled == (needs is None) for impl in impls)
    if needs is not None:
        assert needs in reason
        return

    # Taken: the operator is given this step's rows of the LIM results, by keyword and in its shapes.
    monkeypatch.setattr(fused_ops, "_stream_capturing", lambda: False)
    ops, host_view, operator = _adapter()
    plan, cache, query, query_rope = _decode_step()
    assert ops.copy_sfa(plan, cache, query, query_rope, 0.125) is operator.return_value
    assert host_view.call_args.args[1] == 0  # the device address of the registered host pool
    given = {
        name: tuple(value.shape) if isinstance(value, torch.Tensor) else value
        for name, value in operator.call_args.kwargs.items()
    }
    assert given == _COPY_SFA_ARGS


@pytest.mark.parametrize(
    "flag, backend, model, c4, expected",
    [
        ("0", "auto", "glm_moe_dsa", False, (False, False)),
        ("0", "flashinfer", "glm_moe_dsa", False, (True, False)),
        ("0", "flashinfer", "glm54", False, (False, False)),
        ("1", "auto", "glm_moe_dsa", True, (False, True)),
        ("1", "auto", "glm_moe_dsa", False, (True, False)),
    ],
)
def test_draft_c8_override(flag, backend, model, c4, expected, monkeypatch):
    """Only enable the FP8 draft override for eligible MX or fused decode, preserving explicit C4."""
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend, AscendSFAIndexerBackend

    monkeypatch.setenv("GLM53_FI_FUSED_D", flag)
    monkeypatch.setattr(fused_ops, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(AscendSFAIndexerBackend, "_resolve_cache_quantization", lambda self, cfg: (False, c4))
    monkeypatch.setattr(AscendHiSparseIndexerBackend, "_uses_c8_cache", lambda self, cfg: True)
    config = _config("fp8")
    config.kernel_config.sparse_indexer_topk_backend = backend
    config.model_config.hf_text_config.model_type = model
    indexer = AscendHiSparseIndexerBackend.__new__(AscendHiSparseIndexerBackend)
    assert indexer._resolve_cache_quantization(config) == expected


@pytest.mark.parametrize("flag", [None, "0"])
def test_fused_decode_requires_opt_in(flag, monkeypatch):
    if flag is None:
        monkeypatch.delenv("GLM53_FI_FUSED_D")
    else:
        monkeypatch.setenv("GLM53_FI_FUSED_D", flag)
    assert "GLM53_FI_FUSED_D=1" in fused_ops.resolve_fused_decode(_config("fp8"), {"target": _layer()})
    assert not fused_ops.fused_decode_enabled()


@pytest.mark.parametrize("explicit", [None, False, True])
@pytest.mark.parametrize("option", ["hisparse_shared_urma", "enable_hisparse_urma_prefetch"])
def test_fused_pd_urma_selection(option, explicit, monkeypatch):
    monkeypatch.setattr(fused_ops, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    hisparse = {**HISPARSE, "kv_connector_extra_config": {}}
    mooncake = {**MOONCAKE, "kv_connector_extra_config": {"transfer_backend": "memfabric"}}
    if explicit is not None:
        connector = mooncake if option == "hisparse_shared_urma" else hisparse
        connector["kv_connector_extra_config"][option] = explicit
    transfer = KVTransferConfig(**{**MULTI, "kv_connector_extra_config": {"connectors": [hisparse, mooncake]}})
    config = _config("fp8", kv_transfer_config=transfer)
    assert fused_ops.fused_ops_enabled(config) is (explicit is not True)
    if explicit is True:
        assert "URMA" in fused_ops.fused_ops_unsupported_reason(config)


def test_fused_group_profiles_once_and_invalidates_views_on_rebind(monkeypatch):
    from vllm_ascend.hisparse import backend

    monkeypatch.setattr(fused_ops, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    profile = Mock()
    monkeypatch.setattr(fused_ops, "create_fused_ops", profile)
    group = NS()
    layers = {"leader": _layer(), "follower": _layer()}
    for layer in layers.values():
        storage = torch.zeros((_PAGES, LIM_CACHE_BLOCK_SIZE, C8_ROW_BYTES), dtype=torch.int8)
        layer.hisparse_cache.runtime = NS(
            hot=NS(cache=storage, attention_cache=storage, block_size=LIM_CACHE_BLOCK_SIZE),
            registered_host_pool=NS(_hisparse_registration=NS()),
            index_group=group,
            kv_dtype=torch.float8_e4m3fn,
            max_swap_rows=4,
            device=torch.device("cpu"),
        )
    group.leader = layers["leader"].hisparse_cache.runtime
    group.followers = [layers["follower"].hisparse_cache.runtime]
    backend.prepare_hisparse_workspaces(layers, vllm_config=_config("fp8"))
    profile.assert_called_once_with(runtime=group.leader, leader_ops=None)
    impl = backend.AscendHiSparseBackend()
    for _ in range(2):
        for layer in layers.values():
            runtime = layer.hisparse_cache.runtime
            runtime.cache_ops = impl.create_cache_ops(runtime)
            assert runtime.cache_ops.workspace is None
            assert runtime.cache_ops.fused is profile.return_value
    assert profile.return_value.on_rebind.call_count == 2
