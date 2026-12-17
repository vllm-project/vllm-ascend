# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp QSA capability-gated execution paths."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp import capabilities
from vllm_ascend.models.qwen4_exp import qsa as ascend_qsa


def test_batch_invariance_requires_supported_model_and_schedule(monkeypatch):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen4MoeForConditionalGeneration"]),
            hf_text_config=SimpleNamespace(num_hidden_layers=40),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
    )
    monkeypatch.setattr(capabilities, "get_ascend_device_type", lambda: AscendDeviceType.A5)
    monkeypatch.setattr(capabilities.envs, "VLLM_BATCH_INVARIANT", False)
    assert not capabilities.use_batch_invariant_attention(config)
    monkeypatch.setattr(capabilities.envs, "VLLM_BATCH_INVARIANT", True)
    assert capabilities.use_batch_invariant_attention(config)
    for obj, field, value in (
        (config.model_config, "quantization", "fp8"),
        (config.model_config.hf_text_config, "num_hidden_layers", 8),
        (config.cache_config, "cache_dtype", "fp8"),
        (config.parallel_config, "prefill_context_parallel_size", 2),
        (config, "speculative_config", object()),
    ):
        with monkeypatch.context() as change:
            change.setattr(obj, field, value)
            assert not capabilities.use_batch_invariant_attention(config)


@pytest.mark.parametrize("available", [True, False])
def test_a2_qsa_requires_the_full_bundle(monkeypatch, available) -> None:
    monkeypatch.setattr(capabilities, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    monkeypatch.setattr(capabilities, "_QSA_KERNEL_BUNDLE_AVAILABLE", available)
    assert capabilities.use_qsa_hotpath.__wrapped__() is available


def _make_indexer() -> ascend_qsa.AscendQSAIndexer:
    indexer = object.__new__(ascend_qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compressed_key_cache = SimpleNamespace(kv_cache=torch.zeros(2, 128, 1, 128, dtype=torch.bfloat16))
    indexer.token_topk = 2048
    indexer.compress_ratio = 4
    return indexer


def _select_metadata() -> SimpleNamespace:
    return SimpleNamespace(
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        token_to_req=torch.zeros(1, dtype=torch.int64),
        logical_positions=torch.zeros(1, dtype=torch.int64),
        seq_lens=torch.ones(1, dtype=torch.int32),
        query_start_loc=torch.arange(2, dtype=torch.int32),
        num_actual_tokens=1,
    )


@pytest.mark.parametrize(("enabled", "expected"), [(True, 515), (False, 2051)])
def test_indexer_output_width_follows_hotpath_capability(monkeypatch, enabled, expected) -> None:
    monkeypatch.setattr(ascend_qsa, "use_qsa_hotpath", lambda: enabled)
    assert _make_indexer().output_width == expected


def test_main_kv_store_falls_back_without_hotpath(monkeypatch) -> None:
    key = torch.zeros(2, 1, 4)
    cache = torch.zeros(1, 2, 1, 4)
    check = ascend_qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store

    monkeypatch.setattr(ascend_qsa, "use_qsa_hotpath", lambda: False)
    assert not check(key, key, cache, 2, False)
    monkeypatch.setattr(ascend_qsa, "use_qsa_hotpath", lambda: True)
    assert check(key, key, cache, 2, False)
    assert check(key[:, 0], key[:, 0], cache, 2, False)


def test_select_always_uses_cann_lightning_v2(monkeypatch) -> None:
    sentinel = torch.zeros(1, 2051, dtype=torch.int32)
    calls: list[tuple] = []
    metadata = _select_metadata()

    def lightning(*args, **kwargs):
        calls.append(args)
        assert args[2] is metadata
        assert not kwargs
        return sentinel

    monkeypatch.setattr(ascend_qsa, "qsa_select_paged_tokens_lightning_v2", lightning)
    monkeypatch.setattr(ascend_qsa, "use_qsa_hotpath", lambda: False)
    result = _make_indexer()._select(torch.zeros(1, 4, 128), metadata, None)

    assert result is sentinel
    assert len(calls) == 1


def _make_impl() -> ascend_qsa.AscendQSAImpl:
    impl = object.__new__(ascend_qsa.AscendQSAImpl)
    impl.head_size = 2
    return impl


def test_impl_always_uses_cann_gbsa(monkeypatch) -> None:
    sentinel = torch.zeros(1, 2, 2)
    calls: list[tuple] = []
    logical_positions = torch.zeros(1, dtype=torch.int64)
    seq_lens = torch.ones(1, dtype=torch.int32)
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros(1, 515, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
    )
    kv_cache = (torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1, 2))
    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
    )
    output = torch.zeros(1, 2, 2)

    def gbsa(*args, **kwargs):
        calls.append(args)
        return sentinel

    monkeypatch.setattr(ascend_qsa, "qsa_gbsa_attention", gbsa)
    impl: Any = _make_impl()
    result = impl.forward(
        layer=layer,
        query=torch.zeros(1, 2, 2),
        kv_cache=kv_cache,
        attn_metadata=attn_metadata,
        output=output,
        token_to_req=torch.zeros(1, dtype=torch.int64),
        logical_positions=logical_positions,
        seq_lens=seq_lens,
    )

    assert result is sentinel
    assert len(calls) == 1
    torch.testing.assert_close(calls[0][6], logical_positions)
    assert calls[0][7] is seq_lens
