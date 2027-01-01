# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for GLM-5.3 backend selection and kernel contracts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.device_op import A5DeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.models.glm5 import indexer, sfa
from vllm_ascend.models.glm5.indexer import Glm53MXIndexerBackend
from vllm_ascend.models.glm5.qsfa import supports_qsfa
from vllm_ascend.models.glm5.sfa import Glm53SFABackend

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def config(monkeypatch):
    hf = SimpleNamespace(
        model_type="glm_moe_dsa",
        num_hidden_layers=78,
        hidden_size=6144,
        num_attention_heads=64,
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=192,
        index_topk=2048,
    )
    ascend = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))
    monkeypatch.setattr("vllm_ascend.ascend_config.get_ascend_config", lambda: ascend)
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=hf, enforce_eager=True, enable_sleep_mode=False, dtype=torch.bfloat16
        ),
        lora_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, decode_context_parallel_size=1, prefill_context_parallel_size=8
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        attention_config=SimpleNamespace(indexer_kv_dtype="fp8", hisparse_config=None, backend_per_kind={}),
        kernel_config=SimpleNamespace(sparse_indexer_topk_backend="auto"),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=False),
    )


@pytest.mark.parametrize("model_type", ["kimi_k31", "deepseek_v32", "glm_loop_text", "glm_moe_dsa"])
def test_backend_selection_is_opt_in_and_model_scoped(config, model_type, monkeypatch):
    # Use identical dimensions to exercise the model gate independently.
    config.model_config.hf_text_config.model_type = model_type
    probe = Mock()
    monkeypatch.setattr(A5DeviceAdaptor, "_check_flashinfer_indexer", probe)
    select = A5DeviceAdaptor.get_sparse_mla_backends
    assert select(config) == (None, None)
    config.attention_config.backend_per_kind["mla_attention"] = SimpleNamespace(name="FLASHINFER_MLA_SPARSE")
    target = model_type == "glm_moe_dsa"
    assert select(config) == ((Glm53SFABackend if target else None), None)
    assert supports_qsfa(config, 128) == target
    probe.assert_not_called()
    config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    assert BaseDeviceAdaptor.get_sparse_mla_backends(config) == (None, None)
    for consumer in (False, True):
        config.kv_transfer_config.is_kv_consumer = consumer
        expected = (Glm53SFABackend, Glm53MXIndexerBackend) if target else (None, None)
        assert select(config) == expected
    assert not supports_qsfa(config, 128)
    config.attention_config.backend_per_kind.clear()
    assert select(config) == (None, Glm53MXIndexerBackend if target else None)
    if not target:
        probe.assert_not_called()


@pytest.mark.parametrize("use_sfa", [False, True])
@pytest.mark.parametrize("use_mx", [False, True])
def test_hisparse_keeps_native_residency_with_optional_mx(config, monkeypatch, use_sfa, use_mx):
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerMetadataBuilder
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadataBuilder
    from vllm_ascend.models.glm5.hisparse import Glm53HiSparseSFABackend

    config.kv_transfer_config.is_kv_consumer = True
    config.parallel_config.prefill_context_parallel_size = 1
    config.attention_config.hisparse_config = SimpleNamespace(device_buffer_size=14336)
    config.model_config.enforce_eager = False
    config.compilation_config = SimpleNamespace(cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"))
    if use_sfa:
        config.attention_config.backend_per_kind["mla_attention"] = SimpleNamespace(name="FLASHINFER_MLA_SPARSE")
    if use_mx:
        config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    probe = Mock()
    monkeypatch.setattr(A5DeviceAdaptor, "_check_flashinfer_indexer", probe)
    attention, index = A5DeviceAdaptor.get_sparse_mla_backends(config)
    assert attention is (Glm53HiSparseSFABackend if use_sfa else None)
    assert index is (indexer.Glm53HiSparseMXIndexerBackend if use_mx else None)
    assert probe.call_count == int(use_mx)
    if use_sfa:
        assert attention.get_builder_cls() is AscendHiSparseMetadataBuilder
        impl = attention.get_impl_cls()
        assert issubclass(impl, AscendHiSparseImpl)
        assert impl._sfa_preprocess_prolog_v3 is AscendHiSparseImpl._sfa_preprocess_prolog_v3
        assert (
            impl._execute_sparse_flash_attention_process is AscendHiSparseImpl._execute_sparse_flash_attention_process
        )
        assert impl._process_weights_for_fused_prolog_v3 is sfa.Glm53SFAImpl._process_weights_for_fused_prolog_v3
    if use_mx:
        assert issubclass(index.get_builder_cls(), AscendHiSparseIndexerMetadataBuilder)
        assert index.write_cache is Glm53MXIndexerBackend.write_cache


def test_hisparse_does_not_enable_separate_sparse_kv_offload(config, monkeypatch):
    config.attention_config.hisparse_config = SimpleNamespace()
    config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    ascend = SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=True))
    monkeypatch.setattr("vllm_ascend.ascend_config.get_ascend_config", lambda: ascend)
    with pytest.raises(ValueError, match="sparse KV offload"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)


def test_mx_requires_consistent_cache_and_parallel_layout(config):
    config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    config.attention_config.indexer_kv_dtype = "int8"
    with pytest.raises(ValueError, match="indexer_kv_dtype=fp8"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)
    config.attention_config.indexer_kv_dtype = "fp8"
    config.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP1"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)
    config.parallel_config.decode_context_parallel_size = 1
    config.model_config.enable_sleep_mode = True
    with pytest.raises(ValueError, match="sleep mode"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)


def test_mx_requires_strided_page_writer(config, monkeypatch):
    config.kernel_config.sparse_indexer_topk_backend = "flashinfer"
    monkeypatch.setattr("vllm_ascend.device.device_op.HAS_TRITON", False)
    A5DeviceAdaptor._check_flashinfer_indexer.cache_clear()
    with pytest.raises(RuntimeError, match="Triton"):
        A5DeviceAdaptor.get_sparse_mla_backends(config)
