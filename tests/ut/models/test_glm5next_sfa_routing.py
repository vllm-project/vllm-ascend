# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import vllm.config as vllm_config_module

import vllm_ascend.attention.indexer_kpool as backend_module
import vllm_ascend.platform as platform
from vllm_ascend.attention import backend_selector
from vllm_ascend.attention.context_parallel.generic_dcp import validate_dcp_kv_interleave
from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
from vllm_ascend.device.hardware_profile import AttentionBackendFamily, DeviceAdaptorFamily
from vllm_ascend.utils import enable_sfa, enable_sfa_dcp, enable_sfa_dcp_replicated_indexer, model_uses_sfa_sparse


@pytest.mark.parametrize("kpool", [False, True])
@pytest.mark.parametrize("fp8_device", [False, True])
def test_sparse_models_select_shared_sfa(monkeypatch, kpool, fp8_device):
    config = SimpleNamespace(index_topk=2048)
    if kpool:
        config.index_kpool = 4
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=config))
    monkeypatch.setattr(
        vllm_config_module,
        "get_current_vllm_config",
        lambda: vllm_config,
    )
    monkeypatch.setattr(
        backend_selector,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(
            attention_backend_family=AttentionBackendFamily.STANDARD,
            device_adaptor_family=DeviceAdaptorFamily.FP8_OPTIMIZED if fp8_device else None,
        ),
    )
    monkeypatch.setattr(backend_selector, "_validate_fa3_backend", lambda *args: False)
    selector = SimpleNamespace(use_mla=True, use_sparse=enable_sfa(vllm_config), use_pcp=False)
    assert enable_sfa(vllm_config)
    assert model_uses_sfa_sparse(vllm_config.model_config) == (not kpool)
    assert platform.NPUPlatform.get_attn_backend_cls(None, selector) == "vllm_ascend.attention.sfa_v1.AscendSFABackend"


@pytest.mark.parametrize("has_index_topk, has_compress_ratios", [(False, False), (True, True)])
def test_kpool_without_sparse_main_attention_is_not_sfa(has_index_topk, has_compress_ratios):
    config = SimpleNamespace(index_kpool=4)
    if has_index_topk:
        config.index_topk = 2048
    if has_compress_ratios:
        config.compress_ratios = [4]
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=config),
        parallel_config=SimpleNamespace(decode_context_parallel_size=2, cp_kv_cache_interleave_size=32),
        cache_config=SimpleNamespace(block_size=128),
        kv_transfer_config=None,
    )
    assert not enable_sfa(vllm_config)
    assert not enable_sfa_dcp_replicated_indexer(vllm_config)
    validate_dcp_kv_interleave(vllm_config, vllm_config.cache_config.block_size)
    assert vllm_config.parallel_config.cp_kv_cache_interleave_size == 32


def test_outer_config_compression_excludes_sfa_dcp():
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=2048), hf_config=SimpleNamespace(compress_ratios=[4])
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=2),
    )
    assert not enable_sfa_dcp(vllm_config)
    assert not enable_sfa_dcp_replicated_indexer(vllm_config)


def test_kpool_unsupported_routes_fail_explicitly(monkeypatch):
    monkeypatch.setattr(
        backend_module,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(
            attention_backend_family=AttentionBackendFamily.COMPATIBILITY,
        ),
    )
    source = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            )
        )
    )
    with pytest.raises(NotImplementedError, match="requires Ascend"):
        Glm5NextKPoolIndexerBackend(source, qk_rope_head_dim=0)


def _indexer():
    backend = object.__new__(Glm5NextKPoolIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.topk_tokens, backend.index_kpool = 2048, 4
    return backend


def test_indexer_owns_pool_boundary_lengths():
    indexer = _indexer()
    assert indexer.topk_output_width == 2051
    torch.testing.assert_close(
        indexer.get_topk_lengths(torch.tensor([0, 2, 3, 2047, 2048, 2050, 4095])),
        torch.tensor([1, 3, 4, 2048, 2049, 2051, 2048]),
    )
