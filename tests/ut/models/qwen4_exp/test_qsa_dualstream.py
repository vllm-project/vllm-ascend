# SPDX-License-Identifier: Apache-2.0
"""Current QSA transaction tests (historical dualstream test-file name).

PR24537 replaced the old explicit stream fork with widened projection/shared
quantization. Verify its real current interfaces instead of removed helpers.
Device kernels are boundary mocks; these are not NPU numerical tests.
"""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import qsa


def make_indexer(*, skip_topk=False, pcp=False):
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    raw = SimpleNamespace(num_actual_tokens=2, pcp_context=object() if pcp else None)
    layer._metadata = Mock(return_value=(raw, raw))
    layer.skip_topk = skip_topk
    layer.index_n_heads, layer.index_kv_heads, layer.index_head_dim = 4, 1, 128
    layer._update_and_compress = Mock()
    layer._select = Mock(side_effect=lambda query, metadata, out, **kw: out)
    return layer, raw


@pytest.mark.parametrize("skip_topk", [False, True])
@pytest.mark.parametrize("pcp", [False, True])
def test_precomputed_projection_preserves_cache_update_and_mtp_reuse(skip_topk, pcp):
    layer, raw = make_indexer(skip_topk=skip_topk, pcp=pcp)
    layer.project_qk = Mock(side_effect=AssertionError("projection was duplicated"))
    hidden, positions = torch.zeros(4, 8), torch.arange(4)
    query, key = torch.zeros(4, 4, 128), torch.ones(4, 1, 128)
    out = torch.full((2, 3), 7, dtype=torch.int32)
    payload = torch.empty(4, 67, dtype=torch.int32) if pcp else None
    actual, _ = layer(hidden, positions, out, attn=None,
                      projected_index_query=query, projected_index_key=key,
                      indexer_pcp_payload=payload)
    assert actual is out
    layer.project_qk.assert_not_called()
    args = layer._update_and_compress.call_args.args
    rows = 4 if pcp else 2
    torch.testing.assert_close(args[0], key[:rows])
    torch.testing.assert_close(args[1], positions[:rows])
    assert args[2] is raw and args[3] is raw
    assert layer._update_and_compress.call_args.kwargs["pcp_payload"] is payload
    assert layer._select.call_count == int(not skip_topk)
    if not skip_topk:
        torch.testing.assert_close(layer._select.call_args.args[0], query[:2])


@pytest.mark.parametrize("missing", ["query", "key", "both"])
def test_incomplete_precomputed_pair_uses_single_normal_projection(missing):
    layer, _ = make_indexer()
    q, k = torch.zeros(2, 4, 128), torch.zeros(2, 1, 128)
    layer.project_qk = Mock(return_value=(q, k))
    hidden, positions = torch.zeros(4, 8), torch.arange(4)
    out = torch.zeros(2, 3, dtype=torch.int32)
    layer(hidden, positions, out, attn=None,
          projected_index_query=None if missing in ("query", "both") else q,
          projected_index_key=None if missing in ("key", "both") else k)
    layer.project_qk.assert_called_once()
    torch.testing.assert_close(layer.project_qk.call_args.args[0], hidden[:2])
    layer._update_and_compress.assert_called_once()


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("capture", [False, True])
def test_shared_transaction_projects_once_and_preserves_mtp_capture_fallback(
    monkeypatch, fused, separate, mtp, capture
):
    hidden, positions = torch.zeros(2, 8), torch.arange(2)
    output, gate = torch.zeros(2, 2, 4), torch.ones(2, 2, 4)
    prepared = object()
    projection = torch.zeros(2, 24)
    index_projection = torch.zeros(2, 8)
    layer = SimpleNamespace(
        fuse_indexer_projection=fused, use_fused_qsa_prepare=True,
        layer_name="mtp.layers.0" if mtp else "layers.0",
        qkv_proj=Mock(return_value=(projection, None)),
        indexer=SimpleNamespace(index_qk_proj=Mock(return_value=(index_projection, None))),
        _run_qsa=Mock(), _main_fused_norm_rope_eligible=Mock(return_value=True),
    )
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={layer.layer_name: layer}),
    )
    monkeypatch.setattr(qsa, "_resolve_layer_name", lambda name: name)
    prepare = Mock(return_value=prepared)
    monkeypatch.setattr(qsa, "prepare_qsa_dynamic_quant", prepare)
    monkeypatch.setattr(qsa, "can_fuse_qsa_separate_projection_prepare", lambda *_: separate)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capture)
    qsa._qsa_shared_dynamic_quant_with_output(hidden, positions, output, gate, layer.layer_name)
    layer._run_qsa.assert_called_once()
    kwargs = layer._run_qsa.call_args.kwargs
    assert kwargs["gate"] is gate
    if fused:
        prepare.assert_not_called()
        layer.qkv_proj.assert_called_once_with(hidden)
        assert kwargs["fused_projection"] is projection
        layer.indexer.index_qk_proj.assert_not_called()
    else:
        prepare.assert_called_once_with(layer.qkv_proj, hidden)
        layer.qkv_proj.assert_called_once_with(prepared)
        if separate and not (mtp and capture):
            layer.indexer.index_qk_proj.assert_called_once_with(prepared)
            assert kwargs["index_projection"] is index_projection
            assert kwargs["fused_projection"] is projection
        else:
            layer.indexer.index_qk_proj.assert_not_called()
            assert kwargs["qkv"] is projection
            assert kwargs["prepared_input"] is prepared
