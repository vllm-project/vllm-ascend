# SPDX-License-Identifier: Apache-2.0
"""Qwen QSA owner, model-local cache routing and mixed prefill/decode on CPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import c8_formats, qsa
from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan
from vllm_ascend.models.qwen4_exp.cache_config import QSAMXFP4Spec


@pytest.mark.parametrize("prefix", ["model.layers.3.self_attn", "mtp.layers.48.self_attn"])
@pytest.mark.parametrize("role", [None, "kv_producer", "kv_consumer"])
def test_c4_owner_uses_union_for_prefill_and_packed_indexer(monkeypatch, prefix, role):
    cache_config = SimpleNamespace(cache_dtype="mxfp4", kv_cache_dtype_skip_layers=[], block_size=128)
    config = SimpleNamespace(
        cache_config=cache_config,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=SimpleNamespace(kv_role=role) if role else None,
    )
    recipe_prefix = prefix.replace("model.layers.", "model.language_model.layers.")
    recipe = {
        f"{recipe_prefix}.quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL",
        f"{recipe_prefix}.indexer.quant_type": "QK_MXFP4_DYNAMIC",
    }

    def construct(owner, *, vllm_config, **kwargs):
        torch.nn.Module.__init__(owner)
        assert vllm_config.cache_config.cache_dtype == "auto"
        owner.indexer = SimpleNamespace(
            index_head_dim=128, raw_key_cache=SimpleNamespace(), compressed_key_cache=SimpleNamespace()
        )
        owner.indexer.configure_cache_format = lambda fmt: qsa.AscendQSAIndexer.configure_cache_format(
            owner.indexer, fmt
        )
        owner.impl = SimpleNamespace()
        owner.num_kv_heads, owner.head_dim = 2, 256

    monkeypatch.setattr(qsa, "validate_qsa_format_hardware_support", lambda *args: None)
    monkeypatch.setattr(qsa, "share_topk_buffer", lambda owner: None)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "process_weights_after_loading", lambda owner: None)
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", construct)
    owner = qsa.AscendQwen4ExpQSAAttention(
        vllm_config=config,
        config=SimpleNamespace(head_dim=256),
        quant_config=SimpleNamespace(quant_description=recipe),
        prefix=prefix,
        layer_id=3,
    )
    assert owner.kv_cache_dtype == owner.impl.kv_cache_dtype == cache_config.cache_dtype == "mxfp4"
    assert owner.indexer.compressed_key_cache.dtype == torch.uint8
    assert owner.indexer.compressed_key_cache.head_size == 68
    spec = owner.get_kv_cache_spec(config)
    assert isinstance(spec, QSAMXFP4Spec)
    builder = object.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = spec
    builder.vllm_config = config
    assert builder.uses_prefill_union()
    assert spec.state_content_bytes == 2 * (128 + 8)
    assert owner.attn.v_cache_scale.shape == (512,)
    assert (owner.attn.v_cache_scale == 255).all()  # Both target and MTP are calibrated.
    with pytest.raises(ValueError, match="fa_v.scale"):
        owner.process_weights_after_loading()


def test_a3_rejects_explicit_mxfp4_before_allocating_weights(monkeypatch):
    monkeypatch.setattr(
        c8_formats, "get_current_hardware_profile", lambda: SimpleNamespace(supports_weight_format=lambda fmt: False)
    )
    construct = Mock(side_effect=AssertionError("base constructor must not allocate C4 weights"))
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", construct)
    cfg = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="mxfp4", kv_cache_dtype_skip_layers=[]))
    prefix = "model.layers.3.self_attn"
    quant = SimpleNamespace(quant_description={f"{prefix}.quant_type": "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL"})
    with pytest.raises(ValueError, match="Ascend 950"):
        qsa.AscendQwen4ExpQSAAttention(vllm_config=cfg, config=None, layer_id=3, prefix=prefix, quant_config=quant)
    construct.assert_not_called()


def test_mixed_batch_keeps_decode_on_original_packed_pages(monkeypatch):
    impl = qsa.AscendQSAImpl(4, 256, 0.0625, 1, "mxfp4")
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros(3, 515, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
    )
    q = torch.zeros(3, 4, 256, dtype=torch.bfloat16)
    out = torch.zeros_like(q)
    src_table = torch.tensor([[2], [4]], dtype=torch.int32)
    remapped = torch.tensor([[0], [1]], dtype=torch.int32)
    plan = build_qsa_request_plan(torch.tensor([0, 2, 3]), 3, torch.tensor([True, False]))
    metadata = SimpleNamespace(
        num_actual_tokens=3, qsa_request_plan=plan, block_table=src_table, slot_mapping=torch.tensor([256, 257, 512])
    )
    cache = (torch.zeros(5, 128, 1, 128, dtype=torch.uint8),) * 2 + (
        torch.zeros(5, 128, 1, 8, dtype=torch.uint8),
        torch.zeros(5, 2, 1, 512, dtype=torch.uint8),
    )
    current = (torch.zeros(3, 1, 256, dtype=torch.bfloat16),) * 2
    page = torch.empty(2, 128, 1, 256, dtype=torch.bfloat16)
    monkeypatch.setattr(
        qsa,
        "prepare_union_layout",
        lambda *args, **kwargs: SimpleNamespace(
            block_table=remapped,
            request_plan=plan,
            pages=torch.tensor([2, 4]),
            current_destinations=torch.tensor([0, 1, 128]),
            restore_indices=torch.tensor([1]),
        ),
    )

    def restore(bundle, kv, *args, restore_indices):
        assert restore_indices.tolist() == [1]
        assert bundle is cache and kv is current
        return page, page

    monkeypatch.setattr(qsa, "materialize_prepared_pages", restore)

    def prefill(query, key, value, indices, table, reqs, positions, lengths, output, request_plan):
        assert key is page and value is page and table is remapped
        assert request_plan.decode_spans == ()
        assert request_plan.union_batches[0].query_end == 2
        output[:2].fill_(1)

    def decode(kv_format, query, bundle, indices, table, reqs, positions, lengths, output):
        assert kv_format is c8_formats.QSAKVCacheFormat.MXFP4_C4
        assert bundle is cache and table is src_table
        assert query.shape[0] == 1 and reqs.tolist() == [1]
        output.fill_(2)

    monkeypatch.setattr(qsa, "dispatch_qsa_attention", prefill)
    monkeypatch.setattr(impl, "_ordinary_gbsa", decode)
    result = impl.forward(
        layer,
        q,
        cache,
        metadata,
        out,
        token_to_req=torch.tensor([0, 0, 1]),
        logical_positions=torch.tensor([0, 1, 7]),
        seq_lens=torch.tensor([2, 8]),
        current_kv=current,
    )
    torch.testing.assert_close(result[:, 0, 0], torch.tensor([1, 1, 2], dtype=q.dtype))
