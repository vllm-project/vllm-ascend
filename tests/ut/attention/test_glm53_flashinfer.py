# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for GLM-5.3 adapter selection and collective ordering."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import flashinfer_qli as qli
from vllm_ascend.attention import flashinfer_qli_prolog as prolog
from vllm_ascend.attention import glm53_mla231 as mla
from vllm_ascend.attention import glm53_mx_indexer as mx
from vllm_ascend.attention.flashinfer_qsfa import FlashInferQSFA, supports_qsfa


@pytest.mark.parametrize("model_type", ["kimi_k31", "deepseek_v32", "glm_loop_text", "glm_moe_dsa"])
def test_indexer_cache_and_prefill_dispatch_are_scoped(model_type):
    # Keep dimensions identical so the model and role checks are exercised independently.
    hf = SimpleNamespace(
        model_type=model_type,
        num_hidden_layers=78,
        hidden_size=6144,
        num_attention_heads=64,
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=192,
        index_topk=2048,
    )
    vc = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf, enforce_eager=True, dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, decode_context_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=False),
    )
    config = SimpleNamespace(num_heads_q=32, head_dim=128, quant_mode=1, topk=2048)
    fusion = SimpleNamespace(fusion_ops_flashinfer_qli_mx_cache=False)
    assert not mx.use_mx_cache(vc, fusion)
    assert not mx.use_mx_cache(vc, Mock())
    fusion.fusion_ops_flashinfer_qli_mx_cache = True
    expected = model_type == "glm_moe_dsa"
    assert mx.use_mx_cache(vc, fusion) == expected
    assert qli.eligible(vc, config, 128) == expected
    assert supports_qsfa(vc, 128) == expected
    vc.kv_transfer_config.is_kv_consumer = True
    assert not qli.eligible(vc, config, 128)
    assert not supports_qsfa(vc, 128)
    assert mx.use_mx_cache(vc, fusion) == expected


def test_mla_rejects_replaced_scale_storage_before_launch():
    scales = tuple(torch.zeros(1) for _ in mla.SCALE_NAMES)
    layer = SimpleNamespace(**dict(zip(mla.SCALE_NAMES, scales)))
    op = Mock()
    adapter = mla.Adapter(op, "P", (), scales, False)
    layer.weight_dq_scale = layer.weight_dq_scale.clone()
    rope = torch.empty(1, 64)
    assert (
        adapter.run(
            layer,
            torch.empty(1, 6144),
            torch.empty(1, 192),
            torch.empty(1, 128, 1, 656, dtype=mx.FP8),
            torch.empty(0, dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.int64),
            rope,
            rope,
            {},
        )
        is None
    )
    op.assert_not_called()


def test_qli_short_kv_includes_cached_prefix_and_excludes_padding():
    vc = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=8))
    assert qli.supports_short_kv(vc)
    vc.kv_transfer_config = SimpleNamespace(is_kv_consumer=True)
    assert not qli.supports_short_kv(vc)
    lens = torch.tensor([8192, 128, 65537])
    assert qli.short_kv_bound(lens, 2, 64) == 8192
    assert qli.short_kv_bound(lens, 2, 63) is None
    assert qli.short_kv_bound(lens, 3, 1024) is None


def test_qli_prolog_drains_gathers_on_scatter_failure():
    events = []
    work = SimpleNamespace(wait=lambda: events.append("wait_kv"))
    adapter = Mock()
    adapter.run.return_value = ("query", "key", "scale", "weights")

    def index_gather(key, scale, metadata):
        assert (key, scale) == ("key", "scale")
        events.append("start_index")
        return lambda: events.append("wait_index")

    def scatter(kv):
        events.append("scatter")
        raise RuntimeError("scatter failed")

    layer = SimpleNamespace(_gather_cache_inputs=index_gather)
    with pytest.raises(RuntimeError, match="scatter failed"):
        prolog.Adapter.stage_pcp(adapter, layer, None, None, None, None, None, None, lambda *_: (None, work), scatter)
    assert events == ["wait_kv", "start_index", "scatter", "wait_index"]


@pytest.mark.parametrize("offsets,uniform", [([0, 2, 4], True), ([0, 1, 4], False)])
def test_qsfa_uses_offsets_only_for_nonuniform_queries(offsets, uniform):
    cu = torch.tensor(offsets, dtype=torch.int32)
    meta = SimpleNamespace(
        block_table=torch.ones(2, 2, dtype=torch.int32),
        seq_lens=torch.tensor([95, 190], dtype=torch.int32),
        query_start_loc=cu,
        num_actual_tokens=4,
    )
    plan = FlashInferQSFA.prepare(meta, cu)
    assert plan is not None
    if uniform:
        assert plan.offsets is None
    else:
        assert torch.equal(plan.offsets, cu)
    assert FlashInferQSFA.prepare(meta, cu[:-1]) is None


def test_mx_cache_requires_compatible_readers_and_writers():
    hf = SimpleNamespace(model_type="glm_moe_dsa", num_hidden_layers=78, hidden_size=6144)
    vc = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, decode_context_parallel_size=1, prefill_context_parallel_size=8
        ),
        model_config=SimpleNamespace(hf_text_config=hf, enforce_eager=True),
        attention_config=SimpleNamespace(),
    )
    fusion = SimpleNamespace(fusion_ops_flashinfer_qli_prolog=True, fusion_ops_flashinfer_qli=False)
    with pytest.raises(ValueError, match="both QLIProlog and QLI"):
        mx.check_config(vc, fusion)
    fusion.fusion_ops_flashinfer_qli = True
    mx.check_config(vc, fusion)
    vc.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="DCP1"):
        mx.check_config(vc, fusion)
