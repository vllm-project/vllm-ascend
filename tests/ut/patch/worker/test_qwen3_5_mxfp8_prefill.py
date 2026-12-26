# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the actual Qwen attention dispatch without touching an NPU."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.attention import attention_c8_mxfp as c8
from vllm_ascend.ops.triton.linearnorm import split_qkv_rmsnorm_mrope_mxfp8 as op
from vllm_ascend.patch.worker import patch_qwen3_5 as model


@pytest.fixture
def prefill(monkeypatch):
    n = 1024
    rows = n + 1
    name = "model.layers.3.self_attn.attn"
    impl = object.__new__(c8.AscendC8MXFPAttentionBackendImpl)
    monkeypatch.setattr(impl, "compute_mxfp8_attention", MagicMock())
    impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True), kv_transfer_config=None)
    impl.kv_sharing_target_layer_name = impl.sliding_window = None
    impl.enable_hamming_sparse = False
    layer = MagicMock(layer_name=name, impl=impl, v_cache_scale_float_reciprocal=torch.ones(256))
    layer.kv_cache = ()
    meta = SimpleNamespace(
        num_actual_tokens=n,
        num_prefills=1,
        max_query_len=n,
        causal=True,
        query_start_loc_gpu=torch.tensor([0, n]),
        seq_lens_gpu=torch.tensor([n]),
        slot_mapping=torch.arange(n),
    )
    context = SimpleNamespace(attn_metadata={name: meta}, no_compile_layers={name: layer})
    monkeypatch.setattr(model, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(model, "get_forward_context", lambda: context)
    x = torch.empty(rows, 2560, dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=x.new_zeros(256))
    attention = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5_moe_text", rms_norm_eps=1e-6),
        rotary_emb=SimpleNamespace(
            mrope_section=(11, 11, 10), rotary_dim=64, mrope_interleaved=True, cos_sin_cache=x.new_zeros(rows, 64)
        ),
        attn=layer,
        q_norm=norm,
        k_norm=norm,
        num_heads=4,
        num_kv_heads=1,
        head_dim=256,
        attn_output_gate=True,
        qkv_proj=MagicMock(return_value=(x, None)),
        o_proj=MagicMock(side_effect=lambda t: (t, None)),
    )
    fallback = x.new_zeros(rows, 1024)
    split = MagicMock(return_value=(fallback, fallback, fallback, fallback))
    monkeypatch.setattr(torch.ops.vllm, "triton_split_qkv_rmsnorm_mrope", split, raising=False)
    layer.return_value = fallback
    events = []
    for fn in ("wait_for_kv_layer_from_connector", "notify_kv_cache_written", "maybe_save_kv_layer_to_connector"):
        monkeypatch.setattr(c8, fn, lambda *args, event=fn: events.append(event))
    output = torch.empty_like(fallback)

    def run():
        return model.AscendQwen3NextAttention.forward(attention, torch.arange(rows), x, output)

    return SimpleNamespace(
        attention=attention,
        layer=layer,
        meta=meta,
        impl=impl,
        split=split,
        run=run,
        events=events,
        output=output,
        context=context,
    )


@pytest.mark.parametrize(
    "case",
    [
        "short",
        "decode",
        "n2tgd",
        "noncausal",
        "sliding",
        "mtp",
        "shared",
        "graph",
        "connector",
        "metadata",
        "packet",
        "compiled",
    ],
)
def test_decline_before_transfer(prefill, monkeypatch, case):
    p = prefill
    if case == "short":
        p.meta.num_actual_tokens = 1023
    elif case == "decode":
        p.meta.num_prefills = 0
    elif case == "n2tgd":
        # A large batch of short queries can still select the decode layout.
        p.meta.max_query_len = c8.QFA_QSCALE_N2TGD_MAX_G_TIMES_QS // p.attention.num_heads
    elif case == "noncausal":
        p.meta.causal = False
    elif case == "sliding":
        p.impl.sliding_window = 128
    elif case == "mtp":
        p.layer.layer_name = "model.mtp.layers.0.attn"
        p.context.no_compile_layers = {p.layer.layer_name: p.layer}
        p.context.attn_metadata = {p.layer.layer_name: p.meta}
    elif case == "shared":
        p.impl.kv_sharing_target_layer_name = "other"
    elif case == "graph":
        p.impl.vllm_config.model_config.enforce_eager = False
    elif case == "connector":
        p.impl.vllm_config.kv_transfer_config = SimpleNamespace(
            kv_role="kv_consumer", kv_connector="MooncakeConnectorV2"
        )
    elif case == "metadata":
        p.context.attn_metadata = None
    elif case == "compiled":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    # Only the invalid-packet case should reach operator validation.
    if case != "packet":
        monkeypatch.setattr(op, "plan_mxfp8_prefill", MagicMock(side_effect=AssertionError))
    actual = p.run()
    p.split.assert_called_once()
    p.layer.assert_called_once()
    p.attention.o_proj.assert_called_once()
    assert not p.events
    assert torch.equal(actual, p.output)


def test_prefill_dispatch_and_padding(prefill, monkeypatch):
    p = prefill
    p.impl.vllm_config.kv_transfer_config = SimpleNamespace(kv_role="kv_producer", kv_connector="MooncakeConnectorV2")
    p.layer.kv_cache = tuple(torch.empty(1) for _ in range(4))
    n = p.meta.num_actual_tokens
    gate = p.output[:n]

    def launch():
        p.events.append("prepare")
        return gate, gate, gate

    native = torch.empty_like(gate).view(n, 4, 256)

    def qfa(q, scales, cache, metadata):
        assert metadata is p.meta and cache is p.layer.kv_cache
        p.events.append("qfa")
        return native

    def save(name, tensors):
        assert name == p.layer.layer_name
        assert all(actual is expected for actual, expected in zip(tensors, p.layer.kv_cache, strict=True))
        p.events.append("maybe_save_kv_layer_to_connector")

    def finish(attn, g, out):
        assert attn is native and g is gate
        p.events.append("gate")
        out[:n].fill_(3)
        return out

    plan = MagicMock(return_value=launch)
    monkeypatch.setattr(c8, "maybe_save_kv_layer_to_connector", save)
    monkeypatch.setattr(op, "plan_mxfp8_prefill", plan)
    monkeypatch.setattr(op, "triton_qfa_sigmoid_mul", finish)
    p.impl.compute_mxfp8_attention.side_effect = qfa
    actual = p.run()
    assert plan.call_args.args[0].shape[0] == n
    assert p.events == [
        "wait_for_kv_layer_from_connector",
        "prepare",
        "notify_kv_cache_written",
        "qfa",
        "maybe_save_kv_layer_to_connector",
        "gate",
    ]
    p.split.assert_not_called()
    p.layer.assert_not_called()
    p.attention.o_proj.assert_called_once()
    assert torch.equal(actual, p.output)
    assert torch.all(actual[:n] == 3) and torch.all(actual[n:] == 0)


def test_no_retry_after_cache_write(prefill, monkeypatch):
    monkeypatch.setattr(op, "plan_mxfp8_prefill", lambda *a, **kw: lambda: (None, None, None))
    prefill.impl.compute_mxfp8_attention.side_effect = RuntimeError("attention failed")
    with pytest.raises(RuntimeError, match="attention failed"):
        prefill.run()
    assert prefill.events == ["wait_for_kv_layer_from_connector", "notify_kv_cache_written"]
    prefill.layer.assert_not_called()
    prefill.split.assert_not_called()


def test_failed_preparation_does_not_publish_kv(prefill, monkeypatch):
    def fail():
        raise RuntimeError("preparation failed")

    monkeypatch.setattr(op, "plan_mxfp8_prefill", lambda *args, **kwargs: fail)
    with pytest.raises(RuntimeError, match="preparation failed"):
        prefill.run()
    assert prefill.events == ["wait_for_kv_layer_from_connector"]
    prefill.impl.compute_mxfp8_attention.assert_not_called()
    prefill.layer.assert_not_called()
