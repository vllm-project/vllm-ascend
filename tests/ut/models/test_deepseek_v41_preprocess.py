# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu
from vllm.config import LoRAConfig
from vllm.lora.layers.base import BaseLayerWithLoRA

from vllm_ascend.attention import dsa_v41
from vllm_ascend.ops.cv_linear import CVLinearWrapper
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod, AscendW8A8MXFP8DynamicLinearMethod


@pytest.mark.parametrize(
    "case", ["mxfp8", "lora", "bf16", "main_bf16", "index_bf16", "other_shape", "unpacked", "gather"]
)
def test_indexer_qw_selection(monkeypatch, case):
    from vllm_ascend.models.deepseek_v41 import indexer

    config = SimpleNamespace(
        hidden_size=6144 if case == "other_shape" else 5120,
        q_lora_rank=1280,
        index_n_heads=32,
        index_head_dim=128,
        qk_rope_head_dim=64,
        index_topk=2048,
    )
    mx = Mock(spec=AscendW8A8MXFP8DynamicLinearMethod, group_size=32, dynamic_mx_quant_scale_alg=0)
    main_q = CVLinearWrapper(
        SimpleNamespace(quant_method=None if case in ("bf16", "main_bf16") else mx, gather_output=case == "gather")
    )
    index_q = SimpleNamespace(quant_method=None if case in ("bf16", "index_bf16") else SimpleNamespace(quant_method=mx))
    if case == "lora":
        index_q.weight = torch.nn.Parameter(torch.zeros(1280, 4096), requires_grad=False)
        index_q.weight_scale = torch.nn.Parameter(torch.zeros(40, 4096), requires_grad=False)
    weights_proj = SimpleNamespace(weight=torch.empty(0, dtype=torch.bfloat16))
    monkeypatch.setattr(indexer, "ReplicatedLinear", Mock(side_effect=[index_q, weights_proj]))
    monkeypatch.setattr(
        indexer.DeviceOperator, "get_dsv41_packed_cache_ops", lambda: None if case == "unpacked" else True
    )
    monkeypatch.setattr(indexer, "register_indexer_warmup", Mock())
    monkeypatch.setattr(indexer._QUANTIZE_INDEXER_QUERY_KERNEL, "register_warmup", Mock())
    kernel = Mock()
    module = SimpleNamespace(indexer_prologue_qw=kernel) if case in ("mxfp8", "lora") else None
    monkeypatch.setitem(sys.modules, "ops.indexer_prologue_qw_vllm", module)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=16384),
        lora_config=LoRAConfig(max_lora_rank=8, max_loras=1) if case == "lora" else None,
    )
    layer = indexer.DeepseekV41Indexer(config, False, vllm_config, "indexer", 4, main_q_projection=main_q)
    assert layer.fused_prologue_qw is (kernel if case == "mxfp8" else None)
    if case == "lora":
        format_cast = Mock(side_effect=AssertionError("must not format-cast weights when LoRA is enabled"))
        monkeypatch.setattr(torch_npu, "npu_format_cast", format_cast, raising=False)
        layer.process_weights_after_loading()
        assert index_q.weight.shape == (1280, 4096) and index_q.weight_scale.shape == (40, 4096)
        format_cast.assert_not_called()


def test_dsa_v41_custom_op_forwards_its_output_buffer(monkeypatch):
    hidden = torch.zeros(1, 8)
    output = torch.empty_like(hidden)
    impl = Mock()
    attn = SimpleNamespace(v41_impl=impl)
    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={"layer": attn}),
    )
    dsa_v41.dsa_v41_forward(hidden, output, "layer")
    impl.forward.assert_called_once_with(attn, None, hidden, output)


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize(
    "layout,num_tokens,quantized_kv,a5_batch,communication",
    [
        ("replicated", 5, True, None, False),
        ("replicated", 1, True, None, False),
        ("replicated", 5, False, None, False),
        ("replicated", 5, True, None, True),
        ("replicated", 5, True, "prefill", False),
        ("replicated", 1, True, "decode", False),
        ("replicated", 5, True, "mixed", False),
        ("replicated", 1, True, "dummy", False),
        ("sliced", 5, True, None, False),
        ("sliced", 5, True, "prefill", False),
        ("empty", 5, True, None, False),
        ("empty", 5, True, "prefill", False),
    ],
)
@torch.inference_mode()
def test_preprocess_equivalence_and_stream_dependencies(
    monkeypatch, layout, num_tokens, quantized_kv, a5_batch, communication, overlap
):
    """Exercise real Q/KV projections on the same full, sliced or empty input."""
    trace: list[tuple[str, str, str]] = []
    quant_inputs = []
    active = "main"

    class Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            event = f"event{len(trace)}"
            trace.append((self.name, "record", event))
            return event

        def wait_event(self, event):
            trace.append((self.name, "wait", event))

        def wait_stream(self, stream):
            trace.append((self.name, "join", stream.name))

    main, aux = Stream("main"), Stream("aux")

    @contextmanager
    def switch(stream):
        nonlocal active
        previous, active = active, stream.name
        try:
            yield
        finally:
            active = previous

    class Linear(torch.nn.Module):
        def __init__(self, inputs, outputs, *, quantized=True, communicates=False):
            super().__init__()
            shape = (inputs, outputs) if quantized else (outputs, inputs)
            self.weight = torch.nn.Parameter(torch.randn(shape))
            self.bias = torch.nn.Parameter(torch.randn(outputs))
            self.weight_scale = torch.ones(outputs)
            self.quant_method = AscendW8A8DynamicLinearMethod() if quantized else AscendUnquantizedLinearMethod()
            self.gather_output = communicates

        def forward(self, value):
            return self.quant_method.apply(self, value, self.bias)

    def quantize(value, **kwargs):
        quant_inputs.append((active, value.clone()))
        return value, torch.ones(value.shape[0])

    def matmul(value, weight, scale=None, *, bias=None, **kwargs):
        name, quantized = weights[weight.data_ptr()]
        trace.append((active, name, "matmul"))
        return value @ (weight if quantized else weight.T) + bias

    def norm(name):
        def apply(value):
            trace.append((active, name, "norm"))
            return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)

        return apply

    def rope(value, cos, sin, **kwargs):
        trace.append((active, "rope", "apply"))
        start, end = kwargs["partial_slice"]
        assert value.shape[0] == cos.shape[0] == sin.shape[0]
        value[..., start:end].mul_(cos).add_(sin)

    def scatter(cache, slots, values):
        trace.append((active, "cache", "scatter"))
        for slot, value in zip(slots, values):
            if slot[0] >= 0:
                cache[slot[0], slot[1]].copy_(value)

    class A5Backend:
        @staticmethod
        def write_attention_cache(cache, slots, values, *, kind):
            assert kind == "win"
            scatter(cache, slots, values)

    monkeypatch.setattr(torch.npu, "current_stream", lambda: main)
    monkeypatch.setattr(torch.npu, "stream", switch)
    monkeypatch.setattr(dsa_v41, "dsv4_dsa_overlap_stream", lambda: aux)
    monkeypatch.setattr(dsa_v41, "scatter_cache_sk", scatter)
    monkeypatch.setattr(torch_npu, "npu_dynamic_quant", quantize, raising=False)
    monkeypatch.setattr(torch_npu, "npu_quant_matmul", matmul, raising=False)
    monkeypatch.setattr(
        torch.ops.vllm,
        "unquantized_gemm",
        lambda value, weight, bias=None: matmul(value, weight, bias=bias),
        raising=False,
    )
    monkeypatch.setattr(torch.ops._C_ascend, "inplace_partial_rotary_mul", rope, raising=False)
    torch.manual_seed(7)
    qa, qb = Linear(8, 6), Linear(6, 8)
    kv = Linear(8, 4, quantized=quantized_kv, communicates=communication)
    weights = {
        layer.weight.data_ptr(): (name, isinstance(layer.quant_method, AscendW8A8DynamicLinearMethod))
        for name, layer in (("qa", qa), ("qb", qb), ("kv", kv))
    }
    cache = torch.zeros(2, num_tokens, 4)
    attn = SimpleNamespace(
        wq_a=qa,
        wq_b=qb,
        wkv=kv,
        q_norm=norm("q"),
        kv_norm=norm("kv"),
        n_heads=2,
        head_dim=4,
        nope_head_dim=2,
        packed_cache_ops=A5Backend() if a5_batch else None,
        rotary_emb=SimpleNamespace(layername="layer"),
        dsa_attn=SimpleNamespace(
            swa_cache_layer=SimpleNamespace(kv_cache=cache),
            dsa_attn=SimpleNamespace(
                impl=SimpleNamespace(
                    cv_wq_a=CVLinearWrapper(qa), cv_wq_b=CVLinearWrapper(qb), cv_wkv=CVLinearWrapper(kv)
                )
            ),
        ),
    )
    hidden = torch.randn(num_tokens, 8)
    cos, sin = torch.randn(num_tokens, 1, 1, 2), torch.randn(num_tokens, 1, 1, 2)
    slots = torch.tensor([[1, i] for i in range(num_tokens)])
    slots[-1] = -1
    if a5_batch == "dummy":
        slots.fill_(-1)
    ids = list(range(num_tokens)) if layout == "replicated" else [0, 4]
    if layout == "empty":
        ids = []
    hidden = hidden[ids]
    cos, sin, slots = cos[ids], sin[ids], slots[ids]
    padded_hidden = torch.cat((hidden, torch.full((3, 8), 9999.0)))
    metadata = SimpleNamespace(
        positions=torch.arange(num_tokens)[ids],
        swa=SimpleNamespace(
            num_actual_tokens=len(ids),
            global_metadata=None,
            slot_mapping=slots,
            flat_slot_mapping=slots,
            num_prefills=int(a5_batch == "prefill"),
            num_decodes=int(a5_batch == "decode"),
            num_reqs=1,
        ),
        rope=lambda *args: (cos, sin),
    )
    impl_class = dsa_v41.AscendDSAV41Impl
    impl = impl_class.__new__(impl_class)
    impl.multistream_dsv4_dsa_overlap = overlap
    impl.role = SimpleNamespace(is_kv_source=False, is_index_source=False, has_long_context=False)

    expected_qr = attn.q_norm(qa(hidden))
    expected_q = qb(expected_qr).unflatten(-1, (2, 4))
    rope(expected_q.unsqueeze(1), cos, sin, partial_slice=[2, 4])
    expected_kv = attn.kv_norm(kv(hidden)).view(-1, 1, 4)
    rope(expected_kv.unsqueeze(1), cos, sin, partial_slice=[2, 4])
    scatter(cache, slots, expected_kv.squeeze(1))
    expected_cache = cache.clone()
    cache.zero_()
    trace.clear()
    quant_inputs.clear()

    q, prepared = impl._prepare_inputs_and_caches(attn, padded_hidden, metadata, {})
    assert prepared is None
    torch.testing.assert_close(cache, expected_cache)
    assert sum(item[1:] == ("cache", "scatter") for item in trace) == int(bool(ids))
    if not ids:
        assert q is None
        assert not any(name in {"qa", "qb"} for _, name, _ in trace)
        return
    torch.testing.assert_close(q, expected_q)
    share_quant = overlap and quantized_kv and not communication
    assert len(quant_inputs) == 2 + int(quantized_kv and not share_quant)
    torch.testing.assert_close(quant_inputs[0][1], hidden)
    if quantized_kv and not share_quant:
        cache_quant = next(value for _, value in quant_inputs[1:] if value.shape[-1] == 8)
        torch.testing.assert_close(cache_quant, hidden)
    if not overlap:
        assert all(stream == "main" for stream, _, _ in trace)
        return
    kv_done = trace[trace.index(("aux", "kv", "matmul")) + 1]
    assert kv_done[:2] == ("aux", "record")
    handoff = trace.index(("main", "wait", kv_done[2]))
    assert handoff < trace.index(("main", "qb", "matmul"))
    query_done = trace[handoff - 1]
    assert query_done[:2] == ("main", "record")
    assert trace.index(("aux", "wait", query_done[2])) < trace.index(("aux", "kv", "norm"))
    join = trace.index(("main", "join", "aux"))
    cache_on_main = a5_batch in {"prefill", "mixed", "dummy"}
    store = trace.index(("main" if cache_on_main else "aux", "cache", "scatter"))
    assert (join < store) == cache_on_main
    assert join < trace.index(("main", "rope", "apply"))


class _LoRAWrap(BaseLayerWithLoRA):
    def __init__(self, base: torch.nn.Module, delta: float):
        torch.nn.Module.__init__(self)
        self.base_layer, self.delta = base, delta

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.base_layer(value) + self.delta


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("target", ["wq_a", "wq_b", "wkv", "indexer.wq_b", "indexer.weights_proj", "none"])
@torch.inference_mode()
def test_fused_prologue_qw_respects_lora_in_preprocess_and_indexer(monkeypatch, overlap, target):
    from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer

    noop = Mock()
    rope = lambda v, c, s, partial_slice, **_: v[..., partial_slice[0] : partial_slice[1]].mul_(c).add_(s)
    scatter = lambda cache, slots, vals: [cache[sl[0], sl[1]].copy_(v) for sl, v in zip(slots, vals)]
    monkeypatch.setattr(torch.npu, "current_stream", lambda: noop)
    monkeypatch.setattr(torch.npu, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(dsa_v41, "dsv4_dsa_overlap_stream", lambda: noop)
    monkeypatch.setattr(dsa_v41, "scatter_cache_sk", scatter)
    monkeypatch.setattr(torch.ops._C_ascend, "inplace_partial_rotary_mul", rope, raising=False)
    torch.manual_seed(11)
    qa, qb, kv = torch.nn.Linear(8, 6, False), torch.nn.Linear(6, 8, False), torch.nn.Linear(8, 4, False)
    iqb, iw = torch.nn.Linear(6, 8, False), torch.nn.Linear(8, 2, False)
    iqb.weight_scale, cv_calls, fused_calls = torch.ones(8, 1), list[str](), list[torch.Tensor]()
    wrap = lambda m, n, d: _LoRAWrap(m, d) if target == n else m

    def _rec(lst, tag, val):
        lst.append(tag)
        return val

    cv = lambda n, lin: SimpleNamespace(
        _quant_method=None,
        _has_communication=False,
        quantize=lambda x: _rec(cv_calls, f"{n}.q", (x, torch.ones(x.shape[0], 1))),
        matmul=lambda qx, _s, bias=None: _rec(cv_calls, f"{n}.m", lin(qx)),
    )
    idx = DeepseekV41Indexer.__new__(DeepseekV41Indexer)
    torch.nn.Module.__init__(idx)
    idx.__dict__.update({"n_heads": 2, "width": 4, "rope_width": 2, "weights_scale": 0.5, "packed_cache_ops": None})
    idx.wq_b, idx.weights_proj = wrap(iqb, "indexer.wq_b", 5.0), wrap(iw, "indexer.weights_proj", 7.0)
    fqw_out = lambda s: (torch.full((3, 2, 4), 11.0), torch.ones(3, 2, 4), torch.full((3, 2), float(s)))
    idx.fused_prologue_qw = lambda hs, *a, softmax_scale, **k: _rec(fused_calls, hs, fqw_out(softmax_scale))  # type: ignore[method-assign]
    kv_cache = torch.zeros(2, 3, 4)
    cv_impl = SimpleNamespace(cv_wq_a=cv("qa", qa), cv_wq_b=cv("qb", qb), cv_wkv=cv("kv", kv))
    dsa_a = SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=kv_cache), dsa_attn=SimpleNamespace(impl=cv_impl))
    ad = {"wq_a": wrap(qa, "wq_a", 2.0), "wq_b": wrap(qb, "wq_b", 3.0), "wkv": wrap(kv, "wkv", 1.0)}
    ad |= {"q_norm": lambda x: x, "kv_norm": lambda x: x, "head_dim": 4, "nope_head_dim": 2, "packed_cache_ops": None}
    attn = SimpleNamespace(**ad, rotary_emb=SimpleNamespace(layername="layer"), indexer=idx, dsa_attn=dsa_a)
    hs, cos, sin = torch.randn(3, 8), torch.full((3, 1, 1, 2), 2.0), torch.full((3, 1, 1, 2), 0.25)
    sd = {"num_actual_tokens": 3, "global_metadata": None, "slot_mapping": torch.tensor([[0, 0], [0, 1], [0, 2]])}
    sd |= {"flat_slot_mapping": torch.tensor([0, 1, 2]), "num_prefills": 1, "num_decodes": 0, "num_reqs": 1}
    idx_m = SimpleNamespace(cache=SimpleNamespace(max_cache_seq_len=0))
    meta = SimpleNamespace(swa=SimpleNamespace(**sd), indexer=idx_m, rope=lambda *a: (cos, sin))
    impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
    impl.multistream_dsv4_dsa_overlap = overlap
    impl.role = SimpleNamespace(is_kv_source=False, is_index_source=True, has_long_context=True)
    assert impl._overlap_enabled(attn) is (overlap and target == "none")
    q, prep = impl._preprocess(attn, hs, meta, meta)
    assert prep is not None
    if target == "none":
        assert "qb.q" in cv_calls and "qb.m" in cv_calls and len(fused_calls) == 1 and prep.quantized_query is not None
        return
    assert not cv_calls and not fused_calls and prep.quantized_query is None and prep.query_scale is None
    eqr = qa(hs) + (2.0 if target == "wq_a" else 0.0)
    eq = (qb(eqr) + (3.0 if target == "wq_b" else 0.0)).unflatten(-1, (2, 4))
    ekv = (kv(hs) + (1.0 if target == "wkv" else 0.0)).view(-1, 1, 4)
    eiq = (iqb(eqr) + (5.0 if target == "indexer.wq_b" else 0.0)).unflatten(-1, (2, 4))
    for t in (eq, ekv, eiq):
        rope(t.unsqueeze(1), cos, sin, partial_slice=[2, 4])
    ew = (iw(hs) + (7.0 if target == "indexer.weights_proj" else 0.0)).float() * 0.5
    for got, ref in ((q, eq), (kv_cache[0], ekv.squeeze(1)), (prep.query, eiq), (prep.weights, ew)):
        torch.testing.assert_close(got, ref)
