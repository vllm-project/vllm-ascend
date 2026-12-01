# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import contextmanager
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
    "case", ["mxfp8", "no_lora", "lora", "bf16", "main_bf16", "index_bf16", "other_shape", "unpacked", "gather"]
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
    index_q = SimpleNamespace(
        quant_method=None if case in ("bf16", "index_bf16") else SimpleNamespace(quant_method=mx),
        weight=torch.nn.Parameter(torch.zeros(1280, 32 * 128), requires_grad=False),
        weight_scale=torch.nn.Parameter(torch.zeros(40, 32 * 128), requires_grad=False),
    )
    weights_proj = SimpleNamespace(
        weight=torch.nn.Parameter(torch.zeros(32, 5120, dtype=torch.bfloat16), requires_grad=False)
    )
    monkeypatch.setattr(indexer, "ReplicatedLinear", Mock(side_effect=[index_q, weights_proj]))
    monkeypatch.setattr(
        indexer.DeviceOperator, "get_dsv41_packed_cache_ops", lambda: None if case == "unpacked" else True
    )
    monkeypatch.setattr(indexer, "register_indexer_warmup", Mock())
    monkeypatch.setattr(indexer._QUANTIZE_INDEXER_QUERY_KERNEL, "register_warmup", Mock())
    kernel = Mock()
    module = SimpleNamespace(indexer_prologue_qw=kernel) if case in ("mxfp8", "no_lora", "lora") else None
    monkeypatch.setitem(sys.modules, "ops.indexer_prologue_qw_vllm", module)
    vllm_config = (
        SimpleNamespace(lora_config=LoRAConfig(max_lora_rank=8, max_loras=1))
        if case == "lora"
        else SimpleNamespace(lora_config=None)
        if case == "no_lora"
        else None
    )

    layer = indexer.DeepseekV41Indexer(config, False, vllm_config, "indexer", 4, main_q_projection=main_q)
    assert layer.fused_prologue_qw is (kernel if case in ("mxfp8", "no_lora") else None)
    if case == "lora":
        # Load-time finalization must leave standard [K, N] MXFP8 weights untouched for LoRA fallback.
        format_cast = Mock(side_effect=AssertionError("must not format-cast weights when LoRA is enabled"))
        monkeypatch.setattr(torch_npu, "npu_format_cast", format_cast, raising=False)
        layer.process_weights_after_loading()
        assert index_q.weight.shape == (1280, 32 * 128)
        assert index_q.weight_scale.shape == (40, 32 * 128)
        format_cast.assert_not_called()


def test_dsa_v41_custom_op_forwards_its_output_buffer(monkeypatch):
    hidden = torch.zeros(1, 8)
    output = torch.empty_like(hidden)
    impl = Mock()
    projector = Mock()
    attn = SimpleNamespace(
        v41_impl=impl,
        dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=projector)),
    )
    monkeypatch.setattr(
        dsa_v41,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={"layer": attn}),
    )
    dsa_v41.dsa_v41_forward(hidden, output, "layer")
    # LoRA swaps the linears after the impl is built; the custom op must hand
    # the live modules back before the projection runs.
    projector.sync_projection_layers.assert_called_once_with(attn)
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


class _LoRAWrapper(BaseLayerWithLoRA):
    """Minimal real ``BaseLayerWithLoRA`` adding a deterministic adapter delta."""

    def __init__(self, base: torch.nn.Module, delta: float):
        torch.nn.Module.__init__(self)
        self.base_layer = base
        self.delta = delta
        self.calls = 0

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def weight_scale(self):
        return self.base_layer.weight_scale

    @property
    def bias(self):
        return getattr(self.base_layer, "bias", None)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.base_layer(value) + self.delta


@pytest.mark.parametrize("target", ["wq_a", "wq_b", "wkv", "indexer.wq_b", "indexer.weights_proj"])
def test_lora_wrapped_projection_disables_overlap(target):
    """The overlapped prolog reads base weights, so adapters must take the plain path."""
    impl_class = dsa_v41.AscendDSAV41Impl
    impl = impl_class.__new__(impl_class)
    impl.multistream_dsv4_dsa_overlap = True

    plain = SimpleNamespace(
        wq_a=torch.nn.Identity(),
        wq_b=torch.nn.Identity(),
        wkv=torch.nn.Identity(),
        indexer=SimpleNamespace(wq_b=torch.nn.Identity(), weights_proj=torch.nn.Identity()),
    )
    assert impl._overlap_enabled(plain) is True

    wrapped = SimpleNamespace(
        wq_a=torch.nn.Identity(),
        wq_b=torch.nn.Identity(),
        wkv=torch.nn.Identity(),
        indexer=SimpleNamespace(wq_b=torch.nn.Identity(), weights_proj=torch.nn.Identity()),
    )
    lora_layer = _LoRAWrapper(torch.nn.Identity(), 1.0)
    if target.startswith("indexer."):
        setattr(wrapped.indexer, target.removeprefix("indexer."), lora_layer)
    else:
        setattr(wrapped, target, lora_layer)
    assert impl._overlap_enabled(wrapped) is False

    # Multi-stream overlap is also off by configuration alone.
    impl.multistream_dsv4_dsa_overlap = False
    assert impl._overlap_enabled(plain) is False


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("lora_target", ["wq_b", "indexer.wq_b", "indexer.weights_proj", "none"])
@torch.inference_mode()
def test_fused_prologue_qw_respects_lora_in_preprocess_and_indexer(monkeypatch, overlap, lora_target):
    """LoRA on wq_b or indexer projections must bypass cv_wq_b and project_fused."""
    from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer

    class _Stream:
        def record_event(self):
            return object()

        def wait_event(self, _event):
            pass

        def wait_stream(self, _stream):
            pass

    @contextmanager
    def _switch(_stream):
        yield

    def _rope(value, cos, sin, **kwargs):
        start, end = kwargs["partial_slice"]
        value[..., start:end].mul_(cos).add_(sin)

    class _TrackedLinear(torch.nn.Linear):
        def __init__(self, in_features, out_features):
            super().__init__(in_features, out_features, bias=False)
            self.calls = 0

        def forward(self, value):
            self.calls += 1
            return super().forward(value)

    monkeypatch.setattr(torch.npu, "current_stream", _Stream)
    monkeypatch.setattr(torch.npu, "stream", _switch)
    monkeypatch.setattr(dsa_v41, "dsv4_dsa_overlap_stream", _Stream)
    monkeypatch.setattr(dsa_v41, "scatter_cache_sk", lambda *args: None)
    monkeypatch.setattr(torch.ops._C_ascend, "inplace_partial_rotary_mul", _rope, raising=False)

    torch.manual_seed(11)
    wq_a = _TrackedLinear(8, 6)
    wq_b_base = _TrackedLinear(6, 8)
    wkv = _TrackedLinear(8, 4)
    idx_wq_b_base = _TrackedLinear(6, 8)
    idx_wq_b_base.weight_scale = torch.ones(2 * 4, 1)
    idx_weights_base = _TrackedLinear(8, 2)

    wq_b: torch.nn.Module = _LoRAWrapper(wq_b_base, 3.0) if lora_target == "wq_b" else wq_b_base
    idx_wq_b: torch.nn.Module = _LoRAWrapper(idx_wq_b_base, 5.0) if lora_target == "indexer.wq_b" else idx_wq_b_base
    idx_weights: torch.nn.Module = (
        _LoRAWrapper(idx_weights_base, 7.0) if lora_target == "indexer.weights_proj" else idx_weights_base
    )

    cv_calls: list[str] = []

    class _FakeCV:
        def __init__(self, name, linear):
            self._name = name
            self._linear = linear
            self._quant_method = None
            self._has_communication = False

        def quantize(self, x):
            cv_calls.append(f"{self._name}.quantize")
            return x, torch.ones(x.shape[0], 1)

        def matmul(self, qx, _scale, bias=None):
            cv_calls.append(f"{self._name}.matmul")
            return self._linear(qx)

    fused_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _fake_qw(hidden_states, quantized_qr, _wq_b_w, _weights_w, qr_scale, _wq_b_s, _sin, _cos, *, softmax_scale):
        fused_calls.append((hidden_states, quantized_qr, qr_scale))
        return (
            torch.full((hidden_states.shape[0], 2, 4), 11.0),
            torch.ones(hidden_states.shape[0], 2, 4),
            torch.full((hidden_states.shape[0], 2), float(softmax_scale)),
        )

    indexer = DeepseekV41Indexer.__new__(DeepseekV41Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.n_heads = 2
    indexer.width = 4
    indexer.rope_width = 2
    indexer.weights_scale = 0.5
    indexer.packed_cache_ops = None
    indexer.wq_b = idx_wq_b
    indexer.weights_proj = idx_weights
    indexer.fused_prologue_qw = _fake_qw

    attn = SimpleNamespace(
        wq_a=wq_a,
        wq_b=wq_b,
        wkv=wkv,
        q_norm=lambda x: x,
        kv_norm=lambda x: x,
        head_dim=4,
        nope_head_dim=2,
        packed_cache_ops=None,
        rotary_emb=SimpleNamespace(layername="layer"),
        indexer=indexer,
        dsa_attn=SimpleNamespace(
            swa_cache_layer=SimpleNamespace(kv_cache=torch.zeros(2, 3, 4)),
            dsa_attn=SimpleNamespace(
                impl=SimpleNamespace(
                    cv_wq_a=_FakeCV("cv_wq_a", wq_a),
                    cv_wq_b=_FakeCV("cv_wq_b", wq_b_base),
                    cv_wkv=_FakeCV("cv_wkv", wkv),
                )
            ),
        ),
    )

    hidden = torch.randn(3, 8)
    cos = torch.full((3, 1, 1, 2), 2.0)
    sin = torch.full((3, 1, 1, 2), 0.25)
    metadata = SimpleNamespace(
        swa=SimpleNamespace(
            num_actual_tokens=3,
            global_metadata=None,
            slot_mapping=torch.tensor([[0, 0], [0, 1], [0, 2]]),
            flat_slot_mapping=torch.tensor([0, 1, 2]),
            num_prefills=1,
            num_decodes=0,
            num_reqs=1,
        ),
        indexer=SimpleNamespace(cache=SimpleNamespace(max_cache_seq_len=0)),
        rope=lambda *args: (cos, sin),
    )

    impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
    impl.multistream_dsv4_dsa_overlap = overlap
    impl.role = SimpleNamespace(is_kv_source=False, is_index_source=True, has_long_context=True)

    assert impl._overlap_enabled(attn) is (overlap and lora_target == "none")
    q, prepared = impl._preprocess(attn, hidden, metadata, metadata)
    assert prepared is not None

    if lora_target == "none":
        assert "cv_wq_b.quantize" in cv_calls
        assert "cv_wq_b.matmul" in cv_calls
        assert len(fused_calls) == 1
        assert prepared.quantized_query is not None
        assert idx_wq_b_base.calls == 0
        assert idx_weights_base.calls == 0
        return

    # LoRA on any prolog or indexer projection must take the standard forward path.
    assert cv_calls == []
    assert fused_calls == []
    assert prepared.quantized_query is None
    assert prepared.query_scale is None
    assert wq_b_base.calls == 1
    assert idx_wq_b_base.calls == 1
    assert idx_weights_base.calls == 1

    expected_qr = wq_a(hidden)
    expected_q = (wq_b_base(expected_qr) + (3.0 if lora_target == "wq_b" else 0.0)).unflatten(-1, (2, 4))
    _rope(expected_q.unsqueeze(1), cos, sin, partial_slice=[2, 4])
    expected_idx_q = (idx_wq_b_base(expected_qr) + (5.0 if lora_target == "indexer.wq_b" else 0.0)).unflatten(
        -1, (2, 4)
    )
    _rope(expected_idx_q.unsqueeze(1), cos, sin, partial_slice=[2, 4])
    expected_idx_w = (idx_weights_base(hidden) + (7.0 if lora_target == "indexer.weights_proj" else 0.0)).float() * 0.5
    torch.testing.assert_close(q, expected_q)
    torch.testing.assert_close(prepared.query, expected_idx_q)
    torch.testing.assert_close(prepared.weights, expected_idx_w)
