# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu
from vllm import envs
from vllm.model_executor.model_loader.reload import finish_reload, start_reload
from vllm.model_executor.model_loader.reload.layerwise import record_metadata_for_reloading
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_ascend.attention import dsa_v41
from vllm_ascend.ops.cv_linear import CVLinearWrapper
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod, AscendW8A8MXFP8DynamicLinearMethod


@pytest.mark.parametrize("case", ["mxfp8", "bf16", "main_bf16", "index_bf16", "other_shape", "unpacked", "gather"])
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
    weights_proj = SimpleNamespace(weight=torch.empty(0, dtype=torch.bfloat16))
    monkeypatch.setattr(indexer, "ReplicatedLinear", Mock(side_effect=[index_q, weights_proj]))
    monkeypatch.setattr(
        indexer.DeviceOperator, "get_dsv41_packed_cache_ops", lambda: None if case == "unpacked" else True
    )
    monkeypatch.setattr(indexer, "register_indexer_warmup", Mock())
    monkeypatch.setattr(indexer._QUANTIZE_INDEXER_QUERY_KERNEL, "register_warmup", Mock())
    kernel = Mock()
    module = SimpleNamespace(indexer_prologue_qw=kernel) if case == "mxfp8" else None
    monkeypatch.setitem(sys.modules, "ops.indexer_prologue_qw_vllm", module)

    vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=16384))
    layer = indexer.DeepseekV41Indexer(config, False, vllm_config, "indexer", 4, main_q_projection=main_q)
    assert layer.fused_prologue_qw is (kernel if case == "mxfp8" else None)
    for projection in (index_q, weights_proj):
        assert getattr(projection, "skip_weight_nz_conversion", False) is (case == "mxfp8")


@pytest.mark.parametrize("reload_mode", ["direct", "layerwise"])
def test_indexer_qw_reload_preserves_linear_layout_and_graph_inputs(monkeypatch, reload_mode):
    from vllm_ascend.models.deepseek_v41 import indexer

    # A format cast allocates distinct storage on the device.
    def format_cast(tensor, fmt):
        assert fmt == indexer.ACL_FORMAT_FRACTAL_NZ
        return tensor.contiguous().clone()

    monkeypatch.setattr(torch_npu, "npu_format_cast", format_cast)
    layer = indexer.DeepseekV41Indexer.__new__(indexer.DeepseekV41Indexer)
    torch.nn.Module.__init__(layer)
    layer.n_heads, layer.width, layer.rope_width = 2, 3, 2
    layer.weights_scale = 1.0
    layer.fused_prologue_qw = Mock()
    layer.wq_b = torch.nn.Module()
    layer.weights_proj = torch.nn.Module()
    # Use the post-linear shapes. Only the QW hook changes the layout under test.
    layer.wq_b.weight = torch.nn.Parameter(torch.zeros(4, 6))
    layer.wq_b.weight_scale = torch.nn.Parameter(torch.zeros(1, 6, 2, dtype=torch.uint8), requires_grad=False)
    layer.weights_proj.weight = torch.nn.Parameter(torch.zeros(2, 4, dtype=torch.bfloat16))
    config = SimpleNamespace(dtype=torch.bfloat16, quantization=None, word_embeddings_untied_by_checkpoint=False)
    monkeypatch.setattr(envs, "VLLM_RELOAD_MODE", reload_mode)
    for param in layer.parameters():
        param.weight_loader = default_weight_loader
    if reload_mode == "layerwise":
        record_metadata_for_reloading(layer)
    original = [(p.data_ptr(), p.shape, p.stride()) for p in layer.parameters()]
    rope = torch.zeros(1, layer.rope_width)
    with torch.no_grad():
        process_weights_after_loading(layer, config, torch.device("cpu"))
        layer.project_fused(None, None, None, rope, rope)
        args = layer.fused_prologue_qw.call_args.args
        captured = [args[i].data_ptr() for i in (2, 3, 5)]
        for step in (1, 2):
            start_reload(layer)
            # Layerwise processing can replace a module's parameter dictionary during a load.
            for param in list(layer.parameters()):
                value = torch.arange(param.numel()).reshape(param.shape).to(param.dtype) + step
                param.weight_loader(param, value)
            finish_reload(layer, config, torch.device("cpu"))
            assert [(p.data_ptr(), p.shape, p.stride()) for p in layer.parameters()] == original
            layer.project_fused(None, None, None, rope, rope)
            _, _, wqb, ww, _, qw_scale, *_ = layer.fused_prologue_qw.call_args.args
            assert [t.data_ptr() for t in (wqb, ww, qw_scale)] == captured
            assert ww.data_ptr() != layer.weights_proj.weight.data_ptr()
            assert torch.equal(wqb, layer.wq_b.weight.T)
            assert torch.equal(ww, layer.weights_proj.weight)
            assert torch.equal(qw_scale, layer.wq_b.weight_scale.transpose(0, 1))
            assert ww[0, 0] == step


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
