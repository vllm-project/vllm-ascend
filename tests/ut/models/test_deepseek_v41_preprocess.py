# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu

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
    cache_on_main = a5_batch in {"prefill", "mixed", "dummy"}
    store = trace.index(("main" if cache_on_main else "aux", "cache", "scatter"))
    q_rope = trace.index(("main", "rope", "apply"))
    if cache_on_main:
        join = trace.index(("main", "join", "aux"))
        assert join < store
        assert join < q_rope
    else:
        swa_done = trace[store + 1]
        assert swa_done[:2] == ("aux", "record")
        join = trace.index(("main", "wait", swa_done[2]))
        assert store < join
        assert q_rope < join


def test_swa_aux_vector_core_budget_and_stream_limit(monkeypatch):
    from vllm_ascend.attention import dsa_v1
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.ops.triton import dsv41_swa_rope, triton_utils

    monkeypatch.setattr(dsv41_swa_rope, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    monkeypatch.setattr(triton_utils, "get_vectorcore_num", lambda: 40)
    assert dsv41_swa_rope.swa_aux_vector_core_budget() == 8

    # Unavailable vector-core count must disable budgeting rather than fall back to 40.
    monkeypatch.setattr(triton_utils, "get_vectorcore_num", lambda: 0)
    monkeypatch.setattr(torch_npu.npu, "get_device_limit", lambda _dev: {}, raising=False)
    assert dsv41_swa_rope.swa_aux_vector_core_budget() == 0

    # Non-A3 devices (A2 48-core owned by #21183, 310P 12-core, A5) return 0 (unthrottled).
    monkeypatch.setattr(triton_utils, "get_vectorcore_num", lambda: 48)
    monkeypatch.setattr(dsv41_swa_rope, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    assert dsv41_swa_rope.swa_aux_vector_core_budget() == 0

    monkeypatch.setattr(triton_utils, "get_vectorcore_num", lambda: 12)
    monkeypatch.setattr(dsv41_swa_rope, "get_ascend_device_type", lambda: AscendDeviceType._310P)
    assert dsv41_swa_rope.swa_aux_vector_core_budget() == 0

    monkeypatch.setattr(dsv41_swa_rope, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    monkeypatch.setattr(triton_utils, "get_vectorcore_num", lambda: 40)
    calls: list[tuple[object, int, int]] = []
    monkeypatch.setattr(
        torch_npu.npu,
        "set_stream_limit",
        lambda stream, cube, vec: calls.append((stream, cube, vec)),
        raising=False,
    )
    fake_stream = object()
    monkeypatch.setattr(dsa_v1, "_DSV4_DSA_OVERLAP_STREAM", None)
    monkeypatch.setattr(torch_npu.npu, "Stream", lambda: fake_stream)
    assert dsa_v1.dsv4_dsa_overlap_stream() is fake_stream
    assert dsa_v1.dsv4_dsa_overlap_stream() is fake_stream
    assert calls == [(fake_stream, -1, 8)]

    # Non-A3 must not invoke set_stream_limit on stream creation.
    calls.clear()
    monkeypatch.setattr(dsv41_swa_rope, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    monkeypatch.setattr(dsa_v1, "_DSV4_DSA_OVERLAP_STREAM", None)
    assert dsa_v1.dsv4_dsa_overlap_stream() is fake_stream
    assert calls == []

    # Main stream (including distinct wrapper with same NPU stream identity) must never be throttled.
    monkeypatch.setattr(dsv41_swa_rope, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    main_stream = SimpleNamespace(device_type=20, device_index=0, stream_id=101)
    main_alias = SimpleNamespace(device_type=20, device_index=0, stream_id=101)
    aux_stream = SimpleNamespace(device_type=20, device_index=0, stream_id=202)
    aux_alias = SimpleNamespace(device_type=20, device_index=0, stream_id=202)
    monkeypatch.setattr(torch_npu.npu, "current_stream", lambda: main_stream, raising=False)
    calls.clear()
    assert dsa_v1._ensure_aux_stream_vector_limit(main_stream) is main_stream
    assert dsa_v1._ensure_aux_stream_vector_limit(main_alias) is main_alias
    assert calls == []
    assert dsa_v1._ensure_aux_stream_vector_limit(aux_stream) is aux_stream
    assert dsa_v1._ensure_aux_stream_vector_limit(aux_alias) is aux_alias
    assert calls == [(aux_stream, -1, 8), (aux_alias, -1, 8)]


def test_store_swa_with_rope_caps_persistent_grid(monkeypatch):
    from vllm_ascend.ops.triton import dsv41_swa_rope

    launched: list[tuple[int, ...]] = []
    launched_kwargs: list[dict[str, object]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            launched.append(grid)

            def _launch(*args, **kwargs):
                launched_kwargs.append(kwargs)

            return _launch

    monkeypatch.setattr(dsv41_swa_rope, "swa_aux_vector_core_budget", lambda: 8)
    monkeypatch.setattr(dsv41_swa_rope, "_store_swa_with_rope_kernel", _FakeKernel())
    monkeypatch.setattr(dsv41_swa_rope.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), raising=False)

    for num_tokens, expected_grid in ((6, (6,)), (384, (8,))):
        kv = torch.empty((num_tokens, 512), dtype=torch.bfloat16)
        cos = torch.empty((num_tokens, 1, 1, 64), dtype=torch.float32)
        sin = torch.empty((num_tokens, 1, 1, 64), dtype=torch.float32)
        cache = torch.empty((16, 128, 1, 512), dtype=torch.bfloat16)
        slots = torch.zeros((num_tokens, 2), dtype=torch.int32)
        dsv41_swa_rope.store_swa_with_rope(
            kv,
            cos,
            sin,
            cache,
            slots,
            head_dim=512,
            nope_head_dim=448,
        )
        assert launched[-1] == expected_grid
        assert launched_kwargs[-1]["enable_fp_fusion"] is False


def test_can_store_swa_with_rope_rejects_internal_npu_format(monkeypatch):
    from vllm_ascend.ops.triton import dsv41_swa_rope

    class _FakeNpuTensor:
        def __init__(self, shape, dtype, *, device_index=0, internal_format=False):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = SimpleNamespace(type="npu", index=device_index)
            self.internal_format = internal_format

        def stride(self, dim):
            return 1

    monkeypatch.setattr(dsv41_swa_rope, "is_internal_npu_format", lambda t: getattr(t, "internal_format", False))
    monkeypatch.setattr(dsv41_swa_rope, "swa_aux_vector_core_budget", lambda: 8)

    def _make_inputs(**overrides):
        tensors = {
            "kv": _FakeNpuTensor((6, 512), torch.bfloat16),
            "cos": _FakeNpuTensor((6, 1, 1, 64), torch.float32),
            "sin": _FakeNpuTensor((6, 1, 1, 64), torch.float32),
            "cache": _FakeNpuTensor((16, 128, 1, 512), torch.bfloat16),
            "slots": _FakeNpuTensor((6, 2), torch.int32),
        }
        tensors.update(overrides)
        return tensors["kv"], tensors["cos"], tensors["sin"], tensors["cache"], tensors["slots"]

    assert dsv41_swa_rope.can_store_swa_with_rope(*_make_inputs(), head_dim=512, nope_head_dim=448)
    assert not dsv41_swa_rope.can_store_swa_with_rope(
        *_make_inputs(cache=_FakeNpuTensor((16, 128, 1, 512), torch.bfloat16, internal_format=True)),
        head_dim=512,
        nope_head_dim=448,
    )
    assert not dsv41_swa_rope.can_store_swa_with_rope(
        *_make_inputs(slots=_FakeNpuTensor((6, 2), torch.int32, device_index=1)),
        head_dim=512,
        nope_head_dim=448,
    )
    # Non-A3 budget == 0 rejects fused store cleanly so A2 (#21183) is unaffected.
    monkeypatch.setattr(dsv41_swa_rope, "swa_aux_vector_core_budget", lambda: 0)
    assert not dsv41_swa_rope.can_store_swa_with_rope(*_make_inputs(), head_dim=512, nope_head_dim=448)


def test_dsv4_dsa_stream_switch_scoped_tls_sync(monkeypatch):
    from vllm_ascend.attention import dsa_v1

    main_stream = SimpleNamespace(npu_stream=0x1111)
    same_alias = SimpleNamespace(npu_stream=0x1111)
    aux_stream = SimpleNamespace(npu_stream=0x2222)
    stub_stream = SimpleNamespace(npu_stream=0)
    trace: list[tuple] = []

    class _FakeStreamCtx:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            trace.append(("stream_enter", getattr(self.stream, "npu_stream", None)))
            return self.stream

        def __exit__(self, exc_type, exc_val, exc_tb):
            trace.append(("stream_exit", getattr(self.stream, "npu_stream", None)))
            return False

    def _use_res(handle: int) -> int:
        trace.append(("use_res", handle))
        return 0

    monkeypatch.setattr(torch.npu, "current_stream", lambda: main_stream)
    monkeypatch.setattr(torch.npu, "stream", _FakeStreamCtx)
    monkeypatch.setattr(dsa_v1, "_get_aclrt_use_stream_res", lambda: _use_res)

    # Disabled switch is a pure no-op.
    with dsa_v1.dsv4_dsa_stream_switch(aux_stream, enabled=False):
        trace.append(("disabled_body",))
    assert trace == [("disabled_body",)]

    # CPU stub (npu_stream == 0) and non-int handles skip C calls.
    trace.clear()
    for bad_handle in (0, Mock(), True, False, "0x1234", None):
        with dsa_v1.dsv4_dsa_stream_switch(SimpleNamespace(npu_stream=bad_handle)):
            pass
    assert not any(item[0] == "use_res" for item in trace)

    # Same-stream fast path skips aclrtUseStreamResInCurrentThread.
    trace.clear()
    with dsa_v1.dsv4_dsa_stream_switch(same_alias):
        pass
    assert not any(item[0] == "use_res" for item in trace)

    # Normal enter/exit and exception-safe exit restore.
    trace.clear()
    with dsa_v1.dsv4_dsa_stream_switch(aux_stream):
        trace.append(("body",))
    assert trace == [
        ("stream_enter", 0x2222),
        ("use_res", 0x2222),
        ("body",),
        ("stream_exit", 0x2222),
        ("use_res", 0x1111),
    ]

    trace.clear()
    with pytest.raises(RuntimeError, match="boom"), dsa_v1.dsv4_dsa_stream_switch(aux_stream):
        trace.append(("body_err",))
        raise RuntimeError("boom")
    assert trace == [
        ("stream_enter", 0x2222),
        ("use_res", 0x2222),
        ("body_err",),
        ("stream_exit", 0x2222),
        ("use_res", 0x1111),
    ]
    _ = stub_stream
