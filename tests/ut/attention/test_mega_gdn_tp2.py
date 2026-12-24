# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import mega_gdn as mg


@pytest.mark.parametrize("columns", [48, 64, 96])
def test_nz_round_trip(columns):
    weight = torch.arange(32 * columns, dtype=torch.int8).view(32, columns)
    packed = mg.pack_decode_weight(weight)
    assert packed.shape == ((columns + 31) // 32, 2, 16, 32)
    unpacked = packed.permute(1, 2, 0, 3).reshape(32, -1)
    assert torch.equal(unpacked[:, :columns], weight)
    assert not unpacked[:, columns:].any()


@pytest.mark.parametrize("prefill", [False, True])
def test_decode_shares_native_weight(monkeypatch, prefill):
    storage = torch.arange(2 * 16 * 16 * 32, dtype=torch.int8)
    native = storage[: 256 * 48].view(256, 48)
    alias = storage.view(2, 16, 16, 32)
    dense = alias.permute(1, 2, 0, 3).reshape(256, 64)[:, :48].contiguous()
    proj = NS(weight=native, weight_scale=torch.ones(48))
    monkeypatch.setattr(mg.torch_npu, "get_npu_format", lambda x: 29 if x is native else 2)
    monkeypatch.setattr(mg, "enable_custom_op", lambda: True)
    monkeypatch.setattr(torch.ops, "_C_ascend", NS(mega_gdn_nz_alias=lambda x: alias))

    def to_nd(x):
        if x is native:
            assert prefill, "Decode-only initialization must not unpack the native weight"
            return dense
        return x

    monkeypatch.setattr(mg, "_nd", to_nd)
    prefill_weight, packed, scale = mg._projection(proj, 256, 48, True, prefill)
    assert packed.data_ptr() == native.data_ptr()
    assert prefill_weight is (dense if prefill else None)
    assert scale.dtype == torch.bfloat16 and scale.shape == (48,)


@pytest.mark.parametrize(
    "layout,decode,enabled,has_op",
    [
        (2, True, True, True),
        (29, False, True, True),
        (29, True, False, True),
        (29, True, True, False),
        (29, True, True, True),
    ],
)
def test_int8_weights_without_alias(monkeypatch, layout, decode, enabled, has_op):
    weight = torch.arange(32 * 48, dtype=torch.int8).view(32, 48)
    proj = NS(weight=weight, weight_scale=torch.ones(48))
    monkeypatch.setattr(mg.torch_npu, "get_npu_format", lambda x: layout if x is weight else 2)
    monkeypatch.setattr(mg, "enable_custom_op", lambda: enabled)
    alias = Mock(return_value=None)
    monkeypatch.setattr(torch.ops, "_C_ascend", NS(mega_gdn_nz_alias=alias) if has_op else NS())
    monkeypatch.setattr(mg, "_nd", lambda x: x)
    dense, packed, scale = mg._projection(proj, 32, 48, decode, not decode)
    if decode:
        assert dense is None
        assert torch.equal(packed, mg.pack_decode_weight(weight))
    else:
        assert packed is None and torch.equal(dense, weight)
    assert scale.numel() == 48
    assert alias.called == (layout == 29 and decode and enabled and has_op)


@pytest.fixture
def layer(monkeypatch):
    monkeypatch.setattr(mg, "get_ascend_device_type", lambda: mg.AscendDeviceType.A3)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    parallel = NS(pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1)
    cache = NS(use_replayssm=False, mamba_ssm_cache_dtype="float32")
    model = NS(dtype=torch.bfloat16, hf_text_config=NS(model_type="qwen3_5_text"), enable_sleep_mode=False)

    def projection(o, i):
        return NS(weight=torch.empty((o, i), dtype=torch.bfloat16, device="meta"), reduce_results=True)

    return NS(
        _mega_prefill=True,
        _mega_decode=False,
        hidden_size=5120,
        num_k_heads=16,
        num_v_heads=48,
        tp_size=2,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        gqa_interleaved_layout=False,
        use_gdn_recoverssm=False,
        in_proj_qkvz=projection(8192, 5120),
        in_proj_ba=projection(48, 5120),
        out_proj=projection(5120, 3072),
        get_state_dtype=lambda: (torch.bfloat16, torch.float32),
        layer_norm_epsilon=1e-6,
        vllm_config=NS(
            lora_config=None,
            model_config=model,
            parallel_config=parallel,
            cache_config=cache,
            kv_transfer_config=None,
            weight_transfer_config=None,
        ),
        kv_cache=(torch.zeros((4, 6, 8), dtype=torch.bfloat16), torch.zeros((4, 2, 4, 4))),
        forward=Mock(return_value=torch.zeros((4, 2))),
    )


@pytest.fixture
def meta():
    return NS(
        num_prefills=2,
        num_decodes=0,
        num_spec_decodes=0,
        non_spec_token_indx=None,
        num_prefill_tokens=3,
        prefill_state_indices=torch.tensor([1, 2]),
        prefill_has_initial_state=torch.tensor([False, True]),
        prefill_query_start_loc=torch.tensor([0, 1, 3]),
    )


@pytest.mark.parametrize(
    "recover,prefill_op,decode_op,expected",
    [
        (False, True, True, (True, False)),
        (True, True, True, (True, True)),
        (True, True, False, (True, False)),
        (True, False, True, (False, True)),
        (False, False, True, None),
        (True, False, False, None),
    ],
)
def test_automatic_dispatch(monkeypatch, layer, recover, prefill_op, decode_op, expected):
    qwen = NS()
    if prefill_op:
        qwen.mega_gdn_prefill = Mock()
    if decode_op:
        qwen.mega_gdn_decode = Mock()
    monkeypatch.setitem(sys.modules, "flashinfer", NS(qwen=qwen))
    layer.use_gdn_recoverssm = recover
    layer.vllm_config.cache_config.use_replayssm = recover
    mg.configure_mega_gdn(layer)
    assert getattr(layer, "_use_mega_gdn", False) is (expected is not None)
    if expected:
        assert (layer._mega_prefill, layer._mega_decode) == expected
    assert layer.vllm_config.cache_config.use_replayssm is recover


@pytest.mark.parametrize("wheel", [None, NS()])
def test_missing_flashinfer_or_qwen_keeps_native(monkeypatch, layer, wheel):
    monkeypatch.setitem(sys.modules, "flashinfer", wheel)
    mg.configure_mega_gdn(layer)
    assert not getattr(layer, "_use_mega_gdn", False)


@pytest.mark.parametrize(
    "role,ssm,expected",
    [
        ("producer", torch.float32, (True, False)),
        ("consumer", torch.float32, (False, True)),
        ("both", torch.float32, (True, True)),
        ("both", torch.bfloat16, (False, True)),
    ],
)
def test_select_by_cache_and_kv_role(monkeypatch, layer, role, ssm, expected):
    monkeypatch.setitem(sys.modules, "flashinfer", NS(qwen=NS(mega_gdn_prefill=Mock(), mega_gdn_decode=Mock())))
    layer.use_gdn_recoverssm = layer.vllm_config.cache_config.use_replayssm = True
    layer.get_state_dtype = lambda: (torch.bfloat16, ssm, torch.float32)
    layer.vllm_config.kv_transfer_config = NS(is_kv_producer=role != "consumer", is_kv_consumer=role != "producer")
    mg.configure_mega_gdn(layer)
    assert layer._use_mega_gdn
    assert (layer._mega_prefill, layer._mega_decode) == expected


@pytest.mark.parametrize("case", ["tp", "device", "lora", "state", "reload", "layout", "quantization", "shape"])
def test_unsupported_layer_stays_native(monkeypatch, layer, case):
    monkeypatch.setitem(sys.modules, "flashinfer", NS(qwen=NS(mega_gdn_prefill=Mock(), mega_gdn_decode=Mock())))
    if case == "tp":
        layer.tp_size = 1
    elif case == "device":
        monkeypatch.setattr(mg, "get_ascend_device_type", lambda: mg.AscendDeviceType.A2)
    elif case == "lora":
        layer.vllm_config.lora_config = object()
    elif case == "state":
        layer.get_state_dtype = lambda: (torch.bfloat16, torch.bfloat16)
    elif case == "reload":
        layer.vllm_config.weight_transfer_config = object()
    elif case == "layout":
        layer.gqa_interleaved_layout = True
    elif case == "quantization":
        layer.in_proj_ba.weight = layer.in_proj_ba.weight.to(torch.int8)
        layer.in_proj_ba.weight_scale = torch.ones(48)
    elif case == "shape":
        layer.in_proj_ba.weight = layer.in_proj_ba.weight[:32]
    mg.configure_mega_gdn(layer)
    assert not getattr(layer, "_use_mega_gdn", False)


def test_dynamic_int8_scale_count(monkeypatch, layer):
    from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod

    monkeypatch.setitem(sys.modules, "flashinfer", NS(qwen=NS(mega_gdn_prefill=Mock())))
    proj = layer.in_proj_ba
    proj.weight = proj.weight.to(torch.int8)
    proj.quant_method = NS(quant_method=AscendW8A8DynamicLinearMethod())
    proj.weight_scale = torch.ones(64)
    mg.configure_mega_gdn(layer)
    assert not getattr(layer, "_use_mega_gdn", False)
    proj.weight_scale = torch.ones(48, 1)
    mg.configure_mega_gdn(layer)
    assert layer._use_mega_gdn and layer._mega_prefill


@pytest.mark.parametrize(
    "pages,offsets,ok",
    [
        ([2, 1], [0, 3, 5], True),
        ([0, 2], [0, 3, 5], False),
        ([1, 1], [0, 3, 5], False),
        ([1, 3], [0, 3, 5], False),
        ([1, 2], [0, 5, 5], False),
        ([1, 2], [0, 3, 4], False),
    ],
)
def test_prefill_pages(pages, offsets, ok):
    meta = NS(
        num_prefills=2,
        prefill_state_indices=torch.tensor(pages),
        prefill_query_start_loc=torch.tensor(offsets),
        prefill_has_initial_state=torch.tensor([False, True]),
    )
    result = mg._prefill_args(meta, 5, 3)
    assert (result is not None) is ok
    if ok:
        assert result[0].dtype == result[2].dtype == torch.int32
        assert result[1].dtype == torch.bool
        assert mg._prefill_args(meta, 5, 3) is result
        meta.prefill_state_indices = torch.tensor([0, 1])
        assert mg._prefill_args(meta, 5, 3) is None


def test_profile_prepares_weights_before_native_forward(monkeypatch, layer):
    x = torch.ones((4, 2), dtype=torch.bfloat16)
    monkeypatch.setattr(mg, "get_forward_context", lambda: NS(attn_metadata=None, no_compile_layers={"a": layer}))
    monkeypatch.setattr(mg, "_weights", lambda layer: setattr(layer, "_mega_weights", ()))
    layer.forward.side_effect = lambda x, **kwargs: x if hasattr(layer, "_mega_weights") else None
    assert mg._mega_gdn(x, "a") is x
    layer.forward.assert_called_once_with(x, _native_only=True)


def test_batch_dispatch(monkeypatch):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    layer = NS(
        _mega_prefill=True, _mega_decode=True, kv_cache=[torch.empty(1, dtype=torch.bfloat16), torch.empty(1), None]
    )
    x = torch.empty((8, 1), dtype=torch.bfloat16)
    meta = NS(
        num_decodes=0,
        num_prefills=1,
        num_spec_decodes=0,
        non_spec_token_indx=None,
        num_prefill_tokens=8,
        num_spec_decode_tokens=8,
    )
    assert mg._phase(layer, meta, x) == "prefill"
    meta.checkpoint = object()
    assert mg._phase(layer, meta, x) is None
    meta.checkpoint = None
    meta.num_spec_decodes = 2
    assert mg._phase(layer, meta, x) is None
    meta.num_prefills = 0
    assert mg._phase(layer, meta, x) == "decode"
    meta.num_decodes = 1
    assert mg._phase(layer, meta, x) is None
    meta.num_spec_decodes = 0
    assert mg._phase(layer, meta, x) is None


@pytest.mark.parametrize("reduce", [True, False])
def test_decode_reduction(monkeypatch, reduce):
    x = torch.ones((4, 2), dtype=torch.bfloat16)
    meta = NS(
        num_decodes=0,
        num_prefills=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=4,
        spec_state_indices_tensor=torch.tensor([[3]]),
        spec_decode_metadata=NS(spec_causal_conv1d=NS(query_start_loc=torch.tensor([0, 4]))),
    )
    layer = NS(_mega_decode=True, kv_cache=[None] * 3, layer_norm_epsilon=1e-6, out_proj=NS(reduce_results=reduce))
    ctx = NS(no_compile_layers={"a": layer}, attn_metadata={"a": meta})
    monkeypatch.setattr(mg, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(mg, "_weights", lambda _: ((None,) * 3,) * 3 + ((),))
    monkeypatch.setattr(mg, "_nd", lambda a: a)
    monkeypatch.setattr(mg, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr(mg, "maybe_save_kv_layer_to_connector", Mock())
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setitem(sys.modules, "flashinfer", NS(qwen=NS(mega_gdn_decode=Mock(return_value=x))))
    collective = Mock(return_value=2 * x)
    monkeypatch.setattr(mg, "tensor_model_parallel_all_reduce", collective)
    assert torch.equal(mg._mega_gdn(x, "a"), 2 * x if reduce else x)
    assert collective.call_count == int(reduce)


@pytest.mark.parametrize(
    "changes",
    [
        dict(num_prefills=0, num_spec_decodes=1),
        dict(num_decodes=1),
        dict(num_spec_decodes=1),
        dict(checkpoint=object()),
        dict(num_prefill_tokens=5),
        dict(prefill_state_indices=torch.tensor([0, 1])),
    ],
)
def test_native_fallback(monkeypatch, layer, meta, changes):
    vars(meta).update(changes)
    x = torch.ones((4, 2), dtype=torch.bfloat16)
    monkeypatch.setattr(
        mg, "get_forward_context", lambda: NS(attn_metadata={"a": meta}, no_compile_layers={"a": layer})
    )
    assert not mg._mega_gdn(x, "a").any()
    layer.forward.assert_called_once_with(x, _native_only=True)


@pytest.mark.parametrize("reduce", [True, False])
def test_prefill_updates_native_caches_and_reduces_once(monkeypatch, layer, meta, reduce):
    x = torch.ones((4, 2), dtype=torch.bfloat16)
    layer.out_proj.reduce_results = reduce

    def kernel(*args, **kw):
        assert len(args) == 16 and args[0].shape == (3, 2)
        assert args[11] is layer.kv_cache[0] and args[12] is layer.kv_cache[1]
        assert args[13].tolist() == [1, 2] and args[14].tolist() == [False, True]
        assert args[15].tolist() == [0, 1, 3]
        assert (kw["num_k_heads"], kw["num_v_heads"]) == (8, 24)
        args[12][1].fill_(7)
        return args[0]

    monkeypatch.setattr(
        mg, "get_forward_context", lambda: NS(attn_metadata={"a": meta}, no_compile_layers={"a": layer})
    )
    monkeypatch.setitem(sys.modules, "flashinfer", NS(qwen=NS(mega_gdn_prefill=kernel)))
    monkeypatch.setattr(mg, "_nd", lambda t: t)
    monkeypatch.setattr(mg, "_weights", lambda layer: ((None,) * 3,) * 3 + ((None,) * 4,))
    monkeypatch.setattr(mg, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr(mg, "maybe_save_kv_layer_to_connector", Mock())
    monkeypatch.setattr(mg, "tensor_model_parallel_all_reduce", lambda t: 2 * t)
    result = mg._mega_gdn(x, "a")
    assert (result[:3] == (2 if reduce else 1)).all() and not result[3].any()
    assert (layer.kv_cache[1][1] == 7).all() and not layer.kv_cache[1][0].any()
