# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import os
import types
from types import SimpleNamespace
from unittest import mock

import torch

from vllm_ascend.models.glm5next.ops import direct_kda_3in1_a3 as mod


def _make_fake_o_norm(dev: torch.device, eps: float = 1e-6):
    def _forward_native(self, x, g):
        return x

    _forward_native.__module__ = "vllm.third_party.flash_linear_attention.ops.kda"
    cls = type(
        "FusedRMSNormGated",
        (),
        {
            "__module__": "vllm.third_party.flash_linear_attention.ops.kda",
            "forward_native": _forward_native,
        },
    )
    obj = cls()
    obj._forward_method = obj.forward_native
    obj.activation = "sigmoid"
    obj.bias = None
    obj.norm_before_gate = True
    obj.group_size = None
    obj.weight = torch.ones(128, dtype=torch.float32, device=dev)
    obj.eps = eps
    obj._forward_hooks = {}
    obj._forward_pre_hooks = {}
    return obj


def test_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_KDA_3IN1_AIV", raising=False)
    assert mod.is_direct_kda_3in1_enabled() is False
    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "1")
    assert mod.is_direct_kda_3in1_enabled() is True


def test_off_path_zero_bridge_calls(monkeypatch):
    """Flag OFF must perform zero op lookups, device queries, or os.getenv calls on KDA forward."""
    from vllm_ascend.models.glm5next import kda as kda_mod

    monkeypatch.delenv("VLLM_ASCEND_KDA_3IN1_AIV", raising=False)
    with (
        mock.patch.object(mod, "_get_native_op", side_effect=AssertionError("op lookup while OFF")),
        mock.patch.object(mod, "_get_a3_and_aiv_cores", side_effect=AssertionError("device query while OFF")),
        mock.patch.object(mod, "_is_stream_capturing", side_effect=AssertionError("capture query while OFF")),
    ):
        assert mod.preload_direct_kda_3in1_ext(torch.device("cpu")) is False

    layer = torch.nn.Module.__new__(kda_mod.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer.0"
    layer.local_num_heads = 4
    layer.head_dim = 128
    layer.local_projection_size = 512
    layer.fg_bmm_merge = False
    layer.kda_lower_bound = -5.0
    layer._conv_state_dim_first = False
    layer._kda_3in1_enabled = False
    layer.num_spec = 0
    layer.pad_mask_writeback = False
    layer.A_log = torch.zeros(4, dtype=torch.float32)
    layer.dt_bias = torch.zeros(512, dtype=torch.float32)
    conv_backing = torch.zeros((4, 5, 1536), dtype=torch.bfloat16)
    layer.kv_cache = (conv_backing[:, :3, :], torch.zeros((4, 4, 128, 128), dtype=torch.float32))
    layer._merged_conv_weight = torch.zeros((4, 1536), dtype=torch.bfloat16)
    proj_dim = 3 * 512 + 4 + 2 * 128
    layer.in_proj_qkvbfg_a = lambda x: (torch.zeros((x.size(0), proj_dim), dtype=x.dtype),)
    layer.f_b_proj = lambda x: (torch.zeros((x.size(0), 512), dtype=x.dtype),)
    layer.g_b_proj = lambda x: (torch.zeros((x.size(0), 512), dtype=x.dtype),)
    o_norm_calls = []
    layer.o_norm = lambda x, g: (o_norm_calls.append((x.shape, g.shape)) or x)
    layer._finalize_o_proj = lambda x: x

    cu_dec = torch.tensor([0, 1, 2], dtype=torch.int32)
    conv_ids = torch.tensor([0, 1], dtype=torch.int32)
    ssm_ids = torch.tensor([0, 1], dtype=torch.int32)
    meta_dec = SimpleNamespace(
        num_prefills=0,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=2,
        non_spec_query_start_loc=cu_dec,
        non_spec_state_indices_tensor=ssm_ids,
        non_spec_token_indx=None,
        non_spec_decode_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(query_start_loc=cu_dec, cache_indices=conv_ids)
        ),
        spec_sequence_masks=None,
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        spec_token_indx=None,
        num_accepted_tokens=None,
        num_spec_decodes=0,
        spec_decode_metadata=None,
    )

    conv_calls = []
    rec_calls = []

    def _stub_conv(x, *_a, **_kw):
        conv_calls.append(x.shape)
        return x

    def _stub_rec(*_a, output_buffer=None, **_kw):
        rec_calls.append(output_buffer is not None)
        return output_buffer

    with (
        mock.patch.object(kda_mod, "GDNAttentionMetadata", SimpleNamespace),
        mock.patch.object(
            kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer.0": meta_dec})
        ),
        mock.patch.object(kda_mod, "wait_for_kv_layer_from_connector"),
        mock.patch.object(kda_mod, "record_attention_compute_start"),
        mock.patch.object(kda_mod, "maybe_save_kv_layer_to_connector"),
        mock.patch.object(kda_mod, "causal_conv1d", side_effect=_stub_conv),
        mock.patch.object(kda_mod, "recurrent_kda", side_effect=_stub_rec),
        mock.patch.object(kda_mod, "try_direct_kda_3in1", side_effect=AssertionError("3in1 called while OFF")),
        mock.patch.object(kda_mod, "preload_direct_kda_3in1_ext", side_effect=AssertionError("preload while OFF")),
        mock.patch.object(os, "getenv", side_effect=AssertionError("os.getenv called on OFF hot path")),
    ):
        out = layer.forward(torch.zeros((2, 64), dtype=torch.bfloat16), torch.zeros((2,), dtype=torch.int64))
    assert out.shape == (2, 512)
    assert conv_calls == [(2, 1536)]
    assert rec_calls == [True]
    assert len(o_norm_calls) == 1


def test_enabled_fallback_applies_o_norm_inplace_without_copy():
    """Enabled ineligible fallback must pass out=core_attn_out to Ascend o_norm to avoid full-tensor copy."""
    from vllm_ascend.models.glm5next import kda as kda_mod

    layer = torch.nn.Module.__new__(kda_mod.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer.0"
    layer.local_num_heads = 4
    layer.head_dim = 128
    layer.local_projection_size = 512
    layer.fg_bmm_merge = False
    layer.kda_lower_bound = -5.0
    layer._conv_state_dim_first = False
    layer._kda_3in1_enabled = True
    layer._o_norm_out_cache = None
    layer.num_spec = 0
    layer.pad_mask_writeback = False
    layer.A_log = torch.zeros(4, dtype=torch.float32)
    layer.dt_bias = torch.zeros(512, dtype=torch.float32)
    conv_backing = torch.zeros((4, 5, 1536), dtype=torch.bfloat16)
    layer.kv_cache = (conv_backing[:, :3, :], torch.zeros((4, 4, 128, 128), dtype=torch.float32))
    layer._merged_conv_weight = torch.zeros((4, 1536), dtype=torch.bfloat16)

    out_kwargs = []

    class _InplaceONorm:
        def _forward_method(self, x, g, out=None):
            out_kwargs.append(out is x)
            if out is not None:
                out.fill_(2.5)
                return out
            return torch.full_like(x, 2.5)

        def __call__(self, *args, **kwargs):
            return self._forward_method(*args, **kwargs)

    layer.o_norm = _InplaceONorm()
    core_out = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    g2 = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    with mock.patch.object(torch.Tensor, "copy_", side_effect=AssertionError("unexpected full-output copy_")):
        layer._apply_o_norm_inplace(core_out, g2)
    assert out_kwargs == [True]
    assert torch.equal(core_out, torch.full_like(core_out, 2.5))

    # Fallback when o_norm does not accept out= still copies cleanly into core_attn_out.
    layer.o_norm = lambda x, g: torch.full_like(x, 3.0)
    layer._apply_o_norm_inplace(core_out, g2)
    assert torch.equal(core_out, torch.full_like(core_out, 3.0))


def test_validate_o_norm_rejects_hooks_and_overrides():
    dev = torch.device("cpu")
    norm = _make_fake_o_norm(dev)
    assert mod._validate_o_norm(norm) is not None

    norm._forward_hooks = {1: lambda *args: None}
    assert mod._validate_o_norm(norm) is None
    norm._forward_hooks = {}

    norm._forward_pre_hooks = {1: lambda *args: None}
    assert mod._validate_o_norm(norm) is None
    norm._forward_pre_hooks = {}

    norm.forward = lambda x, g: x
    assert mod._validate_o_norm(norm) is None
    del norm.__dict__["forward"]

    norm.eps = True
    assert mod._validate_o_norm(norm) is None
    norm.eps = None
    assert mod._validate_o_norm(norm) is None
    norm.eps = 1e-6

    sub_cls = type(
        "CustomRMSNorm",
        (),
        {"__module__": "vllm.third_party.flash_linear_attention.ops.kda"},
    )
    sub = sub_cls()
    sub.activation = "sigmoid"
    sub.bias = None
    sub.norm_before_gate = True
    sub.group_size = None
    sub.weight = torch.ones(128, dtype=torch.float32, device=dev)
    sub.eps = 1e-6
    assert mod._validate_o_norm(sub) is None

    def _ascend_forward_oot(self, x, g):
        return x

    _ascend_forward_oot.__module__ = "vllm_ascend.ops.fused_rms_norm_gated"
    ascend_cls = type(
        "AscendFusedRMSNormGated",
        (),
        {
            "__module__": "vllm_ascend.ops.fused_rms_norm_gated",
            "forward_oot": _ascend_forward_oot,
        },
    )
    ascend_norm = ascend_cls()
    ascend_norm._forward_method = ascend_norm.forward_oot
    ascend_norm.activation = "sigmoid"
    ascend_norm.bias = None
    ascend_norm.norm_before_gate = True
    ascend_norm.group_size = None
    ascend_norm.weight = torch.ones(128, dtype=torch.float32, device=dev)
    ascend_norm.eps = 1e-6
    ascend_norm._forward_hooks = {}
    ascend_norm._forward_pre_hooks = {}
    assert mod._validate_o_norm(ascend_norm) is not None

    ascend_norm.forward_oot = lambda x, g: x
    assert mod._validate_o_norm(ascend_norm) is None
    del ascend_norm.__dict__["forward_oot"]
    assert mod._validate_o_norm(ascend_norm) is not None

    # Replacing cached _forward_method (which CustomOp.forward() actually calls) must reject,
    # including a spoofed callable mimicking __self__ and __func__ attributes.
    orig_fm = ascend_norm._forward_method
    ascend_norm._forward_method = lambda x, g: x
    assert mod._validate_o_norm(ascend_norm) is None
    other = ascend_cls()
    ascend_norm._forward_method = other.forward_oot
    assert mod._validate_o_norm(ascend_norm) is None

    def _spoofed(x, g):
        return x

    _spoofed.__self__ = ascend_norm
    _spoofed.__func__ = ascend_cls.forward_oot
    ascend_norm._forward_method = _spoofed
    assert mod._validate_o_norm(ascend_norm) is None

    class _SpoofedMethodObj:
        __class__ = types.MethodType

        def __init__(self, inst, fn):
            self.__self__ = inst
            self.__func__ = fn

        def __call__(self, x, g):
            return x

    ascend_norm._forward_method = _SpoofedMethodObj(ascend_norm, ascend_cls.forward_oot)
    assert mod._validate_o_norm(ascend_norm) is None
    ascend_norm._forward_method = orig_fm
    assert mod._validate_o_norm(ascend_norm) is not None


def test_validate_o_norm_real_registered_ascend_class():
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    from vllm_ascend.ops.fused_rms_norm_gated import AscendFusedRMSNormGated

    dev = torch.device("cpu")
    cfg = VllmConfig(compilation_config=CompilationConfig(custom_ops=["+fused_rms_norm_gated"]))
    with set_current_vllm_config(cfg):
        real_norm = FusedRMSNormGated(128, eps=1e-6, activation="sigmoid", device=dev)
    assert isinstance(real_norm, AscendFusedRMSNormGated)
    assert real_norm._forward_method.__self__ is real_norm
    assert real_norm._forward_method.__func__ is AscendFusedRMSNormGated.forward_oot
    assert mod._validate_o_norm(real_norm) is not None

    orig_fm = real_norm._forward_method
    real_norm._forward_method = lambda x, g, *a, **kw: x
    assert mod._validate_o_norm(real_norm) is None
    real_norm._forward_method = orig_fm
    assert mod._validate_o_norm(real_norm) is not None


def test_is_stream_capturing_fail_closed():
    fake_npu = SimpleNamespace(
        is_initialized=lambda: True,
        is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with mock.patch.object(torch, "npu", fake_npu, create=True):
        assert mod._is_stream_capturing(torch.device("npu:0")) is True


def test_validate_o_norm_rejects_global_hooks():
    dev = torch.device("cpu")
    norm = _make_fake_o_norm(dev)
    assert mod._validate_o_norm(norm) is not None
    handle = torch.nn.modules.module.register_module_forward_pre_hook(lambda _m, inp: inp)
    try:
        assert mod._validate_o_norm(norm) is None
    finally:
        handle.remove()


def test_cold_capture_and_runtime_soc_a3_mapping(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "1")
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.dict(mod._AIV_CORES_CACHE, {}, clear=True),
        mock.patch.object(mod, "_is_stream_capturing", return_value=True),
        mock.patch.object(mod, "enable_custom_op", side_effect=AssertionError("enable_custom_op in capture")),
    ):
        assert mod.preload_direct_kda_3in1_ext(torch.device("npu:0")) is False

    # Runtime SoC 220 maps to AscendDeviceType.A2 via community device_type_from_runtime_soc -> rejected.
    fake_a2 = SimpleNamespace(npu=SimpleNamespace(get_soc_version=lambda: 220))
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.dict(mod._AIV_CORES_CACHE, {}, clear=True),
        mock.patch.object(mod, "_is_stream_capturing", return_value=False),
        mock.patch.object(mod, "get_vectorcore_num", return_value=48),
        mock.patch.object(mod, "torch_npu", fake_a2),
    ):
        assert mod._get_a3_and_aiv_cores(torch.device("npu:0")) == (False, 0)

    # Runtime SoC 250 maps to AscendDeviceType.A3 even when conftest stubs _build_info as A2;
    # reuses community get_vectorcore_num() and accepts > 64 cores without an arbitrary cap.
    fake_a3 = SimpleNamespace(npu=SimpleNamespace(get_soc_version=lambda: 250))
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.dict(mod._AIV_CORES_CACHE, {}, clear=True),
        mock.patch.object(mod, "_is_stream_capturing", return_value=False),
        mock.patch.object(mod, "get_vectorcore_num", return_value=96),
        mock.patch.object(mod, "torch_npu", fake_a3),
    ):
        assert mod._get_a3_and_aiv_cores(torch.device("npu:0")) == (True, 96)

    # Uninitialized triton_utils triggers lazy init_device_properties_triton() then reads get_vectorcore_num().
    calls = {"n": 0, "inited": 0}

    def _lazy_vcores():
        calls["n"] += 1
        if calls["n"] == 1:
            raise AssertionError("not initialized")
        return 40

    def _lazy_init():
        calls["inited"] += 1

    fake_a3_255 = SimpleNamespace(npu=SimpleNamespace(get_soc_version=lambda: 255))
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.dict(mod._AIV_CORES_CACHE, {}, clear=True),
        mock.patch.object(mod, "_is_stream_capturing", return_value=False),
        mock.patch.object(mod, "get_vectorcore_num", side_effect=_lazy_vcores),
        mock.patch.object(mod, "init_device_properties_triton", side_effect=_lazy_init),
        mock.patch.object(mod, "torch_npu", fake_a3_255),
    ):
        assert mod._get_a3_and_aiv_cores(torch.device("npu:0")) == (True, 40)
    assert calls["inited"] == 1

    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.dict(mod._AIV_CORES_CACHE, {}, clear=True),
        mock.patch.object(mod, "_is_stream_capturing", return_value=False),
        mock.patch.object(mod, "get_vectorcore_num", return_value=0),
        mock.patch.object(mod, "init_device_properties_triton", return_value=None),
        mock.patch.object(mod, "torch_npu", fake_a3),
    ):
        assert mod._get_a3_and_aiv_cores(torch.device("npu:0")) is None


def test_max_batch_for_heads_scales_with_head_count():
    # Wave budget: B * H <= 3 * aiv_cores, capped at _KERNEL_MAX_B (32).
    assert mod._max_batch_for_heads(64, 40) == 1
    assert mod._max_batch_for_heads(32, 40) == 3
    assert mod._max_batch_for_heads(16, 40) == 7
    assert mod._max_batch_for_heads(8, 40) == 15
    assert mod._max_batch_for_heads(4, 40) == 30
    assert mod._max_batch_for_heads(64, 48) == 2
    assert mod._max_batch_for_heads(32, 48) == 4
    assert mod._max_batch_for_heads(16, 48) == 9
    assert mod._max_batch_for_heads(8, 48) == 18
    assert mod._max_batch_for_heads(4, 48) == 32
    assert mod._max_batch_for_heads(5, 48) == 28
    assert mod._max_batch_for_heads(1, 48) == 32
    assert mod._max_batch_for_heads(16, 96) == 18


def test_try_direct_kda_3in1_accepts_general_heads_and_packed_strides(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "1")
    fake_dev = torch.device("cpu")

    class _FakeNpuDevice:
        type = "npu"
        index = 0

        def __eq__(self, other):
            return isinstance(other, _FakeNpuDevice) and other.index == self.index

    fake_npu = _FakeNpuDevice()

    def _run_case(
        num_heads: int,
        packed_stride: int,
        batch: int,
        seq_per_req: int,
        num_spec: int,
        all_rows_active_single_token: bool = False,
        null_conv_slot_id: int = -1,
        cu_seqlens: torch.Tensor | None = None,
    ):
        dim = 3 * num_heads * 128
        proj = num_heads * 128
        tokens = batch * seq_per_req
        state_len = 2 + (num_spec + 1)
        packed = torch.empty((tokens, packed_stride), dtype=torch.bfloat16)
        qkv_raw = packed[:, :dim]
        raw_beta = packed[:, dim : dim + num_heads].unsqueeze(0)
        raw_gate1 = torch.empty((1, tokens, num_heads, 128), dtype=torch.bfloat16)
        gate2 = torch.empty((tokens, num_heads, 128), dtype=torch.bfloat16)
        conv_w = torch.empty((4, dim), dtype=torch.bfloat16)
        conv_backing = torch.empty((4, state_len + 2, dim), dtype=torch.bfloat16)
        conv_state = conv_backing[:, :state_len, :]
        ssm_state = torch.empty((4, num_heads, 128, 128), dtype=torch.float32)
        if cu_seqlens is None:
            cu_seqlens = torch.arange(0, tokens + 1, seq_per_req, dtype=torch.int32)
        conv_indices = torch.arange(batch, dtype=torch.int32)
        ssm_indices = torch.zeros((batch, seq_per_req), dtype=torch.int32)
        num_acc = torch.ones((batch,), dtype=torch.int32) if num_spec > 0 else None
        a_log = torch.zeros((num_heads,), dtype=torch.float32)
        dt_bias = torch.zeros((proj,), dtype=torch.float32)
        o_norm = _make_fake_o_norm(fake_dev)
        out_buf = torch.empty((1, tokens, num_heads, 128), dtype=torch.bfloat16)

        calls = []

        def _fake_op(*args):
            calls.append(args)
            return out_buf

        with (
            mock.patch.dict(mod._IS_A3_CACHE, {0: True}, clear=True),
            mock.patch.dict(mod._AIV_CORES_CACHE, {0: 48}, clear=True),
            mock.patch.object(
                mod, "_is_stream_capturing", side_effect=AssertionError("unexpected _is_stream_capturing on warm path")
            ),
            mock.patch.object(mod, "_get_native_op", return_value=_fake_op),
            mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=fake_npu),
        ):
            res = mod.try_direct_kda_3in1(
                qkv_raw,
                conv_w,
                conv_state,
                raw_gate1,
                raw_beta,
                gate2,
                ssm_state,
                cu_seqlens,
                conv_indices,
                ssm_indices,
                a_log,
                dt_bias,
                o_norm,
                lower_bound=-5.0,
                num_accepted_tokens=num_acc,
                output_buffer=out_buf,
                num_spec=num_spec,
                max_seq_len_per_req=seq_per_req,
                all_rows_active_single_token=all_rows_active_single_token,
                null_conv_slot_id=null_conv_slot_id,
            )
        return res, calls

    for heads, stride, b, seq, spec, all_active in (
        (4, 1796, 8, 4, 3, False),
        (8, 3336, 8, 2, 1, False),
        (16, 6416, 4, 4, 3, False),
        (16, 6416, 6, 4, 3, False),
        (16, 6416, 9, 4, 3, False),
        (32, 12576, 2, 1, 0, True),
        (64, 24896, 2, 4, 3, False),
        (5, 2181, 2, 3, 2, False),
    ):
        res, calls = _run_case(heads, stride, b, seq, spec, all_rows_active_single_token=all_active)
        assert res is not None, f"expected 3in1 hit for H={heads}, stride={stride}, B={b}, spec={spec}"
        assert len(calls) == 1
        assert calls[0][-1] == -1

    res_null0, calls_null0 = _run_case(16, 6416, 4, 4, 3, null_conv_slot_id=0)
    assert res_null0 is not None and len(calls_null0) == 1 and calls_null0[0][-1] == 0

    # Plain decode at T == B delegates host-proof and ACLGraph stream-capture enforcement to
    # direct_kda_3in1_binding.cpp without re-checking _is_stream_capturing on the warm Python path.
    res_plain_unproven, calls_plain_unproven = _run_case(4, 1796, 3, 1, 0, all_rows_active_single_token=False)
    assert res_plain_unproven is not None and len(calls_plain_unproven) == 1
    assert calls_plain_unproven[0][-2] is False

    res_plain_proven, calls_plain_proven = _run_case(32, 12576, 2, 1, 0, all_rows_active_single_token=True)
    assert res_plain_proven is not None and len(calls_plain_proven) == 1
    assert calls_plain_proven[0][-2] is True

    # Zero-live-token speculative batch (T=4, B=2, cu=[0,0,0], max_seq_len_per_req=2, num_spec=3)
    # must pass the Python bridge so ZeroPaddingRows(0) executes in the kernel.
    cu_zero_live = torch.tensor([0, 0, 0], dtype=torch.int32)
    res_zero_live, calls_zero_live = _run_case(4, 1796, 2, 2, 3, null_conv_slot_id=0, cu_seqlens=cu_zero_live)
    assert res_zero_live is not None and len(calls_zero_live) == 1
    assert torch.equal(calls_zero_live[0][7], cu_zero_live)
    assert calls_zero_live[0][-1] == 0

    # Above 3-wave sweet spot on 48-AIV (H=16, max_b = 3*48//16 = 9; B=10 > 9) must cleanly fall back.
    res_over, calls_over = _run_case(16, 6416, 10, 2, 1)
    assert res_over is None and len(calls_over) == 0


def test_kda_model_3in1_accepts_compact_flat_ssm_indices_when_b_gt_t():
    """Model 3-in-1 entry must pass compact 1D flat SSM indices of length T even when padded B > T."""
    from vllm_ascend.models.glm5next import kda as kda_mod

    layer = torch.nn.Module.__new__(kda_mod.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer.0"
    layer.kda_lower_bound = -5.0
    layer._conv_state_dim_first = False
    layer.num_spec = 0
    layer.local_num_heads = 4
    layer.head_dim = 128
    layer.local_projection_size = 512
    layer.pad_mask_writeback = False
    layer.A_log = torch.zeros(4, dtype=torch.float32)
    layer.dt_bias = torch.zeros(512, dtype=torch.float32)
    layer.o_norm = _make_fake_o_norm(torch.device("cpu"))
    conv_backing = torch.zeros((4, 5, 1536), dtype=torch.bfloat16)
    layer.kv_cache = (conv_backing[:, :3, :], torch.zeros((4, 4, 128, 128), dtype=torch.float32))
    layer._merged_conv_weight = torch.zeros((4, 1536), dtype=torch.bfloat16)

    # Plain decode: 2 live tokens, 4 padded request rows (B=4 > T=2), compact 2-element 1D SSM index tensor.
    cu_dec = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
    conv_ids_dec = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    ssm_ids_compact = torch.tensor([2, 3], dtype=torch.int32)
    meta_dec = SimpleNamespace(
        num_prefills=0,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=2,
        non_spec_query_start_loc=cu_dec,
        non_spec_state_indices_tensor=ssm_ids_compact,
        non_spec_token_indx=None,
        non_spec_decode_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(query_start_loc=cu_dec, cache_indices=conv_ids_dec)
        ),
        non_spec_decode_max_seq_len_per_req=1,
        spec_sequence_masks=None,
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        spec_token_indx=None,
        num_accepted_tokens=None,
        num_spec_decodes=0,
        spec_decode_metadata=None,
    )
    qkv = torch.zeros((4, 1536), dtype=torch.bfloat16)
    g1 = torch.zeros((1, 4, 4, 128), dtype=torch.bfloat16)
    beta = torch.zeros((1, 4, 4), dtype=torch.bfloat16)
    g2 = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
    core_out = torch.zeros((1, 4, 4, 128), dtype=torch.bfloat16)

    captured = []

    def _capture_3in1(*args, **kwargs):
        captured.append((args, kwargs))
        return core_out

    with (
        mock.patch.object(kda_mod, "GDNAttentionMetadata", SimpleNamespace),
        mock.patch.object(
            kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer.0": meta_dec})
        ),
        mock.patch.object(kda_mod, "wait_for_kv_layer_from_connector"),
        mock.patch.object(kda_mod, "record_attention_compute_start"),
        mock.patch.object(kda_mod, "maybe_save_kv_layer_to_connector"),
        mock.patch.object(kda_mod, "try_direct_kda_3in1", side_effect=_capture_3in1),
    ):
        layer._forward(qkv, g1, beta, core_out, g2)

    assert len(captured) == 1, "Expected 3-in-1 model entry to accept compact 1D SSM indices when B > T"
    passed_ssm_idx = captured[0][0][9]
    assert torch.equal(passed_ssm_idx, ssm_ids_compact)
    assert captured[0][0][0].shape == (2, 1536)
    assert captured[0][0][7].shape == (5,)
    assert captured[0][1]["all_rows_active_single_token"] is False

    # Compact plain decode with T=2 < B=3 and an interior inactive row (cu=[0,1,1,2]):
    # _forward slices qkv3 to T=2 actual tokens while cu still has B=3 request rows, and
    # passes all_rows_active_single_token=False (num_decodes=2 < dec_num_rows=3).
    cu_hole = torch.tensor([0, 1, 1, 2], dtype=torch.int32)
    conv_ids_hole = torch.tensor([0, 1, 2], dtype=torch.int32)
    meta_hole = SimpleNamespace(
        num_prefills=0,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=2,
        non_spec_query_start_loc=cu_hole,
        non_spec_state_indices_tensor=torch.tensor([0, 1], dtype=torch.int32),
        non_spec_token_indx=None,
        non_spec_decode_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(query_start_loc=cu_hole, cache_indices=conv_ids_hole)
        ),
        non_spec_decode_max_seq_len_per_req=1,
        spec_sequence_masks=None,
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        spec_token_indx=None,
        num_accepted_tokens=None,
        num_spec_decodes=0,
        spec_decode_metadata=None,
    )
    qkv3 = torch.zeros((3, 1536), dtype=torch.bfloat16)
    g1_3 = torch.zeros((1, 3, 4, 128), dtype=torch.bfloat16)
    beta3 = torch.zeros((1, 3, 4), dtype=torch.bfloat16)
    g2_3 = torch.zeros((3, 4, 128), dtype=torch.bfloat16)
    core_out3 = torch.zeros((1, 3, 4, 128), dtype=torch.bfloat16)
    captured.clear()
    with (
        mock.patch.object(kda_mod, "GDNAttentionMetadata", SimpleNamespace),
        mock.patch.object(
            kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer.0": meta_hole})
        ),
        mock.patch.object(kda_mod, "wait_for_kv_layer_from_connector"),
        mock.patch.object(kda_mod, "record_attention_compute_start"),
        mock.patch.object(kda_mod, "maybe_save_kv_layer_to_connector"),
        mock.patch.object(kda_mod, "try_direct_kda_3in1", side_effect=_capture_3in1),
    ):
        layer._forward(qkv3, g1_3, beta3, core_out3, g2_3)
    assert len(captured) == 1
    assert captured[0][0][0].shape == (2, 1536)
    assert captured[0][0][7].shape == (4,)
    assert captured[0][0][9].shape == (2,)
    assert captured[0][1]["all_rows_active_single_token"] is False

    # Plain decode with T == B == 2 and all rows proven single-token active (num_decodes == dec_num_rows == 2):
    cu_full = torch.tensor([0, 1, 2], dtype=torch.int32)
    conv_ids_full = torch.tensor([0, 1], dtype=torch.int32)
    meta_full = SimpleNamespace(
        num_prefills=0,
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=2,
        non_spec_query_start_loc=cu_full,
        non_spec_state_indices_tensor=torch.tensor([0, 1], dtype=torch.int32),
        non_spec_token_indx=None,
        non_spec_decode_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(query_start_loc=cu_full, cache_indices=conv_ids_full)
        ),
        non_spec_decode_max_seq_len_per_req=1,
        spec_sequence_masks=None,
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        spec_token_indx=None,
        num_accepted_tokens=None,
        num_spec_decodes=0,
        spec_decode_metadata=None,
    )
    qkv2 = torch.zeros((2, 1536), dtype=torch.bfloat16)
    g1_2 = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    beta2 = torch.zeros((1, 2, 4), dtype=torch.bfloat16)
    g2_2 = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    core_out2 = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    captured.clear()
    with (
        mock.patch.object(kda_mod, "GDNAttentionMetadata", SimpleNamespace),
        mock.patch.object(
            kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer.0": meta_full})
        ),
        mock.patch.object(kda_mod, "wait_for_kv_layer_from_connector"),
        mock.patch.object(kda_mod, "record_attention_compute_start"),
        mock.patch.object(kda_mod, "maybe_save_kv_layer_to_connector"),
        mock.patch.object(kda_mod, "try_direct_kda_3in1", side_effect=_capture_3in1),
    ):
        layer._forward(qkv2, g1_2, beta2, core_out2, g2_2)
    assert len(captured) == 1
    assert captured[0][0][0].shape == (2, 1536)
    assert captured[0][0][7].shape == (3,)
    assert captured[0][0][9].shape == (2,)
    assert captured[0][1]["all_rows_active_single_token"] is True

    # Flat speculative SSM indices keep one entry per token.
    layer.num_spec = 3
    cu_spec = torch.tensor([0, 4, 8], dtype=torch.int32)
    conv_ids_spec = torch.tensor([0, 1], dtype=torch.int32)
    acc_spec = torch.tensor([1, 1], dtype=torch.int32)
    ssm_ids_spec_1d = torch.arange(8, dtype=torch.int32)
    meta_spec = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_actual_tokens=8,
        non_spec_query_start_loc=None,
        non_spec_state_indices_tensor=None,
        non_spec_token_indx=None,
        non_spec_decode_metadata=None,
        spec_sequence_masks=torch.ones(2, dtype=torch.bool),
        spec_query_start_loc=cu_spec,
        spec_state_indices_tensor=ssm_ids_spec_1d,
        spec_token_indx=torch.arange(8, dtype=torch.int32),
        num_accepted_tokens=acc_spec,
        num_spec_decodes=2,
        spec_max_seq_len_per_req=4,
        spec_decode_metadata=SimpleNamespace(
            spec_causal_conv1d=SimpleNamespace(
                query_start_loc=cu_spec, cache_indices=conv_ids_spec, num_accepted_tokens=acc_spec
            )
        ),
    )
    qkv8 = torch.zeros((8, 1536), dtype=torch.bfloat16)
    g1_8 = torch.zeros((1, 8, 4, 128), dtype=torch.bfloat16)
    beta8 = torch.zeros((1, 8, 4), dtype=torch.bfloat16)
    g2_8 = torch.zeros((8, 4, 128), dtype=torch.bfloat16)
    core_out8 = torch.zeros((1, 8, 4, 128), dtype=torch.bfloat16)
    captured.clear()
    with (
        mock.patch.object(kda_mod, "GDNAttentionMetadata", SimpleNamespace),
        mock.patch.object(
            kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={"layer.0": meta_spec})
        ),
        mock.patch.object(kda_mod, "wait_for_kv_layer_from_connector"),
        mock.patch.object(kda_mod, "record_attention_compute_start"),
        mock.patch.object(kda_mod, "maybe_save_kv_layer_to_connector"),
        mock.patch.object(kda_mod, "try_direct_kda_3in1", side_effect=_capture_3in1),
    ):
        layer._forward(qkv8, g1_8, beta8, core_out8, g2_8)

    assert len(captured) == 1
    assert torch.equal(captured[0][0][9], ssm_ids_spec_1d)


def test_optional_library_loads_only_on_enabled_uncaptured_lookup(monkeypatch):
    run = object()
    ops = SimpleNamespace(_C_ascend=SimpleNamespace())

    def load_library(path):
        assert path.endswith("libglm5next_direct_kda_3in1_ops.so")
        ops._C_ascend.glm5next_direct_kda_3in1 = run

    ops.load_library = mock.Mock(side_effect=load_library)
    monkeypatch.setattr(mod.torch, "ops", ops)
    monkeypatch.setattr(mod, "enable_custom_op", lambda: True)
    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "0")
    assert mod._get_native_op(capturing=False) is None
    monkeypatch.setenv("VLLM_ASCEND_KDA_3IN1_AIV", "1")
    assert mod._get_native_op(capturing=True) is None
    ops.load_library.assert_not_called()

    assert mod._get_native_op(capturing=False) == run
    assert mod._get_native_op(capturing=False) == run
    ops.load_library.assert_called_once()
