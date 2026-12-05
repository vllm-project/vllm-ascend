# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU unit tests for the Atlas A3 fused 3-in-1 KDA bridge, guards, and worker lifecycle."""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.models.glm5next.ops import direct_kda_3in1_a3


def test_is_stream_capturing_checks_additional_kwargs_and_handles_no_context():
    with patch.object(
        direct_kda_3in1_a3,
        "get_forward_context",
        return_value=SimpleNamespace(capturing=False, additional_kwargs={"capturing": True}),
    ):
        assert direct_kda_3in1_a3._is_stream_capturing(torch.device("npu:0")) is True

    with (
        patch.object(
            direct_kda_3in1_a3,
            "get_forward_context",
            side_effect=AssertionError("Forward context is not set"),
        ),
        patch.object(
            torch,
            "npu",
            SimpleNamespace(is_initialized=lambda: False),
            create=True,
        ),
    ):
        assert direct_kda_3in1_a3._is_stream_capturing(torch.device("npu:0")) is False

    with patch.object(
        direct_kda_3in1_a3,
        "get_forward_context",
        side_effect=RuntimeError("unexpected"),
    ):
        assert direct_kda_3in1_a3._is_stream_capturing(torch.device("npu:0")) is True

    # Even if _C_ascend already has the op registered (e.g. imported by camem),
    # _get_native_op must honor _CUSTOM_OP_ENABLED=False/None during capture and eager.
    import vllm_ascend.utils as ascend_utils

    fake_ns = SimpleNamespace(glm5next_direct_kda_3in1=object())
    with patch.object(torch.ops, "_C_ascend", fake_ns, create=True):
        with patch.object(ascend_utils, "_CUSTOM_OP_ENABLED", False):
            assert direct_kda_3in1_a3._get_native_op(capturing=True) is None
        with patch.object(ascend_utils, "_CUSTOM_OP_ENABLED", None):
            assert direct_kda_3in1_a3._get_native_op(capturing=True) is None
        with patch.object(ascend_utils, "_CUSTOM_OP_ENABLED", True):
            assert direct_kda_3in1_a3._get_native_op(capturing=True) is fake_ns.glm5next_direct_kda_3in1
        with patch.object(ascend_utils, "enable_custom_op", return_value=False):
            assert direct_kda_3in1_a3._get_native_op(capturing=False) is None
        with patch.object(ascend_utils, "enable_custom_op", return_value=True):
            assert direct_kda_3in1_a3._get_native_op(capturing=False) is fake_ns.glm5next_direct_kda_3in1


def test_validate_o_norm_guards_exact_class_method_and_eps():
    class FusedRMSNormGated:
        def __init__(self):
            self.activation = "sigmoid"
            self.bias = None
            self.norm_before_gate = True
            self.group_size = 128
            self.weight = torch.ones(128, dtype=torch.bfloat16)
            self.eps = 1e-5
            self._forward_hooks = {}
            self._forward_pre_hooks = {}
            self._forward_method = types.MethodType(FusedRMSNormGated.forward_native, self)

        def forward_native(self, x, g):
            return x

    FusedRMSNormGated.__module__ = "vllm.third_party.flash_linear_attention.ops.kda"
    FusedRMSNormGated.forward_native.__module__ = "vllm.third_party.flash_linear_attention.ops.kda"

    norm = FusedRMSNormGated()
    res = direct_kda_3in1_a3._validate_o_norm(norm, torch.device("cpu"))
    assert res is not None
    w, eps = res
    assert w is norm.weight
    assert abs(eps - 1e-5) < 1e-9

    # Denormal or zero eps must fall back cleanly.
    norm.eps = 0.0
    assert direct_kda_3in1_a3._validate_o_norm(norm, torch.device("cpu")) is None
    norm.eps = 1e-40
    assert direct_kda_3in1_a3._validate_o_norm(norm, torch.device("cpu")) is None
    norm.eps = 1e-5

    # Forward hooks or overridden _forward_method must reject.
    norm._forward_hooks = {1: lambda *a: None}
    assert direct_kda_3in1_a3._validate_o_norm(norm, torch.device("cpu")) is None
    norm._forward_hooks = {}

    norm._forward_method = lambda x, g: x
    assert direct_kda_3in1_a3._validate_o_norm(norm, torch.device("cpu")) is None


def test_conv_ssm_disjoint_handles_interleaved_mamba_pages():
    # Simulate interleaved page buffer [slots=2, page_bytes=200 KiB]:
    # conv_state: [2, 5, 384] bf16 (3840 bytes per slot)
    # ssm_state:  [2, 1, 128, 128] fp32 (65536 bytes per slot)
    raw = torch.zeros(2 * 65536, dtype=torch.float32)  # 2 slots * 256 KiB each
    raw_bf16 = raw.view(torch.bfloat16)
    conv_state = torch.as_strided(raw_bf16, (2, 5, 384), (131072, 384, 1), storage_offset=0)
    ssm_state = torch.as_strided(raw, (2, 1, 128, 128), (65536, 16384, 128, 1), storage_offset=4096)
    assert direct_kda_3in1_a3._tensors_overlap_bytes(conv_state, ssm_state) is True
    assert direct_kda_3in1_a3._conv_ssm_disjoint(conv_state, ssm_state) is True

    # Overlapping within the same slot must be rejected.
    ssm_bad = torch.as_strided(raw, (2, 1, 128, 128), (65536, 16384, 128, 1), storage_offset=16)
    assert direct_kda_3in1_a3._conv_ssm_disjoint(conv_state, ssm_bad) is False


def test_model_uses_glm5next_kda_and_worker_wake_up_preload_order():
    from vllm_ascend.worker import worker as worker_mod

    assert direct_kda_3in1_a3.model_uses_glm5next_kda(None) is False
    assert (
        direct_kda_3in1_a3.model_uses_glm5next_kda(
            SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    model_type="glm5_next_text",
                    layer_types=["linear_attention", "full_attention"],
                )
            )
        )
        is True
    )
    assert (
        direct_kda_3in1_a3.model_uses_glm5next_kda(
            SimpleNamespace(
                hf_config=SimpleNamespace(
                    text_config=SimpleNamespace(
                        model_type="glm5_next",
                        layer_types=["full_attention"],
                    )
                )
            )
        )
        is False
    )

    order: list[str] = []
    w_min = worker_mod.NPUWorker.__new__(worker_mod.NPUWorker)
    w_min._sleep_mode_backend = SimpleNamespace(resume=lambda tags: order.append("resume"))
    w_min._extra_cleanup_pending = True
    w_min.sleep_wakeup_manager = SimpleNamespace(wakeup=lambda tags: order.append("recapture"))
    w_min.synchronize_device = lambda: order.append("sync")
    with (
        patch.object(worker_mod, "has_kv_transfer_group", return_value=False),
        patch.object(worker_mod, "global_te", SimpleNamespace(reregister_buffer=lambda: None)),
        patch.object(
            worker_mod,
            "preload_direct_kda_3in1_ext",
            side_effect=AssertionError("must not preload without glm5next kda config"),
        ),
    ):
        w_min.wake_up(["kv_cache"])
    assert order == ["resume", "recapture", "sync"]

    order.clear()
    w_kda = worker_mod.NPUWorker.__new__(worker_mod.NPUWorker)
    w_kda.device = torch.device("cpu")
    w_kda.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="glm5_next_text", layer_types=["linear_attention"])
    )
    w_kda._sleep_mode_backend = SimpleNamespace(resume=lambda tags: order.append("resume"))
    w_kda._extra_cleanup_pending = True
    w_kda.sleep_wakeup_manager = SimpleNamespace(wakeup=lambda tags: order.append("recapture"))
    w_kda.synchronize_device = lambda: order.append("sync")
    with (
        patch.object(worker_mod, "has_kv_transfer_group", return_value=False),
        patch.object(worker_mod, "global_te", SimpleNamespace(reregister_buffer=lambda: None)),
        patch.object(
            worker_mod,
            "preload_direct_kda_3in1_ext",
            side_effect=lambda dev: order.append("preload") or True,
        ),
    ):
        w_kda.wake_up(["kv_cache"])
    assert order.index("preload") < order.index("recapture") < order.index("sync")


def _make_mock_kda_layer():
    from vllm_ascend.models.glm5next import kda as kda_mod

    layer = kda_mod.Glm5NextLinearAttention.__new__(kda_mod.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "model.layers.0.self_attn"
    layer.kda_lower_bound = -5.0
    layer.conv_size = 4
    layer.num_spec = 3
    layer.use_recoverssm = False
    layer._conv_state_dim_first = False
    layer.local_num_heads = 16
    layer.head_dim = 128
    layer.local_projection_size = 16 * 128
    layer.projection_tp = None
    layer.is_pcp_decode_sharded = False
    layer._merged_conv_weight = torch.zeros((4, 3 * 16 * 128), dtype=torch.bfloat16)
    layer.A_log = torch.zeros((1, 1, 16, 1), dtype=torch.float32)
    layer.dt_bias = torch.zeros((16 * 128,), dtype=torch.float32)
    layer.o_norm = MagicMock(side_effect=AssertionError("outer o_norm must be skipped when 3-in-1 succeeds"))
    layer.kv_cache = (
        torch.zeros((8, 6, 3 * 16 * 128), dtype=torch.bfloat16),
        torch.zeros((8, 16, 128, 128), dtype=torch.float32),
    )
    return kda_mod, layer


def test_kda_forward_skips_outer_o_norm_and_handles_class_monkeypatch(monkeypatch):
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from vllm_ascend.attention.gdn_attn_builder import (
        GDNCausalConv1dMetadata,
        GDNDecodeMetadata,
        GDNSpecCausalConv1dMetadata,
        GDNSpecDecodeMetadata,
    )

    kda_mod, layer = _make_mock_kda_layer()
    width = 3 * layer.local_projection_size + layer.local_num_heads + 2 * layer.head_dim
    layer.in_proj_qkvbfg_a = lambda h: (torch.zeros((h.size(0), width), dtype=torch.bfloat16), None)
    layer.f_b_proj = lambda x: (torch.zeros((x.size(0), layer.local_projection_size), dtype=torch.bfloat16), None)
    layer.g_b_proj = lambda x: (torch.zeros((x.size(0), layer.local_projection_size), dtype=torch.bfloat16), None)
    layer.o_proj = lambda x: (x, None)

    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    cidx = torch.tensor([1, 2], dtype=torch.int32)
    sidx = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]], dtype=torch.int32)
    acc = torch.tensor([1, 2], dtype=torch.int32)
    meta = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=2,
        num_spec_decode_tokens=8,
        num_actual_tokens=8,
        spec_query_start_loc=cu,
        spec_state_indices_tensor=sidx,
        spec_token_indx=torch.arange(8, dtype=torch.int64),
        non_spec_token_indx=torch.empty(0, dtype=torch.int64),
        num_accepted_tokens=acc,
    )
    meta.spec_decode_metadata = GDNSpecDecodeMetadata(
        spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
            query_start_loc=cu,
            cache_indices=cidx,
            num_accepted_tokens=acc,
        ),
        actual_seq_lengths=None,
    )
    meta.spec_max_seq_len_per_req = 4

    hidden = torch.zeros((8, layer.local_projection_size), dtype=torch.bfloat16)
    saved: list[str] = []
    with (
        patch.object(kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={layer.prefix: meta})),
        patch.object(kda_mod, "wait_for_kv_layer_from_connector", lambda _: None),
        patch.object(kda_mod, "record_attention_compute_start", lambda: None),
        patch.object(kda_mod, "maybe_save_kv_layer_to_connector", lambda p, _: saved.append(p)),
        patch.object(kda_mod, "try_direct_kda_3in1", side_effect=lambda *a, **kw: kw["output_buffer"]) as fused_mock,
    ):
        # Full _forward() call must skip layer.o_norm when 3-in-1 succeeds.
        res = layer._forward(hidden, None)
        assert res is not None and tuple(res.shape) == (8, layer.local_projection_size)
        assert fused_mock.call_count == 1
        assert saved == [layer.prefix]

        # Adaptive verification flags must bypass 3-in-1 cleanly.
        fused_mock.reset_mock()
        meta.spec_decode_metadata.use_upstream_recurrent = True
        with (
            patch.object(kda_mod, "causal_conv1d", return_value=torch.zeros((8, 3 * 16 * 128), dtype=torch.bfloat16)),
            patch.object(kda_mod, "recurrent_kda", return_value=torch.zeros((1, 8, 16, 128), dtype=torch.bfloat16)),
        ):
            assert (
                layer._forward_core(
                    torch.zeros((8, 3 * 16 * 128), dtype=torch.bfloat16),
                    torch.zeros((1, 8, 16, 128), dtype=torch.bfloat16),
                    torch.zeros((1, 8, 16), dtype=torch.bfloat16),
                    torch.zeros((1, 8, 16, 128), dtype=torch.bfloat16),
                    g2=torch.zeros((8, 16, 128), dtype=torch.bfloat16),
                )
                is False
            )
            fused_mock.assert_not_called()
        meta.spec_decode_metadata.use_upstream_recurrent = False

        # RecoverSSM must bypass BOTH speculative AND plain-decode 3-in-1 paths.
        layer.use_recoverssm = True
        fused_mock.reset_mock()
        dec_cu = torch.tensor([0, 1, 2], dtype=torch.int32)
        dec_idx = torch.tensor([1, 2], dtype=torch.int32)
        dec_meta = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=2,
            num_decode_tokens=2,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=2,
            non_spec_query_start_loc=dec_cu,
            non_spec_state_indices_tensor=dec_idx,
            non_spec_token_indx=torch.arange(2, dtype=torch.int64),
        )
        dec_meta.non_spec_decode_metadata = GDNDecodeMetadata(
            causal_conv1d=GDNCausalConv1dMetadata(
                query_start_loc=dec_cu,
                cache_indices=dec_idx,
                initial_state_mode=None,
            ),
            actual_seq_lengths=torch.tensor([1, 1], dtype=torch.int32),
        )
        dec_meta.non_spec_decode_max_seq_len_per_req = 1
        with (
            patch.object(
                kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={layer.prefix: dec_meta})
            ),
            patch.object(kda_mod, "causal_conv1d", return_value=torch.zeros((2, 3 * 16 * 128), dtype=torch.bfloat16)),
            patch.object(kda_mod, "recurrent_kda", return_value=torch.zeros((1, 2, 16, 128), dtype=torch.bfloat16)),
        ):
            assert (
                layer._forward_core(
                    torch.zeros((2, 3 * 16 * 128), dtype=torch.bfloat16),
                    torch.zeros((1, 2, 16, 128), dtype=torch.bfloat16),
                    torch.zeros((1, 2, 16), dtype=torch.bfloat16),
                    torch.zeros((1, 2, 16, 128), dtype=torch.bfloat16),
                    g2=torch.zeros((2, 16, 128), dtype=torch.bfloat16),
                )
                is False
            )
            fused_mock.assert_not_called()

    # Class-level monkeypatch with the legacy 4-arg signature must NOT raise TypeError.
    seen_calls: list[int] = []

    def _legacy_forward_core(self, qkv_proj_states, g1, beta, core_attn_out):
        seen_calls.append(qkv_proj_states.shape[0])

    layer.o_norm = lambda x, g: x
    monkeypatch.setattr(kda_mod.Glm5NextLinearAttention, "_forward_core", _legacy_forward_core)
    with patch.object(kda_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata={layer.prefix: meta})):
        out = layer._forward(hidden, None)
    assert out is not None and seen_calls == [8]


def test_try_direct_kda_3in1_guards_compile_capture_and_1d_ssm():
    # Passing conv_state=None raises AttributeError if the compile guard is removed.
    dummy = torch.zeros(1)
    with patch.object(torch.compiler, "is_compiling", return_value=True):
        assert (
            direct_kda_3in1_a3.try_direct_kda_3in1(
                dummy,
                dummy,
                None,  # type: ignore[arg-type]
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                lower_bound=-5.0,
            )
            is None
        )

    # Lightweight proxy presenting real CPU tensors as aligned NPU tensors so CPU tests
    # exercise the exact T == B capture guard and 1D ssm_indices length guard end-to-end.
    npu0 = SimpleNamespace(type="npu", index=0)

    class _NpuProxy:
        def __init__(self, tensor: torch.Tensor, base_addr: int):
            self._t = tensor
            self._addr = base_addr
            self.device = npu0

        def data_ptr(self) -> int:
            return self._addr

        def __getattr__(self, name: str):
            return getattr(self._t, name)

    h, k, b = 1, 128, 3
    dim = 3 * h * k
    addr = 0x100000

    def _mk(tensor: torch.Tensor) -> _NpuProxy:
        nonlocal addr
        p = _NpuProxy(tensor, addr)
        addr += max(4096, ((tensor.numel() * tensor.element_size() + 4095) // 4096) * 4096)
        return p

    qkv = _mk(torch.zeros((b, dim), dtype=torch.bfloat16))
    cw = _mk(torch.zeros((4, dim), dtype=torch.bfloat16))
    cs = _mk(torch.zeros((8, 6, dim), dtype=torch.bfloat16))
    g1 = _mk(torch.zeros((1, b, h, k), dtype=torch.bfloat16))
    beta = _mk(torch.zeros((1, b, h), dtype=torch.bfloat16))
    g2 = _mk(torch.zeros((b, h, k), dtype=torch.bfloat16))
    ssm = _mk(torch.zeros((8, h, k, k), dtype=torch.float32))
    cu = _mk(torch.arange(0, b + 1, dtype=torch.int32))
    cidx = _mk(torch.tensor([1, 2, 3], dtype=torch.int32))
    sidx_ok = _mk(torch.tensor([1, 2, 3], dtype=torch.int32))
    sidx_short = _mk(torch.tensor([1, 2], dtype=torch.int32))
    a_log = _mk(torch.zeros((h,), dtype=torch.float32))
    dt_bias = _mk(torch.zeros((h * k,), dtype=torch.float32))
    o_norm_w = _mk(torch.ones((k,), dtype=torch.bfloat16))
    out_buf = _mk(torch.zeros((1, b, h, k), dtype=torch.bfloat16))
    op_mock = MagicMock(return_value=out_buf)

    with (
        patch.dict(direct_kda_3in1_a3._IS_A3_CACHE, {0: True}, clear=False),
        patch.dict(direct_kda_3in1_a3._AIV_CORES_CACHE, {0: 40}, clear=False),
        patch.object(direct_kda_3in1_a3, "_validate_o_norm", return_value=(o_norm_w, 1e-5)),
        patch.object(direct_kda_3in1_a3, "_get_native_op", return_value=op_mock),
        patch.object(direct_kda_3in1_a3, "_is_stream_capturing", return_value=False),
    ):
        # Eligible plain decode T == B reaches the op when not capturing and ssm_indices >= B.
        assert (
            direct_kda_3in1_a3.try_direct_kda_3in1(
                qkv,
                cw,
                cs,
                g1,
                beta,
                g2,
                ssm,
                cu,
                cidx,
                sidx_ok,
                a_log,
                dt_bias,
                object(),
                lower_bound=-5.0,
                output_buffer=out_buf,
                max_seq_len_per_req=1,
                all_rows_active_single_token=True,
            )
            is out_buf
        )
        assert op_mock.call_count == 1

        # 1D ssm_indices shorter than token count T must fall back cleanly.
        op_mock.reset_mock()
        assert (
            direct_kda_3in1_a3.try_direct_kda_3in1(
                qkv,
                cw,
                cs,
                g1,
                beta,
                g2,
                ssm,
                cu,
                cidx,
                sidx_short,
                a_log,
                dt_bias,
                object(),
                lower_bound=-5.0,
                output_buffer=out_buf,
                max_seq_len_per_req=1,
                all_rows_active_single_token=True,
            )
            is None
        )
        op_mock.assert_not_called()

        # When T < B (empty request present), 1D ssm_indices of length T is accepted (packed token indexing).
        qkv_2 = _mk(torch.zeros((2, dim), dtype=torch.bfloat16))
        g1_2 = _mk(torch.zeros((1, 2, h, k), dtype=torch.bfloat16))
        beta_2 = _mk(torch.zeros((1, 2, h), dtype=torch.bfloat16))
        g2_2 = _mk(torch.zeros((2, h, k), dtype=torch.bfloat16))
        out_2 = _mk(torch.zeros((1, 2, h, k), dtype=torch.bfloat16))
        op_mock.return_value = out_2
        assert (
            direct_kda_3in1_a3.try_direct_kda_3in1(
                qkv_2,
                cw,
                cs,
                g1_2,
                beta_2,
                g2_2,
                ssm,
                cu,
                cidx,
                sidx_short,
                a_log,
                dt_bias,
                object(),
                lower_bound=-5.0,
                output_buffer=out_2,
                max_seq_len_per_req=1,
                all_rows_active_single_token=False,
            )
            is out_2
        )
        assert op_mock.call_count == 1
        op_mock.reset_mock()
        op_mock.return_value = out_buf

        # Plain decode T == B must fall back during ACLGraph capture.
        with patch.object(direct_kda_3in1_a3, "_is_stream_capturing", return_value=True):
            assert (
                direct_kda_3in1_a3.try_direct_kda_3in1(
                    qkv,
                    cw,
                    cs,
                    g1,
                    beta,
                    g2,
                    ssm,
                    cu,
                    cidx,
                    sidx_ok,
                    a_log,
                    dt_bias,
                    object(),
                    lower_bound=-5.0,
                    output_buffer=out_buf,
                    max_seq_len_per_req=1,
                    all_rows_active_single_token=True,
                )
                is None
            )
            op_mock.assert_not_called()

    # Verify gdn_attn_builder max_seq_len helper across spec and plain decode slices.
    from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBuilder

    builder = AscendGDNHostMetadataBuilder.__new__(AscendGDNHostMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm5_next"))
    )
    builder.speculative_config = None
    spec_meta = SimpleNamespace(num_prefills=0, num_spec_decodes=2, num_decodes=0)
    builder._attach_decode_max_seq_lens(
        spec_meta,
        SimpleNamespace(query_start_loc_cpu=torch.tensor([0, 4, 7], dtype=torch.int32), num_reqs=2),
        None,
    )
    assert spec_meta.spec_max_seq_len_per_req == 4
    dec_meta = SimpleNamespace(num_prefills=0, num_spec_decodes=0, num_decodes=2)
    builder._attach_decode_max_seq_lens(
        dec_meta,
        SimpleNamespace(query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32), num_reqs=2),
        None,
    )
    assert dec_meta.non_spec_decode_max_seq_len_per_req == 1


def test_patch_ascendc_host_stub_idempotent_and_fail_closed(tmp_path: Path):
    script_path = Path(__file__).resolve().parents[3] / "cmake" / "patch_ascendc_host_stub.py"
    if not script_path.exists():
        pytest.skip("cmake/patch_ascendc_host_stub.py not packaged in installed wheel")
    spec = importlib.util.spec_from_file_location("patch_ascendc_host_stub", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    stub = tmp_path / "host_stub.cpp"
    stub.write_text(
        "uint32_t AllocAscendMemDevice(void** devMem, uint64_t size);\n"
        "uint32_t FreeAscendMemDevice(void* devMem);\n"
        "uint32_t launch_and_profiling_x() {\n"
        "    if (g_kernel_handle == nullptr) { /* keep comment: return 0; */ return 0; }\n"
        "    AllocAscendMemDevice(&(__ascendc_args.__ascendc_overflow), __ascendc_overflow_status_size);\n"
        "    FreeAscendMemDevice(__ascendc_args.__ascendc_overflow);\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    mod.patch_host_stub(stub)
    first = stub.read_text(encoding="utf-8")
    assert "AllocAscendMemDevice" not in first
    assert "FreeAscendMemDevice" not in first
    assert "__ascendc_args.__ascendc_overflow = nullptr;" in first
    assert "/* keep comment: return 0; */ return 1;" in first
    # Idempotent second run produces identical output.
    mod.patch_host_stub(stub)
    assert stub.read_text(encoding="utf-8") == first

    # Missing null-handle guard must fail closed.
    bad = tmp_path / "bad_stub.cpp"
    bad.write_text("int f() { return 0; }\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        mod.patch_host_stub(bad)
