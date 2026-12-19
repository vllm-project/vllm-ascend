# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for A5 GLM KDA 8-rank fused AG + Verify + o_proj integration."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import torch

from vllm_ascend.models.glm5next import kda_ag_verify_oproj as mega_mod
from vllm_ascend.models.glm5next.kda_ag_verify_oproj import (
    KdaAgVerifyOprojBinding,
    _extract_bf16_linear_weight,
    _extract_mxfp8_weight_and_scale,
    initialize_prepared,
    shutdown_prepared,
)


def _make_fake_layer(
    *,
    dim_first: bool = False,
    checkpoint_dtype: torch.dtype = torch.float32,
    verify_dtype: torch.dtype = torch.float32,
    transposed_weights: bool = False,
    packed_scales: bool = False,
    group: object | None = None,
):
    in_w_shape = (7168, 4876) if transposed_weights else (4876, 7168)
    in_s_shape = (7168 // 64, 4876, 2) if packed_scales else (4876, 7168 // 32)
    o_w_shape = (12288, 7168) if transposed_weights else (7168, 12288)
    o_s_shape = (12288 // 64, 7168, 2) if packed_scales else (7168, 12288 // 64, 2)
    in_proj = SimpleNamespace(
        weight=torch.randint(0, 256, in_w_shape, dtype=torch.uint8),
        weight_scale=torch.randint(0, 256, in_s_shape, dtype=torch.uint8),
    )
    o_proj = SimpleNamespace(
        weight=torch.randint(0, 256, o_w_shape, dtype=torch.uint8),
        weight_scale=torch.randint(0, 256, o_s_shape, dtype=torch.uint8),
    )
    f_b_proj = SimpleNamespace(weight=torch.randn((12288, 128), dtype=torch.bfloat16))
    g_b_proj = SimpleNamespace(weight=torch.randn((128, 12288), dtype=torch.bfloat16))
    conv_state = (
        torch.zeros((4, 36864, 8), dtype=torch.bfloat16)
        if dim_first
        else torch.zeros((4, 8, 36864), dtype=torch.bfloat16)
    )
    recurrent_state = torch.zeros((4, 96, 128, 128), dtype=checkpoint_dtype)
    records = SimpleNamespace(
        correction=torch.zeros((4, 96, 6, 128), dtype=torch.float32),
        key_gate=torch.zeros((4, 96, 6, 256), dtype=torch.bfloat16),
        decay_cache=torch.zeros((4, 96, 6, 128), dtype=verify_dtype),
        normalized_key_cache=torch.zeros((4, 96, 6, 128), dtype=verify_dtype),
    )
    if group is None:
        group = SimpleNamespace(rank_in_group=3, barrier=lambda: None, broadcast_object=lambda obj, src=0: obj)
    return SimpleNamespace(
        _use_kda_ag_verify_oproj=True,
        _kda_ag_verify_oproj=None,
        projection_tp=SimpleNamespace(size=8, group=group),
        in_proj_qkvbfg_a=in_proj,
        o_proj=o_proj,
        f_b_proj=f_b_proj,
        g_b_proj=g_b_proj,
        A_log=torch.randn((1, 1, 96, 1), dtype=torch.float32),
        dt_bias=torch.randn((96, 128), dtype=torch.float32),
        o_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.float32), eps=1e-6),
        _merged_conv_weight=torch.randn((4, 36864), dtype=torch.bfloat16),
        _conv_state_dim_first=dim_first,
        kv_cache=(conv_state, recurrent_state),
        recoverssm_records=records,
        kda_lower_bound=-5.0,
    )


def _make_metadata(*, num_spec_decodes=2, num_prefills=0, num_decodes=0, deferred=False):
    conv_meta = SimpleNamespace(num_accepted_tokens=torch.tensor([1, 2], dtype=torch.int32))
    meta = SimpleNamespace(
        num_spec_decodes=num_spec_decodes,
        num_prefills=num_prefills,
        num_decodes=num_decodes,
        non_spec_token_indx=None,
        spec_query_start_loc=torch.tensor([0, 6, 12], dtype=torch.int32),
        spec_state_indices_tensor=torch.tensor([[1, 0], [2, 0]], dtype=torch.int32),
        spec_decode_metadata=SimpleNamespace(spec_causal_conv1d=conv_meta),
    )
    if deferred:
        meta.record_rows = torch.tensor([0, 1], dtype=torch.int32)
        meta.pending = torch.tensor([2, 0], dtype=torch.int32)
    return meta


def _make_kda_verify_metadata():
    return SimpleNamespace(
        kda_verify=SimpleNamespace(
            query_start_loc=torch.tensor([0, 6, 12], dtype=torch.int32),
            cache_indices=torch.tensor([1, 2], dtype=torch.int32),
            num_accepted_tokens=torch.tensor([1, 2], dtype=torch.int32),
            record_rows=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            pending=torch.tensor([2, 1, 0, 0], dtype=torch.int32),
        )
    )


def test_weight_extractors_standard_and_transposed_packed():
    layer = _make_fake_layer()
    w_in, s_in, packed_in = _extract_mxfp8_weight_and_scale(layer.in_proj_qkvbfg_a, 4876, 7168)
    assert tuple(w_in.shape) == (4876, 7168) and tuple(s_in.shape) == (4876, 224) and packed_in is None
    w_o, s_o, packed_o = _extract_mxfp8_weight_and_scale(layer.o_proj, 7168, 12288)
    assert tuple(w_o.shape) == (7168, 12288) and tuple(s_o.shape) == (7168, 384) and packed_o is None

    layer_tp = _make_fake_layer(transposed_weights=True, packed_scales=True)
    w_in2, s_in2, packed_in2 = _extract_mxfp8_weight_and_scale(layer_tp.in_proj_qkvbfg_a, 4876, 7168)
    assert tuple(w_in2.shape) == (4876, 7168) and tuple(s_in2.shape) == (4876, 224)
    assert packed_in2 is not None and tuple(packed_in2.shape) == (112, 4876, 2)
    w_o2, s_o2, packed_o2 = _extract_mxfp8_weight_and_scale(layer_tp.o_proj, 7168, 12288)
    assert tuple(w_o2.shape) == (7168, 12288) and tuple(s_o2.shape) == (7168, 384)
    assert packed_o2 is not None and tuple(packed_o2.shape) == (192, 7168, 2)

    w_fb = _extract_bf16_linear_weight(layer.f_b_proj, 12288, 128)
    w_gb = _extract_bf16_linear_weight(layer.g_b_proj, 12288, 128)
    assert tuple(w_fb.shape) == (12288, 128)
    assert tuple(w_gb.shape) == (12288, 128)


def test_lifecycle_admission_capture_gate_and_run(monkeypatch):
    mega_mod._SHARED_COMM_CTX.clear()
    calls = []
    ctx_creations = []
    ctx_freed = []
    warmups = []

    class FakeCommCtx:
        def __init__(self, *, rank, world_size, device_id):
            self.rank = rank
            self.world_size = world_size
            self.device_id = device_id
            ctx_creations.append((rank, world_size, device_id))

        def free(self):
            ctx_freed.append(self)

    class FakeRunner:
        def warmup(self, comm_ctx, *, channel_first=False):
            warmups.append((comm_ctx, channel_first))

    def fake_mega_op(*args, comm_ctx, lower_bound, norm_eps, out=None):
        calls.append((args, comm_ctx, lower_bound, norm_eps, out))
        hidden = args[0]
        res = torch.full_like(hidden, 2.0)
        if out is not None:
            out.copy_(res)
            return out
        return res

    fake_mega_op.comm_context_cls = FakeCommCtx
    fake_mega_op.pack_mxfp8_weight_nz = lambda w, s: (w, s)
    fake_mega_op.get_runner = lambda: FakeRunner()

    fake_flashinfer = types.ModuleType("flashinfer")
    fake_glm = types.ModuleType("flashinfer.glm")
    fake_glm.glm_kda_ag_verify_oproj = fake_mega_op
    fake_flashinfer.glm = fake_glm
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.glm", fake_glm)

    shared_group = SimpleNamespace(rank_in_group=3, barrier=lambda: None, broadcast_object=lambda obj, src=0: obj)
    layer1 = _make_fake_layer(dim_first=False, transposed_weights=True, packed_scales=True, group=shared_group)
    layer2 = _make_fake_layer(dim_first=True, group=shared_group)
    fake_model = SimpleNamespace(modules=lambda: [layer1, layer2])

    ctx = initialize_prepared(fake_model)
    assert ctx is not None
    assert layer1._kda_ag_verify_oproj is not None and layer2._kda_ag_verify_oproj is not None
    b1, b2 = layer1._kda_ag_verify_oproj, layer2._kda_ag_verify_oproj
    assert b1.comm_ctx is ctx and b2.comm_ctx is ctx
    assert len(ctx_creations) == 1
    assert set(warmups) == {(ctx, False), (ctx, True)}
    # Packed (K//64, N, 2) scales are shared directly with the fallback weight scale.
    assert tuple(b1.s_in.shape) == (112, 4876, 2)
    assert tuple(b1.s_o.shape) == (192, 7168, 2)

    # Reject BF16 decay_cache/normalized_key_cache at prepare time.
    bf16_layer = _make_fake_layer(verify_dtype=torch.bfloat16)
    assert KdaAgVerifyOprojBinding.prepare(bf16_layer, comm_ctx=ctx, warmup=False) is None

    hidden = torch.randn((12, 7168), dtype=torch.bfloat16)
    meta_eager = _make_metadata(deferred=False)
    meta_deferred = _make_metadata(deferred=True)
    meta_kda_verify = _make_kda_verify_metadata()

    # Must reject outside ACLGraph capture to avoid DP collective divergence.
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "capturing", False)
    assert b1.can_run(layer1, hidden, meta_deferred) is False
    assert b1.can_run(layer1, hidden, meta_kda_verify) is False

    # Enable capture gate.
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "capturing", True)
    assert b1.can_run(layer1, hidden, meta_eager) is True
    assert b1.can_run(layer1, hidden, meta_deferred) is True
    assert b1.can_run(layer1, hidden, meta_kda_verify) is True
    # Reject prefill, mixed batch, oversized capacity, BF16 checkpoint, and BF16 verify records.
    assert b1.can_run(layer1, hidden, _make_metadata(num_prefills=1)) is False
    assert b1.can_run(layer1, hidden, _make_metadata(num_decodes=1)) is False
    assert b1.can_run(layer1, torch.randn((97, 7168), dtype=torch.bfloat16), meta_eager) is False
    assert b1.can_run(_make_fake_layer(checkpoint_dtype=torch.bfloat16), hidden, meta_eager) is False
    assert b1.can_run(_make_fake_layer(verify_dtype=torch.bfloat16), hidden, meta_eager) is False

    # Test DP capacity padding + output_buffer copy + eager fallback record_rows/pending.
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "max_tokens_across_dp", 16)
    out_buf = torch.zeros_like(hidden)
    ret = b1.run(layer1, hidden, meta_eager, out_buf)
    assert ret is None
    assert torch.equal(out_buf, torch.full_like(hidden, 2.0))
    call_args = calls[-1][0]
    assert tuple(call_args[0].shape) == (16, 7168)
    assert torch.equal(call_args[16], torch.tensor([0, 1], dtype=torch.int32))
    assert torch.equal(call_args[17], torch.tensor([0, 0], dtype=torch.int32))

    # Test GLM-CSA kda_verify metadata passthrough + DS conv_history transpose.
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "max_tokens_across_dp", 12)
    out_direct = b2.run(layer2, hidden, meta_kda_verify, None)
    assert out_direct is not None and tuple(out_direct.shape) == (12, 7168)
    call_args_kv = calls[-1][0]
    assert tuple(call_args_kv[8].shape) == (4, 8, 36864)
    assert call_args_kv[8].stride(1) == 1
    assert torch.equal(call_args_kv[16], torch.tensor([0, 1], dtype=torch.int32))
    assert torch.equal(call_args_kv[17], meta_kda_verify.kda_verify.pending)

    shutdown_prepared(ctx)
    assert ctx_freed == [ctx]
    assert mega_mod._SHARED_COMM_CTX == {}
