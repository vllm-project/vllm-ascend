# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for A5 GLM KDA 8-rank fused AG + Verify + o_proj integration."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import torch

from vllm_ascend.models.glm5next import megakdn as mega_mod
from vllm_ascend.models.glm5next.megakdn import (
    MegaKdnBinding,
    WatermarkPendingTracker,
    _extract_bf16_linear_weight,
    _extract_mxfp8_weight_and_scale,
    compute_watermark_record_window,
    flush_lazy_records,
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
    record_window: int = 20,
    num_spec: int = 5,
    commit_watermark: int | None = None,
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
        correction=torch.zeros((4, 96, record_window, 128), dtype=torch.float32),
        key_gate=torch.zeros((4, 96, record_window, 256), dtype=torch.bfloat16),
        decay_cache=torch.zeros((4, 96, record_window, 128), dtype=verify_dtype),
        normalized_key_cache=torch.zeros((4, 96, record_window, 128), dtype=verify_dtype),
    )
    if group is None:
        group = SimpleNamespace(rank_in_group=3, barrier=lambda: None, broadcast_object=lambda obj, src=0: obj)
    return SimpleNamespace(
        _use_megakdn=True,
        _megakdn=None,
        _kda_commit_watermark=commit_watermark,
        num_spec=num_spec,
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


def _make_kda_verify_metadata(*, commit_watermark=None):
    kv = SimpleNamespace(
        query_start_loc=torch.tensor([0, 6, 12], dtype=torch.int32),
        cache_indices=torch.tensor([1, 2], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([1, 2], dtype=torch.int32),
        record_rows=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        pending=torch.tensor([13, 5, 0, 0], dtype=torch.int32),
    )
    if commit_watermark is not None:
        kv.commit_watermark = commit_watermark
    return SimpleNamespace(kda_verify=kv)


def test_weight_extractors_and_record_window_helper():
    assert compute_watermark_record_window(5, 1) == 6
    assert compute_watermark_record_window(5, 12) == 20
    assert compute_watermark_record_window(5, 15) == 20
    assert compute_watermark_record_window(7, 12) == 20
    assert compute_watermark_record_window(7, 16) == 24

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


def test_lifecycle_admission_watermark_and_run(monkeypatch):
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

    def fake_prepare_in_proj(w, s):
        w_pad = torch.zeros((4880, 7168), dtype=w.dtype)
        w_pad[:4620] = w[:4620]
        w_pad[4624:4880] = w[4620:4876]
        s_pad = torch.zeros((112, 4880, 2), dtype=s.dtype)
        s_kn = s.reshape(4876, 112, 2).permute(1, 0, 2).contiguous()
        s_pad[:, :4620, :] = s_kn[:, :4620, :]
        s_pad[:, 4624:4880, :] = s_kn[:, 4620:4876, :]
        return w_pad, s_pad

    def fake_prepare_o_proj(w, s):
        return w, s.reshape(7168, 192, 2).permute(1, 0, 2).contiguous()

    def fake_mega_op(*args, comm_ctx, lower_bound, norm_eps, out=None, commit_watermark=None):
        calls.append((args, comm_ctx, lower_bound, norm_eps, out, commit_watermark))
        hidden = args[0]
        res = torch.full_like(hidden, 2.0)
        if out is not None:
            out.copy_(res)
            return out
        return res

    fake_mega_op.supports_commit_watermark = True
    fake_mega_op.comm_context_cls = FakeCommCtx
    fake_mega_op.pack_mxfp8_weight_nz = fake_prepare_o_proj
    fake_mega_op.prepare_in_proj_weights = fake_prepare_in_proj
    fake_mega_op.prepare_o_proj_weights = fake_prepare_o_proj
    fake_mega_op.get_runner = lambda: FakeRunner()

    fake_flashinfer = types.ModuleType("flashinfer")
    fake_glm = types.ModuleType("flashinfer.glm")
    fake_glm.megakdn = fake_mega_op
    fake_flashinfer.glm = fake_glm
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.glm", fake_glm)

    shared_group = SimpleNamespace(rank_in_group=3, barrier=lambda: None, broadcast_object=lambda obj, src=0: obj)
    # layer1 has W_buf=20 -> supports default watermark=15; layer2 has W_buf=6 -> auto-clamped to watermark=1!
    layer1 = _make_fake_layer(
        dim_first=False, transposed_weights=True, packed_scales=True, record_window=20, group=shared_group
    )
    layer2 = _make_fake_layer(dim_first=True, record_window=6, group=shared_group)
    fake_model = SimpleNamespace(modules=lambda: [layer1, layer2])

    ctx = initialize_prepared(fake_model)
    assert ctx is not None
    assert layer1._megakdn is not None and layer2._megakdn is not None
    b1, b2 = layer1._megakdn, layer2._megakdn
    assert b1.comm_ctx is ctx and b2.comm_ctx is ctx
    assert b1.effective_commit_watermark == 15
    assert b2.effective_commit_watermark == 1
    assert len(ctx_creations) == 1
    assert set(warmups) == {(ctx, False), (ctx, True)}
    # in_proj uses 4880-aligned E8M0 scale; o_proj shares pre-packed (192, 7168, 2) scale directly!
    assert tuple(b1.s_in.shape) == (112, 4880, 2)
    assert (b1.s_in[:, 4620:4624, :] == 0).all()
    assert tuple(b1.s_o.shape) == (192, 7168, 2)
    assert b1.s_o.data_ptr() == layer1.o_proj.weight_scale.data_ptr()

    # Reject BF16 decay_cache/normalized_key_cache and oversized record_window > 24 at prepare time.
    assert MegaKdnBinding.prepare(_make_fake_layer(verify_dtype=torch.bfloat16), comm_ctx=ctx, warmup=False) is None
    assert MegaKdnBinding.prepare(_make_fake_layer(record_window=25), comm_ctx=ctx, warmup=False) is None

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
    assert b1.can_run(layer1, hidden, _make_kda_verify_metadata(commit_watermark=torch.tensor([1.0]))) is False
    assert b1.can_run(layer1, hidden, _make_metadata(num_prefills=1)) is False
    assert b1.can_run(layer1, hidden, _make_metadata(num_decodes=1)) is False
    assert b1.can_run(layer1, torch.randn((257, 7168), dtype=torch.bfloat16), meta_eager) is False
    # Verify high-concurrency admission up to B=32, C=256 (e.g. MTP5 B=24/32 -> C=144/192, MTP7 B=32 -> C=256).
    meta_b32 = SimpleNamespace(
        kda_verify=SimpleNamespace(
            query_start_loc=torch.arange(0, 33 * 6, 6, dtype=torch.int32),
            cache_indices=torch.arange(1, 33, dtype=torch.int32),
            num_accepted_tokens=torch.ones((32,), dtype=torch.int32),
            record_rows=torch.arange(32, dtype=torch.int32),
            pending=torch.zeros((32,), dtype=torch.int32),
        )
    )
    meta_b33 = SimpleNamespace(
        kda_verify=SimpleNamespace(
            query_start_loc=torch.arange(0, 34 * 6, 6, dtype=torch.int32),
            cache_indices=torch.arange(1, 34, dtype=torch.int32),
            num_accepted_tokens=torch.ones((33,), dtype=torch.int32),
            record_rows=torch.arange(33, dtype=torch.int32),
            pending=torch.zeros((33,), dtype=torch.int32),
        )
    )
    assert b1.can_run(layer1, torch.randn((192, 7168), dtype=torch.bfloat16), meta_b32) is True
    assert b1.can_run(layer1, torch.randn((256, 7168), dtype=torch.bfloat16), meta_b32) is True
    assert b1.can_run(layer1, torch.randn((198, 7168), dtype=torch.bfloat16), meta_b33) is False
    assert b1.can_run(_make_fake_layer(checkpoint_dtype=torch.bfloat16), hidden, meta_eager) is False
    assert b1.can_run(_make_fake_layer(verify_dtype=torch.bfloat16), hidden, meta_eager) is False

    # Test DP capacity padding + output_buffer copy + default watermark=15 tensor passed to op.
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "max_tokens_across_dp", 16)
    out_buf = torch.zeros_like(hidden)
    ret = b1.run(layer1, hidden, meta_eager, out_buf)
    assert ret is None
    assert torch.equal(out_buf, torch.full_like(hidden, 2.0))
    call_args, _, _, _, _, call_wm = calls[-1]
    assert tuple(call_args[0].shape) == (16, 7168)
    assert torch.equal(call_wm, torch.tensor([15], dtype=torch.int32))

    # Test explicit metadata commit_watermark override + DS conv_history transpose.
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "max_tokens_across_dp", 12)
    override_wm = torch.tensor([1], dtype=torch.int32)
    meta_kv_override = _make_kda_verify_metadata(commit_watermark=override_wm)
    out_direct = b2.run(layer2, hidden, meta_kv_override, None)
    assert out_direct is not None and tuple(out_direct.shape) == (12, 7168)
    call_args_kv, _, _, _, _, call_wm_kv = calls[-1]
    assert tuple(call_args_kv[8].shape) == (4, 8, 36864)
    assert call_args_kv[8].stride(1) == 1
    assert call_wm_kv is override_wm

    shutdown_prepared(ctx)
    assert ctx_freed == [ctx]
    assert mega_mod._SHARED_COMM_CTX == {}


def test_watermark_pending_tracker_and_fallback_flush():
    tracker = WatermarkPendingTracker(max_records=4, device="cpu", commit_watermark=12)
    recs = torch.tensor([0, 2], dtype=torch.int32)
    pages = torch.tensor([1, 2], dtype=torch.int32)

    # Step 0 -> 1: accumulate [5, 4]
    tracker.advance(recs, torch.tensor([5, 4], dtype=torch.int32), pages)
    assert tracker.pending.tolist() == [5, 0, 4, 0]

    # Step 1 -> 2: accumulate [6, 5] -> [11, 9] (both < 12, stay lazy)
    tracker.advance(recs, torch.tensor([6, 5], dtype=torch.int32), pages)
    assert tracker.pending.tolist() == [11, 0, 9, 0]

    # Step 2 -> 3: accept [6, 2] -> [17, 11] (slot 0 >= 12 will flush in Step 3!)
    tracker.advance(recs, torch.tensor([6, 2], dtype=torch.int32), pages)
    assert tracker.pending.tolist() == [17, 0, 11, 0]

    # Step 3 -> 4: since slot 0 had prev=17 >= 12, it flushed in Step 3 and resets to new acc=3; slot 2 accumulates 11+3=14!
    tracker.advance(recs, torch.tensor([3, 3], dtype=torch.int32), pages)
    assert tracker.pending.tolist() == [3, 0, 14, 0]

    # Verify fallback flush folds exact FP32 state and clears pending.
    layer = _make_fake_layer(record_window=20)
    layer.kv_cache[1].fill_(0.5)
    layer.recoverssm_records.decay_cache.fill_(0.9)
    layer.recoverssm_records.normalized_key_cache.fill_(0.125)
    layer.recoverssm_records.correction.fill_(0.25)

    ref_state_p1 = layer.kv_cache[1][1].clone()
    for _ in range(3):
        ref_state_p1 = ref_state_p1 * 0.9 + 0.25 * 0.125

    flushed = flush_lazy_records(
        layer.kv_cache[1],
        layer.recoverssm_records.correction,
        layer.recoverssm_records.decay_cache,
        layer.recoverssm_records.normalized_key_cache,
        pages,
        recs,
        tracker.pending,
    )
    assert flushed == 2
    assert tracker.pending.tolist() == [0, 0, 0, 0]
    assert torch.allclose(layer.kv_cache[1][1], ref_state_p1, atol=1e-6)


def test_prepare_and_run_detach_requires_grad_parameters(monkeypatch):
    calls = []

    def fake_prepare_in_proj(w, s):
        w_pad = torch.zeros((4880, 7168), dtype=w.dtype)
        w_pad[:4620] = w[:4620]
        w_pad[4624:4880] = w[4620:4876]
        s_pad = torch.zeros((112, 4880, 2), dtype=s.dtype)
        s_kn = s.reshape(4876, 112, 2).permute(1, 0, 2).contiguous()
        s_pad[:, :4620, :] = s_kn[:, :4620, :]
        s_pad[:, 4624:4880, :] = s_kn[:, 4620:4876, :]
        return w_pad, s_pad

    def fake_prepare_o_proj(w, s):
        return w, s.reshape(7168, 192, 2).permute(1, 0, 2).contiguous()

    def fake_mega_op(*args, comm_ctx, lower_bound, norm_eps, out=None, commit_watermark=None):
        calls.append(args)
        hidden = args[0]
        res = torch.zeros_like(hidden)
        if out is not None:
            out.copy_(res)
            return out
        return res

    fake_mega_op.supports_commit_watermark = True
    fake_mega_op.comm_context_cls = object
    fake_mega_op.pack_mxfp8_weight_nz = fake_prepare_o_proj
    fake_mega_op.prepare_in_proj_weights = fake_prepare_in_proj
    fake_mega_op.prepare_o_proj_weights = fake_prepare_o_proj

    fake_flashinfer = types.ModuleType("flashinfer")
    fake_glm = types.ModuleType("flashinfer.glm")
    fake_glm.megakdn = fake_mega_op
    fake_flashinfer.glm = fake_glm
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.glm", fake_glm)

    layer = _make_fake_layer(record_window=20)
    layer.A_log = torch.nn.Parameter(torch.randn((1, 1, 96, 1), dtype=torch.float32), requires_grad=True)
    layer.dt_bias = torch.nn.Parameter(torch.randn((96, 128), dtype=torch.float32), requires_grad=True)
    layer.o_norm.weight = torch.nn.Parameter(torch.ones((128,), dtype=torch.float32), requires_grad=True)
    layer.f_b_proj.weight = torch.nn.Parameter(torch.randn((12288, 128), dtype=torch.bfloat16), requires_grad=True)
    layer.g_b_proj.weight = torch.nn.Parameter(torch.randn((128, 12288), dtype=torch.bfloat16), requires_grad=True)
    layer._merged_conv_weight = torch.nn.Parameter(torch.randn((4, 36864), dtype=torch.bfloat16), requires_grad=True)

    # Views on leaf requires_grad=True parameters retain requires_grad even under inference_mode;
    # prepare() and run() must detach them so CATLASS DLPack export never raises BufferError.
    with torch.inference_mode():
        binding = MegaKdnBinding.prepare(layer, comm_ctx=object(), warmup=False)
        assert binding is not None
        for tensor in (
            binding.a_log,
            binding.dt_bias,
            binding.norm_weight,
            binding.w_fb,
            binding.w_gb,
            binding.w_in_nz,
            binding.s_in,
            binding.w_o_nz,
            binding.s_o,
        ):
            assert not tensor.requires_grad
            tensor.__dlpack__()

        assert binding.a_log.data_ptr() == layer.A_log.data_ptr()
        assert binding.dt_bias.data_ptr() == layer.dt_bias.data_ptr()
        assert binding.norm_weight.data_ptr() == layer.o_norm.weight.data_ptr()
        assert binding.w_fb.data_ptr() == layer.f_b_proj.weight.data_ptr()

        monkeypatch.setattr(mega_mod._EXTRA_CTX, "max_tokens_across_dp", 12)
        hidden = torch.randn((12, 7168), dtype=torch.bfloat16)
        binding.run(layer, hidden, _make_kda_verify_metadata(), None)
        conv_w_arg = calls[-1][7]
        assert not conv_w_arg.requires_grad
        assert conv_w_arg.data_ptr() == layer._merged_conv_weight.data_ptr()
        conv_w_arg.__dlpack__()
