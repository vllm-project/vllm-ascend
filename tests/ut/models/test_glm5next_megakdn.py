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
    can_use_megakdn_deferred_commit,
    can_use_watermark_lazy_commit,
    clamp_watermark,
    compute_may_cross_boundary,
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
    assert b1.can_run(layer1, torch.randn((641, 7168), dtype=torch.bfloat16), meta_eager) is False
    # Verify high-concurrency admission up to B=80, C=640 (e.g. MTP5 B=80 -> C=480, MTP7 B=80 -> C=640).
    meta_b80 = SimpleNamespace(
        kda_verify=SimpleNamespace(
            query_start_loc=torch.arange(0, 81 * 6, 6, dtype=torch.int32),
            cache_indices=torch.arange(1, 81, dtype=torch.int32),
            num_accepted_tokens=torch.ones((80,), dtype=torch.int32),
            record_rows=torch.arange(80, dtype=torch.int32),
            pending=torch.zeros((80,), dtype=torch.int32),
        )
    )
    meta_b81 = SimpleNamespace(
        kda_verify=SimpleNamespace(
            query_start_loc=torch.arange(0, 82 * 6, 6, dtype=torch.int32),
            cache_indices=torch.arange(1, 82, dtype=torch.int32),
            num_accepted_tokens=torch.ones((81,), dtype=torch.int32),
            record_rows=torch.arange(81, dtype=torch.int32),
            pending=torch.zeros((81,), dtype=torch.int32),
        )
    )
    assert b1.can_run(layer1, torch.randn((480, 7168), dtype=torch.bfloat16), meta_b80) is True
    assert b1.can_run(layer1, torch.randn((640, 7168), dtype=torch.bfloat16), meta_b80) is True
    assert b1.can_run(layer1, torch.randn((486, 7168), dtype=torch.bfloat16), meta_b81) is False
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


def test_clamp_watermark_preconditions_and_boundary_check(monkeypatch):
    # Hardware max_fold_len = 20: (wm - 1) + (num_spec + 1) <= 20
    assert clamp_watermark(5, 1) == 1
    assert clamp_watermark(5, 12) == 12
    assert clamp_watermark(5, 15) == 15
    assert clamp_watermark(5, 16) == 15  # MTP5 safe ceiling is 15 (14 + 6 = 20)
    assert clamp_watermark(7, 15) == 13  # MTP7 safe ceiling is 13 (12 + 8 = 20)
    assert clamp_watermark(3, 16) == 16  # MTP3 safe ceiling is 16 (15 + 4 = 19 <= 20)
    assert clamp_watermark(5, 15, record_window=6) == 1
    assert clamp_watermark(5, 15, record_window=17) == 12
    assert clamp_watermark(5, 12, record_window=20) == 12

    def _cfg(
        *,
        enable_megakdn=True,
        wm=12,
        full_cg=True,
        use_replayssm=True,
        num_spec=5,
        adaptive=False,
        pcp=1,
        pp=1,
        dcp=1,
        lora=None,
        kv_transfer=None,
        prefix_caching=False,
    ):
        monkeypatch.setattr(
            mega_mod,
            "get_ascend_config",
            lambda: SimpleNamespace(enable_megakdn=enable_megakdn, megakdn_commit_watermark=wm),
        )
        return SimpleNamespace(
            compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: full_cg)),
            cache_config=SimpleNamespace(use_replayssm=use_replayssm, enable_prefix_caching=prefix_caching),
            speculative_config=SimpleNamespace(num_speculative_tokens=num_spec, enable_adaptive_verification=adaptive),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=pcp, pipeline_parallel_size=pp, decode_context_parallel_size=dcp
            ),
            lora_config=lora,
            kv_transfer_config=kv_transfer,
        )

    assert can_use_watermark_lazy_commit(_cfg(wm=12)) is True
    assert can_use_watermark_lazy_commit(_cfg(wm=15, prefix_caching=True)) is True  # standalone align supported!
    assert can_use_watermark_lazy_commit(_cfg(wm=1)) is False
    assert can_use_megakdn_deferred_commit(_cfg(wm=1)) is True
    assert can_use_megakdn_deferred_commit(_cfg(wm=15)) is True
    assert (
        can_use_megakdn_deferred_commit(
            _cfg(wm=1, kv_transfer=SimpleNamespace(is_kv_producer=False, kv_role="kv_consumer"), prefix_caching=False)
        )
        is True
    )
    assert (
        can_use_megakdn_deferred_commit(
            _cfg(wm=1, kv_transfer=SimpleNamespace(is_kv_producer=False, kv_role="kv_consumer"), prefix_caching=True)
        )
        is False
    )
    assert can_use_watermark_lazy_commit(_cfg(full_cg=False)) is False
    assert can_use_watermark_lazy_commit(_cfg(adaptive=True)) is False
    assert can_use_watermark_lazy_commit(_cfg(pcp=2)) is False
    assert can_use_watermark_lazy_commit(_cfg(kv_transfer=SimpleNamespace(is_kv_producer=True, kv_role="kv_producer"))) is False
    assert can_use_watermark_lazy_commit(_cfg(kv_transfer=SimpleNamespace(is_kv_producer=False, kv_role="kv_consumer"))) is True
    # KV-consumer + prefix caching align pre-copy races with flush -> safely disabled.
    assert (
        can_use_watermark_lazy_commit(
            _cfg(kv_transfer=SimpleNamespace(is_kv_producer=False, kv_role="kv_consumer"), prefix_caching=True)
        )
        is False
    )

    # Pure CPU async-safe boundary check
    assert compute_may_cross_boundary(torch.tensor([50, 80], dtype=torch.int32), 2, 128, 6, max_concurrent_batches=1) is False
    assert compute_may_cross_boundary(torch.tensor([50, 128], dtype=torch.int32), 2, 128, 6, max_concurrent_batches=1) is True
    assert compute_may_cross_boundary(torch.tensor([50, 130], dtype=torch.int32), 2, 128, 6, max_concurrent_batches=1) is True
    # Async M=2 widens margin to 2*6=12 so n=138 still spans boundary 128 (low=126 < 128 <= 138).
    assert compute_may_cross_boundary(torch.tensor([50, 138], dtype=torch.int32), 2, 128, 6, max_concurrent_batches=1) is False
    assert compute_may_cross_boundary(torch.tensor([50, 138], dtype=torch.int32), 2, 128, 6, max_concurrent_batches=2) is True
    # Missing seq_lens conservatively returns True when block_size is set.
    assert compute_may_cross_boundary(None, 2, 128, 6, max_concurrent_batches=1) is True

    # Legacy flashinfer op without commit_watermark parameter must clamp effective_commit_watermark to 1.
    def legacy_op(hidden, *args, comm_ctx, lower_bound, norm_eps, out=None):
        return hidden

    legacy_op.comm_context_cls = object
    legacy_op.prepare_in_proj_weights = lambda w, s: (w, s)
    legacy_op.prepare_o_proj_weights = lambda w, s: (w, s)
    legacy_op.pack_mxfp8_weight_nz = lambda w, s: (w, s)
    fake_fi = types.ModuleType("flashinfer")
    fake_g = types.ModuleType("flashinfer.glm")
    fake_g.megakdn = legacy_op
    fake_fi.glm = fake_g
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.glm", fake_g)
    b_legacy = MegaKdnBinding.prepare(_make_fake_layer(record_window=20, commit_watermark=12), comm_ctx=object(), warmup=False)
    assert b_legacy is not None and b_legacy.effective_commit_watermark == 1


def test_watermark_tracker_sink_query_clamp_dead_slot_and_conv_compaction():
    tracker = WatermarkPendingTracker(max_records=4, device="cpu", commit_watermark=12)
    # Padded capture fills -1 (inactive) and 1 (conv offset 0).
    cap_recs, cap_acc = tracker.prepare_capture(4)
    assert cap_recs.tolist() == [-1, -1, -1, -1]
    assert cap_acc.tolist() == [1, 1, 1, 1]

    # Live batch has 2 requests (slots [2, 0]) padded to 4; padded rows must stay -1 and never clobber slot 0.
    staged_recs, staged_acc = tracker.prepare_step(
        torch.tensor([2, 0], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int32),
        padded_batch_size=4,
    )
    assert staged_recs.data_ptr() == cap_recs.data_ptr()
    assert staged_acc.data_ptr() == cap_acc.data_ptr()
    assert staged_recs.tolist() == [2, 0, -1, -1]
    assert staged_acc.tolist() == [1, 1, 1, 1]

    # Advance with query_start_loc: row 1 has query_len=3 so accepted=5 is clamped to 3; padded rows ignored.
    q_starts = torch.tensor([0, 6, 9, 9, 9], dtype=torch.int32)
    pages_pad = torch.tensor([1, 2, 0, 0], dtype=torch.int32)
    tracker.advance(
        staged_recs,
        torch.tensor([5, 5, 6, 6], dtype=torch.int32),
        pages_pad,
        query_start_loc=q_starts,
        max_step_window=6,
    )
    assert tracker.pending.tolist() == [3, 0, 5, 0]
    assert tracker.last_accepted.tolist() == [3, 1, 5, 1]

    # Verify next step carries [5, 3] into fixed-address step_conv_accepted.
    staged_recs2, staged_acc2 = tracker.prepare_step(
        torch.tensor([2, 0], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int32),
        padded_batch_size=4,
    )
    assert staged_acc2.tolist() == [5, 3, 1, 1]

    # Dead slot protection: suppose slot 0 finished (page 2 recycled!) while slot 2 is still live.
    # flush_active(..., live_slots={2}) must fold slot 2 (SD & DS) and NEVER touch recycled page 2!
    layer_sd = _make_fake_layer(dim_first=False, record_window=20)
    layer_ds = _make_fake_layer(dim_first=True, record_window=20)
    for lyr in (layer_sd, layer_ds):
        lyr.kv_cache[1].fill_(0.5)
        lyr.recoverssm_records.decay_cache.fill_(0.9)
        lyr.recoverssm_records.normalized_key_cache.fill_(0.125)
        lyr.recoverssm_records.correction.fill_(0.25)
        for row in range(8):
            if lyr._conv_state_dim_first:
                lyr.kv_cache[0][1, :, row].fill_(float(row + 1))
                lyr.kv_cache[0][2, :, row].fill_(99.0)
            else:
                lyr.kv_cache[0][1, row, :].fill_(float(row + 1))
                lyr.kv_cache[0][2, row, :].fill_(99.0)

    ref_p1 = torch.full((96, 128, 128), 0.5, dtype=torch.float32)
    for _ in range(5):
        ref_p1 = ref_p1 * 0.9 + 0.25 * 0.125

    flushed = tracker.flush_active((layer_sd, layer_ds), live_slots={2})
    assert flushed == 1
    assert tracker.pending.tolist() == [0, 0, 0, 0]
    assert tracker.last_accepted.tolist() == [1, 1, 1, 1]
    assert tracker.slot_page[0].item() == 0  # dead slot page cleared
    # Page 1 folded + conv compacted [4, 5, 6] -> [0, 1, 2] (values 5.0, 6.0, 7.0)
    assert torch.allclose(layer_sd.kv_cache[1][1], ref_p1, atol=1e-5)
    assert torch.allclose(layer_ds.kv_cache[1][1], ref_p1, atol=1e-5)
    assert layer_sd.kv_cache[0][1, :3, 0].tolist() == [5.0, 6.0, 7.0]
    assert layer_ds.kv_cache[0][1, 0, :3].tolist() == [5.0, 6.0, 7.0]
    # Recycled page 2 was NEVER modified by dead slot 0!
    assert torch.equal(layer_sd.kv_cache[1][2], torch.full((96, 128, 128), 0.5))
    assert layer_sd.kv_cache[0][2, :3, 0].tolist() == [99.0, 99.0, 99.0]


def test_multigroup_mamba_state_capture_replay_idle_reuse_align_fallback_and_recovery(monkeypatch):
    import numpy as np
    from vllm.config.compilation import CUDAGraphMode
    from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    # Simulate 2 independent Mamba groups (mirroring GLM-5.3's 3-group split!)
    g0_layer = _make_fake_layer(dim_first=False, record_window=20)
    g1_layer = _make_fake_layer(dim_first=True, record_window=20)
    for lyr in (g0_layer, g1_layer):
        lyr.kv_cache[1].fill_(1.0)
        lyr.recoverssm_records.decay_cache.fill_(0.8)
        lyr.recoverssm_records.normalized_key_cache.fill_(0.25)
        lyr.recoverssm_records.correction.fill_(0.5)

    def _make_binding(layer):
        b = MegaKdnBinding(
            op=object(),
            comm_ctx=object(),
            w_in_nz=torch.empty((1,), dtype=torch.uint8),
            s_in=torch.empty((1,), dtype=torch.uint8),
            w_fb=torch.empty((1,), dtype=torch.bfloat16),
            w_gb=torch.empty((1,), dtype=torch.bfloat16),
            w_o_nz=torch.empty((1,), dtype=torch.uint8),
            s_o=torch.empty((1,), dtype=torch.uint8),
            a_log=torch.empty((1,), dtype=torch.float32),
            dt_bias=torch.empty((1,), dtype=torch.float32),
            norm_weight=torch.empty((1,), dtype=torch.float32),
            norm_eps=1e-6,
            channel_first=layer._conv_state_dim_first,
            effective_commit_watermark=12,
        )
        # Simulate capture of padded FULL graph shape (B_pad=4, C_pad=24)
        b._captured_shapes.add((4, 24))
        layer._megakdn = b
        return b

    _make_binding(g0_layer)
    _make_binding(g1_layer)

    def _make_builder(name, layer):
        b = Glm5NextRecoverSSMMetadataBuilder.__new__(Glm5NextRecoverSSMMetadataBuilder)
        b.layer_names = [name]
        b.use_full_cuda_graph = True
        b.num_spec = 5
        b._capturing = False
        b.vllm_config = SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={name: layer})
        )
        b._megakdn_tracker = WatermarkPendingTracker(max_records=6, device="cpu", commit_watermark=12)
        return b

    b0 = _make_builder("kda_g0", g0_layer)
    b1 = _make_builder("kda_g1", g1_layer)

    # 1. Capture via build_for_cudagraph_capture sets _capturing=True even when _EXTRA_CTX.capturing is False!
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "capturing", False)

    def _make_md(num_spec, padded_bs=4, *, num_prefills=0, align_bs=None, commit_log=None, ctx=None):
        pages = torch.zeros((padded_bs, 1), dtype=torch.int32)
        for i in range(num_spec):
            pages[i, 0] = i + 1
        starts = torch.tensor([min(i, num_spec) * 6 for i in range(padded_bs + 1)], dtype=torch.int32)
        conv_meta = SimpleNamespace(num_accepted_tokens=torch.ones((padded_bs,), dtype=torch.int32))
        align_obj = SimpleNamespace(block_size=align_bs) if align_bs is not None else None
        md = SimpleNamespace(
            num_spec_decodes=num_spec,
            num_prefills=num_prefills,
            num_decodes=0,
            spec_state_indices_tensor=pages,
            spec_query_start_loc=starts,
            num_accepted_tokens=conv_meta.num_accepted_tokens,
            spec_decode_metadata=SimpleNamespace(spec_causal_conv1d=conv_meta),
            recoverssm_commit=SimpleNamespace(align=align_obj, request_indices=None),
            recoverssm_context=ctx,
            commit_recoverssm_state=lambda acc: commit_log.append(acc.tolist()) if commit_log is not None else None,
        )
        return md

    b0._capturing = True
    cap_md0 = b0._attach_megakdn_metadata(_make_md(num_spec=4, padded_bs=4))
    b0._capturing = False
    b1._capturing = True
    cap_md1 = b1._attach_megakdn_metadata(_make_md(num_spec=4, padded_bs=4))
    b1._capturing = False
    assert cap_md0.record_rows.tolist() == [-1, -1, -1, -1]
    assert cap_md1.record_rows.tolist() == [-1, -1, -1, -1]
    assert cap_md0.commit_watermark.tolist() == [12]
    cap_rec0_ptr = cap_md0.record_rows.data_ptr()
    cap_acc0_ptr = cap_md0.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens.data_ptr()

    # Construct lightweight AscendMambaHybridModelState stub
    ms = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    ms.vllm_config = SimpleNamespace(max_concurrent_batches=1)
    ms._megakdn_trackers = []
    ms._megakdn_reset_slots = []
    ms._active_megakdn_deferred = []
    ms._active_megakdn_boundary_ctxs = []
    ms._megakdn_req_id_to_index = {"req_a": 1, "req_b": 3}
    ms._pending_bulk_copy = None

    # 2. Live FULL-graph replay with live_reqs=2 < B_pad=4 (padded graph!) across BOTH groups!
    log0, log1 = [], []
    md0 = b0._attach_megakdn_metadata(_make_md(num_spec=2, padded_bs=4, commit_log=log0))
    md1 = b1._attach_megakdn_metadata(_make_md(num_spec=2, padded_bs=4, commit_log=log1))
    ms.attn_metadata = {"kda_g0": md0, "kda_g1": md1}
    batch_live = SimpleNamespace(
        is_dummy=False,
        num_reqs=2,
        num_reqs_after_padding=4,
        num_tokens=12,
        num_tokens_after_padding=24,
        idx_mapping=torch.tensor([1, 3, 0, 0], dtype=torch.int32),
        seq_lens_np=np.array([40, 60], dtype=np.int32),
    )
    ms._prepare_megakdn_watermark(batch_live, CUDAGraphMode.FULL, None, for_capture=False)
    assert md0._megakdn_deferred_commit is True and md1._megakdn_deferred_commit is True
    assert md0.record_rows.data_ptr() == cap_rec0_ptr
    assert md0.record_rows.tolist() == [1, 3, -1, -1]
    assert md0.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens.data_ptr() == cap_acc0_ptr
    md0.commit_recoverssm_state(torch.tensor([4, 5], dtype=torch.int32))
    md1.commit_recoverssm_state(torch.tensor([4, 5], dtype=torch.int32))
    assert log0 == [] and log1 == []
    assert b0._megakdn_tracker.pending.tolist() == [0, 4, 0, 5, 0, 0]
    assert b1._megakdn_tracker.pending.tolist() == [0, 4, 0, 5, 0, 0]

    # 3. Idle DP dummy step replays FULL graph -> stages [-1, -1, -1, -1] WITHOUT clearing live pending!
    md0_d = b0._attach_megakdn_metadata(_make_md(num_spec=0, padded_bs=4))
    md1_d = b1._attach_megakdn_metadata(_make_md(num_spec=0, padded_bs=4))
    ms.attn_metadata = {"kda_g0": md0_d, "kda_g1": md1_d}
    batch_dummy = SimpleNamespace(
        is_dummy=True, num_reqs=0, num_reqs_after_padding=4, num_tokens=0, num_tokens_after_padding=24, idx_mapping=None
    )
    ms._prepare_megakdn_watermark(batch_dummy, CUDAGraphMode.FULL, None, for_capture=False)
    assert b0._megakdn_tracker.step_record_rows[:4].tolist() == [-1, -1, -1, -1]
    assert b0._megakdn_tracker.pending.tolist() == [0, 4, 0, 5, 0, 0]  # live pending untouched!

    # 4. PD Decode slot reuse with SAME recycled page: add_request(1) must reset slot 1 cleanly!
    ms._megakdn_reset_slots.append(1)
    md0_r = b0._attach_megakdn_metadata(_make_md(num_spec=2, padded_bs=4, commit_log=log0))
    md1_r = b1._attach_megakdn_metadata(_make_md(num_spec=2, padded_bs=4, commit_log=log1))
    ms.attn_metadata = {"kda_g0": md0_r, "kda_g1": md1_r}
    ms._prepare_megakdn_watermark(batch_live, CUDAGraphMode.FULL, None, for_capture=False)
    assert b0._megakdn_tracker.pending.tolist() == [0, 0, 0, 5, 0, 0]  # slot 1 reset, slot 3 preserved!
    assert md0_r.num_accepted_tokens.tolist() == [1, 5, 1, 1]  # slot 1 conv_acc=1, slot 3 conv_acc=5!
    md0_r.commit_recoverssm_state(torch.tensor([3, 4], dtype=torch.int32))
    md1_r.commit_recoverssm_state(torch.tensor([3, 4], dtype=torch.int32))
    assert b0._megakdn_tracker.pending.tolist() == [0, 3, 0, 9, 0, 0]

    # 5. Align mode boundary-crossing step: flushes lazy records FIRST, binds ctx.set_step_record_rows, runs orig_commit!
    bound_rows = []
    fake_ctx0 = SimpleNamespace(set_step_record_rows=lambda r: bound_rows.append(None if r is None else r.tolist()))
    log_align = []
    md0_al = b0._attach_megakdn_metadata(_make_md(num_spec=2, padded_bs=4, align_bs=128, commit_log=log_align, ctx=fake_ctx0))
    ms.attn_metadata = {"kda_g0": md0_al}
    batch_cross = SimpleNamespace(
        is_dummy=False,
        num_reqs=2,
        num_reqs_after_padding=4,
        num_tokens=12,
        num_tokens_after_padding=24,
        idx_mapping=torch.tensor([1, 3, 0, 0], dtype=torch.int32),
        seq_lens_np=np.array([40, 129], dtype=np.int32),  # req 1 crosses 128!
    )
    ms._prepare_megakdn_watermark(batch_cross, CUDAGraphMode.FULL, None, for_capture=False)
    assert md0_al._megakdn_deferred_commit is False
    assert b0._megakdn_tracker.pending.tolist() == [0, 0, 0, 0, 0, 0]  # flushed BEFORE boundary step!
    assert bound_rows == [[1, 3, -1, -1]]
    md0_al.commit_recoverssm_state(torch.tensor([2, 3], dtype=torch.int32))
    assert log_align == [[2, 3]]  # real Triton commit ran!
    assert bound_rows[-1] is None  # step_record_rows cleared after commit!
    # Verify group 1 was NOT flushed yet when only group 0 crossed/flushed, and flushing group 1 now matches group 0!
    assert b1._megakdn_tracker.pending.tolist() == [0, 3, 0, 9, 0, 0]

    # 6. Mixed prefill fallback flushes group 1 ONCE cleanly without double-folding group 0!
    g0_state_before = g0_layer.kv_cache[1].clone()
    md0_mix = b0._attach_megakdn_metadata(_make_md(num_spec=2, padded_bs=4, num_prefills=1))
    md1_mix = b1._attach_megakdn_metadata(_make_md(num_spec=2, padded_bs=4, num_prefills=1))
    ms.attn_metadata = {"kda_g0": md0_mix, "kda_g1": md1_mix}
    ms._prepare_megakdn_watermark(batch_live, CUDAGraphMode.NONE, None, for_capture=False)
    assert torch.equal(g0_layer.kv_cache[1], g0_state_before)  # group 0 NOT double-folded!
    assert torch.allclose(g0_layer.kv_cache[1][1], g1_layer.kv_cache[1][1], atol=1e-5)
    assert torch.allclose(g0_layer.kv_cache[1][2], g1_layer.kv_cache[1][2], atol=1e-5)

    # 7. Failure recovery: failed execution resets in-flight staged slots without advancing.
    md0_f = b0._attach_megakdn_metadata(_make_md(num_spec=2, padded_bs=4))
    ms.attn_metadata = {"kda_g0": md0_f}
    ms._prepare_megakdn_watermark(batch_live, CUDAGraphMode.FULL, None, for_capture=False)
    b0._megakdn_tracker.pending[1] = 7
    assert len(ms._active_megakdn_deferred) == 1
    # Emulate finish_execution(failed=True)
    for md_item, trk, rr, *_ in ms._active_megakdn_deferred:
        if getattr(md_item, "_megakdn_deferred_commit", False):
            md_item._megakdn_deferred_commit = False
            trk.reset_slots(rr)
    ms._active_megakdn_deferred = []
    assert b0._megakdn_tracker.pending[1].item() == 0

    # 8. postprocess_state with int num_sampled (when upstream skips commit_recoverssm_state) still advances tracker!
    md0_i = b0._attach_megakdn_metadata(_make_md(num_spec=2, padded_bs=4))
    ms.attn_metadata = {"kda_g0": md0_i}
    ms._prepare_megakdn_watermark(batch_live, CUDAGraphMode.FULL, None, for_capture=False)
    assert md0_i._megakdn_deferred_commit is True
    orig_super = AscendMambaHybridModelState.__mro__[1]
    monkeypatch.setattr(orig_super, "postprocess_state", lambda self, *a, **kw: "ok", raising=False)
    assert ms.postprocess_state(batch_live, 1) == "ok"
    assert md0_i._megakdn_deferred_commit is False
    assert b0._megakdn_tracker.pending[1].item() == 1
    assert b0._megakdn_tracker.pending[3].item() == 1


def test_multistep_watermark_numerical_equivalence_with_eager_baseline():
    """Prove 6-step wm=12 WatermarkPendingTracker + fallback flush matches wm=1 eager baseline."""
    torch.manual_seed(42)
    heads, dim, window_lazy, window_eager = 4, 8, 20, 6
    pages_n, recs_n, hist_len = 4, 4, 8
    conv_taps = torch.randn((4, 3 * heads * dim), dtype=torch.bfloat16) * 0.1
    a_log = torch.randn((heads,), dtype=torch.float32) * 0.2
    dt_bias = torch.randn((heads, dim), dtype=torch.float32) * 0.1
    norm_w = torch.ones((dim,), dtype=torch.float32)

    def _unit(x: torch.Tensor) -> torch.Tensor:
        return x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()

    def _sim_verify(qkv, g1, beta, g2, conv_hist, ckpt, starts, pages, conv_acc, rec_rows, pend, corr, dec, nkey, wm):
        out = torch.zeros_like(g2)
        window = corr.size(2)
        max_acc = min(window - 1, 7)
        for row, pg in enumerate(pages.tolist()):
            bos, eos = starts[row : row + 2].tolist()
            rr = int(rec_rows[row])
            if pg <= 0 or bos == eos or not (0 <= rr < corr.size(0)):
                continue
            pl = max(0, min(window, 20, int(pend[rr])))
            st = ckpt[pg].float()
            lazy_pl = 0
            if pl > 0:
                d_o, k_o, u_o = dec[rr, :, :pl].float(), nkey[rr, :, :pl].float(), corr[rr, :, :pl].float()
                for j in range(pl):
                    st = st * d_o[:, j, None, :] + u_o[:, j, :, None] * k_o[:, j, None, :]
                if pl >= wm:
                    ckpt[pg].copy_(st)
                    st = ckpt[pg].float()
                else:
                    lazy_pl = pl
            use_pl = pl > 0 and pl >= wm and wm == 1 and window <= 8
            sel = max(0, min(max_acc, (pl - 1) if use_pl else (int(conv_acc[row]) - 1)))
            wqkv = torch.cat((conv_hist[pg, sel : sel + 3], qkv[bos:eos]))
            conv_hist[pg, : eos - bos + 2].copy_(wqkv[1:])
            for step, tok in enumerate(range(bos, eos)):
                conv_out = torch.nn.functional.silu((wqkv[step : step + 4].float() * conv_taps.float()).sum(0))
                qr, kr, vr = conv_out.reshape(3, heads, dim).unbind()
                q_u, k_u = _unit(qr) * (dim**-0.5), _unit(kr)
                d_t = (-5.0 * torch.sigmoid(a_log.exp()[:, None] * (g1[0, tok].float() + dt_bias))).exp()
                decayed = st * d_t[:, None, :]
                upd = beta[0, tok].float().sigmoid()[:, None] * (vr - (decayed * k_u[:, None, :]).sum(-1))
                st = decayed + upd[:, :, None] * k_u[:, None, :]
                core = (st * q_u[:, None, :]).sum(-1)
                normed = core * (core.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
                out[tok].copy_(normed * norm_w * g2[tok].float().sigmoid())
                slot = lazy_pl + step
                corr[rr, :, slot].copy_(upd)
                dec[rr, :, slot].copy_(d_t)
                nkey[rr, :, slot].copy_(k_u)
        return out

    init_ckpt = torch.randn((pages_n, heads, dim, dim), dtype=torch.float32) * 0.2
    init_conv = torch.randn((pages_n, hist_len, 3 * heads * dim), dtype=torch.bfloat16) * 0.2

    # Eager baseline (wm=1, W_buf=6) vs Lazy tracker (wm=12, W_buf=20)
    ckpt_e, conv_e = init_ckpt.clone(), init_conv.clone()
    corr_e = torch.zeros((recs_n, heads, window_eager, dim), dtype=torch.float32)
    dec_e = torch.zeros_like(corr_e)
    nkey_e = torch.zeros_like(corr_e)
    pend_e = torch.zeros((recs_n,), dtype=torch.int32)

    ckpt_l, conv_l = init_ckpt.clone(), init_conv.clone()
    corr_l = torch.zeros((recs_n, heads, window_lazy, dim), dtype=torch.float32)
    dec_l = torch.zeros_like(corr_l)
    nkey_l = torch.zeros_like(corr_l)
    tracker = WatermarkPendingTracker(max_records=recs_n, device="cpu", commit_watermark=12)

    rec_ids = torch.tensor([2, 0], dtype=torch.int32)
    pages = torch.tensor([1, 3], dtype=torch.int32)
    starts = torch.tensor([0, 6, 12], dtype=torch.int32)
    step_accepts = [
        [5, 4],  # pend -> [5, 4]
        [6, 5],  # pend -> [11, 9]
        [5, 3],  # pend -> [16 (>=12!), 12 (>=12!)]
        [4, 6],  # both Pre-Folded in step 3, pend -> [4, 6]
        [5, 2],  # pend -> [9, 8] -> fallback flush after step 4!
        [3, 4],  # step after flush!
    ]
    fake_lazy_layer = SimpleNamespace(
        kv_cache=(conv_l, ckpt_l),
        _conv_state_dim_first=False,
        recoverssm_records=SimpleNamespace(correction=corr_l, decay_cache=dec_l, normalized_key_cache=nkey_l),
    )

    for step_idx, acc_list in enumerate(step_accepts):
        qkv = torch.randn((12, 3 * heads * dim), dtype=torch.bfloat16) * 0.2
        g1 = torch.randn((1, 12, heads, dim), dtype=torch.bfloat16) * 0.2
        beta = torch.randn((1, 12, heads), dtype=torch.bfloat16) * 0.2
        g2 = torch.randn((12, heads, dim), dtype=torch.bfloat16) * 0.2

        out_e = _sim_verify(
            qkv, g1, beta, g2, conv_e, ckpt_e, starts, pages,
            torch.ones((2,), dtype=torch.int32), rec_ids, pend_e, corr_e, dec_e, nkey_e, wm=1,
        )
        staged_recs, staged_acc = tracker.prepare_step(rec_ids, pages, padded_batch_size=2)
        out_l = _sim_verify(
            qkv, g1, beta, g2, conv_l, ckpt_l, starts, pages,
            staged_acc, staged_recs, tracker.pending, corr_l, dec_l, nkey_l, wm=12,
        )
        assert torch.allclose(out_l, out_e, atol=1e-4, rtol=1e-4), f"step {step_idx} output mismatch"

        acc_t = torch.tensor(acc_list, dtype=torch.int32)
        pend_e[2], pend_e[0] = acc_list[0], acc_list[1]
        tracker.advance(staged_recs, acc_t, pages, query_start_loc=starts, max_step_window=6)

        if step_idx == 4:
            # Simulate a mid-serving fallback flush on BOTH eager (flush remaining 1-step) and lazy!
            flush_lazy_records(
                ckpt_e, corr_e, dec_e, nkey_e, pages, rec_ids, pend_e,
                conv_state=conv_e, last_accepted=pend_e.clone(), channel_first=False,
            )
            tracker.flush_active((fake_lazy_layer,), live_slots={0, 2})
            assert torch.allclose(ckpt_l, ckpt_e, atol=1e-5, rtol=1e-5)
            assert torch.equal(conv_l[1, :3], conv_e[1, :3])
            assert torch.equal(conv_l[3, :3], conv_e[3, :3])

    # Final flush and exact checkpoint + conv history parity!
    flush_lazy_records(
        ckpt_e, corr_e, dec_e, nkey_e, pages, rec_ids, pend_e,
        conv_state=conv_e, last_accepted=pend_e.clone(), channel_first=False,
    )
    tracker.flush_active((fake_lazy_layer,), live_slots={0, 2})
    assert torch.allclose(ckpt_l, ckpt_e, atol=1e-5, rtol=1e-5)
    assert torch.equal(conv_l[1, :3], conv_e[1, :3])
    assert torch.equal(conv_l[3, :3], conv_e[3, :3])


def test_triton_recoverssm_accepts_expanded_record_window_and_record_rows(monkeypatch):
    from vllm_ascend.ops.triton.kda import recoverssm as triton_rec

    q = torch.empty((1, 0, 4, 128), dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    raw_g = torch.empty_like(q)
    raw_beta = torch.empty((1, 0, 4), dtype=torch.bfloat16)
    a_log = torch.zeros((4,), dtype=torch.float32)
    dt_bias = torch.zeros((4, 128), dtype=torch.float32)
    ckpt = torch.zeros((4, 4, 128, 128), dtype=torch.float32)
    corr = torch.zeros((4, 4, 20, 128), dtype=torch.float32)
    kg = torch.zeros((4, 4, 20, 256), dtype=torch.bfloat16)
    dec = torch.zeros((4, 4, 20, 128), dtype=torch.float32)
    nkey = torch.zeros((4, 4, 20, 128), dtype=torch.float32)
    starts = torch.zeros((3,), dtype=torch.int32)
    pages = torch.tensor([1, 2], dtype=torch.int32)

    out = triton_rec.kda_recoverssm_verify(
        q, k, v, raw_g, raw_beta, a_log, dt_bias, -5.0, ckpt, corr, kg, starts, pages, 6,
        decay_cache=dec, normalized_key_cache=nkey,
    )
    assert out.shape == v.shape

    # Verify non-zero token launch skips chunked_workspace when record_window > spec_query_len and passes RECORD_WINDOW=20!
    monkeypatch.setattr(triton_rec, "triton", SimpleNamespace(next_power_of_2=lambda x: 1 << (x - 1).bit_length(), cdiv=lambda x, y: (x + y - 1) // y))
    monkeypatch.setattr(triton_rec, "tl", SimpleNamespace(bfloat16=object(), float32=object()))
    monkeypatch.setattr(triton_rec, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(triton_rec, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(triton_rec, "is_950", lambda: True)
    monkeypatch.setattr(triton_rec, "get_ub_size_bytes", lambda: 192 * 1024)
    monkeypatch.setattr(triton_rec, "get_vectorcore_num", lambda: 8)

    verify_calls = []

    class _RecKernel:
        def __getitem__(self, grid):
            return lambda *a, **kw: verify_calls.append((grid, a, kw))

    monkeypatch.setattr(triton_rec, "_kda_recoverssm_verify_kernel", _RecKernel())
    chunked_ws = SimpleNamespace(supports=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("chunked must be skipped")))
    q2 = torch.zeros((1, 4, 4, 128), dtype=torch.bfloat16)
    triton_rec.kda_recoverssm_verify(
        q2, q2, q2, q2, torch.zeros((1, 4, 4), dtype=torch.bfloat16), a_log, dt_bias, -5.0,
        ckpt, corr, kg, torch.tensor([0, 2, 4], dtype=torch.int32), pages, 6,
        decay_cache=dec, normalized_key_cache=nkey, chunked_workspace=chunked_ws,
    )
    assert len(verify_calls) == 1 and verify_calls[0][2]["RECORD_WINDOW"] == 20

    # KDARecoverSSMCommitContext accepts record_window=20 and forwards set_step_record_rows to _commit_kda_state_kernel!
    fake_layer = SimpleNamespace(
        kv_cache=(torch.zeros((4, 3 * 4 * 128, 8), dtype=torch.bfloat16), ckpt),
        recoverssm_records=SimpleNamespace(correction=corr, key_gate=kg, decay_cache=dec, normalized_key_cache=nkey),
    )
    ctx = triton_rec.KDARecoverSSMCommitContext.create([fake_layer], spec_query_len=6, max_num_reqs=4)
    assert ctx.record_window == 20
    commit_calls = []

    class _RecCommit:
        def __getitem__(self, grid):
            return lambda *a, **kw: commit_calls.append((grid, a, kw))

    monkeypatch.setattr(triton_rec, "prepare_commit_plan", lambda *a, **kw: None)
    monkeypatch.setattr(triton_rec, "compact_conv_state", lambda *a, **kw: None)
    monkeypatch.setattr(triton_rec, "_commit_kda_state_kernel", _RecCommit())
    rec_rows = torch.tensor([3, 1], dtype=torch.int32)
    ctx.set_step_record_rows(rec_rows)
    ctx.commit(torch.tensor([2, 3], dtype=torch.int32), pages, torch.tensor([0, 2, 4], dtype=torch.int32))
    assert len(commit_calls) == 1
    assert commit_calls[0][2]["RECORD_WINDOW"] == 20
    assert commit_calls[0][2]["HAS_RECORD_ROWS"] is True
    assert commit_calls[0][2]["record_rows_ptr"].tolist() == [3, 1]
    assert commit_calls[0][2]["max_record_rows"] == 4

    # Undersized record_window=5 < spec_query_len=6 must be rejected.
    import pytest

    with pytest.raises(ValueError, match="record window"):
        triton_rec.kda_recoverssm_verify(
            q, k, v, raw_g, raw_beta, a_log, dt_bias, -5.0, ckpt,
            corr[:, :, :5, :].contiguous(), kg[:, :, :5, :].contiguous(),
            starts, pages, 6,
            decay_cache=dec[:, :, :5, :].contiguous(), normalized_key_cache=nkey[:, :, :5, :].contiguous(),
        )
    bad_layer = SimpleNamespace(
        kv_cache=fake_layer.kv_cache,
        recoverssm_records=SimpleNamespace(
            correction=corr[:, :, :5, :].contiguous(),
            key_gate=kg[:, :, :5, :].contiguous(),
            decay_cache=dec[:, :, :5, :].contiguous(),
            normalized_key_cache=nkey[:, :, :5, :].contiguous(),
        ),
    )
    with pytest.raises(ValueError, match="record window"):
        triton_rec.KDARecoverSSMCommitContext.create([bad_layer], spec_query_len=6, max_num_reqs=4)


def test_megakdn_bf16_checkpoint_warmup_and_can_run(monkeypatch):
    """Verify BF16 checkpoint support in initialize_prepared/can_run and legacy op fallback."""
    warmups = []

    class FakeCommCtx:
        def __init__(self, rank, world_size, device_id):
            self.rank, self.world_size, self.device_id = rank, world_size, device_id

        def free(self):
            pass

    class FakeRunner:
        def warmup(self, comm_ctx, *, channel_first=False, checkpoint_dtype=torch.float32):
            warmups.append((bool(channel_first), checkpoint_dtype))

    def fake_op(*args, comm_ctx, lower_bound, norm_eps, out=None, commit_watermark=None):
        res = torch.zeros_like(args[0])
        if out is not None:
            out.copy_(res)
            return out
        return res

    fake_op.supports_commit_watermark = True
    fake_op.supported_checkpoint_dtypes = (torch.float32, torch.bfloat16)
    fake_op.comm_context_cls = FakeCommCtx
    fake_op.pack_mxfp8_weight_nz = lambda w, s: (w, s.reshape(w.shape[0], -1, 2).permute(1, 0, 2).contiguous())
    fake_op.prepare_in_proj_weights = lambda w, s: (w, torch.zeros((112, 4880, 2), dtype=s.dtype))
    fake_op.prepare_o_proj_weights = lambda w, s: (w, s.reshape(7168, 192, 2).permute(1, 0, 2).contiguous())
    fake_op.get_runner = lambda: FakeRunner()

    fake_flashinfer = types.ModuleType("flashinfer")
    fake_glm = types.ModuleType("flashinfer.glm")
    fake_glm.megakdn = fake_op
    fake_flashinfer.glm = fake_glm
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.glm", fake_glm)
    monkeypatch.setattr(mega_mod, "_SHARED_COMM_CTX", {})

    shared_group = SimpleNamespace(rank_in_group=0, barrier=lambda: None, broadcast_object=lambda obj, src=0: obj)
    layer_bf16 = _make_fake_layer(dim_first=False, record_window=20, group=shared_group)
    conv_s, rec_s = layer_bf16.kv_cache
    layer_bf16.kv_cache = (conv_s, rec_s.to(torch.bfloat16))
    layer_bf16.get_state_dtype = lambda: (torch.bfloat16, torch.bfloat16)
    fake_model = SimpleNamespace(modules=lambda: [layer_bf16])

    ctx = initialize_prepared(fake_model)
    assert ctx is not None
    assert warmups == [(False, torch.bfloat16)]
    binding = layer_bf16._megakdn
    assert binding is not None

    hidden = torch.randn((12, 7168), dtype=torch.bfloat16)
    meta_deferred = _make_metadata(deferred=True)
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "capturing", True)
    assert binding.can_run(layer_bf16, hidden, meta_deferred) is True

    # Legacy op without supported_checkpoint_dtypes must safely reject BF16 checkpoint.
    delattr(fake_op, "supported_checkpoint_dtypes")
    legacy_binding = MegaKdnBinding.prepare(layer_bf16, comm_ctx=ctx, warmup=False)
    assert legacy_binding is not None
    assert legacy_binding.can_run(layer_bf16, hidden, meta_deferred) is False


def test_one_shot_per_slot_staggered_watermark_and_restagger_on_reset_or_flush(monkeypatch):
    """Verify 8-phase one-shot stagger breaks B=8 lockstep flush waves, upgrades to wm=15, and re-staggers on reset/flush."""
    from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder

    tracker = WatermarkPendingTracker(max_records=8, device="cpu", commit_watermark=15, per_slot_watermark=True)
    assert tracker.per_slot_watermark is True
    assert tuple(tracker.commit_watermark.shape) == (8,)
    wm_ptr = tracker.commit_watermark.data_ptr()
    init_wm = tracker.commit_watermark.tolist()
    # 8-phase stagger for wm=15: [15, 2, 4, 6, 8, 9, 11, 13]
    assert init_wm == [15, 2, 4, 6, 8, 9, 11, 13]

    recs = torch.arange(8, dtype=torch.int32)
    pages = torch.arange(1, 9, dtype=torch.int32)
    acc4 = torch.full((8,), 4, dtype=torch.int32)

    # Simulate 6 decode steps starting from synchronized post-prefill pending=[0]*8 with constant accepted=4:
    # Step 0: pending=[0]*8 -> 0/8 flushes; advance -> [4]*8
    # Step 1..4: at most 2/8 slots flush per step (NEVER 8/8 lockstep!) and every flushed slot upgrades to 15!
    flushes_per_step = []
    for _ in range(6):
        staged_recs, _ = tracker.prepare_step(recs, pages, padded_batch_size=8)
        cur_p = tracker.pending.tolist()
        cur_w = tracker.commit_watermark.tolist()
        n_flush = sum(1 for bi in range(8) if cur_p[bi] >= cur_w[bi])
        flushes_per_step.append(n_flush)
        tracker.advance(staged_recs, acc4, pages)

    assert max(flushes_per_step) <= 2
    assert tracker.commit_watermark.tolist() == [15] * 8
    assert tracker.commit_watermark.data_ptr() == wm_ptr

    # reset_slots restores initial stagger ONLY for the reset slots while keeping address fixed.
    tracker.reset_slots([1, 5])
    assert tracker.commit_watermark.data_ptr() == wm_ptr
    assert tracker.commit_watermark.tolist() == [15, 2, 15, 15, 15, 9, 15, 15]

    # page_changed in prepare_step also restores initial stagger for a slot bound to a new page.
    tracker.advance(recs, acc4, pages)  # upgrades slot 1 (4>=2) back to 15 after next advance
    tracker.advance(recs, acc4, pages)
    assert tracker.commit_watermark[1].item() == 15
    new_pages = pages.clone()
    new_pages[2] = 99
    tracker.prepare_step(recs, new_pages, padded_batch_size=8)
    assert tracker.commit_watermark[2].item() == 4
    assert tracker.pending[2].item() == 0

    # flush_active restores full 8-phase stagger across slots so post-fallback decode never re-locks!
    fake_layer = _make_fake_layer(record_window=20)
    tracker.flush_active((fake_layer,), live_slots=set(range(8)))
    assert tracker.commit_watermark.tolist() == [15, 2, 4, 6, 8, 9, 11, 13]
    assert tracker.commit_watermark.data_ptr() == wm_ptr

    # Verify Glm5NextRecoverSSMMetadataBuilder auto-enables per_slot_watermark when op supports it.
    op_with_per_slot = SimpleNamespace(supports_commit_watermark=True, supports_per_slot_watermark=True)
    b = MegaKdnBinding(
        op=op_with_per_slot,
        comm_ctx=object(),
        w_in_nz=torch.empty((1,), dtype=torch.uint8),
        s_in=torch.empty((1,), dtype=torch.uint8),
        w_fb=torch.empty((1,), dtype=torch.bfloat16),
        w_gb=torch.empty((1,), dtype=torch.bfloat16),
        w_o_nz=torch.empty((1,), dtype=torch.uint8),
        s_o=torch.empty((1,), dtype=torch.uint8),
        a_log=torch.empty((1,), dtype=torch.float32),
        dt_bias=torch.empty((1,), dtype=torch.float32),
        norm_weight=torch.empty((1,), dtype=torch.float32),
        norm_eps=1e-6,
        channel_first=False,
        effective_commit_watermark=15,
    )
    assert b.supports_per_slot_watermark is True
    fake_layer._megakdn = b
    builder = Glm5NextRecoverSSMMetadataBuilder.__new__(Glm5NextRecoverSSMMetadataBuilder)
    builder.layer_names = ["kda_0"]
    builder.use_full_cuda_graph = True
    builder.num_spec = 5
    builder._capturing = True
    builder.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={"kda_0": fake_layer}))
    builder._megakdn_tracker = WatermarkPendingTracker(max_records=8, device="cpu", commit_watermark=15)
    assert builder._megakdn_tracker.per_slot_watermark is False
    cap_md = builder._attach_megakdn_metadata(_make_metadata(num_spec_decodes=2))
    assert builder._megakdn_tracker.per_slot_watermark is True
    assert tuple(cap_md.commit_watermark.shape) == (8,)

    # Legacy op without supports_per_slot_watermark rejects multi-element commit_watermark in can_run.
    b_legacy = MegaKdnBinding(
        op=SimpleNamespace(supports_commit_watermark=True),
        comm_ctx=object(),
        w_in_nz=torch.empty((1,), dtype=torch.uint8),
        s_in=torch.empty((1,), dtype=torch.uint8),
        w_fb=torch.empty((1,), dtype=torch.bfloat16),
        w_gb=torch.empty((1,), dtype=torch.bfloat16),
        w_o_nz=torch.empty((1,), dtype=torch.uint8),
        s_o=torch.empty((1,), dtype=torch.uint8),
        a_log=torch.empty((1,), dtype=torch.float32),
        dt_bias=torch.empty((1,), dtype=torch.float32),
        norm_weight=torch.empty((1,), dtype=torch.float32),
        norm_eps=1e-6,
        channel_first=False,
        effective_commit_watermark=15,
    )
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "capturing", True)
    hidden = torch.randn((12, 7168), dtype=torch.bfloat16)
    multi_wm_md = _make_kda_verify_metadata(commit_watermark=torch.tensor([15, 4, 8, 12], dtype=torch.int32))
    assert b.can_run(fake_layer, hidden, multi_wm_md) is True
    assert b_legacy.can_run(fake_layer, hidden, multi_wm_md) is False


def test_wm1_in_kernel_deferred_commit_without_external_triton_commit():
    """Verify wm=1 uses megakdn in-kernel Pre-Fold self-fold instead of external Triton commit."""
    import numpy as np
    from vllm.config.compilation import CUDAGraphMode
    from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    layer = _make_fake_layer(dim_first=False, record_window=6, commit_watermark=1)
    layer.kv_cache[1].fill_(0.5)
    layer.recoverssm_records.decay_cache.fill_(0.9)
    layer.recoverssm_records.normalized_key_cache.fill_(0.125)
    layer.recoverssm_records.correction.fill_(0.25)

    b = MegaKdnBinding(
        op=SimpleNamespace(supports_commit_watermark=True, supports_per_slot_watermark=True),
        comm_ctx=object(),
        w_in_nz=torch.empty((1,), dtype=torch.uint8),
        s_in=torch.empty((1,), dtype=torch.uint8),
        w_fb=torch.empty((1,), dtype=torch.bfloat16),
        w_gb=torch.empty((1,), dtype=torch.bfloat16),
        w_o_nz=torch.empty((1,), dtype=torch.uint8),
        s_o=torch.empty((1,), dtype=torch.uint8),
        a_log=torch.empty((1,), dtype=torch.float32),
        dt_bias=torch.empty((1,), dtype=torch.float32),
        norm_weight=torch.empty((1,), dtype=torch.float32),
        norm_eps=1e-6,
        channel_first=False,
        effective_commit_watermark=1,
    )
    b._captured_shapes.add((2, 12))
    layer._megakdn = b

    builder = Glm5NextRecoverSSMMetadataBuilder.__new__(Glm5NextRecoverSSMMetadataBuilder)
    builder.layer_names = ["kda_0"]
    builder.use_full_cuda_graph = True
    builder.num_spec = 5
    builder._capturing = False
    builder.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={"kda_0": layer}))
    builder._megakdn_tracker = WatermarkPendingTracker(max_records=4, device="cpu", commit_watermark=1)

    triton_commits = []
    conv_meta = SimpleNamespace(num_accepted_tokens=torch.ones((2,), dtype=torch.int32))
    md = builder._attach_megakdn_metadata(
        SimpleNamespace(
            num_spec_decodes=2,
            num_prefills=0,
            num_decodes=0,
            spec_state_indices_tensor=torch.tensor([[1], [2]], dtype=torch.int32),
            spec_query_start_loc=torch.tensor([0, 6, 12], dtype=torch.int32),
            num_accepted_tokens=conv_meta.num_accepted_tokens,
            spec_decode_metadata=SimpleNamespace(spec_causal_conv1d=conv_meta),
            recoverssm_commit=SimpleNamespace(align=None, request_indices=None),
            recoverssm_context=None,
            commit_recoverssm_state=lambda acc: triton_commits.append(acc.tolist()),
        )
    )
    assert builder._megakdn_tracker.per_slot_watermark is False  # wm=1 < 4 keeps scalar [1]

    ms = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    ms.vllm_config = SimpleNamespace(max_concurrent_batches=1)
    ms._megakdn_trackers = []
    ms._megakdn_reset_slots = []
    ms._active_megakdn_deferred = []
    ms._active_megakdn_boundary_ctxs = []
    ms._megakdn_req_id_to_index = {"r0": 0, "r1": 2}
    ms._pending_bulk_copy = None
    ms.attn_metadata = {"kda_0": md}

    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=12,
        num_tokens_after_padding=12,
        idx_mapping=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens_np=np.array([32, 64], dtype=np.int32),
    )
    ms._prepare_megakdn_watermark(batch, CUDAGraphMode.FULL, None, for_capture=False)
    assert md._megakdn_deferred_commit is True
    md.commit_recoverssm_state(torch.tensor([4, 5], dtype=torch.int32))
    assert triton_commits == []  # external Triton commit skipped!
    assert builder._megakdn_tracker.pending.tolist() == [4, 0, 5, 0]

    # Next step: since prev=[4, 5] >= wm=1, in-kernel Pre-Fold flushes both and advance resets to new [3, 2]!
    ms._prepare_megakdn_watermark(batch, CUDAGraphMode.FULL, None, for_capture=False)
    assert md.num_accepted_tokens.tolist() == [4, 5]
    md.commit_recoverssm_state(torch.tensor([3, 2], dtype=torch.int32))
    assert triton_commits == []
    assert builder._megakdn_tracker.pending.tolist() == [3, 0, 2, 0]

    # Fallback flush folds remaining 1-step pending records cleanly!
    flushed = b.maybe_flush_before_fallback(layer, md)
    assert flushed == 2
    assert builder._megakdn_tracker.pending.tolist() == [0, 0, 0, 0]


def test_pd_heterogeneous_prefill_align_decode_none_mamba_transfer():
    """Verify Decode mamba_cache_mode='none' accepts 1-block normalized Mamba metadata from Prefill 'align'."""
    from pathlib import Path

    root = Path(mega_mod.__file__).resolve().parents[2] / "distributed" / "kv_transfer" / "kv_p2p"
    for fname in ("mooncake_connector.py", "mooncake_d2rh_connector.py"):
        src = (root / fname).read_text(encoding="utf-8")
        assert "elif len(remote_group_block_ids) == 1:" in src
    lw_src = (root / "mooncake_layerwise_connector.py").read_text(encoding="utf-8")
    assert "0 if len(remote_block_ids) == 1 else" in lw_src


def test_bf16_generalized_mtp8_mtp16_and_b80_limits(monkeypatch):
    """BF16 checkpoint supports MTP1..16 (qlen<=17), B<=80 (C<=1360), and W_buf<=32 without degrading FP32."""
    from vllm_ascend.models.glm5next.megakdn import compute_watermark_record_window

    # FP32 limits remain strictly untouched
    assert clamp_watermark(7, 15, checkpoint_dtype=torch.float32) == 13
    assert compute_watermark_record_window(5, 15, checkpoint_dtype=torch.float32) == 20

    # BF16 supports wm=15 without clamping even at MTP8 (qlen=9 -> 4-aligned W_buf=24)
    # and MTP16 (qlen=17 -> 4-aligned W_buf=32 <= 32)
    assert clamp_watermark(8, 15, checkpoint_dtype=torch.bfloat16) == 15
    assert clamp_watermark(16, 15, checkpoint_dtype=torch.bfloat16) == 15
    assert clamp_watermark(16, 16, checkpoint_dtype=torch.bfloat16) == 16
    assert compute_watermark_record_window(8, 15, checkpoint_dtype=torch.bfloat16) == 24
    assert compute_watermark_record_window(16, 15, checkpoint_dtype=torch.bfloat16) == 32

    # Binding can_run accepts B=80, MTP16 (C=1360, qlen=17, conv_hist=20, W_buf=32) for BF16 checkpoint
    fake_op = SimpleNamespace(
        supports_commit_watermark=True,
        supports_per_slot_watermark=True,
        supported_checkpoint_dtypes=(torch.float32, torch.bfloat16),
    )
    layer_bf16 = _make_fake_layer(
        checkpoint_dtype=torch.bfloat16,
        record_window=32,
        num_spec=16,
        commit_watermark=15,
    )
    layer_bf16.kv_cache = (
        torch.zeros((84, 20, 36864), dtype=torch.bfloat16),
        torch.zeros((84, 96, 128, 128), dtype=torch.bfloat16),
    )
    binding = MegaKdnBinding(
        op=fake_op,
        comm_ctx=SimpleNamespace(max_capacity=1360),
        w_in_nz=torch.zeros((1,), dtype=torch.uint8),
        s_in=torch.zeros((1,), dtype=torch.uint8),
        w_fb=torch.zeros((12288, 128), dtype=torch.bfloat16),
        w_gb=torch.zeros((12288, 128), dtype=torch.bfloat16),
        w_o_nz=torch.zeros((1,), dtype=torch.uint8),
        s_o=torch.zeros((1,), dtype=torch.uint8),
        a_log=torch.zeros((96,), dtype=torch.float32),
        dt_bias=torch.zeros((12288,), dtype=torch.float32),
        norm_weight=torch.ones((128,), dtype=torch.float32),
        norm_eps=1e-6,
        channel_first=False,
        effective_commit_watermark=15,
    )
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "capturing", True, raising=False)
    monkeypatch.setattr(mega_mod._EXTRA_CTX, "max_tokens_across_dp", 1360, raising=False)
    md_b80_mtp16 = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=80,
        non_spec_token_indx=None,
        spec_query_start_loc=torch.arange(0, 81 * 17, 17, dtype=torch.int32),
        spec_state_indices_tensor=torch.arange(1, 81, dtype=torch.int32).unsqueeze(1),
        spec_decode_metadata=None,
        num_accepted_tokens=torch.full((80,), 17, dtype=torch.int32),
        record_rows=torch.arange(0, 80, dtype=torch.int32),
        pending=torch.zeros((80,), dtype=torch.int32),
    )
    layer_bf16.recoverssm_records = SimpleNamespace(
        correction=torch.zeros((80, 96, 32, 128), dtype=torch.float32),
        key_gate=torch.zeros((80, 96, 32, 256), dtype=torch.bfloat16),
        decay_cache=torch.zeros((80, 96, 32, 128), dtype=torch.float32),
        normalized_key_cache=torch.zeros((80, 96, 32, 128), dtype=torch.float32),
    )
    hidden_1360 = torch.zeros((1360, 7168), dtype=torch.bfloat16)
    assert binding.can_run(layer_bf16, hidden_1360, md_b80_mtp16) is True


def test_initialize_and_shutdown_standard_cann_shmem_fallback(monkeypatch):
    """When glm_kda_shmem is absent, initialize_prepared bootstraps standard cann-shmem UDMA safely."""
    mega_mod._SHARED_COMM_CTX.clear()
    mega_mod._OWNED_STANDARD_SHMEM = False

    events: list[tuple] = []
    state = {"status": "NOT_INIT"}

    class _FakeInitStatus:
        NOT_INITIALIZED = "NOT_INIT"
        INITIALIZED = "INIT"
        SHM_CREATED = "SHM"

    class _FakeAttr:
        def __init__(self):
            self.runtime_config = SimpleNamespace(udma_shared_jetty=None)
            self.option_attr = SimpleNamespace(data_op_engine_type=None)

    fake_std_shmem = types.ModuleType("shmem")
    fake_std_shmem.InitStatus = _FakeInitStatus
    fake_std_shmem.InitAttr = _FakeAttr
    fake_std_shmem.UniqueId = SimpleNamespace(from_bytes=lambda b: ("UID", bytes(b)))
    fake_std_shmem.OpEngineType = SimpleNamespace(UDMA="UDMA")
    fake_std_shmem.ConfigState = SimpleNamespace(DISABLED="DISABLED")
    fake_std_shmem.InitMode = SimpleNamespace(UNIQUEID="UNIQUEID")
    fake_std_shmem.aclshmemx_init_status = lambda: state["status"]
    fake_std_shmem.set_conf_store_tls = lambda en, p: events.append(("tls", en, p)) or 0
    fake_std_shmem.aclshmem_get_unique_id = lambda: b"uid-rank0"

    def _set_args(rank, world, heap, uobj, attr):
        events.append(("args", rank, world, heap, uobj))
        return 0

    def _set_qp(eng, num):
        events.append(("qp", eng, num))
        return 0

    def _init_attr(mode, attr):
        events.append(("init", mode, attr.runtime_config.udma_shared_jetty, attr.option_attr.data_op_engine_type))
        state["status"] = "INIT"
        return 0

    def _finalize():
        events.append(("finalize",))
        state["status"] = "NOT_INIT"

    fake_std_shmem.aclshmemx_set_attr_uniqueid_args = _set_args
    fake_std_shmem.aclshmemx_set_qp_num = _set_qp
    fake_std_shmem.aclshmemx_init_attr = _init_attr
    fake_std_shmem.aclshmem_finalize = _finalize

    class _FakeCommCtx:
        def __init__(self, rank, world_size, device_id):
            assert state["status"] == "INIT"
            self.rank = rank
            self.world_size = world_size
            self.device_id = device_id
            self.max_capacity = 1360

        def free(self):
            events.append(("ctx_free",))

    fake_op = SimpleNamespace(
        comm_context_cls=_FakeCommCtx,
        prepare_in_proj_weights=lambda w, s: (w, s),
        prepare_o_proj_weights=lambda w, s: (w, s),
        pack_mxfp8_weight_nz=lambda w, s: (w, s),
        supports_commit_watermark=True,
        supports_per_slot_watermark=True,
        supported_checkpoint_dtypes=(torch.float32, torch.bfloat16),
        get_runner=lambda: SimpleNamespace(warmup=lambda *a, **kw: events.append(("warmup", kw))),
    )
    fi_pkg = types.ModuleType("flashinfer")
    fi_glm = types.ModuleType("flashinfer.glm")
    fi_glm.megakdn = fake_op
    fi_pkg.glm = fi_glm

    monkeypatch.setitem(sys.modules, "glm_kda_shmem", None)
    monkeypatch.setitem(sys.modules, "shmem", fake_std_shmem)
    monkeypatch.setitem(sys.modules, "flashinfer", fi_pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.glm", fi_glm)

    group = SimpleNamespace(rank_in_group=0, barrier=lambda: None, broadcast_object=lambda obj, src=0: obj)
    layer = _make_fake_layer(checkpoint_dtype=torch.bfloat16, record_window=32, group=group)

    class _FakeModel(torch.nn.Module):
        def modules(self):
            return [layer]

    ctx = initialize_prepared(_FakeModel())
    assert ctx is not None
    assert ("qp", "UDMA", 1) in events
    assert ("init", "UNIQUEID", "DISABLED", "UDMA") in events
    assert mega_mod._OWNED_STANDARD_SHMEM is True

    shutdown_prepared(ctx)
    assert events[-2:] == [("ctx_free",), ("finalize",)]
    assert mega_mod._OWNED_STANDARD_SHMEM is False

    # Pre-initialized standard shmem must NOT be re-initialized or finalized by megakdn
    events.clear()
    state["status"] = "INIT"
    ctx2 = initialize_prepared(_FakeModel())
    assert ctx2 is not None
    assert not any(e[0] == "init" for e in events)
    assert mega_mod._OWNED_STANDARD_SHMEM is False
    shutdown_prepared(ctx2)
    assert not any(e[0] == "finalize" for e in events)
