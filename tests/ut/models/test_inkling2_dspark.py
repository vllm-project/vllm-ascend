# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

pytest.importorskip("vllm.models.inkling2.configs", reason="Inkling 2 is unavailable on this vLLM release")

dspark_ops = import_module("vllm_ascend.models.inkling2.dspark_ops")
dspark = import_module("vllm_ascend.models.inkling2.dspark")
loop_mod = import_module("vllm_ascend.models.inkling2.loop")
model_mod = import_module("vllm_ascend.models.inkling2.model")


def test_loop_model_aux_hidden_state_capture_pre_visit_order_and_padding():
    """Capture pre-visit AttnRes partial blocks and final-norm output in caller order across requests and padding."""
    from vllm.model_executor.models.interfaces import SupportsEagle3

    assert issubclass(model_mod.AscendInkling2ForConditionalGeneration, SupportsEagle3)

    wrapper = object.__new__(loop_mod.AscendInkling2LoopForConditionalGeneration)
    nn.Module.__init__(wrapper)
    inner = object.__new__(loop_mod.AscendInkling2LoopModel)
    nn.Module.__init__(inner)
    wrapper.model = inner
    assert wrapper.get_language_model() is wrapper

    hidden = 8
    inner.cfg = {
        "hidden_size": hidden,
        "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 1024,
        "rms_norm_eps": 1e-6,
    }
    inner.core_layers = range(1, 3)
    # 6 visits: prelude (0,0), core pass 0 (1,0),(2,0), core pass 1 (1,1),(2,1), coda (3,0).
    inner.layer_visits = ((0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0))
    inner.common = {
        "attn_res.output_query": torch.zeros(hidden, dtype=torch.float32),
        "norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
    }
    inner.aux_hidden_state_layers = ()

    call_counter = [0]

    def fake_run_layer(i, blocks, bank, cache, offset, tau):
        call_counter[0] += 1
        marker = torch.full_like(blocks[-1], float(call_counter[0]))
        return [*blocks, marker]

    inner._run_layer = fake_run_layer  # type: ignore[method-assign]

    class _FakeLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = SimpleNamespace(cache_layers=[SimpleNamespace(layer_name="visit0_attn")] * 2)
            self.conv_states = [SimpleNamespace(prefix="visit0_attn")] * 2

    inner.layers = nn.ModuleList([_FakeLayer() for _ in range(4)])
    inner.cache_names = ()

    # Out-of-range visit ID must fail fast.
    with pytest.raises(ValueError, match="out of range"):
        wrapper.set_aux_hidden_state_layers((1, 7))
    with pytest.raises(ValueError, match="out of range"):
        wrapper.set_aux_hidden_state_layers((-1, 1))

    x = torch.ones((5, hidden), dtype=torch.bfloat16)
    md = SimpleNamespace(
        slot_mapping=torch.arange(5, dtype=torch.int32),
        actual_seq_lengths_q=[2, 4],
        num_actual_tokens=4,
        seq_lens_list=[2, 2],
    )
    fake_ctx = SimpleNamespace(attn_metadata={"visit0_attn": md})
    with (
        patch.object(loop_mod, "get_forward_context", return_value=fake_ctx),
        patch.object(loop_mod, "SplitVisitCache", return_value={}),
    ):
        # 1. Without aux layers, forward returns a single tensor matching base behavior.
        out_plain = inner.forward(torch.arange(5), x)
        assert isinstance(out_plain, torch.Tensor)
        assert out_plain.shape == (5, hidden)
        assert torch.count_nonzero(out_plain[4:]) == 0

        # 2. Unsorted + duplicate aux layer IDs (6, 2, 3, 2) preserve exact caller order & count:
        #    visit 2 sees marker 2 (after visit 1, BEFORE visit 2);
        #    visit 3 (core_start, pass 1) restarts to prelude -> sees marker 1;
        #    visit 6 == len(layer_visits) captures final-norm output.
        call_counter[0] = 0
        wrapper.set_aux_hidden_state_layers((6, 2, 3, 2))
        out, aux = inner.forward(torch.arange(5), x)
        assert isinstance(aux, list) and len(aux) == 4
        for tap in aux:
            assert tap.shape == (5, hidden)
            assert torch.count_nonzero(tap[4:]) == 0
        torch.testing.assert_close(aux[0], out)
        assert torch.all(aux[1][:2] == 2.0) and torch.all(aux[3][:2] == 2.0)
        assert torch.all(aux[2][:2] == 1.0)
        assert torch.all(aux[1][2:4] == 8.0) and torch.all(aux[3][2:4] == 8.0)
        assert torch.all(aux[2][2:4] == 7.0)

        # 3. Empty input returns empty tensors with exact caller tap count.
        empty_out, empty_aux = inner.forward(torch.empty(0, dtype=torch.int64), x[:0])
        assert empty_out.shape == (0, hidden)
        assert [t.shape for t in empty_aux] == [(0, hidden)] * 4

    # 4. Profile / dummy run with attn_metadata=None captures full batch cleanly.
    call_counter[0] = 0
    with (
        patch.object(loop_mod, "get_forward_context", return_value=SimpleNamespace(attn_metadata=None)),
        patch.object(loop_mod, "SplitVisitCache", return_value={}),
    ):
        prof_out, prof_aux = inner.forward(torch.arange(3), x[:3])
        assert prof_out.shape == (3, hidden)
        assert [t.shape for t in prof_aux] == [(3, hidden)] * 4
        torch.testing.assert_close(prof_aux[0], prof_out)


@pytest.mark.parametrize("is_local", [True, False])
@pytest.mark.parametrize("layout", ["BSHD", "BNSD"])
@pytest.mark.parametrize("block", [4, 8])
def test_block_decode_attention_anchored_window_and_padding(is_local, layout, block):
    """Every query in a block attends to `[max(0, seq_len - window), seq_len)`; `seq_len=0` outputs zeros."""
    g = torch.Generator().manual_seed(854)
    window, num_heads, num_kv_heads, head_dim, page = 12, 6, 2, 16, 4
    ctx_lens, num_pages = [3, 14, 25], 10
    num_reqs = len(ctx_lens) + 1
    k_bshd = torch.randn(num_reqs * num_pages, page, num_kv_heads, head_dim, generator=g).bfloat16()
    v_bshd = torch.randn(num_reqs * num_pages, page, num_kv_heads, head_dim, generator=g).bfloat16()
    if layout == "BNSD":
        k_view = k_bshd.transpose(1, 2).contiguous().transpose(1, 2)
        v_view = v_bshd.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        k_view, v_view = k_bshd, v_bshd
    bt = torch.arange(num_reqs * num_pages, dtype=torch.int32).view(num_reqs, num_pages)
    seqlens = torch.tensor([n + block for n in ctx_lens] + [0], dtype=torch.int32)
    q = torch.randn(num_reqs * block, num_heads, head_dim, generator=g).bfloat16()
    out = torch.full((q.shape[0], num_heads * head_dim), float("nan"), dtype=torch.bfloat16)

    dspark_ops.block_decode_attention(
        q,
        k_view,
        v_view,
        out,
        block_table=bt,
        cache_seqlens=seqlens,
        block=block,
        window=(window + block) if is_local else 0,
    )
    out3 = out.view(-1, num_heads, head_dim)
    group = num_heads // num_kv_heads
    for i, n in enumerate(ctx_lens):
        start = max(0, n - window) if is_local else 0
        flat = slice(i * num_pages * page + start, i * num_pages * page + n + block)
        keys = k_bshd.flatten(0, 1)[flat].float().repeat_interleave(group, 1)
        vals = v_bshd.flatten(0, 1)[flat].float().repeat_interleave(group, 1)
        rows = slice(i * block, (i + 1) * block)
        scores = torch.einsum("qhd,khd->hqk", q[rows].float(), keys) * head_dim**-0.5
        ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vals)
        torch.testing.assert_close(out3[rows].float(), ref, atol=2e-2, rtol=2e-2)
    assert torch.all(out3[len(ctx_lens) * block :] == 0)


def test_dspark_ops_and_markov_head_fp64_fold_inplace_refresh():
    """Verify all 6 DSpark ops (including RoPE, softcap=None/0, empty shapes) and Markov head fold/step."""
    g = torch.Generator().manual_seed(852)
    width, rank, vocab, cap = 32, 16, 64, 30.0

    # 1. mix_rmsnorm (strided + empty)
    feat_raw = torch.randn(5, 4, width * 2, generator=g).bfloat16()
    feat = feat_raw[..., ::2]
    alpha = torch.randn(4, generator=g).softmax(-1)
    w = (0.5 + torch.rand(width, generator=g)).bfloat16()
    mixed = (feat.float() * alpha[None, :, None]).sum(dim=1)
    ref_mix = (mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-6) * w.float()).bfloat16()
    torch.testing.assert_close(dspark_ops.mix_rmsnorm(feat, alpha, w, 1e-6), ref_mix, atol=0, rtol=1e-2)
    assert dspark_ops.mix_rmsnorm(feat[:0], alpha, w, 1e-6).shape == (0, width)

    # 2. qk_norm_rope_ & rope_
    T, Hq, Hk, D = 6, 4, 2, 16
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    freqs = torch.outer(torch.arange(32, dtype=torch.float32), inv_freq)
    cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    pos = torch.tensor([0, 3, 7, 11, 15, 21], dtype=torch.int64)
    qkv = torch.randn(T, (Hq + 2 * Hk) * D, generator=g).bfloat16()
    qw = (0.5 + torch.rand(D, generator=g)).bfloat16()
    kw = (0.5 + torch.rand(D, generator=g)).bfloat16()
    v_before = qkv[:, (Hq + Hk) * D :].clone()
    q_ref = qkv[:, : Hq * D].view(T, Hq, D).clone()
    k_ref = qkv[:, Hq * D : (Hq + Hk) * D].view(T, Hk, D).clone()
    dspark_ops.qk_norm_rope_(qkv, pos, qw, kw, cos_sin, Hq, Hk, 1e-6)
    # V slice must remain untouched; Q/K must match BF16-rounded RMSNorm + FP32 NeoX RoPE.
    assert torch.equal(qkv[:, (Hq + Hk) * D :], v_before)
    qn = (q_ref.float() * torch.rsqrt(q_ref.float().square().mean(-1, keepdim=True) + 1e-6) * qw.float()).bfloat16()
    kn = (k_ref.float() * torch.rsqrt(k_ref.float().square().mean(-1, keepdim=True) + 1e-6) * kw.float()).bfloat16()
    torch.testing.assert_close(
        qkv[:, : Hq * D].view(T, Hq, D), dspark_ops._apply_neox_rope_torch(qn, pos, cos_sin), atol=0, rtol=1e-2
    )
    torch.testing.assert_close(
        qkv[:, Hq * D : (Hq + Hk) * D].view(T, Hk, D),
        dspark_ops._apply_neox_rope_torch(kn, pos, cos_sin),
        atol=0,
        rtol=1e-2,
    )
    k_ctx = torch.randn(T, Hk, D, generator=g).bfloat16()
    k_ctx_ref = dspark_ops._apply_neox_rope_torch(k_ctx, pos, cos_sin)
    dspark_ops.rope_(k_ctx, pos, cos_sin)
    torch.testing.assert_close(k_ctx, k_ctx_ref, atol=0, rtol=1e-2)

    # 3. silu_and_mul (normal + empty)
    x_sm = torch.randn(4, 2 * width, generator=g).bfloat16()
    g_sm, u_sm = x_sm.float().chunk(2, dim=-1)
    torch.testing.assert_close(
        dspark_ops.silu_and_mul(x_sm), (torch.nn.functional.silu(g_sm) * u_sm).bfloat16(), atol=0, rtol=1e-2
    )
    assert dspark_ops.silu_and_mul(torch.empty(2, 0, dtype=torch.bfloat16)).shape == (2, 0)

    # 4. add_softcap (normal, softcap=None/0, zero-col, shape mismatch)
    base = (torch.randn(3, vocab, generator=g) * 20.0).bfloat16()
    bias = torch.randn(3, vocab, generator=g).bfloat16()
    ref_sc = (torch.tanh((base + bias).float() / cap) * cap).bfloat16()
    torch.testing.assert_close(dspark_ops.add_softcap(base, bias, cap), ref_sc, atol=0, rtol=1e-2)
    assert torch.equal(dspark_ops.add_softcap(base, bias, None), base + bias)
    assert torch.equal(dspark_ops.add_softcap(base, bias, 0.0), base + bias)
    assert dspark_ops.add_softcap(base[:, :0], bias[:, :0], cap).shape == (3, 0)
    with pytest.raises(ValueError, match="shape mismatch"):
        dspark_ops.add_softcap(base, bias[:, :-1], cap)

    # 5. markov_gate (normal + zero-rank)
    raw = (torch.randn(12, 3 * rank, generator=g) * 4.0).float()
    state = torch.randn(12, rank, generator=g).bfloat16()
    ns, lat = dspark_ops.markov_gate(raw, state)
    gr, cr, or_ = raw.bfloat16().chunk(3, dim=-1)
    gv = torch.sigmoid(gr)
    assert torch.equal(ns, gv * state + (1.0 - gv) * torch.tanh(cr))
    assert torch.equal(lat, torch.tanh(or_))
    ns_e, lat_e = dspark_ops.markov_gate(torch.empty(2, 0), torch.empty(2, 0, dtype=torch.bfloat16))
    assert ns_e.shape == (2, 0) and lat_e.shape == (2, 0)

    # 6. MarkovHead FP64 fold + in-place reload pointer stability + context/step
    cfg = SimpleNamespace(hidden_size=width, markov_rank=rank, padded_vocab_size=vocab, rms_norm_eps=1e-6)

    class _FakeRepLinear(nn.Module):
        def __init__(self, in_f, out_f, bias=True):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out_f, in_f, generator=g).bfloat16() * 0.05, requires_grad=False)
            self.bias = (
                nn.Parameter(torch.randn(out_f, generator=g).bfloat16() * 0.05, requires_grad=False) if bias else None
            )

    with patch.object(dspark, "ReplicatedLinear", _FakeRepLinear):
        head = dspark.AscendInkling2MarkovHead(cfg).bfloat16()
    lm_head_fp32 = (torch.randn(vocab, width, generator=g) * 0.05).float()
    head.fold(lm_head_fp32)
    assert head.fold_weight is not None and head.fold_bias is not None
    assert head.fold_weight.dtype == torch.bfloat16 and head.fold_bias.dtype == torch.bfloat16
    expected_w = (lm_head_fp32.double() @ head.hidden_out.weight.double()).bfloat16()
    expected_b = (lm_head_fp32.double() @ head.hidden_out.bias.double()).bfloat16()
    assert torch.equal(head.fold_weight, expected_w)
    assert torch.equal(head.fold_bias, expected_b)

    ptrs = (head.fold_weight.data_ptr(), head.fold_bias.data_ptr())
    lm_head_fp32.copy_(torch.randn(vocab, width, generator=g) * 0.05)
    head.fold(lm_head_fp32)
    assert (head.fold_weight.data_ptr(), head.fold_bias.data_ptr()) == ptrs

    head.rnn_bias = head.rnn_proj.bias.float().clone()
    hidden_in = torch.randn(6, width, generator=g).bfloat16()
    f_rnn = torch.randn(2, width, generator=g).bfloat16()
    ctx = head.context(hidden_in, f_rnn)
    assert ctx.shape == (3, 2, 3 * rank) and ctx.dtype == torch.float32
    st0 = torch.zeros(2, rank, dtype=torch.bfloat16)
    st1, step_bias = head.step(st0, torch.tensor([1, 5]), ctx[0])
    assert st1.shape == (2, rank) and step_bias.shape == (2, vocab) and step_bias.dtype == torch.bfloat16


def test_ascend_inkling2_dspark_model_attach_attention_context_and_load_weights():
    """Verify DSpark model weight loading, target attach, KV write clamping on padded batches, and context KV."""
    from vllm.models.inkling2.configs import Inkling2DSparkConfig

    cfg = Inkling2DSparkConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        local_layer_ids=[0],
        sliding_window_size=16,
        block_size=8,
        markov_rank=8,
        target_layer_ids=[1, 2],
        vocab_size=28,
        padded_vocab_size=32,
        final_logit_softcapping=30.0,
    )

    class _FakeQKV(nn.Module):
        def __init__(self, hidden, head_dim, nq, nkv, **kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros((nq + 2 * nkv) * head_dim, hidden, dtype=torch.bfloat16), False)
            self.q_sz, self.kv_sz = nq * head_dim, nkv * head_dim
            self.weight.weight_loader = self._load  # type: ignore[attr-defined]

        def _load(self, p, w, shard):
            if shard == "q":
                p.data[: self.q_sz].copy_(w)
            elif shard == "k":
                p.data[self.q_sz : self.q_sz + self.kv_sz].copy_(w)
            else:
                p.data[self.q_sz + self.kv_sz :].copy_(w)

    class _FakeMerged(nn.Module):
        def __init__(self, hidden, sizes, **kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(sum(sizes), hidden, dtype=torch.bfloat16), False)
            self.sizes = sizes
            self.weight.weight_loader = self._load  # type: ignore[attr-defined]

        def _load(self, p, w, shard):
            off = sum(self.sizes[:shard])
            p.data[off : off + self.sizes[shard]].copy_(w)

    class _FakeRow(nn.Module):
        def __init__(self, in_f, out_f, **kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(out_f, in_f, dtype=torch.bfloat16), False)

    class _FakeRep(nn.Module):
        def __init__(self, in_f, out_f, bias=True, **kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(out_f, in_f, dtype=torch.bfloat16), False)
            self.bias = nn.Parameter(torch.zeros(out_f, dtype=torch.bfloat16), False) if bias else None

    class _FakeAttn(nn.Module):
        def __init__(self, *args, prefix="", **kwargs):
            super().__init__()
            self.layer_name = prefix
            self.kv_cache: object = ()
            self.impl = SimpleNamespace(use_bnsd_kv_cache=False, do_kv_cache_update=MagicMock())

    vllm_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=cfg),
            num_speculative_tokens=3,
        ),
        model_config=SimpleNamespace(max_model_len=64),
    )

    with (
        patch.object(dspark, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(dspark, "QKVParallelLinear", _FakeQKV),
        patch.object(dspark, "MergedColumnParallelLinear", _FakeMerged),
        patch.object(dspark, "RowParallelLinear", _FakeRow),
        patch.object(dspark, "ReplicatedLinear", _FakeRep),
        patch.object(dspark, "Attention", _FakeAttn),
        patch.object(
            dspark,
            "get_rope",
            return_value=SimpleNamespace(cos_sin_cache=torch.ones(64, 8, dtype=torch.float32)),
        ),
        patch.object(dspark, "tensor_model_parallel_all_reduce", side_effect=lambda t: t),
        patch.object(dspark, "tensor_model_parallel_all_gather", side_effect=lambda t: t),
    ):
        bad_spec = SimpleNamespace(
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_config=cfg), num_speculative_tokens=8
            ),
            model_config=SimpleNamespace(max_model_len=64),
        )
        with pytest.raises(ValueError, match="1 <= num_speculative_tokens <= 7"):
            dspark.AscendInkling2DSparkModel(vllm_config=bad_spec)

        model = dspark.AscendInkling2DSparkModel(vllm_config=vllm_cfg)
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
        # cos_sin_cache must be a non-persistent FP32 buffer.
        assert "cos_sin_cache" in dict(model.model.named_buffers())
        assert model.model.cos_sin_cache.dtype == torch.float32
        assert model.config.query_block_size == 4
        assert model.get_draft_kv_cache_layer_names() == ["model.layers.0.self_attn.attn"]

        weights = [
            ("fuse_weight", torch.zeros(2, 2, dtype=torch.bfloat16)),
            ("mask_embed", torch.ones(16, dtype=torch.bfloat16)),
            ("norm.weight", torch.ones(16, dtype=torch.bfloat16)),
            ("layers.0.dflare_norm.weight", torch.ones(16, dtype=torch.bfloat16)),
            ("layers.0.input_layernorm.weight", torch.ones(16, dtype=torch.bfloat16)),
            ("layers.0.post_attention_layernorm.weight", torch.ones(16, dtype=torch.bfloat16)),
            ("layers.0.self_attn.q_proj.weight", torch.ones(32, 16, dtype=torch.bfloat16)),
            ("layers.0.self_attn.k_proj.weight", torch.full((16, 16), 2.0, dtype=torch.bfloat16)),
            ("layers.0.self_attn.v_proj.weight", torch.full((16, 16), 3.0, dtype=torch.bfloat16)),
            ("layers.0.self_attn.k_proj_ctx.weight", torch.ones(16, 16, dtype=torch.bfloat16)),
            ("layers.0.self_attn.v_proj_ctx.weight", torch.ones(16, 16, dtype=torch.bfloat16)),
            ("layers.0.self_attn.o_proj.weight", torch.ones(16, 32, dtype=torch.bfloat16)),
            ("layers.0.self_attn.q_norm.weight", torch.ones(8, dtype=torch.bfloat16)),
            ("layers.0.self_attn.k_norm.weight", torch.ones(8, dtype=torch.bfloat16)),
            ("layers.0.self_attn.k_norm_ctx.weight", torch.ones(8, dtype=torch.bfloat16)),
            ("layers.0.mlp.gate_proj.weight", torch.ones(32, 16, dtype=torch.bfloat16)),
            ("layers.0.mlp.up_proj.weight", torch.ones(32, 16, dtype=torch.bfloat16)),
            ("layers.0.mlp.down_proj.weight", torch.ones(16, 32, dtype=torch.bfloat16)),
            ("markov_head.dflare_norm.weight", torch.ones(16, dtype=torch.bfloat16)),
            ("markov_head.markov_w1.weight", torch.ones(32, 8, dtype=torch.bfloat16)),
            ("markov_head.rnn_proj.weight", torch.ones(24, 48, dtype=torch.bfloat16)),
            ("markov_head.rnn_proj.bias", torch.zeros(24, dtype=torch.bfloat16)),
            ("markov_head.hidden_out.weight", torch.ones(16, 8, dtype=torch.bfloat16)),
            ("markov_head.hidden_out.bias", torch.zeros(16, dtype=torch.bfloat16)),
        ]
        loaded = model.load_weights(weights)
        assert len(loaded) == len(dict(model.named_parameters()))
        assert torch.all(model.model.layers[0].self_attn.qkv_proj.weight[:32] == 1.0)
        assert torch.all(model.model.layers[0].self_attn.qkv_proj.weight[32:48] == 2.0)
        assert torch.all(model.model.layers[0].self_attn.qkv_proj.weight[48:] == 3.0)

        with pytest.raises(ValueError, match="expected torch.bfloat16"):
            model.load_weights([("mask_embed", torch.ones(16, dtype=torch.float32))])

        target_embed = nn.Embedding(32, 16).bfloat16()
        target_lm_head = nn.Linear(16, 32, bias=False, dtype=torch.float32)
        target_model = SimpleNamespace(
            model=SimpleNamespace(
                common={"embed_norm.weight": torch.ones(16, dtype=torch.bfloat16)},
                cfg={"rms_norm_eps": 1e-6},
            )
        )
        model.model.embed_tokens = target_embed
        model.lm_head = target_lm_head
        model.attach_target(target_model)

        assert model._lm_head_bf16 is not None and model._lm_head_bf16.dtype == torch.bfloat16
        lm_ptr = model._lm_head_bf16.data_ptr()
        model.refresh_derived_weights()
        assert model._lm_head_bf16.data_ptr() == lm_ptr

        # Reject quantized/unsupported target lm_head dtype.
        class _UnsupportedLMHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight", torch.zeros(32, 16, dtype=torch.int8))

        model.lm_head = _UnsupportedLMHead()
        with pytest.raises(ValueError, match="BF16 or FP32"):
            model.refresh_derived_weights()
        model.lm_head = target_lm_head

        # Exercise precompute_and_store_context_kv + padded-batch forward with shorter slot_mapping (P0-1 regression).
        attn_mod = model.model.layers[0].self_attn
        k_cache = torch.full((4, 4, 2, 8), 0.25, dtype=torch.bfloat16)
        v_cache = torch.full((4, 4, 2, 8), 0.5, dtype=torch.bfloat16)
        attn_mod.attn.kv_cache = (k_cache, v_cache)
        ctx_states = torch.randn(3, 32, dtype=torch.bfloat16)
        model.precompute_and_store_context_kv(
            ctx_states, torch.tensor([0, 1, 2], dtype=torch.int64), [torch.tensor([0, 1, 2], dtype=torch.int64)]
        )
        attn_mod.attn.impl.do_kv_cache_update.assert_called_once()
        write_k, write_v, _, write_slots = attn_mod.attn.impl.do_kv_cache_update.call_args.args[1:]
        assert write_k.shape == (3, 2, 8) and write_v.shape == (3, 2, 8) and write_slots.dtype == torch.int32

        attn_mod.attn.impl.do_kv_cache_update.reset_mock()
        # Padded batch has 8 query tokens (2 blocks) while md.slot_mapping
        # and block_tables carry 1 real request (4 tokens).
        md = SimpleNamespace(
            slot_mapping=torch.tensor([3, 4, 5, 6], dtype=torch.int32),
            block_tables=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
            seq_lens_gpu=torch.tensor([7, 0], dtype=torch.int32),
            seq_lens=torch.tensor([7, 0], dtype=torch.int32),
        )
        with patch.object(
            dspark,
            "get_forward_context",
            return_value=SimpleNamespace(attn_metadata={"model.layers.0.self_attn.attn": md}),
        ):
            out = model(torch.tensor([1, 0, 0, 0, 2, 0, 0, 0]), torch.tensor([3, 4, 5, 6, 0, 1, 2, 3]))
        assert out.shape == (8, 16) and out.dtype == torch.bfloat16
        # Must slice k/v to num_write == len(md.slot_mapping) == 4, never 8.
        fwd_k, fwd_v, _, fwd_slots = attn_mod.attn.impl.do_kv_cache_update.call_args.args[1:]
        assert fwd_k.shape == (4, 2, 8) and fwd_v.shape == (4, 2, 8) and fwd_slots.shape == (4,)

        # Fallback path when seq_lens_gpu is None and seq_lens (or seq_lens_list) is a Python list.
        for fallback_md in (
            SimpleNamespace(
                slot_mapping=torch.tensor([3, 4, 5, 6], dtype=torch.int32),
                block_tables=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
                seq_lens_gpu=None,
                seq_lens=[7, 0],
            ),
            SimpleNamespace(
                slot_mapping=torch.tensor([3, 4, 5, 6], dtype=torch.int32),
                block_tables=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
                seq_lens_gpu=None,
                seq_lens=None,
                seq_lens_list=[7, 0],
            ),
        ):
            with patch.object(
                dspark,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata={"model.layers.0.self_attn.attn": fallback_md}),
            ):
                out_list = model(torch.tensor([1, 0, 0, 0, 2, 0, 0, 0]), torch.tensor([3, 4, 5, 6, 0, 1, 2, 3]))
            assert torch.count_nonzero(out_list[:4]) > 0
            torch.testing.assert_close(out_list, out)

        # 5D single-tensor KV cache is supported; malformed non-empty cache fails fast.
        attn_mod.attn.kv_cache = torch.zeros(2, 4, 4, 2, 8, dtype=torch.bfloat16)
        pair = attn_mod._kv_cache_pair()
        assert pair is not None and pair[0].shape == (4, 4, 2, 8)
        attn_mod.attn.kv_cache = torch.zeros(3, 4, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="2-tensor K/V cache"):
            attn_mod._kv_cache_pair()

        # Strided unified KV views (both LBNHC and BNSD, plus 1-block strided view):
        # `_write_kv` must bypass `do_kv_cache_update` (aclnnScatterPaKvCache rejects
        # non-contiguous views) and write exact entries readable by `block_decode_attention`.
        sentinel = -100.0
        for use_bnsd in (False, True):
            for num_blocks in (2, 1):
                attn_mod.attn.impl.do_kv_cache_update.reset_mock()
                attn_mod.attn.impl.use_bnsd_kv_cache = use_bnsd
                page_size, nkv, hd = 4, 2, 8
                comp_elems = page_size * nkv * hd
                pad_elems = 16
                block_stride_elems = 2 * comp_elems + pad_elems
                backing = torch.full((num_blocks * block_stride_elems,), sentinel, dtype=torch.bfloat16)
                shape = (num_blocks, nkv, page_size, hd) if use_bnsd else (num_blocks, page_size, nkv, hd)
                inner_strides = (page_size * hd, hd, 1) if use_bnsd else (nkv * hd, hd, 1)
                k_unified = torch.as_strided(backing, shape, (block_stride_elems, *inner_strides), storage_offset=0)
                v_unified = torch.as_strided(
                    backing, shape, (block_stride_elems, *inner_strides), storage_offset=comp_elems
                )
                attn_mod.attn.kv_cache = (k_unified, v_unified)
                ctx_slots = torch.tensor([0, 1, -1], dtype=torch.int32)
                model.precompute_and_store_context_kv(
                    ctx_states, torch.tensor([0, 1, 2], dtype=torch.int64), [ctx_slots]
                )
                attn_mod.attn.impl.do_kv_cache_update.assert_not_called()
                # Trailing guard padding inside every physical page must stay untouched.
                for b in range(num_blocks):
                    guard_start = b * block_stride_elems + 2 * comp_elems
                    assert torch.all(backing[guard_start : guard_start + pad_elems] == sentinel)
                k_tok = k_unified.transpose(1, 2) if use_bnsd else k_unified
                v_tok = v_unified.transpose(1, 2) if use_bnsd else v_unified
                assert torch.all(k_tok[0, 2] == sentinel) and torch.all(v_tok[0, 2] == sentinel)
                assert not torch.all(k_tok[0, 0] == sentinel) and not torch.all(v_tok[0, 0] == sentinel)

                if num_blocks == 2:
                    md_u = SimpleNamespace(
                        slot_mapping=torch.tensor([2, 3, 4, 5], dtype=torch.int32),
                        block_tables=torch.tensor([[0, 1]], dtype=torch.int32),
                        seq_lens_gpu=torch.tensor([6], dtype=torch.int32),
                        seq_lens=torch.tensor([6], dtype=torch.int32),
                    )
                    with patch.object(
                        dspark,
                        "get_forward_context",
                        return_value=SimpleNamespace(attn_metadata={"model.layers.0.self_attn.attn": md_u}),
                    ):
                        out_u = model(torch.tensor([1, 0, 0, 0]), torch.tensor([2, 3, 4, 5]))
                    attn_mod.attn.impl.do_kv_cache_update.assert_not_called()
                    assert out_u.shape == (4, 16) and torch.isfinite(out_u.float()).all()
                    assert not torch.all(k_tok[1, 1] == sentinel) and torch.all(k_tok[1, 2] == sentinel)
        attn_mod.attn.impl.use_bnsd_kv_cache = False

        base = model.compute_base_logits(out[1:4])
        assert base.shape == (3, 32) and base.dtype == torch.bfloat16
        f_rnn = model.compute_f_rnn(torch.ones(1, 32, dtype=torch.bfloat16))
        assert f_rnn.shape == (1, 16)
        logits = model.markov_logits(base[:1], torch.zeros_like(base[:1]))
        assert logits.shape == (1, 28)
        toks = model.markov_argmax(base[:1], torch.zeros_like(base[:1]))
        assert toks.shape == (1,) and toks.dtype == torch.int64


@pytest.mark.parametrize("layout", ["BSHD", "BNSD"])
@pytest.mark.parametrize("num_blocks", [1, 3])
def test_scatter_kv_cache_strided_unified_and_negative_slots(layout, num_blocks):
    """Verify stride-aware KV scatter preserves backing layout, skips out-of-range slots, and handles strided k/v."""
    g = torch.Generator().manual_seed(855)
    page_size, num_kv_heads, head_dim = 4, 2, 16
    comp_elems = page_size * num_kv_heads * head_dim
    pad_elems = 32
    block_stride_elems = 2 * comp_elems + pad_elems
    backing = torch.full((num_blocks * block_stride_elems,), -9.0, dtype=torch.bfloat16)

    if layout == "BNSD":
        raw_k = torch.as_strided(
            backing,
            (num_blocks, num_kv_heads, page_size, head_dim),
            (block_stride_elems, page_size * head_dim, head_dim, 1),
            storage_offset=0,
        )
        raw_v = torch.as_strided(
            backing,
            (num_blocks, num_kv_heads, page_size, head_dim),
            (block_stride_elems, page_size * head_dim, head_dim, 1),
            storage_offset=comp_elems,
        )
        assert not dspark._is_dense_contiguous_cache(raw_k)
        assert not dspark._is_dense_contiguous_cache(raw_v)
        k_cache, v_cache = raw_k.transpose(1, 2), raw_v.transpose(1, 2)
    else:
        k_cache = torch.as_strided(
            backing,
            (num_blocks, page_size, num_kv_heads, head_dim),
            (block_stride_elems, num_kv_heads * head_dim, head_dim, 1),
            storage_offset=0,
        )
        v_cache = torch.as_strided(
            backing,
            (num_blocks, page_size, num_kv_heads, head_dim),
            (block_stride_elems, num_kv_heads * head_dim, head_dim, 1),
            storage_offset=comp_elems,
        )
        assert not dspark._is_dense_contiguous_cache(k_cache)
        assert not dspark._is_dense_contiguous_cache(v_cache)

    # Non-contiguous k/v sliced from a fused QKV projection, plus negative and out-of-range slots.
    qkv = torch.randn(6, (4 + 2 * num_kv_heads) * head_dim, generator=g).bfloat16()
    q_sz, kv_sz = 4 * head_dim, num_kv_heads * head_dim
    k = qkv[:, q_sz : q_sz + kv_sz].view(6, num_kv_heads, head_dim)
    v = qkv[:, q_sz + kv_sz :].view(6, num_kv_heads, head_dim)
    cap = num_blocks * page_size
    slots = (
        torch.tensor([0, -1, 3, cap, -1, 1], dtype=torch.int32)
        if num_blocks == 1
        else torch.tensor([0, -1, 5, cap, -1, 10], dtype=torch.int64)
    )
    dspark_ops.scatter_kv_cache(k, v, k_cache, v_cache, slots)

    written = set()
    for tok, s in enumerate(slots.tolist()):
        if 0 <= s < cap:
            blk, pos = divmod(s, page_size)
            written.add((blk, pos))
            assert torch.equal(k_cache[blk, pos], k[tok])
            assert torch.equal(v_cache[blk, pos], v[tok])
    for blk in range(num_blocks):
        for pos in range(page_size):
            if (blk, pos) not in written:
                assert torch.all(k_cache[blk, pos] == -9.0)
                assert torch.all(v_cache[blk, pos] == -9.0)
        guard_start = blk * block_stride_elems + 2 * comp_elems
        assert torch.all(backing[guard_start : guard_start + pad_elems] == -9.0)

    # All-negative, out-of-range, 0-block, and empty-token calls must be pure no-ops.
    before = backing.clone()
    dspark_ops.scatter_kv_cache(k[:2], v[:2], k_cache, v_cache, torch.tensor([-1, cap + 3], dtype=torch.int32))
    dspark_ops.scatter_kv_cache(k[:0], v[:0], k_cache, v_cache, torch.empty(0, dtype=torch.int32))
    empty_k_cache = torch.empty((0, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16)
    empty_v_cache = torch.empty((0, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16)
    dspark_ops.scatter_kv_cache(k[:2], v[:2], empty_k_cache, empty_v_cache, torch.tensor([0, 1], dtype=torch.int32))
    assert torch.equal(backing, before)

    # Single-head transposed BNSD view reports is_contiguous()==True in PyTorch
    # but has non-dense inner stride; `_is_dense_contiguous_cache` must reject it.
    single_head_bnsd = torch.zeros((2, 1, page_size, head_dim), dtype=torch.bfloat16).transpose(1, 2)
    assert single_head_bnsd.is_contiguous() and not dspark._is_dense_contiguous_cache(single_head_bnsd)

    # Validation errors on mismatched shapes or slot dtype.
    with pytest.raises(ValueError, match="slot_mapping"):
        dspark_ops.scatter_kv_cache(k, v, k_cache, v_cache, slots[:2])
    with pytest.raises(ValueError, match="int32 or int64"):
        dspark_ops.scatter_kv_cache(k[:2], v[:2], k_cache, v_cache, torch.tensor([0.0, 1.0], dtype=torch.float32))


def test_ascend_inkling2_dspark_speculator_mro_and_vocab_sharding_guards():
    """Verify AscendInkling2DSparkSpeculator MRO, patched loader routing, lmhead TP and PCPxTP/fine-grained guards."""
    spec_mod = import_module("vllm_ascend.worker.v2.spec_decode.inkling2.speculator")
    lmhead_mod = import_module("vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils")
    vocab_mod = import_module("vllm_ascend.ops.vocab_parallel_embedding")
    cls = spec_mod.AscendInkling2DSparkSpeculator

    spec = object.__new__(cls)
    spec.vllm_config = SimpleNamespace()
    spec.context_kv_only = False
    spec.use_local_argmax_reduction = False
    spec.dtype = torch.bfloat16

    assert spec.supports_batch_sharded_draft_logits() is False
    if hasattr(cls, "draft_logits_spec"):
        assert spec.draft_logits_spec(spec.vllm_config) == (torch.bfloat16, 0.0)

    with (
        patch.object(lmhead_mod, "lmhead_tp_enable", return_value=True),
        pytest.raises(NotImplementedError, match="AscendInkling2DSparkSpeculator"),
    ):
        spec._lmhead_tp_validate_draft_sampling()

    def _make_draft(embed_mode=None, lm_mode=None):
        draft = MagicMock()
        draft.model = SimpleNamespace(embed_tokens=SimpleNamespace(parallel_mode=embed_mode))
        draft.lm_head = SimpleNamespace(parallel_mode=lm_mode)
        return draft

    fake_lm = object()
    fake_target = SimpleNamespace(get_language_model=lambda: fake_lm)

    # Standard TP passes cleanly and routes through dspark_utils.load_dspark_model.
    ok_draft = _make_draft(vocab_mod.VocabParallelMode.STANDARD, vocab_mod.VocabParallelMode.STANDARD)
    with patch.object(spec_mod.dspark_utils, "load_dspark_model", return_value=ok_draft) as load_mock:
        returned = spec.load_draft_model(fake_target, set())
    assert returned is ok_draft
    load_mock.assert_called_once_with(fake_target, spec.vllm_config)
    ok_draft.attach_target.assert_called_once_with(fake_lm)

    # PCP_X_TP and FINE_GRAINED vocabulary sharding are rejected when sampling drafts.
    for bad_mode in (vocab_mod.VocabParallelMode.PCP_X_TP, vocab_mod.VocabParallelMode.FINE_GRAINED):
        bad_draft = _make_draft(vocab_mod.VocabParallelMode.STANDARD, bad_mode)
        with (
            patch.object(spec_mod.dspark_utils, "load_dspark_model", return_value=bad_draft),
            pytest.raises(NotImplementedError, match=bad_mode.name),
        ):
            spec.load_draft_model(fake_target, set())

    # context_kv_only never scores or samples draft logits, so vocab sharding guard does not block it.
    spec.context_kv_only = True
    pcp_draft = _make_draft(vocab_mod.VocabParallelMode.PCP_X_TP, vocab_mod.VocabParallelMode.PCP_X_TP)
    with patch.object(spec_mod.dspark_utils, "load_dspark_model", return_value=pcp_draft):
        assert spec.load_draft_model(fake_target, set()) is pcp_draft
