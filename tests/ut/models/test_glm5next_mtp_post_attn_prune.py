# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

from vllm_ascend.models.glm5next import model as model_module
from vllm_ascend.models.glm5next import mtp as mtp_module
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)

TP_SIZE = 2
HIDDEN_SIZE = 4


class _Norm(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(HIDDEN_SIZE))
        self.variance_epsilon = 1e-6
        self.calls = 0

    def forward(self, x, residual=None):
        self.calls += 1
        if residual is not None:
            x = x + residual
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return normalized if residual is None else (normalized, x)


class _Attention(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.o_proj = SimpleNamespace(reduce_results=True)
        self.seen_rows: list[int] = []

    def forward(self, hidden_states, positions):
        assert hidden_states.shape[0] == positions.shape[0]
        self.seen_rows.append(hidden_states.shape[0])
        return hidden_states * (TP_SIZE if self.o_proj.reduce_results else 1)


class _MoE(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.seen_rows: list[int] = []

    def forward(self, x, already_sequence_parallel=False):
        self.seen_rows.append(x.shape[0])
        return x * 0.5


def _build_mtp_layer(monkeypatch, *, use_sp: bool, rank: int = 0):
    monkeypatch.setattr(model_module, "Glm5NextMLAAttention", _Attention)
    monkeypatch.setattr(model_module, "Glm5NextMoE", _MoE)
    monkeypatch.setattr(model_module, "RMSNorm", _Norm)
    config = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=HIDDEN_SIZE,
        mhc=True,
        n_routed_experts=8,
        rms_norm_eps=1e-6,
        v_head_dim=HIDDEN_SIZE,
        kv_lora_rank=HIDDEN_SIZE,
        num_attention_heads=TP_SIZE,
        qk_nope_head_dim=HIDDEN_SIZE,
        qk_rope_head_dim=HIDDEN_SIZE,
        q_lora_rank=HIDDEN_SIZE,
        max_position_embeddings=128,
        mla_use_nope=False,
        mlp_layer_types=["sparse"],
    )
    runtime = SimpleNamespace(
        cache_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=use_sp),
    )
    decoder = model_module.Glm5NextDecoderLayer(runtime, config, 1, is_mtp_layer=True)

    predictor_layer = mtp_module.Glm5NextMultiTokenPredictorLayer.__new__(mtp_module.Glm5NextMultiTokenPredictorLayer)
    nn.Module.__init__(predictor_layer)
    predictor_layer.enorm = _Norm()
    predictor_layer.hnorm = _Norm()
    predictor_layer.eh_proj = nn.Identity()
    predictor_layer.mtp_block = decoder
    predictor_layer.shared_head = nn.Module()
    predictor_layer.shared_head.norm = _Norm()
    predictor_layer._post_attn_prune = None
    monkeypatch.setattr(mtp_module, "fused_eh_norm", lambda p, e, h, *args: e + h)

    collectives: list[str] = []

    def pad(x):
        return torch.nn.functional.pad(x, (0, 0, 0, (-x.shape[0]) % TP_SIZE))

    def shard(x):
        return x.chunk(TP_SIZE, dim=0)[rank]

    def reduce_scatter(x):
        collectives.append("rs")
        return shard(x * TP_SIZE)

    def all_gather(x):
        collectives.append("ag")
        # Replicate shard across TP_SIZE ranks for rank-independent mock verification.
        return torch.cat([x] * TP_SIZE, dim=0)

    monkeypatch.setattr(model_module, "pad_sequence_parallel_tokens", pad)
    monkeypatch.setattr(model_module, "sp_shard", shard)
    monkeypatch.setattr(model_module, "sp_reduce_scatter", reduce_scatter)
    monkeypatch.setattr(model_module, "sp_all_gather", all_gather)
    return predictor_layer, decoder, collectives


@pytest.mark.parametrize("use_sp", [False, True])
def test_mtp_skip_sample_runs_attention_and_skips_moe(monkeypatch, use_sp):
    predictor_layer, decoder, collectives = _build_mtp_layer(monkeypatch, use_sp=use_sp)
    num_tokens = 6
    embeds = torch.randn(num_tokens, HIDDEN_SIZE)
    hidden = torch.randn(num_tokens, HIDDEN_SIZE)
    ids = torch.arange(num_tokens)
    pos = torch.arange(num_tokens)

    with predictor_layer.post_attn_prune_context(skip_sample=True, sample_rows=None):
        out_logits, out_recycled = predictor_layer(ids, pos, hidden, embeds, 0)

    assert decoder.self_attn.seen_rows == [num_tokens]
    assert decoder.mlp.seen_rows == []
    assert predictor_layer.shared_head.norm.calls == 0
    assert out_logits.shape == (num_tokens, HIDDEN_SIZE)
    assert out_recycled.shape == (num_tokens, HIDDEN_SIZE)
    assert "rs" not in collectives
    assert predictor_layer._post_attn_prune is None


@pytest.mark.parametrize("use_sp", [False, True])
def test_mtp_compact_sample_rows_matches_full_forward(monkeypatch, use_sp):
    predictor_layer, decoder, _ = _build_mtp_layer(monkeypatch, use_sp=use_sp, rank=0)
    num_tokens = 6
    # Use symmetric rows across the two SP shards so the single-rank mock all_gather matches full output.
    base = torch.arange(3 * HIDDEN_SIZE, dtype=torch.float32).view(3, HIDDEN_SIZE) / 10
    embeds = torch.cat([base, base], dim=0)
    hidden = torch.flip(embeds, dims=[-1])
    ids = torch.arange(num_tokens)
    pos = torch.arange(num_tokens)
    sample_rows = torch.tensor([1, 4], dtype=torch.long)

    ref_logits, _ = predictor_layer(ids, pos, hidden, embeds, 0)
    decoder.self_attn.seen_rows.clear()
    decoder.mlp.seen_rows.clear()

    with predictor_layer.post_attn_prune_context(skip_sample=False, sample_rows=sample_rows):
        pruned_logits, pruned_recycled = predictor_layer(ids, pos, hidden, embeds, 0)

    assert decoder.self_attn.seen_rows == [num_tokens]
    expected_mlp_rows = sample_rows.numel() // TP_SIZE if use_sp else sample_rows.numel()
    assert decoder.mlp.seen_rows == [expected_mlp_rows]
    assert pruned_logits.shape == (num_tokens, HIDDEN_SIZE)
    assert pruned_recycled.shape == (num_tokens, HIDDEN_SIZE)
    torch.testing.assert_close(pruned_logits[sample_rows], ref_logits[sample_rows])
    assert predictor_layer._post_attn_prune is None


@pytest.mark.parametrize(
    ("skip_sample", "cg_mode", "dp_size", "num_mtp_layers", "expect_active"),
    [
        (True, CUDAGraphMode.NONE, 1, 1, True),
        (False, CUDAGraphMode.NONE, 1, 1, True),
        (True, CUDAGraphMode.FULL, 1, 1, False),
        (True, CUDAGraphMode.NONE, 2, 1, False),
        (True, CUDAGraphMode.NONE, 1, 2, False),
    ],
)
def test_speculator_prefill_activates_glm5next_post_attn_prune(
    skip_sample, cg_mode, dp_size, num_mtp_layers, expect_active
):
    mtp_layer = mtp_module.Glm5NextMultiTokenPredictorLayer.__new__(mtp_module.Glm5NextMultiTokenPredictorLayer)
    nn.Module.__init__(mtp_layer)
    mtp_layer._post_attn_prune = None

    predictor = mtp_module.Glm5NextMultiTokenPredictor.__new__(mtp_module.Glm5NextMultiTokenPredictor)
    nn.Module.__init__(predictor)
    predictor.num_mtp_layers = num_mtp_layers
    predictor._mtp_layers = [mtp_layer]

    speculator = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    speculator.method = "mtp"
    speculator.pcp_manager = None
    speculator.dp_size = dp_size
    speculator._eplb_dummy_run = False
    speculator._lmhead_pad_size = None
    speculator.draft_attn_layer_names = None
    speculator.model = SimpleNamespace(model=predictor)
    speculator.last_token_indices = torch.tensor([2, 5], dtype=torch.int32)
    speculator._lmhead_pad_size_context = lambda capture_num_reqs: nullcontext()

    observed = []

    def fake_parent_prefill(*_args, **_kwargs):
        observed.append(mtp_layer._post_attn_prune)

    with patch.object(TargetDependentARSpeculator, "_prefill", side_effect=fake_parent_prefill):
        speculator._prefill(2, 6, None, None, None, cg_mode, None, skip_sample)

    assert len(observed) == 1
    if expect_active:
        assert observed[0] is not None
        assert observed[0][0] is skip_sample
        if skip_sample:
            assert observed[0][1] is None
        else:
            assert torch.equal(observed[0][1], torch.tensor([2, 5], dtype=torch.long))
    else:
        assert observed[0] is None
    assert mtp_layer._post_attn_prune is None
