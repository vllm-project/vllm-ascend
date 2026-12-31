# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _log1p_neg_stable
from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as dflash2_speculator

import vllm_ascend.patch.worker.patch_dflash_speculator  # noqa: F401


@triton.jit
def _stable_gumbel_kernel(uniform_ptr, output_ptr, size: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    uniform = tl.load(uniform_ptr + offsets, offsets < size, other=0.5)
    noise = -tl.log(-_log1p_neg_stable(uniform))
    tl.store(output_ptr + offsets, noise, offsets < size)


def test_stable_gumbel_matches_fp64_reference():
    """Compile the shared transform on NPU and check both tails and its branch."""
    uniform = torch.tensor(
        [2.0**-31, 2.0**-24, 1e-4, 0.24999999, 0.25, 0.25000003, 0.5, 1.0 - 2.0**-24],
        dtype=torch.float32,
    )
    reference = -torch.log(-torch.log1p(-uniform.double()))
    device_uniform = uniform.to("npu")
    output = torch.empty_like(device_uniform)
    _stable_gumbel_kernel[(1,)](device_uniform, output, uniform.numel(), BLOCK=16)
    actual = output.cpu().double()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, atol=4e-6, rtol=2e-6)


@pytest.mark.parametrize("use_triton", [False, True])
@pytest.mark.parametrize("is_neox_style", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mrope", [False, True])
def test_context_cache_contains_rotated_keys(monkeypatch, use_triton, is_neox_style, dtype, mrope):
    """Both NPU RoPE backends must write rotated context K, including key-only calls."""
    import vllm_ascend.ops.rotary_embedding as rope_module
    from vllm_ascend.patch.worker.patch_qwen3_dflash import precompute_and_store_context_kv

    monkeypatch.setattr(rope_module, "HAS_TRITON", use_triton)
    torch.manual_seed(7)
    layers, tokens, heads, head_dim = 2, 3, 2, 64
    keys = torch.randn(layers, tokens, heads, head_dim, dtype=dtype, device="npu")
    values = torch.randn_like(keys)
    positions = torch.tensor([2, 4, 7], device="npu")
    angles = torch.outer(torch.arange(16).float(), 10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim))
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(device="npu", dtype=dtype)
    rope: rope_module.AscendMRotaryEmbedding | rope_module.AscendRotaryEmbedding
    if mrope:
        rope = rope_module.AscendMRotaryEmbedding.__new__(rope_module.AscendMRotaryEmbedding)
    else:
        rope = rope_module.AscendRotaryEmbedding.__new__(rope_module.AscendRotaryEmbedding)
    torch.nn.Module.__init__(rope)
    rope.head_size = head_dim
    rope.rotary_dim = head_dim
    rope.is_neox_style = is_neox_style
    rope.cos_sin_cache = cache
    if isinstance(rope, rope_module.AscendMRotaryEmbedding):
        rope.mrope_section = [11, 11, 10]
        rope.mrope_interleaved = True
    else:
        rope.use_mtp = False

    def rotate(pos, query, key):
        return rope.forward_oot(pos, query, key)

    caches = [SimpleNamespace(impl=MagicMock(), kv_cache=object()) for _ in range(layers)]
    model = SimpleNamespace(
        _num_attn_layers=layers,
        _kv_size=heads * head_dim,
        _head_dim=head_dim,
        _num_kv_heads=heads,
        _project_context_kv=lambda *args: (keys.clone(), values.clone()),
        layers=[SimpleNamespace(self_attn=SimpleNamespace(k_norm=torch.nn.Identity(), rotary_emb=rotate))] * layers,
        _attn_layers=caches,
    )
    mapping = torch.arange(tokens, dtype=torch.int32, device="npu")
    precompute_and_store_context_kv(model, torch.zeros(tokens, heads * head_dim, device="npu"), positions, mapping)

    original = keys.cpu().float()
    cos, sin = cache.cpu().float()[positions.cpu()].chunk(2, dim=-1)
    cos, sin = cos[None, :, None], sin[None, :, None]
    if is_neox_style:
        left, right = original.chunk(2, dim=-1)
        expected = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
    else:
        left, right = original[..., ::2], original[..., 1::2]
        expected = torch.stack((left * cos - right * sin, right * cos + left * sin), dim=-1).flatten(-2)
    for layer, attn in enumerate(caches):
        attn.impl.do_kv_cache_update.assert_called_once()
        args = attn.impl.do_kv_cache_update.call_args.args
        torch.testing.assert_close(args[1].cpu().float(), expected[layer], atol=0.03, rtol=0.02)
        torch.testing.assert_close(args[2], values[layer])


def _make_draft_logits(num_reqs, steps, vocab, device):
    fill = -float("inf")
    cache_cls = getattr(dflash2_speculator, "DraftLogitsCache", None)
    if cache_cls is None:
        logits = torch.full((num_reqs, steps, vocab), fill, device=device)
        return logits, logits

    cache = cache_cls(num_reqs, steps, vocab, dtype=torch.get_default_dtype(), fill=fill, device=device)
    return cache, cache.values


@pytest.mark.parametrize("topk,probabilistic", [(32, False), (3, True)])
def test_candidate_walk_nan_rows(topk, probabilistic):
    device = torch.device("npu")
    num_reqs, steps = 2, 3
    vocab = num_reqs * steps * topk
    candidates = torch.arange(vocab).reshape(num_reqs, steps, topk)
    scores = torch.full((num_reqs, steps, topk, topk), -torch.inf)
    scores[..., 0] = 0
    scores[:, 0, 0] = torch.nan
    # Greedy: the first NaN beats +inf, then its successor row has a finite tie.
    scores[0, 1, 0, :3] = torch.tensor([torch.inf, torch.nan, torch.nan])
    scores[0, 2, 1, 1:3] = 1

    sampler = dflash2_speculator.CandidateSampler(num_reqs, steps, topk, device)
    tokens = torch.empty(num_reqs * steps, dtype=torch.int64, device=device)
    draft_logits = _make_draft_logits(num_reqs, steps, vocab, device)[0] if probabilistic else None
    sampler.sample(
        candidates.to(device),
        scores.to(device),
        num_reqs,
        torch.arange(steps, device=device).repeat(num_reqs),
        torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(steps),
        torch.tensor([0.0, 1.0], device=device),
        torch.arange(num_reqs, dtype=torch.int64, device=device),
        tokens,
        draft_logits,
        use_fp64=False,
    )
    selected = tokens.cpu().reshape(num_reqs, steps) - candidates[..., 0]
    assert selected.tolist() == [[0, 1, 1], [0, 0, 0]]
