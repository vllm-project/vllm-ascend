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
from vllm_ascend.ops.triton.spec_decode.dflash_candidate_sampler import (
    _cache_draft_logits_kernel_ascend,
    _selector_walk_kernel_ascend,
    sample_dflash_candidates,
)
from vllm_ascend.worker.v2.sample.gumbel import _gumbel_sample
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample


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


@pytest.mark.parametrize(
    "mrope,dtype,is_neox_style,use_triton",
    [
        pytest.param(mrope, dtype, neox, use_triton, id=f"{mrope}-dtype{dtype_id}-{neox}-{use_triton}")
        for mrope in (False, True)
        for dtype_id, dtype in enumerate((torch.float16, torch.bfloat16))
        for neox in (False, True)
        # Text-only M-RoPE uses the same key-only path regardless of HAS_TRITON.
        for use_triton in ((True,) if mrope else (False, True))
    ],
)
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


@pytest.mark.parametrize("probabilistic", [False, True])
def test_candidate_walk_preserves_conditional_scores_and_clears_old_cache(probabilistic):
    """Zero-temperature walks must preserve q along the chosen path for rejection."""
    max_reqs, num_reqs, steps, topk, vocab = 4, 3, 2, 4, 64
    device = "npu"
    sampler = dflash2_speculator.CandidateSampler(max_reqs, steps, topk, torch.device(device))
    draft_logits, logits = _make_draft_logits(max_reqs, steps, vocab, device) if probabilistic else (None, None)
    mapping = torch.tensor([[2, 2], [0, 0], [-1, -1]], dtype=torch.int32, device=device).flatten()
    positions = torch.full((num_reqs * steps,), 10, dtype=torch.int32, device=device)
    temperatures = torch.zeros(max_reqs, device=device)
    seeds = torch.arange(max_reqs, dtype=torch.int64, device=device)
    tokens = torch.full((num_reqs * steps,), -1, dtype=torch.int64, device=device)
    scores = torch.zeros(num_reqs, steps, topk, topk)
    scores[:, 0, 0] = torch.tensor([0.0, 2.0, 2.0, 1.0])  # Lowest index wins the tie.
    scores[:, 1, 1] = torch.tensor([0.0, 1.0, 2.0, 3.0])

    for offset in (1, 25):
        candidates = torch.arange(offset, offset + num_reqs * steps * topk).view(num_reqs, steps, topk)
        sampler.sample(
            candidates.to(device),
            scores.to(device),
            num_reqs,
            positions,
            mapping,
            temperatures,
            seeds,
            tokens,
            draft_logits,
            use_fp64=False,
        )
        expected_tokens = torch.tensor(
            [candidates[0, 0, 1], candidates[0, 1, 3], candidates[1, 0, 1], candidates[1, 1, 3], -1, -1]
        )
        torch.testing.assert_close(tokens.cpu(), expected_tokens)
        if logits is not None:
            expected = torch.full((max_reqs, steps, vocab), -float("inf"))
            for row, state in ((0, 2), (1, 0)):
                for step, previous in ((0, 0), (1, 1)):
                    expected[state, step, candidates[row, step]] = scores[row, step, previous]
            torch.testing.assert_close(logits.cpu(), expected)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_probabilistic_candidate_walk_matches_proposal_distribution(temperature):
    """The NPU walk must draw from the same softmax q supplied to rejection."""
    num_reqs, steps, topk = 8192, 1, 4
    device = "npu"
    sampler = dflash2_speculator.CandidateSampler(num_reqs, steps, topk, torch.device(device))
    unary = torch.tensor([-1.0, 0.0, 0.5, 1.0])
    scores = unary.expand(num_reqs, steps, topk, topk).contiguous().to(device)
    candidates = torch.arange(topk).expand(num_reqs, steps, topk).contiguous().to(device)
    tokens = torch.empty(num_reqs, dtype=torch.int64, device=device)
    draft_logits, logits = _make_draft_logits(num_reqs, steps, topk, device)
    seeds = torch.arange(num_reqs, dtype=torch.int64, device=device)
    sampler.sample(
        candidates,
        scores,
        num_reqs,
        torch.full((num_reqs,), 10, dtype=torch.int32, device=device),
        torch.arange(num_reqs, dtype=torch.int32, device=device),
        torch.full((num_reqs,), temperature, device=device),
        seeds,
        tokens,
        draft_logits,
        use_fp64=False,
    )
    frequencies = torch.bincount(tokens.cpu(), minlength=topk).float() / num_reqs
    expected = (unary / temperature).softmax(dim=-1)
    torch.testing.assert_close(frequencies, expected, atol=0.025, rtol=0.0)
    torch.testing.assert_close(logits.cpu(), unary.expand(num_reqs, steps, topk))

    target_tokens = _gumbel_sample(
        unary.expand(num_reqs, topk).contiguous().to(device),
        torch.arange(num_reqs, dtype=torch.int32, device=device),
        torch.full((num_reqs,), temperature, device=device),
        seeds,
        torch.full((num_reqs,), 9, dtype=torch.int32, device=device),
        apply_temperature=True,
        is_drafting=False,
    )
    # Independent draws from the same q agree with probability sum(q**2).
    agreement = (tokens == target_tokens).float().mean().cpu()
    torch.testing.assert_close(agreement, expected.square().sum(), atol=0.025, rtol=0.0)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_probabilistic_candidate_walk_caches_realized_conditional_distribution(temperature):
    """Each second-step proposal and cache must depend on the sampled predecessor."""
    num_reqs, steps, topk = 8192, 2, 2
    device = torch.device("npu")
    sampler = dflash2_speculator.CandidateSampler(num_reqs, steps, topk, device)
    start = torch.tensor([0.0, 0.5])
    transitions = torch.tensor([[1.0, -0.5], [-1.0, 0.5]])
    scores = torch.stack((start.expand(topk, topk), transitions)).expand(num_reqs, -1, -1, -1).contiguous()
    candidates = torch.tensor([[0, 1], [2, 3]]).expand(num_reqs, -1, -1).contiguous()
    tokens = torch.empty(num_reqs, steps, dtype=torch.int64, device=device)
    draft_logits, logits = _make_draft_logits(num_reqs, steps, 4, device)
    sampler.sample(
        candidates.to(device),
        scores.to(device),
        num_reqs,
        torch.tensor([10, 11], device=device).repeat(num_reqs),
        torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(steps),
        torch.full((num_reqs,), temperature, device=device),
        torch.arange(num_reqs, dtype=torch.int64, device=device),
        tokens,
        draft_logits,
        use_fp64=False,
    )
    tokens = tokens.cpu()
    joint_index = tokens[:, 0] * topk + tokens[:, 1] - 2
    observed = torch.bincount(joint_index, minlength=topk * topk).float().view(topk, topk) / num_reqs
    expected = (start / temperature).softmax(-1)[:, None] * (transitions / temperature).softmax(-1)
    torch.testing.assert_close(observed, expected, atol=0.025, rtol=0.0)
    cached = logits.cpu()
    torch.testing.assert_close(cached[:, 0, :2], start.expand(num_reqs, -1))
    torch.testing.assert_close(cached[:, 1, 2:], transitions[tokens[:, 0]])
    assert torch.isneginf(cached[:, 0, 2:]).all()
    assert torch.isneginf(cached[:, 1, :2]).all()

    # Feed the actual walk and its sparse q into verification. A fixed target
    # makes every returned position's expected marginal known, including the
    # residual draw at rejection and the bonus after full acceptance.
    target = torch.tensor([0.2, 0.3, 0.1, 0.4], device=device)
    query_len = steps + 1
    sampled, num_sampled = rejection_sample(
        target_logits=target.log().expand(num_reqs * query_len, -1).contiguous(),
        draft_logits_cache=logits,
        draft_sampled=torch.cat((torch.zeros(num_reqs, 1, dtype=torch.int64), tokens), dim=1).flatten().to(device),
        cu_num_logits=torch.arange(num_reqs + 1, dtype=torch.int32, device=device) * query_len,
        pos=torch.tensor([9, 10, 11], dtype=torch.int32, device=device).repeat(num_reqs),
        idx_mapping=torch.arange(num_reqs, dtype=torch.int32, device=device),
        expanded_idx_mapping=torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(query_len),
        expanded_local_pos=torch.arange(query_len, dtype=torch.int32, device=device).repeat(num_reqs),
        temperature=torch.full((num_reqs,), temperature, device=device),
        seed=torch.arange(num_reqs, dtype=torch.int64, device=device),
        num_speculative_steps=steps,
        use_entropy_verify=False,
    )
    sampled, num_sampled = sampled.cpu(), num_sampled.cpu()
    assert ((num_sampled >= 1) & (num_sampled <= query_len)).all()
    for step in range(query_len):
        returned = sampled[num_sampled > step, step]
        assert returned.numel() > 0
        observed = torch.bincount(returned, minlength=4).float() / returned.numel()
        tolerance = 5.0 * (0.25 / returned.numel()) ** 0.5
        torch.testing.assert_close(observed, target.cpu(), atol=tolerance, rtol=0.0)


def _golden_greedy_walk_and_cache(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    idx_mapping: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
    draft_logits: torch.Tensor,
    cached_candidate_ids: torch.Tensor,
    row_mapping: torch.Tensor | None,
    num_reqs: int,
    num_steps: int,
) -> None:
    """Pure-PyTorch reference matching greedy sample_dflash_candidates walk + cache scatter."""
    top_k = candidate_ids.shape[2]
    realized_flat = realized_scores.view(-1, top_k)
    for r in range(num_reqs):
        req_state = int(idx_mapping[r * num_steps].item())
        if req_state < 0:
            continue
        prev = 0
        for step in range(num_steps):
            flat = r * num_steps + step
            step_scores = scores[r, step, prev].float()
            nan_positions = torch.nonzero(torch.isnan(step_scores), as_tuple=False)
            idx = int(nan_positions[0].item()) if nan_positions.numel() > 0 else int(torch.argmax(step_scores).item())
            realized_flat[flat] = step_scores.to(realized_scores.dtype)
            draft_tokens[r, step] = candidate_ids[r, step, idx].to(draft_tokens.dtype)
            prev = idx

    for flat in range(num_reqs * num_steps):
        req_state = int(idx_mapping[flat].item())
        if req_state < 0:
            continue
        row = req_state if row_mapping is None else int(row_mapping[req_state].item())
        if row < 0:
            continue
        step = flat % num_steps
        r = flat // num_steps
        draft_logits[row, step, cached_candidate_ids[row, step].long()] = -float("inf")
        toks = candidate_ids[r, step]
        draft_logits[row, step, toks.long()] = realized_flat[flat].to(draft_logits.dtype)
        cached_candidate_ids[row, step] = toks.to(cached_candidate_ids.dtype)


@pytest.mark.parametrize("top_k", [3, 4, 6])
@pytest.mark.parametrize("sharded", [False, True])
def test_narrowed_dynamic_k_exact_match_and_bounds(top_k: int, sharded: bool):
    """Bit-exact dynamic-K wide->narrow->wide walk/cache parity, OOB masks, and NaN tie-break."""
    device = torch.device("npu")
    max_reqs, num_reqs, max_steps, vocab = 6, 4, 7, 256
    num_cache_rows = 3 if sharded else max_reqs
    row_mapping_cpu = torch.tensor([1, -1, 0, -1, 2, -1], dtype=torch.int32) if sharded else None
    row_mapping = row_mapping_cpu.to(device) if row_mapping_cpu is not None else None

    sentinel_tok = -77
    sentinel_score = -123.5
    draft_tokens = torch.full((max_reqs, max_steps), sentinel_tok, dtype=torch.int64, device=device)
    realized_scores = torch.full((max_reqs, max_steps, top_k), sentinel_score, dtype=torch.float32, device=device)
    cached_ids = torch.zeros((max_reqs, max_steps, top_k), dtype=torch.int64, device=device)
    draft_logits = torch.full((num_cache_rows, max_steps, vocab), -float("inf"), dtype=torch.float32, device=device)

    ref_tokens = draft_tokens.cpu().clone()
    ref_realized = realized_scores.cpu().clone()
    ref_cached = cached_ids.cpu().clone()
    ref_logits = draft_logits.cpu().clone()

    temperature = torch.zeros(max_reqs, dtype=torch.float32, device=device)
    seeds = torch.arange(max_reqs, dtype=torch.int64, device=device)
    sample_pos = torch.arange(max_reqs * max_steps, dtype=torch.int64, device=device) + 10
    # Include an active local row, a remote-shard row, a second local row, and a padded (-1) row.
    req_states = [0, 1, 2, -1]

    gen = torch.Generator().manual_seed(17 + top_k + int(sharded))
    for pass_idx, active_k in enumerate((3, max_steps, 2, 1, max_steps)):
        # Distinct token ranges per pass verify stale entries are cleared back to -inf.
        base = (pass_idx * 37 + 1) % (vocab - num_reqs * active_k * top_k)
        cands_cpu = (
            torch.arange(base, base + num_reqs * active_k * top_k, dtype=torch.int64)
            .remainder(vocab)
            .view(num_reqs, active_k, top_k)
        )
        scores_cpu = torch.randn((num_reqs, active_k, top_k, top_k), generator=gen, dtype=torch.float32)
        if active_k >= 2 and top_k >= 3:
            # Verify greedy first-NaN tie-break matches torch.argmax even with +inf present.
            scores_cpu[0, 0, 0, 0] = float("inf")
            scores_cpu[0, 0, 0, 1] = float("nan")
            scores_cpu[0, 0, 0, 2] = float("nan")
        idx_map_cpu = torch.tensor(req_states, dtype=torch.int32).repeat_interleave(active_k)

        sample_dflash_candidates(
            candidate_ids=cands_cpu.to(device),
            scores=scores_cpu.to(device),
            sample_pos=sample_pos,
            idx_mapping=idx_map_cpu.to(device),
            temperature=temperature,
            seeds=seeds,
            draft_tokens=draft_tokens,
            realized_scores=realized_scores,
            num_reqs=num_reqs,
            num_steps=active_k,
            top_k=top_k,
            cached_candidate_ids=cached_ids,
            cache_steps=max_steps,
            draft_logits=draft_logits,
            draft_logits_row_mapping=row_mapping,
            use_fp64=False,
        )
        _golden_greedy_walk_and_cache(
            cands_cpu,
            scores_cpu,
            idx_map_cpu,
            ref_tokens,
            ref_realized,
            ref_logits,
            ref_cached,
            row_mapping_cpu,
            num_reqs,
            active_k,
        )

        assert torch.equal(draft_tokens.cpu(), ref_tokens)
        if pass_idx == 0:
            # Initial narrow pass must leave trailing columns and untouched steps at sentinels.
            assert torch.equal(
                draft_tokens[:num_reqs, active_k:].cpu(),
                torch.full((num_reqs, max_steps - active_k), sentinel_tok, dtype=torch.int64),
            )
            assert torch.isneginf(draft_logits[:, active_k:].cpu()).all()
        assert torch.equal(draft_tokens[3].cpu(), torch.full((max_steps,), sentinel_tok, dtype=torch.int64))
        assert torch.equal(
            draft_tokens[num_reqs:].cpu(),
            torch.full((max_reqs - num_reqs, max_steps), sentinel_tok, dtype=torch.int64),
        )
        torch.testing.assert_close(realized_scores.cpu(), ref_realized, rtol=0.0, atol=0.0, equal_nan=True)
        torch.testing.assert_close(draft_logits.cpu(), ref_logits, rtol=0.0, atol=0.0, equal_nan=True)
        assert torch.equal(cached_ids.cpu(), ref_cached)


@pytest.mark.parametrize("active_k", [1, 3, 5])
def test_narrowed_probabilistic_matches_full_width_prefix(active_k: int):
    """Narrowed probabilistic sampling must match the full-width walk prefix bit-for-bit."""
    device = torch.device("npu")
    max_reqs, num_reqs, max_steps, top_k, vocab = 4, 3, 7, 4, 128
    gen = torch.Generator().manual_seed(123 + active_k)
    full_cands_cpu = torch.stack(
        [torch.stack([torch.randperm(vocab, generator=gen)[:top_k] for _ in range(max_steps)]) for _ in range(num_reqs)]
    ).to(torch.int64)
    full_cands = full_cands_cpu.to(device)
    full_scores = torch.randn((num_reqs, max_steps, top_k, top_k), generator=gen, dtype=torch.float32).to(device)
    temperature = torch.tensor([0.7, 1.2, 0.0, 0.9], dtype=torch.float32, device=device)
    seeds = torch.tensor([11, 22, 33, 44], dtype=torch.int64, device=device)

    full_pos = torch.arange(10, 10 + max_steps, dtype=torch.int64, device=device).repeat(num_reqs)
    full_idx = torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(max_steps)
    full_tokens = torch.full((num_reqs, max_steps), -1, dtype=torch.int64, device=device)
    full_dl, full_logits = _make_draft_logits(max_reqs, max_steps, vocab, device)
    sampler = dflash2_speculator.CandidateSampler(max_reqs, max_steps, top_k, device)
    sampler.sample(
        full_cands, full_scores, num_reqs, full_pos, full_idx, temperature, seeds, full_tokens, full_dl, use_fp64=False
    )

    narrow_pos = torch.arange(10, 10 + active_k, dtype=torch.int64, device=device).repeat(num_reqs)
    narrow_idx = torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(active_k)
    narrow_tokens = torch.full((max_reqs, max_steps), -99, dtype=torch.int64, device=device)
    narrow_realized = torch.empty((max_reqs, max_steps, top_k), dtype=torch.float32, device=device)
    narrow_cached = torch.zeros((max_reqs, max_steps, top_k), dtype=torch.int64, device=device)
    narrow_logits = torch.full((max_reqs, max_steps, vocab), -float("inf"), dtype=torch.float32, device=device)
    sample_dflash_candidates(
        candidate_ids=full_cands[:, :active_k],
        scores=full_scores[:, :active_k],
        sample_pos=narrow_pos,
        idx_mapping=narrow_idx,
        temperature=temperature,
        seeds=seeds,
        draft_tokens=narrow_tokens,
        realized_scores=narrow_realized,
        num_reqs=num_reqs,
        num_steps=active_k,
        top_k=top_k,
        cached_candidate_ids=narrow_cached,
        cache_steps=max_steps,
        draft_logits=narrow_logits,
        use_fp64=False,
    )

    assert torch.equal(narrow_tokens[:num_reqs, :active_k].cpu(), full_tokens[:, :active_k].cpu())
    assert torch.equal(
        narrow_tokens[:num_reqs, active_k:].cpu(),
        torch.full((num_reqs, max_steps - active_k), -99, dtype=torch.int64),
    )
    assert torch.equal(narrow_logits[:num_reqs, :active_k].cpu(), full_logits[:num_reqs, :active_k].cpu())


def test_dynamic_k_zero_serving_recompilation():
    """Switching dynamic K and buffer alignments after startup warmup must trigger 0 recompilations."""
    walk_params = {p.name: p for p in _selector_walk_kernel_ascend.params}
    for name in ("num_steps", "top_k", "tokens_stride"):
        assert not walk_params[name].is_constexpr
        assert walk_params[name].do_not_specialize
    for name in (
        "scores_ptr",
        "candidate_ptr",
        "sample_pos_ptr",
        "req_state_ptr",
        "temperature_ptr",
        "seeds_ptr",
        "tokens_ptr",
        "realized_scores_ptr",
    ):
        assert walk_params[name].do_not_specialize_on_alignment

    cache_params = {p.name: p for p in _cache_draft_logits_kernel_ascend.params}
    for name in ("draft_logits_stride_0", "draft_logits_stride_1", "num_steps", "cache_steps", "top_k"):
        assert not cache_params[name].is_constexpr
        assert cache_params[name].do_not_specialize
    for name in (
        "draft_logits_ptr",
        "cached_candidate_ptr",
        "candidate_ptr",
        "scores_ptr",
        "req_state_ptr",
        "draft_logits_row_mapping_ptr",
    ):
        assert cache_params[name].do_not_specialize_on_alignment

    device = torch.device("npu")
    device_id = torch.npu.current_device()
    max_reqs, num_reqs, max_steps, top_k, vocab = 8, 4, 7, 4, 128
    temperature = torch.full((max_reqs,), 0.8, dtype=torch.float32, device=device)
    seeds = torch.arange(max_reqs, dtype=torch.int64, device=device)
    sample_pos = torch.arange(max_reqs * max_steps + 1, dtype=torch.int64, device=device) + 10
    draft_tokens = torch.full((max_reqs + 1, max_steps), -1, dtype=torch.int64, device=device)
    realized = torch.empty((max_reqs, max_steps, top_k), dtype=torch.float32, device=device)
    cached_ids = torch.zeros((max_reqs, max_steps, top_k), dtype=torch.int64, device=device)
    draft_logits = torch.full((max_reqs, max_steps, vocab), -float("inf"), dtype=torch.float32, device=device)

    def _run_step(k_steps: int, offset: int = 0) -> None:
        cands = torch.randint(0, vocab, (num_reqs, k_steps, top_k), dtype=torch.int64, device=device)
        scores = torch.randn((num_reqs, k_steps, top_k, top_k), dtype=torch.float32, device=device)
        idx_map = torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(k_steps)
        sample_dflash_candidates(
            candidate_ids=cands,
            scores=scores,
            sample_pos=sample_pos[offset:],
            idx_mapping=idx_map,
            temperature=temperature,
            seeds=seeds,
            draft_tokens=draft_tokens[offset:],
            realized_scores=realized,
            num_reqs=num_reqs,
            num_steps=k_steps,
            top_k=top_k,
            cached_candidate_ids=cached_ids,
            cache_steps=max_steps,
            draft_logits=draft_logits,
            use_fp64=False,
        )

    # Startup compile at max_steps.
    _run_step(max_steps, offset=0)
    torch.npu.synchronize()
    walk_cache_before = len(_selector_walk_kernel_ascend.device_caches[device_id][0])
    cache_cache_before = len(_cache_draft_logits_kernel_ascend.device_caches[device_id][0])
    assert walk_cache_before >= 1
    assert cache_cache_before >= 1

    # Serving phase: vary K across 1..max_steps, shift pointer alignment, and mix upstream
    # default tokens_stride=0 (via CandidateSampler) with narrowed tokens_stride=max_steps.
    upstream_sampler = dflash2_speculator.CandidateSampler(max_reqs, max_steps, top_k, device)
    upstream_dl, _ = _make_draft_logits(max_reqs, max_steps, vocab, device)
    upstream_tokens = torch.full((num_reqs, max_steps), -1, dtype=torch.int64, device=device)
    upstream_sampler.sample(
        torch.randint(0, vocab, (num_reqs, max_steps, top_k), dtype=torch.int64, device=device),
        torch.randn((num_reqs, max_steps, top_k, top_k), dtype=torch.float32, device=device),
        num_reqs,
        sample_pos[: num_reqs * max_steps],
        torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(max_steps),
        temperature,
        seeds,
        upstream_tokens,
        upstream_dl,
        use_fp64=False,
    )
    for k_steps, offset in ((1, 1), (2, 0), (3, 1), (5, 0), (max_steps, 1)):
        _run_step(k_steps, offset=offset)
    torch.npu.synchronize()
    assert len(_selector_walk_kernel_ascend.device_caches[device_id][0]) == walk_cache_before
    assert len(_cache_draft_logits_kernel_ascend.device_caches[device_id][0]) == cache_cache_before


@pytest.mark.parametrize("float_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("int_dtype", [torch.int32])
def test_narrowed_mixed_dtypes_exact_match(float_dtype: torch.dtype, int_dtype: torch.dtype):
    """Declared fp16/bf16 score/logits and int32 token/cache dtypes must match golden bit-for-bit."""
    device = torch.device("npu")
    max_reqs, num_reqs, max_steps, top_k, vocab = 4, 3, 5, 3, 128
    draft_tokens = torch.full((max_reqs, max_steps), -1, dtype=int_dtype, device=device)
    realized_scores = torch.full((max_reqs, max_steps, top_k), -9.0, dtype=float_dtype, device=device)
    cached_ids = torch.zeros((max_reqs, max_steps, top_k), dtype=int_dtype, device=device)
    draft_logits = torch.full((max_reqs, max_steps, vocab), -float("inf"), dtype=float_dtype, device=device)
    ref_tokens = draft_tokens.cpu().clone()
    ref_realized = realized_scores.cpu().clone()
    ref_cached = cached_ids.cpu().clone()
    ref_logits = draft_logits.cpu().clone()

    temperature = torch.zeros(max_reqs, dtype=float_dtype, device=device)
    seeds = torch.arange(max_reqs, dtype=torch.int64, device=device)
    sample_pos = torch.arange(max_reqs * max_steps, dtype=int_dtype, device=device) + 10
    gen = torch.Generator().manual_seed(71)

    for pass_idx, active_k in enumerate((max_steps, 2)):
        base = pass_idx * 41 + 1
        cands_cpu = (
            torch.arange(base, base + num_reqs * active_k * top_k, dtype=torch.int64)
            .remainder(vocab)
            .view(num_reqs, active_k, top_k)
        )
        scores_cpu = torch.randn((num_reqs, active_k, top_k, top_k), generator=gen, dtype=torch.float32).to(float_dtype)
        idx_map_cpu = torch.tensor([0, 2, -1], dtype=int_dtype).repeat_interleave(active_k)

        sample_dflash_candidates(
            candidate_ids=cands_cpu.to(device),
            scores=scores_cpu.to(device),
            sample_pos=sample_pos,
            idx_mapping=idx_map_cpu.to(device),
            temperature=temperature,
            seeds=seeds,
            draft_tokens=draft_tokens,
            realized_scores=realized_scores,
            num_reqs=num_reqs,
            num_steps=active_k,
            top_k=top_k,
            cached_candidate_ids=cached_ids,
            cache_steps=max_steps,
            draft_logits=draft_logits,
            use_fp64=False,
        )
        _golden_greedy_walk_and_cache(
            cands_cpu,
            scores_cpu,
            idx_map_cpu,
            ref_tokens,
            ref_realized,
            ref_logits,
            ref_cached,
            None,
            num_reqs,
            active_k,
        )
        assert torch.equal(draft_tokens.cpu(), ref_tokens)
        assert torch.equal(realized_scores.cpu(), ref_realized)
        assert torch.equal(draft_logits.cpu(), ref_logits)
        assert torch.equal(cached_ids.cpu(), ref_cached)
