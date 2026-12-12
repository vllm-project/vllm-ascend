# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 native wrappers against independent CPU references on real model shapes."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hy_v4_flash import cache, ihc, indexpool_ops, moe, rope, vocab

pytestmark = [
    pytest.mark.skipif(not HAS_TRITON or not is_950(), reason="requires Ascend 950 Triton support"),
    pytest.mark.e2e_coverage(
        arch="moe", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="BF16", graph_mode="eager"
    ),
]


def _check(actual, expected):
    bf16 = actual.dtype == torch.bfloat16
    actual, expected = actual.cpu().float(), expected.float()
    error = (actual - expected).abs()
    rtol, atol, limit = (2**-6, 2**-6, 1.0) if bf16 else (2**-10, 2**-16, 0.01)
    assert torch.isfinite(actual).all()
    assert ((error <= atol + rtol * expected.abs()).float().mean().item()) >= 0.99
    assert error.max().item() <= limit


@pytest.mark.parametrize(
    "tokens,prefill,axes,normalize",
    [
        (1, False, 0, False),
        (48, False, 3, False),
        (96, False, 1, True),
        (256, True, 3, True),
        (512, True, 3, False),
        (512, True, 3, True),
        (1024, True, 0, False),
    ],
)
@torch.inference_mode()
def test_c8_writer_preserves_bytes_and_unselected_slots(tokens, prefill, axes, normalize):
    torch.manual_seed(1024)
    slots = torch.arange(tokens, 0, -1, dtype=torch.int64)
    slots[-1] = -1
    actual = torch.full((tokens + 2, 1000), 165, dtype=torch.uint8, device="npu")
    expected = actual.cpu()
    latent = torch.randint(-30, 31, (tokens, 512)).to(torch.float8_e4m3fn)
    rotary = torch.randn(tokens, 64).bfloat16()
    scales = torch.tensor([0.125, 0.5, 1.0, 2.0]).expand(tokens, -1).contiguous()
    keys = torch.randn(tokens, 128).bfloat16() if axes else None
    positions = torch.arange(tokens, dtype=torch.int64) + 133000
    if axes == 3:
        positions = torch.stack((positions, positions + 17, positions + 29))
    norm = (torch.randn(128).bfloat16(), torch.rand(tokens)) if normalize else None
    for repeat in range(2):
        rotary = (rotary.float() + repeat * 0.125).bfloat16()
        packed = torch.zeros(tokens, 1000, dtype=torch.uint8)
        packed[:, :512] = latent.view(torch.uint8)
        packed[:, 512:640] = rotary.view(torch.uint8)
        packed[:, 640:656] = scales.view(torch.uint8)
        golden_keys = keys
        if axes:
            if norm is not None:
                golden_keys = ((keys.float() * norm[1][:, None]) * norm[0].float()).bfloat16()
            packed[:, 656:912] = golden_keys.view(torch.uint8)
            coords = positions.T.contiguous() if axes == 3 else positions[:, None].expand(-1, 3).contiguous()
            packed[:, 912:936] = coords.view(torch.uint8)
        valid = slots >= 0
        expected[slots[valid]] = packed[valid]
        normalized = cache.write_c8_rows(
            actual,
            slots.npu(),
            latent.npu(),
            rotary.npu(),
            scales.npu(),
            keys.npu() if keys is not None else None,
            positions.npu() if axes else None,
            prefill=prefill,
            index_norm=tuple(x.npu() for x in norm) if norm is not None else None,
        )
        assert torch.equal(actual.cpu(), expected)
        if normalize:
            assert torch.equal(normalized.cpu(), golden_keys)
        else:
            assert normalized is None


@pytest.mark.parametrize("queries,heads,candidates", [(6, 4, 2048), (48, 8, 512), (96, 16, 33)])
@torch.inference_mode()
def test_c8_qk_and_compaction_match_independent_page_reference(queries, heads, candidates):
    torch.manual_seed(1024)
    page_size, count = 64, 256
    latent = torch.randint(-16, 17, (count, 512)).to(torch.float8_e4m3fn)
    rotary = torch.randn(count, 64).bfloat16()
    scales = torch.tensor([0.125, 0.25, 0.5, 1.0]).expand(count, -1).contiguous()
    packed = torch.zeros(count, 1000, dtype=torch.uint8)
    packed[:, :512] = latent.view(torch.uint8)
    packed[:, 512:640] = rotary.view(torch.uint8)
    packed[:, 640:656] = scales.view(torch.uint8)
    table = torch.tensor([3, 1, 0, 2], dtype=torch.int32)
    positions = torch.randint(count, (queries, candidates))
    positions[:, ::7] = -1
    positions[0] = -1
    query = torch.randn(queries, heads, 576).bfloat16()
    physical = table[positions.clamp_min(0) // page_size].long() * page_size + positions.clamp_min(0) % page_size
    decoded = torch.cat((latent.float() * scales.repeat_interleave(128, -1), rotary.float()), -1)
    selected = decoded[physical].masked_fill((positions < 0)[..., None], 0)
    args = (packed.npu(), table.npu(), page_size, positions.npu())
    scores, values = cache.gather_c8_qk(query.npu(), *args)
    _check(scores, torch.einsum("qhd,qkd->qhk", query.float(), selected))
    assert torch.equal(values.cpu(), selected[..., :512])
    output = cache.empty_packed_c8_rows(queries, candidates, torch.device("npu"))
    for logical in (positions, positions.flip(-1)):
        result = cache.gather_compact_c8_packed_rows(*args[:3], logical.npu(), output=output)
        assert result.values.data_ptr() == output.values.data_ptr()
        assert result.mask.data_ptr() == output.mask.data_ptr()
        order = torch.argsort((logical < 0).int(), stable=True)
        ordered = logical.gather(1, order)
        physical = table[ordered.clamp_min(0) // page_size].long() * page_size + ordered.clamp_min(0) % page_size
        expected = decoded[physical].masked_fill((ordered < 0)[..., None], 0).bfloat16()
        assert torch.equal(result.values.cpu(), expected)
        assert torch.equal(result.mask.cpu(), (ordered < 0)[:, None, None])


@pytest.mark.parametrize("batch", [1, 8, 16, 32, 129])
@torch.inference_mode()
def test_paged_indexer_metadata_matches_causal_reference(batch):
    queries, budget, ratio, sentinel = 6, 511, 4, 40000
    positions = torch.tensor([-1, 0, 3, 2043, 2044, 2048, 133119])
    visible = positions[torch.arange(batch * queries).reshape(batch, queries) % positions.numel()]
    # Non-unit column stride and different query padding per request.
    storage = torch.full((batch, queries * 2), -99, dtype=torch.int64)
    storage[:, ::2] = visible
    visible_npu = storage.npu()[:, ::2]
    groups = torch.arange(budget - 1, -1, -1, dtype=torch.int32).repeat(batch, queries, 1)
    groups[..., ::11] = -1
    groups[..., 1] = sentinel
    lengths, residual = indexpool_ops.paged_indexer_lengths(visible_npu)
    right = torch.where(visible >= 0, visible + queries - 1 - torch.arange(queries), 0).amax(-1)
    assert torch.equal(lengths.cpu(), (right // ratio).clamp_min(512).int())
    assert torch.equal(residual.cpu(), (right % ratio).int())
    actual = indexpool_ops.paged_indexer_candidates(groups.npu(), visible_npu, sentinel)
    expected = torch.full((batch, queries, (budget + 1) * ratio), -1, dtype=torch.int64)
    for b in range(batch):
        for q in range(queries):
            position = int(visible[b, q])
            cutoff = position // ratio
            if cutoff <= budget:
                expected[b, q, : max(0, position + 1)] = torch.arange(max(0, position + 1))
            else:
                ids = groups[b, q].long()
                ordered = ids.masked_fill((ids < 0) | (ids >= cutoff), sentinel).sort().values
                history = ordered[:, None] * ratio + torch.arange(ratio)
                history[ordered == sentinel] = -1
                expected[b, q, : budget * ratio] = history.flatten()
                tail = cutoff * ratio + torch.arange(ratio)
                expected[b, q, -ratio:] = tail.masked_fill(tail > position, -1)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("tokens", [1, 48, 96, 192])
@torch.inference_mode()
def test_ihc_decode_fusions_match_fp32_rounding_reference(tokens):
    torch.manual_seed(1024)
    hidden = torch.randn(tokens, 4, 3072).bfloat16()
    mixes = torch.randn(tokens, 24)
    inverse = torch.rand(tokens, 1)
    scales, bias = torch.randn(2), torch.randn(8)
    magnitude, epsilon = 2.0, 1e-5
    pre = torch.sigmoid((mixes[:, :4] * inverse) * scales[0] + bias[:4])
    post = torch.sigmoid((mixes[:, 4:8] * inverse) * scales[1] + bias[4:]) * magnitude + epsilon
    expected = ((pre + epsilon)[..., None] * hidden.float()).sum(1).bfloat16()
    hidden_npu = hidden.npu()
    actual, gates = ihc.fused_ihc_pre_tail(
        hidden_npu, mixes.npu(), inverse.npu(), scales.npu(), bias.npu(), magnitude, epsilon
    )
    _check(actual, expected)
    _check(gates, post)
    residual = torch.randn_like(hidden)
    output = ihc.fused_ihc_post(actual, residual.npu(), gates)
    _check(output, (residual.float() + post[..., None] * expected.float()[:, None]).bfloat16())
    assert torch.equal(hidden_npu.cpu(), hidden)


@pytest.mark.parametrize("tokens", [1, 48, 96])
@torch.inference_mode()
def test_first_ihc_handles_padding_tokens_and_strided_hidden(tokens):
    torch.manual_seed(1024)
    embedding = torch.randn(tokens, 3072).bfloat16()
    ids = torch.tensor([-1, 0, 7, 8, 9])[torch.arange(tokens) % 5]
    gates = torch.randn(9, 8)
    gates[-1].zero_()
    mapped = ids.masked_fill((ids < 0) | (ids >= 8), 8)
    reduced, post = ihc.first_ihc_pre(embedding.npu(), ids.npu(), gates.npu())
    expected = torch.zeros_like(embedding, dtype=torch.float32)
    for channel in range(4):
        expected += embedding.float() * gates[mapped, channel, None]
    _check(reduced, expected.bfloat16())
    assert torch.equal(post.cpu(), gates[mapped, 4:])
    hidden = torch.randn(tokens, 6144, device="npu", dtype=torch.bfloat16)[:, ::2]
    output = ihc.first_ihc_post(hidden, embedding.npu(), post)
    golden = embedding.float()[:, None] + hidden.cpu().float()[:, None] * gates[mapped, 4:, None]
    _check(output, golden.bfloat16())


@pytest.mark.parametrize("tokens,heads", [(1, 4), (48, 32), (96, 128)])
@torch.inference_mode()
def test_rope_packing_preserves_projection_views(tokens, heads):
    torch.manual_seed(1024)
    query_storage = torch.randn(tokens, heads, 128, device="npu", dtype=torch.bfloat16)
    key_storage = torch.randn(tokens, 576, device="npu", dtype=torch.bfloat16)
    query, key = query_storage[..., 64:], key_storage[:, 512:]
    original_q, original_k = query_storage.clone(), key_storage.clone()
    if query.is_contiguous() or key.is_contiguous():
        assert rope.pack_decode_rotary_inputs(query, key) is None
    else:
        packed_query, packed_key = rope.pack_decode_rotary_inputs(query, key)
        assert torch.equal(packed_query.cpu(), query.cpu().flatten(1))
        assert torch.equal(packed_key.cpu(), key.cpu())
    assert torch.equal(query_storage, original_q)
    assert torch.equal(key_storage, original_k)
    even, odd = query.float()[..., ::2], query.float()[..., 1::2]
    cos, sin = torch.randn(tokens, 1, 32, device="npu"), torch.randn(tokens, 1, 32, device="npu")
    packed, packed_cos, packed_sin = rope.pack_rope_inputs(even, odd, cos, sin)
    assert torch.equal(packed.cpu(), torch.cat((even.cpu(), odd.cpu()), -1))
    assert torch.equal(packed_cos.cpu(), cos.cpu().repeat(1, 1, 2).reshape(tokens, 1, 1, 64))
    assert torch.equal(packed_sin.cpu(), sin.cpu().repeat(1, 1, 2).reshape(tokens, 1, 1, 64))


@pytest.mark.parametrize("rows", [1, 48, 96, 513])
@torch.inference_mode()
def test_vocab_and_local_expert_masks_match_shard_boundaries(rows):
    shard = SimpleNamespace(
        org_vocab_start_index=100,
        org_vocab_end_index=200,
        num_org_vocab_padding=28,
        added_vocab_start_index=1000,
        added_vocab_end_index=1008,
    )
    ids = torch.tensor([-1, 99, 100, 199, 200, 999, 1000, 1007, 1008], dtype=torch.int64)
    ids = ids[torch.arange(rows) % ids.numel()]
    valid_org, valid_added = (ids >= 100) & (ids < 200), (ids >= 1000) & (ids < 1008)
    for padding in (None, 256):
        index, mask = vocab.vocab_indices(ids.npu(), shard, padding_index=padding)
        expected = torch.where(valid_org, ids - 100, ids - 1000 + 128)
        expected[~(valid_org | valid_added)] = 0 if padding is None else padding
        assert torch.equal(index.cpu().long(), expected)
        assert index.dtype == (torch.int64 if padding is None else torch.int32)
        if padding is None:
            assert torch.equal(mask.cpu(), ~(valid_org | valid_added))
        else:
            assert mask is None
    expert_map = torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32)
    experts = torch.arange(rows * 8).reshape(rows, 8) % 16 - 8
    weights = torch.linspace(-1, 1, rows * 8).reshape(rows, 8)
    expected_weights = weights * (expert_map[experts.remainder(8)] != -1)
    actual = moe.mask_local_experts(expert_map.npu(), experts.npu(), weights.npu(), dtype=torch.bfloat16)
    assert torch.equal(actual.cpu(), expected_weights.bfloat16())
