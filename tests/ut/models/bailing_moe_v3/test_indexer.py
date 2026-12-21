# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode

import vllm_ascend.models.bailing_moe_v3.indexer as csa
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.models.bailing_moe_v3 import use_ling_dspark_graph
from vllm_ascend.models.bailing_moe_v3.attention import (
    BailingSFAMetadataBuilder,
    _gather_csa_decode,
    _get_indexer_max_seq_len,
)
from vllm_ascend.models.bailing_moe_v3.indexer import (
    AscendLingCSAIndexer,
    _groups,
    _quantize,
    _rotate,
    csa_block_scores,
    csa_select_tokens,
    pool_csa_keys,
)

HEAD_DIM = 128
ROPE_DIM = 64
RATIO = 4
RAW_DIM = 2 * HEAD_DIM + ROPE_DIM


def test_dspark_capture_is_limited_to_ling_verification(monkeypatch):
    spec = SimpleNamespace(
        method="dspark",
        draft_model_config=SimpleNamespace(architectures=["LingV3ForCausalLMDSparkMLA"]),
        enforce_eager=True,
        num_speculative_tokens=5,
    )
    config = SimpleNamespace(
        use_v2_model_runner=True,
        model_config=SimpleNamespace(
            architecture="BailingMoeV3ForCausalLM", enforce_eager=False, max_model_len=1_048_576
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        speculative_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, cudagraph_capture_sizes=[6]),
    )
    builder = BailingSFAMetadataBuilder.__new__(BailingSFAMetadataBuilder)
    builder.vllm_config = config
    meta = SimpleNamespace(
        num_input_tokens=6,
        max_query_len=6,
        query_start_loc_cpu=torch.tensor([0, 6]),
        block_table=torch.empty((1, 1639)),
        block_size=640,
        indexer_max_seq_len=6,
        prefill_gather_pages=1,
    )
    monkeypatch.setattr(AscendSFAMetadataBuilder, "build_for_cudagraph_capture", lambda self, common: meta)
    common = SimpleNamespace(num_reqs=2)
    assert builder.build_for_cudagraph_capture(common).indexer_max_seq_len == 6
    config.speculative_config = spec
    with pytest.raises(ValueError, match="verification block"):
        builder.build_for_cudagraph_capture(common)
    common.num_reqs = 1
    captured = builder.build_for_cudagraph_capture(common)
    assert captured.dspark_graph and captured.indexer_max_seq_len == 1_048_576
    assert captured.prefill_gather_pages is None
    spec.enforce_eager = False
    # The draft manager builds its own 5*B plan. The target only needs 6*B.
    assert not use_ling_dspark_graph(config)
    config.compilation_config.cudagraph_capture_sizes = list(range(6, 97, 6))
    for requests in range(1, 17):
        common.num_reqs = requests
        meta.block_table = torch.empty((requests, 1639))
        for width in (1, 6):
            meta.num_input_tokens = requests * width
            meta.max_query_len = width
            meta.query_start_loc_cpu = torch.arange(requests + 1) * width
            captured = builder.build_for_cudagraph_capture(common)
            assert captured.dspark_graph and captured.indexer_max_seq_len == 1_048_576
            assert captured.prefill_gather_pages is None
    meta.query_start_loc_cpu[2] -= 1
    with pytest.raises(ValueError, match="verification block"):
        builder.build_for_cudagraph_capture(common)
    meta.query_start_loc_cpu[2] += 1
    meta.block_table = meta.block_table[:, :-1]
    with pytest.raises(ValueError, match="full KV table"):
        builder.build_for_cudagraph_capture(common)
    config.model_config.architecture = "OtherModel"
    assert not use_ling_dspark_graph(config)
    config.model_config.architecture = "BailingMoeV3ForCausalLM"
    spec.num_speculative_tokens = 4
    assert not use_ling_dspark_graph(config)


def _reference_quantize(x):
    # Use a butterfly transform, then the CPU E4M3 cast as the rounding oracle.
    y = x.float()
    stride = 1
    while stride < HEAD_DIM:
        left, right = y.reshape(-1, 2, stride).unbind(1)
        y = torch.stack((left + right, left - right), dim=1)
        stride *= 2
    y = (y.reshape_as(x) * HEAD_DIM**-0.5).bfloat16().float()
    amax = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.log2(amax / torch.finfo(torch.float8_e4m3fn).max).ceil())
    return ((y / scale).to(torch.float8_e4m3fn).float() * scale).bfloat16()


@pytest.mark.parametrize("shape", [(6, HEAD_DIM), (6, 3, HEAD_DIM)])
def test_quantize_uses_independent_power_of_two_scales(shape):
    hadamard = torch.tensor(
        [[(-1) ** (i & j).bit_count() for j in range(HEAD_DIM)] for i in range(HEAD_DIM)], dtype=torch.float32
    )
    rng = torch.Generator().manual_seed(7)
    x = torch.randint(-63, 64, shape, generator=rng).bfloat16()
    # Vary the range between adjacent heads and exercise both zero and subnormal values.
    rows = x.view(-1, HEAD_DIM)
    rows[0].zero_()
    rows[1] *= 2**-28
    rows[2] *= 2**10
    expected = _reference_quantize(x)
    torch.testing.assert_close(_quantize(x, hadamard), expected, rtol=0, atol=0)


def test_quantize_exact_scale_boundary_and_subnormal_ties():
    # Cancel the rotation to exercise the E4M3 scale change just above 448.
    rotation = torch.eye(HEAD_DIM) * HEAD_DIM**0.5
    x = torch.zeros(3, HEAD_DIM, dtype=torch.bfloat16)
    x[:, 0] = torch.tensor([446, 448, 450])
    x[:, 1:5] = torch.tensor([2**-9, -(2**-9), 3 * 2**-9, 2**-10])
    result = _quantize(x, rotation)
    expected = x.clone()
    expected[:, 0] = 448
    expected[:, 4] = 0
    expected[2, 1:4] = torch.tensor([0, 0, 4 * 2**-9])
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(5, HEAD_DIM), (5, 3, HEAD_DIM)])
@pytest.mark.parametrize("interleave", [False, True])
def test_rotate_outputs_split_halves_and_preserves_non_rotary_channels(shape, interleave):
    rng = torch.Generator().manual_seed(43)
    x = torch.randn(shape, generator=rng).bfloat16()
    angles = torch.randn(shape[0], ROPE_DIM // 2, generator=rng)
    cos, sin = angles.cos(), angles.sin()
    rotary = x[..., :ROPE_DIM].float()
    if interleave:
        real, imag = rotary[..., ::2], rotary[..., 1::2]
    else:
        real, imag = rotary.chunk(2, dim=-1)
    phase = torch.complex(cos, sin)
    if x.ndim == 3:
        phase = phase.unsqueeze(1)
    rotated = torch.complex(real, imag) * phase
    expected = torch.cat((rotated.real, rotated.imag, x[..., ROPE_DIM:].float()), dim=-1).bfloat16()
    torch.testing.assert_close(_rotate(x, cos, sin, interleave), expected, rtol=0, atol=0)


@pytest.mark.parametrize("padding", [0, 3])
def test_groups_complete_private_tails_across_chunk_and_request_boundaries(padding):
    # A decode completes a group, a chunk completes two groups, a fresh
    # prompt ends on a boundary, and a short decode only extends its tail.
    prefix = [7, 5, 0, 1]
    lengths = [8, 14, 8, 2]
    pages = torch.tensor([3, 1, 5, 2], dtype=torch.int32)
    tail = torch.full((6, RATIO + 2, RAW_DIM), float("nan"))[:, :RATIO]
    assert not tail.is_contiguous()
    sequences = torch.arange(sum(lengths) * RAW_DIM, dtype=torch.float32).reshape(-1, RAW_DIM).split(lengths)
    chunks, positions, starts = [], [], [0]
    complete = {}
    expected_rows = []
    for seq, start, page in zip(sequences, prefix, pages.tolist()):
        # Reference the full sequences directly, including tokens preceding this call.
        partial = start % RATIO
        tail[page, :partial] = seq[start - partial : start]
        chunks.append(seq[start:])
        for pos in range(start, len(seq)):
            if (pos + 1) % RATIO == 0:
                complete[len(positions)] = seq[pos + 1 - RATIO : pos + 1]
            positions.append(pos)
            in_tail = pos >= len(seq) - len(seq) % RATIO
            expected_rows.append(page * RATIO + pos % RATIO if in_tail else -1)
        starts.append(len(positions))

    raw = torch.cat([*chunks, torch.zeros(padding, RAW_DIM)])
    metadata = SimpleNamespace(
        positions=torch.tensor(positions + [0] * padding, dtype=torch.int64),
        cum_query_lens=torch.tensor(starts[1:], dtype=torch.int64),
        query_start_loc=torch.tensor(starts, dtype=torch.int32),
        raw_seq_lens=torch.tensor(lengths, dtype=torch.int32),
    )
    groups, tail_rows = _groups(raw, tail, pages, metadata, RATIO)
    assert groups.shape == (len(raw), RATIO, RAW_DIM)
    for row, expected in complete.items():
        torch.testing.assert_close(groups[row], expected, rtol=0, atol=0)
    assert tail_rows.tolist() == expected_rows + [-1] * padding


@pytest.mark.parametrize("prefix", range(8, 12))
@pytest.mark.parametrize("accepted", range(1, 7))
def test_dspark_retry_recovers_committed_pool_after_wrap(prefix, accepted):
    lookahead = 5
    capacity = RATIO + lookahead
    tail = torch.full((3, capacity + 2, RAW_DIM), float("nan"))[:, :capacity]

    def run(start, raw):
        end = start + len(raw)
        metadata = SimpleNamespace(
            positions=torch.arange(start, end),
            cum_query_lens=torch.tensor([len(raw)]),
            query_start_loc=torch.tensor([0, len(raw)]),
            raw_seq_lens=torch.tensor([end]),
        )
        groups, rows = _groups(raw, tail, torch.tensor([2]), metadata, RATIO)
        valid = rows >= 0
        slots = rows[valid]
        assert slots.unique().numel() == slots.numel()
        tail[slots // capacity, slots % capacity] = raw[valid]
        return groups

    reference = torch.randn(prefix + accepted + RATIO, RAW_DIM)
    run(0, reference[:prefix])
    verify = torch.randn(1 + lookahead, RAW_DIM)
    verify[:accepted] = reference[prefix : prefix + accepted]
    run(prefix, verify)
    # Rejected rows deliberately differ from their replacement tokens.
    retry = prefix + accepted
    groups = run(retry, reference[retry:])
    boundary = RATIO - 1 - retry % RATIO
    end = retry + boundary + 1
    torch.testing.assert_close(groups[boundary], reference[end - RATIO : end], rtol=0, atol=0)


@pytest.mark.parametrize(
    "capture,query_len,upper,expected",
    [
        (False, 4096, [20480 + 4096, 8192, 524288], 24576),  # Ignore the padding row.
        (True, 4096, [24576, 8192], 524288),
        (False, 1, [24576, 8192], 524288),
        (False, 4096, None, 524288),
        (False, 4096, [8192], 524288),
        (False, 4096, [0, 0], 524288),
        (False, 4096, [525312, 8192], 524288),
    ],
)
def test_indexer_prefill_bound(capture, query_len, upper, expected):
    common = SimpleNamespace(
        max_seq_len=524288,
        max_query_len=query_len,
        num_reqs=2,
        seq_lens_cpu_upper_bound=None if upper is None else torch.tensor(upper, dtype=torch.int32),
    )
    assert _get_indexer_max_seq_len(common, graph_capture=capture) == expected


def test_bounded_scores_match_full_block_table_in_mixed_prefill(monkeypatch):
    # A decode completes the first pool on page six. Two chunks cross the
    # 2048-token selection budget and a 640-token page boundary, respectively.
    positions = torch.cat([torch.tensor([3203]), torch.arange(2046, 2053), torch.arange(2558, 2565)])
    table = torch.arange(1, 25, dtype=torch.int32).view(3, 8)
    metadata = SimpleNamespace(positions=positions, block_table=table)
    attn = SimpleNamespace(
        indexer_max_seq_len=524288,
        query_start_loc_cpu=torch.tensor([0, 1, 8, 15], dtype=torch.int32),
        max_seq_len=524288,
        max_query_len=7,
        num_reqs=3,
        seq_lens_cpu_upper_bound=torch.tensor([3204, 2053, 2565], dtype=torch.int32),
    )
    indexer = SimpleNamespace(
        ratio=RATIO, head_dim=HEAD_DIM, topk_tokens=2048, topk_output_width=2051, indexer=SimpleNamespace(n_heads=32)
    )
    rng = torch.Generator().manual_seed(31)
    cache = torch.randint(-2, 3, (25, 640 // RATIO, HEAD_DIM), generator=rng).bfloat16()
    query = torch.randint(-2, 3, (len(positions), 32, HEAD_DIM), generator=rng).bfloat16()
    weights = torch.ones(len(positions), 32)
    # The last visible group must win even when the bound is barely into a page.
    query[0].fill_(1)
    cache[table[0, 5], 0].fill_(8)
    expected = AscendLingCSAIndexer._score(indexer, query, weights, cache, metadata, attn)
    attn.indexer_max_seq_len = _get_indexer_max_seq_len(attn, graph_capture=False)
    assert attn.indexer_max_seq_len == 3204
    # Force two query rows per tile, including a partial tile at the end.
    monkeypatch.setattr(csa, "_MAX_PREFILL_DOT_ELEMENTS", 2 * 32 * 6 * 160)
    actual = AscendLingCSAIndexer._score(indexer, query, weights, cache, metadata, attn)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[0, 2044:2048].tolist() == [3200, 3201, 3202, 3203]


@pytest.mark.parametrize("page_size", [32, 160])
def test_dspark_long_graph_selects_only_completed_groups_across_pages(page_size):
    # Both page sizes start a fresh page here, beyond 80K tokens and 16K groups.
    boundary = 82_560
    bound = 92_160
    pages = bound // (RATIO * page_size)
    table = torch.arange(pages, 0, -1, dtype=torch.int32).unsqueeze(0)
    positions = torch.arange(boundary, boundary + 6)
    metadata = SimpleNamespace(positions=positions, block_table=table)
    attn = SimpleNamespace(
        dspark_graph=True,
        max_query_len=6,
        indexer_max_seq_len=bound,
        query_start_loc_cpu=torch.tensor([0, 6], dtype=torch.int32),
    )
    # A single active head suffices to exercise the full page and TopK widths.
    indexer = SimpleNamespace(
        ratio=RATIO, head_dim=HEAD_DIM, topk_tokens=2048, topk_output_width=2051, indexer=SimpleNamespace(n_heads=1)
    )
    q = torch.zeros(6, 1, HEAD_DIM, dtype=torch.bfloat16)
    q[:, 0, 0] = 1
    weights = torch.ones(6, 1)
    cache = torch.zeros(pages + 1, page_size, 1, HEAD_DIM, dtype=torch.bfloat16)
    page = boundary // (RATIO * page_size)
    cache[table[0, page - 1], -1, 0, 0] = 2
    # Stale rows and unused pages would beat both winners without causal masking.
    cache[table[0, page:].long(), :, 0, 0] = 100
    cache[table[0, page], 0, 0, 0] = 4
    selected = AscendLingCSAIndexer._score(indexer, q, weights, cache, metadata, attn)
    assert selected.shape == (6, 2051)
    for row, visible in zip(selected, (positions + 1).tolist()):
        # The second winner displaces an early tied group only on its fourth token.
        prefix = 2044 if visible < boundary + RATIO else 2040
        expected = list(range(prefix)) + list(range(boundary - RATIO, visible))
        assert row.tolist() == expected + [-1] * (2051 - len(expected))

    # The shorter table covers this step, but cannot support every replay in the bucket.
    metadata.block_table = table[:, :-1]
    with pytest.raises(ValueError, match="indexer block table"):
        AscendLingCSAIndexer._score(indexer, q, weights, cache, metadata, attn)


def test_tiled_decode_keeps_the_same_topk_at_each_request_boundary(monkeypatch):
    table = torch.arange(1, 26, dtype=torch.int32).view(5, 5)
    metadata = SimpleNamespace(
        positions=torch.tensor([4, 2047, 2051, 2870, 3199]),
        block_table=table,
    )
    attn = SimpleNamespace(max_query_len=1)
    indexer = SimpleNamespace(ratio=4, head_dim=128, topk_tokens=2048)
    rng = torch.Generator().manual_seed(61)
    cache = torch.randint(-4, 4, (26, 160, 1, 128), generator=rng).bfloat16()
    query = torch.randint(-4, 4, (5, 32, 128), generator=rng).bfloat16()
    weights = torch.ones(5, 32)
    expected = AscendLingCSAIndexer._score(indexer, query, weights, cache, metadata, attn)
    monkeypatch.setattr(csa, "_MAX_DECODE_KEY_ELEMENTS", 2 * 5 * 160 * 128)
    actual = AscendLingCSAIndexer._score(indexer, query, weights, cache, metadata, attn)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("width", [1, 6])
def test_dspark_graph_reuses_only_the_owning_requests_visible_pages(monkeypatch, width):
    # Exercise a partial last page and a partial final request tile. The
    # cache past each live prefix contains stale or out-of-range page IDs.
    requests, page_size, dim, heads = 5, 4, 8, 2
    capacity = 59
    groups = math.ceil(capacity / RATIO)
    table = torch.tensor(
        [[1, 99, -1, 8], [2, 3, 4, 5], [6, 7, 8, -1], [9, 10, 11, 12], [-1, 99, -1, 99]], dtype=torch.int32
    )
    lengths = torch.tensor([12, 52, 39, capacity, 0], dtype=torch.int32)
    ends = lengths.clamp_min(width).long()
    positions = (ends[:, None] - width + torch.arange(width)).flatten()
    metadata = SimpleNamespace(positions=positions, raw_seq_lens=lengths, block_table=table)
    attn = SimpleNamespace(dspark_graph=True, max_query_len=width, indexer_max_seq_len=capacity)
    indexer = SimpleNamespace(ratio=RATIO, topk_tokens=8)
    rng = torch.Generator().manual_seed(63)
    cache = torch.randint(-4, 5, (13, page_size, 1, dim), generator=rng).bfloat16()
    q = torch.randint(-4, 5, (requests * width, heads, dim), generator=rng).bfloat16()
    weights = torch.randint(-2, 3, (requests * width, heads), generator=rng).float()
    monkeypatch.setattr(csa, "_MAX_DECODE_KEY_ELEMENTS", 2 * groups * max(dim, width * heads))
    for _ in range(2):
        selected = AscendLingCSAIndexer._score(indexer, q, weights, cache, metadata, attn)
        for row in range(requests * width):
            request = row // width
            visible = min(int(positions[row]) + 1, int(lengths[request]))
            size = visible // RATIO
            pages = table[request, : math.ceil(size / page_size)].long()
            bank = cache[pages].reshape(-1, dim)[:size]
            scores = csa_block_scores(q[row : row + 1], bank, weights[row : row + 1])
            expected = csa_select_tokens(scores, torch.tensor([visible]), RATIO, 8)
            torch.testing.assert_close(selected[row], expected[0], rtol=0, atol=0)
        # Same graph shape, different sequence lengths and physical banks.
        table[[1, 3]] = table[[3, 1]]
        lengths[:4] -= 3
        positions[: 4 * width] -= 3


@pytest.mark.parametrize("width", [1, 6])
def test_dspark_gather_uses_one_page_table_per_request(width):
    page_size = 4
    cache = torch.arange(5 * page_size).view(5, page_size, 1, 1)
    table = torch.tensor([[4, 1], [3, 2], [0, -1], [99, 99]], dtype=torch.int32)
    indices = torch.tensor([0, 3, 4, 7, -1], dtype=torch.int32).expand(4 * width, 1, -1)
    packed, local, ids, lengths = _gather_csa_decode((cache, cache), table, indices)
    assert lengths.tolist() == [4] * (2 * width) + [0] * (2 * width)
    assert (ids[2 * width :] == -1).all()
    for row in range(2 * width):
        expected = [16, 19, 4, 7] if row < width else [12, 15, 8, 11]
        assert packed[0][local[row, 0]].flatten().tolist() == expected


def test_csa_decode_gather_bounds_scratch_for_million_token_page_tables():
    page_size = 128
    backing = torch.arange(5 * page_size * 576, dtype=torch.float32).view(5, -1)
    key, rope = backing.split((page_size * 512, page_size * 64), dim=1)
    cache = (key.view(5, page_size, 1, 512), rope.view(5, page_size, 1, 64))
    table = torch.full((3, 1048576 // page_size), -1, dtype=torch.int32)
    table[0, 0], table[0, -1], table[1, 0] = 3, 4, 2
    selected = torch.full((3, 1, 2051), -1, dtype=torch.int32)
    selected[0, 0, :8] = torch.tensor([0, 1, 2, 3, 1048572, 1048573, 1048574, 1048575])
    selected[1, 0, :3] = torch.arange(3)
    packed, new_table, new_indices, lengths = _gather_csa_decode(cache, table, selected)
    assert lengths.tolist() == [8, 3, 0]
    assert new_table.shape == (3, 17)
    for original, gathered in zip(cache, packed):
        assert gathered.shape[0] == 3 * 17 and gathered.is_contiguous()
        assert gathered.storage_offset() == 0
        for i, n in enumerate(lengths.tolist()):
            torch.testing.assert_close(new_indices[i, 0, :n], torch.arange(n, dtype=torch.int32))
            assert (new_indices[i, 0, n:] == -1).all()
            ids = selected[i, 0, :n].long()
            expected = original[table[i, ids // page_size].long(), ids % page_size]
            torch.testing.assert_close(gathered[new_table[i, 0], :n], expected, rtol=0, atol=0)


def test_csa_pools_each_channel_with_its_learned_gate_and_position_bias():
    keys = torch.tensor([[[0, 0], [4, 8]]], dtype=torch.bfloat16)
    # The first channel favors the second row 6:1. The second favors it 2:3.
    gates = torch.tensor([[[0, math.log(3)], [math.log(3), 0]]])
    bias = torch.tensor([[0, 0], [math.log(2), math.log(2)]])
    pooled = pool_csa_keys(keys, gates, bias)
    expected = torch.tensor([[4 * 6 / 7, 8 * 2 / 5]], dtype=keys.dtype)
    torch.testing.assert_close(pooled, expected, rtol=0, atol=0)


def test_csa_applies_relu_before_signed_head_reduction():
    query = torch.tensor([[[1, 2], [-2, -3]]], dtype=torch.bfloat16)
    keys = torch.tensor([[1, 0], [0, -1]], dtype=torch.bfloat16)
    weights = torch.tensor([[1.0, -2.0]])
    scores = csa_block_scores(query, keys, weights)
    torch.testing.assert_close(scores, torch.tensor([[1.0, -6.0]]))


@pytest.mark.parametrize("blocks", [2, 4], ids=["short", "mixed"])
def test_csa_short_prefix_packs_partial_group_before_padding(blocks):
    lengths = torch.tensor([0, 2, 4, 7])
    logits = torch.zeros(len(lengths), blocks)
    indices = csa_select_tokens(logits, lengths, ratio=4, budget=8)
    assert indices.dtype == torch.int32
    for row, length in zip(indices, lengths.tolist()):
        assert row.tolist() == list(range(length)) + [-1] * (11 - length)


def test_csa_breaks_threshold_ties_by_radix_key_then_group_position():
    logits = torch.tensor([[-0.0, 0.0, 0.0], [-4.0, -2.0, -1.0]])
    indices = csa_select_tokens(logits, torch.tensor([6, 6]), ratio=2, budget=2)
    assert indices.tolist() == [[2, 3, -1], [4, 5, -1]]


def test_csa_switches_to_sparse_selection_only_after_512_complete_groups():
    # Group 512 wins once complete. Group 513 is future or partial throughout.
    # Equal scores must favor the earlier groups, in logical token order.
    lengths = torch.arange(2051, 2056)
    logits = torch.ones(len(lengths), 514)
    logits[:, 512:] = torch.tensor([2.0, 100.0])
    indices = csa_select_tokens(logits, lengths, ratio=4, budget=2048)
    assert indices[0].tolist() == list(range(2051))
    for row, length in zip(indices[1:], lengths[1:].tolist()):
        retained = list(range(2044)) + list(range(2048, length))
        assert row.tolist() == retained + [-1] * (2051 - len(retained))
