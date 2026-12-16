# SPDX-License-Identifier: Apache-2.0

import importlib

import pytest
import torch

from vllm_ascend.utils import enable_custom_op


@pytest.fixture(scope="module", autouse=True)
def _load_ds_sample():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("DS-Sample requires an Ascend NPU")
    if not enable_custom_op():
        pytest.skip("This hardware profile does not enable runtime custom ops")
    importlib.import_module("vllm_ascend.vllm_ascend_C")
    importlib.import_module("vllm_ascend.meta_registration")
    device_name = torch.npu.get_device_name(0).lower()
    if "310p" in device_name or "950" in device_name:
        pytest.skip("DS-Sample direct kernel is currently enabled on 910-series devices")
    torch.npu.set_device(0)


def _ds_sample(
    logits,
    top_k,
    temperatures,
    top_p,
    *,
    uniform=None,
    splits=1,
    seeds=None,
    positions=None,
    expanded_idx_mapping=None,
    rng_draw_index=0,
    rng_stream_id=0,
    is_drafting=False,
    index_params_by_mapping=False,
    top_k_per_row=None,
    out_int64=True,
):
    return torch.ops._C_ascend.ds_sample(
        logits,
        top_k,
        temperatures,
        top_p,
        uniform,
        1024,
        splits,
        seeds,
        positions,
        expanded_idx_mapping,
        rng_draw_index,
        rng_stream_id,
        is_drafting,
        index_params_by_mapping,
        top_k_per_row,
        out_int64,
    )


def _categorical_reference(logits, temperatures, top_p, uniforms, top_k_per_row=None, top_k=64):
    logits_cpu = logits.float().cpu().double()
    temperatures_cpu = temperatures.cpu().double()
    top_p_cpu = top_p.cpu().double()
    uniforms_cpu = uniforms.cpu().double()
    top_k_cpu = top_k_per_row.cpu().tolist() if top_k_per_row is not None else None

    tokens = []
    probs = []
    for row in range(logits_cpu.shape[0]):
        row_k = int(top_k_cpu[row]) if top_k_cpu is not None else top_k
        scaled = logits_cpu[row] / temperatures_cpu[row]
        sorted_values, sorted_indices = torch.sort(scaled, descending=True, stable=True)
        selected_values = sorted_values[:row_k]
        selected_indices = sorted_indices[:row_k]
        selected_probs = torch.softmax(selected_values, dim=-1)
        cdf = torch.cumsum(selected_probs, dim=-1)
        keep = (cdf - selected_probs) < top_p_cpu[row]
        keep[0] = True
        selected_probs = selected_probs * keep
        selected_probs = selected_probs / selected_probs.sum()
        selected_cdf = torch.cumsum(selected_probs, dim=-1)
        sample_idx = int(torch.searchsorted(selected_cdf, uniforms_cpu[row], right=False).clamp(max=row_k - 1))
        tokens.append(int(selected_indices[sample_idx].item()))
        probs.append(float(selected_probs[sample_idx].item()))
    return torch.tensor(tokens, dtype=torch.int64), torch.tensor(probs, dtype=torch.float32)


def _philox4x32_10_uniform_ref(
    seed: int,
    pos: int,
    draw_index: int = 0,
    stream_id: int = 0,
    is_drafting: bool = False,
) -> float:
    mask32 = 0xFFFFFFFF
    seed_u64 = seed & 0xFFFFFFFFFFFFFFFF
    pos_u64 = pos & 0xFFFFFFFFFFFFFFFF
    if is_drafting:
        pos_u64 = (pos_u64 + (1 << 30)) & 0xFFFFFFFFFFFFFFFF
    c0 = pos_u64 & mask32
    c1 = (pos_u64 >> 32) & mask32
    c2 = draw_index & mask32
    c3 = stream_id & mask32
    k0 = seed_u64 & mask32
    k1 = (seed_u64 >> 32) & mask32
    m0, m1 = 0xD2511F53, 0xCD9E8D57
    w0, w1 = 0x9E3779B9, 0xBB67AE85
    for _ in range(10):
        p0 = m0 * c0
        p1 = m1 * c2
        hi0, lo0 = (p0 >> 32) & mask32, p0 & mask32
        hi1, lo1 = (p1 >> 32) & mask32, p1 & mask32
        c0, c1, c2, c3 = (hi1 ^ c1 ^ k0) & mask32, lo1, (hi0 ^ c3 ^ k1) & mask32, lo0
        k0 = (k0 + w0) & mask32
        k1 = (k1 + w1) & mask32
    return float(c0 >> 8) * (1.0 / 16777216.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("top_k", [1, 2, 7, 16, 32, 50, 64, 128, 256, 512])
def test_ds_sample_matches_fp64_reference(dtype, top_k):
    device = torch.device("npu:0")
    batch, vocab = 4, 8192
    torch.manual_seed(20261216 + top_k)
    logits = torch.randn(batch, vocab, dtype=torch.float32, device=device).to(dtype).contiguous()
    temperatures = torch.linspace(0.7, 1.3, batch, dtype=torch.float32, device=device)
    top_p = torch.linspace(0.75, 0.98, batch, dtype=torch.float32, device=device)
    uniforms = torch.linspace(0.013, 0.987, batch, dtype=torch.float32, device=device)
    expected_tokens, expected_probs = _categorical_reference(logits, temperatures, top_p, uniforms, top_k=top_k)

    for splits in (1, 8):
        sampled, sampled_probs = _ds_sample(
            logits, top_k, temperatures, top_p, uniform=uniforms, splits=splits, out_int64=True
        )
        torch.npu.synchronize()
        assert sampled.dtype == torch.int64
        assert torch.equal(sampled.cpu(), expected_tokens)
        torch.testing.assert_close(sampled_probs.cpu(), expected_probs, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ds_sample_philox_equivalence_and_stream_independence(dtype):
    device = torch.device("npu:0")
    batch, vocab, top_k = 16, 4096, 64
    torch.manual_seed(20261220)
    logits = torch.randn(batch, vocab, dtype=torch.float32, device=device).to(dtype).contiguous()
    temperatures = torch.full((batch,), 1.0, dtype=torch.float32, device=device)
    top_p = torch.full((batch,), 0.95, dtype=torch.float32, device=device)
    seeds_list = [(i + 1) * 999983 for i in range(batch)]
    pos_list = [i * 13 + 5 for i in range(batch)]
    seeds = torch.tensor(seeds_list, dtype=torch.int64, device=device)
    positions = torch.tensor(pos_list, dtype=torch.int64, device=device)

    for splits in (1, 8):
        for draw_idx, stream_id, is_drafting in ((0, 0, False), (2, 5, True)):
            u_ref = torch.tensor(
                [
                    _philox4x32_10_uniform_ref(s, p, draw_idx, stream_id, is_drafting)
                    for s, p in zip(seeds_list, pos_list)
                ],
                dtype=torch.float32,
                device=device,
            )
            tok_int, prob_int = _ds_sample(
                logits,
                top_k,
                temperatures,
                top_p,
                seeds=seeds,
                positions=positions,
                rng_draw_index=draw_idx,
                rng_stream_id=stream_id,
                is_drafting=is_drafting,
                splits=splits,
            )
            tok_ext, prob_ext = _ds_sample(
                logits,
                top_k,
                temperatures,
                top_p,
                uniform=u_ref,
                splits=splits,
            )
            torch.npu.synchronize()
            assert torch.equal(tok_int, tok_ext)
            torch.testing.assert_close(prob_int, prob_ext, rtol=0, atol=1e-7)

    # Verify drafting / draw_index / stream_id produce independent RNG streams
    t_base, _ = _ds_sample(logits, top_k, temperatures, top_p, seeds=seeds, positions=positions, splits=1)
    t_draw, _ = _ds_sample(
        logits, top_k, temperatures, top_p, seeds=seeds, positions=positions, rng_draw_index=1, splits=1
    )
    t_stream, _ = _ds_sample(
        logits, top_k, temperatures, top_p, seeds=seeds, positions=positions, rng_stream_id=1, splits=1
    )
    t_draft, _ = _ds_sample(
        logits, top_k, temperatures, top_p, seeds=seeds, positions=positions, is_drafting=True, splits=1
    )
    torch.npu.synchronize()
    assert not torch.equal(t_base, t_draw)
    assert not torch.equal(t_base, t_stream)
    assert not torch.equal(t_base, t_draft)


def test_ds_sample_heterogeneous_topk_and_native_int64_output():
    device = torch.device("npu:0")
    batch, vocab, max_top_k = 6, 2048, 64
    torch.manual_seed(20261217)
    logits = torch.randn(batch, vocab, dtype=torch.float32, device=device).contiguous()
    temperatures = torch.ones(batch, dtype=torch.float32, device=device)
    top_p = torch.ones(batch, dtype=torch.float32, device=device)
    seeds = torch.arange(1, batch + 1, dtype=torch.int64, device=device) * 999983
    positions = torch.arange(batch, dtype=torch.int64, device=device) + 17
    row_top_k = torch.tensor([1, 8, 16, 32, 50, 64], dtype=torch.int32, device=device)

    sampled64, probs = _ds_sample(
        logits,
        max_top_k,
        temperatures,
        top_p,
        seeds=seeds,
        positions=positions,
        top_k_per_row=row_top_k,
        splits=8,
        out_int64=True,
    )
    sampled32, _ = _ds_sample(
        logits,
        max_top_k,
        temperatures,
        top_p,
        seeds=seeds,
        positions=positions,
        top_k_per_row=row_top_k,
        splits=8,
        out_int64=False,
    )
    torch.npu.synchronize()

    assert sampled64.dtype == torch.int64
    assert sampled32.dtype == torch.int32
    assert torch.equal(sampled64.to(torch.int32), sampled32)
    assert torch.all(probs > 0)
    for row, k in enumerate(row_top_k.cpu().tolist()):
        candidates = torch.topk(logits[row], k, largest=True, sorted=True).indices
        assert bool((candidates == sampled64[row]).any().item())


def test_ds_sample_rng_is_batch_permutation_and_split_invariant():
    device = torch.device("npu:0")
    batch, vocab, max_top_k, max_reqs = 16, 16384, 64, 32
    torch.manual_seed(20261218)
    logits = torch.randn(batch, vocab, dtype=torch.float32, device=device).to(torch.bfloat16).contiguous()
    seeds = torch.arange(100, 100 + max_reqs, dtype=torch.int64, device=device) * 999983
    temperatures = torch.linspace(0.6, 1.5, max_reqs, dtype=torch.float32, device=device)
    top_p = torch.linspace(0.75, 0.98, max_reqs, dtype=torch.float32, device=device)
    mapping_values = [(-1 if i == 0 else (i * 7 + 3) % max_reqs) for i in range(batch)]
    mapping = torch.tensor(mapping_values, dtype=torch.int32, device=device)
    positions = torch.arange(batch, dtype=torch.int64, device=device) * 11 + 2
    topk_pool = torch.tensor(([1, 8, 16, 32, 50, 64] * 6)[:max_reqs], dtype=torch.int32, device=device)

    base_tokens, base_probs = _ds_sample(
        logits,
        max_top_k,
        temperatures,
        top_p,
        seeds=seeds,
        positions=positions,
        expanded_idx_mapping=mapping,
        top_k_per_row=topk_pool,
        index_params_by_mapping=True,
        rng_draw_index=3,
        rng_stream_id=7,
        is_drafting=True,
        splits=1,
    )
    split_tokens, split_probs = _ds_sample(
        logits,
        max_top_k,
        temperatures,
        top_p,
        seeds=seeds,
        positions=positions,
        expanded_idx_mapping=mapping,
        top_k_per_row=topk_pool,
        index_params_by_mapping=True,
        rng_draw_index=3,
        rng_stream_id=7,
        is_drafting=True,
        splits=8,
    )
    perm_cpu = torch.randperm(batch)
    perm = perm_cpu.to(device)
    perm_tokens, perm_probs = _ds_sample(
        logits[perm].contiguous(),
        max_top_k,
        temperatures,
        top_p,
        seeds=seeds,
        positions=positions[perm].contiguous(),
        expanded_idx_mapping=mapping[perm].contiguous(),
        top_k_per_row=topk_pool,
        index_params_by_mapping=True,
        rng_draw_index=3,
        rng_stream_id=7,
        is_drafting=True,
        splits=8,
    )
    inverse = torch.argsort(perm_cpu).to(device)
    assert torch.equal(base_tokens, split_tokens)
    torch.testing.assert_close(base_probs, split_probs, rtol=0, atol=1e-7)
    assert torch.equal(base_tokens, perm_tokens[inverse])
    torch.testing.assert_close(base_probs, perm_probs[inverse], rtol=0, atol=1e-7)
    assert int(base_tokens[0].item()) == int(logits[0].argmax().item())

    # Split / merge invariance: splitting the batch into two sub-batches must yield
    # bit-identical outputs for every row when concatenated back.
    mid = batch // 2
    left_tok, left_prob = _ds_sample(
        logits[:mid].contiguous(),
        max_top_k,
        temperatures,
        top_p,
        seeds=seeds,
        positions=positions[:mid].contiguous(),
        expanded_idx_mapping=mapping[:mid].contiguous(),
        top_k_per_row=topk_pool,
        index_params_by_mapping=True,
        rng_draw_index=3,
        rng_stream_id=7,
        is_drafting=True,
        splits=1,
    )
    right_tok, right_prob = _ds_sample(
        logits[mid:].contiguous(),
        max_top_k,
        temperatures,
        top_p,
        seeds=seeds,
        positions=positions[mid:].contiguous(),
        expanded_idx_mapping=mapping[mid:].contiguous(),
        top_k_per_row=topk_pool,
        index_params_by_mapping=True,
        rng_draw_index=3,
        rng_stream_id=7,
        is_drafting=True,
        splits=8,
    )
    torch.npu.synchronize()
    assert torch.equal(base_tokens, torch.cat([left_tok, right_tok], dim=0))
    torch.testing.assert_close(base_probs, torch.cat([left_prob, right_prob], dim=0), rtol=0, atol=1e-7)
    assert int(base_tokens[0].item()) == int(logits[0].argmax().item())


def test_ds_sample_opcheck_and_torch_compile_fullgraph():
    device = torch.device("npu:0")
    batch, vocab, top_k = 4, 2048, 32
    logits = torch.randn(batch, vocab, dtype=torch.float32, device=device)
    temperatures = torch.ones(batch, dtype=torch.float32, device=device)
    top_p = torch.full((batch,), 0.9, dtype=torch.float32, device=device)
    seeds = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    positions = torch.arange(batch, dtype=torch.int64, device=device) + 7

    torch.library.opcheck(
        torch.ops._C_ascend.ds_sample,
        (
            logits,
            top_k,
            temperatures,
            top_p,
            None,
            1024,
            1,
            seeds,
            positions,
            None,
            0,
            0,
            False,
            False,
            None,
            True,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )

    def fn(x, t, p, s, pos):
        return torch.ops._C_ascend.ds_sample(
            x, top_k, t, p, None, 1024, 1, s, pos, None, 0, 0, False, False, None, True
        )

    compiled = torch.compile(fn, backend="eager", fullgraph=True)
    c_tok, c_prob = compiled(logits, temperatures, top_p, seeds, positions)
    e_tok, e_prob = fn(logits, temperatures, top_p, seeds, positions)
    torch.npu.synchronize()
    assert torch.equal(c_tok, e_tok)
    torch.testing.assert_close(c_prob, e_prob, rtol=0, atol=1e-7)


def test_ds_sample_npugraph_capture_replay():
    if not hasattr(torch.npu, "NPUGraph") or not hasattr(torch.npu, "graph"):
        pytest.skip("NPUGraph capture is unavailable in this torch_npu build")

    device = torch.device("npu:0")
    batch, vocab, max_top_k = 4, 2048, 64
    logits = torch.randn(batch, vocab, dtype=torch.float32, device=device)
    temperatures = torch.ones(batch, dtype=torch.float32, device=device)
    top_p = torch.full((batch,), 0.9, dtype=torch.float32, device=device)
    seeds = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    positions = torch.arange(batch, dtype=torch.int64, device=device) + 10
    top_k_per_row = torch.tensor([1, 8, 16, 64], dtype=torch.int32, device=device)

    eager_tokens_1, eager_probs_1 = _ds_sample(
        logits, max_top_k, temperatures, top_p, seeds=seeds, positions=positions, top_k_per_row=top_k_per_row, splits=1
    )
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        graph_tokens, graph_probs = _ds_sample(
            logits,
            max_top_k,
            temperatures,
            top_p,
            seeds=seeds,
            positions=positions,
            top_k_per_row=top_k_per_row,
            splits=1,
        )
    graph.replay()
    torch.npu.synchronize()

    assert torch.equal(graph_tokens, eager_tokens_1)
    torch.testing.assert_close(graph_probs, eager_probs_1, rtol=0, atol=1e-7)

    # Dynamically update device top_k_per_row and positions in-place and replay without recapture
    positions.add_(100)
    top_k_per_row.copy_(torch.tensor([64, 32, 4, 1], dtype=torch.int32, device=device))
    graph.replay()
    torch.npu.synchronize()
    replay_tokens_2 = graph_tokens.clone()
    replay_probs_2 = graph_probs.clone()

    eager_tokens_2, eager_probs_2 = _ds_sample(
        logits, max_top_k, temperatures, top_p, seeds=seeds, positions=positions, top_k_per_row=top_k_per_row, splits=1
    )
    torch.npu.synchronize()
    assert torch.equal(replay_tokens_2, eager_tokens_2)
    torch.testing.assert_close(replay_probs_2, eager_probs_2, rtol=0, atol=1e-7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ds_sample_distribution_tv_against_fp64_reference(dtype):
    device = torch.device("npu:0")
    batch, vocab, top_k, rounds = 4096, 256, 32, 16
    temperature_value, top_p_value = 1.5, 0.9
    torch.manual_seed(20261219)
    row_logits = torch.randn(vocab, dtype=torch.float32, device=device).to(dtype).contiguous()
    logits = row_logits.unsqueeze(0).expand(batch, vocab).contiguous()
    seeds = torch.arange(batch, dtype=torch.int64, device=device) + 12345
    temperatures = torch.full((batch,), temperature_value, dtype=torch.float32, device=device)
    top_p = torch.full((batch,), top_p_value, dtype=torch.float32, device=device)

    ref_logits = row_logits.float().cpu().double()
    sorted_values, sorted_indices = torch.sort(ref_logits, descending=True, stable=True)
    selected_values = sorted_values[:top_k]
    selected_indices = sorted_indices[:top_k]
    selected_probs = torch.softmax(selected_values / temperature_value, dim=-1)
    cdf = torch.cumsum(selected_probs, dim=-1)
    keep = (cdf - selected_probs) < top_p_value
    keep[0] = True
    selected_probs = selected_probs * keep.double()
    selected_probs = selected_probs / selected_probs.sum()
    reference = torch.zeros(vocab, dtype=torch.float64)
    reference.scatter_(0, selected_indices, selected_probs)

    counts = torch.zeros(vocab, dtype=torch.int64)
    for round_id in range(rounds):
        positions = torch.full((batch,), round_id, dtype=torch.int64, device=device)
        sampled, _ = _ds_sample(logits, top_k, temperatures, top_p, seeds=seeds, positions=positions, splits=1)
        torch.npu.synchronize()
        counts.scatter_add_(0, sampled.cpu().long(), torch.ones(batch, dtype=torch.int64))

    empirical = counts.double() / (batch * rounds)
    tv = float(0.5 * (empirical - reference).abs().sum().item())
    assert tv < 0.025, f"Distribution TV too high for {dtype}: {tv:.5f}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("splits", [1, 2])
def test_ds_sample_deterministic_tie_breaking_k1_across_pages_and_splits(dtype, splits):
    device = torch.device("npu:0")
    vocab = 32768
    logits = torch.full((1, vocab), -5.0, dtype=dtype, device=device)
    logits[0, 4096] = 10.0
    logits[0, 28672] = 10.0
    temperatures = torch.tensor([1.0], dtype=torch.float32, device=device)
    top_p = torch.tensor([1.0], dtype=torch.float32, device=device)
    uniform = torch.tensor([0.5], dtype=torch.float32, device=device)

    sampled, probs = _ds_sample(logits, 1, temperatures, top_p, uniform=uniform, splits=splits)
    torch.npu.synchronize()
    ref_tokens, ref_probs = _categorical_reference(logits, temperatures, top_p, uniform, top_k=1)

    assert int(sampled.item()) == 4096
    assert int(ref_tokens.item()) == 4096
    torch.testing.assert_close(probs.cpu(), ref_probs, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("splits", [1, 2, 8])
def test_ds_sample_deterministic_tie_breaking_matrix(dtype, splits):
    device = torch.device("npu:0")
    vocab = 32768
    # Row 0: same-page cutoff ties (page 0)
    # Row 1: cross-page cutoff ties (pages 0, 1, 5, 7)
    # Row 2: cross-split cutoff ties (spread across 8 splits)
    # Row 3: many equal max ties (16 tied max tokens) with K > 1
    logits = torch.full((4, vocab), -4.0, dtype=dtype, device=device)

    # Row 0: 2 strictly larger + 6 tied at cutoff 5.0 within page 0 (K=4 -> keeps smallest 2 tied IDs: 11, 23)
    logits[0, 100] = 9.0
    logits[0, 200] = 8.0
    for idx in (11, 23, 300, 900, 2048, 4095):
        logits[0, idx] = 5.0

    # Row 1: 1 strictly larger + 6 tied at cutoff 6.0 across pages (K=4 -> keeps smallest 3 tied IDs: 17, 4096, 8193)
    logits[1, 30000] = 9.5
    for idx in (17, 4096, 8193, 20480, 28672, 32700):
        logits[1, idx] = 6.0

    # Row 2: 2 strictly larger + 8 tied across all 8 splits (K=5 -> keeps smallest 3 tied IDs: 10, 4100, 8200)
    logits[2, 500] = 11.0
    logits[2, 17000] = 10.0
    for s in range(8):
        logits[2, s * 4096 + 10 + s * 4] = 7.0

    # Row 3: 16 tied max tokens across pages/splits (greedy temp=0 and K=6)
    for idx in (5, 77, 4096, 4097, 8192, 12288, 16384, 20480, 24576, 28672, 30000, 32767):
        logits[3, idx] = 8.5

    top_k = 5
    temperatures = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float32, device=device)
    top_p = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)

    # Sweep uniforms across all K probability intervals to verify every kept candidate matches stable reference
    for u_val in (0.01, 0.25, 0.55, 0.85, 0.99):
        uniform = torch.full((4,), u_val, dtype=torch.float32, device=device)
        sampled, probs = _ds_sample(logits, top_k, temperatures, top_p, uniform=uniform, splits=splits)
        torch.npu.synchronize()
        # Check stochastic rows 0..2 against FP64 stable reference
        ref_tokens, ref_probs = _categorical_reference(
            logits[:3], temperatures[:3], top_p[:3], uniform[:3], top_k=top_k
        )
        assert torch.equal(sampled[:3].cpu(), ref_tokens), (
            f"Mismatch for dtype={dtype}, splits={splits}, u={u_val}: "
            f"got {sampled[:3].cpu().tolist()} vs ref {ref_tokens.tolist()}"
        )
        torch.testing.assert_close(probs[:3].cpu(), ref_probs, rtol=1e-3, atol=1e-3)
        # Check greedy tie row 3 always picks smallest tied max token ID (5)
        assert int(sampled[3].item()) == 5
        assert float(probs[3].item()) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("splits", [1, 2])
@pytest.mark.parametrize("out_int64", [True, False])
def test_ds_sample_mapping_bounds_checks(splits, out_int64):
    device = torch.device("npu:0")
    vocab = 1024
    expected_dtype = torch.int64 if out_int64 else torch.int32
    torch.manual_seed(20261220)

    # 1. mapping=[0, 1], seeds length 1 (index_params_by_mapping=False; seeds still indexed by req_idx)
    logits2 = torch.randn((2, vocab), dtype=torch.float32, device=device)
    temps2 = torch.tensor([0.8, 0.8], dtype=torch.float32, device=device)
    topp2 = torch.tensor([0.9, 0.9], dtype=torch.float32, device=device)
    seeds1 = torch.tensor([1234], dtype=torch.int64, device=device)
    pos2 = torch.tensor([3, 4], dtype=torch.int64, device=device)
    map01 = torch.tensor([0, 1], dtype=torch.int32, device=device)

    tok, prob = _ds_sample(
        logits2, 16, temps2, topp2,
        seeds=seeds1, positions=pos2, expanded_idx_mapping=map01,
        index_params_by_mapping=False, splits=splits, out_int64=out_int64,
    )
    torch.npu.synchronize()
    assert tok.dtype == expected_dtype
    u0 = torch.tensor([_philox4x32_10_uniform_ref(1234, 3)], dtype=torch.float32)
    ref0, refp0 = _categorical_reference(logits2[:1], temps2[:1], topp2[:1], u0, top_k=16)
    assert int(tok[0].item()) == int(ref0[0].item())
    torch.testing.assert_close(prob[:1].cpu(), refp0, rtol=1e-4, atol=1e-4)
    assert int(tok[1].item()) == -1
    assert float(prob[1].item()) == 0.0

    # 2. mapping=[0, 1], top_k_per_row length 1, index_params_by_mapping=True
    temps_req2 = torch.tensor([0.8, 0.9], dtype=torch.float32, device=device)
    topp_req2 = torch.tensor([0.9, 0.95], dtype=torch.float32, device=device)
    seeds_req2 = torch.tensor([1234, 5678], dtype=torch.int64, device=device)
    topk1 = torch.tensor([8], dtype=torch.int32, device=device)
    tok, prob = _ds_sample(
        logits2, 16, temps_req2, topp_req2,
        seeds=seeds_req2, positions=pos2, expanded_idx_mapping=map01,
        index_params_by_mapping=True, top_k_per_row=topk1, splits=splits, out_int64=out_int64,
    )
    torch.npu.synchronize()
    ref0_k8, refp0_k8 = _categorical_reference(logits2[:1], temps_req2[:1], topp_req2[:1], u0, top_k=8)
    assert int(tok[0].item()) == int(ref0_k8[0].item())
    torch.testing.assert_close(prob[:1].cpu(), refp0_k8, rtol=1e-4, atol=1e-4)
    assert int(tok[1].item()) == -1
    assert float(prob[1].item()) == 0.0

    # 3. temperatures length insufficient (len=1), index_params_by_mapping=True
    temps1 = torch.tensor([0.8], dtype=torch.float32, device=device)
    tok, prob = _ds_sample(
        logits2, 16, temps1, topp_req2,
        seeds=seeds_req2, positions=pos2, expanded_idx_mapping=map01,
        index_params_by_mapping=True, splits=splits, out_int64=out_int64,
    )
    torch.npu.synchronize()
    assert int(tok[0].item()) == int(ref0[0].item())
    assert int(tok[1].item()) == -1
    assert float(prob[1].item()) == 0.0

    # 4. top_p length insufficient (len=1), index_params_by_mapping=True
    topp1 = torch.tensor([0.9], dtype=torch.float32, device=device)
    tok, prob = _ds_sample(
        logits2, 16, temps_req2, topp1,
        seeds=seeds_req2, positions=pos2, expanded_idx_mapping=map01,
        index_params_by_mapping=True, splits=splits, out_int64=out_int64,
    )
    torch.npu.synchronize()
    assert int(tok[0].item()) == int(ref0[0].item())
    assert int(tok[1].item()) == -1
    assert float(prob[1].item()) == 0.0

    # 5. Maximum valid request ID + negative -1 padding + out-of-bounds positive ID
    logits3 = torch.randn((3, vocab), dtype=torch.float32, device=device)
    temps_req3 = torch.tensor([0.7, 0.8, 0.9], dtype=torch.float32, device=device)
    topp_req3 = torch.tensor([0.85, 0.9, 0.95], dtype=torch.float32, device=device)
    seeds_req3 = torch.tensor([11, 22, 33], dtype=torch.int64, device=device)
    topk_req3 = torch.tensor([4, 8, 12], dtype=torch.int32, device=device)
    pos3 = torch.tensor([5, 6, 7], dtype=torch.int64, device=device)
    map_mixed = torch.tensor([-1, 2, 3], dtype=torch.int32, device=device)

    tok, prob = _ds_sample(
        logits3, 16, temps_req3, topp_req3,
        seeds=seeds_req3, positions=pos3, expanded_idx_mapping=map_mixed,
        index_params_by_mapping=True, top_k_per_row=topk_req3, splits=splits, out_int64=out_int64,
    )
    torch.npu.synchronize()
    assert tok.dtype == expected_dtype
    # Row 0: -1 padding preserves greedy argmax semantics
    assert int(tok[0].item()) == int(torch.argmax(logits3[0]).item())
    assert float(prob[0].item()) == pytest.approx(1.0, abs=1e-6)
    # Row 1: req_idx == 2 (max valid index for len=3)
    u2 = torch.tensor([_philox4x32_10_uniform_ref(33, 6)], dtype=torch.float32)
    ref2, refp2 = _categorical_reference(logits3[1:2], temps_req3[2:3], topp_req3[2:3], u2, top_k=12)
    assert int(tok[1].item()) == int(ref2[0].item())
    torch.testing.assert_close(prob[1:2].cpu(), refp2, rtol=1e-4, atol=1e-4)
    # Row 2: req_idx == 3 (out-of-bounds for len=3) -> invalid row output (-1, 0.0)
    assert int(tok[2].item()) == -1
    assert float(prob[2].item()) == 0.0


def test_ds_sample_64bit_gm_offsets_over_uint32():
    device = torch.device("npu:0")
    free_bytes, _ = torch.npu.mem_get_info(device)
    # B=32769, V=131072, bf16 => B*V = 4,295,098,368 > 2^32 (~8.0 GiB logits tensor).
    # Require >= 14 GiB free HBM to avoid OOM on smaller-memory devices.
    if free_bytes < 14 * (1024 ** 3):
        pytest.skip(f"Insufficient free NPU memory for >2^32-element stress test: {free_bytes / (1024 ** 3):.1f} GiB")

    batch = 32769
    vocab = 131072
    assert batch * vocab > (1 << 32)
    logits = torch.full((batch, vocab), -4.0, dtype=torch.bfloat16, device=device)
    logits[0, 17] = 10.0
    logits[32767, 100001] = 10.0
    logits[32768, 131000] = 10.0
    temperatures = torch.zeros((batch,), dtype=torch.float32, device=device)
    top_p = torch.ones((batch,), dtype=torch.float32, device=device)
    uniform = torch.zeros((batch,), dtype=torch.float32, device=device)

    sampled, probs = _ds_sample(logits, 1, temperatures, top_p, uniform=uniform, splits=1)
    torch.npu.synchronize()

    assert int(sampled[0].item()) == 17
    assert int(sampled[32767].item()) == 100001
    assert int(sampled[32768].item()) == 131000
    assert float(probs[32768].item()) == pytest.approx(1.0, abs=1e-6)
    del logits
    torch.npu.empty_cache()
