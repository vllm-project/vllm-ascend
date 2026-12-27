# SPDX-License-Identifier: Apache-2.0
"""CPU semantic checks for the decomposed NPU INT8 region selector.

An exact integer CPU oracle replaces the NPU matmul primitive in tests.
"""

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def adapter(monkeypatch):
    npu = sys.modules.get("torch_npu")
    if npu is None:
        npu = ModuleType("torch_npu")
        monkeypatch.setitem(sys.modules, "torch_npu", npu)
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def quant_matmul(left, right, scale, *, output_dtype):
        assert left.dtype == right.dtype == torch.int8
        assert output_dtype == torch.int32
        assert scale.shape == (right.shape[-1],)
        assert scale.dtype == torch.float32 and torch.equal(scale, torch.ones_like(scale))
        assert left.ndim == right.ndim
        if left.ndim == 3:
            assert left.shape[0] == right.shape[0] <= module._QUERY_CHUNK
        assert right.shape[-1] <= module._REGION_CHUNK
        calls.append((tuple(left.shape), tuple(right.shape)))
        return torch.matmul(left.to(torch.int64), right.to(torch.int64)).to(torch.int32)

    monkeypatch.setattr(npu, "npu_quant_matmul", quant_matmul, raising=False)
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/step5/ops/indexer_region_score.py"
    spec = importlib.util.spec_from_file_location("step5_indexer_int8_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls


def make_case(query_lengths=(3, 0, 2), lengths=(20, 0, 2105), *, regions=270, topk=17, strided=False):
    generator = torch.Generator().manual_seed(431)
    tokens, groups, heads, dim, page_size = sum(query_lengths), 2, 3, 256, 16
    columns = max(1, math.ceil(regions / page_size))
    pages = len(query_lengths) * columns + 3
    query = torch.randint(-3, 4, (tokens, groups, heads, dim), generator=generator, dtype=torch.int8)
    weights = torch.randint(-4, 5, (tokens, groups, heads), generator=generator).float() / 8
    cache = torch.randint(-3, 4, (pages, page_size, 1, dim), generator=generator, dtype=torch.int8)
    # Dyadic scales/weights isolate the selection semantics from rounding.
    scale = torch.randint(0, 5, (pages, page_size), generator=generator).half() / 16
    table = torch.randperm(pages, generator=generator)[: len(query_lengths) * columns]
    table = table.reshape(len(query_lengths), columns).to(torch.int32)
    cu = torch.tensor([0, *torch.tensor(query_lengths).cumsum(0).tolist()], dtype=torch.int32)
    if strided:

        def interleave(tensor):
            backing = torch.full((*tensor.shape[:-1], tensor.shape[-1] * 2), 19, dtype=tensor.dtype)
            backing[..., 1::2] = tensor
            return backing[..., 1::2]

        query, weights, cache, scale, table = map(interleave, (query, weights, cache, scale, table))
    return dict(
        index_q=query,
        weights=weights,
        mean_cache=cache,
        summary_scale=scale,
        block_table=table,
        cu_seq_lens=cu,
        actual_kv_lengths=torch.tensor(lengths, dtype=torch.int32),
        max_region_len=regions,
        topk=topk,
        region_size=8,
        head_scale=0.5,
    )


def golden(case):
    """Independent scalar request semantics and stable full sorting, no chunk merge."""
    q, weights, cache = case["index_q"], case["weights"], case["mean_cache"]
    scale = case["summary_scale"].reshape(cache.shape[:2])
    table, cu, lengths = case["block_table"], case["cu_seq_lens"], case["actual_kv_lengths"]
    tokens, groups, _, _ = q.shape
    result = torch.full((groups, tokens, case["topk"]), -1, dtype=torch.int32)
    for request in range(table.shape[0]):
        begin, end = int(cu[request]), int(cu[request + 1])
        for token in range(begin, min(end, tokens)):
            position = int(lengths[request]) - (end - begin) + token - begin
            visible = max(0, min(case["max_region_len"], position // case["region_size"]))
            for group in range(groups):
                scored = []
                for region in range(visible):
                    column, offset = divmod(region, cache.shape[1])
                    page = int(table[request, column]) if column < table.shape[1] else -1
                    value = 0.0
                    if 0 <= page < cache.shape[0]:
                        dot = (q[token, group].long() * cache[page, offset, 0].long()).sum(dim=-1)
                        value = float((dot.clamp_min(0).double() * weights[token, group].double()).sum())
                        value *= float(scale[page, offset]) * case["head_scale"]
                    scored.append((value, region))
                chosen = sorted(
                    region for _, region in sorted(scored, key=lambda pair: (-pair[0], pair[1]))[: case["topk"]]
                )
                result[group, token, : len(chosen)] = torch.tensor(chosen, dtype=torch.int32)
    return result.reshape(groups * tokens, case["topk"])


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("scale_3d", [False, True])
def test_mixed_causal_signed_weights_and_scale_layout(adapter, strided, scale_3d):
    module, calls = adapter
    case = make_case(strided=strided)
    if scale_3d:
        case["summary_scale"] = case["summary_scale"].unsqueeze(-1)
    before = {name: value.clone() for name, value in case.items() if isinstance(value, torch.Tensor)}
    actual = module.indexer_score_topk(**case)
    torch.testing.assert_close(actual, golden(case), rtol=0, atol=0)
    for name, value in before.items():
        torch.testing.assert_close(case[name], value, rtol=0, atol=0)
    assert actual.dtype == torch.int32 and calls


def test_cross_chunk_ties_prefer_small_logical_ids(adapter, monkeypatch):
    module, _ = adapter
    # Exercise streaming ties with a small CPU fixture. Production uses
    # 4096-region tiles, covered by the long-history NPU regression.
    monkeypatch.setattr(module, "_REGION_CHUNK", 256)
    case = make_case((2,), (5000,), regions=601, topk=259)
    case["weights"].zero_()
    actual = module.indexer_score_topk(**case)
    expected = torch.arange(259, dtype=torch.int32).expand_as(actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_single_prefill_shares_keys_but_masks_each_query(adapter, monkeypatch):
    module, calls = adapter
    monkeypatch.setattr(module, "_REGION_CHUNK", 8)
    # After 64 cached tokens, each newly closed region beats all earlier
    # regions. Its ID must first appear on the *next* query.
    case = make_case((35,), (99,), regions=12, topk=2, strided=True)
    case["weights"].fill_(1)
    case["index_q"].fill_(1)
    case["summary_scale"].fill_(1)
    page = case["block_table"][0, 0]
    case["mean_cache"][page, :12, 0, :] = torch.arange(12, dtype=torch.int8)[:, None]
    actual = module.indexer_score_topk(**case, is_prefill=True)
    torch.testing.assert_close(actual, golden(case), rtol=0, atol=0)
    # Each tile has one key matrix regardless of the number of query heads.
    assert calls == [((count * 2 * 3, 256), (256, width)) for count in (32, 3) for width in (8, 4)]


def test_query_and_region_chunks_match_full_reference(adapter, monkeypatch):
    module, calls = adapter
    monkeypatch.setattr(module, "_REGION_CHUNK", 256)
    case = make_case((17, 0, 18), (4200, 0, 4201), regions=525, topk=33)
    with monkeypatch.context() as patch:
        arange = Mock(wraps=torch.arange)
        ones = Mock(wraps=torch.ones)
        patch.setattr(torch, "arange", arange)
        patch.setattr(torch, "ones", ones)
        actual = module.indexer_score_topk(**case, is_prefill=True)
    torch.testing.assert_close(actual, golden(case), rtol=0, atol=0)
    assert (actual >= 512).any(), "The final partial tile must contribute selected IDs"
    assert len(calls) == 6
    # Two query tiles and three region tiles, including both partial tails,
    # share a single pair of index ranges and a single matmul scale.
    assert arange.call_count == 2
    assert ones.call_count == 1


def test_invalid_pages_score_zero_and_future_regions_are_excluded(adapter):
    module, _ = adapter
    case = make_case((3,), (2100,), regions=600, topk=29)
    case["block_table"][0, 0] = -1
    case["block_table"][0, 1] = case["mean_cache"].shape[0]
    case["weights"].fill_(-0.25)
    actual = module.indexer_score_topk(**case)
    torch.testing.assert_close(actual, golden(case), rtol=0, atol=0)
    # All first two pages are unmapped and therefore tie at zero, beating
    # the valid negative scores. The lowest 29 logical IDs must win.
    torch.testing.assert_close(actual, torch.arange(29, dtype=torch.int32).expand_as(actual), rtol=0, atol=0)


def test_short_page_table_and_empty_cache_keep_visible_zero_candidates(adapter):
    module, _ = adapter
    case = make_case((2,), (2800,), regions=350, topk=21)
    case["block_table"] = case["block_table"][:, :0]
    case["mean_cache"] = case["mean_cache"][:0]
    case["summary_scale"] = case["summary_scale"][:0]
    torch.testing.assert_close(module.indexer_score_topk(**case), golden(case), rtol=0, atol=0)


@pytest.mark.parametrize("empty", ["tokens", "requests", "regions", "topk", "negative_position"])
def test_empty_and_underfilled_rows(adapter, empty):
    module, calls = adapter
    case = make_case((3,), (20,), regions=19, topk=17)
    if empty == "tokens":
        case["index_q"], case["weights"] = case["index_q"][:0], case["weights"][:0]
        case["cu_seq_lens"] = torch.tensor([0, 0], dtype=torch.int32)
    elif empty == "requests":
        case["block_table"], case["actual_kv_lengths"] = case["block_table"][:0], case["actual_kv_lengths"][:0]
        case["cu_seq_lens"] = torch.zeros(1, dtype=torch.int32)
    elif empty == "regions":
        case["max_region_len"] = 0
    elif empty == "topk":
        case["topk"] = 0
    else:
        case["actual_kv_lengths"].zero_()
    torch.testing.assert_close(module.indexer_score_topk(**case), golden(case), rtol=0, atol=0)
    if empty != "negative_position":
        assert not calls


def test_padded_tokens_have_no_request_and_no_host_reads(adapter, monkeypatch):
    module, _ = adapter
    case = make_case((4,), (3000,), regions=270, topk=17)
    case["cu_seq_lens"][-1] = 2
    expected = golden(case)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected tensor-to-host read")

    with monkeypatch.context() as patch:
        for name in ("item", "tolist", "cpu"):
            patch.setattr(torch.Tensor, name, forbidden)
        actual = module.indexer_score_topk(**case)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("problem", ["missing_scale", "wrong_scale_dtype", "wrong_query_dtype", "wrong_scale_shape"])
def test_int8_contract_rejects_missing_or_mismatched_scale(adapter, problem):
    module, calls = adapter
    case = make_case()
    if problem == "missing_scale":
        case["summary_scale"] = None
    elif problem == "wrong_scale_dtype":
        case["summary_scale"] = case["summary_scale"].float()
    elif problem == "wrong_query_dtype":
        case["index_q"] = case["index_q"].bfloat16()
    else:
        case["summary_scale"] = case["summary_scale"][:, :-1]
    with pytest.raises((ValueError, TypeError)):
        module.indexer_score_topk(**case)
    assert not calls


def test_original_fp8_fused_path_is_retained(adapter, monkeypatch):
    module, calls = adapter
    case = make_case((1,), (100,), regions=19, topk=7)
    case["index_q"] = case["index_q"].bfloat16()
    case["mean_cache"] = case["mean_cache"].to(torch.float8_e4m3fn)
    case.pop("summary_scale")
    observed = []

    def fused(*args, **kwargs):
        assert args[0].dtype == torch.float8_e4m3fn
        assert args[2] is case["mean_cache"]
        assert kwargs["cache_mode"] == 1 and kwargs["mask_mode"] == 3 and kwargs["sort_mode"] == 1
        kwargs["selected_region_ids"].fill_(7)
        observed.append(True)

    monkeypatch.setattr(torch.ops._C_ascend, "npu_indexer_region_score", SimpleNamespace(ids_out=fused), raising=False)
    actual = module.indexer_score_topk(**case)
    assert observed == [True] and not calls
    torch.testing.assert_close(actual, torch.full_like(actual, 7), rtol=0, atol=0)
