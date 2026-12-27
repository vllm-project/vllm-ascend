# SPDX-License-Identifier: Apache-2.0
"""A3 INT8 Step5 region selector: real NPU operations, independent CPU IDs.

These cases test the consumer's integer-dot/dequantization/selection contract,
not FP8-vs-INT8 model quality. Finite dyadic weights/scales make the exact
FP32 score ordering independently reproducible on CPU. The supplied weights
already include each query head's positive scale, as in the model producer.
Graph cases update tensor contents and request boundaries without recapture.
"""

import math

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.step5.ops.indexer_region_score import indexer_score_topk

_HEAD_DIM = 256
_PAGE_REGIONS = 16
_REGION_SIZE = 8


def _require_a3():
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("Step5 decomposed INT8 consumer coverage requires Ascend A3")


def _make_case(query_lengths, lengths, *, heads, regions=520, topk=33, seed=431, scale_3d=True):
    generator = torch.Generator().manual_seed(seed)
    tokens, groups = sum(query_lengths), 2
    columns = max(1, math.ceil(regions / _PAGE_REGIONS))
    pages = len(query_lengths) * columns + 3
    query = torch.randint(-3, 4, (tokens, groups, heads, _HEAD_DIM), generator=generator, dtype=torch.int8)
    cache = torch.randint(-3, 4, (pages, _PAGE_REGIONS, 1, _HEAD_DIM), generator=generator, dtype=torch.int8)
    raw_weights = torch.randint(-4, 5, (tokens, groups, heads), generator=generator).float() / 8
    query_scale = torch.randint(1, 5, (tokens, groups, heads), generator=generator).half() / 16
    weights = raw_weights * query_scale.float()
    scale = torch.randint(0, 5, (pages, _PAGE_REGIONS), generator=generator).half() / 16
    if scale_3d:
        scale = scale.unsqueeze(-1)
    table = torch.randperm(pages, generator=generator)[: len(query_lengths) * columns]
    table = table.reshape(len(query_lengths), columns).to(torch.int32)
    cu = torch.tensor([0, *torch.tensor(query_lengths).cumsum(0).tolist()], dtype=torch.int32)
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
        region_size=_REGION_SIZE,
        head_scale=0.5,
    )


def _reference_ids(case):
    """Whole-request INT64 dots + FP64 scores + stable full sort on CPU.

    This does not reproduce the production tile/merge algorithm. With these
    small dyadic inputs FP32 and FP64 scores are exact, so integer IDs must
    match even at tied selection boundaries.
    """
    q, cache, weights = case["index_q"], case["mean_cache"], case["weights"]
    scale = case["summary_scale"].reshape(cache.shape[:2])
    table, cu, lengths = case["block_table"], case["cu_seq_lens"], case["actual_kv_lengths"]
    tokens, groups, heads, dim = q.shape
    regions, topk = case["max_region_len"], case["topk"]
    result = torch.full((groups, tokens, topk), -1, dtype=torch.int32)
    if regions == 0 or topk == 0 or tokens == 0:
        return result.reshape(groups * tokens, topk)
    logical = torch.arange(regions)
    columns, offsets = logical // cache.shape[1], logical % cache.shape[1]
    for request in range(table.shape[0]):
        begin, end = int(cu[request]), min(int(cu[request + 1]), tokens)
        if begin == end:
            continue
        keys = torch.zeros((regions, dim), dtype=torch.int64)
        key_scale = torch.zeros(regions, dtype=torch.float64)
        for region in range(regions):
            column = int(columns[region])
            page = int(table[request, column]) if column < table.shape[1] else -1
            if 0 <= page < cache.shape[0]:
                keys[region] = cache[page, offsets[region], 0].long()
                key_scale[region] = scale[page, offsets[region]].double()
        dot = torch.matmul(q[begin:end].reshape(end - begin, groups * heads, dim).long(), keys.T)
        dot = dot.reshape(end - begin, groups, heads, regions).clamp_min(0).double()
        scores = (dot * weights[begin:end].double().unsqueeze(-1) * case["head_scale"]).sum(dim=2)
        scores *= key_scale
        query_length = int(cu[request + 1] - cu[request])
        for token in range(begin, end):
            position = int(lengths[request]) - query_length + token - begin
            visible = max(0, min(regions, position // case["region_size"]))
            selected = torch.argsort(scores[token - begin, :, :visible], dim=-1, descending=True, stable=True)
            selected = selected[:, :topk].sort(dim=-1).values.to(torch.int32)
            result[:, token, : selected.shape[-1]] = selected
    return result.reshape(groups * tokens, topk)


def _to_npu(case, *, strided=False):
    result, guards = {}, []
    for name, value in case.items():
        if not isinstance(value, torch.Tensor):
            result[name] = value
        elif strided and name in {"index_q", "weights", "mean_cache", "summary_scale", "block_table"}:
            # A storage offset plus a padded first-axis stride models shared
            # page backing and protects unused pages against accidental writes.
            host_backing = torch.full((value.shape[0] * 2, *value.shape[1:]), 19, dtype=value.dtype)
            host_backing[1::2].copy_(value)
            backing = host_backing.npu()
            result[name] = backing[1::2]
            guards.append((backing, host_backing))
        else:
            result[name] = value.npu()
    return result, guards


def _check(case, *, strided=False):
    expected = _reference_ids(case)
    device_case, guards = _to_npu(case, strided=strided)
    actual = indexer_score_topk(**device_case)
    torch.npu.synchronize()
    assert actual.dtype == torch.int32 and actual.shape == expected.shape
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    for backing, reference in guards:
        torch.testing.assert_close(backing.cpu(), reference, rtol=0, atol=0)


@pytest.mark.parametrize("heads", [1, 4, 16])
@pytest.mark.parametrize("mode", ["decode", "mtp_verify", "prefill"])
@torch.inference_mode()
def test_step5_int8_region_selection_modes(heads, mode):
    _require_a3()
    if mode == "decode":
        case = _make_case((1, 0, 1), (4190, 0, 180), heads=heads, topk=512)
    elif mode == "mtp_verify":
        case = _make_case((4, 4), (2105, 4110), heads=heads)
    else:
        case = _make_case((17, 0, 18), (2065, 0, 4131), heads=heads)
        case["is_prefill"] = True
    _check(case)


@torch.inference_mode()
def test_single_prefill_crosses_region_tile_boundary():
    _require_a3()
    # The last three regions close during this chunk. Make each a clear
    # winner as soon as it becomes visible to a query.
    case = _make_case((32,), (32800,), heads=4, regions=4099, topk=512)
    case["is_prefill"] = True
    case["weights"].fill_(1)
    case["index_q"].fill_(1)
    page = case["block_table"][0, -1]
    case["mean_cache"][page, :3].fill_(127)
    case["summary_scale"][page, :3].fill_(1)
    _check(case, strided=True)


@pytest.mark.parametrize("scale_3d", [False, True])
@torch.inference_mode()
def test_step5_int8_strided_pages_and_invalid_page_padding(scale_3d):
    _require_a3()
    case = _make_case((3, 2), (2200, 4100), heads=4, scale_3d=scale_3d)
    case["block_table"][:, 0] = -1
    case["block_table"][:, 1] = case["mean_cache"].shape[0]
    case["weights"].fill_(-0.25)
    _check(case, strided=True)


@pytest.mark.parametrize("ties", ["zero_weights", "zero_summary_scale", "nonzero_equal_scores"])
@torch.inference_mode()
def test_step5_int8_cross_chunk_topk512_ties(ties):
    _require_a3()
    case = _make_case((1, 1), (70000, 70000), heads=16, regions=8201, topk=512)
    if ties == "zero_weights":
        case["weights"].zero_()
    elif ties == "zero_summary_scale":
        case["summary_scale"].zero_()
    else:
        case["index_q"].fill_(127)
        case["mean_cache"].fill_(127)
        case["weights"].fill_(0.125)
        case["summary_scale"].fill_(0.125)
    _check(case)


@torch.inference_mode()
def test_step5_int8_long_random_history_selects_later_chunks():
    _require_a3()
    case = _make_case((1,), (70000,), heads=4, regions=8201, topk=512, seed=477)
    expected = _reference_ids(case)
    assert (expected >= 4096).any(), "The case must select regions outside the first chunk"
    device_case, _ = _to_npu(case)
    actual = indexer_score_topk(**device_case)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("empty", ["zero_visible", "zero_tokens", "zero_regions", "zero_topk"])
@torch.inference_mode()
def test_step5_int8_empty_rows(empty):
    _require_a3()
    case = _make_case((4, 0, 1), (3, 0, 1), heads=1, regions=19, topk=17)
    if empty == "zero_tokens":
        case["index_q"], case["weights"] = case["index_q"][:0], case["weights"][:0]
        case["cu_seq_lens"].zero_()
    elif empty == "zero_regions":
        case["max_region_len"] = 0
    elif empty == "zero_topk":
        case["topk"] = 0
    _check(case)


@pytest.mark.parametrize("heads", [1, 4, 16])
@torch.inference_mode()
def test_step5_int8_graph_replays_changed_queries_pages_scales_and_lengths(heads):
    _require_a3()
    # Fixed tensor shapes, but owners, per-request lengths, page maps, queries,
    # head weights and scales change. Returning to A also checks replay reuse.
    cases = [
        _make_case((2, 2), (2200, 4100), heads=heads, seed=431),
        _make_case((0, 4), (0, 23), heads=heads, seed=432),
        _make_case((3, 1), (4100, 0), heads=heads, seed=433),
    ]
    cases[2]["block_table"][0, 0] = -1
    expected = [_reference_ids(case) for case in cases]
    device_case, _ = _to_npu(cases[0])
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            indexer_score_topk(**device_case)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph, stream=stream):
            captured = indexer_score_topk(**device_case)
        # Capture records the work; materialize A with an explicit replay
        # before inspecting the graph output buffer.
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(captured.cpu(), expected[0], rtol=0, atol=0)
        for index in (1, 2, 0):
            for name, value in cases[index].items():
                if isinstance(value, torch.Tensor):
                    device_case[name].copy_(value)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(captured.cpu(), expected[index], rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        graph.reset()
