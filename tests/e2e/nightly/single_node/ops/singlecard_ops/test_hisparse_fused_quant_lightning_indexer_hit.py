# SPDX-License-Identifier: Apache-2.0
"""Check QLIH and asynchronous FE against native TopK and a CPU cache model on A3 and A5."""

from __future__ import annotations

import json
import struct
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

TOPK = 2048
BLOCK = 128
HEAD_DIM = 128
MISS_CAPACITY = 32768
INVALID_SLOT = -(1 << 31)
PACKED_SOURCE_CAPACITY = 1 << 17
MAX_ROUTES = 4


@pytest.fixture(scope="module")
def npu():
    torch_npu = pytest.importorskip("torch_npu")
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

    bootstrap_custom_op_env()
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")

    device = torch.device("npu", torch.npu.current_device())
    device_type = get_ascend_device_type()
    if device_type not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip(f"HiSparse QLIH is unavailable on {device_type.name}")
    assert enable_custom_op(), "vLLM Ascend custom operators failed to load"
    return device, device_type is AscendDeviceType.A5, torch_npu


def quantize_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each vector over the head dimension with a representable FP16 scale."""
    quantized = torch.empty_like(tensor, dtype=torch.int8)
    scales = torch.empty(tensor.shape[:-1], dtype=torch.float16, device=tensor.device)
    # Chunk the physical key pool to bound temporary FP32 memory for the 2M sweep.
    for begin in range(0, tensor.shape[0], 1024):
        block = tensor[begin : begin + 1024].float()
        scale = (block.abs().amax(dim=-1) / 127.0).clamp_min(2.0**-24).half()
        quantized[begin : begin + 1024] = (block / scale.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        scales[begin : begin + 1024] = scale
    return quantized, scales


def _quantized_tensor(case, name):
    tensor = case[name]
    entry = case.get("_quantized_" + name)
    if entry is None or entry[0] is not tensor or entry[1] != tensor._version:
        entry = (tensor, tensor._version, *quantize(case, tensor))
        case["_quantized_" + name] = entry
    return entry[2], entry[3]


def _quantized_inputs(case):
    query, query_scale = _quantized_tensor(case, "query")
    key, key_scale = _quantized_tensor(case, "key")
    return query, query_scale, key, key_scale, case["weights"]


def build_device_case(npu, heads, routes, states, length=8192, *, last_visible=None, cache_capacity=None):
    """Seed noncontiguous pool entries for resident (-3), first-fill (-2), or steady (-1) rows."""
    device, fp8, torch_npu = npu
    batch = len(routes)
    query_ends = list(accumulate(routes))
    total_queries = query_ends[-1]
    actual_key = [length + BLOCK] * batch if last_visible is None else [last_visible]
    blocks = max(1, (max(actual_key) + BLOCK - 1) // BLOCK)
    cache_tokens = (
        [min(length, max(4096, q * TOPK)) for q in routes] if cache_capacity is None else [cache_capacity] * batch
    )
    # Leave unused pool rows between active requests and the last row for the graph sink.
    pool_size = batch * 2 + 1
    req_entries = [request * 2 + 1 for request in range(batch)]
    torch.manual_seed(7)
    query = torch.randn(total_queries, heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
    weights = torch.randn(total_queries, heads, dtype=torch.bfloat16, device=device)
    key = torch.randn(blocks, BLOCK, 1, HEAD_DIM, dtype=torch.bfloat16, device=device)
    block_table = torch.arange(blocks, dtype=torch.int32, device=device).repeat(batch, 1)
    # native_topk takes one block-table row per query.
    query_to_request = [request for request, q in enumerate(routes) for _ in range(q)]
    route_table = block_table[torch.tensor(query_to_request, dtype=torch.int64, device=device)].contiguous()
    cache_cpu = torch.full((pool_size, blocks * BLOCK), INVALID_SLOT, dtype=torch.int32)
    for request, state in enumerate(states):
        if state != -1:
            continue
        row = req_entries[request]
        count = cache_tokens[request]
        cache_cpu[row, :count] = torch.arange(count, dtype=torch.int32)
    return {
        "fp8": fp8,
        "torch_npu": torch_npu,
        "q_values": routes,
        "states": states,
        "query_ends": query_ends,
        "actual_key": actual_key,
        "offload_key": [length] * batch,
        "cache_tokens": cache_tokens,
        "req_entries": req_entries,
        "query": query,
        "weights": weights,
        "key": key,
        "block_table": block_table,
        "route_table": route_table,
        "cache_seed": cache_cpu.to(device),
        "metadata": tuple(
            torch.tensor(values, dtype=torch.int32, device=device)
            for values in (
                query_ends,
                actual_key,
                req_entries,
            )
        ),
    }


def make_outputs(case: dict[str, object]) -> tuple[torch.Tensor, ...]:
    query = case["query"]
    assert isinstance(query, torch.Tensor)
    total_queries = query.size(0)
    batch = len(case["q_values"])
    device = query.device
    return (
        torch.full((total_queries, 1, TOPK), -313, dtype=torch.int32, device=device),
        torch.full((total_queries, 1, TOPK), -313, dtype=torch.int32, device=device),
        torch.full((total_queries,), -313, dtype=torch.int32, device=device),
        torch.full((batch, MISS_CAPACITY), -313, dtype=torch.int32, device=device),
        torch.full((batch, MISS_CAPACITY), -313, dtype=torch.int32, device=device),
        torch.full((batch,), -313, dtype=torch.int32, device=device),
    )


def _selector(case, cache):
    from vllm_ascend.hisparse.qlih_fe import EvictionStream, QlihFeGroup

    dtype = torch.float8_e4m3fn if case["fp8"] else torch.int8
    worker = EvictionStream(cache.device, cache.size(0) - 1, case["metadata"][2], dtype)
    worker.epochs[:-1].fill_(1)
    selector = QlihFeGroup(worker, max(BLOCK, max(case["cache_tokens"])))
    # Seed the same identity mapping as cache_seed for synthetic steady rows.
    for row, state, capacity in zip(case["req_entries"], case["states"], case["cache_tokens"], strict=True):
        if state == -1:
            selector.reverse[row, :capacity] = torch.arange(capacity, dtype=torch.int32, device=cache.device)
            selector.state[row] = selector.state.new_tensor([1, 1, capacity, 0])
    return selector


def _selector_args(case, cache, outputs):
    query_ends, actual_key, req_entries = case["metadata"]
    states = case["states"]
    resident = torch.ones((len(states), cache.size(1) // BLOCK), dtype=torch.int32)
    hot = torch.zeros((len(states), max(1, max(case["cache_tokens"]) // BLOCK)), dtype=torch.int32)
    for request, (state, length, count) in enumerate(
        zip(states, case["offload_key"], case["cache_tokens"], strict=True)
    ):
        if state != -3:
            resident[request, : length // BLOCK] = 0
            hot[request, : count // BLOCK] = torch.arange(2, 2 + count // BLOCK, dtype=torch.int32)
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    src, dst, route_counts, copy_src, copy_dst, counts = outputs
    return dict(
        index_weights=case.get("weights_override", weights),
        query_dequant_scale=query_scale,
        query=query,
        index_key_dequant_scale=case.get("key_scale_override", key_scale),
        index_key_cache=case.get("key_override", key),
        index_block_table=case["block_table"],
        kv_block_size=case.get("kv_block_size", BLOCK),
        resident_hot_block_null_value=0,
        resident_block_table=resident.to(cache.device),
        hot_block_table=hot.to(cache.device),
        actual_seq_lengths_query=query_ends,
        actual_seq_lengths_key=actual_key,
        num_valid_rows=req_entries.new_tensor([len(states)]),
        is_first_fill=req_entries.new_tensor([int(state != -1) for state in states]),
        req_pool_entries=req_entries,
        cache_slots_pool=cache,
        topk_src_ids=src,
        topk_dst_slots=dst,
        topk_miss_counts=route_counts,
        miss_src_ids=copy_src,
        miss_dst_slots=copy_dst,
        miss_counts=counts,
    )


def _step(selector, args):
    selector.select(torch.ops._C_ascend, args)
    selector.worker.join()


def visible_lengths(case: dict[str, object]) -> list[int]:
    result: list[int] = []
    for request, q in enumerate(case["q_values"]):
        for route in range(q):
            result.append(case["actual_key"][request] - (q - 1 - route))
    return result


def _expected_steady_row(old_row, *, length, capacity, selected, incoming, slots):
    """Validate offloaded victims and reconstruct the complete Pool row."""
    residents = torch.nonzero(old_row >= 0, as_tuple=False).flatten()
    assert residents.numel() == capacity
    resident_slots = old_row[residents].to(torch.int64)
    assert torch.equal(torch.sort(resident_slots).values, torch.arange(capacity, dtype=torch.int64))
    assert torch.all(old_row[old_row < 0] == INVALID_SLOT)
    assert torch.all(incoming >= 0)
    assert torch.all(residents < length) and torch.all(incoming < length)
    assert torch.all(old_row[incoming.to(torch.int64)] == INVALID_SLOT)
    assert slots.numel() == incoming.numel()
    assert torch.all((slots >= 0) & (slots < capacity))
    unique_slots, occurrences = torch.unique(slots, return_counts=True)
    assert unique_slots.numel() == slots.numel(), (
        f"Duplicate destination slots: L={length} C={capacity} misses={slots.numel()} "
        f"slots={unique_slots[occurrences > 1][:8].tolist()} "
        f"counts={occurrences[occurrences > 1][:8].tolist()}"
    )
    slot_to_source = torch.empty(capacity, dtype=torch.int64)
    slot_to_source[resident_slots] = residents
    victims = slot_to_source[slots.to(torch.int64)]
    selected = selected[selected >= 0]
    protected_sources = selected[selected < length]
    protected = torch.isin(victims, protected_sources)
    if bool(protected.any()):
        first = int(torch.nonzero(protected, as_tuple=False)[0, 0])
        raise AssertionError(
            "victim is a selected offloaded source: "
            f"source={int(victims[first])}, slot={int(slots[first])}, "
            f"incoming={int(incoming[first])}, copy_index={first}, "
            f"L={length}, C={capacity}"
        )
    expected = old_row.clone()
    expected[victims] = INVALID_SLOT
    expected[incoming.to(torch.int64)] = slots
    return expected


def _assert_topk_members(case, reference, actual, request, route):
    """Permit only cutoff changes explained by C8 rounding or the long-source tag."""
    expected = reference[route, : actual.numel()]
    expected_ids, actual_ids = set(expected.tolist()), set(actual.tolist())
    if expected_ids == actual_ids:
        return
    added, removed = actual_ids - expected_ids, expected_ids - actual_ids
    if len(expected_ids) == len(actual_ids) and added and removed:
        scores, margin = _c8_source_scores(case, request, route, sorted(added | removed))
        if not case["fp8"] and case["states"][request] != -3 and case["actual_key"][request] > PACKED_SOURCE_CAPACITY:
            scores = {
                source: struct.unpack(
                    "<f",
                    struct.pack(
                        "<I", _tagged_score_bits(struct.unpack("<I", struct.pack("<f", score))[0], source >> 17)
                    ),
                )[0]
                for source, score in scores.items()
            }
        # The built-in QLI folds and scales differently. Check each changed
        # member against the omitted members using a local per-source error,
        # rather than allowing a fixed number of arbitrary wrong IDs.
        best_omitted = max(scores[source] - margin[source] for source in removed)
        worst_added = min(scores[source] + margin[source] for source in added)
        if worst_added >= best_omitted:
            return
    raise AssertionError(
        "C8 TopK membership mismatch: " + _topk_mismatch_details(case, reference, actual, request, route)
    )


def _topk_mismatch_details(case, reference, actual, request, route):
    """Collect evidence when the TopK member validation fails.

    Scores below are independent CPU estimates, not the kernel's score
    scratch.  They help distinguish a close cutoff from source decode errors.
    """
    expected = reference[route, : actual.numel()]
    expected_ids, actual_ids = set(expected.tolist()), set(actual.tolist())
    extra, missing = sorted(actual_ids - expected_ids), sorted(expected_ids - actual_ids)
    cutoff = int(expected[-1])
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    details = dict(
        request=request,
        route=route,
        state=case["states"][request],
        Q=case["q_values"][request],
        L=case["offload_key"][request],
        C=case["cache_tokens"][request],
        searched_length=visible_lengths(case)[route],
        source_capacity=case["cache_seed"].size(1),
        query_dtype=str(query.dtype),
        key_dtype=str(key.dtype),
        weights_dtype=str(weights.dtype),
        query_scale_dtype=str(query_scale.dtype),
        key_scale_dtype=str(key_scale.dtype),
        extra_count=len(extra),
        missing_count=len(missing),
        extra=extra[:8],
        missing=missing[:8],
        official_cutoff_source=cutoff,
    )
    try:
        ids = sorted(source for source in set(extra[:8] + missing[:8] + [cutoff]) if source >= 0)
        scores, margins = _c8_source_scores(case, request, route, ids)
        details["cpu_estimated_scores"] = [
            dict(source=source, source_high=source >> 17, score=scores[source], margin=margins[source])
            for source in ids
        ]
    except Exception as error:
        details["score_diagnostic_error"] = str(error)
    return json.dumps(details, ensure_ascii=False)


def assert_correctness(
    case: dict[str, object],
    *,
    reference=None,
    cache=None,
    selector=None,
):
    """Check official full-causal TopK and reconstruct the exact Pool image."""
    cache = case["cache_seed"].clone() if cache is None else cache
    outputs = make_outputs(case)
    if selector is None:
        selector = _selector(case, cache)
    before = cache.cpu().clone()
    if reference is None:
        reference = native_topk(case)
    reference = reference.cpu().reshape(-1, TOPK)
    _step(selector, _selector_args(case, cache, outputs))
    assert (selector.state.cpu()[case["req_entries"], 1] == 1).all()
    src, dst, route_miss, miss_src, miss_dst, miss_count = [x.cpu() for x in outputs]
    observed = cache.cpu()
    expected = before.clone()
    visible_lengths_by_route = visible_lengths(case)
    ends = case["query_ends"]
    for request, (start, end) in enumerate(zip([0] + ends[:-1], ends, strict=True)):
        state = case["states"][request]
        row = case["req_entries"][request]
        length = case["offload_key"][request]
        capacity = case["cache_tokens"][request]
        route_sources = []
        route_misses = []
        for route in range(start, end):
            visible = visible_lengths_by_route[route]
            valid = min(visible, TOPK)
            chosen = src[route, 0, :valid]
            assert bool(((chosen >= 0) & (chosen < visible)).all()), (request, route, visible)
            assert chosen.unique().numel() == valid, (request, route)
            _assert_topk_members(case, reference, chosen, request, route)
            assert bool((src[route, 0, valid:] == -1).all() and (dst[route, 0, valid:] == -1).all())
            offloaded = torch.zeros_like(chosen, dtype=torch.bool) if state == -3 else chosen < length
            missing = offloaded if state == -2 else offloaded & (before[row, chosen.long()] < 0)
            misses = chosen[missing].sort().values
            # Only the miss prefix is sorted. The hit suffix retains retrieval order.
            torch.testing.assert_close(chosen[: len(misses)], misses, msg=f"request={request} route={route}")
            assert int(route_miss[route]) == misses.numel(), (request, route)
            route_sources.append(chosen)
            route_misses.append(misses)

        union = torch.cat(route_misses).unique(sorted=True)
        count = int(miss_count[request])
        if state == -3:
            assert count == 0, request
            expected[row].fill_(INVALID_SLOT)
        elif state == -2:
            assert count == capacity, (request, count, capacity)
            sources = torch.arange(length, dtype=torch.int32)
            refill = torch.cat((union, sources[~torch.isin(sources, union)]))[:capacity]
            slots = torch.arange(capacity, dtype=torch.int32)
            torch.testing.assert_close(miss_src[request, :count], refill)
            torch.testing.assert_close(miss_dst[request, :count], slots)
            expected[row].fill_(INVALID_SLOT)
            expected[row, refill.long()] = slots
        else:
            assert count == union.numel(), (request, count, union.numel())
            torch.testing.assert_close(miss_src[request, :count], union)
            expected[row] = _expected_steady_row(
                before[row],
                length=length,
                capacity=capacity,
                selected=torch.cat(route_sources),
                incoming=union,
                slots=miss_dst[request, :count],
            )
        for route, chosen in zip(range(start, end), route_sources, strict=True):
            slots = expected[row, chosen.long()].clone()
            if state == -3:
                slots.fill_(-1)
            else:
                resident = chosen >= length
                slots[resident] = -1
            torch.testing.assert_close(dst[route, 0, : chosen.numel()], slots, msg=f"request={request} route={route}")
    torch.testing.assert_close(observed, expected, msg="Pool image, including unused rows")
    return cache, outputs, selector


def _tagged_score_bits(score_bits: int, tag: int) -> int:
    """Reference the 4-bit source-high tag written into an FP32 sort key."""

    return (score_bits & ~0xF) | tag


def _official_int8(torch_npu, query, key, weights, query_scale, key_scale, query_ends, key_lengths, table, sparse_mode):
    result = torch_npu.npu_quant_lightning_indexer(
        query,
        key,
        weights,
        query_dequant_scale=query_scale,
        key_dequant_scale=key_scale,
        query_quant_mode=0,
        key_quant_mode=0,
        actual_seq_lengths_query=query_ends,
        actual_seq_lengths_key=key_lengths,
        block_table=table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=TOPK,
        sparse_mode=sparse_mode,
        pre_tokens=torch.iinfo(torch.int64).max,
        next_tokens=torch.iinfo(torch.int64).max,
    )
    return result[0] if isinstance(result, (tuple, list)) else result


def native_topk_int8(case) -> torch.Tensor:
    """Run official quantized LI once per route with the same searched range."""
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    weights = weights.half()
    rows = []
    for route, visible in enumerate(visible_lengths(case)):
        output = _official_int8(
            case["torch_npu"],
            query[route : route + 1],
            key,
            weights[route : route + 1],
            query_scale[route : route + 1],
            key_scale,
            torch.tensor([1], dtype=torch.int32, device=query.device),
            torch.tensor([visible], dtype=torch.int32, device=query.device),
            case["route_table"][route : route + 1],
            0,
        )
        rows.append(output.reshape(-1)[:TOPK])
    return torch.stack(rows)


def _int8_source_scores(case, request, route, ids):
    """Reconstruct C8 scores and the local error from documented FP16 rounding."""
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    source = torch.tensor(ids, dtype=torch.int64, device="cpu")
    blocks = case["block_table"][request].cpu()[source // BLOCK].to(torch.int64)
    offsets = source % BLOCK
    keys = torch.empty((len(ids), HEAD_DIM), dtype=torch.int8, device="cpu")
    ks = torch.empty(len(ids), dtype=torch.float16, device="cpu")
    # Copy only the touched physical blocks and gather on CPU. The score
    # oracle does not depend on NPU advanced indexing for INT8 tensors.
    for block in blocks.unique().tolist():
        positions = (blocks == block).nonzero(as_tuple=True)[0]
        keys[positions] = key[block, :, 0].cpu()[offsets[positions]]
        ks[positions] = key_scale[block, :, 0].cpu()[offsets[positions]]
    keys, ks = keys.double(), ks.double()
    dot = (keys @ query[route].cpu().double().T).clamp_min(0)
    folded = query_scale[route].cpu().double() * weights[route].cpu().double()
    exact_products = (dot / 1024) * folded * ks[:, None]
    rounded_products = (dot / 1024).half().double() * folded.half().double() * ks[:, None]
    rounded_score = rounded_products.sum(dim=1)
    error = (rounded_products - exact_products).abs().sum(dim=1)
    error += exact_products.abs().sum(dim=1) * (torch.finfo(torch.float16).eps + 2**-18)
    return dict(zip(ids, rounded_score.tolist(), strict=True)), dict(zip(ids, error.tolist(), strict=True))


def quantize_fp8(tensor: torch.Tensor, torch_npu) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the same device quantizer as the A5 operator's callers."""
    quantized = torch.empty_like(tensor, dtype=torch.float8_e4m3fn)
    scales = torch.empty(tensor.shape[:-1], dtype=torch.float32, device=tensor.device)
    # Bound the temporary allocation for the 2M-token physical key pool.
    for begin in range(0, tensor.shape[0], 1024):
        block = tensor[begin : begin + 1024]
        values, scale = torch_npu.npu_dynamic_quant(block, dst_type=torch.float8_e4m3fn)
        quantized[begin : begin + len(block)].copy_(values.reshape_as(block))
        scales[begin : begin + len(block)].copy_(scale.reshape(block.shape[:-1]).float())
    return quantized, scales


def _official_fp8(torch_npu, query, key, weights, query_scale, key_scale, query_ends, key_lengths, table, sparse_mode):
    result = torch_npu.npu_quant_lightning_indexer(
        query=query,
        key=key,
        weights=weights,
        query_dequant_scale=query_scale,
        key_dequant_scale=key_scale,
        query_quant_mode=0,
        key_quant_mode=0,
        actual_seq_lengths_query=query_ends,
        actual_seq_lengths_key=key_lengths,
        block_table=table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=TOPK,
        sparse_mode=sparse_mode,
        pre_tokens=torch.iinfo(torch.int64).max,
        next_tokens=torch.iinfo(torch.int64).max,
    )
    if isinstance(result, torch.Tensor):
        return result
    return next(
        value
        for value in result
        if isinstance(value, torch.Tensor) and value.dtype == torch.int32 and value.numel() == query.size(0) * TOPK
    )


def native_topk_fp8(case, *, sparse_mode=3) -> torch.Tensor:
    """Run official quantized LI once per route with the same searched range."""
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    rows = []
    for route, visible in enumerate(visible_lengths(case)):
        output = _official_fp8(
            case["torch_npu"],
            query[route : route + 1],
            key,
            weights[route : route + 1],
            query_scale[route : route + 1],
            key_scale,
            torch.tensor([1], dtype=torch.int32, device=query.device),
            torch.tensor([visible], dtype=torch.int32, device=query.device),
            case["route_table"][route : route + 1],
            sparse_mode,
        )
        rows.append(output.reshape(-1)[:TOPK])
    return torch.stack(rows)


def _fp8_source_scores(case, request, route, ids):
    """Reference FP8 dot, ReLU, FP32 weighting and BF16 score rounding."""
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    source = torch.tensor(ids, dtype=torch.int64, device="cpu")
    blocks = case["block_table"][request].cpu()[source // BLOCK].long()
    offsets = source % BLOCK
    keys = torch.empty((len(ids), HEAD_DIM), dtype=torch.float64, device="cpu")
    scales = torch.empty(len(ids), dtype=torch.float64, device="cpu")
    for block in blocks.unique().tolist():
        positions = (blocks == block).nonzero(as_tuple=True)[0]
        keys[positions] = key[block, :, 0].float().cpu()[offsets[positions]].double()
        scales[positions] = key_scale[block, :, 0].cpu()[offsets[positions]].double()
    dot = (keys @ query[route].float().cpu().double().T).clamp_min(0)
    folded = query_scale[route].cpu().double() * weights[route].cpu().double()
    products = dot * folded * scales[:, None]
    exact = products.sum(dim=1)
    rounded = exact.to(torch.bfloat16).double()
    # Bound FP32 accumulation and BF16 rounding locally at the cutoff.
    error = products.abs().sum(dim=1) * (2.0**-16)
    error += rounded.abs() * (torch.finfo(torch.bfloat16).eps / 2)
    return dict(zip(ids, rounded.tolist(), strict=True)), dict(zip(ids, error.tolist(), strict=True))


def quantize(case, tensor):
    if case["fp8"]:
        return quantize_fp8(tensor, case["torch_npu"])
    return quantize_int8(tensor)


def native_topk(case):
    if case["fp8"]:
        return native_topk_fp8(case)
    return native_topk_int8(case)


def _c8_source_scores(case, request, route, ids):
    if case["fp8"]:
        return _fp8_source_scores(case, request, route, ids)
    return _int8_source_scores(case, request, route, ids)


ROUTE_STATE_CASES = [
    pytest.param(routes, heads, state, id=f"q{routes}-h{heads}-{label}")
    for routes in range(1, MAX_ROUTES + 1)
    for heads in (32, 64)
    for state, label in ((-3, "resident"), (-2, "first-fill"), (-1, "steady"))
]


@pytest.mark.parametrize(("routes", "heads", "state"), ROUTE_STATE_CASES)
def test_qlih_route_state_matrix(npu, routes, heads, state):
    assert_correctness(build_device_case(npu, heads, [routes], [state]))


@pytest.mark.parametrize(
    ("routes", "length", "capacity"),
    [(1, 8320, 8192), (4, 16256, 12288)],
)
def test_qlih_steady_replacement_then_all_hit(npu, routes, length, capacity):
    case = build_device_case(npu, 64, [routes], [-1], length, cache_capacity=capacity)
    reference = native_topk(case)
    cache, outputs, selector = assert_correctness(case, reference=reference)
    assert int(outputs[-1][0]) > 0
    previous_cache = cache.clone()
    cache, outputs, _ = assert_correctness(case, reference=reference, cache=cache, selector=selector)
    assert int(outputs[-1][0]) == 0
    torch.testing.assert_close(cache, previous_cache)


@pytest.mark.parametrize("length", [64000, 65536])
def test_a5_qlih_mtp3_hot_keys_across_prefetch_boundary(npu, length):
    """Check both passes of the A5 score gather across uneven and striped TopK shards."""
    if not npu[1]:
        pytest.skip("requires A5 FP8 QLIH")
    batch, capacity = 6, 5 * TOPK
    case = build_device_case(npu, 32, [4] * batch, [-1] * batch, length, cache_capacity=capacity)
    # Limit the union to about two TopK rows so refills leave eligible slots in both halves.
    for name in ("query", "weights"):
        case[name] = case[name][::2].repeat_interleave(2, dim=0)
    cache, outputs, group = assert_correctness(case)

    # The old slot map is the identity. All old sources are visible to all four queries.
    scores = group.worker.score_buffer(cache.size(1))[:batch, :, :capacity].cpu().int()
    expected = scores.amin(dim=1)
    # QLIH stores packed uint16 keys in the last 16K entries of the uint16 view of miss_dst.
    packed = outputs[4].cpu().view(torch.uint16)[:, -16384:][:, :capacity].int()
    slots = torch.arange(capacity)
    bitmap = group.bitmap.cpu()[case["req_entries"]]
    eligible = ((bitmap[:, slots // 32] >> (slots % 32)) & 1) == 0
    assert eligible[:, : capacity // 2].any(dim=1).all()
    assert eligible[:, capacity // 2 :].any(dim=1).all()
    torch.testing.assert_close(packed[eligible], expected[eligible])


@pytest.mark.parametrize("heads", [32, 64])
def test_qlih_first_fill_to_steady(npu, heads):
    case = build_device_case(npu, heads, [4], [-2], 16256, cache_capacity=12288)
    reference = native_topk(case)
    cache, outputs, selector = assert_correctness(case, reference=reference)
    assert int(outputs[-1][0]) == 12288
    previous_cache = cache.clone()
    case["states"] = [-1]
    cache, outputs, _ = assert_correctness(case, reference=reference, cache=cache, selector=selector)
    assert int(outputs[-1][0]) == 0
    torch.testing.assert_close(cache, previous_cache)


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize(
    ("routes", "states"),
    [
        ((1, 1, 1), (-3, -2, -1)),
        ((1, 2, 3), (-1, -2, -3)),
        ((1, 4, 2), (-2, -1, -1)),
        ((4, 4, 4), (-1, -3, -2)),
    ],
)
def test_qlih_mixed_requests(npu, heads, routes, states):
    assert_correctness(build_device_case(npu, heads, routes, states))


@pytest.mark.parametrize(
    ("routes", "length", "last_visible", "state"),
    [(1, 0, 1, -3), (4, 0, 4, -3), (2, 1920, 2048, -3), (4, 131200, 131328, -1)],
)
def test_qlih_causal_and_long_boundaries(npu, routes, length, last_visible, state):
    assert_correctness(build_device_case(npu, 32, [routes], [state], length, last_visible=last_visible))


def pad_index_storage(tensor, padding, guard):
    # FP8 fill/copy is not required when constructing the padded view.
    is_fp8 = tensor.dtype == torch.float8_e4m3fn
    values = tensor.view(torch.uint8) if is_fp8 else tensor
    block_elements = values[0].numel()
    backing = values.new_full((len(values) + 1, block_elements + padding), guard)
    view = backing[1:, :block_elements].view(values.shape)
    view.copy_(values)
    assert view.stride(0) == block_elements + padding
    assert view.storage_offset() == view.stride(0)
    return view.view(torch.float8_e4m3fn) if is_fp8 else view


@pytest.mark.parametrize("heads", [32, 64])
def test_qlih_graph_replay_ignores_inactive_rows(npu, heads):
    case = build_device_case(npu, heads, [1, 4], [-3, -2], 4096)
    if heads == 64:
        _, _, key, key_scale, weights = _quantized_inputs(case)
        case["key_override"] = pad_index_storage(key, 96, 0x7E if case["fp8"] else 127)
        case["key_scale_override"] = pad_index_storage(key_scale, 9, 4)
        if case["fp8"]:
            case["weights_override"] = pad_index_storage(weights, 8, 4)
    cache = case["cache_seed"].clone()
    outputs = make_outputs(case)
    expected_cache, expected, _ = assert_correctness(case)
    selector = _selector(case, cache)
    args = _selector_args(case, cache, outputs)
    valid = args["num_valid_rows"]
    valid.zero_()

    def reset():
        cache.copy_(case["cache_seed"])
        for output in outputs:
            output.fill_(-313)

    reset()
    _step(selector, args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        _step(selector, args)

    for active in (0, 2, 0):
        reset()
        valid.fill_(active)
        graph.replay()
        torch.npu.synchronize()
        if active:
            torch.testing.assert_close(cache, expected_cache)
            for index in (0, 1, 2, 5):
                torch.testing.assert_close(outputs[index], expected[index])
            # Only the committed plan prefix is defined, the tail may hold score scratch.
            for b, count in enumerate(expected[-1].tolist()):
                for index in (3, 4):
                    torch.testing.assert_close(outputs[index][b, :count], expected[index][b, :count])
        else:
            torch.testing.assert_close(cache, case["cache_seed"])
            for tensor, value in zip(outputs[:3], (-1, -1, 0), strict=True):
                assert (tensor.cpu() == value).all()
            assert outputs[-1].cpu().count_nonzero() == 0


@pytest.mark.parametrize("block_size", [3, 8192])
def test_qlih_invalid_kv_block_size(npu, block_size):
    case = build_device_case(npu, 32, [1], [-3], 2048)
    case["kv_block_size"] = block_size
    with pytest.raises(RuntimeError, match="kv_block_size"):
        cache = case["cache_seed"].clone()
        _step(_selector(case, cache), _selector_args(case, cache, make_outputs(case)))


def _check_fe_selection(scores, previous_cursor, used_slots, reverse, bitmap, candidates, count):
    """Recompute the AICPU candidate list from full source scores and the committed slot owners."""
    slots = torch.arange(len(reverse))
    used = torch.zeros_like(slots, dtype=torch.bool)
    used[used_slots] = True
    assert torch.equal(((bitmap[slots // 32] >> (slots % 32)) & 1).bool(), used)

    # With 10,240 slots and at most 4 * 2,048 selections the sample path is
    # always taken. All offloaded sources precede the causal resident tail.
    window = (slots + previous_cursor) % len(slots)
    window = window[~used[window]][:4096]
    keys = scores[:, reverse[window].long()].amin(dim=0)
    samples = keys[torch.arange(256) * len(window) // 256].sort().values
    threshold = samples[(len(candidates) * len(samples) - 1) // len(window)]
    expected = torch.cat((window[keys < threshold], window[keys == threshold]))[: len(candidates)]
    assert count == len(expected)
    assert torch.equal(candidates[:count], expected)
    return expected


def _check_qlih_step(case, reference, outputs, before, entries, prior):
    """Reconstruct the whole pool from the public QLIH copy plans, including unused rows."""
    src, dst, route_counts, copy_src, copy_dst, counts = [tensor.cpu() for tensor in outputs]
    expected = before.clone()
    visible = visible_lengths(case)
    used_slots = []
    begin = 0
    for b, row in enumerate(entries):
        length, capacity = case["offload_key"][b], case["cache_tokens"][b]
        end = case["query_ends"][b]
        misses = []
        for route in range(begin, end):
            chosen = src[route, 0].long()
            assert chosen.unique().numel() == TOPK and chosen.min() >= 0 and chosen.max() < visible[route]
            _assert_topk_members(case, reference, chosen, b, route)
            missing = chosen[(chosen < length) & (before[row, chosen] < 0)].sort().values
            assert route_counts[route] == len(missing)
            assert torch.equal(chosen[: len(missing)], missing)
            misses.append(missing)

        union = torch.cat(misses).unique(sorted=True)
        count = int(counts[b])
        selected = src[begin:end, 0].long()
        slots = copy_dst[b, :count]
        if row not in prior:
            assert count == capacity
            sources = torch.arange(length)
            refill = torch.cat((union, sources[~torch.isin(sources, union)]))[:capacity]
            assert torch.equal(copy_src[b, :count], refill)
            assert torch.equal(slots, torch.arange(capacity))
            expected[row, refill] = slots
        else:
            assert count == len(union)
            assert torch.equal(copy_src[b, :count], union)
            expected[row] = _expected_steady_row(
                before[row], length=length, capacity=capacity, selected=selected.flatten(), incoming=union, slots=slots
            )
            if count:
                # FE first, then slots unused in both steps, then slots used
                # last step. Never require an order within a priority class.
                previous_used, prepared = prior[row]
                priority = torch.ones(capacity, dtype=torch.int32)
                priority[previous_used] = 2
                priority[prepared] = 0
                protected = before[row, selected]
                priority[protected[protected >= 0].long()] = 3
                assert torch.equal(priority[slots.long()], priority.sort().values[:count])
        mapped = expected[row, selected]
        assert torch.all(mapped[selected < length] >= 0)
        mapped[selected >= length] = -1
        assert torch.equal(dst[begin:end, 0], mapped)
        used_slots.append(mapped[mapped >= 0].long())
        begin = end
    return expected, used_slots


@pytest.mark.parametrize(("routes", "offload", "pad"), [((4, 4), 32768, 0), ((1, 2, 3, 4), 65536, 2)])
def test_a3_qlih_fe_mtp3_graph_reorder(npu, routes, offload, pad):
    """Replay two INT8 MTP3 groups sharing one eviction stream across fills, hits and request reordering."""
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.hisparse.qlih_fe import EvictionStream, QlihFeGroup

    if get_ascend_device_type() is not AscendDeviceType.A3:
        pytest.skip("requires A3 INT8 QLIH and AICPU FE")

    batch, capacity = len(routes), 10240
    case = build_device_case(npu, 32, routes, [-2] * batch, offload, cache_capacity=capacity)
    if pad:
        # Cross a score tile with four visible lengths and leave two graph
        # rows outside the final cumulative query length.
        case["actual_key"] = [offload + max(routes)] * batch
        case["metadata"][1].fill_(case["actual_key"][0])
        for key in ("query", "weights"):
            case[key] = torch.cat((case[key], case[key][:pad]))
    case["weights"].abs_()
    seed = case["cache_seed"]
    pool, width = seed.shape
    pool_entries = case["metadata"][2]
    worker = EvictionStream(seed.device, pool - 1, pool_entries, torch.int8)
    worker.epochs[:-1].copy_(torch.arange(1, pool, dtype=torch.int32, device=seed.device))
    scores = worker.score_buffer(width)[:batch].view(torch.int16)
    snapshot = worker.snapshot[:batch]
    # Distinct queries and budgets make either scratch buffer's premature reuse observable.
    second = dict(case, query=-case["query"], cache_tokens=[capacity + BLOCK] * batch)
    native = torch.ops._C_ascend
    groups = []
    for data in (case, second):
        forward = seed.clone()
        outputs = make_outputs(data)
        groups.append(
            SimpleNamespace(
                data=data,
                selector=QlihFeGroup(worker, data["cache_tokens"][0]),
                args=_selector_args(data, forward, outputs),
                outputs=outputs,
                reference=native_topk_int8(data).cpu(),
                keys=torch.empty_like(scores),
                snapshot=torch.empty_like(snapshot),
                expected=seed.cpu(),
                prior={},
            )
        )

    def step():
        for group in groups:
            group.selector.select(native, group.args)
            # These reads on the model stream may overlap FE. Only the next
            # selector (or the final join) waits before scratch can be reused.
            group.keys.copy_(scores)
            group.snapshot.copy_(snapshot)
        worker.join()

    step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()
    torch.npu.synchronize()
    for group in groups:
        group.args["cache_slots_pool"].copy_(seed)
        group.selector.reverse.fill_(-1)
        group.selector.state.zero_()
        group.selector.bitmap.zero_()
        group.selector.counts.zero_()

    order = case["req_entries"]
    # Moving the pool rows under fixed query inputs gives each request a new
    # selection. More than 1,024 misses force a supplement beyond FE's list.
    for iteration, entries in enumerate((order, order, order[::-1], order[::-1])):
        first = iteration == 0
        pool_entries.copy_(pool_entries.new_tensor(entries))
        scores.fill_(-1)
        for group in groups:
            group.args["is_first_fill"].fill_(int(first))
            group.previous = group.selector.state.cpu()
            for tensor in group.outputs:
                tensor.fill_(-313)
        graph.replay()
        torch.npu.synchronize()
        assert not torch.equal(groups[0].keys.cpu()[:, :, :offload], groups[1].keys.cpu()[:, :, :offload])
        for group in groups:
            op = group.selector
            group.expected, used = _check_qlih_step(
                group.data, group.reference, group.outputs, group.expected, entries, group.prior
            )
            assert torch.equal(group.args["cache_slots_pool"].cpu(), group.expected)
            if pad:
                for tensor, value in zip(group.outputs[:3], (-1, -1, 0), strict=True):
                    assert (tensor[-pad:].cpu() == value).all()
            if iteration == 2:
                assert (group.outputs[-1].cpu() > op.candidates.shape[1]).any()
            elif not first:
                assert group.outputs[-1].cpu().count_nonzero() == 0

            keys = group.keys.cpu().view(torch.uint16).int()
            for b, row in enumerate(entries):
                length = group.data["offload_key"][b]
                budget = group.data["cache_tokens"][b]
                mode = 4 if first else 5  # REBUILD, STEADY
                q = routes[b]
                actual = group.data["actual_key"][b]
                assert group.snapshot[b].tolist() == [mode, row, row + 1, q, actual, budget, (1 << q) - 1, length]
                offloaded_keys = keys[b, :q, :length]
                assert (offloaded_keys != 0xFFFF).all()
                assert (offloaded_keys.amin(dim=1) < offloaded_keys.amax(dim=1)).all()
                owners = op.reverse[row].cpu().long()
                assert ((owners >= 0) & (owners < length)).all()
                assert torch.equal(group.expected[row, owners], torch.arange(budget))
                cursor = int(group.previous[row, 3])
                assert op.state[row].tolist() == [row + 1, 1, budget, (cursor + 4099) % budget]
                prepared = _check_fe_selection(
                    keys[b, :q],
                    cursor,
                    used[b],
                    owners,
                    op.bitmap[row].cpu(),
                    op.candidates[row].cpu(),
                    op.counts[row].item(),
                )
                group.prior[row] = used[b], prepared


@pytest.mark.parametrize("visible", [65539, 91522, 91523])
def test_a5_qlih_split_mixed_slot_tags(npu, visible):
    """Mix tagged steady rows with first fill, resident and shorter query groups on striped shards."""
    if not npu[1]:
        pytest.skip("requires A5 FP8 QLIH")
    routes = [4, 4, 2, 1, 3, 4]
    # With 32 AICs the final shard of request 5 fills the 136-page map at 91522.
    # One more token forces all its shards back to plain source ids.
    offload = visible // BLOCK * BLOCK
    case = build_device_case(npu, 32, routes, [-1, -2, -1, -3, -1, -1], offload, cache_capacity=5 * TOPK)
    case["actual_key"] = [visible] * len(routes)
    case["metadata"][1].fill_(visible)
    # The last source is resident and visible only to the final route of each request.
    case["weights"][-1, 0] = 8
    case["key"].view(-1, HEAD_DIM)[visible - 1] = case["query"][-1, 0] * 8
    _, outputs, _ = assert_correctness(case)
    assert visible - 1 in outputs[0][-1, 0].cpu()
    assert 0 < int(outputs[2][-1]) < TOPK


def test_a5_qlih_split_slot_tag_boundaries(npu):
    """Carry the highest hot slot and the highest 17-bit source through a multi-pass merge."""
    if not npu[1]:
        pytest.skip("requires A5 FP8 QLIH")
    length, capacity = PACKED_SOURCE_CAPACITY, 16384
    case = build_device_case(npu, 32, [4], [-1], length, last_visible=length, cache_capacity=capacity)
    case["weights"][3, 0] = 8
    keys = case["key"].view(-1, HEAD_DIM)
    keys[capacity - 1] = case["query"][3, 0] * 8
    keys[length - 1] = case["query"][3, 0] * 8
    _, outputs, _ = assert_correctness(case)
    selected = outputs[0][3, 0].cpu()
    assert capacity - 1 in selected and length - 1 in selected

    # Neither -1 nor a raw slot equal to the packed miss tag is a valid forward entry.
    # Inspect the rejected plan directly. FE reports invalid snapshots as device errors.
    cache = case["cache_seed"].clone()
    group = _selector(case, cache)
    for invalid in (-1, 0x7FFE):
        cache[case["req_entries"][0], length - 1] = invalid
        outputs = make_outputs(case)
        torch.ops._C_ascend.hisparse_fused_quant_lightning_indexer_hit(
            **_selector_args(case, cache, outputs),
            req_epochs=group.worker.epochs,
            row_state=group.state,
            evict_slots=group.candidates,
            evict_counts=group.counts,
            used_slot_bitmap=group.bitmap,
            slot_src_pool=group.reverse,
            score_keys=group.worker.score_buffer(cache.size(1))[:1],
            snapshot=group.worker.snapshot[:1],
        )
        assert int(group.worker.snapshot[0, 0]) == -1
        for tensor, value in zip(outputs[:3], (-1, -1, 0), strict=True):
            assert (tensor.cpu() == value).all()
        assert int(outputs[-1][0]) == 0
