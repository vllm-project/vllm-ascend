# SPDX-License-Identifier: Apache-2.0
"""HiSparse Copy-SFA checks adapted from the standalone correctness and sweep suites."""

from dataclasses import dataclass
from itertools import accumulate

import pytest
import torch


@pytest.fixture(scope="module")
def device_encoding():
    pytest.importorskip("torch_npu")
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

    bootstrap_custom_op_env()
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")

    device = torch.device("npu", torch.npu.current_device())
    device_type = get_ascend_device_type()
    if device_type not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip(f"HiSparse Copy-SFA is unavailable on {device_type.name}")
    assert enable_custom_op(), "vLLM Ascend custom operators failed to load"
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    try:
        yield device, "fp8" if device_type is AscendDeviceType.A5 else "int8"
    finally:
        torch.set_num_threads(threads)


TOPK, COPY, ROW, POISON, OUTPUT_SENTINEL = 2048, 32768, 656, -91, -13.0


def default_query_miss(union):
    # Nearest feasible M to U/3, e.g. U=301 gives M=100.
    candidates = [m for m in range((union + 3) // 4, min(union, 2048) + 1) if (4 * m - union) % 3 == 0]
    if not candidates:
        raise ValueError(f"no equal-query intersection/private construction for U={union}")
    return min(candidates, key=lambda m: (abs(3 * m - union), m))


def miss_partition(union, per_query):
    """Four equal-sized sets: one common intersection and four private parts."""
    if not 0 <= per_query <= TOPK or not per_query <= union <= 4 * per_query:
        raise ValueError("require 0 <= M <= 2048 and M <= U <= 4*M")
    numerator = 4 * per_query - union
    if numerator % 3:
        raise ValueError("4*M-U must be divisible by 3; adjust --miss-union/--miss-query")
    common = numerator // 3
    return common, per_query - common


def partition_miss_slots(union, per_query, generator):
    common, private = miss_partition(union, per_query)
    shuffled = torch.randperm(union, generator=generator)
    shared = shuffled[:common]
    result = []
    for query in range(4):
        unique = shuffled[common + query * private : common + (query + 1) * private]
        selected = torch.cat((shared, unique))
        result.append(selected[torch.randperm(per_query, generator=generator)])
    return result


def check_attention(actual, golden):
    actual = actual.detach().cpu().float()
    if not torch.isfinite(actual).all():
        raise AssertionError("Attention contains NaN/Inf")
    error = (actual - golden).abs()
    relative = error.flatten(1).norm(dim=1) / golden.flatten(1).norm(dim=1).clamp_min(1e-7)
    bad = (~torch.isclose(actual, golden, atol=0.008, rtol=0.05)).flatten(1).any(1) | (relative > 0.08)
    if bad.any():
        raise AssertionError(
            f"Attention rows={bad.nonzero().flatten().tolist()[:8]} "
            f"max_abs={error.max().item():.7f} rel_l2={relative.max().item():.6f}"
        )
    return error.max().item()


def packed_tokens(tokens, request, seed, kv_encoding="fp8"):
    # Counter-based data: golden can reconstruct the original logical KV without
    # consulting the tested mapping/output cache or retaining a second full DRAM.
    ids = tokens.long().reshape(-1, 1)
    dims = torch.arange(512).reshape(1, -1)
    code = (ids * 1103515245 + dims * 12345 + request * 69069 + seed * 97) & 0x7FFFFFFF
    codes = (code >> 8) % 61 - 30
    if kv_encoding == "fp8":
        latent = (codes.float() / 16).to(torch.float8_e4m3fn)
    elif kv_encoding == "int8":
        latent = codes.to(torch.int8)
    else:
        raise ValueError(f"unsupported C8 encoding {kv_encoding!r}")
    rope_code = ids * 1664525 + torch.arange(64).reshape(1, -1) * 1013904223 + seed + request * 17
    rope = (((rope_code >> 7) % 43 - 21).float() / 64).to(torch.bfloat16)
    scales = 0.02 + ((ids + torch.arange(4) + request) % 13).float() * 0.003
    if kv_encoding == "int8":
        scales = scales / 16  # comparable real-valued KV magnitudes; not FP8 byte reinterpretation
    return torch.cat((latent.view(torch.int8), rope.view(torch.int8), scales.view(torch.int8)), -1)


@dataclass
class Case:
    query: torch.Tensor
    dram: torch.Tensor
    initial: torch.Tensor
    metadata: list
    null_value: int
    selections: list
    seed: int
    page: int
    scale: float = 576**-0.5
    kv_encoding: str = "fp8"

    def golden(self):
        result = torch.zeros((*self.query.shape[:2], 512), dtype=torch.float32)
        for t, (b, ids) in enumerate(self.selections):
            if not len(ids):
                continue
            raw = packed_tokens(ids, b, self.seed, self.kv_encoding)
            value = raw[:, :512].contiguous()
            if self.kv_encoding == "fp8":
                value = value.view(torch.float8_e4m3fn)
            value = value.float()
            scales = raw[:, 640:].contiguous().view(torch.float32)
            value = (value * scales.repeat_interleave(128, -1)).to(self.query.dtype).float()
            rope = raw[:, 512:640].contiguous().view(torch.bfloat16).to(self.query.dtype).float()
            key = torch.cat((value, rope), -1)
            result[t] = ((self.query[t].float() @ key.T) * self.scale).softmax(-1) @ value
        return result

    def expected_cache(self, active=None):
        source, resident, hot, ends, lens, fill, src, dst, qm, cs, cd, cc = self.metadata
        result = self.initial.clone()
        rows = result.view(-1, ROW)
        for b in range(len(ends) if active is None else active):
            n = int(cc[b])
            ids = cs[b, 0, :n].long()
            slots = cd[b, 0, :n].long()
            physical = hot[b, slots // self.page].long() * self.page + slots % self.page
            rows[physical] = packed_tokens(ids, b, self.seed, self.kv_encoding)
        return result


def make_case(
    *,
    batch=3,
    routes=4,
    heads=64,
    source_len=8192,
    cache=4096,
    union=100,
    per_query=None,
    page=128,
    null_value=0,
    first_fill=None,
    valid=None,
    dtype=torch.bfloat16,
    resident_zero=False,
    resident_tokens=256,
    seed=7,
    dram_data=None,
    logical_seed=None,
    kv_encoding="fp8",
):
    if isinstance(routes, int):
        routes = [routes] * batch
    if len(routes) != batch or any(r < 1 or r > 16 for r in routes):
        raise ValueError("routes must supply 1..16 queries per request")
    if not (0 < page <= 4096 and page & (page - 1) == 0):
        raise ValueError("page must be a power of two in 1..4096")
    if source_len % page or cache % page or cache < TOPK or cache > COPY:
        raise ValueError("source/cache must be page aligned; 2048<=C<=32768")
    unions = [union] * batch if isinstance(union, int) else list(union)
    if len(unions) != batch or any(u < 0 or u > cache or (per_query is None and u > TOPK) for u in unions):
        raise ValueError("union must fit the Hot cache and be <= 2048 for fully shared misses")
    if per_query is not None:
        for count in unions:
            miss_partition(count, per_query)
        if any(r != 4 for r in routes):
            raise ValueError("explicit U/M workload requires R=4")
    first_fill = first_fill or [False] * batch
    t = sum(routes)
    valid = [TOPK] * t if valid is None else list(valid)
    if len(valid) != t or any(v < 0 or v > TOPK for v in valid):
        raise ValueError("valid TopK lengths must be in 0..2048")
    g = torch.Generator().manual_seed(seed)
    nsource, nhot = source_len // page, cache // page
    nresident = (resident_tokens + page - 1) // page
    resident_len = nresident * page
    if source_len < resident_len + cache + max(unions) + max(routes):
        raise ValueError("source_len must leave space for private misses beyond resident+cache")
    source = torch.stack([1 + b * nsource + torch.randperm(nsource, generator=g).int() for b in range(batch)])
    # Resident may be narrower than Source. All later logical pages are offloaded.
    resident = torch.full((batch, max(1, nresident + 1)), null_value, dtype=torch.int32)
    hot = torch.stack([b * (nhot + nresident) + torch.randperm(nhot, generator=g).int() for b in range(batch)])
    for b in range(batch):
        resident[b, :nresident] = b * (nhot + nresident) + nhot + torch.arange(nresident, dtype=torch.int32)
    if resident_zero:
        if null_value == 0 or nresident == 0:
            raise ValueError("resident page zero needs a nonzero null and resident tokens")
        old = int(resident[0, 0])
        hot[0, hot[0] == 0] = old
        resident[0, 0] = 0
    dram = torch.full((1 + batch * nsource, page, 1, ROW), POISON, dtype=torch.int8) if dram_data is None else dram_data
    initial = torch.full((batch * (nhot + nresident), page, 1, ROW), POISON, dtype=torch.int8)
    for b in range(batch):
        if dram_data is None:
            for begin in range(0, source_len, 2048):
                ids = torch.arange(begin, min(begin + 2048, source_len))
                physical = source[b, ids // page].long() * page + ids % page
                dram.view(-1, ROW)[physical] = packed_tokens(ids, b, seed, kv_encoding)
        ids = torch.arange(resident_len)
        physical = resident[b, ids // page].long() * page + ids % page
        initial.view(-1, ROW)[physical] = packed_tokens(ids, b, seed, kv_encoding)
    ends = torch.tensor(list(accumulate(routes)), dtype=torch.int32)
    lens = torch.full((batch,), source_len, dtype=torch.int32)
    fill = torch.tensor(first_fill, dtype=torch.int32)
    src = torch.full((t, 1, TOPK), -1, dtype=torch.int32)
    dst = torch.full_like(src, -1)
    qm = torch.zeros(t, dtype=torch.int32)
    cs = torch.full((batch, 1, COPY), -1, dtype=torch.int32)
    cd = torch.full_like(cs, -1)
    cc = torch.zeros(batch, dtype=torch.int32)
    selections = []
    if logical_seed is not None:
        # Keep logical selections/Q identical when sweeping page size; only
        # physical page permutation changes. Legacy fixtures keep their RNG.
        g.manual_seed(logical_seed)
    start = 0
    for b, r in enumerate(routes):
        union = unions[b]
        cached = torch.arange(resident_len, resident_len + cache)
        miss_ids = (
            resident_len + cache + torch.randperm(source_len - resident_len - cache - max(routes), generator=g)[:union]
        )
        miss_slots = torch.randperm(cache, generator=g)[:union]
        if per_query is not None:
            selected = partition_miss_slots(union, per_query, g)
        else:
            selected = [torch.randperm(union, generator=g) for _ in range(r)]
        eligible_hit = torch.ones(cache, dtype=torch.bool)
        eligible_hit[miss_slots] = False
        hit_slots = eligible_hit.nonzero().flatten()
        used = set()
        for route in range(r):
            q = start + route
            pick = selected[route][: valid[q]]
            used.update(pick.tolist())
            m = len(pick)
            qm[q] = m
            ids, slots = miss_ids[pick], miss_slots[pick]
            count = valid[q] - m
            nr = min(resident_len, count // 3)
            resident_ids = torch.randperm(resident_len, generator=g)[:nr]
            hs = hit_slots[torch.randperm(len(hit_slots), generator=g)[: count - nr]]
            if nr + len(hs) != count:
                raise ValueError("cache too small for the selected miss/hit union")
            ids = torch.cat((ids, resident_ids, cached[hs]))
            slots = torch.cat((slots, torch.full((nr,), -1), hs))
            src[q, 0, : valid[q]] = ids.int()
            dst[q, 0, : valid[q]] = slots.int()
            selections.append((b, ids))
        used = torch.tensor(sorted(used), dtype=torch.long)
        full_cached = cached.clone()
        full_cached[miss_slots] = miss_ids
        physical = hot[b, torch.arange(cache) // page].long() * page + torch.arange(cache) % page
        if first_fill[b]:
            plan_src, plan_dst = full_cached, torch.arange(cache)
        else:
            # Leave stale/poisoned KV at miss destinations; all other hot bytes are valid.
            initial.view(-1, ROW)[physical] = packed_tokens(cached, b, seed, kv_encoding)
            initial.view(-1, ROW)[physical[miss_slots[used]]] = POISON
            plan_src, plan_dst = miss_ids[used], miss_slots[used]
        n = len(plan_src)
        cs[b, 0, :n], cd[b, 0, :n], cc[b] = plan_src.int(), plan_dst.int(), n
        start += r
    query = (torch.randn(t, heads, 576, generator=g) * 0.4).to(dtype)
    metadata = [source, resident, hot, ends, lens, fill, src, dst, qm, cs, cd, cc]
    return Case(query, dram, initial, metadata, null_value, selections, seed, page, kv_encoding=kv_encoding)


class DeviceCase:
    def __init__(self, case, device, *, padded=True):
        import torch_npu

        self.case = case
        self.query = case.query.to(device)
        blocks, page = case.initial.shape[:2]
        pad = 2 if padded else 0
        self.backing = torch.full((blocks + 1, page + pad, 1, ROW), POISON, dtype=torch.int8, device=device)
        self.hbm = self.backing[:blocks, :page] if not pad else self.backing[:blocks, 1 : page + 1]
        self.hbm.copy_(case.initial)
        self.initial_backing = self.backing.clone()
        dblocks = len(case.dram)
        self.dram_backing = torch_npu.empty_with_swapped_memory(
            (dblocks, page + pad, 1, ROW), dtype=torch.int8, device=device
        )
        self.dram = self.dram_backing[:, :page] if not pad else self.dram_backing[:, 1 : page + 1]
        self.dram_backing.zero_()
        self.dram.add_(case.dram.to(device))
        torch.npu.synchronize()
        self.meta = []
        self.table_backings = []
        for i, tensor in enumerate(case.metadata):
            if i < 3 and padded:
                backing = torch.full((len(tensor), tensor.shape[1] + i + 3), -77, dtype=torch.int32, device=device)
                view = backing[:, : tensor.shape[1]]
                view.copy_(tensor)
                self.table_backings.append(backing)
                self.meta.append(view)
            else:
                self.meta.append(tensor.to(device))
        self.output = torch.full((*case.query.shape[:2], 512), OUTPUT_SENTINEL, dtype=case.query.dtype, device=device)

    def reset(self):
        self.backing.copy_(self.initial_backing)
        self.output.fill_(OUTPUT_SENTINEL)

    def call(self):
        op = torch.ops._C_ascend.hisparse_fused_scatter_copy_quant_sparse_flash_attention
        result = op(self.query, self.hbm, self.dram, self.case.null_value, *self.meta, self.case.scale, self.output)
        assert result is None

    def verify(self, golden, active=None, queries=None):
        torch.npu.synchronize()
        actual = self.backing.cpu()
        expected = self.initial_backing.cpu()
        page = self.case.page
        view = (
            expected[: len(self.hbm), :page] if expected.shape[1] == page else expected[: len(self.hbm), 1 : page + 1]
        )
        view.copy_(self.case.expected_cache(active))
        if not torch.equal(actual, expected):
            diff = (actual != expected).nonzero()
            raise AssertionError(f"KV/guard mismatch first={diff[0].tolist()} bytes={len(diff)}")
        n = len(self.query) if queries is None else queries
        if n:
            check_attention(self.output[:n], golden[:n])
        if not bool((self.output[n:] == OUTPUT_SENTINEL).all()):
            raise AssertionError("padded query output must remain unchanged")

    def load(self, case, *, reload_dram=True):
        self.case = case
        self.query.copy_(case.query)
        for target, source in zip(self.meta, case.metadata):
            target.copy_(source)
        self.initial_backing.fill_(POISON)
        page = case.page
        view = (
            self.initial_backing[: len(self.hbm), :page]
            if self.initial_backing.shape[1] == page
            else self.initial_backing[: len(self.hbm), 1 : page + 1]
        )
        view.copy_(case.initial)
        if reload_dram:
            self.dram_backing.zero_()
            self.dram.add_(case.dram.to(self.query.device))
        torch.npu.synchronize()
        self.reset()


def dynamic_graph(device, seed, dtype, kv_encoding, heads=64):
    # H32 exercises TP2 INT8 with the same zero null value as the worker.
    opts = dict(
        batch=4,
        heads=heads,
        routes=[1, 2, 3, 4],
        seed=seed,
        null_value=0 if heads == 32 else -1,
        resident_zero=heads != 32,
        kv_encoding=kv_encoding,
        dtype=dtype,
    )
    base = make_case(**opts, union=0)
    d = DeviceCase(base, device)
    addresses = [v.data_ptr() for v in (d.hbm, d.dram, d.query, d.output, *d.meta)]
    d.meta[3].zero_()  # capture all-PAD, with deliberately invalid stale suffix plans
    d.meta[11].fill_(COPY + 1)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        d.call()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            d.call()
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()
    variants = (
        make_case(**{**opts, "routes": [4, 1, 2, 3]}, union=100),
        make_case(**{**opts, "routes": [2, 3, 4, 1]}, union=100, first_fill=[True, False, False, True]),
        make_case(**opts, union=513),
        # Reuse one graph and the same physical source pages. Vary the
        # plans across the 512-row tile and 1,024-row per-request gate,
        # then drop back below both to expose stale pre-copy decisions.
        make_case(**opts, union=[511, 512, 513, 1023], dram_data=base.dram),
        make_case(**opts, union=[0, 512, 1024, 511], dram_data=base.dram),
        make_case(**opts, union=[513, 1023, 1024, 1025], dram_data=base.dram),
        make_case(**opts, union=[0, 511, 512, 0], dram_data=base.dram),
        base,
    )
    for case in variants:
        d.load(case)
        golden = case.golden()
        for _ in range(2):
            d.reset()
            graph.replay()
            d.verify(golden)
        # Also queue reset/replay back-to-back. Per-replay verification above
        # alone masks failures at the Torch/custom-kernel task boundary.
        for _ in range(8):
            d.reset()
            graph.replay()
        d.verify(golden)
    # Test BOTH sentinel encodings and ignore all metadata behind the first one.
    case = variants[0]
    d.load(case)
    golden = case.golden()
    for active, repeat in ((2, False), (1, True), (0, False)):
        ends = case.metadata[3].clone()
        queries = int(ends[active - 1]) if active else 0
        ends[active] = queries if repeat else 0
        d.meta[3].copy_(ends)
        d.meta[11].copy_(case.metadata[11])
        d.meta[11][active:].fill_(COPY + 1)
        d.reset()
        graph.replay()
        d.verify(golden, active, queries)
    if addresses != [v.data_ptr() for v in (d.hbm, d.dram, d.query, d.output, *d.meta)]:
        raise AssertionError("graph replay changed caller-owned addresses")


def lim_union_case(seed, encoding):
    """LIM publishes one source-sorted union per request, not per-query lists."""
    case = make_case(
        batch=2, routes=4, source_len=16384, cache=8192, union=301, per_query=100, seed=seed, kv_encoding=encoding
    )
    src, dst, misses, cs, cd, counts = case.metadata[6:]
    for q, m in enumerate(misses.tolist()):
        for sl in (slice(0, m), slice(m, None)):
            order = src[q, 0, sl].argsort()
            src[q, 0, sl] = src[q, 0, sl][order]
            dst[q, 0, sl] = dst[q, 0, sl][order]
        case.selections[q] = (q // 4, src[q, 0].long())
    for b, n in enumerate(counts.tolist()):
        order = cs[b, 0, :n].argsort()
        cs[b, 0, :n] = cs[b, 0, :n][order]
        cd[b, 0, :n] = cd[b, 0, :n][order]
        # A valid-looking stale pair after the prefix must not overwrite a hit.
        cs[b, 0, n] = cs[b, 0, 0]
        cd[b, 0, n] = dst[4 * b, 0, -1]
    return case


def streams_check(device, seed, kv_encoding="fp8"):
    cases = [
        DeviceCase(make_case(batch=1, union=u, seed=seed + i, kv_encoding=kv_encoding), device)
        for i, u in enumerate((100, 513))
    ]
    goldens = [d.case.golden() for d in cases]
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    for d, stream in zip(cases, streams):
        d.reset()
        stream.wait_stream(torch.npu.current_stream())
    for _ in range(8):
        for d, stream in zip(cases, streams):
            with torch.npu.stream(stream):
                d.reset()
                d.call()
    for stream in streams:
        torch.npu.current_stream().wait_stream(stream)
    for d, golden in zip(cases, goldens):
        d.verify(golden)


def check_case(case, device):
    runner = DeviceCase(case, device)
    golden = case.golden()
    for _ in range(2):
        runner.call()
        runner.verify(golden)


@pytest.mark.parametrize("batch", [1, 4, 8, 12, 16, 24, 32])
@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("plan", [0, 100, 300, 500, "first-fill"])
def test_copy_sfa_sweep(device_encoding, batch, page, plan):
    device, encoding = device_encoding
    fill = plan == "first-fill"
    union = 0 if fill else plan
    case = make_case(
        batch=batch,
        routes=4,
        page=page,
        union=union,
        per_query=default_query_miss(union),
        first_fill=[fill] * batch,
        kv_encoding=encoding,
    )
    check_case(case, device)


@pytest.mark.parametrize("page", [64, 128, 256, 512])
@pytest.mark.parametrize("plan", ["resident-zero", "mixed-fill", "short-topk", "mtp15"])
def test_copy_sfa_page_and_request_layout(device_encoding, page, plan):
    device, encoding = device_encoding
    options = {
        "resident-zero": dict(batch=2, null_value=-1, resident_zero=True),
        "mixed-fill": dict(batch=4, routes=[1, 2, 3, 4], first_fill=[False, True, False, True]),
        "short-topk": dict(batch=1, routes=8, valid=[0, 1, 31, 32, 33, 511, 512, 2048]),
        "mtp15": dict(batch=1, routes=16, union=512),
    }
    check_case(make_case(page=page, kv_encoding=encoding, **options[plan]), device)


@pytest.mark.parametrize(
    ("union", "per_query"),
    [
        pytest.param(0, None, id="no-copy"),
        pytest.param(315, 255, id="half-tile-minus-one"),
        pytest.param(316, 256, id="half-tile"),
        pytest.param(317, 257, id="half-tile-plus-one"),
        pytest.param(301, None, id="steady-union-301"),
        pytest.param(511, None, id="union-511"),
        pytest.param(512, None, id="union-512"),
        pytest.param(513, None, id="union-513"),
        pytest.param(1023, None, id="union-1023"),
        pytest.param(1024, None, id="union-1024"),
        pytest.param(1025, None, id="union-1025"),
        pytest.param(1025, 512, id="union-1025-query-512"),
    ],
)
def test_copy_sfa_miss_boundary(device_encoding, union, per_query):
    device, encoding = device_encoding
    # The arch22 half-tile case has 20 private misses per route; the rest are shared.
    check_case(make_case(batch=2, routes=4, union=union, per_query=per_query, kv_encoding=encoding), device)


@pytest.mark.parametrize(("heads", "dtype"), [(8, torch.float16), (64, torch.float16), (128, torch.bfloat16)])
def test_copy_sfa_generic_path(device_encoding, heads, dtype):
    device, encoding = device_encoding
    case = make_case(
        batch=1,
        heads=heads,
        dtype=dtype,
        page=64,
        null_value=-1,
        resident_zero=True,
        first_fill=[True],
        kv_encoding=encoding,
    )
    check_case(case, device)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("heads", [32, 64])
def test_copy_sfa_graph_replay(device_encoding, dtype, heads):
    device, encoding = device_encoding
    dynamic_graph(device, seed=7, dtype=dtype, kv_encoding=encoding, heads=heads)


def test_copy_sfa_two_streams(device_encoding):
    device, encoding = device_encoding
    streams_check(device, seed=7, kv_encoding=encoding)


def test_copy_sfa_consumes_lim_union(device_encoding):
    device, encoding = device_encoding
    check_case(lim_union_case(7, encoding), device)
