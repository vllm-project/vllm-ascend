# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse residency resolver single-op accuracy tests on A2/A3 and A5.

The operator under test is the native ACLNN kernel registered by
csrc/attention/hisparse_resolve_residency
(torch.ops._C_ascend.hisparse_resolve_residency). The A2/A3 arch22 kernel and
the A5 SIMT kernel share one ABI, so both run against the same pure-torch CPU
reference of the resolution semantics. Transfer and gather behaviour is
covered by the Triton operator tests instead.
"""

from contextlib import contextmanager

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import get_ascend_device_type  # noqa: E402
from vllm_ascend.device.hardware import AscendDeviceType  # noqa: E402
from vllm_ascend.ops.triton.hisparse import map_resident_c8_indices  # noqa: E402
from vllm_ascend.utils import bootstrap_custom_op_env  # noqa: E402

DEVICE_TYPE = get_ascend_device_type()
_STREAM_API = all(hasattr(torch, name) for name in ("Stream", "Event", "accelerator"))
_NPU_STREAM = _STREAM_API and hasattr(torch.npu, "Stream")
_NPU_GRAPH = _NPU_STREAM and all(hasattr(torch.npu, name) for name in ("NPUGraph", "graph"))
requires_npu_stream = pytest.mark.skipif(not _NPU_STREAM, reason="requires Ascend NPU streams")
requires_npu_graph = pytest.mark.skipif(not _NPU_GRAPH, reason="requires Ascend NPU graph capture")


def _a5_only(test):
    """Skip outside A5 and load the resolver extension before the test."""
    test = pytest.mark.skipif(DEVICE_TYPE != AscendDeviceType.A5, reason="The A5 resolver is a SIMT-only kernel")(test)
    return pytest.mark.usefixtures("resolver")(test)


def _arch22_only(test):
    """Skip outside A2/A3 and load the arch22 resolver extension before the test."""
    test = pytest.mark.skipif(
        DEVICE_TYPE not in (AscendDeviceType.A2, AscendDeviceType.A3),
        reason="The arch22 resolver kernel targets Ascend A2/A3",
    )(test)
    return pytest.mark.usefixtures("resolver")(test)


@pytest.fixture
def resolver():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    if not hasattr(torch.ops._C_ascend, "hisparse_resolve_residency"):
        bootstrap_custom_op_env()
        try:
            import vllm_ascend.vllm_ascend_C  # type: ignore[import-not-found, import-untyped]  # noqa: F401
        except ImportError as error:
            pytest.skip(f"requires the compiled Ascend extension: {error}")
    if not hasattr(torch.ops._C_ascend, "hisparse_resolve_residency"):
        pytest.skip("rebuild the resolver extension")
    return torch.ops._C_ascend.hisparse_resolve_residency


def _resolve_op():
    return torch.ops._C_ascend.hisparse_resolve_residency


SEED = 45


def reference(topk, requests, states, source, resident, hot_table, dgi, lru, block, resident_null_block=0):
    """Pure-torch CPU golden model of the resolver semantics.

    Per request: resident tokens map through the resident block table,
    misses form a request union; LRU slots whose device-global index is
    in the union are protected, the oldest non-protected slots serve the
    misses in union order, and the LRU order rotates the evicted slots
    behind the hits. A resident page equal to ``resident_null_block`` is
    the null block the kernel treats as cold.
    """
    dgi = dgi.clone()
    lru = lru.clone()
    out = torch.full_like(topk, -1)
    counts = torch.zeros(len(topk), dtype=torch.int32)
    sh = torch.full_like(topk, -9)
    sd = torch.full_like(topk, -9)
    sc = torch.zeros(len(topk), dtype=torch.int32)
    stats = torch.zeros(2, dtype=torch.int64)
    for request in sorted(set(requests.tolist())):
        if request < 0:
            continue
        rows = [i for i, r in enumerate(requests.tolist()) if r == request]
        state = int(states[request])
        union = []
        references = []
        for row in rows:
            for col, token in enumerate(topk[row].tolist()):
                if token < 0:
                    continue
                page, offset = divmod(token, block)
                if page >= resident.shape[1]:
                    continue
                res = int(resident[state, page])
                if res >= 0 and res != resident_null_block:
                    out[row, col] = res * block + offset
                else:
                    host = int(source[request, page]) * block + offset
                    references.append((row, col, host))
                    if host not in union:
                        union.append(host)
                counts[row] += 1
        order = lru[state].tolist()
        hits = [slot for slot in order if int(dgi[state, slot]) in union]
        evict = [slot for slot in order if slot not in hits]
        mapping = {int(dgi[state, slot]): slot for slot in hits}
        misses: list[tuple[int, int]] = []
        for host in union:
            if host not in mapping:
                slot = evict[len(misses)]
                mapping[host] = slot
                dgi[state, slot] = host
                misses.append((host, slot))
        if union:
            lru[state] = torch.tensor(evict[len(misses) :] + evict[: len(misses)] + hits, dtype=lru.dtype)
        for row, col, host in references:
            slot = mapping[host]
            out[row, col] = int(hot_table[request, slot // block]) * block + slot % block
        for n, (host, slot) in enumerate(misses):
            row = rows[0] + n // topk.size(1)
            col = n % topk.size(1)
            sh[row, col] = host
            sd[row, col] = int(hot_table[request, slot // block]) * block + slot % block
            sc[row] += 1
        stats += torch.tensor([len(references) - len(misses), len(misses)])
    return out, counts, sh, sd, sc, dgi, lru, stats


@contextmanager
def _replay_graph(forward):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        yield graph, stream
    finally:
        torch.npu.synchronize()
        graph.reset()


def run_resolver(
    logical_cpu,
    hot_table_cpu,
    requests_cpu,
    states_cpu,
    source_cpu,
    resident_cpu,
    dgi_cpu,
    lru_cpu,
    *,
    block,
    union_rows,
    host_rows=64,
    attention_capacity=0,
    attention_block_stride=0,
    attention_output=False,
    resident_null_block=0,
):
    device = torch.device("npu", torch.npu.current_device())
    tensors = [t.npu() for t in (logical_cpu, hot_table_cpu, requests_cpu, states_cpu, source_cpu, resident_cpu)]
    logical, hot_table, requests, states, source, resident = tensors
    dgi = dgi_cpu.npu()
    lru = lru_cpu.npu()
    rows, topk = logical.shape
    errors = torch.zeros((rows, 8), dtype=torch.int32, device=device)
    output = torch.empty_like(logical)
    resolved = torch.empty_like(logical)
    counts = torch.empty(rows, dtype=torch.int32, device=device)
    sh = torch.full_like(output, -9)
    sd = torch.full_like(output, -9)
    sc = torch.empty_like(counts)
    stats = torch.zeros(2, dtype=torch.int64, device=device)
    attention = None
    if attention_capacity or attention_output:
        attention = torch.empty_like(logical)
    # The tiling stage requires attentionBlockStride >= hotBlockSize even
    # when no attention output is requested.
    if attention_block_stride < block:
        attention_block_stride = block
    _resolve_op()(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        None,
        dgi,
        lru,
        output,
        resolved,
        errors,
        attention,
        counts,
        sh,
        sd,
        sc,
        None,
        stats,
        host_rows,
        block,
        block,
        block,
        resident_null_block,
        attention_block_stride,
        union_rows,
        attention_capacity,
    )
    torch.npu.synchronize()
    return (output, counts, sh, sd, sc, dgi, lru, stats), attention


def assert_matches_reference(actual, expected, msg=""):
    for name, a, e in zip(
        ("indices", "counts", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"), actual, expected
    ):
        torch.testing.assert_close(a.cpu(), e, msg=f"{msg}{name}")


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
def test_hisparse_resolve_residency_matches_torch_reference_mixed():
    """Two requests, two states, resident hits, LRU hits, misses, padding."""
    block = 4
    topk = torch.tensor(
        [
            [0, 4, 8, 12, -1, -1, -1, -1],
            [5, 9, 13, 12, -1, -1, -1, -1],
            [0, 1, -1, 2, -1, -1, -1, -1],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    requests = torch.tensor([0, 0, 1, -1], dtype=torch.int32)
    states = torch.tensor([1, 0], dtype=torch.int32)
    source = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
    resident = torch.tensor([[0, 0, 0, 0], [5, 0, 0, 0]], dtype=torch.int32)
    hot_table = torch.tensor([[1, 2, 6, 7], [3, 4, 8, 9]], dtype=torch.int32)
    dgi = torch.cat(
        (
            torch.tensor([[20, -1, -1, -1, -1, -1, -1, -1], [8, 99, -1, -1, -1, -1, -1, -1]], dtype=torch.int32),
            torch.full((2, 8), -1, dtype=torch.int32),
        ),
        dim=1,
    )
    lru = torch.cat(
        (
            torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [3, 0, 5, 1, 7, 4, 2, 6]], dtype=torch.int16),
            torch.arange(8, 16, dtype=torch.int16)[None, :].expand(2, -1),
        ),
        dim=1,
    )
    expected = reference(topk, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, _ = run_resolver(topk, hot_table, requests, states, source, resident, dgi, lru, block=block, union_rows=16)
    assert_matches_reference(actual, expected)


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
@pytest.mark.parametrize("attention_capacity", [0, 32])
def test_hisparse_resolve_residency_matches_torch_reference_all_resident(attention_capacity):
    """Every token is resident, so no union forms and no slot moves."""
    block = 4
    rows, topk = 3, 8
    logical = torch.arange(rows * topk, dtype=torch.int32).view(rows, topk) % 16
    requests = torch.tensor([0, 0, 1], dtype=torch.int32)
    states = torch.tensor([0, 1], dtype=torch.int32)
    source = torch.arange(1, 17, dtype=torch.int32).view(2, 8)
    resident = torch.arange(1, 17, dtype=torch.int32).view(2, 8)
    hot_table = torch.arange(1, 17, dtype=torch.int32).view(2, 8)
    dgi = torch.full((2, 16), -1, dtype=torch.int32)
    lru = torch.arange(16, dtype=torch.int16)[None, :].expand(2, 16).contiguous()
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, attention = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=16,
        attention_capacity=attention_capacity,
        attention_block_stride=8,
    )
    if attention_capacity:
        physical = actual[0].cpu()
        mapped = torch.where(physical >= 0, physical // block * 8 + physical % block, -1)
        # Rows beyond the attention capacity are reported as invalid (-1).
        mapped = torch.where(mapped < attention_capacity, mapped, -1)
        torch.testing.assert_close(attention.cpu(), mapped)
        # In compact mode Counts reports how many tokens survived the
        # attention-capacity mapping, not the per-row valid token count.
        torch.testing.assert_close(actual[1].cpu(), (mapped >= 0).sum(dim=1).to(torch.int32), msg="counts")
        for name, a, e in zip(
            ("indices", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"),
            (actual[0], *actual[2:]),
            (expected[0], *expected[2:]),
        ):
            torch.testing.assert_close(a.cpu(), e, msg=name)
    else:
        assert_matches_reference(actual, expected)


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
def test_hisparse_resolve_residency_matches_torch_reference_single_warp_scan():
    """One state, a full LRU turn and duplicates; tiles<=32 register scan."""
    block = 16
    rows, topk, hot_size = 4, 32, 512
    torch.manual_seed(SEED)
    logical = torch.randint(0, hot_size, (rows, topk), dtype=torch.int32)
    logical[2, :4] = -1  # padding tokens
    requests = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
    states = torch.tensor([0], dtype=torch.int32)
    pages = hot_size // block
    source = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    resident = torch.zeros(1, pages, dtype=torch.int32)
    resident[0, : pages // 4] = 100 + torch.arange(pages // 4, dtype=torch.int32)
    hot_table = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    dgi = torch.full((1, hot_size), -1, dtype=torch.int32)
    # Half of the LRU window already holds part of the upcoming union.
    prefill = torch.unique(logical % hot_size)[: hot_size // 4]
    dgi[0, : len(prefill)] = prefill
    lru = torch.cat((torch.arange(hot_size - len(prefill), hot_size), torch.arange(hot_size - len(prefill))), dim=0).to(
        torch.int16
    )[None, :]
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, _ = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=min(hot_size, rows * topk),
        host_rows=hot_size * 4,
    )
    assert_matches_reference(actual, expected)


@_a5_only
@pytest.mark.e2e_coverage(
    arch="",
    feature="",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="",
    graph_mode="eager",
)
def test_hisparse_resolve_residency_matches_torch_reference_iterative_scan():
    """A union spanning 64 tiles exercises the multi-batch prefix path."""
    block = 128
    rows, topk, hot_size = 4, 256, 2048
    union_size = 768  # more than rows*topk/2, duplicates across the union
    logical = torch.arange(rows * topk, dtype=torch.int32).view(rows, topk) % union_size
    requests = torch.zeros(rows, dtype=torch.int32)
    states = torch.zeros(1, dtype=torch.int32)
    pages = hot_size // block
    source = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    resident = torch.zeros(1, pages, dtype=torch.int32)
    hot_table = torch.arange(1, pages + 1, dtype=torch.int32)[None, :]
    dgi = torch.full((1, hot_size), -1, dtype=torch.int32)
    lru = torch.arange(hot_size, dtype=torch.int16)[None, :]
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block)
    actual, _ = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=union_size,
        host_rows=hot_size * 4,
    )
    assert_matches_reference(actual, expected)


@_arch22_only
@pytest.mark.parametrize("compact", [False, True])
def test_hisparse_resolve_residency_random_request_unions(compact):
    """Vary query counts, request order, stable state, duplicates and residency."""
    rows, topk, hot_size, block, requests_count = 40, 8, 16, 4, 8
    source = torch.arange(1, 33, dtype=torch.int32).view(requests_count, 4)
    attention_capacity = 65 * 2 * block if compact else 0
    for seed in range(2):
        generator = torch.Generator().manual_seed(seed)
        state_cpu = torch.randperm(requests_count, generator=generator).to(torch.int32)
        requests_cpu = torch.full((rows,), -1, dtype=torch.int32)
        indices_cpu = torch.randint(-1, 16, (rows, topk), generator=generator, dtype=torch.int32)
        resident_cpu = torch.zeros((requests_count, 4), dtype=torch.int32)
        dgi_cpu = torch.full((requests_count, hot_size), -1, dtype=torch.int32)
        lru_cpu = torch.stack([torch.randperm(hot_size, generator=generator) for _ in range(requests_count)]).to(
            torch.int16
        )
        cursor = 0
        for request in torch.randperm(requests_count, generator=generator).tolist():
            query_rows = 1 + (request + seed) % 4
            requests_cpu[cursor : cursor + query_rows] = request
            cursor += query_rows + 1  # Adjacent padded rows share no state.
            state = int(state_cpu[request])
            for page in range(4):
                if request % 3 == 0 or (request % 3 == 2 and page < 2):
                    resident_cpu[state, page] = 33 + 4 * request + page
            selected = torch.randperm(hot_size, generator=generator)[:8] + 4 + request * hot_size
            slots = torch.randperm(hot_size, generator=generator)[:8]
            dgi_cpu[state, slots] = selected.to(torch.int32)
        expected = reference(
            indices_cpu, requests_cpu, state_cpu, source, resident_cpu, source, dgi_cpu, lru_cpu, block
        )
        actual, attention = run_resolver(
            indices_cpu,
            source,
            requests_cpu,
            state_cpu,
            source,
            resident_cpu,
            dgi_cpu,
            lru_cpu,
            block=block,
            union_rows=hot_size,
            host_rows=132,
            attention_capacity=attention_capacity,
            attention_block_stride=2 * block,
        )
        if compact:
            mapped = torch.where(expected[0] >= 0, expected[0] // block * (2 * block) + expected[0] % block, -1)
            compacted = torch.full_like(mapped, -1)
            for row in range(rows):
                kept = mapped[row][mapped[row] >= 0]
                compacted[row, : kept.numel()] = kept
            torch.testing.assert_close(attention.cpu(), compacted)
            torch.testing.assert_close(actual[1].cpu(), (mapped >= 0).sum(dim=1).to(torch.int32), msg="counts")
            for name, got, wanted in zip(
                ("indices", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"),
                (actual[0], *actual[2:]),
                (expected[0], *expected[2:]),
            ):
                torch.testing.assert_close(got.cpu(), wanted, msg=f"seed {seed}: {name}")
        else:
            assert_matches_reference(actual, expected, msg=f"seed {seed}: ")


@_arch22_only
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("resident_null_block", [1, 2**32 + 1])
def test_hisparse_resolve_residency_arch22_matches_reference(compact, resident_null_block):
    """Check the vector union and wide-sentinel fallback against the torch oracle."""
    block, topk, hot, cols = 128, 64, 10240, 480
    rows, requests_count = 2, 2
    generator = torch.Generator().manual_seed(37)
    source = torch.arange(1, cols + 1, dtype=torch.int32).repeat(requests_count, 1)
    hot_table = torch.arange(1, hot // block + 1, dtype=torch.int32).repeat(requests_count, 1)
    requests = torch.arange(requests_count, dtype=torch.int32)
    states = torch.arange(requests_count, dtype=torch.int32)
    logical = torch.randint(-1, cols * block, (rows, topk), generator=generator, dtype=torch.int32)
    # Reference block 1, a Hot hit, and a cold miss in each request.
    logical[:, :6] = torch.tensor([-1, -(2**31), cols * block, 0, 3 * block, 4 * block])
    resident = torch.full((requests_count, cols), -1, dtype=torch.int32)
    resident[:, :3] = 1 + torch.arange(3, dtype=torch.int32)
    dgi = torch.full((requests_count, hot), -1, dtype=torch.int32)
    dgi[:, 0] = source[:, 3] * block
    lru = torch.stack([torch.randperm(hot, generator=generator) for _ in range(requests_count)]).to(torch.int16)
    expected = reference(logical, requests, states, source, resident, hot_table, dgi, lru, block, resident_null_block)
    actual, attention = run_resolver(
        logical,
        hot_table,
        requests,
        states,
        source,
        resident,
        dgi,
        lru,
        block=block,
        union_rows=rows * topk,
        host_rows=(cols + 1) * block,
        attention_capacity=hot if compact else 0,
        attention_block_stride=block if compact else 2 * block,
        attention_output=True,
        resident_null_block=resident_null_block,
    )
    if compact:
        physical = expected[0]
        mapped = torch.where(physical >= 0, physical // block * block + physical % block, -1)
        mapped = torch.where((mapped >= 0) & (mapped < hot), mapped, -1)
        compacted = torch.full_like(mapped, -1)
        for row in range(rows):
            kept = mapped[row][mapped[row] >= 0]
            compacted[row, : kept.numel()] = kept
        torch.testing.assert_close(attention.cpu(), compacted)
        torch.testing.assert_close(actual[1].cpu(), (mapped >= 0).sum(dim=1).to(torch.int32), msg="counts")
        for name, got, wanted in zip(
            ("indices", "swap_host", "swap_device", "swap_counts", "dgi", "lru", "stats"),
            (actual[0], *actual[2:]),
            (expected[0], *expected[2:]),
        ):
            torch.testing.assert_close(got.cpu(), wanted, msg=f"compact: {name}")
    else:
        assert_matches_reference(actual, expected)
        mapped = torch.where(expected[0] >= 0, expected[0] // block * (2 * block) + expected[0] % block, -1)
        torch.testing.assert_close(attention.cpu(), mapped, msg="attention")


@requires_npu_graph
@_arch22_only
@pytest.mark.parametrize(
    "query_rows,hot_size,cross_stream,compact",
    [
        (4, 10240, False, False),
        (3, 4096, True, False),
        (2, 4096, False, True),
    ],
)
def test_hisparse_resolve_residency_topk_2048_speculative_union_graph(query_rows, hot_size, cross_stream, compact):
    """Top-k 2048: eager, cross-stream and graph replay, with optional compact output."""
    topk, block = 2048, 128
    positions = query_rows * topk
    union = min(positions, hot_size)
    blocks = hot_size // block + 1
    indices = (torch.arange(positions, dtype=torch.int32) % union).view(query_rows, topk).npu()
    requests = torch.zeros(query_rows, dtype=torch.int32, device="npu")
    states = torch.zeros(1, dtype=torch.int32, device="npu")
    table = torch.arange(1, blocks, dtype=torch.int32, device="npu")[None, :]
    resident = torch.zeros_like(table)
    dgi = torch.full((1, hot_size), -1, dtype=torch.int32, device="npu")
    lru = torch.arange(hot_size, dtype=torch.int32, device="npu").to(torch.int16)[None, :]
    out, resolved, sh, sd = (torch.empty_like(indices) for _ in range(4))
    attention = torch.empty_like(indices) if compact else None
    counts = torch.empty(query_rows, dtype=torch.int32, device="npu")
    sc = torch.empty_like(counts)
    errors = torch.empty((query_rows, 8), dtype=torch.int32, device="npu")
    stats_backing = torch.full((6,), -73, dtype=torch.int64, device="npu")
    stats = stats_backing[1:3]
    stats.zero_()
    stream = torch.Stream(device="npu") if cross_stream else None
    ready = torch.Event() if cross_stream else None

    def resolve_once():
        _resolve_op()(
            indices,
            table,
            requests,
            states,
            table,
            resident,
            None,
            dgi,
            lru,
            out,
            resolved,
            errors,
            attention,
            counts,
            sh,
            sd,
            sc,
            None,
            stats,
            hot_size + block,
            block,
            block,
            block,
            0,
            block,
            union,
            blocks * block if compact else 0,
        )

    def forward():
        if stream is None:
            resolve_once()
            return
        current = torch.accelerator.current_stream()
        stream.wait_stream(current)
        with stream:
            resolve_once()
            ready.record(stream)
        current.wait_event(ready)

    forward()
    torch.npu.synchronize()
    expected = (torch.arange(positions, dtype=torch.int32) % union).view(query_rows, topk) + block
    expected_swaps = torch.tensor(
        [min(topk, max(0, union - row * topk)) for row in range(query_rows)], dtype=torch.int32
    )
    cold_hits = positions - union
    torch.testing.assert_close(out.cpu(), expected)
    if attention is not None:
        torch.testing.assert_close(attention.cpu(), expected)
        torch.testing.assert_close(counts.cpu(), torch.full((query_rows,), topk, dtype=torch.int32))
    torch.testing.assert_close(sc.cpu(), expected_swaps)
    torch.testing.assert_close(stats.cpu(), torch.tensor([cold_hits, union], dtype=torch.int64))
    expected_lru = torch.cat((torch.arange(union, hot_size), torch.arange(union))).to(torch.int16)[None, :]
    torch.testing.assert_close(lru.cpu(), expected_lru)
    forward()
    torch.npu.synchronize()
    torch.testing.assert_close(sc.cpu(), torch.zeros(query_rows, dtype=torch.int32))
    torch.testing.assert_close(stats.cpu(), torch.tensor([cold_hits + positions, union], dtype=torch.int64))

    graph = None
    try:
        capture_stream = torch.npu.Stream()
        capture_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(capture_stream):
            forward()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=capture_stream):
            forward()
        dgi.fill_(-1)
        lru.copy_(torch.arange(hot_size, dtype=torch.int16)[None, :])
        stats.zero_()
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), expected)
        if attention is not None:
            torch.testing.assert_close(attention.cpu(), expected)
        torch.testing.assert_close(sc.cpu(), expected_swaps)
        torch.testing.assert_close(stats.cpu(), torch.tensor([cold_hits, union], dtype=torch.int64))
        for _ in range(10):
            graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(sc.cpu(), torch.zeros(query_rows, dtype=torch.int32))
        torch.testing.assert_close(stats.cpu(), torch.tensor([cold_hits + 10 * positions, union], dtype=torch.int64))
        torch.testing.assert_close(lru.cpu(), expected_lru)
        assert stats_backing[0].item() == -73
        assert torch.all(stats_backing[3:].cpu() == -73)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()


@requires_npu_stream
@_arch22_only
@pytest.mark.parametrize(
    "capture,request_count,initial",
    [
        (False, 4, (1 << 53) + 1),
        (True, 4, (1 << 53) + 1),
    ],
)
def test_hisparse_resolve_residency_int64_stats_carry(capture, request_count, initial):
    """Counters preserve carry and graph storage on Core's generic side stream."""
    if capture and not _NPU_GRAPH:
        pytest.skip("requires Ascend NPU graph capture")
    block = 8
    logical = torch.tensor([[0, 0, 0, 1, 2, 3]], dtype=torch.int32, device="npu").repeat(request_count, 1)
    table = torch.arange(1, request_count + 1, dtype=torch.int32, device="npu")[:, None]
    tags = torch.full((request_count, block), -1, dtype=torch.int32, device="npu")
    order = torch.arange(block, dtype=torch.int32, device="npu").to(torch.int16).repeat(request_count, 1)
    out, resolved = torch.empty_like(logical), torch.empty_like(logical)
    errors = torch.empty((request_count, 8), dtype=torch.int32, device="npu")
    backing = torch.full((6,), -73, dtype=torch.int64, device="npu")
    stats = backing[1:3]

    def resolve():
        torch.ops._C_ascend.hisparse_resolve_residency(
            logical,
            table,
            None,
            None,
            None,
            None,
            None,
            tags,
            order,
            out,
            resolved,
            errors,
            None,
            None,
            None,
            None,
            None,
            None,
            stats,
            block,
            block,
            block,
            block,
            0,
            block,
            block,
            0,
        )

    side_stream = torch.Stream(device=logical.device)

    def forward():
        current = torch.accelerator.current_stream()
        side_stream.wait_stream(current)
        with side_stream:
            resolve()
        current.wait_stream(side_stream)

    graph = None
    try:
        if capture:
            forward()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
            torch.npu.synchronize()
            # Captured temporaries must survive release of the eager cache.
            torch.npu.empty_cache()
        stats.fill_(initial)
        for iteration in range(1, 4):
            # One cached row and three missing rows yield three hits/misses per request.
            tags.fill_(-1)
            tags[:, 0] = 0
            order.copy_(torch.arange(block, dtype=torch.int16)[None, :].expand(request_count, -1))
            errors.fill_(123)
            if graph is None:
                forward()
            else:
                graph.replay()
            torch.npu.synchronize()
            expected = torch.full((2,), initial + iteration * request_count * 3, dtype=torch.int64)
            torch.testing.assert_close(stats.cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(errors[:, :3].cpu(), torch.tensor([[0, 3, 3]]).repeat(request_count, 1).int())
            torch.testing.assert_close(out.cpu(), logical.cpu() + table.cpu() * block)
            torch.testing.assert_close(resolved.cpu(), logical.cpu())
            assert backing[0].item() == -73 and torch.all(backing[3:].cpu() == -73)
    finally:
        if graph is not None:
            graph.reset()


@_arch22_only
def test_hisparse_resolve_residency_empty_state_tables():
    logical = torch.zeros((1, 4), dtype=torch.int32, device="npu")
    table = torch.empty((0, 1), dtype=torch.int32, device="npu")
    states = torch.empty(0, dtype=torch.int32, device="npu")
    tags = torch.empty((0, 4), dtype=torch.int32, device="npu")
    order = torch.empty((0, 4), dtype=torch.int16, device="npu")
    out, resolved = torch.empty_like(logical), torch.empty_like(logical)
    errors = torch.empty((1, 8), dtype=torch.int32, device="npu")
    counts = torch.empty(1, dtype=torch.int32, device="npu")
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    torch.ops._C_ascend.hisparse_resolve_residency(
        logical,
        table,
        None,
        states,
        table,
        table,
        None,
        tags,
        order,
        out,
        resolved,
        errors,
        None,
        counts,
        None,
        None,
        None,
        None,
        stats,
        8,
        4,
        4,
        4,
        0,
        4,
        4,
        0,
    )
    assert torch.all(out.cpu() == -1) and torch.all(resolved.cpu() == -1)
    assert torch.all(counts.cpu() == 0) and torch.all(stats.cpu() == 0)
    assert torch.all(errors.cpu() == 0)


@requires_npu_graph
@_arch22_only
@pytest.mark.parametrize(
    "state_count,mask_dtype,compact,resident_base,cols",
    [
        (1, torch.uint8, False, 131073, 9),
        (4, torch.int32, True, 256, 1024),
    ],
)
def test_hisparse_resolve_residency_resident_fast_path_dynamic_graph(
    state_count,
    mask_dtype,
    compact,
    resident_base,
    cols,
):
    """Replay mixed tables with unselected/selected cold pages and padded rows."""
    torch.manual_seed(19)
    rows, topk, hot, block = 4, 2048, 4096, 128
    source_cpu = torch.arange(1, state_count * cols + 1, dtype=torch.int32).view(state_count, cols)
    hot_table = torch.arange(1, state_count * (hot // block) + 1, dtype=torch.int32).view(state_count, -1).npu()
    states_cpu = torch.arange(state_count - 1, -1, -1, dtype=torch.int32)
    requests_cpu = torch.tensor([0, 0, 0, 0] if state_count == 1 else [0, 0, 1, 1], dtype=torch.int32)
    indices_cpu = torch.randint(-1, (cols - 1) * block, (rows, topk), dtype=torch.int32)
    indices_cpu[:, :5] = torch.tensor([-1, -(2**31), 2**31 - 1, cols * block, 0])
    indices_cpu[-1].fill_(-1)
    indices, requests, states, source = (x.npu() for x in (indices_cpu, requests_cpu, states_cpu, source_cpu))
    resident = torch.empty_like(source)
    dgi = torch.empty((state_count, hot), dtype=torch.int32, device="npu")
    lru_cpu = torch.arange(hot, dtype=torch.int16).repeat(state_count, 1)
    lru = lru_cpu.npu()
    out, attention, resolved, swap_host, swap_device = (torch.empty_like(indices) for _ in range(5))
    counts, swap_counts = (torch.empty(rows, dtype=torch.int32, device="npu") for _ in range(2))
    mask = torch.empty_like(indices, dtype=mask_dtype)
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    errors = torch.empty((rows, 8), dtype=torch.int32, device="npu")
    valid_rows = torch.tensor([rows], dtype=torch.int32, device="npu")
    capacity = (resident_base + state_count * cols) * 256

    def forward():
        torch.ops._C_ascend.hisparse_resolve_residency(
            indices,
            hot_table,
            requests,
            states,
            source,
            resident,
            valid_rows,
            dgi,
            lru,
            out,
            resolved,
            errors,
            attention,
            counts,
            swap_host,
            swap_device,
            swap_counts,
            mask,
            stats,
            (state_count * cols + 1) * block,
            block,
            block,
            block,
            0,
            256,
            hot,
            capacity if compact else 0,
        )

    resident.fill_(resident_base)
    dgi.fill_(-1)
    with _replay_graph(forward) as (graph, stream):
        with torch.npu.graph(graph, stream=stream):
            forward()
        for cold_page, cold_row, live_rows in (
            (None, None, rows),
            (cols - 1, None, rows),
            (cols - 1, 1, rows),
            (cols - 1, 1, 1),
            (0, None, rows),
            (None, None, 2),
            (None, None, rows),
        ):
            resident_cpu = torch.arange(resident_base, resident_base + state_count * cols, dtype=torch.int32).view(
                state_count, cols
            )
            if cold_page is not None:
                resident_cpu[:, cold_page] = 0
            current_indices = indices_cpu.clone()
            if cold_row is not None:
                assert cold_page is not None
                current_indices[cold_row, 0] = cold_page * block
            indices.copy_(current_indices)
            oracle_indices = current_indices.clone()
            oracle_indices[(oracle_indices < 0) | (oracle_indices >= cols * block)] = -1
            resident.copy_(resident_cpu)
            valid_rows.fill_(live_rows)
            dgi.fill_(-1)
            lru.copy_(lru_cpu)
            stats.zero_()
            mask.fill_(1)
            graph.replay()
            torch.npu.synchronize()
            live_indices = oracle_indices.clone()
            live_indices[live_rows:] = -1
            expected = reference(
                live_indices,
                requests_cpu,
                states_cpu,
                source_cpu,
                resident_cpu,
                hot_table.cpu(),
                torch.full_like(dgi.cpu(), -1),
                lru_cpu,
                block,
            )
            expected_out, expected_count, sh, sd, sc, tags, order, expected_stats = expected
            expected_attention = torch.where(expected_out >= 0, expected_out // block * 256 + expected_out % block, -1)
            if compact:
                for row in range(rows):
                    selected = expected_attention[row][expected_attention[row] >= 0]
                    expected_attention[row].fill_(-1)
                    expected_attention[row, : len(selected)] = selected
            for actual, wanted in (
                (out, expected_out),
                (attention, expected_attention),
                (counts, expected_count),
                (swap_counts, sc),
                (dgi, tags),
                (lru, order),
                (stats, expected_stats),
            ):
                torch.testing.assert_close(actual.cpu(), wanted)
            expected_resolved = torch.full_like(oracle_indices, -1)
            expected_mask = torch.zeros_like(oracle_indices, dtype=mask_dtype)
            seen = set()
            for row in range(rows):
                request = int(requests_cpu[row])
                for col, token in enumerate(live_indices[row].tolist()):
                    if token < 0:
                        continue
                    page, offset = divmod(token, block)
                    host = int(source_cpu[request, page]) * block + offset
                    expected_resolved[row, col] = host
                    if resident_cpu[states_cpu[request], page] == 0 and (request, host) not in seen:
                        expected_mask[row, col] = 1
                        seen.add((request, host))
                n = int(sc[row])
                torch.testing.assert_close(swap_host[row, :n].cpu(), sh[row, :n])
                torch.testing.assert_close(swap_device[row, :n].cpu(), sd[row, :n])
            torch.testing.assert_close(resolved.cpu(), expected_resolved)
            torch.testing.assert_close(mask.cpu(), expected_mask)
            assert not errors[:, 0].cpu().any()


@requires_npu_graph
@_arch22_only
@pytest.mark.parametrize("valid_count", [1023])
def test_hisparse_resolve_residency_resident_parallel_rows_preserve_output_neighbors(valid_count):
    """One request spans AIVs; strided scalar and row outputs keep guards intact."""
    rows, topk, hot, block = 17, 2048, 10240, 128
    logical_cpu = torch.arange(topk, dtype=torch.int32).repeat(rows, 1)
    logical_cpu[:, valid_count:] = -1
    logical = logical_cpu.npu()
    requests = torch.zeros(rows, dtype=torch.int32, device="npu")
    source = torch.arange(1, 33, dtype=torch.int32, device="npu")[None]
    resident = source + 131072
    hot_table = torch.arange(1, hot // block + 1, dtype=torch.int32, device="npu")[None]
    tags = torch.full((1, hot), -1, dtype=torch.int32, device="npu")
    order_cpu = torch.arange(hot, dtype=torch.int16)[None]
    order = order_cpu.npu()
    out, resolved, sh, sd = [torch.empty_like(logical) for _ in range(4)]
    attention_backing = torch.full((rows, topk + 8), -73, dtype=torch.int32, device="npu")
    attention = attention_backing[:, :topk]
    count_backing = torch.full((rows * 2,), -73, dtype=torch.int32, device="npu")
    counts = count_backing[::2]
    swaps = torch.empty(rows, dtype=torch.int32, device="npu")
    errors = torch.empty((rows, 8), dtype=torch.int32, device="npu")
    live = torch.tensor([rows], dtype=torch.int32, device="npu")

    def forward():
        torch.ops._C_ascend.hisparse_resolve_residency(
            logical,
            hot_table,
            requests,
            None,
            source,
            resident,
            live,
            tags,
            order,
            out,
            resolved,
            errors,
            attention,
            counts,
            sh,
            sd,
            swaps,
            None,
            None,
            33 * block,
            block,
            block,
            block,
            0,
            256,
            8192,
            131106 * 256,
        )

    with _replay_graph(forward) as (graph, stream):
        with torch.npu.graph(graph, stream=stream):
            forward()
        for live_count in (rows, 3, rows):
            live.fill_(live_count)
            for _ in range(5):
                graph.replay()
            torch.npu.synchronize()
            expected_resolved = logical_cpu + block
            expected_out = logical_cpu + 131073 * block
            expected_attention = expected_out // block * 256 + expected_out % block
            for expected in (expected_resolved, expected_out, expected_attention):
                expected[:, valid_count:] = -1
                expected[live_count:] = -1
            torch.testing.assert_close(resolved.cpu(), expected_resolved)
            torch.testing.assert_close(out.cpu(), expected_out)
            torch.testing.assert_close(attention.cpu(), expected_attention)
            expected_counts = torch.zeros(rows, dtype=torch.int32)
            expected_counts[:live_count] = valid_count
            torch.testing.assert_close(counts.cpu(), expected_counts)
            assert torch.all(attention_backing[:, topk:] == -73)
            assert torch.all(count_backing[1::2] == -73)
            assert torch.all(swaps == 0) and torch.all(errors == 0)
            assert torch.all(tags == -1)
            torch.testing.assert_close(order.cpu(), order_cpu)


@requires_npu_graph
@_arch22_only
@pytest.mark.parametrize("capture,compact", [(True, False)])
def test_hisparse_resolve_residency_union_overflow_preserves_state(capture, compact):
    """An oversized MTP union must fail before evicting an existing Hot row."""
    logical = torch.arange(8, dtype=torch.int32, device="npu").view(2, 4)
    requests = torch.zeros(2, dtype=torch.int32, device="npu")
    table = torch.ones((1, 1), dtype=torch.int32, device="npu")
    tags = torch.tensor([[20, 21, 22, 23]], dtype=torch.int32, device="npu")
    lru = torch.arange(4, dtype=torch.int16)[None, :].npu()
    out, resolved, sh, sd = (torch.empty_like(logical) for _ in range(4))
    attention = torch.empty_like(logical) if compact else None
    counts, swaps = (torch.empty(2, dtype=torch.int32, device="npu") for _ in range(2))
    errors = torch.zeros((2, 8), dtype=torch.int32, device="npu")
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    original_tags, original_lru = tags.clone(), lru.clone()

    def forward():
        torch.ops._C_ascend.hisparse_resolve_residency(
            logical,
            table,
            requests,
            None,
            None,
            None,
            None,
            tags,
            lru,
            out,
            resolved,
            errors,
            attention,
            counts,
            sh,
            sd,
            swaps,
            None,
            stats,
            32,
            4,
            4,
            4,
            0,
            4,
            4,
            32 if compact else 0,
        )

    graph = None
    try:
        forward()
        torch.npu.synchronize()
        if capture:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
            graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(tags, original_tags)
        torch.testing.assert_close(lru, original_lru)
        assert errors[0, 0].item() != 0
        assert torch.all(out == -1).item()
        if attention is not None:
            assert torch.all(attention == -1).item()
        assert torch.all(counts == 0).item()
        assert torch.all(swaps == 0).item()
        assert torch.all(stats == 0).item()
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()


@_arch22_only
@pytest.mark.parametrize("queries", [1, 3, 4])
def test_a3_device_resolver_replays_padding_and_request_fallback(queries):
    if DEVICE_TYPE != AscendDeviceType.A3:
        pytest.skip("requires the Ascend A3 device resolver")
    ops = torch.ops._C_ascend
    assert hasattr(ops, "hisparse_device_resolve_a3"), "rebuild the A3 extension"
    from vllm_ascend.hisparse.device_resolver import DeviceResolverWorkspace

    request_count, topk, hot = 4, 2048, 10240
    rows = request_count * queries
    geometry = (8192, 128, 128, 128, 0, 560, 8192, 560 * 256)
    device = "npu"
    logical = torch.full((rows, topk), 128, device=device, dtype=torch.int32)
    logical[:, 0] = 0
    logical[:, 32] = 0
    logical[queries - 1, 10] = 1
    requests = torch.arange(request_count, device=device, dtype=torch.int32).repeat_interleave(queries)
    states = torch.tensor([2, 0, 3, 1], device=device, dtype=torch.int32)
    table = torch.arange(80, device=device, dtype=torch.int32).repeat(request_count, 1) + 32
    source = torch.zeros((request_count, 18), device=device, dtype=torch.int32)
    source[:, :2] = torch.arange(1, 9, device=device, dtype=torch.int32).view(request_count, 2)
    resident = torch.tensor([[0, 10], [0, 11], [0, 12], [0, 13]], device=device, dtype=torch.int32)
    live = torch.full((1,), rows, device=device, dtype=torch.int32)
    tags = torch.full((request_count, hot), -1, device=device, dtype=torch.int32)
    # A hit in the last query protects the oldest slot from earlier misses.
    tags[2, 0] = 129
    order = torch.arange(hot, device=device, dtype=torch.int32).to(torch.int16).repeat(request_count, 1)
    inputs = (logical, table, requests, states, source, resident, live, tags, order)
    expected_tags, expected_order = tags.clone(), order.clone()
    attention = torch.empty_like(logical)
    plan = torch.empty((rows, topk + 8), device=device, dtype=torch.int32)
    stats = torch.tensor([2**40, 2**41], device=device, dtype=torch.int64)
    expected_stats = stats.clone()
    state = DeviceResolverWorkspace(tags, geometry[0], rows)

    def reference():
        ref_attention, ref_plan = torch.empty_like(attention), torch.empty_like(plan)
        ref_stats = torch.zeros_like(stats)
        errors = torch.zeros((rows, 8), device=device, dtype=torch.int32)
        ops.hisparse_resolve_residency(
            *inputs[:-2],
            expected_tags,
            expected_order,
            torch.empty_like(attention),
            ref_plan,
            errors,
            ref_attention,
            None,
            None,
            None,
            None,
            None,
            ref_stats,
            *geometry,
            True,
        )
        assert torch.count_nonzero(errors[:, 0]).item() == 0
        return ref_attention, ref_plan, ref_stats

    live.zero_()
    state.resolve(ops, inputs, attention, plan, geometry, stats)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        state.resolve(ops, inputs, attention, plan, geometry, stats)

    def assert_replay_matches_reference():
        ref_attention, ref_plan, ref_stats = reference()
        expected_stats.add_(ref_stats)
        graph.replay()
        for actual, expected in (
            (attention, ref_attention),
            (plan, ref_plan),
            (stats, expected_stats),
            (tags, expected_tags),
            (order, expected_order),
        ):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    try:
        # Padded rows must be safe even when a scalar gather fetches a masked lane.
        for active_requests, new_host, invalid_token in ((0, 0, 128), (2, 0, 128), (2, 1, -1), (2, 1, 128)):
            live.fill_(active_requests * queries)
            logical[queries, 0] = new_host
            # The legacy fallback must install a new mapping that the next
            # fast replay observes as Hot.
            logical[queries, 1] = invalid_token
            assert_replay_matches_reference()

        live.fill_(queries)
        live_logical = logical[:queries].view(-1)
        miss_counts = (1024, 1025, 2048) if queries == 1 else (1024, 1025, 2048, 2049)
        for logical_token, miss_count in enumerate(miss_counts, start=2):
            # Each group refers repeatedly to one new Host row, so the gate
            # must use raw references even though only one row is refilled.
            live_logical.fill_(128)
            live_logical[:miss_count].fill_(logical_token)
            assert_replay_matches_reference()
            assert state.miss_count[:queries].sum().item() == miss_count
            if miss_count == 2049:
                assert state.status[0, 0].item() == 3  # MissOverflow
                assert state.fallback_status[0, :3].tolist() == [0, miss_count - 1, 1]
            else:
                assert state.status[0, :3].tolist() == [0, miss_count - 1, 1]

            assert_replay_matches_reference()
            assert state.miss_count[:queries].sum().item() == 0
            assert state.status[0, :3].tolist() == [0, miss_count, 0]

        # Exercise the largest reference ID with distinct Host rows. Multi-query
        # layouts cover an odd-start pair and a hole between miss-bearing rows.
        source[0, 2:] = torch.arange(9, 25, device=device, dtype=torch.int32)
        distinct = torch.arange(256, 256 + topk, device=device, dtype=torch.int32)
        live_logical.fill_(128)
        if queries == 1:
            logical[0].copy_(distinct)
        else:
            midpoint = topk // 2
            logical[1, :midpoint].copy_(distinct[:midpoint])
            logical[queries - 1, :midpoint].copy_(distinct[midpoint:])
        assert_replay_matches_reference()
        assert state.miss_count[:queries].sum().item() == topk
        assert state.status[0, :3].tolist() == [0, 0, topk]

        assert_replay_matches_reference()
        assert state.miss_count[:queries].sum().item() == 0
        assert state.status[0, :3].tolist() == [0, topk, 0]
    finally:
        torch.npu.synchronize()
        graph.reset()


@_arch22_only
@pytest.mark.parametrize("stage_shared", [False, True])
@pytest.mark.parametrize("cpu_lru", [False, True], ids=["device", "cpu_lru"])
def test_resolver_emits_host_bitmap_and_clears_it_on_replay(stage_shared, cpu_lru):
    if DEVICE_TYPE != AscendDeviceType.A3:
        pytest.skip("requires A3 fused C8 attention")

    block, topk, hot, rows = 128, 2048, 10240, 4
    pages = topk // block
    logical = (torch.arange(topk, dtype=torch.int32) % (topk - block)).repeat(rows, 1)
    columns = (31, 32, 1023, 1024, 2046)
    first_cold = topk - block + 1
    for i, column in enumerate(columns):
        logical[0, column] = first_cold + i
    logical[1, 193] = first_cold
    logical[1, 63] = first_cold + 5
    logical = logical.npu()
    source = torch.arange(1, pages + 1, dtype=torch.int32, device="npu").unsqueeze(0)
    resident = source.clone()
    resident[0, -1] = 0
    table = torch.arange(32, 32 + hot // block, dtype=torch.int32, device="npu").unsqueeze(0)
    tags = torch.full((1, hot), -1, dtype=torch.int32, device="npu")
    lru = torch.arange(hot, dtype=torch.int16).unsqueeze(0).npu()
    request_ids = torch.zeros(rows, dtype=torch.int32, device="npu")
    states = torch.zeros(1, dtype=torch.int32, device="npu")
    valid_rows = torch.tensor([rows - 1], dtype=torch.int32, device="npu")
    physical, attention = torch.empty_like(logical), torch.empty_like(logical)
    plan = torch.full((rows, topk + 8), 0x314159, dtype=torch.int32, device="npu")
    errors = torch.zeros((rows, 8), dtype=torch.int32, device="npu")
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    swap_host, swap_device, swap_counts = (None, None, None)
    if stage_shared:
        swap_host, swap_device = torch.empty_like(logical), torch.empty_like(logical)
        swap_counts = torch.empty_like(request_ids)

    inputs = (logical, table, request_ids, states, source, resident, valid_rows, tags, lru)
    outputs = (physical, plan, errors, attention, None, swap_host, swap_device, swap_counts, None, stats)
    geometry = (
        (pages + 1) * block,
        block,
        block,
        block,
        0,
        block,
        rows * topk,
        (32 + hot // block) * block,
    )
    if cpu_lru:
        from vllm_ascend.hisparse.cache_ops import _CpuLruStaging

        staging = _CpuLruStaging(logical.device, torch.ops._C_ascend)

    def resolve():
        if cpu_lru:
            staging.resolve(inputs, outputs, geometry, emit_plan=True)
        else:
            torch.ops._C_ascend.hisparse_resolve_residency(*inputs, *outputs, *geometry, True)

    resolve()
    assert not errors[:, 0].any().item()
    expected = torch.full((rows, topk), -1, dtype=torch.int32)
    for i, column in enumerate(columns):
        if i or not stage_shared:
            expected[0, column] = first_cold + i + block
    if not stage_shared:
        expected[1, 193] = -(first_cold + block) - 2
    expected[1, 63] = first_cold + 5 + block
    torch.testing.assert_close(plan[:, :topk].cpu(), expected)
    expected_bitmap = torch.zeros((rows, 8), dtype=torch.int64)
    expected_bitmap[0, 0] = (0 if stage_shared else 1) | (1 << 1) | (1 << 31)
    expected_bitmap[0, 1] = 1 | (1 << 31)
    expected_bitmap[1, 0] = (0 if stage_shared else 1 << 6) | (1 << 1)
    torch.testing.assert_close(plan[:, topk:].cpu(), expected_bitmap.int())
    if stage_shared:
        assert swap_counts.cpu().tolist() == [1, 0, 0, 0]

    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            resolve()
        graph.replay()
        assert (plan[:, :topk] == -1).all().item()
        assert not plan[:, topk:].any().item()
        # Removing one resident entry shifts the new miss across a bitmap
        # word boundary after attention compaction.
        logical[0, 0] = -1
        logical[0, 1024] = first_cold + 6
        graph.replay()
        expected_bitmap.zero_()
        expected_bitmap[0, 0] = 1 << 31
        torch.testing.assert_close(plan[:, topk:].cpu(), expected_bitmap.int())
        assert plan[0, 1023].item() == first_cold + 6 + block
    finally:
        torch.npu.synchronize()
        graph.reset()


@_arch22_only
@pytest.mark.parametrize("gather_repeated", [False, True])
def test_native_resolver_overlap_plan_compacts_with_attention(gather_repeated):
    def npu(values, dtype=torch.int32):
        return torch.tensor(values, device="npu", dtype=dtype)

    logical = npu([[0, 4, -1, 5, 5, 8], [5, 1, 4, 8, -1, 9], [5, 5, 5, 5, 5, 5]])
    hot_table, source, resident = npu([[1, 2]]), npu([[1, 2, 3]]), npu([[3, 0, 0]])
    requests, states, valid_rows = npu([0, 0, -1]), npu([0]), npu([2])
    tags = npu([[-1, -1, -1, 8, -1, -1, -1, -1]])
    lru = npu([list(range(8))], dtype=torch.int16)
    physical, plan, attention = (torch.empty_like(logical) for _ in range(3))
    errors = torch.zeros((3, 8), dtype=torch.int32, device="npu")
    stats = torch.zeros(2, dtype=torch.int64, device="npu")
    swap_host = torch.full_like(logical, -99) if gather_repeated else None
    swap_device = torch.full_like(logical, -99) if gather_repeated else None
    swap_counts = torch.full_like(requests, -99) if gather_repeated else None

    def resolve():
        torch.ops._C_ascend.hisparse_resolve_residency(
            logical,
            hot_table,
            requests,
            states,
            source,
            resident,
            valid_rows,
            tags,
            lru,
            physical,
            plan,
            errors,
            attention,
            None,
            swap_host,
            swap_device,
            swap_counts,
            None,
            stats,
            16,
            4,
            4,
            4,
            0,
            8,
            8,
            32,
            True,
        )

    resolve()
    if gather_repeated:
        assert plan.cpu().tolist() == [[-1] * 6, [-1, -1, -1, -1, 13, -1], [-1] * 6]
        assert swap_counts.cpu().tolist() == [2, 0, 0]
        assert swap_host.cpu().tolist() == [[9, 12] + [-99] * 4, [-99] * 6, [-99] * 6]
        assert swap_device.cpu().tolist() == [[4, 5] + [-99] * 4, [-99] * 6, [-99] * 6]
    else:
        assert plan.cpu().tolist() == [[-1, -1, 9, -11, 12, -1], [-11, -1, -1, -14, 13, -1], [-1] * 6]
    assert attention.cpu().tolist() == [[24, 11, 8, 8, 9, -1], [8, 25, 11, 9, 10, -1], [-1] * 6]
    assert tags.cpu().tolist() == [[9, 12, 13, 8, -1, -1, -1, -1]]
    assert lru.cpu().tolist() == [[4, 5, 6, 7, 0, 1, 2, 3]]
    assert stats.cpu().tolist() == [5, 3]
    resolve()
    assert plan.cpu().tolist() == [[-1] * 6] * 3
    if gather_repeated:
        assert swap_counts.cpu().tolist() == [0] * 3
    assert stats.cpu().tolist() == [13, 3]


@pytest.mark.parametrize("indexed", [False, True])
def test_resident_c8_mapping_graph(indexed):
    if DEVICE_TYPE != AscendDeviceType.A3:
        pytest.skip("requires the A3 resident mapping path")
    rows, topk, cols, block_size, stride_rows = 4, 2048, 8192, 128, 560
    tokens = torch.arange(topk, dtype=torch.int32).repeat(rows, 1)
    tokens[1, :7] = torch.tensor([128, -1, 256, 128, cols * block_size - 1, cols * block_size, -(2**31)])
    requests = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    states = torch.tensor([1, 0, -1, 7], dtype=torch.int32) if indexed else None
    pages = torch.arange(1, 2 * cols + 1, dtype=torch.int32).view(2, cols)
    num_blocks = 2 * cols + 1
    pages[:, 2] = 0
    pages[:, -1] = -1
    logical = torch.empty((rows, topk * 2), dtype=torch.int32, device="npu")[:, ::2]
    table = torch.empty((2, cols * 2), dtype=torch.int32, device="npu")[:, 1::2]
    padded_output = torch.full((rows, topk * 2), 99, dtype=torch.int32, device="npu")
    output = padded_output[:, ::2]
    request_device = requests.npu()
    state_device = states.npu() if indexed else None
    valid_rows = torch.tensor([rows], dtype=torch.int32, device="npu")
    logical.copy_(tokens)
    table.copy_(pages)

    def forward():
        map_resident_c8_indices(
            logical,
            request_device,
            state_device,
            table,
            valid_rows,
            output,
            block_size=block_size,
            stride_rows=stride_rows,
            num_blocks=num_blocks,
        )

    with _replay_graph(forward) as (graph, stream):
        with torch.npu.graph(graph, stream=stream):
            forward()
        for live, page_id in ((4, 0), (4, 127), (1, 8192), (4, num_blocks), (0, 0), (4, 0)):
            pages[:, 2] = page_id
            table.copy_(pages)
            valid_rows.fill_(live)
            graph.replay()
            expected = torch.full_like(tokens, -1)
            for row in range(live):
                state = int((states if indexed else requests)[row])
                if 0 <= state < len(pages):
                    logical_rows = tokens[row][(tokens[row] >= 0) & (tokens[row] < cols * block_size)]
                    resident_pages = pages[state, logical_rows // block_size]
                    present = (resident_pages > 0) & (resident_pages < num_blocks)
                    mapped = resident_pages[present] * stride_rows + logical_rows[present] % block_size
                    expected[row, : len(mapped)] = mapped
            torch.testing.assert_close(output.cpu(), expected)
            assert torch.all(padded_output[:, 1::2].cpu() == 99)
