# SPDX-License-Identifier: Apache-2.0
"""A2 differential coverage for the experimental small-k operator (#25107)."""

from statistics import median

import pytest
import torch
import torch_npu

from vllm_ascend.utils import AscendDeviceType, bootstrap_custom_op_env, get_ascend_device_type


@pytest.fixture(scope="module")
def small_k():
    if get_ascend_device_type() != AscendDeviceType.A2:
        pytest.skip("requires A2")
    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # type: ignore[import-not-found, import-untyped]  # noqa: F401

    return torch.ops._C_ascend._try_small_k


@pytest.mark.parametrize("cooperative", [False, True])
def test_small_k_ties_and_tail(small_k, cooperative):
    logits = torch.full((3, 248320), -100.0)
    ids = [248319, 4095, 4096, 245760, 0, *range(128, 128 * 16, 128)]
    logits[0, ids] = -torch.arange(20, dtype=torch.float32) / 1024
    logits[1, :20] = -torch.arange(20, dtype=torch.float32)
    logits[1, -1] = -19.0  # Late tie at the kth score.
    # Row 2 is a plateau. A zero status requires retrying with the original input.
    x = logits.npu()
    out, status = small_k(x, 20, 0.95, cooperative)
    assert status[:, 0].cpu().tolist() == [19, 0, 0]
    expected = torch.full_like(logits, -torch.inf)
    expected[0, ids[:19]] = logits[0, ids[:19]]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(x.cpu(), logits, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="1 <= k <= 31"):
        small_k(x, 32, 0.95)


def test_cooperative_shard_boundaries(small_k):
    logits = torch.full((4, 248320), -torch.inf)
    ends = [62080 * i for i in range(1, 5)]
    for i, end in enumerate(ends):
        logits[0, end - 5 : end] = torch.arange(5) + 5 * i
    logits[1:, :19] = torch.arange(19)
    logits[1:, 62079] = -1
    logits[1, 62078] = -1  # Local eviction tie.
    logits[2, 62080] = -1  # Equal scores in different shards.
    out, status = small_k(logits.npu(), 20, 1.0, True)
    assert status[:, 0].cpu().tolist() == [20, 0, 0, 20]
    logits[1:3] = -torch.inf
    torch.testing.assert_close(out.cpu(), logits, rtol=0, atol=0)


@pytest.mark.parametrize("cooperative", [False, True])
def test_small_k_sparse_mask_graph_replay(small_k, cooperative):
    # Seed a finite cutoff. Hit bit 63 in the preceding pair's second tile
    # and bit 39 in the tail, leaving stale peaks outside the tail mask.
    logits = torch.full((2, 248320), -torch.inf)
    logits[0, :20] = -30 - torch.arange(20, dtype=torch.float32)
    ids = [241663, 245760, 245888, 247040, 248319]
    logits[0, ids] = -torch.arange(5, dtype=torch.float32)
    expected = torch.full_like(logits, -torch.inf)
    expected[0, ids[:3]] = logits[0, ids[:3]]
    x = logits.npu()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        small_k(x, 20, 0.95, cooperative)
        with torch.npu.graph(graph, stream=stream):
            out, status = small_k(x, 20, 0.95, cooperative)
        # Both the accepted row and the all-masked retry change on replay.
        for order in ([1, 0], [0, 1]):
            x.copy_(logits[order])
            graph.replay()
            assert status[:, 0].cpu().tolist() == [3 if i == 0 else 0 for i in order]
            torch.testing.assert_close(out.cpu(), expected[order], rtol=0, atol=0)


@pytest.mark.parametrize(("top_p", "count"), [(0.9499, 1), (0.95, 0), (0.9501, 2)])
@pytest.mark.parametrize("cooperative", [False, True])
def test_small_k_rounding_guard(small_k, top_p, count, cooperative):
    # At the middle cut FP32 accumulation order can change the support.
    # Request a retry rather than choosing a side on behalf of the sampler.
    logits = torch.full((1, 248320), -100.0)
    logits[0, :2] = torch.tensor([0.0, -2.9444384574890137])
    out, status = small_k(logits.npu(), 2, top_p, cooperative)
    assert status[0, 0].item() == count
    logits[:, count:] = -torch.inf
    torch.testing.assert_close(out.cpu(), logits, rtol=0, atol=0)


def test_moon24_ninth_peak(small_k):
    # Lane zero has 19 winners in eight groups. The ninth peak can
    # tie or displace candidate 20 on lane one, requiring a retry.
    logits = torch.full((4, 248320), -100.0)
    logits[:3, :12] = -torch.arange(12, dtype=torch.float32)
    for i in range(1, 8):
        logits[:3, i * 8192] = -11 - i
    logits[:3, 256] = -19
    logits[:3, 8 * 8192] = torch.tensor([-20.0, -19.0, -18.5])
    logits[3, -21:] = torch.arange(21, dtype=torch.float32)
    x = logits.npu()
    out, status = small_k(x, 20, 0.95, False, True)
    assert status[:, 0].cpu().tolist() == [3, 0, 0, 3]
    expected = torch.full_like(logits, -torch.inf)
    expected[0, :3] = logits[0, :3]
    expected[3, -3:] = logits[3, -3:]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(x.cpu(), logits, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="moon24 requires"):
        small_k(x, 21, 0.95, False, True)


@pytest.mark.parametrize("rows", [1, 2, 4, 5, 6, 8, 16, 32])
def test_small_k_graph_latency(small_k, rows):
    """Compare eager and captured calls in bursts; exclude input preparation and capture."""
    torch.manual_seed(25107)
    x = torch.randn(rows, 248320, dtype=torch.float32, device="npu")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        # Capture once per implementation. Keep both graphs and outputs live.
        eager = {
            "bitwalk": lambda: small_k(x, 20, 0.95),
            "stripe": lambda: small_k(x, 20, 0.95, True),
            "moon24": lambda: small_k(x, 20, 0.95, False, True),
        }
        graphs = {}
        captured = {}
        for name, op in eager.items():
            op()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                captured[name] = op()
            graphs[name] = graph
        # Replay must consume new data, not return the capture-time result.
        x.normal_()
        k = torch.full((rows,), 20, dtype=torch.int32, device="npu")
        p = torch.full((rows,), 0.95, dtype=torch.float32, device="npu")
        expected = torch_npu.npu_top_k_top_p(x.clone(), k=k, p=p).cpu()
        accepted = True
        for name, op in eager.items():
            out, status = op()
            graphs[name].replay()
            replay, flags = captured[name]
            assert torch.equal(flags, status)
            actual = out.cpu()
            torch.testing.assert_close(replay.cpu(), actual, rtol=0, atol=0)
            counts = status[:, 0].cpu()
            valid = counts > 0
            assert torch.equal(torch.isfinite(actual).sum(dim=1), counts)
            assert torch.isneginf(actual[~valid]).all()
            torch.testing.assert_close(actual[valid], expected[valid], rtol=0, atol=0)
            print(f"B={rows} {name} accepted={int(valid.sum())}/{rows}")
            accepted &= bool(valid.all())
        if not accepted:
            pytest.skip("timing requires all rows to be accepted")
        ops = [(f"{name}-eager", op) for name, op in eager.items()]
        ops.extend((f"{name}-replay", graph.replay) for name, graph in graphs.items())
        samples: dict[str, list[float]] = {name: [] for name, _ in ops}
        burst = 16
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        for i in range(18):
            shift = i % len(ops)
            for name, op in ops[shift:] + ops[:shift]:
                start.record()
                for _ in range(burst):
                    op()
                end.record()
                end.synchronize()
                if i >= 6:
                    samples[name].append(start.elapsed_time(end) * 1000 / burst)
        for out, status in captured.values():
            assert torch.equal(status[:, 0].cpu(), torch.isfinite(expected).sum(dim=1))
            torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        for name, values in samples.items():
            print(f"B={rows} {name} median burst time (us/call): {median(values):.2f}")


@pytest.mark.parametrize(
    ("rows", "top_k", "top_p"),
    [(rows, 20, 0.95) for rows in (1, 2, 4, 8, 16, 32, 64, 96)]
    + [(1, 1, 1.0), (4, 2, 0.5), (8, 20, 0.8), (16, 31, 0.99)],
)
def test_small_k_matches_cann(small_k, rows, top_k, top_p):
    torch.manual_seed(0)
    x = torch.randn(rows, 248320, dtype=torch.float32, device="npu")
    k = torch.full((rows,), top_k, dtype=torch.int32, device="npu")
    p = torch.full((rows,), top_p, dtype=torch.float32, device="npu")

    def stock():
        return torch_npu.npu_top_k_top_p(stock_input, k=k, p=p)

    def candidate():
        return small_k(x, top_k, top_p)

    def cooperative():
        return small_k(x, top_k, top_p, True)

    before = x.clone()
    stock_input = x.clone()
    expected = stock()
    out, status = candidate()
    counts = status[:, 0].cpu()
    assert ((counts >= 0) & (counts <= top_k)).all()
    valid = counts > 0
    assert valid.any()
    actual = out.cpu()
    assert torch.equal(x, before)
    assert torch.equal(torch.isfinite(actual).sum(dim=1), counts)
    torch.testing.assert_close(actual[valid], expected.cpu()[valid], rtol=0, atol=0)
    assert torch.isneginf(actual[~valid]).all()
    print(f"small-k B={rows} k={top_k} p={top_p}: {int(valid.sum())}/{rows} rows accepted")
    ops = [("stock", stock), ("bitwalk", candidate)]
    if rows <= 32:
        striped, flags = cooperative()
        assert torch.equal(x, before)
        assert torch.equal(flags, status)
        torch.testing.assert_close(striped.cpu(), actual, rtol=0, atol=0)
        ops.append(("stripe", cooperative))
    if not valid.all() or (top_k, top_p) != (20, 0.95):
        return

    # Diagnostic only: exclude retry/dispatch policy and avoid timing assertions on shared CI.
    timings: dict[str, list[float]] = {name: [] for name, _ in ops}
    for i in range(15):
        shift = i % len(ops)
        for name, op in ops[shift:] + ops[:shift]:
            if name == "stock":
                stock_input.copy_(x)
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            result = op()
            end.record()
            end.synchronize()
            if i >= 3:
                timings[name].append(start.elapsed_time(end) * 1000)
            del result
    for name, samples in timings.items():
        print(f"B={rows} {name} median event time (us): {median(samples):.2f}")
