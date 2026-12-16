# SPDX-License-Identifier: Apache-2.0
"""Verify the registered Moon operator and full-batch recovery on real NPU inputs."""

import pytest
import torch

from tests.e2e.pull_request.one_card.model_runner_v2.utils import fp32_boundary_inputs
from vllm_ascend.utils import AscendDeviceType, bootstrap_custom_op_env, get_ascend_device_type
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p
from vllm_ascend.worker.v2.sample.moon import moon_or_stock


@pytest.fixture(scope="module")
def moon():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("Moon extension requires A2 or A3")
    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    return torch.ops._C_ascend._try_moon


def assert_same_bits(out, ref):
    assert torch.equal(out.cpu().view(torch.int32), ref.cpu().view(torch.int32))


def inputs(rows):
    x = torch.randn(rows, 248320, generator=torch.Generator().manual_seed(7)).npu()
    k = torch.full((rows,), 20, dtype=torch.int32, device="npu")
    p = torch.full((rows,), 0.95, dtype=torch.float32, device="npu")
    return x, k, p


@pytest.mark.parametrize(
    ("case", "rows"),
    [(case, rows) for case in ("combined", "k_only", "equal", "large_k") for rows in (1, 8, 96)]
    # Top-P alone bypasses Moon. A mixed batch needs at least two rows.
    + [("p_only", 1), ("mixed", 8), ("mixed", 96)],
)
def test_filter_and_retry(moon, rows, case):
    x, k, p = inputs(rows)
    if case == "mixed":
        x[0].zero_()
    elif case == "equal":
        x.zero_()
    elif case == "large_k":
        k[0] = 128
    elif case == "p_only":
        k = None
    elif case == "k_only":
        p = None
    original = x.clone()
    calls = []

    def stock(logits, k, p, **kwargs):
        calls.append(logits.data_ptr())
        return apply_top_k_top_p(logits, k=k, p=p, **kwargs)

    out = moon_or_stock(x, k, p, stock, batch_invariant=False)
    ref = apply_top_k_top_p(original.clone(), k=k, p=p)
    assert_same_bits(out, ref)
    assert torch.equal(x.cpu(), original.cpu())
    assert calls == ([] if case in ("combined", "k_only") else [x.data_ptr()])


def test_tied_boundary(moon):
    x, k, p = inputs(2)
    x.fill_(-100.0)
    x[:, :18] = 1.0
    x[0, 18] = 1.0
    x[:, 71975] = 0.9
    x[:, 80123] = 0.9
    out, state = moon(x, k, p)
    assert state[:16].cpu().tolist() == [20] * 8 + [19] * 8
    ref = apply_top_k_top_p(x, k=k, p=p)
    assert_same_bits(out, ref)


def test_metadata(moon):
    x, k, p = inputs(2)
    with pytest.raises(RuntimeError, match="248320"):
        moon(x[:, :-1], k, p)
    with pytest.raises(RuntimeError, match="per-row"):
        moon(x, k.long(), p)


def test_capture_routes_to_stock(moon):
    x, k, p = inputs(2)
    calls = []

    def stock(logits, k, p, **kwargs):
        calls.append(True)
        return apply_top_k_top_p(logits, k=k, p=p, **kwargs)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        apply_top_k_top_p(x, k=k, p=p)
        with torch.npu.graph(graph, stream=stream):
            out = moon_or_stock(x, k, p, stock, batch_invariant=False)
        assert calls == [True]
        for value in (1, 20):
            k.fill_(value)
            graph.replay()
            ref = apply_top_k_top_p(x, k=k, p=p)
            assert_same_bits(out, ref)


def test_per_row_fp32_boundary(moon):
    # Same rounding-sensitive scores as #25903. Stock on this device decides the exact cutoff.
    logits, k, p = fp32_boundary_inputs(-torch.inf)
    x = logits.npu()
    out, state = moon(x, k, p)
    # A fallback would make the differential comparison vacuous.
    assert (state[:32].cpu() > 0).all()
    assert_same_bits(out, apply_top_k_top_p(x, k=k, p=p))


def test_explicit_one_drops_underflowed_probability(moon):
    # exp(-200) rounds to zero in FP32. Only an explicit P runs the prefix scan.
    x, k, p = inputs(1)
    x.fill_(-torch.inf)
    x[0, 0] = 0.0
    x[0, 1] = -200.0
    k.fill_(2)
    p.fill_(1.0)
    for probability, expected_count in ((None, 2), (p, 1)):
        out, state = moon(x, k, probability)
        assert state[:8].cpu().tolist() == [expected_count] * 8
        assert_same_bits(out, apply_top_k_top_p(x.clone(), k=k, p=probability))
        assert torch.isfinite(out.cpu()).sum().item() == expected_count


def test_custom_fill(moon):
    x, k, p = inputs(2)
    result = moon_or_stock(x, k, p, apply_top_k_top_p, batch_invariant=False, mask_value=-123.0)
    assert_same_bits(result, apply_top_k_top_p(x, k=k, p=p, mask_value=-123.0))


def test_queue_releases_outputs(moon):
    x, k, p = inputs(8)
    moon(x, k, p)
    torch.npu.synchronize()
    baseline = torch.npu.memory_allocated()
    for _ in range(12):
        moon(x, k, p)
        torch.npu.synchronize()
    # Allow allocator rounding and one outstanding output, but not a batch per call.
    assert torch.npu.memory_allocated() - baseline < 2 * x.numel() * x.element_size()
