# SPDX-License-Identifier: Apache-2.0

import importlib

import pytest
import torch
import torch_npu

from tests.e2e.pull_request.one_card.model_runner_v2.utils import fp32_boundary_inputs
from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.utils import AscendDeviceType, bootstrap_custom_op_env, get_ascend_device_type
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p
from vllm_ascend.worker.v2.sample.moon import moon_or_stock


@pytest.fixture(scope="module")
def moon_ops():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Moon extension requires A2, A3 or A5")
    bootstrap_custom_op_env()
    importlib.import_module("vllm_ascend.vllm_ascend_C")
    return torch.ops._C_ascend


@pytest.fixture(scope="module")
def moon(moon_ops):
    if get_ascend_device_type() == AscendDeviceType.A5:
        pytest.skip("Legacy Moon is not built on A5")
    return moon_ops._try_moon


@pytest.fixture(scope="module")
def device_ops(moon_ops):
    if not (
        get_current_hardware_profile().supports_moon_sampling(torch.npu.get_device_name())
        or get_ascend_device_type() == AscendDeviceType.A5
    ):
        pytest.skip("Unsupported Moon device")
    if not all(hasattr(moon_ops, name) for name in ("_moon_device", "_moon_wide")):
        pytest.skip("Moon kernels are not installed; use the experimental A5 benchmark build")
    return moon_ops


def assert_same_bits(out, ref):
    assert torch.equal(out.cpu().view(torch.int32), ref.cpu().view(torch.int32))


@torch.inference_mode()
def test_device_recovery(device_ops):
    op = device_ops._moon_device
    logits, k, p = inputs(4)
    logits[0].zero_()
    logits[1].fill_(-torch.inf)
    logits[1, :4097] = 0
    logits[1, :23] = 2
    logits[2].fill_(-torch.inf)
    logits[2, :3] = 0
    k[1], k[2], k[3] = 24, 1, 31
    p[1], p[2] = 0.030528903007507324, 1 / 3
    original = logits.clone()
    held = []
    for probabilities in (None, p):
        ref = apply_top_k_top_p(original.clone(), k=k, p=probabilities)
        out, _ = op(logits, k, probabilities)
        held.append((out, ref))
    for out, ref in held:
        assert_same_bits(out, ref)
    assert_same_bits(logits, original)


@pytest.mark.parametrize("with_p", [False, True])
@torch.inference_mode()
def test_wide_ties_and_per_row_probabilities(device_ops, with_p):
    logits, k, p = inputs(8)
    k.copy_(torch.tensor([20, 31, 32, 40, 50, 64, 100, 128], dtype=torch.int32))
    p.copy_(torch.tensor([0.95, 1 / 3, 1.0, 0.04, 0.7, 0.5, 0.9, 0.5], dtype=torch.float32))
    probabilities = p if with_p else None
    for count, value in (
        (192, 0.0),
        (4097, 0.0),
        (4097, -2e30),
    ):
        logits.fill_(-torch.inf)
        logits[:, :count] = value
        original = logits.clone()
        ref = apply_top_k_top_p(original.clone(), k=k, p=probabilities)
        out, _ = device_ops._moon_wide(logits, k, probabilities)
        assert_same_bits(out, ref)
        assert_same_bits(logits, original)


@torch.inference_mode()
def test_wide_replay_with_changing_requests(device_ops):
    op = device_ops._moon_wide
    logits, k, p = inputs(8)
    k.fill_(40)
    for _ in range(3):
        op(logits, k, p)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out, _ = op(logits, k, p)

    keys = torch.tensor([20, 31, 32, 40, 50, 64, 100, 128], dtype=torch.int32)
    generator = torch.Generator().manual_seed(355)
    probabilities = torch.tensor([0.95, 1 / 3, 1.0, 0.04] * 2, dtype=torch.float32)
    for i in range(8):
        logits.copy_(torch.randn(logits.shape, generator=generator))
        logits[0, :192] = 12
        k.copy_(keys.roll(i))
        p.copy_(probabilities.roll(i))
        original = logits.clone()
        graph.replay()
        ref = apply_top_k_top_p(original.clone(), k=k, p=p)
        assert_same_bits(out, ref)
        assert_same_bits(logits, original)


def inputs(rows):
    x = torch.randn(rows, 248320, generator=torch.Generator().manual_seed(7)).npu()
    k = torch.full((rows,), 20, dtype=torch.int32, device="npu")
    p = torch.full((rows,), 0.95, dtype=torch.float32, device="npu")
    return x, k, p


@pytest.mark.parametrize(
    ("case", "rows"),
    [(case, rows) for case in ("combined", "k_only", "equal", "large_k") for rows in (1, 8, 96)]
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


@pytest.mark.parametrize("op_name", ["_try_moon", "_moon_device", "_moon_wide"])
def test_per_row_fp32_boundary(request, op_name):
    moon = (
        request.getfixturevalue("moon")
        if op_name == "_try_moon"
        else getattr(request.getfixturevalue("device_ops"), op_name)
    )
    logits, k, p = fp32_boundary_inputs(-torch.inf)
    if op_name == "_moon_wide":
        # Route through Wide without changing the sensitive K20 row.
        k[3] = 40
        logits[3, 20:40] = torch.arange(-47, -67, -1, dtype=torch.float32)
    x = logits.npu()
    reference = torch_npu.npu_top_k_top_p(x.clone(), k=k, p=p)
    out, state = moon(x, k, p)
    if op_name == "_try_moon":
        assert (state[:32].cpu() > 0).all()
    assert_same_bits(out, reference)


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
    assert torch.npu.memory_allocated() - baseline < 2 * x.numel() * x.element_size()
