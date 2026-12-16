# SPDX-License-Identifier: Apache-2.0
"""Verify the registered Moon operator and full-batch recovery on real NPU inputs."""

import pytest
import torch
import torch_npu

from vllm_ascend.utils import AscendDeviceType, bootstrap_custom_op_env, get_ascend_device_type
from vllm_ascend.worker.v2.sample.moon import moon_or_stock


@pytest.fixture(scope="module")
def moon():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("Moon extension requires A2 or A3")
    bootstrap_custom_op_env()
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    return torch.ops._C_ascend._try_moon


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
        return torch_npu.npu_top_k_top_p(logits, k=k, p=p)

    out = moon_or_stock(x, k, p, stock)
    ref = torch_npu.npu_top_k_top_p(original.clone(), k=k, p=p)
    assert torch.equal(out.cpu().view(torch.int32), ref.cpu().view(torch.int32))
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
    ref = torch_npu.npu_top_k_top_p(x, k=k, p=p)
    assert torch.equal(out.cpu().view(torch.int32), ref.cpu().view(torch.int32))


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
        return torch_npu.npu_top_k_top_p(logits, k=k, p=p)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        torch_npu.npu_top_k_top_p(x, k=k, p=p)
        with torch.npu.graph(graph, stream=stream):
            out = moon_or_stock(x, k, p, stock)
        assert calls == [True]
        for value in (1, 20):
            k.fill_(value)
            graph.replay()
            ref = torch_npu.npu_top_k_top_p(x, k=k, p=p)
            assert torch.equal(out.cpu().view(torch.int32), ref.cpu().view(torch.int32))
