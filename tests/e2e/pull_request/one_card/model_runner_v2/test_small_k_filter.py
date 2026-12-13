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


def test_small_k_ties_and_tail(small_k):
    logits = torch.full((3, 248320), -100.0)
    ids = [248319, 4095, 4096, 245760, 0, *range(128, 128 * 16, 128)]
    logits[0, ids] = -torch.arange(20, dtype=torch.float32) / 1024
    logits[1, :20] = -torch.arange(20, dtype=torch.float32)
    logits[1, -1] = -19.0  # Late tie at the kth score.
    # Row 2 is a plateau. A zero status requires retrying with the original input.
    x = logits.npu()
    out, status = small_k(x, 20, 0.95)
    assert status[:, 0].cpu().tolist() == [19, 0, 0]
    expected = torch.full_like(logits, -torch.inf)
    expected[0, ids[:19]] = logits[0, ids[:19]]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(x.cpu(), logits, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="1 <= k <= 31"):
        small_k(x, 32, 0.95)


def test_small_k_matches_cann(small_k):
    torch.manual_seed(0)
    x = torch.randn(96, 248320, dtype=torch.float32, device="npu")
    k = torch.full((96,), 20, dtype=torch.int32, device="npu")
    p = torch.full((96,), 0.95, dtype=torch.float32, device="npu")

    def stock():
        return torch_npu.npu_top_k_top_p(x, k=k, p=p)

    def candidate():
        return small_k(x, 20, 0.95)

    expected = stock()
    out, status = candidate()
    counts = status[:, 0].cpu()
    assert ((counts >= 0) & (counts <= 20)).all()
    valid = counts > 0
    assert valid.any()
    actual = out.cpu()
    torch.testing.assert_close(actual[valid], expected.cpu()[valid], rtol=0, atol=0)
    assert torch.isneginf(actual[~valid]).all()
    print(f"small-k: {int(valid.sum())}/96 rows accepted")
    if not valid.all():
        return

    # Diagnostic only: exclude retry/dispatch policy and avoid timing assertions on shared CI.
    ops = [("stock", stock), ("candidate", candidate)]
    timings: dict[str, list[float]] = {"stock": [], "candidate": []}
    for i in range(12):
        for name, op in ops if i % 2 == 0 else ops[::-1]:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            result = op()
            end.record()
            end.synchronize()
            if i >= 2:
                timings[name].append(start.elapsed_time(end) * 1000)
            del result
    for name, samples in timings.items():
        print(f"{name} median event time (us): {median(samples):.2f}")
