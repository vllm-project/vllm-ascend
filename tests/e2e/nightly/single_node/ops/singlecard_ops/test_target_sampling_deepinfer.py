# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.worker.v2.sample.target_sampling_deepinfer import (
    fused_target_logits,
)


def _reference(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor,
) -> torch.Tensor:
    scaled = logits.float() / temperatures.unsqueeze(1)
    probs = torch.softmax(scaled, dim=-1)
    sorted_probs, sorted_indices = torch.sort(
        probs,
        dim=-1,
        descending=True,
        stable=True,
    )
    remove_sorted = sorted_probs.cumsum(dim=-1) - sorted_probs > top_p.unsqueeze(1)
    remove = torch.zeros_like(remove_sorted)
    remove.scatter_(1, sorted_indices, remove_sorted)

    filtered = scaled.masked_fill(remove, -float("inf"))
    order = torch.argsort(
        filtered,
        dim=-1,
        descending=True,
        stable=True,
    )
    ranks = torch.empty_like(order)
    rank_values = torch.arange(
        logits.shape[1],
        device=logits.device,
    ).expand_as(order)
    ranks.scatter_(1, order, rank_values)
    remove |= (top_k >= 0).unsqueeze(1) & (ranks >= top_k.clamp(max=logits.shape[1]).unsqueeze(1))
    return torch.softmax(
        scaled.masked_fill(remove, -float("inf")),
        dim=-1,
    )


@pytest.mark.parametrize(
    ("rows", "vocab_size", "dtype"),
    [
        (1, 1024, torch.float32),
        (17, 1001, torch.float32),
        (80, 129280, torch.float32),
        (96, 129280, torch.float32),
        (3, 129280, torch.bfloat16),
    ],
)
def test_fused_target_logits(
    rows: int,
    vocab_size: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(19 + rows)
    logits = torch.randn(
        rows,
        vocab_size,
        dtype=dtype,
        device="npu",
    )
    temperatures = torch.linspace(
        0.55,
        1.6,
        rows,
        dtype=torch.float32,
        device="npu",
    )
    top_p = torch.linspace(
        0.7,
        1.0,
        rows,
        dtype=torch.float32,
        device="npu",
    )
    top_k = torch.tensor(
        [-1 if row % 3 == 0 else min(vocab_size, 23 + row) for row in range(rows)],
        dtype=torch.int32,
        device="npu",
    )

    original = logits.clone()
    masked = fused_target_logits(
        logits,
        temperatures,
        top_p,
        top_k,
    )
    actual = masked.softmax(-1)
    assert torch.equal(logits, original)
    finite = torch.isfinite(masked)
    torch.testing.assert_close(masked[finite], (logits.float() / temperatures[:, None])[finite], atol=1e-6, rtol=1e-6)
    expected = _reference(
        logits,
        temperatures,
        top_p,
        top_k,
    )

    assert actual.dtype == torch.float32
    assert actual.shape == logits.shape
    assert actual.is_contiguous()
    torch.testing.assert_close(
        actual.sum(dim=1),
        torch.ones(rows, device="npu"),
        rtol=0,
        atol=1e-6,
    )
    actual_mask = actual > 0
    expected_mask = expected > 0
    mask_difference = actual_mask != expected_mask
    # The sort-free reduction can choose one adjacent token differently at an
    # FP32 TopP boundary. Keep that exception local to one token per row.
    assert torch.all(mask_difference.sum(dim=1) <= 1)
    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-4,
        atol=5e-6,
    )
    kept = actual_mask.sum(dim=1)
    active_top_k = top_k >= 0
    assert torch.all(kept[active_top_k] <= top_k[active_top_k].clamp(max=vocab_size))


def test_fused_target_masked_logits_contract():
    torch.manual_seed(71)
    logits = torch.randn(3, 1001, dtype=torch.bfloat16, device="npu")
    original = logits.clone()
    temperature = torch.tensor([0.6, 1.0, 1.4], device="npu")
    top_p = torch.tensor([0.8, 0.95, 1.0], device="npu")
    top_k = torch.tensor([-1, 17, 1001], dtype=torch.int32, device="npu")
    masked = fused_target_logits(logits, temperature, top_p, top_k)
    probabilities = _reference(logits, temperature, top_p, top_k)
    finite = torch.isfinite(masked)
    torch.testing.assert_close(
        masked[finite],
        (logits.float() / temperature[:, None])[finite],
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        masked.softmax(-1),
        probabilities,
        atol=1e-6,
        rtol=1e-4,
    )
    assert torch.equal(logits, original)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mapping_dtype", [torch.int32, torch.int64])
def test_fused_target_request_parameters(dtype, mapping_dtype):
    torch.manual_seed(97)
    # Nonuniform row ownership and unused request slots, independent of BS.
    logits = torch.randn(7, 1024, dtype=dtype, device="npu")
    original = logits.clone()
    mapping = torch.tensor([4, 1, 4, 3, 1, 1, 3], dtype=mapping_dtype, device="npu")
    temperature = torch.tensor([1.0, 0.7, 1.0, 0.0, 1.3], device="npu")
    top_p = torch.tensor([1.0, 0.85, 1.0, 1.0, 0.95], device="npu")
    top_k = torch.tensor([1024, 17, 1024, 1024, -1], dtype=torch.int64, device="npu")
    actual = fused_target_logits(
        logits,
        temperature,
        top_p,
        top_k,
        row_to_request=mapping,
    )
    expanded_temperature = temperature[mapping.long()]
    expanded_temperature = torch.where(expanded_temperature == 0, 1.0, expanded_temperature)
    expected = _reference(
        logits,
        expanded_temperature,
        top_p[mapping.long()],
        top_k[mapping.long()],
    )
    torch.testing.assert_close(actual.softmax(-1), expected, atol=5e-6, rtol=2e-4)
    assert torch.equal(logits, original)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_target_optional_parameters(dtype):
    logits = torch.randn(3, 1024, dtype=dtype, device="npu")
    # None is a scalar default inside the kernel, with no external Fill.
    actual = fused_target_logits(logits)
    torch.testing.assert_close(
        actual,
        logits.float(),
        atol=1e-6,
        rtol=1e-4,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_target_temperature_only(dtype):
    logits = torch.randn(3, 1001, dtype=dtype, device="npu")
    original = logits.clone()
    temperature = torch.tensor([0.0, 0.7, 1.3], device="npu")
    actual = fused_target_logits(logits, temperature)
    effective_temperature = torch.where(temperature == 0, 1.0, temperature)
    torch.testing.assert_close(actual, logits.float() / effective_temperature[:, None], atol=1e-6, rtol=1e-6)
    assert torch.equal(logits, original)
