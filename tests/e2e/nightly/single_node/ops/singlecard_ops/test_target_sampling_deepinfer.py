# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")


@pytest.fixture
def fused_target_logits():
    from vllm_ascend.worker.v2.sample.target_sampling_deepinfer import fused_target_logits

    return fused_target_logits


def _reference(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor | None,
) -> torch.Tensor:
    scaled = logits.float() / temperatures.unsqueeze(1)
    if top_k is not None:
        top_k = torch.where(top_k < 0, logits.shape[1], top_k).clamp(max=logits.shape[1])
    return apply_top_k_top_p_pytorch(scaled, k=top_k, p=top_p).softmax(-1)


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
    fused_target_logits,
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
    top_k = None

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


def test_fused_target_masked_logits_contract(fused_target_logits):
    torch.manual_seed(71)
    logits = torch.randn(3, 1001, dtype=torch.bfloat16, device="npu")
    original = logits.clone()
    temperature = torch.tensor([0.6, 1.0, 1.4], device="npu")
    top_p = torch.tensor([0.8, 0.95, 1.0], device="npu")
    top_k = None
    masked = fused_target_logits(logits, temperature, top_p, top_k)
    assert masked.stride(1) == 1
    assert masked.stride(0) > masked.shape[1]
    assert not masked.is_contiguous()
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


def test_padded_output_view_supports_native_consumers(fused_target_logits):
    from vllm_ascend.worker.v2.sample.logprob import compute_token_logprobs
    from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample

    torch.manual_seed(131)
    logits = torch.randn(4, 1001, dtype=torch.bfloat16, device="npu")
    masked = fused_target_logits(logits, top_p=torch.full((4,), 0.95, device="npu"))
    assert masked.stride(1) == 1
    assert not masked.is_contiguous()
    contiguous = masked.contiguous()
    token_ids = masked.argmax(-1, keepdim=True)
    torch.testing.assert_close(
        compute_token_logprobs(masked, token_ids),
        compute_token_logprobs(contiguous, token_ids),
    )
    inputs = dict(
        draft_logits_cache=None,
        draft_sampled=torch.tensor([0, 1, 0, 2], dtype=torch.int64, device="npu"),
        cu_num_logits=torch.tensor([0, 2, 4], dtype=torch.int32, device="npu"),
        pos=torch.arange(4, dtype=torch.int32, device="npu"),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32, device="npu"),
        expanded_idx_mapping=torch.tensor([0, 0, 1, 1], dtype=torch.int32, device="npu"),
        expanded_local_pos=torch.tensor([0, 1, 0, 1], dtype=torch.int32, device="npu"),
        temperature=torch.ones(2, device="npu"),
        seed=torch.tensor([7, 9], dtype=torch.int64, device="npu"),
        num_speculative_steps=1,
        use_entropy_verify=False,
    )
    sampled, counts = rejection_sample(masked, **inputs)
    expected_sampled, expected_counts = rejection_sample(contiguous, **inputs)
    assert torch.equal(counts, expected_counts)
    valid = torch.arange(sampled.shape[1], device="npu")[None, :] < counts[:, None]
    assert torch.equal(sampled[valid], expected_sampled[valid])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mapping_dtype", [torch.int32, torch.int64])
def test_fused_target_request_parameters(dtype, mapping_dtype, fused_target_logits):
    torch.manual_seed(97)
    # Nonuniform row ownership and unused request slots, independent of BS.
    logits = torch.randn(7, 1024, dtype=dtype, device="npu")
    original = logits.clone()
    mapping = torch.tensor([4, 1, 4, 3, 1, 1, 3], dtype=mapping_dtype, device="npu")
    temperature = torch.tensor([1.0, 0.7, 1.0, 0.0, 1.3], device="npu")
    top_p = torch.tensor([1.0, 0.85, 1.0, 1.0, 0.95], device="npu")
    top_k = None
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
        None,
    )
    torch.testing.assert_close(actual.softmax(-1), expected, atol=5e-6, rtol=2e-4)
    assert torch.equal(logits, original)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_temperature", [False, True])
@pytest.mark.parametrize("with_top_p", [False, True])
@pytest.mark.parametrize("with_mapping", [False, True])
def test_fused_target_optional_parameters(dtype, with_temperature, with_top_p, with_mapping, fused_target_logits):
    torch.manual_seed(101)
    logits = torch.randn(3, 1001, dtype=dtype, device="npu")
    mapping = torch.tensor([3, 1, 3], dtype=torch.int64, device="npu") if with_mapping else None
    parameter_rows = 4 if with_mapping else 3
    temperature = torch.linspace(0.7, 1.3, parameter_rows, device="npu") if with_temperature else None
    top_p = torch.linspace(0.75, 0.95, parameter_rows, device="npu") if with_top_p else None
    # The compiled call must receive valid tensors for every omitted argument,
    # including TopK, while its specialized body must not access those buffers.
    actual = fused_target_logits(logits, temperature, top_p, row_to_request=mapping)
    expected_temperature = temperature if temperature is not None else torch.ones(parameter_rows, device="npu")
    expected_top_p = top_p if top_p is not None else torch.ones(parameter_rows, device="npu")
    if mapping is not None:
        expected_temperature = expected_temperature[mapping]
        expected_top_p = expected_top_p[mapping]
    expected = _reference(logits, expected_temperature, expected_top_p, None)
    torch.testing.assert_close(
        actual.softmax(-1),
        expected,
        atol=5e-6,
        rtol=2e-4,
    )


@pytest.mark.parametrize(
    ("probabilities", "top_p", "expected_kept"),
    [([0.5, 0.3, 0.2], 0.6, [True, False, False]), ([0.4, 0.3, 0.3], 1.0, [True, True, True])],
)
@pytest.mark.parametrize("top_k_dtype", [torch.int32, torch.int64])
def test_explicit_top_k_retains_native_semantics(probabilities, top_p, expected_kept, top_k_dtype, fused_target_logits):
    logits = torch.tensor([probabilities], device="npu").log()
    original = logits.clone()
    top_k = torch.tensor([2], dtype=top_k_dtype, device="npu")
    top_p = torch.tensor([top_p], device="npu")
    actual = fused_target_logits(logits, top_p=top_p, top_k=top_k)
    assert torch.equal(torch.isfinite(actual), torch.tensor([expected_kept], device="npu"))
    torch.testing.assert_close(actual.softmax(-1), _reference(logits, torch.ones(1, device="npu"), top_p, top_k))
    assert torch.equal(logits, original)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_target_temperature_only(dtype, fused_target_logits):
    logits = torch.randn(3, 1001, dtype=dtype, device="npu")
    original = logits.clone()
    temperature = torch.tensor([0.0, 0.7, 1.3], device="npu")
    actual = fused_target_logits(logits, temperature)
    effective_temperature = torch.where(temperature == 0, 1.0, temperature)
    torch.testing.assert_close(actual, logits.float() / effective_temperature[:, None], atol=1e-6, rtol=1e-6)
    assert torch.equal(logits, original)
