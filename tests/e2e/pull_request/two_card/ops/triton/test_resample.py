# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Numerical tests for MRV2 categorical resampling on Ascend NPU.
#
# The tests exercise the public resample() API and use independent
# PyTorch/analytic references; no Triton implementation is reproduced here.

import gc

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.spec_decode.resample import resample
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample

DEVICE = "npu"
STAT_TRIALS = 4096
STAT_ATOL = 0.03


@pytest.fixture(scope="module", autouse=True)
def _npu_env():
    init_device_properties_triton()
    yield
    torch.npu.synchronize()
    gc.collect()
    torch.npu.empty_cache()


def _cu_num_logits(lengths: list[int]) -> torch.Tensor:
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return torch.tensor(cu, dtype=torch.int32, device=DEVICE)


def _expanded_mapping(lengths: list[int], req_state_rows: list[int] | None = None) -> torch.Tensor:
    if req_state_rows is None:
        req_state_rows = list(range(len(lengths)))
    mapping = torch.empty(sum(lengths), dtype=torch.int32)
    offset = 0
    for length, row in zip(lengths, req_state_rows):
        mapping[offset : offset + length] = row
        offset += length
    return mapping.to(DEVICE)


def _request_state_tensors(req_state_rows: list[int], temperatures: list[float]):
    max_num_reqs = max(req_state_rows) + 1
    temperature = torch.zeros(max_num_reqs, dtype=torch.float32, device=DEVICE)
    seed = torch.arange(max_num_reqs, dtype=torch.int64, device=DEVICE) * 104729 + 17
    for row, value in zip(req_state_rows, temperatures):
        temperature[row] = value
    return temperature, seed


def _position_tensor(num_logits: int) -> torch.Tensor:
    # Keep positions well inside int32 because the NPU RNG path casts them to int32.
    return torch.arange(num_logits, dtype=torch.int64, device=DEVICE) * 7 + 11


def _assert_distribution(samples: torch.Tensor, expected: torch.Tensor, atol: float = STAT_ATOL) -> None:
    samples_cpu = samples.cpu()
    assert int(samples_cpu.min()) >= 0
    assert int(samples_cpu.max()) < expected.numel()
    counts = torch.bincount(samples_cpu, minlength=expected.numel()).to(torch.float64)
    observed = counts / counts.sum()
    torch.testing.assert_close(observed, expected.to(torch.float64).cpu(), rtol=0.0, atol=atol)


def _repeat_rows(rows: torch.Tensor, repeats: int) -> torch.Tensor:
    return rows.unsqueeze(0).expand(repeats, -1).contiguous()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_full_draft_residual_accepts_logits_dtypes(dtype):
    """Full-draft residual supports fp16/bf16/fp32 target and draft logits with fp32 mass computation."""
    vocab_size = 4
    target_row = torch.tensor([2.0, -10.0, -10.0, -2.0], dtype=dtype, device=DEVICE)
    draft_row = torch.tensor([-2.0, -10.0, -10.0, 2.0], dtype=dtype, device=DEVICE)
    target_logits = torch.stack([target_row, target_row])
    draft_logits = draft_row.reshape(1, 1, vocab_size)
    target_lse = torch.logsumexp(target_row.float(), dim=0).reshape(1)
    draft_lse = torch.logsumexp(draft_row.float(), dim=0).reshape(1)
    sampled = torch.full((1, 2), -1, dtype=torch.int64, device=DEVICE)
    num_sampled = torch.zeros(1, dtype=torch.int32, device=DEVICE)

    resample(
        sampled,
        num_sampled,
        target_logits,
        target_lse,
        draft_logits,
        draft_lse,
        _cu_num_logits([2]),
        _expanded_mapping([2]),
        torch.zeros(2, dtype=torch.int32, device=DEVICE),
        torch.ones(1, dtype=torch.float32, device=DEVICE),
        torch.tensor([211], dtype=torch.int64, device=DEVICE),
        _position_tensor(2),
        has_draft_logits=True,
    )
    torch.npu.synchronize()

    assert sampled[0, 0].item() == 0
    assert num_sampled[0].item() == 1


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_full_draft_residual_preserves_target_only_vocabulary():
    target_row = torch.full((1025,), float("-inf"), device=DEVICE)
    target_row[0] = 0.0
    target_row[-1] = 1000.0
    draft_logits = torch.tensor([[[float("-inf"), 0.0]]], device=DEVICE)
    target_lse = torch.logsumexp(target_row, dim=0).reshape(1)
    sampled = torch.full((1, 2), -1, dtype=torch.int64, device=DEVICE)
    num_sampled = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    temperature, seed = _request_state_tensors([0], [1.0])

    resample(
        sampled,
        num_sampled,
        target_row.repeat(2, 1),
        target_lse,
        draft_logits,
        torch.zeros_like(target_lse),
        _cu_num_logits([2]),
        _expanded_mapping([2]),
        torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        temperature,
        seed,
        _position_tensor(2),
    )

    assert sampled[0, 0].item() == target_row.numel() - 1
    assert num_sampled[0].item() == 1


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="Empty-residual sampling is main-only")
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_empty_residual_samples_from_target_distribution():
    """When p == q empties the residual, fall back to a random draw from p, not the target argmax."""
    probs = torch.tensor([0.35, 0.30, 0.20, 0.10, 0.05], dtype=torch.float32)
    lengths = [2] * STAT_TRIALS
    total_logits = sum(lengths)
    rows = probs.log()
    target_logits = _repeat_rows(rows, total_logits).to(DEVICE)
    draft_logits = rows.view(1, 1, -1).expand(STAT_TRIALS, 1, -1).contiguous().to(DEVICE)
    sampled = torch.full((STAT_TRIALS, 2), -1, dtype=torch.int64, device=DEVICE)
    num_sampled = torch.zeros(STAT_TRIALS, dtype=torch.int32, device=DEVICE)
    zeros = torch.zeros(STAT_TRIALS, dtype=torch.float32, device=DEVICE)

    resample(
        sampled,
        num_sampled,
        target_logits,
        zeros,
        draft_logits,
        zeros,
        _cu_num_logits(lengths),
        _expanded_mapping(lengths),
        torch.zeros(total_logits, dtype=torch.int32, device=DEVICE),
        torch.ones(STAT_TRIALS, dtype=torch.float32, device=DEVICE),
        torch.arange(STAT_TRIALS, dtype=torch.int64, device=DEVICE) + 5051,
        _position_tensor(total_logits),
        has_draft_logits=True,
    )
    torch.npu.synchronize()

    tokens = sampled[:, 0]
    assert not bool((tokens == 0).all())
    _assert_distribution(tokens, probs)


# ---------------------------------------------------------------------------
# End-to-end through the patched rejection_sample entry point
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("has_draft_logits", [False, True])
@pytest.mark.parametrize("rejection_step", [0, 1])
@pytest.mark.parametrize("use_block_verification", [False, True])
@torch.inference_mode()
def test_rejection_sample_residual_is_independent_of_acceptance_draw(
    has_draft_logits, rejection_step, use_block_verification
):
    """Reusing the acceptance draw would select only token 2 after rejection."""
    num_spec_steps = rejection_step + 1
    num_logits_per_req = num_spec_steps + 1
    lengths = [num_logits_per_req] * STAT_TRIALS
    target_probs = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32, device=DEVICE)
    draft_probs = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=DEVICE)
    target_rows = draft_probs.log().repeat(num_logits_per_req, 1)
    target_rows[rejection_step] = target_probs.log()
    target_logits = target_rows.repeat(STAT_TRIALS, 1)
    draft_logits = draft_probs.log().repeat(STAT_TRIALS, num_spec_steps, 1) if has_draft_logits else None
    total_logits = sum(lengths)

    sampled, num_sampled = rejection_sample(
        target_logits,
        draft_logits,
        torch.zeros(total_logits, dtype=torch.int32, device=DEVICE),
        _cu_num_logits(lengths),
        _position_tensor(total_logits),
        torch.arange(STAT_TRIALS, dtype=torch.int32, device=DEVICE),
        _expanded_mapping(lengths),
        torch.arange(num_logits_per_req, dtype=torch.int32, device=DEVICE).repeat(STAT_TRIALS),
        torch.ones(STAT_TRIALS, dtype=torch.float32, device=DEVICE),
        torch.arange(STAT_TRIALS, dtype=torch.int64, device=DEVICE) + 4001,
        num_spec_steps,
        use_block_verification=use_block_verification,
        use_entropy_verify=False,
    )
    torch.npu.synchronize()

    rejected = num_sampled == rejection_step + 1
    assert bool(((num_sampled == num_logits_per_req) | rejected).all())
    torch.testing.assert_close(rejected.float().mean(), torch.tensor(0.5, device=DEVICE), rtol=0.0, atol=STAT_ATOL)
    if rejection_step:
        assert bool((sampled[:, :rejection_step] == 0).all())
    _assert_distribution(sampled[:, rejection_step], target_probs.cpu())
    # The recovered token has equal residual mass on tokens 1 and 2,
    # even though rejection conditions the acceptance draw to be above 0.5.
    _assert_distribution(sampled[rejected, rejection_step] - 1, torch.tensor([0.5, 0.5]))
