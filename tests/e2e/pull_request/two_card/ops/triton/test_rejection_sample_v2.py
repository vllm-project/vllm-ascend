# Adapt from https://github.com/vllm-project/vllm/blob/main/tests/v1/spec_decode/test_rejection_sampler_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode import draft_logits as draft_logits_module
from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rejection_sampler_module
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    unconditional_to_conditional_rates,
)

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample

VOCAB_SIZE = 4096

pytest.importorskip("triton")
if not (hasattr(torch, "npu") and torch.npu.is_available()):
    pytest.skip("NPU required for MRV2 rejection sampler tests", allow_module_level=True)


def _build_rejection_sample_inputs(
    target_logits_1d: torch.Tensor,
    draft_logits_1d: torch.Tensor,
    num_speculative_steps: int,
    temperature: float,
    num_trials: int,
) -> dict:
    """Build rejection_sample kwargs from a fixed target and draft distribution.

    target_logits_1d must already have temperature applied (the sampler applies
    sampling params before verification), whereas draft_logits_1d must not:
    rejection_sample divides the draft logits by the temperature on load.
    """
    device = target_logits_1d.device
    vocab_size = target_logits_1d.shape[0]
    K = num_speculative_steps
    num_logits = num_trials * (K + 1)

    target_logits = target_logits_1d.unsqueeze(0).expand(num_logits, -1).contiguous()
    draft_logits = draft_logits_1d.view(1, 1, vocab_size).expand(num_trials, K, -1).contiguous()

    scaled_draft_logits_1d = draft_logits_1d.float()
    if temperature > 0:
        scaled_draft_logits_1d = scaled_draft_logits_1d / temperature
    draft_probs = torch.softmax(scaled_draft_logits_1d, dim=0)
    # Sample on CPU: torch.multinomial is not reliably available on NPU.
    draft_tokens = torch.multinomial(draft_probs.cpu().expand(num_trials, -1), K, replacement=True).to(device)
    draft_sampled_2d = torch.zeros(num_trials, K + 1, dtype=torch.int64, device=device)
    draft_sampled_2d[:, 1:] = draft_tokens
    draft_sampled = draft_sampled_2d.reshape(-1)

    cu_num_logits = torch.arange(num_trials + 1, dtype=torch.int32, device=device) * (K + 1)
    pos = torch.arange(num_logits, dtype=torch.int32, device=device)
    idx_mapping = torch.arange(num_trials, dtype=torch.int32, device=device)
    expanded_idx_mapping = torch.arange(num_trials, dtype=torch.int32, device=device).repeat_interleave(K + 1)
    expanded_local_pos = torch.arange(K + 1, dtype=torch.int32, device=device).repeat(num_trials)
    temp_tensor = torch.full((num_trials,), temperature, dtype=torch.float32, device=device)
    seed = torch.arange(num_trials, dtype=torch.int64, device=device)

    return dict(
        target_logits=target_logits,
        draft_logits_cache=draft_logits,
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx_mapping,
        expanded_local_pos=expanded_local_pos,
        temperature=temp_tensor,
        seed=seed,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "num_speculative_steps,temperature,unconditional_rates",
    [
        (3, 1.0, [0.9, 0.5, 0.2]),
        (3, 0.0, [0.9, 0.5, 0.2]),
        (3, 1.0, [1.0, 1.0, 1.0]),
        (3, 0.0, [1.0, 1.0, 1.0]),
        (3, 1.0, [0.0, 0.0, 0.0]),
        (3, 0.0, [0.0, 0.0, 0.0]),
        (1, 1.0, [0.7]),
        (1, 0.0, [0.7]),
    ],
)
@torch.inference_mode()
def test_synthetic_rejection_sample(
    num_speculative_steps: int,
    temperature: float,
    unconditional_rates: list[float],
):
    """
    Verify that synthetic rejection sampling produces the expected
    per-position acceptance rates. The unconditional rate at position i
    is P(all draft steps 0..i accepted) = product(conditional_rates[0:i+1]).
    This is approximately mean(num accepted >= i + 1) over many trials.
    """
    torch.manual_seed(42)
    device = "npu"
    # NPU: triton-ascend caps the flattened grid at 65535. The block-stats
    # kernel launches one program per logit row, and the resample kernel
    # launches num_reqs * cdiv(vocab, 1024) programs, so a single call cannot
    # hold upstream's 10 * VOCAB_SIZE trials. Split the trials into chunks
    # below every grid bound and aggregate the acceptance statistics —
    # rejection_sample is a pure function, so this is equivalent to one
    # large call (upstream uses 10 * VOCAB_SIZE trials in one shot).
    num_trials = 10 * VOCAB_SIZE
    TRIALS_PER_CALL = 16000
    deviation_tol = 1e-2

    target_logits_1d = torch.randn(VOCAB_SIZE, device=device, dtype=torch.float32)
    draft_logits_1d = torch.randn(VOCAB_SIZE, device=device, dtype=torch.float32)

    if temperature > 0:
        target_logits_1d /= temperature

    conditional_rates = unconditional_to_conditional_rates(unconditional_rates)
    synthetic_conditional_rates = torch.tensor(conditional_rates, dtype=torch.float32, device=device)

    num_accepted_chunks = []
    for start in range(0, num_trials, TRIALS_PER_CALL):
        chunk_trials = min(TRIALS_PER_CALL, num_trials - start)
        inputs = _build_rejection_sample_inputs(
            target_logits_1d,
            draft_logits_1d,
            num_speculative_steps,
            temperature=temperature,
            num_trials=chunk_trials,
        )
        # Synthetic acceptance is driven by u = f(seed, pos) only, so chunks
        # that restart the seed/pos sequences would replay identical draws.
        # Offset both so every chunk consumes a fresh noise stream.
        inputs["seed"] = inputs["seed"] + start
        inputs["pos"] = inputs["pos"] + start * (num_speculative_steps + 1)

        _, num_sampled = rejection_sample(
            **inputs,
            num_speculative_steps=num_speculative_steps,
            synthetic_conditional_rates=synthetic_conditional_rates,
            use_entropy_verify=False,
        )
        # num_sampled includes the resampled/bonus token.
        num_accepted_chunks.append(num_sampled - 1)
        gc.collect()
        torch.npu.empty_cache()

    num_accepted = torch.cat(num_accepted_chunks)
    for i, expected_rate in enumerate(unconditional_rates):
        observed_rate = (num_accepted >= i + 1).float().mean().item()
        assert abs(observed_rate - expected_rate) < deviation_tol, (
            f"Step {i}: observed rate {observed_rate:.4f} deviates from "
            f"expected rate {expected_rate:.4f} by more than {deviation_tol}."
        )

    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("has_draft_logits", [True, False])
@pytest.mark.parametrize("use_block_verification", [False, True])
@torch.inference_mode()
def test_draft_vocab_narrower_than_target_vocab(has_draft_logits: bool, use_block_verification: bool):
    """A draft vocab narrower than the target's must not read out of bounds.

    Some draft/target pairs (e.g. MiMo v2.5 Pro + DFlash) pad the target's
    vocab beyond the draft's. The kernels derive vocab_size from
    target_logits, so without clamping to the draft's width every draft
    read runs past the draft logits' last dimension. Padding the target
    with -inf keeps the padding columns unsampleable, which makes the
    padded run bitwise-comparable to a baseline over the truncated target.
    """
    torch.manual_seed(11)
    device = "npu"
    num_speculative_steps = 3
    num_trials = 512
    draft_vocab_size = 1024
    target_vocab_size = draft_vocab_size + 4

    target_logits_1d = torch.randn(draft_vocab_size, device=device, dtype=torch.float32)
    draft_logits_1d = torch.randn(draft_vocab_size, device=device, dtype=torch.float32)

    inputs = _build_rejection_sample_inputs(
        target_logits_1d,
        draft_logits_1d,
        num_speculative_steps,
        temperature=1.0,
        num_trials=num_trials,
    )
    # The padded run keeps every seed/pos/noise input identical to the
    # baseline, and the kernels only read their inputs, so the outputs must
    # match bitwise on the slots the kernels write.
    padded_inputs = dict(inputs)
    padded_target = torch.full(
        (inputs["target_logits"].shape[0], target_vocab_size),
        float("-inf"),
        device=device,
        dtype=torch.float32,
    )
    padded_target[:, :draft_vocab_size] = inputs["target_logits"]
    padded_inputs["target_logits"] = padded_target
    if not has_draft_logits:
        inputs["draft_logits_cache"] = None
        padded_inputs["draft_logits_cache"] = None

    sampled, num_sampled = rejection_sample(
        **padded_inputs,
        num_speculative_steps=num_speculative_steps,
        use_block_verification=use_block_verification,
        use_entropy_verify=False,
    )
    baseline_sampled, baseline_num_sampled = rejection_sample(
        **inputs,
        num_speculative_steps=num_speculative_steps,
        use_block_verification=use_block_verification,
        use_entropy_verify=False,
    )

    assert torch.equal(num_sampled, baseline_num_sampled)
    # Slots after the first rejection are never written; compare the rest.
    steps = torch.arange(num_speculative_steps + 1, device=device)
    valid = steps.unsqueeze(0) < num_sampled.unsqueeze(1)
    assert torch.equal(sampled[valid], baseline_sampled[valid]), "Padded target vocab changed the sampling result."
    assert (sampled[valid] < draft_vocab_size).all(), "Sampled a target padding column."

    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("has_draft_logits", [True, False])
@torch.inference_mode()
def test_placeholder_draft_tokens_are_rejected(has_draft_logits: bool):
    """A -1 placeholder draft token must be rejected, never accepted and
    never used as a pointer index, even though a valid draft follows it.

    The draft matches the target exactly, so every real draft token passes
    the probability ratio test with probability ~1. Any acceptance at or
    after the placeholder therefore means the guard is missing; before the
    fix the placeholder also indexed target_logits out of bounds.
    """
    torch.manual_seed(0)
    device = "npu"
    num_speculative_steps = 3
    num_trials = 512

    if has_draft_logits:
        target_logits_1d = torch.randn(VOCAB_SIZE, device=device, dtype=torch.float32)
    else:
        # One-hot drafts have q(x) = 1 at the drafted token, so acceptance
        # needs p(x) ~ 1: make the target nearly deterministic at one token.
        target_logits_1d = torch.full((VOCAB_SIZE,), -20.0, device=device, dtype=torch.float32)
        target_logits_1d[7] = 20.0
    draft_logits_1d = target_logits_1d

    inputs = _build_rejection_sample_inputs(
        target_logits_1d,
        draft_logits_1d,
        num_speculative_steps,
        temperature=1.0,
        num_trials=num_trials,
    )
    # Column 0 anchors the last verified token; columns 1..K hold the draft
    # proposals. Put the placeholder at draft step 1 (column 2).
    draft_rows = inputs["draft_sampled"].view(num_trials, num_speculative_steps + 1)
    draft_rows[:, 2] = -1
    if not has_draft_logits:
        inputs["draft_logits_cache"] = None
        # p(7) ~ 1, so draft step 0 (column 1) is accepted ~surely and the
        # rejection lands exactly on the placeholder.
        draft_rows[:, 1] = 7

    sampled, num_sampled = rejection_sample(
        **inputs, num_speculative_steps=num_speculative_steps, use_entropy_verify=False
    )

    # Only draft step 0 can be accepted, plus one resampled token.
    assert (num_sampled <= 2).all(), "Accepted a draft token past a placeholder."
    assert (num_sampled == 2).float().mean().item() > 0.9, (
        "The first draft was rarely accepted; the test is not exercising acceptance past the placeholder."
    )
    # The rejected slot is resampled from the target, never the placeholder.
    resampled = num_sampled >= 2
    assert (sampled[resampled, 1] >= 0).all()
    assert (sampled[resampled, 1] < VOCAB_SIZE).all()

    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("num_speculative_steps", [1, 3])
@pytest.mark.parametrize("temperature", [0.6, 1.0])
@pytest.mark.parametrize("has_draft_logits", [True, False])
@torch.inference_mode()
def test_block_verification_preserves_target_distribution(num_speculative_steps, temperature, has_draft_logits):
    """Check the complete verify/recover path, including independence of its draws."""
    torch.manual_seed(42)
    target = torch.tensor([0.2, 0.3, 0.5], device="npu")
    draft = torch.tensor([0.5, 0.3, 0.2], device="npu")
    inputs = _build_rejection_sample_inputs(
        target.log(), draft.log() * temperature, num_speculative_steps, temperature, num_trials=8192
    )
    if not has_draft_logits:
        inputs["draft_logits_cache"] = None
        # Deterministic one-hot proposals expose acceptance/recovery RNG
        # coupling: reusing u would produce [0.2, 0.175, 0.625] at position 0.
        inputs["draft_sampled"].zero_()
    sampled, num_sampled = rejection_sample(
        **inputs, num_speculative_steps=num_speculative_steps, use_block_verification=True, use_entropy_verify=False
    )
    sampled = sampled.cpu()
    num_sampled = num_sampled.cpu()
    assert ((num_sampled >= 1) & (num_sampled <= num_speculative_steps + 1)).all()
    for step in range(num_speculative_steps + 1):
        tokens = sampled[num_sampled > step, step]
        assert tokens.numel() > 0
        observed = torch.bincount(tokens, minlength=3).float() / tokens.numel()
        # Later one-hot positions have fewer observations.
        tolerance = 5.0 * (0.25 / tokens.numel()) ** 0.5
        torch.testing.assert_close(observed, target.cpu(), rtol=0, atol=tolerance)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "temperature,has_draft_logits,method,placeholder_step",
    [
        *product((0.0, 1.0), (True, False), ("standard", "synthetic", "block"), (0, 1)),
        (1.0, True, "block_entropy", 1),
    ],
)
@torch.inference_mode()
def test_placeholder_recovers_from_target(placeholder_step, method, has_draft_logits, temperature):
    """Every verification mode must recover a placeholder from the target."""
    torch.manual_seed(7)
    target = torch.tensor([0.1, 0.2, 0.3, 0.4], device="npu")
    inputs = _build_rejection_sample_inputs(target.log(), target.log(), 3, temperature, num_trials=4096)
    if temperature == 0.0 or not has_draft_logits:
        inputs["draft_sampled"].view(-1, 4)[:, 1:] = 3
    if not has_draft_logits:
        inputs["draft_logits_cache"] = None
        # Ensure every request reaches the placeholder, even with one-hot
        # proposals, while keeping its recovery distribution non-degenerate.
        prefix_logits = inputs["target_logits"].view(-1, 4, 4)[:, :placeholder_step, :]
        prefix_logits.fill_(-float("inf"))
        prefix_logits[:, :, 3] = 0
    inputs["draft_sampled"].view(-1, 4)[:, placeholder_step + 1] = -1
    sampled, num_sampled = rejection_sample(
        **inputs,
        num_speculative_steps=3,
        use_block_verification=method in ("block", "block_entropy"),
        synthetic_conditional_rates=torch.ones(3, device="npu") if method == "synthetic" else None,
        use_entropy_verify=method == "block_entropy",
    )
    assert (num_sampled == placeholder_step + 1).all()
    if temperature == 0.0:
        assert (sampled[:, placeholder_step] == 3).all()
    else:
        counts = torch.bincount(sampled[:, placeholder_step].cpu(), minlength=4).float()
        torch.testing.assert_close(counts / counts.sum(), target.cpu(), rtol=0, atol=0.03)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_block_verification_extends_accepted_prefix():
    """Block verification must do more than silently run standard verification."""
    torch.manual_seed(0)
    target = torch.tensor([0.4, 0.3, 0.3], device="npu")
    draft = torch.tensor([0.5, 0.2, 0.3], device="npu")
    inputs = _build_rejection_sample_inputs(target.log(), draft.log(), 3, 1.0, num_trials=8192)
    _, standard_counts = rejection_sample(**inputs, num_speculative_steps=3, use_entropy_verify=False)
    block_tokens, block_counts = rejection_sample(
        **inputs, num_speculative_steps=3, use_block_verification=True, use_entropy_verify=False
    )
    # Exact mean accepted lengths for these distributions are approximately
    # 2.439 (standard) and 2.509 (block); leave room for sampling noise.
    assert block_counts.float().mean().item() > standard_counts.float().mean().item() + 0.02

    # A unit threshold must preserve the block RNG stream and recovery tokens.
    tokens, counts = rejection_sample(
        **inputs,
        num_speculative_steps=3,
        use_block_verification=True,
        use_entropy_verify=True,
        posterior_threshold=1.0,
        posterior_alpha=0.0,
    )
    torch.testing.assert_close(counts, block_counts)
    valid = torch.arange(4, device="npu")[None, :] < counts[:, None]
    torch.testing.assert_close(tokens[valid], block_tokens[valid])

    _, relaxed_counts = rejection_sample(
        **inputs, num_speculative_steps=3, use_block_verification=True, use_entropy_verify=True
    )
    assert (relaxed_counts >= block_counts).all()
    assert (relaxed_counts > block_counts).any()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("has_draft_logits", [True, False])
@torch.inference_mode()
def test_block_verification_ragged_requests_and_mapping(has_draft_logits):
    """Cover bonus-only/short requests, mixed temperatures and multiple vocab blocks."""
    lengths = [4, 1, 3, 2]
    mapping = [3, 0, 2, 1]
    vocab_size = 8193
    expected_ids = torch.tensor([8192, 1024, 3, 0], device="npu")
    state_logits = torch.full((4, vocab_size), -float("inf"), device="npu")
    state_logits[torch.tensor(mapping, device="npu"), expected_ids] = 0
    expanded_mapping = torch.repeat_interleave(torch.tensor(mapping, dtype=torch.int32), torch.tensor(lengths)).to(
        "npu"
    )
    cu = torch.tensor([0, 4, 5, 8, 10], dtype=torch.int32, device="npu")
    draft_sampled = torch.repeat_interleave(expected_ids, torch.tensor(lengths, device="npu"))
    inputs = dict(
        target_logits=state_logits[expanded_mapping.long()],
        draft_logits_cache=state_logits[:, None, :].expand(-1, 3, -1).contiguous() if has_draft_logits else None,
        draft_sampled=draft_sampled,
        cu_num_logits=cu,
        pos=torch.arange(sum(lengths), dtype=torch.int32, device="npu"),
        idx_mapping=torch.tensor(mapping, dtype=torch.int32, device="npu"),
        expanded_idx_mapping=expanded_mapping,
        expanded_local_pos=torch.cat([torch.arange(n, dtype=torch.int32) for n in lengths]).to("npu"),
        temperature=torch.tensor([1.0, 0.6, 0.0, 1.0], device="npu"),
        seed=torch.arange(4, dtype=torch.int64, device="npu"),
    )
    sampled, num_sampled = rejection_sample(
        **inputs, num_speculative_steps=3, use_block_verification=True, use_entropy_verify=False
    )
    assert num_sampled.cpu().tolist() == lengths
    for row, length in enumerate(lengths):
        assert (sampled[row, :length] == expected_ids[row]).all()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("has_draft_logits", [True, False])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
@torch.inference_mode()
def test_block_verification_single_bonus_only_request(has_draft_logits, temperature):
    """A one-logit batch must recover its bonus without a zero-sized residual grid."""
    logits = torch.tensor([-float("inf"), 0.0, -float("inf")], device="npu")
    inputs = _build_rejection_sample_inputs(logits, logits, 3, temperature, num_trials=1)
    # Keep the persistent draft cache, but verify a request with no proposals.
    for name in ("target_logits", "draft_sampled", "pos", "expanded_idx_mapping", "expanded_local_pos"):
        inputs[name] = inputs[name][:1]
    inputs["cu_num_logits"] = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    if not has_draft_logits:
        inputs["draft_logits_cache"] = None

    sampled, num_sampled = rejection_sample(
        **inputs, num_speculative_steps=3, use_block_verification=True, use_entropy_verify=False
    )

    assert num_sampled.cpu().tolist() == [1]
    assert sampled[:, 0].cpu().tolist() == [1]


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("has_draft_logits", [True, False])
@torch.inference_mode()
def test_block_verification_keeps_greedy_results(has_draft_logits):
    torch.manual_seed(9)
    logits = torch.tensor([-2.0, 0.0, 2.0], device="npu")
    inputs = _build_rejection_sample_inputs(logits, logits, 3, 0.0, num_trials=16)
    if not has_draft_logits:
        inputs["draft_logits_cache"] = None
    # Include all accepted, first rejected, and placeholder paths.
    drafts = inputs["draft_sampled"].view(-1, 4)
    drafts[:, 1:] = 2
    drafts[::3, 1] = 0
    drafts[1::3, 2] = -1
    expected, expected_counts = rejection_sample(**inputs, num_speculative_steps=3, use_entropy_verify=False)
    sampled, counts = rejection_sample(
        **inputs, num_speculative_steps=3, use_block_verification=True, use_entropy_verify=False
    )
    torch.testing.assert_close(counts, expected_counts)
    valid = torch.arange(4, device="npu")[None, :] < counts[:, None]
    torch.testing.assert_close(sampled[valid], expected[valid])


@pytest.mark.parametrize("use_block_verification", [False, True])
@torch.inference_mode()
def test_independent_draft_temperature(use_block_verification):
    torch.manual_seed(23)
    target = torch.randn(1024, device="npu")
    draft = torch.randn_like(target)
    inputs = _build_rejection_sample_inputs(target, draft, num_speculative_steps=3, temperature=1.0, num_trials=256)
    options = dict(num_speculative_steps=3, use_block_verification=use_block_verification, use_entropy_verify=False)
    expected, expected_counts = rejection_sample(**inputs, **options)
    # Doubling both logits and draft temperature preserves the proposal distribution.
    inputs["draft_logits_cache"] = inputs["draft_logits_cache"] * 2
    sampled, counts = rejection_sample(**inputs, draft_temperature=inputs["temperature"] * 2, **options)
    assert torch.equal(counts, expected_counts)
    valid = torch.arange(4, device="npu").unsqueeze(0) < counts.unsqueeze(1)
    assert torch.equal(sampled[valid], expected[valid])


def _accepted_prefix(target_probs, draft_probs, draft_tokens, uniforms, *, thresholds=None):
    """Return accepted draft count, excluding the recovery/bonus token.

    Inputs contain only draft rows. A missing draft distribution is one-hot.
    Placeholder and zero-probability proposals stop the scan.
    """
    target_probs = np.asarray(target_probs, dtype=np.float32)
    draft_probs = None if draft_probs is None else np.asarray(draft_probs, dtype=np.float32)
    uniforms = np.asarray(uniforms, dtype=np.float32)
    thresholds = np.ones(len(draft_tokens), dtype=np.float32) if thresholds is None else thresholds
    for step, token in enumerate(draft_tokens):
        if token < 0:
            return step
        q = np.float32(1) if draft_probs is None else draft_probs[step, token]
        if q <= 0 or target_probs[step, token] / q < np.float32(thresholds[step] * uniforms[step]):
            return step
    return len(draft_tokens)


def _entropy_thresholds(probs, posterior_threshold=0.95, posterior_alpha=0.4):
    probs = np.asarray(probs, dtype=np.float32)
    entropy = -np.sum(probs * np.log(probs + np.float32(1e-10)), axis=-1, dtype=np.float32)
    return np.minimum(np.exp(-entropy * np.float32(posterior_alpha)), np.float32(posterior_threshold))


@triton.jit
def _export_verification_uniforms(out, seeds, pos, mapping, NUM_ROWS: tl.constexpr):
    # Export exactly the MRV2 random stream to an independent acceptance oracle.
    row = tl.program_id(0)
    req = tl.load(mapping + row).to(tl.int64)
    seed = tl.load(seeds + req)
    position = tl.load(pos + row).to(tl.int32)
    value = tl.max(tl.rand(tl.randint(seed, position), tl.arange(0, 1)).to(tl.float32), 0)
    tl.store(out + row, tl.maximum(value, 4.6566127342e-10))


@pytest.mark.parametrize("has_draft_logits", [False, True])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
@torch.inference_mode()
def test_entropy_verify_ragged_requests(has_draft_logits, temperature):
    logits = torch.tensor([-float("inf"), 0.0, -float("inf")], device="npu")
    inputs = _build_rejection_sample_inputs(logits, logits, 3, temperature, 3)
    if not has_draft_logits:
        inputs["draft_logits_cache"] = None
    else:
        # The last request proposes token 1 although its draft probability is zero.
        inputs["draft_logits_cache"][1, :, :] = torch.tensor([0.0, -float("inf"), -float("inf")], device="npu")
    # Requests: 3 drafts with an interior placeholder, bonus only, 1 draft.
    lengths = [4, 1, 2]
    inputs["cu_num_logits"] = torch.tensor([0, 4, 5, 7], dtype=torch.int32, device="npu")
    inputs["idx_mapping"] = torch.tensor([2, 0, 1], dtype=torch.int32, device="npu")
    inputs["expanded_idx_mapping"] = torch.tensor([2, 2, 2, 2, 0, 1, 1], dtype=torch.int32, device="npu")
    inputs["expanded_local_pos"] = torch.tensor([0, 1, 2, 3, 0, 0, 1], dtype=torch.int32, device="npu")
    inputs["target_logits"] = inputs["target_logits"][: sum(lengths)]
    inputs["pos"] = inputs["pos"][: sum(lengths)]
    inputs["draft_sampled"] = torch.tensor([0, 1, -1, 1, 0, 0, 1], dtype=torch.int64, device="npu")
    sampled, counts = rejection_sample(
        **inputs,
        num_speculative_steps=3,
        use_entropy_verify=True,
    )
    assert counts.cpu().tolist() == [2, 1, 1 if has_draft_logits and temperature > 0 else 2]
    valid = torch.arange(4, device="npu")[None, :] < counts[:, None]
    assert (sampled[valid] == 1).all()


@pytest.mark.parametrize("has_draft_logits", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_entropy_parameters_and_per_position_thresholds(has_draft_logits, dtype):
    num_trials, steps = 256, 3
    temperature = 0.7
    # Alternating entropy makes reusing the first threshold distinguishable.
    p = torch.tensor([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]], device="npu")
    q = torch.tensor([[0.8, 0.2]] * steps, device="npu")
    inputs = _build_rejection_sample_inputs(p[0].log(), q[0].log() * temperature, steps, temperature, num_trials)
    inputs["target_logits"] = torch.cat([p, p[-1:]]).log().to(dtype).repeat(num_trials, 1)
    inputs["draft_logits_cache"] = (
        (q.log() * temperature).to(dtype)[None].repeat(num_trials, 1, 1) if has_draft_logits else None
    )
    inputs["draft_sampled"].zero_()
    uniforms = torch.empty_like(inputs["pos"], dtype=torch.float32)
    _export_verification_uniforms[(uniforms.numel(),)](
        uniforms, inputs["seed"], inputs["pos"], inputs["expanded_idx_mapping"], NUM_ROWS=uniforms.numel()
    )
    u = uniforms.cpu().numpy().reshape(num_trials, steps + 1)[:, :steps]
    target_probs = inputs["target_logits"][:steps].float().softmax(-1).cpu().numpy()
    draft_probs = (
        (inputs["draft_logits_cache"][0].float() / temperature).softmax(-1).cpu().numpy() if has_draft_logits else None
    )

    def reference(thresholds):
        return np.array(
            [_accepted_prefix(target_probs, draft_probs, [0] * steps, draws, thresholds=thresholds) + 1 for draws in u]
        )

    expected_counts = []
    for threshold, alpha in ((1.0, 0.0), (0.6, 0.0), (0.95, 0.4), (0.95, 1.2)):
        thresholds = _entropy_thresholds(target_probs, threshold, alpha)
        expected = reference(thresholds)
        sampled, counts = rejection_sample(
            **inputs,
            num_speculative_steps=steps,
            use_entropy_verify=True,
            posterior_threshold=threshold,
            posterior_alpha=alpha,
        )
        np.testing.assert_array_equal(counts.cpu().numpy(), expected)
        accepted = torch.arange(steps + 1, device="npu")[None, :] < counts[:, None] - 1
        assert (sampled[accepted] == 0).all()
        expected_counts.append(expected)
        if alpha == 0.4:
            # Check that this corpus detects reusing the first threshold.
            assert np.any(expected != reference(np.full_like(thresholds, thresholds[0])))
    # Ignoring either parameter must fail, rather than silently pass a no-op test.
    assert np.any(expected_counts[0] != expected_counts[1])
    assert np.any(expected_counts[2] != expected_counts[3])


@pytest.mark.parametrize("has_draft_logits", [False, True])
@torch.inference_mode()
def test_entropy_verify_reduces_all_vocab_blocks(has_draft_logits):
    # Three vocabulary blocks require both a cross-block sum and padding masks.
    vocab_size, num_trials = 16385, 128
    target = torch.full((vocab_size,), -float("inf"), device="npu")
    draft = target.clone()
    token_ids = torch.tensor([0, 8192, 16384], device="npu")
    target[token_ids] = torch.tensor([0.2, 0.3, 0.5], device="npu").log()
    draft[token_ids] = torch.tensor([0.8, 0.1, 0.1], device="npu").log()
    inputs = _build_rejection_sample_inputs(target, draft, 1, 1.0, num_trials)
    if not has_draft_logits:
        inputs["draft_logits_cache"] = None
    inputs["draft_sampled"].zero_()
    uniforms = torch.empty_like(inputs["pos"], dtype=torch.float32)
    _export_verification_uniforms[(uniforms.numel(),)](
        uniforms, inputs["seed"], inputs["pos"], inputs["expanded_idx_mapping"], NUM_ROWS=uniforms.numel()
    )
    sampled, counts = rejection_sample(
        **inputs, num_speculative_steps=1, use_entropy_verify=True, posterior_threshold=1.0, posterior_alpha=1.0
    )
    # Only these three entries have mass; use an independent sparse reference.
    p = target.softmax(-1)[token_ids].cpu().numpy()[None, :]
    q = draft.softmax(-1)[token_ids].cpu().numpy()[None, :] if has_draft_logits else None
    draws = uniforms.cpu().numpy().reshape(num_trials, 2)[:, :1]

    def reference(thresholds):
        return np.array([_accepted_prefix(p, q, [0], u, thresholds=thresholds) + 1 for u in draws])

    expected = reference(_entropy_thresholds(p, 1.0, 1.0))
    np.testing.assert_array_equal(counts.cpu().numpy(), expected)
    assert (sampled[counts == 2, 0] == 0).all()
    # Ensure these draws would expose a reduction that uses only the first block.
    assert np.any(expected != reference(_entropy_thresholds(p[:, :1], 1.0, 1.0)))


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_rejection_sample_zero_residual_and_trailing_zero_mass_block():
    """Zero-residual sharp distributions and FP32 rounding must recover valid tokens."""
    device = "npu"
    vocab_size = 129280
    target_logits = torch.full((4, vocab_size), float("-inf"), dtype=torch.float32, device=device)
    draft_logits = torch.full((2, 1, vocab_size), float("-inf"), dtype=torch.float32, device=device)

    # Request 0: sharp post-top_p target + unmasked draft (gap=14.0) rounds
    # fp32 draft_lse to 20.0 so residual mass underflows to 0.0 everywhere.
    target_logits[0, 54321] = 20.0
    target_logits[1, 54321] = 20.0
    draft_logits[0, 0].fill_(-15.0)
    draft_logits[0, 0, 54321] = 20.0
    draft_logits[0, 0, 77777] = 6.0

    # Request 1: positive FP32 residual mass in block 124 with
    # trailing all-(-inf) blocks 125..126; unmocked Philox u = 1 - 2^-24 rounds
    # u * total_mass == total_mass so block_prefix > global_threshold is empty.
    target_logits[2, 7] = 0.0
    tail_token = 124 * 1024 + 42
    if get_ascend_device_type() == AscendDeviceType.A5:
        # exp(-95) can vanish on A5. These two normal FP32 probabilities
        # differ by 2**-126, so the same draw still rounds back to the full mass.
        target_logits[2, tail_token] = -81.50222
        draft_logits[1, 0, tail_token] = -81.50515
    else:
        target_logits[2, tail_token] = -95.0
    target_logits[3, 7] = 0.0
    draft_logits[1, 0, 7] = 0.0
    draft_logits[1, 0, 19] = -18.0

    sampled, num_sampled = rejection_sample(
        target_logits=target_logits,
        draft_logits_cache=draft_logits,
        draft_sampled=torch.tensor([-1, 77777, -1, 19], dtype=torch.int64, device=device),
        cu_num_logits=torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
        pos=torch.tensor([10, 11, 8, 9], dtype=torch.int32, device=device),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32, device=device),
        expanded_idx_mapping=torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device),
        expanded_local_pos=torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device),
        temperature=torch.ones(2, dtype=torch.float32, device=device),
        seed=torch.tensor([12345, 1171671], dtype=torch.int64, device=device),
        num_speculative_steps=1,
        use_entropy_verify=False,
    )
    assert num_sampled.cpu().tolist() == [1, 1]
    assert sampled[:, 0].cpu().tolist() == [54321, 124 * 1024 + 42]

    if not vllm_version_is("0.36.0"):
        # Force rejection with p == q and equal support in separate vocabulary blocks.
        logits = torch.full((2048,), float("-inf"), device=device)
        logits[7] = logits[1031] = 0.0
        inputs = _build_rejection_sample_inputs(
            logits, logits, num_speculative_steps=1, temperature=1.0, num_trials=256
        )
        sampled, num_sampled = rejection_sample(
            **inputs,
            num_speculative_steps=1,
            synthetic_conditional_rates=torch.zeros(1, device=device),
            use_entropy_verify=False,
        )
        assert (num_sampled == 1).all()
        tokens = sampled[:, 0].cpu()
        assert ((tokens == 7) | (tokens == 1031)).all()
        assert 0.35 < (tokens == 7).float().mean().item() < 0.65


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="NaN draft-logit fallback is main-only")
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("use_block_verification", [False, True])
@pytest.mark.parametrize("nan_mode", ["all", "all_neg_inf", "tail_tile", "from_step1"])
@torch.inference_mode()
def test_nan_draft_logits_rejected_and_resampled_from_target(use_block_verification, nan_mode):
    """Unscorable draft logits are rejected and recovered from the target support."""
    torch.manual_seed(0)
    device = "npu"
    num_steps = 5
    num_trials = 64
    # Exceed VOCAB_BLOCK_SIZE (8192) so the tail tile has valid tokens and padding.
    vocab_size = 10000
    tok_tile0, tok_tile1 = 7, 9000

    # Non-degenerate target across both tiles with a large shift to catch scale mismatches.
    target_logits_1d = torch.full((vocab_size,), -30.0, device=device)
    target_logits_1d[tok_tile0] = 50.0
    target_logits_1d[tok_tile1] = 50.0
    valid_draft_logits_1d = torch.full((vocab_size,), -30.0, device=device)
    valid_draft_logits_1d[tok_tile0] = 0.0
    valid_draft_logits_1d[tok_tile1] = 0.0

    inputs = _build_rejection_sample_inputs(
        target_logits_1d=target_logits_1d,
        draft_logits_1d=valid_draft_logits_1d,
        num_speculative_steps=num_steps,
        temperature=0.6,
        num_trials=num_trials,
    )
    draft_tokens = inputs["draft_sampled"].view(num_trials, num_steps + 1)
    if nan_mode == "all":
        inputs["draft_logits_cache"].fill_(float("nan"))
        draft_tokens[:, 1:] = 0
    elif nan_mode == "all_neg_inf":
        inputs["draft_logits_cache"].fill_(float("-inf"))
        draft_tokens[:, 1:] = 0
    elif nan_mode == "tail_tile":
        inputs["draft_logits_cache"][:, :, 8192:].fill_(float("nan"))
        draft_tokens[:, 1:] = tok_tile0
    else:
        inputs["draft_logits_cache"][:, 0, :].fill_(float("-inf"))
        inputs["draft_logits_cache"][:, 0, tok_tile0] = 0.0
        inputs["draft_logits_cache"][:, 1:, 8192:].fill_(float("nan"))
        draft_tokens[:, 1] = tok_tile0
        draft_tokens[:, 2:] = 0

    sampled, num_sampled = rejection_sample(
        **inputs,
        num_speculative_steps=num_steps,
        use_block_verification=use_block_verification,
        use_entropy_verify=False,
    )
    if nan_mode == "from_step1":
        assert ((num_sampled == 1) | (num_sampled == 2)).all()
        accepted = num_sampled == 2
        rejected = num_sampled == 1
        assert accepted.any() and rejected.any()
        assert (sampled[accepted, 0] == tok_tile0).all()
        assert set(sampled[accepted, 1].tolist()) == {tok_tile0, tok_tile1}
        assert (sampled[rejected, 0] == tok_tile1).all()
    else:
        assert num_sampled.tolist() == [1] * num_trials
        assert set(sampled[:, 0].tolist()) == {tok_tile0, tok_tile1}


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("use_block_verification", [False, True])
@torch.inference_mode()
def test_sharded_overwritten_stale_row_matches_target_only_bitwise(monkeypatch, use_block_verification):
    """Overwritten cache rows with row_mapping >= 0 must recover from target without reading new owner's q."""
    torch.manual_seed(601)
    device = "npu"
    vocab_size, num_steps = 128, 2
    max_num_reqs = 4

    monkeypatch.setattr(
        draft_logits_module,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=0),
    )
    cache = draft_logits_module.DraftLogitsCache(
        max_num_reqs,
        num_steps,
        vocab_size,
        dtype=torch.float32,
        fill=0.0,
        device=device,
        sharded=True,
    )
    # Step 1: req 0 owns compact row 0.
    cache.assign(torch.tensor([0, 1], dtype=torch.int32, device=device), np.array([0, 1], dtype=np.int32))
    # Step 2: req 0 is skipped while req 2 overwrites compact row 0.
    # req 0 keeps row_mapping[0] == 0 >= 0, while inverse_row_mapping[0] == 2 != 0!
    cache.assign(torch.tensor([2, 3], dtype=torch.int32, device=device), np.array([2, 3], dtype=np.int32))
    assert int(cache.row_mapping[0].item()) == 0
    assert int(cache.inverse_row_mapping[0].item()) == 2

    # Populate row 0 with req 2's sharp logits (completely different from req 0).
    cache.values[0].fill_(-20.0)
    cache.values[0, :, 11] = 20.0

    # Verify req 0 (stale, row_mapping >= 0) and req 2 (live owner of row 0).
    target_logits = torch.randn(2 * (num_steps + 1), vocab_size, dtype=torch.float32, device=device)
    draft_sampled = torch.tensor([5, 11, 11, 7, 11, 11], dtype=torch.int64, device=device)
    original_drafts = draft_sampled.clone()
    cu_num_logits = torch.tensor([0, 3, 6], dtype=torch.int32, device=device)
    pos = torch.arange(6, dtype=torch.int32, device=device) * 3 + 1
    idx_mapping = torch.tensor([0, 2], dtype=torch.int32, device=device)
    expanded_idx = torch.tensor([0, 0, 0, 2, 2, 2], dtype=torch.int32, device=device)
    expanded_local_pos = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32, device=device)
    temperature = torch.full((max_num_reqs,), 0.8, dtype=torch.float32, device=device)
    seed = torch.tensor([101, 202, 303, 404], dtype=torch.int64, device=device)

    sampled, num_sampled = rejection_sample(
        target_logits=target_logits,
        draft_logits_cache=cache,
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_local_pos,
        temperature=temperature,
        seed=seed,
        num_speculative_steps=num_steps,
        use_block_verification=use_block_verification,
        use_entropy_verify=False,
    )
    # Caller's draft_sampled must stay untouched.
    assert torch.equal(draft_sampled, original_drafts)
    assert num_sampled[0].item() == 1

    # Pure target-only reference for stale req 0 (draft_sampled masked to -1,
    # draft_logits_cache=None -> no RESAMPLE_NOISE_SALT added).
    ref_sampled, ref_counts = rejection_sample(
        target_logits=target_logits[:3],
        draft_logits_cache=None,
        draft_sampled=torch.tensor([5, -1, -1], dtype=torch.int64, device=device),
        cu_num_logits=torch.tensor([0, 3], dtype=torch.int32, device=device),
        pos=pos[:3],
        idx_mapping=torch.tensor([0], dtype=torch.int32, device=device),
        expanded_idx_mapping=torch.tensor([0, 0, 0], dtype=torch.int32, device=device),
        expanded_local_pos=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        temperature=temperature,
        seed=seed,
        num_speculative_steps=num_steps,
        use_block_verification=use_block_verification,
        use_entropy_verify=False,
    )
    assert ref_counts[0].item() == 1
    assert sampled[0, 0].item() == ref_sampled[0, 0].item()

    # Live new owner req 2 (batch index 1, owns compact row 0) must match a
    # replicated cache holding req 2's logits at slot 2 bitwise.
    replicated = torch.zeros((max_num_reqs, num_steps, vocab_size), dtype=torch.float32, device=device)
    replicated[2] = cache.values[0]
    live_sampled, live_counts = rejection_sample(
        target_logits=target_logits[3:6],
        draft_logits_cache=replicated,
        draft_sampled=draft_sampled[3:6],
        cu_num_logits=torch.tensor([0, 3], dtype=torch.int32, device=device),
        pos=pos[3:6],
        idx_mapping=torch.tensor([2], dtype=torch.int32, device=device),
        expanded_idx_mapping=torch.tensor([2, 2, 2], dtype=torch.int32, device=device),
        expanded_local_pos=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        temperature=temperature,
        seed=seed,
        num_speculative_steps=num_steps,
        use_block_verification=use_block_verification,
        use_entropy_verify=False,
    )
    assert num_sampled[1].item() == live_counts[0].item()
    n_live = int(live_counts[0].item())
    assert torch.equal(sampled[1, :n_live], live_sampled[0, :n_live])


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("cache_kind", ["raw_tensor", "sharded_cache"])
@pytest.mark.parametrize("mode", ["standard", "block", "entropy"])
@pytest.mark.parametrize("draft_case", ["oob_draft_id", "valid_draft_rejected_to_target_only_col"])
@torch.inference_mode()
def test_narrow_draft_vocab_rejects_oob_draft_ids_and_allows_target_only_residual(
    monkeypatch, cache_kind, mode, draft_case
):
    """OOB draft IDs are rejected; valid drafts rejected still sample target-only columns (q=0)."""
    device = "npu"
    draft_vocab_size, target_vocab_size = 64, 80
    num_steps, num_reqs = 2, 4

    # Target puts overwhelming mass on target-only token 75 (>= draft_vocab_size)
    # and negligible mass on token 5 (< draft_vocab_size).
    target_logits = torch.full((num_reqs * (num_steps + 1), target_vocab_size), -30.0, device=device)
    target_logits[:, 70] = 0.0
    target_logits[:, 75] = 25.0

    if cache_kind == "raw_tensor":
        cache = torch.full((num_reqs, num_steps, draft_vocab_size), -20.0, dtype=torch.float32, device=device)
        cache[:, :, 5] = 20.0
    else:
        monkeypatch.setattr(
            draft_logits_module,
            "get_tp_group",
            lambda: SimpleNamespace(world_size=2, rank_in_group=0),
        )
        cache = draft_logits_module.DraftLogitsCache(
            num_reqs,
            num_steps,
            draft_vocab_size,
            dtype=torch.float32,
            fill=-20.0,
            device=device,
            sharded=True,
        )
        cache.assign(
            torch.arange(num_reqs, dtype=torch.int32, device=device),
            np.arange(num_reqs, dtype=np.int32),
        )
        cache.values[:, :, 5] = 20.0

    draft_id = 70 if draft_case == "oob_draft_id" else 5
    draft_sampled = torch.tensor([0, draft_id, draft_id], dtype=torch.int64, device=device).repeat(num_reqs)
    cu_num_logits = torch.arange(num_reqs + 1, dtype=torch.int32, device=device) * (num_steps + 1)
    pos = torch.arange(num_reqs * (num_steps + 1), dtype=torch.int32, device=device)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device)
    expanded_idx = idx_mapping.repeat_interleave(num_steps + 1)
    expanded_local_pos = torch.arange(num_steps + 1, dtype=torch.int32, device=device).repeat(num_reqs)

    sampled, num_sampled = rejection_sample(
        target_logits=target_logits,
        draft_logits_cache=cache,
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_local_pos,
        temperature=torch.ones(num_reqs, dtype=torch.float32, device=device),
        seed=torch.arange(num_reqs, dtype=torch.int64, device=device) + 7,
        num_speculative_steps=num_steps,
        use_block_verification=(mode == "block"),
        use_entropy_verify=(mode == "entropy"),
        posterior_threshold=0.5,
        posterior_alpha=0.2,
    )
    # Both OOB draft tokens (70 >= 64) and rejected valid drafts (5 < 64) must
    # resample to target-only extension column 75 where q = 0.
    assert num_sampled.cpu().tolist() == [1] * num_reqs
    assert sampled[:, 0].cpu().tolist() == [75] * num_reqs


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_sharded_rejection_sample_mixed_temp_multichunk_and_zero_residual(monkeypatch):
    """Cover mixed temps, distinct draft_temperature, real _verify_in_chunks, AV, unowned, and synthetic 0/1."""
    torch.manual_seed(709)
    device = "npu"
    vocab_size, num_steps, num_reqs = 256, 2, 4

    monkeypatch.setattr(
        draft_logits_module,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=0),
    )
    cache = draft_logits_module.DraftLogitsCache(
        num_reqs,
        num_steps,
        vocab_size,
        dtype=torch.float32,
        fill=0.0,
        device=device,
        sharded=True,
    )
    cache.assign(
        torch.arange(num_reqs, dtype=torch.int32, device=device),
        np.arange(num_reqs, dtype=np.int32),
    )
    # Owned slots on rank 0: slot 0 -> row 0, slot 2 -> row 1. Slots 1 & 3 are unowned (-1).
    cache.values.normal_()
    # Slot 2 exercises zero-residual fallback with valid target_argmax == 0.
    cache.values[1].fill_(float("-inf"))
    cache.values[1, 0, 0] = 20.0
    cache.values[1, 0, 5] = 6.0

    target_logits = torch.randn(num_reqs * (num_steps + 1), vocab_size, dtype=torch.float32, device=device)
    target_logits[6:9].fill_(float("-inf"))
    target_logits[6:9, 0] = 20.0

    draft_sampled = torch.tensor(
        [0, 1, 2, 0, 3, 4, 0, 5, 5, 0, 6, 7],
        dtype=torch.int64,
        device=device,
    )
    cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32) * (num_steps + 1)
    cu_num_logits = torch.from_numpy(cu_num_logits_np).to(device)
    pos = torch.arange(num_reqs * (num_steps + 1), dtype=torch.int32, device=device) + 5
    idx_mapping_np = np.arange(num_reqs, dtype=np.int32)
    idx_mapping = torch.from_numpy(idx_mapping_np).to(device)
    expanded_idx = idx_mapping.repeat_interleave(num_steps + 1)
    expanded_local_pos = torch.arange(num_steps + 1, dtype=torch.int32, device=device).repeat(num_reqs)
    # Mixed greedy (req 3) and positive temperatures, plus distinct draft_temperature.
    temperature = torch.tensor([0.7, 0.9, 1.0, 0.0], dtype=torch.float32, device=device)
    draft_temperature = torch.tensor([0.5, 0.6, 1.0, 0.0], dtype=torch.float32, device=device)
    seed = torch.tensor([11, 22, 33, 44], dtype=torch.int64, device=device)

    full_sampled, full_counts = rejection_sample(
        target_logits=target_logits,
        draft_logits_cache=cache,
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_local_pos,
        temperature=temperature,
        draft_temperature=draft_temperature,
        seed=seed,
        num_speculative_steps=num_steps,
        use_entropy_verify=False,
    )
    # Req 2 (zero residual): must recover valid target_argmax == 0.
    assert full_counts[2].item() == 1
    assert full_sampled[2, 0].item() == 0

    # Real upstream RejectionSampler._verify_in_chunks: multi-chunk (max_chunk_logits=6
    # splits into [0:2] and [2:4] with second chunk lo > 0) and AV compacted single-chunk.
    # Route upstream rejection_sample to the Ascend implementation with explicit
    # use_entropy_verify=False so standalone operator runs never require an initialized AscendConfig.
    monkeypatch.setattr(
        rejection_sampler_module,
        "rejection_sample",
        lambda *args, **kwargs: rejection_sample(*args, use_entropy_verify=False, **kwargs),
    )
    rs = RejectionSampler.__new__(RejectionSampler)
    rs.num_speculative_steps = num_steps
    rs.use_block_verification = False
    rs.fly_window_size = 0
    rs.fly_entropy_threshold = 0.0
    rs.fly_entropy_top_k = 0
    rs.synthetic_conditional_rates = None
    rs.watermark_key = None
    rs.sampler = SimpleNamespace(
        apply_sampling_params=lambda logits, *args, **kwargs: logits,
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=temperature),
            draft_temperature=SimpleNamespace(gpu=temperature),
            seeds=SimpleNamespace(gpu=seed),
        ),
        use_fp64_gumbel=False,
        may_mask_logits=np.zeros(num_reqs, dtype=bool),
        trace_replay_state=None,
        logprobs_mode="raw_logprobs",
        return_sampling_mask=False,
    )
    input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        cu_num_logits=cu_num_logits,
        cu_num_logits_np=cu_num_logits_np,
        idx_mapping=idx_mapping,
        idx_mapping_np=idx_mapping_np,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_local_pos,
        seq_lens_cpu_upper_bound=torch.full((num_reqs,), 32, dtype=torch.int32),
    )

    single_ref_sampled, single_ref_counts = rejection_sample(
        target_logits=target_logits,
        draft_logits_cache=cache,
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_local_pos,
        temperature=temperature,
        seed=seed,
        num_speculative_steps=num_steps,
        use_entropy_verify=False,
    )
    rs.enable_adaptive_verification = False
    chunked_sampled, chunked_counts, _, _ = rs._verify_in_chunks(
        target_logits, input_batch, cache, draft_sampled, pos, max_chunk_logits=6, logprobs_dims=None
    )
    assert torch.equal(chunked_counts, single_ref_counts)
    for i in range(num_reqs):
        n = int(single_ref_counts[i].item())
        assert torch.equal(chunked_sampled[i, :n], single_ref_sampled[i, :n])

    # Adaptive verification compacts device tensors (here 2 logits/req -> 8 total)
    # while leaving cu_num_logits_np at the uncompacted pre-AV host layout (12 total).
    # With max_chunk_logits=8 (< 12 == cu_num_logits_np[-1]), _verify_in_chunks must
    # take the AV compacted single-chunk branch rather than splitting on cu_num_logits_np.
    av_keep = expanded_local_pos <= 1
    av_target_logits = target_logits[av_keep].contiguous()
    av_draft_sampled = draft_sampled[av_keep].contiguous()
    av_pos = pos[av_keep].contiguous()
    av_expanded_idx = expanded_idx[av_keep].contiguous()
    av_expanded_local_pos = expanded_local_pos[av_keep].contiguous()
    av_cu_num_logits = torch.arange(num_reqs + 1, dtype=torch.int32, device=device) * 2
    assert av_target_logits.shape[0] == 8 < int(cu_num_logits_np[-1])

    av_batch = SimpleNamespace(
        num_reqs=num_reqs,
        cu_num_logits=av_cu_num_logits,
        cu_num_logits_np=cu_num_logits_np,
        idx_mapping=idx_mapping,
        idx_mapping_np=idx_mapping_np,
        expanded_idx_mapping=av_expanded_idx,
        expanded_local_pos=av_expanded_local_pos,
        seq_lens_cpu_upper_bound=torch.full((num_reqs,), 32, dtype=torch.int32),
    )
    av_ref_sampled, av_ref_counts = rejection_sample(
        target_logits=av_target_logits,
        draft_logits_cache=cache,
        draft_sampled=av_draft_sampled,
        cu_num_logits=av_cu_num_logits,
        pos=av_pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=av_expanded_idx,
        expanded_local_pos=av_expanded_local_pos,
        temperature=temperature,
        seed=seed,
        num_speculative_steps=num_steps,
        use_entropy_verify=False,
    )
    rs.enable_adaptive_verification = True
    av_sampled, av_counts, _, _ = rs._verify_in_chunks(
        av_target_logits,
        av_batch,
        cache,
        av_draft_sampled,
        av_pos,
        max_chunk_logits=av_target_logits.shape[0],
        logprobs_dims=None,
    )
    assert torch.equal(av_counts, av_ref_counts)
    for i in range(num_reqs):
        n = int(av_ref_counts[i].item())
        assert torch.equal(av_sampled[i, :n], av_ref_sampled[i, :n])

    # Independent draft_temperature != temperature must match pre-scaled draft logits bitwise.
    scaled_cache = draft_logits_module.DraftLogitsCache(
        num_reqs, num_steps, vocab_size, dtype=torch.float32, fill=0.0, device=device, sharded=True
    )
    scaled_cache.assign(idx_mapping, idx_mapping_np)
    scaled_cache.values[0] = cache.values[0] / draft_temperature[0]
    scaled_cache.values[1] = cache.values[1] / draft_temperature[2]
    scaled_sampled, scaled_counts = rejection_sample(
        target_logits=target_logits,
        draft_logits_cache=scaled_cache,
        draft_sampled=draft_sampled,
        cu_num_logits=cu_num_logits,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_local_pos,
        temperature=temperature,
        draft_temperature=torch.ones_like(temperature),
        seed=seed,
        num_speculative_steps=num_steps,
        use_entropy_verify=False,
    )
    assert torch.equal(full_counts, scaled_counts)
    for i in range(num_reqs):
        n = int(full_counts[i].item())
        assert torch.equal(full_sampled[i, :n], scaled_sampled[i, :n])

    # Unowned req 1 (row_mapping == -1) must match target-only even though stats
    # kernel reads row 0 with unrelated logits.
    ref1_sampled, ref1_counts = rejection_sample(
        target_logits=target_logits[3:6],
        draft_logits_cache=None,
        draft_sampled=torch.tensor([0, -1, -1], dtype=torch.int64, device=device),
        cu_num_logits=torch.tensor([0, 3], dtype=torch.int32, device=device),
        pos=pos[3:6],
        idx_mapping=torch.tensor([1], dtype=torch.int32, device=device),
        expanded_idx_mapping=torch.tensor([1, 1, 1], dtype=torch.int32, device=device),
        expanded_local_pos=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        temperature=temperature,
        draft_temperature=draft_temperature,
        seed=seed,
        num_speculative_steps=num_steps,
        use_entropy_verify=False,
    )
    assert full_counts[1].item() == ref1_counts[0].item() == 1
    assert full_sampled[1, 0].item() == ref1_sampled[0, 0].item()

    # Synthetic 0/1 acceptance rates with sharded cache: owned rows follow exact 0/1 rates,
    # while unowned/stale rows still reject to 1.
    for rate, expected_owned in ((0.0, 1), (1.0, num_steps + 1)):
        _, synth_counts = rejection_sample(
            target_logits=target_logits,
            draft_logits_cache=cache,
            draft_sampled=draft_sampled,
            cu_num_logits=cu_num_logits,
            pos=pos,
            idx_mapping=idx_mapping,
            expanded_idx_mapping=expanded_idx,
            expanded_local_pos=expanded_local_pos,
            temperature=temperature,
            draft_temperature=draft_temperature,
            seed=seed,
            num_speculative_steps=num_steps,
            synthetic_conditional_rates=torch.full((num_steps,), rate, dtype=torch.float32, device=device),
            use_entropy_verify=False,
        )
        assert synth_counts[0].item() == expected_owned
        assert synth_counts[2].item() == expected_owned
        assert synth_counts[1].item() == 1
        assert synth_counts[3].item() == 1
