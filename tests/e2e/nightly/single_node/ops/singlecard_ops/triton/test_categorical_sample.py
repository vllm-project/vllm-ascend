# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample import categorical_sample as categorical_sample_module
from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

DEVICE = "npu"
VOCAB_SIZE = 151936
SUPPORTED_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


@pytest.fixture(scope="module", autouse=True)
def _npu_env():
    init_device_properties_triton()
    yield
    torch.npu.synchronize()
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


def _seed_and_pos(
    num_tokens: int,
    num_reqs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    seed = torch.arange(num_reqs, dtype=torch.int64, device=DEVICE) * 104729 + 17
    pos = torch.arange(num_tokens, dtype=torch.int64, device=DEVICE) + 23
    return seed, pos


def _sample(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    *,
    apply_temperature: bool,
    is_drafting: bool = False,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Call the version-compatible public categorical entry explicitly."""
    return categorical_sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=apply_temperature,
        is_drafting=is_drafting,
        logits_cache=logits_cache,
        logits_cache_col=logits_cache_col,
        use_fp64=use_fp64,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("num_tokens", [1, 64])
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_categorical_sample_greedy(num_tokens, dtype):
    """temperature=0 must match exact argmax on the long-vocab shape."""
    torch.manual_seed(0)
    logits = torch.randn(
        num_tokens,
        VOCAB_SIZE,
        dtype=dtype,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.zeros(
        num_tokens,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, num_tokens)

    sampled = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=False,
    )
    torch.npu.synchronize()

    assert sampled.dtype == torch.int64
    assert sampled.shape == (num_tokens,)
    torch.testing.assert_close(
        sampled,
        logits.argmax(dim=-1),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_categorical_sample_mixed_temperature_and_hierarchy_boundaries(dtype):
    """Mixed greedy/random rows must cross fine/coarse/tail boundaries."""
    torch.manual_seed(1)
    num_tokens = 16
    logits = torch.randn(
        num_tokens,
        VOCAB_SIZE,
        dtype=dtype,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        num_tokens,
        dtype=torch.float32,
        device=DEVICE,
    )
    temperature[:8] = 0.0
    seed, pos = _seed_and_pos(num_tokens, num_tokens)

    expected = torch.empty(
        num_tokens,
        dtype=torch.int64,
        device=DEVICE,
    )
    expected[:8] = logits[:8].argmax(dim=-1)

    support = torch.tensor(
        [
            0,
            1023,
            1024,
            8191,
            8192,
            65535,
            131071,
            VOCAB_SIZE - 1,
        ],
        dtype=torch.int64,
        device=DEVICE,
    )
    logits[8:] = float("-inf")
    logits[torch.arange(8, 16, device=DEVICE), support] = 3.0
    expected[8:] = support

    sampled = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(sampled, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("is_drafting", [False, True])
def test_categorical_sample_deterministic_same_seed_and_pos(is_drafting):
    """Identical input, seed and position must replay deterministically."""
    torch.manual_seed(2)
    num_tokens = 16
    logits = torch.randn(
        num_tokens,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.tensor(
        [0.5, 1.0] * (num_tokens // 2),
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, num_tokens)

    sampled_1 = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=is_drafting,
    )
    sampled_2 = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=is_drafting,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(sampled_1, sampled_2, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_categorical_sample_draft_rng_uses_position_salt():
    """Draft RNG must be equivalent to the target stream at pos + 2**30."""
    torch.manual_seed(20)
    num_tokens = 32
    vocab_size = 1031
    logits = torch.randn(
        num_tokens,
        vocab_size,
        dtype=torch.float32,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        num_tokens,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, num_tokens)

    draft = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=True,
    )
    shifted_target = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos + (1 << 30),
        apply_temperature=True,
        is_drafting=False,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(draft, shifted_target, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_categorical_sample_apply_temperature_matches_prescaled_logits():
    """In-kernel scaling must match sampling from pre-scaled FP32 logits."""
    torch.manual_seed(3)
    num_tokens = 16
    logits = (
        torch.randint(
            -32,
            33,
            (num_tokens, VOCAB_SIZE),
            dtype=torch.int32,
            device=DEVICE,
        ).to(torch.float32)
        / 8
    )
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.tensor(
        [0.5, 1.0, 2.0, 1.0] * (num_tokens // 4),
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, num_tokens)

    sampled_scaled_in_kernel = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
    )
    scaled_logits = logits / temperature[:, None]
    sampled_prescaled = _sample(
        scaled_logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=False,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(
        sampled_scaled_in_kernel,
        sampled_prescaled,
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "dtype,per_token_col,is_drafting",
    [
        (torch.float32, False, False),
        (torch.float32, True, False),
        (torch.float16, False, False),
        (torch.bfloat16, True, False),
        pytest.param(torch.float32, False, True, id="draft-scalar-column"),
    ],
)
def test_categorical_sample_logits_cache(per_token_col, dtype, is_drafting):
    """Cache must store raw pre-temperature logits at mapped slots."""
    torch.manual_seed(4)
    num_tokens = 4
    max_num_reqs = 8
    num_cols = 3

    logits = torch.randn(
        num_tokens,
        VOCAB_SIZE,
        dtype=dtype,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.tensor(
        [2, 5, 7, 0],
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.tensor(
        [0.5, 1.0, 2.0, 0.5, 1.0, 2.0, 0.5, 1.0],
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, max_num_reqs)
    logits_cache = torch.zeros(
        max_num_reqs,
        num_cols,
        VOCAB_SIZE,
        dtype=dtype,
        device=DEVICE,
    )

    if per_token_col:
        logits_cache_col = torch.tensor(
            [0, 1, 2, 1],
            dtype=torch.int32,
            device=DEVICE,
        )
        expected_cols = [0, 1, 2, 1]
    else:
        logits_cache_col = torch.tensor(
            1,
            dtype=torch.int32,
            device=DEVICE,
        )
        expected_cols = [1] * num_tokens

    _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=is_drafting,
        logits_cache=logits_cache,
        logits_cache_col=logits_cache_col,
    )
    torch.npu.synchronize()

    used = set()
    for token_idx, col in enumerate(expected_cols):
        req = expanded_idx_mapping[token_idx].item()
        used.add((req, col))
        torch.testing.assert_close(
            logits_cache[req, col],
            logits[token_idx],
            rtol=0,
            atol=0,
        )

    for req in range(max_num_reqs):
        for col in range(num_cols):
            if (req, col) not in used:
                assert torch.count_nonzero(logits_cache[req, col]).item() == 0


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_categorical_sample_padding_mapping_does_not_write_cache():
    """CUDAGraph padding request index -1 must not write logits_cache."""
    torch.manual_seed(5)
    num_tokens = 4
    max_num_reqs = 4

    logits = torch.randn(
        num_tokens,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.tensor(
        [0, 2, -1, -1],
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        max_num_reqs,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, max_num_reqs)
    logits_cache = torch.zeros(
        max_num_reqs,
        1,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )

    sampled = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        logits_cache=logits_cache,
    )
    torch.npu.synchronize()

    assert sampled.shape == (num_tokens,)
    torch.testing.assert_close(
        logits_cache[0, 0],
        logits[0],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        logits_cache[2, 0],
        logits[1],
        rtol=0,
        atol=0,
    )
    assert torch.count_nonzero(logits_cache[1]).item() == 0
    assert torch.count_nonzero(logits_cache[3]).item() == 0


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_categorical_sample_shared_request_mapping():
    """Rows sharing a request must share its seed and temperature stream."""
    torch.manual_seed(6)
    logits_row_0 = torch.randn(
        1,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )
    logits_row_1 = torch.randn(
        1,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )
    logits = torch.cat(
        [logits_row_0, logits_row_0, logits_row_1, logits_row_1],
        dim=0,
    )
    expanded_idx_mapping = torch.tensor(
        [0, 0, 1, 1],
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.tensor(
        [0.7, 1.3],
        dtype=torch.float32,
        device=DEVICE,
    )
    seed = torch.tensor(
        [12345, 67890],
        dtype=torch.int64,
        device=DEVICE,
    )
    pos = torch.tensor(
        [11, 11, 19, 19],
        dtype=torch.int64,
        device=DEVICE,
    )

    sampled = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
    )
    torch.npu.synchronize()

    assert sampled[0].item() == sampled[1].item()
    assert sampled[2].item() == sampled[3].item()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_categorical_sample_cache_does_not_change_sampled_tokens():
    """Raw-logit cache writes must not change sampled token IDs."""
    torch.manual_seed(7)
    num_tokens = 16
    logits = torch.randn(
        num_tokens,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        num_tokens,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, num_tokens)
    logits_cache = torch.zeros(
        num_tokens,
        1,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )

    sampled_without_cache = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
    )
    sampled_with_cache = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        logits_cache=logits_cache,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(
        sampled_without_cache,
        sampled_with_cache,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        logits_cache[:, 0],
        logits,
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_categorical_sample_random_distribution_sanity():
    """Equal finite logits should reach every supported token."""
    num_tokens = 128
    support = torch.tensor(
        [7, 1027, 8199, VOCAB_SIZE - 1],
        dtype=torch.int64,
        device=DEVICE,
    )
    logits = torch.full(
        (num_tokens, VOCAB_SIZE),
        float("-inf"),
        dtype=torch.float32,
        device=DEVICE,
    )
    logits[:, support] = 0.0
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        num_tokens,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, num_tokens)

    sampled = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
    )
    torch.npu.synchronize()

    sampled_cpu = sampled.cpu()
    support_cpu = support.cpu()
    assert set(sampled_cpu.tolist()).issubset(set(support_cpu.tolist()))
    counts = torch.tensor([(sampled_cpu == token).sum().item() for token in support_cpu])
    assert (counts >= 12).all() and (counts <= 52).all(), f"unexpected counts for equal-mass support: {counts.tolist()}"


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_categorical_sample_business_shape_distribution_accuracy():
    """B64/V151936 samples must match the torch.softmax reference."""
    num_tokens = 64
    num_trials = 256
    support = torch.tensor(
        [
            7,
            1023,
            1024,
            8191,
            8192,
            65535,
            131071,
            VOCAB_SIZE - 1,
        ],
        dtype=torch.int64,
        device=DEVICE,
    )
    support_logits = torch.tensor(
        [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],
        dtype=torch.float32,
        device=DEVICE,
    )

    logits = torch.full(
        (num_tokens, VOCAB_SIZE),
        float("-inf"),
        dtype=torch.float32,
        device=DEVICE,
    )
    logits[:, support] = support_logits
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        num_tokens,
        dtype=torch.float32,
        device=DEVICE,
    )
    base_seed, pos = _seed_and_pos(num_tokens, num_tokens)

    counts = torch.zeros(
        len(support),
        dtype=torch.int64,
        device=DEVICE,
    )
    for trial in range(num_trials):
        seed = base_seed + trial * 1000003
        sampled = _sample(
            logits,
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            apply_temperature=True,
        )
        for idx, token in enumerate(support):
            counts[idx] += (sampled == token).sum()

    torch.npu.synchronize()

    actual_probs = counts.to(torch.float32).cpu() / (num_tokens * num_trials)
    expected_probs = torch.softmax(support_logits, dim=0).cpu()
    abs_error = torch.abs(actual_probs - expected_probs)
    max_abs_error = torch.max(abs_error).item()
    tv_distance = 0.5 * torch.sum(abs_error).item()

    assert max_abs_error <= 0.02, (
        f"categorical probability max abs error "
        f"{max_abs_error:.6f} exceeds 0.02; "
        f"actual={actual_probs.tolist()}, "
        f"expected={expected_probs.tolist()}"
    )
    assert tv_distance <= 0.04, (
        f"categorical probability TV distance "
        f"{tv_distance:.6f} exceeds 0.04; "
        f"actual={actual_probs.tolist()}, "
        f"expected={expected_probs.tolist()}"
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_categorical_sample_empty_input():
    """Empty expanded batches must return an empty int64 tensor."""
    logits = torch.empty(
        0,
        32,
        dtype=torch.float32,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.empty(
        0,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        1,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed = torch.zeros(
        1,
        dtype=torch.int64,
        device=DEVICE,
    )
    pos = torch.empty(
        0,
        dtype=torch.int64,
        device=DEVICE,
    )

    sampled = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
    )

    assert sampled.dtype == torch.int64
    assert sampled.shape == (0,)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_categorical_sample_use_fp64_is_not_supported():
    logits = torch.zeros(
        1,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.zeros(
        1,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        1,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(1, 1)

    with pytest.raises(
        NotImplementedError,
        match="FP64 categorical sampling is not supported on NPU",
    ):
        _sample(
            logits,
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            apply_temperature=True,
            use_fp64=True,
        )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)
def test_categorical_sample_fused_matches_two_kernel_path(monkeypatch):
    """Fused and two-kernel paths must replay token-for-token under one seed.

    The fused kernel preserves the exact once-per-token RNG call order, so
    forcing the two-kernel path through the vocabulary bound must not change
    any sampled token id.
    """
    torch.manual_seed(8)
    num_tokens = 16
    logits = torch.randn(
        num_tokens,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.tensor(
        [0.0, 0.5, 1.0, 2.0] * (num_tokens // 4),
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, num_tokens)

    sampled_fused = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
    )

    # A zero vocabulary bound forces the two-kernel path for the same inputs.
    monkeypatch.setattr(categorical_sample_module, "_FUSED_MAX_NUM_BLOCKS", 0)
    sampled_two_kernel = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(sampled_fused, sampled_two_kernel, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)
@pytest.mark.parametrize("per_token_col", [False, True])
@pytest.mark.parametrize("cache_present", [False, True])
def test_categorical_sample_fused_draft_step_seed_matches_two_kernel(monkeypatch, per_token_col, cache_present):
    """Draft seed stepping must match the two-kernel path in every cache/col
    combination.

    The two-kernel dispatch binds the draft step only when the logits cache
    is supplied, so a col without a cache must be a no-op: sampling is
    invariant to fusion toggles and to cache presence for the same seed.
    """
    torch.manual_seed(10)
    num_tokens = 8
    logits = torch.randn(
        num_tokens,
        VOCAB_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        num_tokens,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, num_tokens)

    if per_token_col:
        logits_cache_col = torch.tensor(
            [2, 0, 4, 1, 3, 1, 0, 4],
            dtype=torch.int32,
            device=DEVICE,
        )
        num_cols = 5
    else:
        logits_cache_col = torch.tensor(
            3,
            dtype=torch.int32,
            device=DEVICE,
        )
        num_cols = 4
    logits_cache = (
        torch.zeros(
            num_tokens,
            num_cols,
            VOCAB_SIZE,
            dtype=torch.float32,
            device=DEVICE,
        )
        if cache_present
        else None
    )

    kwargs = dict(logits_cache=logits_cache, logits_cache_col=logits_cache_col)

    sampled_fused = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=True,
        **kwargs,
    )
    if not cache_present:
        # Cache-absent calls must ignore the draft step entirely.
        sampled_no_step = _sample(
            logits,
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            apply_temperature=True,
            is_drafting=True,
        )

    monkeypatch.setattr(categorical_sample_module, "_FUSED_MAX_NUM_BLOCKS", 0)
    sampled_two_kernel = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=True,
        **kwargs,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(sampled_fused, sampled_two_kernel, rtol=0, atol=0)
    if not cache_present:
        torch.testing.assert_close(sampled_fused, sampled_no_step, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)
@pytest.mark.parametrize(
    "vocab_size,num_tokens,capability_enabled,expect_fused",
    [
        (458752, 1, True, True),  # 56 coarse blocks -> padded 64 == bound -> fused
        (524289, 1, True, False),  # 65 coarse blocks -> padded 128 > bound -> two-kernel
        (151936, 64, True, True),  # Batch size does not restrict fused dispatch.
        (151936, 1, False, False),  # Unsupported hardware always uses two kernels.
    ],
)
def test_categorical_sample_fused_dispatch(monkeypatch, vocab_size, num_tokens, capability_enabled, expect_fused):
    """Launch counting pins the hardware and vocabulary dispatch conditions.

    Vocabularies within the padded-block bound compile the fused kernel with
    NUM_BLOCKS specialized, regardless of batch size. One block past the bound
    or a disabled hardware capability must fall back to the two-kernel path.
    Every case must agree with the exact argmax.
    """
    num_blocks = (vocab_size + 8191) // 8192
    padded_num_blocks = 1 << (num_blocks - 1).bit_length()
    assert expect_fused == (capability_enabled and padded_num_blocks <= 64)

    logits = torch.zeros(
        num_tokens,
        vocab_size,
        dtype=torch.float32,
        device=DEVICE,
    )
    expected = torch.full(
        (num_tokens,),
        vocab_size - 1,
        dtype=torch.int64,
        device=DEVICE,
    )
    logits[:, vocab_size - 1] = 3.0
    logits[:, 0] = 2.0
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.zeros(
        num_tokens,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed, pos = _seed_and_pos(num_tokens, num_tokens)

    profile = SimpleNamespace(supports=lambda _: capability_enabled)
    monkeypatch.setattr(categorical_sample_module, "get_current_hardware_profile", lambda: profile)
    # Four vector cores leave the 64-token case above the old batch threshold.
    monkeypatch.setattr(categorical_sample_module, "_get_vectorcore_num", lambda: 4)

    fused_launches = [0]
    pair_launches = [0]

    def _spy(kernel, counter):
        class _LaunchSpy:
            def __getitem__(self, grid):
                runner = kernel[grid]

                def launch(*args, **kwargs):
                    counter[0] += 1
                    return runner(*args, **kwargs)

                return launch

        return _LaunchSpy()

    monkeypatch.setattr(
        categorical_sample_module,
        "_fused_sample_kernel",
        _spy(categorical_sample_module._fused_sample_kernel, fused_launches),
    )
    monkeypatch.setattr(
        categorical_sample_module,
        "_categorical_prepare_mass_kernel",
        _spy(categorical_sample_module._categorical_prepare_mass_kernel, pair_launches),
    )
    monkeypatch.setattr(
        categorical_sample_module,
        "_categorical_sample_kernel",
        _spy(categorical_sample_module._categorical_sample_kernel, pair_launches),
    )

    sampled = _sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=False,
    )
    torch.npu.synchronize()

    assert fused_launches[0] == (1 if expect_fused else 0)
    assert pair_launches[0] == (0 if expect_fused else 2)
    torch.testing.assert_close(sampled, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)
@pytest.mark.parametrize("path", ["fused", "two-kernel"])
def test_categorical_sample_near_one_uniform_stays_in_support(monkeypatch, path):
    """Uniform draws near 1 must never emit out-of-support token ids.

    With logits [-0.112, 0, 0, 0] at ids [0, 896, 897, 898], -inf elsewhere,
    and u = 1 - 2**-24, FP32 rounding of the residual threshold erases the
    last strict prefix crossing: the winning 128-lane sub-block has no lane
    above the residual, which used to emit sub_block*128 + 128 = 1024, one
    past the vocabulary. The assertion is against the support itself rather
    than the other kernel path: both paths share the selection code and
    would emit the same invalid id, so path-to-path comparison cannot catch
    this case.
    """
    vocab_size = 1024
    num_tokens = 4096
    num_rounds = 64
    logits = torch.full(
        (num_tokens, vocab_size),
        float("-inf"),
        dtype=torch.float32,
        device=DEVICE,
    )
    logits[:, 0] = -0.112
    logits[:, 896:899] = 0.0
    expanded_idx_mapping = torch.arange(
        num_tokens,
        dtype=torch.int32,
        device=DEVICE,
    )
    temperature = torch.ones(
        num_tokens,
        dtype=torch.float32,
        device=DEVICE,
    )
    seed = torch.full(
        (num_tokens,),
        14459342,
        dtype=torch.int64,
        device=DEVICE,
    )
    # Keep one token per program for the fused case. A zero vocabulary bound
    # forces the two-kernel path now that batch size no longer affects dispatch.
    monkeypatch.setattr(
        categorical_sample_module,
        "_get_vectorcore_num",
        lambda: 4096 if path == "fused" else 4,
    )
    monkeypatch.setattr(
        categorical_sample_module,
        "_FUSED_MAX_NUM_BLOCKS",
        64 if path == "fused" else 0,
    )
    support = {0, 896, 897, 898}
    for round_idx in range(num_rounds):
        pos = (
            torch.arange(
                num_tokens,
                dtype=torch.int64,
                device=DEVICE,
            )
            + round_idx * num_tokens
        )
        sampled = _sample(
            logits,
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            apply_temperature=False,
        )
        sampled_cpu = sampled.cpu()
        out_of_vocab = ((sampled_cpu < 0) | (sampled_cpu >= vocab_size)).nonzero().flatten()
        assert out_of_vocab.numel() == 0, (
            f"out-of-vocabulary ids in {path} round {round_idx}: "
            f"rows {out_of_vocab[:8].tolist()}, ids {sampled_cpu[out_of_vocab[:8]].tolist()}"
        )
        assert set(sampled_cpu.tolist()).issubset(support), (
            f"out-of-support ids in {path} round {round_idx}: {set(sampled_cpu.tolist()) - support}"
        )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("path", ["fused", "two-kernel"])
@pytest.mark.parametrize("per_token_col", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_categorical_sample_mapped_cache_writes_preserve_rng_and_guards(monkeypatch, path, per_token_col, dtype):
    """Mapped writes must not alter request RNG or write unmapped/padded rows."""
    if path == "fused" and get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("Fused categorical sampling requires Ascend A2/A3")
    # Exercise both dispatch paths on A2/A3, without enabling fused on A5.
    monkeypatch.setattr(categorical_sample_module, "_FUSED_MAX_NUM_BLOCKS", 64 if path == "fused" else 0)

    # Check dispatch too: the fused case must not silently fall back when a
    # row mapping is supplied, and the two-kernel case must not use fusion.
    class _UnexpectedKernel:
        def __getitem__(self, grid):
            pytest.fail(f"Unexpected categorical sampling kernel for {path}")

    monkeypatch.setattr(
        categorical_sample_module,
        "_categorical_prepare_mass_kernel" if path == "fused" else "_fused_sample_kernel",
        _UnexpectedKernel(),
    )

    vocab_size = 8193  # Two coarse blocks, including a masked tail.
    generator = torch.Generator().manual_seed(22341)
    logits = torch.randn(4, vocab_size, dtype=dtype, generator=generator).to(DEVICE)
    slots = torch.tensor([7, 2, 5, -1], dtype=torch.int32, device=DEVICE)
    temperature = torch.linspace(0.5, 2.0, 8, dtype=torch.float32, device=DEVICE)
    seeds, pos = _seed_and_pos(4, 8)
    mapping = torch.full((8,), -1, dtype=torch.int32, device=DEVICE)
    mapping[7], mapping[5] = 2, 0
    cols = torch.tensor([1, 2, 2, 0] if per_token_col else 1, dtype=torch.int32, device=DEVICE)
    # Give the compact view extra backing rows so an erroneous raw-slot
    # store is caught by the guard assertion instead of accessing unallocated
    # memory. The logical cache capacity remains four rows.
    cache_storage = torch.full((8, 3, vocab_size), -12345.0, dtype=torch.float32, device=DEVICE)
    cache = cache_storage[:4]
    expected = cache_storage.clone()
    expected[2, 1] = logits[0].float()
    expected[0, 2 if per_token_col else 1] = logits[2].float()
    # Cache columns also select the draft-step RNG salt. Keep the columns
    # identical in both calls so only the cache-row mapping differs.
    reference_cache = torch.full((8, 3, vocab_size), -12345.0, dtype=torch.float32, device=DEVICE)
    reference = categorical_sample(
        logits,
        slots,
        temperature,
        seeds,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=reference_cache,
        logits_cache_col=cols,
    )
    sampled = categorical_sample(
        logits,
        slots,
        temperature,
        seeds,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=cache,
        logits_cache_col=cols,
        logits_cache_row_mapping=mapping,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(sampled, reference, rtol=0, atol=0)
    torch.testing.assert_close(cache_storage, expected, rtol=0, atol=0)
    torch.testing.assert_close(cache[2, 1], reference_cache[7, 1], rtol=0, atol=0)
    col = 2 if per_token_col else 1
    torch.testing.assert_close(cache[0, col], reference_cache[5, col], rtol=0, atol=0)
