import gc

import numpy as np
import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample.penalties import (
    VOCAB_BLOCK_SIZE,
    _penalties_kernel,
    apply_penalties,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

VOCAB_SIZE = [1000]
NUM_SPECULATIVE_TOKENS = [0, 1, 3]
SEEDS = [42]
DEVICES = [f"npu:{0}"]

DEFAULT_ATOL = 1e-3
DEFAULT_RTOL = 1e-3

# More than one vocab block, with a partial tail block.
MULTI_BLOCK_VOCAB = [12800, 151936]

# No tail: the last block's `block < vocab_size` mask is all true.
EXACT_BLOCK_VOCAB = [16384]

# (repetition, frequency, presence). The kernel branches on each independently.
PENALTY_CONFIGS = {
    "none": (1.0, 0.0, 0.0),
    "rep_only": (1.1, 0.0, 0.0),
    "freq_only": (1.0, 0.1, 0.0),
    "pres_only": (1.0, 0.0, 0.1),
    "rep_pres": (1.1, 0.0, 0.1),
    "all": (1.1, 0.1, 0.1),
}

# Label for the extra case that asks create_test_data for a batch with both
# penalised and unpenalised requests, which no entry above produces.
MIXED_PENALTY_CONFIG = "mixed"


def pack_prompt_bin_mask(
    prompt_token_ids: list[np.ndarray],
    num_status: int,
    vocab_size: int,
    device: str,
) -> torch.Tensor:
    """
    Bit-pack per-request prompt token sets into int32 words.
    """
    num_packed = (vocab_size + 31) // 32
    dense: np.ndarray = np.zeros((num_status, num_packed * 32), dtype=np.uint8)
    for row, ids in enumerate(prompt_token_ids):
        dense[row, ids] = 1
    packed = np.packbits(dense, axis=-1, bitorder="little")
    packed = np.ascontiguousarray(packed).view(np.int32)
    return torch.from_numpy(np.ascontiguousarray(packed)).to(device)


def unpack_prompt_bin_mask(prompt_bin_mask: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Inverse of pack_prompt_bin_mask: [R, P] int32 -> [R, vocab_size] bool."""
    arr = np.ascontiguousarray(prompt_bin_mask.detach().cpu().numpy())
    rows = arr.shape[0]
    bits = np.unpackbits(arr.view(np.uint8).reshape(rows, -1), axis=-1, bitorder="little")
    bits = np.ascontiguousarray(bits[:, :vocab_size].astype(bool))
    return torch.from_numpy(bits).to(prompt_bin_mask.device)


def pytorch_apply_penalties(
    logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> torch.Tensor:
    """
    Pytorch equivalent implementation
    """
    num_tokens, vocab_size = logits.shape
    device = logits.device
    dtype = logits.dtype

    logits_float = logits.float()

    prompt_masks_unpacked = unpack_prompt_bin_mask(prompt_bin_mask, vocab_size)

    start_idx_in_batch = torch.arange(num_tokens, device=device) - expanded_local_pos

    for token_idx in range(num_tokens):
        req_state_idx = idx_mapping[token_idx].item()

        rep_penalty = repetition_penalty[req_state_idx].item()
        freq_penalty = frequency_penalty[req_state_idx].item()
        pres_penalty = presence_penalty[req_state_idx].item()

        use_rep_penalty = rep_penalty != 1.0
        use_freq_penalty = freq_penalty != 0.0
        use_pres_penalty = pres_penalty != 0.0
        use_penalty = use_rep_penalty or use_freq_penalty or use_pres_penalty

        if not use_penalty:
            continue

        current_prompt_mask = prompt_masks_unpacked[req_state_idx]
        base_counts = output_bin_counts[req_state_idx].clone()

        # Compute cumulative draft counts
        pos = expanded_local_pos[token_idx].item()
        draft_counts = torch.zeros(vocab_size, device=device, dtype=torch.int32)

        for prev_pos in range(pos):
            prev_token_idx = start_idx_in_batch[token_idx] + prev_pos + 1
            if 0 <= prev_token_idx < num_tokens:
                prev_token = token_ids[prev_token_idx].item()
                if 0 <= prev_token < vocab_size:
                    draft_counts[prev_token] += 1

        # Total counts = base output counts + cumulative draft counts
        total_counts = base_counts + draft_counts
        output_bin_mask = total_counts > 0

        if use_rep_penalty:
            need_scale = current_prompt_mask | output_bin_mask
            scale = torch.where(need_scale, rep_penalty, 1.0)

            pos_mask = logits_float[token_idx] > 0
            scale_factor = torch.where(pos_mask, 1.0 / scale, scale)
            logits_float[token_idx] *= scale_factor

        if use_freq_penalty:
            logits_float[token_idx] -= freq_penalty * total_counts.float()

        if use_pres_penalty:
            logits_float[token_idx] -= pres_penalty * output_bin_mask.float()

    return logits_float.to(dtype)


def create_test_data(
    num_tokens: int = 8,
    vocab_size: int = 51200,
    num_status: int = 16,
    num_speculative_tokens: int = 3,
    device: str = "npu",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
    penalty_config: tuple[float, float, float] | None = None,
    mixed_penalties: bool = False,
    spec_decode_groups: bool = False,
):
    """Create test data for penalties.

    penalty_config: if given, every request gets exactly this
        ``(repetition, frequency, presence)`` triple instead of random values.
        The kernel branches on each penalty independently, so pinning them is
        what makes per-branch coverage possible.
    mixed_penalties: alternate requests between active and neutral, so a batch
        has both. Takes precedence over penalty_config.
    spec_decode_groups: if True, lay the rows out the way ``expand_idx_mapping``
        actually does ``num_status`` runs of ``num_speculative_tokens + 1``
        rows, with ``expanded_local_pos`` ramping 0..k and a constant
        ``req_state_idx`` per run. The default (random per-token values) does
        not correspond to any real batch, since ``start_idx = token_idx - pos``
        then points at arbitrary rows.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    logits = torch.randn(num_tokens, vocab_size, device=device, dtype=dtype)

    if mixed_penalties:
        # A worker owning several rows must skip the neutral ones and process
        # the rest; the random branch below hits that only ~7% of the time.
        rep, freq, presence = PENALTY_CONFIGS["all"]
        active = torch.arange(num_status, device=device) % 2 == 0
        repetition_penalty = torch.where(
            active, torch.full((num_status,), rep, device=device), torch.ones(num_status, device=device)
        ).to(torch.float32)
        frequency_penalty = (active * freq).to(torch.float32)
        presence_penalty = (active * presence).to(torch.float32)
    elif penalty_config is None:
        repetition_penalty = torch.ones(num_status, device=device, dtype=torch.float32)
        for i in range(num_status):
            if torch.rand(1) > 0.3:
                repetition_penalty[i] = torch.rand(1, device=device).item() * 0.8 + 0.6

        frequency_penalty = torch.zeros(num_status, device=device, dtype=torch.float32)
        for i in range(num_status):
            if torch.rand(1) > 0.5:
                frequency_penalty[i] = torch.rand(1, device=device).item() * 0.2

        presence_penalty = torch.zeros(num_status, device=device, dtype=torch.float32)
        for i in range(num_status):
            if torch.rand(1) > 0.5:
                presence_penalty[i] = torch.rand(1, device=device).item() * 0.2
    else:
        rep, freq, presence = penalty_config
        repetition_penalty = torch.full((num_status,), rep, device=device, dtype=torch.float32)
        frequency_penalty = torch.full((num_status,), freq, device=device, dtype=torch.float32)
        presence_penalty = torch.full((num_status,), presence, device=device, dtype=torch.float32)

    # Create token_ids for speculative decoding
    token_ids = torch.randint(0, vocab_size, (num_tokens,), device=device, dtype=torch.int32)

    if spec_decode_groups:
        rows_per_req = num_speculative_tokens + 1
        flat_req = np.minimum(np.arange(num_tokens) // rows_per_req, num_status - 1)
        flat_pos: np.ndarray = np.arange(num_tokens) % rows_per_req
        idx_mapping = torch.from_numpy(flat_req.astype(np.int32)).to(device)
        expanded_local_pos = torch.from_numpy(flat_pos.astype(np.int32)).to(device)
    else:
        idx_mapping = torch.randint(0, num_status, (num_tokens,), device=device, dtype=torch.int32)
        # Create expanded_local_pos (position within speculative decoding window)
        expanded_local_pos = torch.zeros(num_tokens, device=device, dtype=torch.int32)
        for i in range(num_tokens):
            expanded_local_pos[i] = torch.randint(0, num_speculative_tokens + 1, (1,)).item()

    num_in_prompt = max(1, vocab_size // 20)
    prompt_token_ids = [
        rng.choice(vocab_size, size=num_in_prompt, replace=False).astype(np.int64) for _ in range(num_status)
    ]
    prompt_bin_mask = pack_prompt_bin_mask(prompt_token_ids, num_status, vocab_size, device)

    output_bin_counts = torch.zeros(num_status, vocab_size, device=device, dtype=torch.int32)
    num_output_tokens = max(1, vocab_size // 20)
    out_ids = torch.from_numpy(rng.integers(0, vocab_size, size=(num_status, num_output_tokens), dtype=np.int64)).to(
        device
    )
    out_vals = torch.from_numpy(rng.integers(1, 10, size=(num_status, num_output_tokens), dtype=np.int32)).to(device)
    output_bin_counts.scatter_(1, out_ids, out_vals)

    return (
        logits,
        idx_mapping,
        token_ids,
        expanded_local_pos,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        prompt_bin_mask,
        output_bin_counts,
    )


def launch_with_num_workers(data, num_workers: int, block_size: int = VOCAB_BLOCK_SIZE) -> None:
    """Run _penalties_kernel with an explicit worker count, in place.

    apply_penalties uses get_vectorcore_num(); this bypasses that so the
    worker-invariance property can be pinned directly.
    """
    (
        logits,
        idx_mapping,
        token_ids,
        expanded_local_pos,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        prompt_bin_mask,
        output_bin_counts,
    ) = data
    num_tokens, vocab_size = logits.shape
    num_vocab_blocks = (vocab_size + block_size - 1) // block_size
    total_tiles = num_tokens * num_vocab_blocks
    tiles_per_worker = (total_tiles + num_workers - 1) // num_workers
    _penalties_kernel[(num_workers,)](
        logits,
        logits.stride(0),
        idx_mapping,
        token_ids,
        expanded_local_pos,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0),
        vocab_size,
        total_tiles,
        tiles_per_worker,
        NUM_VOCAB_BLOCKS=num_vocab_blocks,
        BLOCK_SIZE=block_size,
    )


@pytest.fixture(scope="module", autouse=True)
def _collect_garbage_after_module():
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def _init_triton_device_properties():
    """apply_penalties reads get_vectorcore_num(), which asserts unless device
    properties were initialised. In production that happens once in
    AscendWorker.init_device; tests do not go through the worker, so they
    initialise it themselves, same as every other triton test here."""
    init_device_properties_triton()


def cleanup() -> None:
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


class TestApplyPenalties:
    # make sure the kernel produces the same result as the pytorch implementation
    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
    )
    @pytest.mark.parametrize(
        "num_tokens,num_status,dtype",
        [
            (1, 1, torch.bfloat16),
            (1, 4, torch.float16),
            (4, 1, torch.float16),
            (4, 4, torch.bfloat16),
        ],
    )
    @pytest.mark.parametrize("vocab_size", VOCAB_SIZE)
    @pytest.mark.parametrize("num_speculative_tokens", NUM_SPECULATIVE_TOKENS)
    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("device", DEVICES)
    @torch.inference_mode()
    def test_apply_penalties(self, num_tokens, vocab_size, num_status, num_speculative_tokens, dtype, seed, device):
        (
            logits_triton,
            idx_mapping,
            token_ids,
            expanded_local_pos,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            output_bin_counts,
        ) = create_test_data(
            num_tokens=num_tokens,
            vocab_size=vocab_size,
            num_status=num_status,
            num_speculative_tokens=num_speculative_tokens,
            device=device,
            dtype=dtype,
            seed=seed,
            spec_decode_groups=True,
        )

        logits_pytorch = logits_triton.clone()

        apply_penalties(
            logits_triton,
            idx_mapping,
            token_ids,
            expanded_local_pos,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            output_bin_counts,
        )

        logits_pytorch_result = pytorch_apply_penalties(
            logits_pytorch,
            idx_mapping,
            token_ids,
            expanded_local_pos,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            output_bin_counts,
        )

        atol = DEFAULT_ATOL
        rtol = DEFAULT_RTOL
        if dtype == torch.bfloat16:
            atol = 1e-02
            rtol = 1e-02
        assert torch.allclose(logits_triton, logits_pytorch_result, atol=atol, rtol=rtol)
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
    )
    @torch.inference_mode()
    def test_apply_penalties_permuted_request_groups(self):
        """Grouped draft rows can reference request states in a different order."""
        data = create_test_data(
            num_tokens=4,
            vocab_size=VOCAB_SIZE[0],
            num_status=4,
            num_speculative_tokens=1,
            device=DEVICES[0],
            dtype=torch.bfloat16,
            seed=SEEDS[0],
            spec_decode_groups=True,
        )
        (
            logits,
            idx_mapping,
            token_ids,
            expanded_local_pos,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            output_bin_counts,
        ) = data
        # Keep each two-row group contiguous, with positions [0, 1], while
        # reversing its request-state ID. State-owned arrays stay in ID order.
        idx_mapping.copy_(idx_mapping.new_tensor([1, 1, 0, 0]))
        torch.testing.assert_close(expanded_local_pos, expanded_local_pos.new_tensor([0, 1, 0, 1]), rtol=0, atol=0)
        token_ids.copy_(token_ids.new_tensor([4, 0, 1, 3]))
        repetition_penalty.copy_(repetition_penalty.new_tensor([1.0, 2.0, 1.0, 1.0]))
        frequency_penalty.copy_(frequency_penalty.new_tensor([0.25, 0.75, 0.0, 0.0]))
        presence_penalty.copy_(presence_penalty.new_tensor([0.1, 0.5, 0.0, 0.0]))
        prompt_bin_mask.zero_()
        prompt_bin_mask[0, 0] = 1
        prompt_bin_mask[1, 0] = 1 << 2
        output_bin_counts.zero_()
        output_bin_counts[0, 1] = 2
        output_bin_counts[1, 4] = 3
        logits.fill_(1.0)
        logits[:, :5] = logits.new_tensor([2.0, -2.0, 3.0, -3.0, 1.0])

        expected = pytorch_apply_penalties(logits.clone(), *data[1:])
        apply_penalties(*data)
        torch.testing.assert_close(logits, expected, atol=1e-2, rtol=1e-2)
        cleanup()

    # The test above runs at vocab_size=1000, a single block, so it never
    # exercises the per-block address arithmetic or the masked tail.
    @pytest.mark.parametrize(
        "vocab_size,num_tokens,num_speculative_tokens,dtype",
        # At each vocab boundary, cover all dtype/speculation pairs across both row counts.
        [
            (vocab_size, num_tokens, num_speculative_tokens, dtype)
            for vocab_size in (MULTI_BLOCK_VOCAB[-1], *EXACT_BLOCK_VOCAB)
            for num_tokens, num_speculative_tokens, dtype in (
                (1, 0, torch.bfloat16),
                (1, 3, torch.float32),
                (64, 0, torch.float32),
                (64, 3, torch.bfloat16),
            )
        ],
    )
    @pytest.mark.parametrize("device", DEVICES)
    @torch.inference_mode()
    def test_apply_penalties_multi_vocab_block(self, vocab_size, num_tokens, num_speculative_tokens, dtype, device):
        num_vocab_blocks = (vocab_size + VOCAB_BLOCK_SIZE - 1) // VOCAB_BLOCK_SIZE
        assert num_vocab_blocks > 1, "this test is meant to cover more than one vocab block"
        assert (vocab_size % VOCAB_BLOCK_SIZE != 0) == (vocab_size in MULTI_BLOCK_VOCAB)
        num_status = max(1, num_tokens // (num_speculative_tokens + 1))
        data = create_test_data(
            num_tokens=num_tokens,
            vocab_size=vocab_size,
            num_status=num_status,
            num_speculative_tokens=num_speculative_tokens,
            device=device,
            dtype=dtype,
            seed=SEEDS[0],
            spec_decode_groups=True,
        )
        logits_triton = data[0]
        logits_pytorch = logits_triton.clone()

        apply_penalties(*data)
        expected = pytorch_apply_penalties(logits_pytorch, *data[1:])

        if dtype == torch.float32:
            # fp32 end to end, so the comparison can be tight.
            atol = rtol = 1e-5
        else:
            atol = rtol = 1e-2
        torch.testing.assert_close(logits_triton, expected, atol=atol, rtol=rtol)
        cleanup()

    # Each tile is owned by exactly one worker, so the result must not depend
    # on the count, which apply_penalties takes from get_vectorcore_num().
    # One count per shape of the split: all on one worker, coprime with n so
    # workers start mid-row, aligned to n, and more workers than tiles.
    @pytest.mark.parametrize("vocab_size", [MULTI_BLOCK_VOCAB[-1]])
    @pytest.mark.parametrize("num_tokens", [1, 5, 64])
    @pytest.mark.parametrize("num_speculative_tokens", [0, 3])
    @pytest.mark.parametrize("device", DEVICES)
    @torch.inference_mode()
    def test_apply_penalties_worker_invariance(self, vocab_size, num_tokens, num_speculative_tokens, device):
        n = (vocab_size + VOCAB_BLOCK_SIZE - 1) // VOCAB_BLOCK_SIZE
        assert n > 1, "need more than one vocab block for this to mean anything"

        candidates = sorted({1, 7, n, 100})
        assert len(candidates) > 1, "need at least two worker counts to compare"

        num_status = max(1, num_tokens // (num_speculative_tokens + 1))
        data = create_test_data(
            num_tokens=num_tokens,
            vocab_size=vocab_size,
            num_status=num_status,
            num_speculative_tokens=num_speculative_tokens,
            device=device,
            dtype=torch.float32,
            seed=SEEDS[0],
            penalty_config=PENALTY_CONFIGS["all"],
            spec_decode_groups=True,
        )
        logits = data[0]
        pristine = logits.clone()

        reference = None
        for num_workers in candidates:
            logits.copy_(pristine)
            launch_with_num_workers(data, num_workers)
            torch.npu.synchronize()
            if reference is None:
                reference = logits.clone()
            else:
                assert torch.equal(logits, reference), (
                    f"num_workers={num_workers} differs from num_workers={candidates[0]} "
                    f"(max abs diff {(logits - reference).abs().max().item():.3e})"
                )
        cleanup()

    # Each penalty is a separate branch; "none" must leave logits untouched via
    # the early return. Run every config at 4 blocks and again at 38 with spec
    # decoding, so the per-row skip is also hit inside a multi-row worker.
    @pytest.mark.parametrize("config_name", sorted(PENALTY_CONFIGS) + [MIXED_PENALTY_CONFIG])
    @pytest.mark.parametrize(
        "vocab_size,num_speculative_tokens",
        [(MULTI_BLOCK_VOCAB[0], 0), (MULTI_BLOCK_VOCAB[-1], 3)],
    )
    @pytest.mark.parametrize("device", DEVICES)
    @torch.inference_mode()
    def test_apply_penalties_penalty_configs(self, config_name, vocab_size, num_speculative_tokens, device):
        num_tokens = 32
        data = create_test_data(
            num_tokens=num_tokens,
            vocab_size=vocab_size,
            num_status=max(1, num_tokens // (num_speculative_tokens + 1)),
            num_speculative_tokens=num_speculative_tokens,
            device=device,
            dtype=torch.float32,
            seed=SEEDS[0],
            penalty_config=PENALTY_CONFIGS.get(config_name),
            mixed_penalties=config_name == MIXED_PENALTY_CONFIG,
            spec_decode_groups=True,
        )
        logits_triton = data[0]
        logits_pytorch = logits_triton.clone()

        apply_penalties(*data)
        expected = pytorch_apply_penalties(logits_pytorch, *data[1:])
        torch.testing.assert_close(logits_triton, expected, atol=1e-5, rtol=1e-5)

        if config_name == "none":
            assert torch.equal(logits_triton, logits_pytorch), "no penalty active, logits must be untouched"
        cleanup()

    # make sure the kernel can handle large shapes without crashing
    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
    )
    @pytest.mark.parametrize(
        "num_tokens,vocab_size,num_status,num_speculative_tokens,dtype",
        [
            pytest.param(
                2048,
                155648,
                4,
                3,
                torch.bfloat16,
                id="target_2048x155648",
            ),
        ],
    )
    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("device", DEVICES)
    @torch.inference_mode()
    def test_apply_penalties_capable_with_large_shape(
        self,
        num_tokens,
        vocab_size,
        num_status,
        num_speculative_tokens,
        dtype,
        seed,
        device,
    ):
        (
            logits_triton,
            idx_mapping,
            token_ids,
            expanded_local_pos,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            output_bin_counts,
        ) = create_test_data(
            num_tokens=num_tokens,
            vocab_size=vocab_size,
            num_status=num_status,
            num_speculative_tokens=num_speculative_tokens,
            device=device,
            dtype=dtype,
            seed=seed,
            spec_decode_groups=True,
        )

        apply_penalties(
            logits_triton,
            idx_mapping,
            token_ids,
            expanded_local_pos,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            output_bin_counts,
        )

        # Make asynchronous kernel launch errors fail this test directly.
        torch.npu.synchronize()

        del (
            logits_triton,
            idx_mapping,
            token_ids,
            expanded_local_pos,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            prompt_bin_mask,
            output_bin_counts,
        )
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()
