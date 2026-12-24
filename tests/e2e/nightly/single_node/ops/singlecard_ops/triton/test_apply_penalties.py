import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.worker.v2.sample.penalties import apply_penalties

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Preserves A2/A3 test scope; A5 nightly validation is outside this PR's verified scope",
)

MAX_NUM_REQS = 64


def torch_apply_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> None:
    """Reference PyTorch oracle matching vLLM GPU apply_penalties semantics."""
    num_tokens, vocab_size = logits.shape
    if num_tokens == 0:
        return
    orig_dtype = logits.dtype
    bit_index = torch.arange(vocab_size, device=logits.device)
    word_idx = bit_index // 32
    bit_shift = bit_index % 32

    for token_idx in range(num_tokens):
        req = int(expanded_idx_mapping[token_idx].item())
        rep = float(repetition_penalty[req].item())
        freq = float(frequency_penalty[req].item())
        presence = float(presence_penalty[req].item())
        if rep == 1.0 and freq == 0.0 and presence == 0.0:
            continue

        pos = int(expanded_local_pos[token_idx].item())
        start_idx = token_idx - pos
        counts = output_bin_counts[req].to(torch.int32).clone()
        for prev_pos in range(pos):
            prev_token = int(token_ids[start_idx + prev_pos + 1].item())
            if 0 <= prev_token < vocab_size:
                counts[prev_token] += 1

        out_mask = counts != 0
        row = logits[token_idx].to(torch.float32)

        if rep != 1.0:
            words = prompt_bin_mask[req][word_idx]
            # Use unsigned-safe shift for bit 31 in signed int32 bitmask.
            prompt_mask = ((words.to(torch.int64) >> bit_shift) & 1) != 0
            scale = torch.where(prompt_mask | out_mask, rep, 1.0)
            row = row * torch.where(row > 0, 1.0 / scale, scale)

        row = row - freq * counts.to(torch.float32)
        row = row - presence * out_mask.to(torch.float32)
        logits[token_idx] = row.to(orig_dtype)


def _make_penalty_inputs(
    idx_mapping: list[int],
    local_pos: list[int],
    vocab_size: int,
    rep_vals: list[float],
    freq_vals: list[float],
    pres_vals: list[float],
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
):
    torch.manual_seed(seed)
    num_tokens = len(idx_mapping)
    num_words = (vocab_size + 31) // 32

    logits = torch.randn(num_tokens, vocab_size, dtype=dtype, device="npu") * 3.0
    if num_tokens > 0 and vocab_size >= 4:
        # Ensure positive, negative, and exact-zero logits are exercised.
        logits[0, 0] = 0.0
        logits[0, 1] = 2.5
        logits[0, 2] = -2.5

    expanded_idx_mapping = torch.tensor(idx_mapping, dtype=torch.int32, device="npu")
    expanded_local_pos = torch.tensor(local_pos, dtype=torch.int32, device="npu")

    # Build token_ids for speculative draft tokens (including duplicates & cross-block tokens).
    token_ids_cpu = torch.zeros(max(1, num_tokens + 2), dtype=torch.int32)
    for t_idx in range(num_tokens):
        pos = local_pos[t_idx]
        if pos > 0:
            start_idx = t_idx - pos
            for prev_pos in range(pos):
                # Mix same-block, duplicate, and cross-block token ids.
                tok = (prev_pos * 4097 + 3) % vocab_size
                if prev_pos == pos - 1 and pos > 1:
                    tok = 3  # force duplicate draft token
                token_ids_cpu[start_idx + prev_pos + 1] = tok
    token_ids = token_ids_cpu.to("npu")

    repetition_penalty = torch.ones(MAX_NUM_REQS, dtype=torch.float32, device="npu")
    frequency_penalty = torch.zeros(MAX_NUM_REQS, dtype=torch.float32, device="npu")
    presence_penalty = torch.zeros(MAX_NUM_REQS, dtype=torch.float32, device="npu")
    for req_id, r, f, p in zip(list(dict.fromkeys(idx_mapping)), rep_vals, freq_vals, pres_vals):
        repetition_penalty[req_id] = r
        frequency_penalty[req_id] = f
        presence_penalty[req_id] = p

    # Include bit-31 set (negative signed int32) to verify bit-31 handling.
    prompt_bin_mask = torch.randint(
        low=-(2**31),
        high=2**31 - 1,
        size=(MAX_NUM_REQS, num_words),
        dtype=torch.int32,
        device="npu",
    )
    output_bin_counts = torch.randint(
        low=0,
        high=4,
        size=(MAX_NUM_REQS, vocab_size),
        dtype=torch.int32,
        device="npu",
    )
    # Zero out most counts so sparse & dense regions are both tested.
    sparse_mask = torch.rand(MAX_NUM_REQS, vocab_size, device="npu") < 0.85
    output_bin_counts = output_bin_counts.masked_fill(sparse_mask, 0)

    return (
        logits,
        expanded_idx_mapping,
        token_ids,
        expanded_local_pos,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        prompt_bin_mask,
        output_bin_counts,
    )


@pytest.mark.parametrize(
    "rep,freq,presence",
    [
        (1.0, 0.0, 0.0),  # all off
        (1.25, 0.0, 0.0),  # rep only
        (1.0, 0.35, 0.0),  # freq only
        (1.0, 0.0, 0.5),  # presence only
        (1.25, 0.35, 0.0),  # rep + freq
        (1.25, 0.0, 0.5),  # rep + presence
        (1.0, 0.35, 0.5),  # freq + presence
        (1.25, 0.35, 0.5),  # all on
    ],
)
@pytest.mark.parametrize("vocab_size", [17, 513, 4097, 32000, 152064, 154880])
def test_apply_penalties_all_combinations(rep: float, freq: float, presence: float, vocab_size: int):
    idx_mapping = [63, 7]
    local_pos = [0, 0]
    inputs = _make_penalty_inputs(
        idx_mapping,
        local_pos,
        vocab_size,
        rep_vals=[rep, rep],
        freq_vals=[freq, freq],
        pres_vals=[presence, presence],
        dtype=torch.float32,
    )
    logits = inputs[0]
    ref_logits = logits.clone()

    apply_penalties(*inputs)
    torch_apply_penalties(ref_logits, *inputs[1:])

    max_diff = (logits - ref_logits).abs().max().item()
    assert max_diff <= 1e-5, f"max_diff={max_diff} exceeded 1e-5 for ({rep}, {freq}, {presence}), vocab={vocab_size}"


@pytest.mark.parametrize("num_tokens", [0, 1, 2, 4, 8, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_apply_penalties_batch_and_dtypes(num_tokens: int, dtype: torch.dtype):
    idx_mapping = [i % MAX_NUM_REQS for i in range(num_tokens)]
    local_pos = [0] * num_tokens
    unique_reqs = list(dict.fromkeys(idx_mapping))
    rep_vals = [1.2 if i % 2 == 0 else 1.0 for i in range(len(unique_reqs))]
    freq_vals = [0.3 if i % 3 == 0 else 0.0 for i in range(len(unique_reqs))]
    pres_vals = [0.4 if i % 2 == 1 else 0.0 for i in range(len(unique_reqs))]

    inputs = _make_penalty_inputs(
        idx_mapping,
        local_pos,
        vocab_size=32000,
        rep_vals=rep_vals,
        freq_vals=freq_vals,
        pres_vals=pres_vals,
        dtype=dtype,
        seed=123,
    )
    logits = inputs[0]
    ref_logits = logits.clone()

    apply_penalties(*inputs)
    torch_apply_penalties(ref_logits, *inputs[1:])

    if num_tokens == 0:
        assert logits.shape == (0, 32000)
        return

    atol = 1e-5 if dtype == torch.float32 else 5e-2
    rtol = 1e-5 if dtype == torch.float32 else 5e-2
    torch.testing.assert_close(logits, ref_logits, atol=atol, rtol=rtol)


@pytest.mark.parametrize("pos_max", [1, 3, 7])
def test_apply_penalties_speculative_draft_positions(pos_max: int):
    # Two requests with speculative draft sequences of length pos_max + 1.
    idx_mapping = [5] * (pos_max + 1) + [12] * (pos_max + 1)
    local_pos = list(range(pos_max + 1)) + list(range(pos_max + 1))

    inputs = _make_penalty_inputs(
        idx_mapping,
        local_pos,
        vocab_size=152064,
        rep_vals=[1.3, 1.15],
        freq_vals=[0.4, 0.0],
        pres_vals=[0.2, 0.6],
        dtype=torch.float32,
        seed=99,
    )
    logits = inputs[0]
    ref_logits = logits.clone()

    apply_penalties(*inputs)
    torch_apply_penalties(ref_logits, *inputs[1:])

    max_diff = (logits - ref_logits).abs().max().item()
    assert max_diff <= 1e-5, f"Speculative draft max_diff={max_diff} exceeded 1e-5 for pos_max={pos_max}"


def test_apply_penalties_legacy_fallback_parity(monkeypatch):
    inputs = _make_penalty_inputs(
        idx_mapping=[3, 3, 3, 9],
        local_pos=[0, 1, 2, 0],
        vocab_size=154880,
        rep_vals=[1.2, 1.0],
        freq_vals=[0.25, 0.5],
        pres_vals=[0.1, 0.0],
        dtype=torch.float32,
        seed=7,
    )
    opt_logits = inputs[0].clone()
    leg_logits = inputs[0].clone()

    monkeypatch.delenv("VLLM_ASCEND_DISABLE_PENALTIES_OPT", raising=False)
    apply_penalties(opt_logits, *inputs[1:])

    monkeypatch.setenv("VLLM_ASCEND_DISABLE_PENALTIES_OPT", "1")
    apply_penalties(leg_logits, *inputs[1:])

    max_diff = (opt_logits - leg_logits).abs().max().item()
    assert max_diff <= 1e-5, f"Optimized vs legacy fallback max_diff={max_diff} exceeded 1e-5"
