import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.worker.v2.sample.penalties import bincount

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Preserves A2/A3 test scope; A5 nightly validation is outside this PR's verified scope",
)

MAX_NUM_REQS = 64


def torch_bincount(mapping, tokens, prompt_len, prefill_len, prompt_bin_mask, output_bin_counts):
    # Keep the independent oracle on CPU to avoid one NPU synchronization per token.
    request_ids = mapping.cpu().tolist()
    tokens, prompt_len, prefill_len = [tensor.cpu() for tensor in (tokens, prompt_len, prefill_len)]
    masks, counts = prompt_bin_mask.cpu(), output_bin_counts.cpu()
    for req in set(request_ids):
        prompt_ids = tokens[req, : prompt_len[req]].unique().long()
        packed = torch.zeros(masks.shape[1], dtype=torch.int64)
        packed.scatter_add_(0, prompt_ids // 32, 1 << (prompt_ids % 32))
        masks[req] = packed.to(torch.int32)
        counts[req] = torch.bincount(
            tokens[req, prompt_len[req] : prefill_len[req]].long(), minlength=counts.shape[1]
        ) * request_ids.count(req)
    prompt_bin_mask.copy_(masks)
    output_bin_counts.copy_(counts)


def _make_inputs(idx_mapping, prompt_tokens, output_tokens, vocab_size, seed=42):
    """Build kernel inputs; token ids are drawn over the whole vocabulary."""
    torch.manual_seed(seed)
    max_model_len = prompt_tokens + output_tokens + 1
    expanded_idx_mapping = torch.tensor(idx_mapping, dtype=torch.int32).npu()
    all_token_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(MAX_NUM_REQS, max_model_len),
        dtype=torch.int32,
    ).npu()
    prompt_len = torch.full((MAX_NUM_REQS,), prompt_tokens, dtype=torch.int32).npu()
    prefill_len = torch.full((MAX_NUM_REQS,), prompt_tokens + output_tokens, dtype=torch.int32).npu()
    num_words = (vocab_size + 31) // 32
    return expanded_idx_mapping, all_token_ids, prompt_len, prefill_len, num_words


@pytest.mark.parametrize(
    "idx_mapping, prompt_tokens, output_tokens",
    [
        # Single request placed at the end of the batch: token_idx 0 must not be
        # confused with req_state_idx 63 anywhere in the kernels.
        ([63], 8, 4),
        # Several requests in a scrambled, non-contiguous order.
        ([63, 7, 31, 2], 2048, 32),
        # Prompt spanning several BLOCK_SIZE=1024 blocks.
        ([17], 4096, 16),
        # No generated tokens yet, so output_bin_counts must stay all zero.
        ([40, 9], 1024, 0),
    ],
)
@pytest.mark.parametrize(
    "vocab_size",
    [
        151936,  # divisible by 32
        151000,  # not divisible by 32: exercises the tail-word masking
        5121,  # small and not divisible by 32
    ],
)
def test_bincount(idx_mapping, prompt_tokens, output_tokens, vocab_size):
    """The packed prompt bitmask and the output token counts must match torch."""
    expanded_idx_mapping, all_token_ids, prompt_len, prefill_len, num_words = _make_inputs(
        idx_mapping, prompt_tokens, output_tokens, vocab_size
    )

    # Poison the outputs so a row or word that is never written is caught
    # instead of silently matching a zero-initialised reference.
    prompt_bin_mask = torch.full((MAX_NUM_REQS, num_words), -1, dtype=torch.int32).npu()
    output_bin_counts = torch.full((MAX_NUM_REQS, vocab_size), -1, dtype=torch.int32).npu()
    ref_prompt_bin_mask = torch.full((MAX_NUM_REQS, num_words), -1, dtype=torch.int32).npu()
    ref_output_bin_counts = torch.full((MAX_NUM_REQS, vocab_size), -1, dtype=torch.int32).npu()

    bincount(
        expanded_idx_mapping,
        all_token_ids,
        prompt_len,
        prefill_len,
        prompt_bin_mask,
        output_bin_counts,
        prompt_tokens + output_tokens,
    )

    torch_bincount(
        expanded_idx_mapping,
        all_token_ids,
        prompt_len,
        prefill_len,
        ref_prompt_bin_mask,
        ref_output_bin_counts,
    )

    touched = expanded_idx_mapping.long()
    assert torch.equal(prompt_bin_mask[touched], ref_prompt_bin_mask[touched]), (
        f"prompt_bin_mask differs from torch reference for rows {idx_mapping} at vocab_size={vocab_size}"
    )
    assert torch.equal(output_bin_counts[touched], ref_output_bin_counts[touched]), (
        f"output_bin_counts differs from torch reference for rows {idx_mapping}"
    )
    # Rows outside expanded_idx_mapping must be left untouched.
    untouched = torch.ones(MAX_NUM_REQS, dtype=torch.bool)
    untouched[torch.tensor(idx_mapping)] = False
    untouched = untouched.npu()
    assert torch.all(prompt_bin_mask[untouched] == -1), "bincount wrote outside expanded_idx_mapping"
    assert torch.all(output_bin_counts[untouched] == -1), "bincount wrote outside expanded_idx_mapping"


def _assert_bincount_case(request_ids, prompts, prefills, vocab_size, dtype=torch.int32, tokens=None):
    rows = len(prompts)
    width = max(max(prompts), max(prefills), 1)
    if tokens is None:
        generator = torch.Generator().manual_seed(71)
        tokens = torch.randint(vocab_size, (rows, width + 7), generator=generator, dtype=dtype)[:, :width]
    mapping = torch.tensor(request_ids, dtype=dtype)
    prompt = torch.tensor(prompts, dtype=torch.int32)
    prefill = torch.tensor(prefills, dtype=torch.int32)
    words = (vocab_size + 31) // 32
    masks = torch.full((rows, words + 5), -12345, dtype=torch.int32)
    counts = torch.full((rows, vocab_size + 9), -12345, dtype=torch.int32)
    expected_masks, expected_counts = masks.clone(), counts.clone()
    torch_bincount(mapping, tokens, prompt, prefill, expected_masks[:, 1:-4], expected_counts[:, 2:-7])

    device_tokens = torch.empty_strided(tokens.shape, tokens.stride(), dtype=dtype, device="npu")
    device_tokens.copy_(tokens)
    device_mapping, device_prompt, device_prefill = [tensor.npu() for tensor in (mapping, prompt, prefill)]
    device_masks, device_counts = masks.npu(), counts.npu()
    bincount(
        device_mapping,
        device_tokens,
        device_prompt,
        device_prefill,
        device_masks[:, 1:-4],
        device_counts[:, 2:-7],
        max(prefills),
    )
    torch.testing.assert_close(device_masks.cpu(), expected_masks, rtol=0, atol=0)
    torch.testing.assert_close(device_counts.cpu(), expected_counts, rtol=0, atol=0)
    for actual, expected in [
        (device_tokens, tokens),
        (device_mapping, mapping),
        (device_prompt, prompt),
        (device_prefill, prefill),
    ]:
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("vocab_size", [1, 33, 4097, 151000])
def test_bincount_ragged_strides(dtype, vocab_size):
    _assert_bincount_case([3, 0, 2], [1025, 0, 31, 2049], [1058, 0, 1024, 2050], vocab_size, dtype)


def test_bincount_all_flag_byte_patterns():
    # Exercise all 16 combinations of four flag bytes in every nibble position,
    # including bit31, followed by one valid bit in a partially filled word.
    vocab_size = 16 * 32 + 1
    prompt_ids = [word * 32 + bit for word in range(16) for bit in range(32) if word & (1 << (bit % 4))]
    prompt_ids.append(vocab_size - 1)
    tokens = torch.tensor([prompt_ids] * 3, dtype=torch.int32)
    length = len(prompt_ids)
    _assert_bincount_case([2], [0, 0, length], [0, 0, length], vocab_size, tokens=tokens)
