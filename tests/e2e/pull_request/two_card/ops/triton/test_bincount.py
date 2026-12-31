import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.worker.v2.sample.penalties import bincount

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Preserves A2/A3 test scope; A5 nightly validation is outside this PR's verified scope",
)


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


def test_bincount_all_flag_byte_patterns():
    # Exercise all 16 combinations of four flag bytes in every nibble position,
    # including bit31, followed by one valid bit in a partially filled word.
    vocab_size = 16 * 32 + 1
    prompt_ids = [word * 32 + bit for word in range(16) for bit in range(32) if word & (1 << (bit % 4))]
    prompt_ids.append(vocab_size - 1)
    tokens = torch.tensor([prompt_ids] * 3, dtype=torch.int32)
    length = len(prompt_ids)
    _assert_bincount_case([2], [0, 0, length], [0, 0, length], vocab_size, tokens=tokens)
