import random

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.worker.v2.sample.logprob import compute_token_logprobs


def torch_compute_token_logprobs(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Pure PyTorch reference implementation of topk log softmax.

    Computes log_softmax for the entire logits tensor, then gathers
    the values at the specified token_ids positions.

    Args:
        logits: Tensor of shape (batch_size, vocab_size) containing the logits.
        token_ids: Tensor of shape (batch_size, topk) containing the token indices.

    Returns:
        Tensor of shape (batch_size, topk) containing log probabilities.
    """
    # Compute log_softmax along the vocab dimension
    # log_softmax(x) = x - log(sum(exp(x))) = x - max(x) - log(sum(exp(x - max(x))))
    log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)

    # Gather the log probabilities at the specified token positions
    token_ids = token_ids.to(torch.int64)
    result = torch.gather(log_probs, dim=1, index=token_ids)

    return result.to(torch.float32)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("layout", ["broadcast", "strided"])
def test_prompt_scoring_token_id_row_stride(layout):
    """Fixed-token prompt scoring expands one ID row across multiple logits."""
    torch.manual_seed(42)
    logits = torch.randn((4, 32000), dtype=torch.float32, device="npu")
    if layout == "broadcast":
        token_ids = torch.tensor([[1, 17, 123, 4095, 31999]], dtype=torch.int64, device="npu").expand(4, -1)
        assert token_ids.stride(0) == 0
    else:
        token_ids = torch.randint(0, 32000, (4, 8), dtype=torch.int64, device="npu")[:, :5]
        assert token_ids.stride(0) == 8
    actual = compute_token_logprobs(logits, token_ids)
    expected = torch_compute_token_logprobs(logits, token_ids)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)


# Common vocab sizes from mainstream models
VOCAB_SIZES = [
    32000,  # LLaMA / LLaMA2 / Mistral
    50257,  # GPT-2
    65024,  # ChatGLM
    128256,  # LLaMA3
    151936,  # Qwen2
]

# Different topk values to test
TOPK_VALUES = [1, 2, 5, 10, 32, 64]


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "batch_size, vocab_size, topk",
    [(random.randint(1, 64), vocab_size, topk) for vocab_size in VOCAB_SIZES for topk in TOPK_VALUES],
)
def test_topk_log_softmax_kernel(batch_size, vocab_size, topk):
    """
    Test the Triton _topk_log_softmax_kernel against a pure PyTorch reference.

    The kernel computes log_softmax and gathers values at specified token positions.

    Args:
        batch_size: Number of requests (rows) in the logits tensor.
        vocab_size: Vocabulary size (columns) in the logits tensor.
        topk: Number of token positions to compute log probabilities for.
    """
    torch.manual_seed(42)

    device = "npu"

    # Build input tensors
    logits = torch.randn((batch_size, vocab_size), dtype=torch.float32, device=device)

    # Generate random token indices within vocab_size
    token_ids = torch.randint(0, vocab_size, (batch_size, topk), dtype=torch.int64, device=device)

    # ========== Run Triton kernel ==========
    logprobs_triton = compute_token_logprobs(logits, token_ids)

    # ========== Run PyTorch reference ==========
    logprobs_ref = torch_compute_token_logprobs(logits, token_ids)

    # ========== Verify results ==========
    max_diff = torch.max(torch.abs(logprobs_triton - logprobs_ref)).item()
    mean_diff = torch.mean(torch.abs(logprobs_triton - logprobs_ref)).item()

    assert torch.allclose(logprobs_triton, logprobs_ref, atol=1e-4, rtol=1e-5), (
        f"Triton topk_log_softmax kernel output differs from torch reference.\n"
        f"batch_size={batch_size}, vocab_size={vocab_size}, topk={topk}\n"
        f"Max diff: {max_diff}\n"
        f"Mean diff: {mean_diff}"
    )


if __name__ == "__main__":
    # Run a quick sanity check
    print("Running quick sanity check...")

    device = "npu"
    print(f"Using device: {device}")

    torch.manual_seed(42)

    batch_size = 4
    vocab_size = 32000
    topk = 5

    logits = torch.randn((batch_size, vocab_size), dtype=torch.float32, device=device)
    token_ids = torch.randint(0, vocab_size, (batch_size, topk), dtype=torch.int64, device=device)

    logprobs_triton = compute_token_logprobs(logits, token_ids)
    logprobs_ref = torch_compute_token_logprobs(logits, token_ids)

    max_diff = torch.max(torch.abs(logprobs_triton - logprobs_ref)).item()
    mean_diff = torch.mean(torch.abs(logprobs_triton - logprobs_ref)).item()

    print(f"Max diff: {max_diff}")
    print(f"Mean diff: {mean_diff}")
    print(f"All close (atol=1e-4): {torch.allclose(logprobs_triton, logprobs_ref, atol=1e-4, rtol=1e-5)}")

    print("\nTriton output (first row):", logprobs_triton[0])
    print("PyTorch output (first row):", logprobs_ref[0])

    print("\nSanity check passed!")
