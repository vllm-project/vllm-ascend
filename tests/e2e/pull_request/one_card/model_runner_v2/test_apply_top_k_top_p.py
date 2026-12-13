# SPDX-License-Identifier: Apache-2.0

import torch

from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p


def test_fp32_top_p_boundary_with_per_row_top_k() -> None:
    # From #25107: the top two tokens have about 0.95 of the top-20 mass.
    # Only the third token at p=0.95 is sensitive to FP32 rounding.
    scores = [0.0, -0.9523125290870667, -2.618126630783081, *range(-30, -47, -1)]
    logits = torch.full((4, 248320), -100.0, dtype=torch.float32)
    logits[:, :20] = torch.tensor(scores, dtype=torch.float32)
    k = torch.tensor([20, 20, 20, 2], dtype=torch.int32, device="npu")
    p = torch.tensor([0.9499, 0.95, 0.9501, 0.9501], dtype=torch.float32, device="npu")

    actual = apply_top_k_top_p(logits.to("npu"), k=k, p=p).cpu()

    # Raising p must admit token 2, unless top-k already excluded it.
    expected = torch.full_like(logits, -torch.inf)
    expected[:, :2] = logits[:, :2]
    expected[2, 2] = logits[2, 2]
    keep_boundary = torch.isfinite(actual[1, 2]).item()
    if keep_boundary:
        expected[1, 2] = logits[1, 2]
    print(f"FP32 top-k=20, top-p=0.95: kept token 2 = {keep_boundary}")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
