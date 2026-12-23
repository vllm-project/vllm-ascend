# SPDX-License-Identifier: Apache-2.0
"""Check the shared arch35 sparse FlashDecode kernel's zero-denominator guards."""

from pathlib import Path

import pytest
import regex as re
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "kernel_path,guard_patterns",
    [
        (
            "csrc/attention/common/op_kernel/arch35/vf/vf_flash_decode_arch35.h",
            [
                (r"Compare<float, CMPMODE::NE>\(pregNonZero2?, vregLseSum2?,", 4),
                (r"Select<T>\(vregLseSum2?, vregLseSum2?, vregOne,", 4),
            ],
        ),
    ],
)
def test_sparse_flashdecode_zero_valid_kv_denominator_guards(kernel_path, guard_patterns):
    # Zero-valid-KV rows have a zero softmax denominator and a zero numerator.
    # The CPU-side contract is that a zero denominator is replaced by 1.0, so
    # the merged row is 0 rather than 0 / 0 = NaN, while non-zero rows divide
    # as before. The source assertions pin that guard to the four split-merge
    # denominators in the shared arch35 kernel, which cannot run on CPU.
    numerator = torch.tensor([0.0, 1.0])
    denominator = torch.tensor([0.0, 2.0])
    guarded = torch.where(denominator != 0, denominator, torch.ones_like(denominator))
    merged = numerator / guarded
    assert torch.isfinite(merged).all()
    torch.testing.assert_close(merged, torch.tensor([0.0, 0.5]))

    source = (REPO_ROOT / kernel_path).read_text(encoding="utf-8")
    for pattern, expected_count in guard_patterns:
        assert len(re.findall(pattern, source)) == expected_count, (
            f"Zero-valid-KV denominator guard missing or duplicated in {kernel_path}: {pattern}"
        )
