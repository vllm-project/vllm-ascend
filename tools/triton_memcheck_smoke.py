# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit opt-in memcheck controls; the negative control intentionally reads OOB."""

import argparse

import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import tl, triton


@triton.jit
def memcheck_copy_control(X, Y, N: tl.constexpr, BAD: tl.constexpr):
    offsets = tl.arange(0, 1024)
    if BAD:
        offsets = offsets - 10
    values = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + tl.arange(0, 1024), values, tl.arange(0, 1024) < N)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-of-bounds", action="store_true", help="Expect the memcheck runner to FAIL")
    args = parser.parse_args()
    # A tail-sized valid case exercises masked access, which failed with the old ABI.
    size = 1024 if args.out_of_bounds else 7
    reference = torch.arange(size, dtype=torch.float32)
    source = reference.npu()
    output = torch.empty_like(source)
    memcheck_copy_control[(1,)](source, output, size, args.out_of_bounds)
    torch.npu.synchronize()
    if not args.out_of_bounds:
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
    print("Control completed and synchronized")


if __name__ == "__main__":
    main()
