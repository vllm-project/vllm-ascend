# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run before compiling the NPU extension to check the graph input contract."""

import torch
from decode_mx_attention import pad_verify


def main():
    for batch in (1, 6, 27, 35):
        for live in range(batch + 1):
            offsets = torch.arange(batch + 1, dtype=torch.int32) * 6
            cu = offsets.clamp(max=6 * live)
            lens = torch.arange(131072, 131072 + batch, dtype=torch.int32)
            lens[live:] = 1
            original = cu.clone(), lens.clone()
            cache = {}
            fixed, safe = pad_verify(cache, cu, lens, batch * 6)
            torch.testing.assert_close(fixed, offsets)
            torch.testing.assert_close(safe[:live], lens[:live])
            torch.testing.assert_close(safe[live:], torch.full_like(lens[live:], 6))
            torch.testing.assert_close((cu, lens), original)
            assert pad_verify(cache, cu, lens, batch * 6)[0] is fixed


if __name__ == "__main__":
    main()
