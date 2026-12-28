# SPDX-License-Identifier: Apache-2.0
"""Exercise all rejection lengths, block boundaries and DSpark anchor conventions."""

from types import SimpleNamespace

import torch

from vllm_ascend.models.deepseek_v41.low_latency.prepare import prepare_single_request


def test_seven(device="cpu"):
    def buf(n, dtype=torch.long):
        return torch.full((n,), -7, device=device, dtype=dtype)

    def vec(*values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    def slot(pos):
        if pos >= 16 or pos // 4 == 2:
            return -1
        return [5, 7, 0, 2][pos // 4] * 8 + pos % 4

    for anchor in (True, False):
        for rejected in range(9):
            for sampled in (False, True):
                width = 7 if anchor else 8
                batch = SimpleNamespace(
                    num_reqs=1,
                    num_scheduled_tokens=[8],
                    positions=torch.arange(6, 14, device=device),
                    query_start_loc=vec(0, 8),
                    idx_mapping=vec(1),
                )
                out = SimpleNamespace(
                    input_ids=buf(10, torch.int32),
                    positions=buf(10),
                    query_start_loc=buf(3, torch.int32),
                    seq_lens=buf(2, torch.int32),
                )
                qs, cp, cs, si, sp, sm = [buf(n) for n in (10, 8, 8, 14, 14, 14)]
                temp, seeds = buf(2, torch.float32), buf(2)
                prepare_single_request(
                    out,
                    qs,
                    cp,
                    cs,
                    si,
                    sp,
                    sm,
                    temp,
                    seeds,
                    batch,
                    vec(int(sampled)),
                    vec(rejected),
                    vec(101, 102).long().view(2, 1),
                    vec(201, 202),
                    vec(1, 2).float(),
                    vec(43, 44).long(),
                    vec(5, 7, 0, 2).view(1, 4),
                    4,
                    8,
                    0,
                    1,
                    1,
                    77,
                    width,
                    7,
                    2,
                    10,
                    16,
                    anchor,
                    1,
                )
                start = 14 - rejected
                assert cp.tolist() == list(range(6, start)) + [0] * rejected
                assert cs.tolist() == [slot(p) for p in range(6, start)] + [-1] * rejected
                assert qs.tolist() == [slot(p) for p in range(start, start + width)] + [-1] * (10 - width)
                assert out.positions[:width].tolist() == [min(15, start + i) for i in range(width)]
                assert out.input_ids[:width].tolist() == [102 if sampled else 202] + [77] * (width - 1)
                assert out.query_start_loc.tolist() == [0, width, width]
                assert out.seq_lens.tolist() == [min(start + width, 16), 0]
                assert si.tolist() == [i + int(not anchor) for i in range(7)] + [0] * 7
                assert sp.tolist() == list(range(start + 1, start + 8)) + [0] * 7
                assert sm.tolist() == [1] * 7 + [-1] * 7
                assert temp.tolist() == [-7, 2] and seeds.tolist() == [-7, 44]
