# SPDX-License-Identifier: Apache-2.0
"""Distributed CPU regression for the two middle loop stages."""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_ascend.models.glm54.pingpong import PingPong


def _reference(x, lengths, topk):
    # Serial, unrolled reference without the route, callbacks or distributed state.
    expected = torch.zeros_like(x)
    start = 0
    for slot, n in enumerate(lengths):
        anchor = x[start : start + n]
        bias = torch.arange(n, dtype=torch.int32) + slot * 7 + topk - 1 if topk else torch.zeros(n, dtype=torch.int32)
        first = anchor + 1
        candidate = 2 * first + (first + 2) + bias[:, None].to(x.dtype)
        middle = anchor + (candidate - anchor) * 0.25
        second = middle + 2
        candidate = 2 * second + (second + 3) + bias[:, None].to(x.dtype)
        expected[start : start + n] = middle + (candidate - middle) * 0.75
        start += n
    return expected


def _step(pp, stage, lane, lengths, interleave, topk, dtype):
    route = PingPong(pp, topk=topk)
    x = torch.arange((sum(lengths) + 2) * 4, dtype=torch.float32).view(-1, 4).to(dtype) + lane * 32
    if stage == 0:
        dist.send(x, dst=pp.ranks[1], group=pp.device_group)
        return
    if stage == 3:
        output = torch.empty_like(x)
        dist.recv(output, src=pp.ranks[2], group=pp.device_group)
        torch.testing.assert_close(output, _reference(x, lengths, topk), rtol=0, atol=0)
        return

    template = torch.full_like(x, float("nan"))
    if stage == 1:
        dist.recv(template, src=pp.ranks[0], group=pp.device_group)
    # All slots reuse the same scratch, as a graph replay might. The two
    # output views are strided and the callback mutates the original input.
    scratch = x.new_empty((max(lengths), 8))
    top = torch.empty((max(lengths), topk), dtype=torch.int32)
    saved = {}
    visits = []

    def run_pass(slot, cycle, h, residual, indices):
        visits.append((slot, cycle))
        n = lengths[slot]
        assert h.shape == (n, 4)
        if stage == 1:
            assert residual is None and indices is None
            h.add_(cycle + 1)
            a, b = scratch[:n, ::2], scratch[:n, 1::2]
            a.copy_(h)
            b.copy_(h + (cycle + 2))
            if cycle == 0 and topk:
                base = torch.arange(n, dtype=torch.int32)[:, None] + slot * 7
                top[:n].copy_(base + torch.arange(topk, dtype=torch.int32))
                return a, b, top[:n]
            return a, b, None

        assert residual is not None
        if cycle == 0:
            if topk:
                assert indices is not None and indices.dtype == torch.int32
                check = torch.arange(n, dtype=torch.int32)[:, None] + slot * 7 + torch.arange(topk, dtype=torch.int32)
                torch.testing.assert_close(indices, check)
                saved[slot] = indices[:, -1:].clone()
            else:
                assert indices is None
                saved[slot] = torch.zeros((n, 1), dtype=torch.int32)
            bias = saved[slot]
        else:
            assert indices is None
            bias = saved.pop(slot)
        return 2 * h + residual + bias.to(h.dtype), None, None

    def gate(cycle, anchor, candidate):
        assert stage == 2
        out = scratch[: len(anchor), :4]
        return out.copy_(anchor + (candidate - anchor) * (0.25, 0.75)[cycle])

    output = route.run(template, lengths, run_pass, gate, interleave=interleave)
    expected_order = [(0, 0), (0, 1)]
    if len(lengths) > 1:
        expected_order = [(0, 0), (1, 0), (0, 1), (1, 1)] if interleave else [(0, 0), (0, 1), (1, 0), (1, 1)]
    if len(lengths) > 2:
        expected_order.extend([(2, 0), (2, 1)])
    assert visits == expected_order and not saved
    if stage == 1:
        assert output is template
        torch.testing.assert_close(output, x, rtol=0, atol=0)
    else:
        dist.send(output, dst=pp.ranks[3], group=pp.device_group)


def _worker(rank, tp, rendezvous):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=60)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4 * tp, timeout=timeout)
    try:
        stage, lane = divmod(rank, tp)
        for i in range(tp):
            ranks = list(range(i, 4 * tp, tp))
            group = dist.new_group(ranks, backend="gloo", timeout=timeout)
            if i == lane:
                pp = SimpleNamespace(ranks=ranks, device_group=group)
        for interleave in (False, True):
            for lengths, topk, dtype in (
                ([3, 5], 4, torch.float32),
                ([129, 1], 4, torch.bfloat16),
                ([1], 0, torch.bfloat16),
                ([3, 2, 1], 0, torch.float32),
            ):
                _step(pp, stage, lane, lengths, interleave, topk, dtype)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestPingPong(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "Gloo backend required")
    def test_pp4_tp2(self):
        with tempfile.TemporaryDirectory() as temp:
            rendezvous = (Path(temp).resolve() / "store").as_uri()
            mp.spawn(_worker, args=(2, rendezvous), nprocs=8, join=True)


if __name__ == "__main__":
    unittest.main()
