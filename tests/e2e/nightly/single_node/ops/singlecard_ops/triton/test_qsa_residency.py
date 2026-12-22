# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native HiSparse C8 refill checks on mapped Host memory, including graph replay."""

import pytest
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.ops.triton.qwen4_exp.qsa_residency import qsa_refill_groups, qsa_refill_pages

pytestmark = pytest.mark.skipif(not is_950(), reason="requires A5 mapped Host access")


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("prefill,offload", [(False, False), (True, False), (True, True)])
def test_qsa_refill_native_hma(prefill, capture, offload):
    host = allocate_mapped_host((7, 128, 544), torch.int8)
    registration = host._hisparse_registration
    graph = None
    mapped = None
    try:
        mapped = torch.ops._C_ascend.hisparse_mapped_host_view(host, registration.address_of(host)).view(torch.uint8)
        rng = torch.Generator().manual_seed(813)
        backing = torch.empty((8, 147968), dtype=torch.uint8, device="npu")
        device = backing[:, 69632 : 2 * 69632].view(-1, 128, 544)
        h_pages = torch.tensor([[1, 2, 6, 0, 1], [1, 4, 3, -1, 1]], dtype=torch.int32)
        d_pages = torch.tensor([[1, 3, 6, -1, 1], [1, 7, 2, 4, 1]], dtype=torch.int32)
        src = h_pages.npu()
        dst = d_pages.npu()
        # Requests are permuted, MTP rows overlap and row 6 is padding.
        reqs = torch.tensor([1, 1, 1, 0, 0, 0, -1], dtype=torch.int32)
        ids = reqs.npu()
        li = torch.full((7, 515), -1, dtype=torch.int32)
        li[:, :6] = torch.tensor([0, 67, 32, 32, 96, 128])
        li[1, 6] = 33
        li[4, 3] = 63
        li[-1, 6] = 45
        li[2, -3:] = torch.tensor([380, 381, 382])
        li[5, -3:] = torch.tensor([-1, 128, 129])
        compact = torch.empty((7, 520), device="npu", dtype=torch.int32)[:, :515]
        compact.copy_(li)
        scale_bytes = torch.arange(256, dtype=torch.uint8)
        scales = scale_bytes.npu().view(torch.float8_e8m0fnu)
        stats = torch.zeros(4, device="npu", dtype=torch.int64)

        def forward():
            if prefill:
                qsa_refill_pages(mapped, device, src, dst, 1, 4, stats, offload=offload)
            else:
                qsa_refill_groups(mapped, device, src, dst, compact, ids, 1, 4, stats, scales)

        forward()
        torch.npu.synchronize()
        if capture:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward()
        for scenario in ("valid", "empty", "missing", "out_of_range", "valid"):
            empty = scenario == "empty"
            host.random_(-128, 128, generator=rng)
            source_ids = h_pages.clone()
            target_ids = d_pages.clone()
            selected = li.clone()
            if empty:
                source_ids.fill_(-1)
                selected.fill_(-1)
            elif scenario == "valid":
                selected[:, 4] = -1
            elif scenario == "out_of_range":
                source_ids[1, 3] = host.shape[0]
                target_ids[0, 3] = device.shape[0]
            src.copy_(source_ids)
            dst.copy_(target_ids)
            compact.copy_(selected)
            expected = torch.full(backing.shape, 199, dtype=torch.uint8)
            if offload:
                expected.random_(0, 256, generator=rng)
            backing.copy_(expected)
            payload = host.view(torch.uint8).flatten(1).clone()
            stats.fill_(11)
            if graph is None:
                forward()
            else:
                graph.replay()
            torch.npu.synchronize()
            pages = expected[:, 69632 : 2 * 69632]
            groups = 0
            transferred = 0
            offloaded = 0
            if not empty and prefill:
                for source, target in ((2, 3), (6, 6), (4, 7), (3, 2)):
                    if offload:
                        payload[source, :67584].copy_(pages[target, :67584])
                        offloaded += 67584
                    else:
                        pages[target, :67584].copy_(payload[source, :67584])
                        groups += 32
                        transferred += 67584
            elif not empty:
                for source, target, offsets in ((2, 3, (0, 31)), (6, 6, (3,)), (4, 7, (0, 1)), (3, 2, (3, 31))):
                    pages[target, 66560:67584].copy_(scale_bytes.repeat_interleave(2).repeat(2))
                    for group in offsets:
                        for base, size in ((0, 1024), (32768, 1024), (65536, 32)):
                            begin = base + group * size
                            pages[target, begin : begin + size].copy_(payload[source, begin : begin + size])
                            transferred += size
                        groups += 1
            # All three rows of each request select group 96 in a missing
            # page. One Host and one device mapping are missing. Prefill
            # intentionally skips masked pages but must reject positive OOB IDs.
            invalid = 2 if scenario == "out_of_range" or (scenario == "missing" and not prefill) else 0
            expected_stats = torch.tensor([11 + groups, 11 + transferred, 11 + offloaded, 11 + invalid])
            torch.testing.assert_close(stats.cpu(), expected_stats)
            torch.testing.assert_close(backing.cpu(), expected, atol=0, rtol=0)
            torch.testing.assert_close(host.view(torch.uint8).flatten(1), payload, atol=0, rtol=0)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        mapped = None
        registration.close()
