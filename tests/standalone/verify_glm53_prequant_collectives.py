# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""EP8/EP16 Gloo wire and return check; this does not execute NPU MC2."""

import argparse
import json
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_glm53_prequant_transport import FP4, load_transport, make_item, oracle, payload


def worker(rank, rendezvous, ep_size):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + rendezvous, rank=rank, world_size=ep_size, timeout=timedelta(seconds=60)
    )
    domain, lane = divmod(rank, 4)
    domains = ep_size // 4
    link = None
    for index in range(4):
        group = dist.new_group(list(range(index, ep_size, 4)), backend="gloo")
        if index == lane:
            link = group
    groups = SimpleNamespace(ep_size=ep_size, domains=domains, domain=domain, lane=lane, link=link)
    transport = load_transport()
    transport["dist"] = dist
    npu = SimpleNamespace(float4_e2m1fn_x2=FP4)
    sys.modules["torch_npu"] = npu
    checked = 0
    for rows in (1, 12, 96):
        for case in ("mixed", "padding", "inactive"):
            item = make_item(rows, rank, case)

            def quantize(x, *, dst_type, round_mode):
                assert dst_type is FP4 and round_mode == "round"
                q, scales = payload(x)
                return q, scales.reshape(x.shape[0], -1, 2)

            npu.npu_dynamic_mx_quant = quantize
            current = transport["EPDomainTransport"](groups, rows, 6144, 8, 256, "cpu")
            q, scales, ids, weights = current.prepare(
                item.hidden_states, item.topk_ids, item.topk_weights, item.routing.mc2_mask
            )
            expected = [oracle(make_item(rows, source, case), domain, domains) for source in range(lane, ep_size, 4)]
            for actual, index in ((q, 0), (scales.view(torch.uint8), 1), (ids, 2), (weights, 3)):
                assert torch.equal(actual, torch.cat([entry[index] for entry in expected]))
            assert current.send.shape == ((domains - 1) * rows, 832)
            base = (torch.arange(domains * rows) % 17 + 1).reshape(-1, 1).expand(-1, 6144).to(torch.bfloat16)
            output = current.finish(base * (domain + 1))
            assert torch.equal(output, (base * sum(range(1, domains + 1))).chunk(domains)[domain])
            checked += 1
    count = torch.tensor(checked, dtype=torch.int64)
    dist.all_reduce(count)
    if rank == 0:
        print(
            json.dumps(
                {
                    "backend": "gloo",
                    "ranks": ep_size,
                    "domains": domains,
                    "cases": int(count),
                    "packet_bytes_per_capacity_row": 3328,
                    "wire_bytes": "exact",
                    "return": "BF16",
                    "native_quantization": False,
                    "native_mc2": False,
                }
            )
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep-size", type=int, choices=(8, 16), default=8)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="glm53-prequant-gloo-") as directory:
        mp.spawn(worker, args=(str(Path(directory) / "rendezvous"), args.ep_size), nprocs=args.ep_size, join=True)
