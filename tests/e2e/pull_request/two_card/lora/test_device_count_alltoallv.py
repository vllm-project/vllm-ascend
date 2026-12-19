# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Real HCCL dispatch/GMM/combine replay with changing routes and slot tables."""

import json
import socket
import traceback
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

# Initialize operators before LoRA to satisfy their shared import dependencies.
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithDeviceCounts  # isort: skip

from vllm_ascend.lora.fused_moe import _recover_moe_lora_routing_all2all
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchInput
from vllm_ascend.utils import enable_custom_op


def routes(n, rank, step, top_k):
    if step in (1, 2):
        first = 4 if step == 1 else 0
        return (torch.arange(n).unsqueeze(1) + torch.arange(top_k) + first).remainder(4) + first
    return (torch.arange(n).unsqueeze(1) * 3 + torch.arange(top_k) + rank).remainder(8)


def ids(n, rank, step):
    first = 303 if step >= 4 else 202
    return torch.tensor(([101, first, -1, first, 101] * 2)[rank : rank + n], dtype=torch.int64)


def slot_table(rank, step):
    table = [101, 303 if step >= 4 else 202]
    return list(reversed(table)) if (rank + step) % 2 else table


def reference(x, expert_ids, adapter_ids):
    outputs = []
    for token, experts in enumerate(expert_ids.tolist()):
        delta = {101: 2, 202: 4, 303: 6, -1: 0}[int(adapter_ids[token])]
        pieces = [(x[token] * (expert + 1)).to(torch.bfloat16) + delta for expert in experts]
        outputs.append(torch.stack(pieces).float().mean(0).to(torch.bfloat16))
    return torch.stack(outputs) if outputs else torch.empty_like(x)


def worker(rank, port, evidence_dir):
    """Keep a graph alive while its routing counts and adapter slot tables change."""
    root = Path(evidence_dir)
    try:
        torch.npu.set_device(rank)
        enable_custom_op()
        dist.init_process_group(
            "hccl", init_method=f"tcp://127.0.0.1:{port}", world_size=2, rank=rank, timeout=timedelta(seconds=75)
        )
        group = dist.distributed_c10d._get_default_group()
        dist.all_reduce(torch.ones(1, device=f"npu:{rank}"))
        ep = SimpleNamespace(device_group=group, world_size=2, rank_in_group=rank)
        config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1))
        results = []
        with (
            patch("vllm_ascend.ops.fused_moe.token_dispatcher.get_ep_group", return_value=ep),
            patch("vllm_ascend.ops.fused_moe.token_dispatcher.get_current_vllm_config", return_value=config),
            patch("vllm_ascend.ops.fused_moe.token_dispatcher._EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=4)),
        ):
            for rank_tokens in [(4, 3), (4, 0)]:
                for top_k in [1, 2]:
                    n = rank_tokens[rank]
                    device = f"npu:{rank}"
                    x_cpu = (torch.arange(n * 32).reshape(n, 32).remainder(13) + rank).to(torch.bfloat16)
                    x = x_cpu.to(device)
                    topk = routes(n, rank, 0, top_k).to(device=device, dtype=torch.int32)
                    slot_ids = torch.tensor(slot_table(rank, 0), device=device)
                    split = torch.full((n,), -1, dtype=torch.int64, device=device)
                    context = SimpleNamespace(
                        split_lora_indices=split,
                        punica_wrapper=SimpleNamespace(moe_lora_slot_ids=slot_ids),
                        local_num_experts=4,
                    )
                    dispatcher = TokenDispatcherWithDeviceCounts(top_k=top_k, num_experts=8, num_local_experts=4)
                    dispatcher.set_lora_context(context)
                    weights = torch.stack([(rank * 4 + e + 1) * torch.eye(32) for e in range(4)]).to(
                        device, torch.bfloat16
                    )
                    inputs = MoETokenDispatchInput(
                        hidden_states=x,
                        topk_ids=topk,
                        topk_weights=torch.full((n, top_k), 1 / top_k, device=device),
                        quant=SimpleNamespace(is_quant=False),
                        routing=None,
                    )

                    def compute(
                        dispatcher=dispatcher, inputs=inputs, weights=weights, context=context, slot_ids=slot_ids
                    ):
                        dispatched = dispatcher.token_dispatch(inputs)
                        out = torch_npu.npu_grouped_matmul(
                            [dispatched.hidden_states],
                            [weights],
                            group_list=dispatched.group_list,
                            group_list_type=1,
                            split_item=2,
                            group_type=0,
                        )[0]
                        _, local_slots = _recover_moe_lora_routing_all2all(context, dispatched.group_list)
                        adapter_ids = slot_ids[local_slots.clamp(min=0)]
                        delta = torch.where(adapter_ids == 101, 2, torch.where(adapter_ids == 202, 4, 6))
                        delta = torch.where(local_slots >= 0, delta, 0).to(out.dtype)
                        out = out + delta.unsqueeze(1)
                        return dispatcher.token_combine(out, dispatched.combine_metadata), dispatched

                    def update(step, n=n, top_k=top_k, topk=topk, slot_ids=slot_ids, split=split, device=device):
                        table = slot_table(rank, step)
                        adapter_ids = ids(n, rank, step)
                        local = torch.tensor(
                            [table.index(int(a)) if int(a) in table else -1 for a in adapter_ids], dtype=torch.int64
                        )
                        topk.copy_(routes(n, rank, step, top_k).to(device, dtype=torch.int32))
                        slot_ids.copy_(torch.tensor(table, device=device))
                        split.copy_(local.to(device))

                    update(0)
                    for _ in range(3):
                        compute()
                    torch.npu.synchronize()
                    graph = torch.npu.NPUGraph()
                    print(f"rank={rank} sizes={rank_tokens} k={top_k} capture", flush=True)
                    with torch.npu.graph(graph):
                        captured, dispatched = compute()
                    pointers = (
                        captured.data_ptr(),
                        dispatched.hidden_states.data_ptr(),
                        dispatched.combine_metadata.counts_and_offsets.data_ptr(),
                    )
                    for step in range(7):
                        update(step)
                        graph.replay()
                        torch.npu.synchronize()
                        oracle = reference(x_cpu, routes(n, rank, step, top_k), ids(n, rank, step))
                        torch.testing.assert_close(captured.cpu(), oracle, rtol=0, atol=0)
                        assert pointers == (
                            captured.data_ptr(),
                            dispatched.hidden_states.data_ptr(),
                            dispatched.combine_metadata.counts_and_offsets.data_ptr(),
                        )
                        results.append({"rank_tokens": rank_tokens, "top_k": top_k, "step": step, "passed": True})
                        print(f"rank={rank} sizes={rank_tokens} k={top_k} replay={step} passed", flush=True)
                    dist.barrier()
        (root / f"pipeline_probe_rank{rank}.json").write_text(
            json.dumps({"status": "passed", "cases": results}, indent=2)
        )
        dist.destroy_process_group()
    except Exception:
        (root / f"pipeline_probe_rank{rank}_error.txt").write_text(traceback.format_exc())
        raise


def test_device_count_alltoallv_graph_replay(tmp_path):
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    if not get_current_hardware_profile().supports(HardwareCapability.MOE_DEVICE_COUNT_ALLTOALLV):
        pytest.skip("Device-count AlltoAllV requires an A3 or A5 custom-operator build")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(worker, args=(port, str(tmp_path)), nprocs=2)
