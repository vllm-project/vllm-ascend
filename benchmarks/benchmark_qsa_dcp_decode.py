# SPDX-License-Identifier: Apache-2.0
"""Opt-in latency regression test on four idle Ascend 910 devices.

    torchrun --standalone --nproc-per-node=4 benchmarks/benchmark_qsa_dcp_decode.py

Times one eager BF16 Qwen4 QSA main-KV layer with preselected indices, not a
server. Baseline and router use the same build and gather plan. The 448-page
setting and latency budgets are specific to this experiment, not defaults.
"""

import os
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state as ps
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAImpl
from vllm_ascend.models.qwen4_exp.qsa_dcp import qsa_gather_batches, use_local_decode_for_step
from vllm_ascend.utils import adapt_patch


def make_step(batch, length, device, parallel):
    page, ratio, topk = 128, 4, 2048
    pages = (length + 2 * page - 1) // (2 * page)
    table = torch.arange(batch * pages, dtype=torch.int32, device=device).view(batch, pages)
    # Queries and selections are replicated across PCP; physical K/V shards are distinct.
    rng = torch.Generator().manual_seed(42 + ps.get_tp_group().rank_in_group)
    q = torch.randn(batch, 8, 256, generator=rng).to(device, torch.bfloat16)
    rng_kv = torch.Generator(device=device).manual_seed(251 + dist.get_rank())
    slab = torch.empty((batch * pages, 2, page, 1, 256), device=device, dtype=q.dtype).normal_(generator=rng_kv)
    kv = slab.unbind(1)
    groups = topk // ratio
    indices = torch.full((batch, groups + ratio - 1), -1, dtype=torch.int32)
    for row in indices:
        row[:groups] = torch.randperm(length // ratio, generator=rng)[:groups].sort().values
        row[groups : groups + length % ratio] = torch.arange(length - length % ratio, length)
    layer = SimpleNamespace(
        use_local_decode=True,
        indexer=SimpleNamespace(compress_ratio=ratio, token_topk=topk, skip_topk=False),
        topk_indices_buffer=indices.to(device),
    )
    lengths = torch.full((batch,), length, dtype=torch.int32)
    batch_info = SimpleNamespace(
        num_reqs=batch,
        num_reqs_after_padding=batch,
        num_tokens=batch,
        num_tokens_after_padding=batch,
        num_draft_tokens=0,
        is_dummy=False,
        is_prefilling_np=np.zeros(batch, dtype=bool),
        num_scheduled_tokens=np.ones(batch, dtype=int),
        seq_lens_cpu_upper_bound=lengths,
    )
    ctx = SimpleNamespace(
        global_batch=batch_info,
        global_block_tables=[table],
        global_block_table_num_blocks=None,
        local_to_global_req_indices=None,
    )
    offsets = torch.arange(batch + 1, dtype=torch.int32)
    common = SimpleNamespace(
        pcp_context=ctx,
        pcp_cache_group_idx=0,
        query_start_loc_cpu=offsets,
        query_start_loc=offsets.to(device),
        num_actual_tokens=batch,
    )
    config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(max_model_len=131072),
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=5),
    )
    seq = lengths.to(device)
    positions, reqs = seq.long() - 1, offsets[:-1].to(device)
    meta = SimpleNamespace(seq_lens=seq, num_actual_tokens=batch, max_query_len=1)
    plans = meta.qsa_dcp_batches = qsa_gather_batches(common, config, meta, page)
    out = torch.empty_like(q)
    impl = object.__new__(AscendQSAImpl)

    def step(threshold):
        meta.qsa_local_decode_table = table if use_local_decode_for_step(ctx, plans, threshold) else None
        return impl._dispatch_qsa(layer, q, kv, meta, out, reqs, positions, seq)

    return step


def check_case(batch, length, max_ratio, device, parallel):
    step = make_step(batch, length, device, parallel)
    baseline = step(None)
    reference = baseline.cpu()
    baseline.fill_(torch.nan)  # A missing write must not pass by reusing the baseline output.
    torch.testing.assert_close(step(448).cpu(), reference, atol=0.003, rtol=0.02)
    for _ in range(12):
        step(None)
        step(448)

    # Balance arm order. Collect the slowest rank *per sample*, not the
    # slowest of four medians; leave the timing reduction outside the interval.
    times = {None: [], 448: []}
    for i in range(96):
        for threshold in (448, None) if i % 2 else (None, 448):
            dist.barrier()
            torch.npu.synchronize()
            start = perf_counter_ns()
            step(threshold)
            torch.npu.synchronize()
            times[threshold].append((perf_counter_ns() - start) / 1e6)
    samples = torch.tensor([times[None], times[448]], device=device)
    dist.all_reduce(samples, op=dist.ReduceOp.MAX)
    gather, routed = map(median, samples.tolist())
    if dist.get_rank() == 0:
        print(
            f"{batch} x {length}: gather {gather:.4f} ms, routed {routed:.4f} ms, "
            f"ratio {routed / gather:.4f} (limit {max_ratio})",
            flush=True,
        )
    assert routed <= gather * max_ratio, f"{batch} x {length}: routed/gather {routed / gather:.4f} > {max_ratio}"


@torch.inference_mode()
def main():
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        raise ValueError("Run on a single node with torchrun --nproc-per-node=4")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    adapt_patch(is_global_patch=True)
    parallel = ParallelConfig(
        tensor_parallel_size=2,
        prefill_context_parallel_size=2,
        decode_context_parallel_size=2,
        cp_kv_cache_interleave_size=128,
        distributed_executor_backend="mp",
    )
    config = VllmConfig(parallel_config=parallel)
    with set_current_vllm_config(config):
        init_ascend_config(config)
        ps.init_distributed_environment(world_size=4, rank=rank, local_rank=rank, backend="hccl")
        try:
            ps.initialize_model_parallel(
                tensor_model_parallel_size=2,
                prefill_context_model_parallel_size=2,
                decode_context_model_parallel_size=2,
                backend="hccl",
            )
            assert ps.get_dcp_group().ranks == ps.get_pcp_group().ranks
            init_workspace_manager(device, num_ubatches=1)
            for batch, length, limit in (
                (1, 8193, 1.02),
                (4, 20480, 1.02),
                (1, 131072, 0.95),
                (8, 20480, 0.85),
                (16, 36031, 0.80),
            ):
                check_case(batch, length, limit, device, parallel)
        finally:
            ps.destroy_model_parallel()
            ps.destroy_distributed_environment()


if __name__ == "__main__":
    main()
