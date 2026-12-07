# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four-rank test of the real C2 method; run only on the matching NPU stack.

Run through test_dsa_v41_pcp_c2_overlap.py in this directory.
This uses an HCCL group shim, not the entire vLLM model runner.
"""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_ascend.attention.context_parallel import dsa_v41_cp as cp
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.ops.triton.compressor.pcp_pool_warmup import _PROJECTED_C2_POOL_KERNEL
from vllm_ascend.utils import adapt_patch


class Group:
    calls = 0

    def all_gather(self, rows, dim):
        assert dim == 0
        self.calls += 1
        output = rows.new_empty((dist.get_world_size() * rows.shape[0], rows.shape[1]))
        dist.all_gather_into_tensor(output, rows)
        return output


class Compressor:
    prepare_ring_compressor = DeepseekV41Compressor.prepare_ring_compressor
    pool_projected = DeepseekV41Compressor.pool_projected

    def __init__(self, width, device, pool_stream):
        self.width = width
        self._ring_pooled = torch.empty(8, width, dtype=torch.bfloat16, device=device)
        self.state_cache = SimpleNamespace(
            kv_cache=torch.zeros(3, 32, 1, 2 * width, dtype=torch.float32, device=device)
        )
        self.norm = RMSNorm(width, eps=1e-6, dtype=torch.bfloat16).to(device)
        self.prepare_ring_compressor(8, device, pool_stream=pool_stream)

    def wkv(self, hidden):
        return hidden * 1.125

    def wgate(self, hidden):
        return hidden * -0.375


class Bucket:
    def __init__(self, rows, width, device, baseline, treatment):
        self.rows, self.width = rows, width
        self.hidden = torch.empty(rows, width, dtype=torch.bfloat16, device=device)
        self.local_controls = torch.zeros(5, 2, dtype=torch.int32, device=device)
        self.prev = torch.zeros(2, dtype=torch.int64, device=device)
        self.send_indices = torch.tensor([0, max(0, rows - 1)], dtype=torch.int64, device=device)
        self.send_valid = torch.zeros(2, dtype=torch.bool, device=device)
        self.global_controls = torch.zeros(5, 1, dtype=torch.int32, device=device)
        source = torch.arange(8, dtype=torch.int64, device=device)
        c2 = SimpleNamespace(
            send_token_indices=self.send_indices,
            send_valid_mask=self.send_valid,
            prev_token_row_indices=self.prev,
            ring_source_row_indices=source,
            ring_request_indices=torch.zeros(8, dtype=torch.int64, device=device),
            ring_token_offsets=source.clone(),
        )
        state = SimpleNamespace(c2_ring_metadata=self.local_controls, c2_metadata_group_id=None, max_query_len=rows)
        global_state = SimpleNamespace(c2_ring_metadata=self.global_controls, c2_metadata_group_id=None)
        self.local = SimpleNamespace(swa=SimpleNamespace(c2_metadata=c2), compressor=SimpleNamespace(state=state))
        self.global_meta = SimpleNamespace(compressor=SimpleNamespace(state=global_state))
        self.base_attn = SimpleNamespace(compressor=baseline)
        self.new_attn = SimpleNamespace(compressor=treatment)
        self.graph = torch.npu.NPUGraph()
        self.output = None

    def update(self, rank, step):
        generator = torch.Generator().manual_seed(1024 + 17 * step + rank)
        self.hidden.copy_(torch.randn(self.rows, self.width, generator=generator).bfloat16())
        inactive = rank == 3 and step % 3 == 0
        used = [0, 0] if inactive or self.rows == 0 else [3 + step % 2, 2 + step % 3]
        self.local_controls.copy_(torch.tensor([
            [1 + step % 2, 31 + step % 2], used, [0, 0], [0, 4 if self.rows else 0], [1, 2],
        ], dtype=torch.int32))
        remote = 2 * ((rank + 1) % 3)
        self.prev.copy_(torch.tensor([remote, -1] if step % 2 else [-1, remote], dtype=torch.int64))
        self.send_valid.fill_(self.rows > 0 and not inactive)
        self.global_controls.copy_(torch.tensor([[step + 29], [6], [0], [0], [1]], dtype=torch.int32))

    def call(self, impl, treatment):
        return impl._compress_local_c2(
            self.new_attn if treatment else self.base_attn, self.hidden, self.local, self.global_meta,
        )

    def pointers(self):
        return tuple(t.data_ptr() for t in (
            self.hidden, self.local_controls, self.prev, self.send_indices, self.send_valid, self.global_controls,
        ))


@torch.inference_mode()
def run_width(rank, device, group, width):
    # Compile through the same real wrapper without requiring vLLM model-
    # parallel groups in this focused HCCL integration worker.
    for key in _PROJECTED_C2_POOL_KERNEL.get_warmup_keys(width):
        _PROJECTED_C2_POOL_KERNEL.compile(key)
    pool_stream = torch.npu.Stream(device=device)
    baseline, treatment = Compressor(width, device, pool_stream), Compressor(width, device, pool_stream)
    treatment.norm.weight.copy_(baseline.norm.weight)
    old = object.__new__(cp.AscendDSAV41PCPImpl)
    old._experimental_c2_overlap = False
    new = object.__new__(cp.AscendDSAV41PCPImpl)
    new._experimental_c2_overlap = True
    buckets = [Bucket(8, width, device, baseline, treatment),
               Bucket(0 if rank == 3 else 8, width, device, baseline, treatment)]
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream())
    for bucket in buckets:
        with torch.npu.stream(stream):
            bucket.update(rank, 1)
            for _ in range(3):
                bucket.call(old, False)
                bucket.call(new, True)
        torch.npu.synchronize()
        with torch.npu.graph(bucket.graph, stream=stream):
            bucket.output = bucket.call(new, True)
        torch.npu.synchronize()
    initial = torch.arange(3 * 32 * 2 * width, dtype=torch.float32, device=device).reshape(3, 32, 1, 2 * width)
    initial = (initial % 31 - 15) / 16
    with torch.npu.stream(stream):
        baseline.state_cache.kv_cache.copy_(initial)
        treatment.state_cache.kv_cache.copy_(initial)
    addresses = [bucket.pointers() for bucket in buckets]
    output_addresses = [bucket.output.data_ptr() for bucket in buckets]
    for step in range(12):
        index = step % 2
        bucket = buckets[index]
        with torch.npu.stream(stream):
            bucket.update(rank, step)
            expected = bucket.call(old, False)
            before = group.calls
            bucket.graph.replay()
            assert group.calls == before, 'Replay unexpectedly executed Python'
        torch.npu.synchronize()
        assert bucket.pointers() == addresses[index]
        assert bucket.output.data_ptr() == output_addresses[index]
        torch.testing.assert_close(bucket.output, expected, rtol=0, atol=0)
        torch.testing.assert_close(treatment.state_cache.kv_cache, baseline.state_cache.kv_cache, rtol=0, atol=0)
    if rank == 0:
        print(f'PASS width={width}: 2 buckets, 12 stateful replays, empty ranks, ring wrap and changing controls')


def main():
    adapt_patch(True)
    adapt_patch(False)
    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(local_rank)
    device = torch.device(f'npu:{local_rank}')
    dist.init_process_group('hccl')
    assert dist.get_world_size() == 4
    group = Group()
    cp.get_pcp_group = lambda: group
    try:
        with set_current_vllm_config(VllmConfig()):
            for width in (128, 512):
                run_width(rank, device, group, width)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
