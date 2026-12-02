# SPDX-License-Identifier: Apache-2.0
"""DCP2/4/8 precision tests; launch with torchrun and pytest --noconftest."""

import gc
import math
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist

pytest.importorskip("torch_npu")

from vllm.config import ParallelConfig  # noqa: E402
from vllm.distributed.parallel_state import (  # noqa: E402
    destroy_distributed_environment,
    init_distributed_environment,
    init_model_parallel_group,
)
from vllm.v1.worker.workspace import WorkspaceManager  # noqa: E402

from vllm_ascend.attention.context_parallel.sfa_cp import (  # noqa: E402
    AscendSFADCPImpl,
    AscendSFADCPMetadata,
    AscendSFADCPMetadataBuilder,
    DCPContext,
    get_sfa_dcp_kv_gather_capacity,
)
from vllm_ascend.device.device_op import DeviceOperator  # noqa: E402

# Importing the module registers torch.ops.vllm.dcp_a2a_fused.
from vllm_ascend.ops.triton.dcp import dcp_a2a  # noqa: E402,F401
from vllm_ascend.ops.triton.dcp.sfa_dcp_exchange import can_exchange, exchange  # noqa: E402
from vllm_ascend.ops.triton.query_gather_prep import prep_query_head_major  # noqa: E402
from vllm_ascend.utils import enable_custom_op  # noqa: E402
from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager  # noqa: E402

RANKS = int(os.environ.get("WORLD_SIZE", "1"))
pytestmark = pytest.mark.skipif(RANKS not in (2, 4, 8), reason="requires isolated DCP2/4/8")


@pytest.fixture(scope="module")
def context():
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    init_distributed_environment(
        world_size=RANKS, rank=rank, local_rank=local_rank, distributed_init_method="env://", backend="hccl"
    )
    group = init_model_parallel_group(
        [list(range(RANKS))],
        local_rank=local_rank,
        backend="hccl",
        group_name="generalized_dcp",
        use_device_communicator=False,
    )
    retained: list[tuple] = []
    yield rank, group, retained
    # Capture buffers must outlive all graphs sharing this communicator.
    for graph, checks, _owners in reversed(retained):
        graph.replay()
        for actual, expected, budget in checks:
            assert ((actual.cpu().double() - expected.double()).abs() <= budget).all()
    torch.npu.synchronize()
    dist.barrier(group=group.cpu_group)
    retained.clear()
    gc.collect()
    group.destroy()
    destroy_distributed_environment()


@pytest.mark.parametrize("latent,rope,kv_heads", [(512, 64, 1), (256, 0, 2)])
@torch.inference_mode()
def test_whole_request_history_batches_match_full_attention(context, latent, rope, kv_heads):
    rank, group, _ = context
    enable_custom_op()
    page = 128
    length = page * 2 * RANKS
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=length, dtype=torch.bfloat16),
        cache_config=SimpleNamespace(block_size=page),
        parallel_config=ParallelConfig(
            prefill_context_parallel_size=RANKS, decode_context_parallel_size=RANKS, cp_kv_cache_interleave_size=page
        ),
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=2),
    )
    builder = AscendSFADCPMetadataBuilder.__new__(AscendSFADCPMetadataBuilder)
    builder.vllm_config, builder.device, builder.dcp_size = config, torch.device("npu"), RANKS
    builder.kernel_block_size = builder.cp_kv_cache_interleave_size = page
    builder.arange_buffer = torch.arange(2 * RANKS, dtype=torch.int32, device="npu")
    builder.dcp_collective_rank_order = torch.arange(RANKS, dtype=torch.int32, device="npu")
    # A 2P-token prefill has two one-token rows per rank; short prefills
    # and decode queries are replicated when DCP shards their KV history.
    pcp = AscendPCPManager.__new__(AscendPCPManager)
    pcp.pcp_world_size, pcp.dcp_world_size = RANKS, RANKS
    pcp.shard_decode_requests = config.parallel_config.pcp_shard_decode_requests
    pcp.bind_config(config)
    assert not pcp.shard_decode_requests
    scheduled = np.array([2 * RANKS if rope else 1, 1, 1])
    phases = np.array([True, False, False])
    segments = pcp._get_rank_segments(rank, scheduled, phases, np.r_[0, scheduled.cumsum()])
    requests = [segment.global_batch_req_idx for segment in segments]
    query_lens = [segment.num_tokens for segment in segments]
    assert all(query_lens) and set(requests) == {0, 1, 2}
    table = torch.arange(1, 7, dtype=torch.int32, device="npu").view(3, 2)
    local_table = table[requests]
    starts = torch.tensor([0, *np.cumsum(query_lens)], dtype=torch.int32)
    global_starts = np.r_[0, scheduled.cumsum()]
    lengths = torch.tensor(
        [
            length
            - scheduled[s.global_batch_req_idx]
            + s.global_batch_slice.stop
            - global_starts[s.global_batch_req_idx]
            for s in segments
        ],
        dtype=torch.int32,
    )
    num_tokens = sum(query_lens)
    metadata = AscendSFADCPMetadata(
        num_tokens,
        starts[:-1].npu(),
        lengths.npu(),
        lengths,
        starts[1:].npu(),
        local_table,
        None,
        None,
        num_prefills=int(phases[requests].sum()),
        block_size=page,
        pcp_has_global_prefill=True,
        dcp_context=DCPContext(starts[:-1].npu(), local_table, lengths.npu()),
    )
    common = SimpleNamespace(
        query_start_loc_cpu=starts,
        pcp_context=SimpleNamespace(
            global_batch=SimpleNamespace(
                num_reqs=3, seq_lens_np=[length] * 3, is_prefilling_np=phases, prefill_runs_as_decode_np=None
            ),
            local_to_global_req_indices=requests,
        ),
    )
    counts = torch.full((3,), 2, dtype=torch.int32, device="npu")
    metadata.dcp_context.kv_gather_batches = builder._build_kv_gather_batches(
        common, metadata, local_table, table, counts
    )
    assert len(metadata.dcp_context.kv_gather_batches) == 2
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl.vllm_config, impl.dcp_group, impl.dcp_size = config, group, RANKS
    impl.pcp_enabled = True
    impl.num_kv_heads, impl.kv_lora_rank, impl.qk_rope_head_dim = kv_heads, latent, rope
    impl.kv_cache_dtype = "auto"
    impl.scale = (latent + rope) ** -0.5
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl._kv_gather_capacity = get_sfa_dcp_kv_gather_capacity(config)
    manager = WorkspaceManager(torch.device("npu"))
    generator = torch.Generator().manual_seed(270)
    # Every process derives the same reference cache, with distinct sender data.
    all_kv = torch.randn(RANKS, 7, page, kv_heads, latent + rope, generator=generator).bfloat16().npu()
    kv = tuple(t.contiguous() for t in all_kv[rank].split((latent, rope), -1))
    full_kv = tuple(t.contiguous() for t in all_kv[:, 1:].flatten(0, 1).split((latent, rope), -1))
    q = torch.randn(num_tokens, 8, latent, generator=generator).bfloat16().npu()
    qr = torch.randn(num_tokens, 8, rope, generator=generator).bfloat16().npu() if rope else None
    positions = torch.cat([torch.arange(end - count, end) for end, count in zip(lengths, query_lens)]).npu()
    indices = torch.arange(128, device="npu")[None, :] * (positions[:, None] + 1) // 128
    indices[:, -1] = positions
    indices = indices[:, None, :].expand(-1, kv_heads, -1).to(torch.int32).contiguous()
    _, full_table = builder._build_compact_kv_gather_metadata(
        local_table,
        global_dcp_block_table=table,
        global_dcp_num_blocks=counts,
    )
    with patch("vllm_ascend.attention.context_parallel.sfa_cp.current_workspace_manager", return_value=manager):
        impl._kv_gather_workspace()
        manager.get_simultaneous((tuple(q.shape), q.dtype))
        manager.lock()
        for _ in range(2):
            impl._on_kv_cache_written(kv, metadata)
            impl._before_indexer(metadata)
            actual = impl._execute_sparse_flash_attention_process(
                q, qr, kv, indices, metadata, starts[1:].npu(), lengths.npu()
            )
            expected = DeviceOperator.execute_sparse_flash_attention_process(
                impl,
                q,
                qr,
                full_kv,
                indices,
                metadata,
                starts[1:].npu(),
                lengths.npu(),
                block_table=full_table,
            )
            torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
        assert metadata.dcp_context.gather_context is None
    torch.npu.synchronize()


@pytest.mark.parametrize("local_heads", [3, 8, 32])
@pytest.mark.parametrize("column_stride", [1, 2])
def test_query_group_sizes_and_head_counts(context, local_heads, column_stride):
    rank, group, retained = context
    patterns = torch.tensor([0, -32768, 1, 127, 32640, -128, 32705, -63], dtype=torch.int16)
    steps = 3
    for tokens in (2, 6, 12):

        def bits(sender, width, step, tokens=tokens):
            rows = torch.arange(tokens * local_heads).view(tokens, local_heads, 1)
            columns = torch.arange(width).view(1, 1, width)
            values = ((rows * 257 + columns * 17 + sender * 4099 + step * 8191) % 65536 - 32768).to(torch.int16)
            values[..., : patterns.numel()] = patterns.roll(sender + step)
            assert not torch.equal(values[0, 0], values[0, 1])
            assert not torch.equal(values[0, 0], values[1, 0])
            return values

        n_owner = bits(rank, 512 * column_stride, 0).transpose(0, 1).contiguous().view(torch.bfloat16).npu()
        r_owner = bits(rank, 64 * column_stride, 0).view(torch.bfloat16).npu()
        qn, qr = n_owner.transpose(0, 1)[..., ::column_stride], r_owner[..., ::column_stride]

        def invoke(qn=qn, qr=qr, tokens=tokens):
            send = prep_query_head_major(qn, qr)
            gathered = torch.empty((RANKS * local_heads, tokens, 576), dtype=qn.dtype, device=qn.device)
            dist.all_gather_into_tensor(gathered, send, group=group.device_group)
            return gathered.transpose(0, 1).split((512, 64), dim=-1)

        for _ in range(5):
            invoke()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = invoke()
        for step in range(steps):
            n_owner.copy_(bits(rank, 512 * column_stride, step).transpose(0, 1).contiguous().view(torch.bfloat16))
            r_owner.copy_(bits(rank, 64 * column_stride, step).view(torch.bfloat16))
            graph.replay()
            for actual, width in zip(result, (512, 64)):
                expected = torch.cat(
                    [bits(s, width * column_stride, step)[..., ::column_stride] for s in range(RANKS)], dim=1
                )
                assert torch.equal(actual.cpu().view(torch.int16), expected)
        checks = [
            (
                actual.view(torch.int16),
                torch.cat(
                    [bits(s, width * column_stride, steps - 1)[..., ::column_stride] for s in range(RANKS)], dim=1
                ),
                0,
            )
            for actual, width in zip(result, (512, 64))
        ]
        retained.append((graph, checks, (n_owner, r_owner)))


@pytest.mark.parametrize(
    "local_heads,tokens,from_stats",
    [(3, 1, False), (8, 2, True), (32, 13, True), (8, 48, False), (32, 191, True), (3, 192, False)],
)
def test_registered_exchange_group_sizes_against_fp64(context, local_heads, tokens, from_stats):
    rank, group, retained = context
    heads = RANKS * local_heads

    def inputs(step):
        generator = torch.Generator().manual_seed(16350 + step)
        outputs = torch.randn(RANKS, tokens, heads, 512, generator=generator).to(torch.bfloat16)
        lses = torch.randn(RANKS, tokens, heads, 1, generator=generator) * 4
        lses[:, :, ::local_heads] = -torch.inf
        outputs[:, :, ::local_heads] = torch.nan
        lses[0, :, 1::local_heads] = torch.nan
        outputs[0, :, 1::local_heads] = torch.nan
        return outputs, lses

    outputs, lses = inputs(0)
    owner = outputs[rank].transpose(0, 1).contiguous().npu()
    output = owner.transpose(0, 1)
    max_offset = math.log(2) if from_stats else 0.0
    lse_owner = (lses[rank] - max_offset).transpose(0, 1).contiguous().npu()
    lse = lse_owner.transpose(0, 1)
    sums = torch.full_like(lse, 2.0) if from_stats else None

    optimized = can_exchange(output, lse, RANKS)

    def invoke():
        fp32 = exchange(output, lse, group.device_group, softmax_sum=sums) if optimized else None
        return fp32, torch.ops.vllm.dcp_a2a_fused(output, lse, RANKS, 1, group.unique_name, softmax_sum=sums)

    for _ in range(3):
        invoke()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fp32, bf16 = invoke()
    for step in range(3):
        outputs, lses = inputs(step)
        owner.copy_(outputs[rank].transpose(0, 1).contiguous())
        lse_owner.copy_((lses[rank] - max_offset).transpose(0, 1).contiguous())
        graph.replay()
        values = outputs[:, :, rank * local_heads : (rank + 1) * local_heads].double()
        stats = lses[:, :, rank * local_heads : (rank + 1) * local_heads].double()
        valid = torch.isfinite(stats)
        weights = torch.nan_to_num(torch.softmax(stats.masked_fill(~valid, -torch.inf), dim=0), nan=0.0)
        terms = values.masked_fill(~valid, 0.0) * weights
        reference = terms.sum(0)
        budget = 1e-6 + 8 * torch.finfo(torch.float32).eps * terms.abs().sum(0)
        rounded = reference.to(torch.bfloat16)
        upper = torch.nextafter(rounded, torch.full_like(rounded, torch.inf)).double()
        lower = torch.nextafter(rounded, torch.full_like(rounded, -torch.inf)).double()
        half_ulp = torch.maximum(upper - rounded.double(), rounded.double() - lower) / 2
        if optimized:
            assert ((fp32.cpu().double() - reference).abs() <= budget).all()
        assert ((bf16.cpu().double() - reference).abs() <= half_ulp + budget).all()
    checks = [(bf16, reference, half_ulp + budget)]
    if optimized:
        checks.append((fp32, reference, budget))
    retained.append((graph, checks, (owner, lse_owner, sums)))


@pytest.mark.parametrize("layout", ["ordinary", "odd_singleton", "odd_offset"])
def test_exchange_t1_singleton_stride_graph(context, layout):
    rank, group, retained = context
    heads = RANKS * 8
    if layout == "odd_singleton":
        owner = torch.empty((heads, 512, 1), dtype=torch.bfloat16, device="npu")
        output = owner.permute(2, 0, 1)
        assert output.is_contiguous() and output.stride(0) == 1
    elif layout == "odd_offset":
        owner = torch.empty(heads * 512 + 1, dtype=torch.bfloat16, device="npu")
        output = owner[1:].view(1, heads, 512)
    else:
        owner = output = torch.empty((1, heads, 512), dtype=torch.bfloat16, device="npu")
    lse = torch.zeros((1, heads, 1), device="npu")
    base = (torch.arange(heads * 512).reshape(1, heads, 512) % 31 - 15).float() / 32
    output.copy_(base + rank / 16)

    def invoke():
        return torch.ops.vllm.dcp_a2a_fused(output, lse, RANKS, 1, group.unique_name)

    for _ in range(3):
        invoke()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = invoke()
    for step in range(3):
        output.copy_(base + rank / 16 + step / 64)
        lse.fill_(step / 4)
        graph.replay()
        expected = (base[:, rank * 8 : (rank + 1) * 8] + (RANKS - 1) / 32 + step / 64).bfloat16()
        assert torch.equal(result.cpu().view(torch.int16), expected.view(torch.int16))
    retained.append((graph, [(result, expected, 0)], (owner, lse)))


@pytest.mark.parametrize(
    "tokens,local_heads,head_dim",
    [(512, 32, 512), (513, 32, 512), (1025, 16, 512), (256, 64, 512), (257, 64, 512), (1, 64, 1024), (2, 64, 1024)],
)
def test_exchange_tiled_resource_graph(context, tokens, local_heads, head_dim):
    rank, group, retained = context
    heads = RANKS * local_heads
    owner = torch.empty((heads, tokens, head_dim), dtype=torch.bfloat16, device="npu")
    output = owner.transpose(0, 1)
    lse = torch.zeros((tokens, heads, 1), device="npu")
    assert can_exchange(output, lse, RANKS)

    def invoke():
        return torch.ops.vllm.dcp_a2a_fused(output, lse, RANKS, 1, group.unique_name)

    output.fill_(rank / 16)
    for _ in range(3):
        invoke()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = invoke()
    for step in range(3):
        output.fill_(rank / 16 + step / 64)
        lse.fill_(step / 4)
        graph.replay()
        expected = torch.full((tokens, local_heads, head_dim), (RANKS - 1) / 32 + step / 64, dtype=torch.bfloat16)
        assert torch.equal(result.cpu().view(torch.int16), expected.view(torch.int16))
    retained.append((graph, [(result, expected, 0)], (owner, lse)))
