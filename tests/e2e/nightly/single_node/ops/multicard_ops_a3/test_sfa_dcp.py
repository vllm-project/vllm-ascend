# SPDX-License-Identifier: Apache-2.0
"""DCP2/4/8 precision tests; launch with torchrun and pytest --noconftest."""

import gc
import math
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("torch_npu")

from vllm.distributed.parallel_state import (  # noqa: E402
    destroy_distributed_environment,
    init_distributed_environment,
    init_model_parallel_group,
)
from vllm.forward_context import ForwardContext, override_forward_context  # noqa: E402
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens  # noqa: E402

from vllm_ascend.ascend_config import AscendConfig  # noqa: E402
from vllm_ascend.attention.context_parallel.sfa_cp import (  # noqa: E402
    AscendSFADCPImpl,
    AscendSFADCPMetadata,
    DCPContext,
)
from vllm_ascend.attention.context_parallel.sfa_dcp_on_demand import (  # noqa: E402
    AscendSFADCPSelectedContext,
    _bind_index_groups,
    _get_scatter_sk,
    can_use_on_demand,
)
from vllm_ascend.attention.context_parallel.sfa_dcp_utils import build_sfa_dcp_compact_kv_metadata  # noqa: E402

# Importing the module registers torch.ops.vllm.dcp_a2a_fused.
from vllm_ascend.ops.triton.dcp import dcp_a2a  # noqa: E402,F401
from vllm_ascend.ops.triton.dcp.sfa_dcp_exchange import can_exchange, exchange  # noqa: E402
from vllm_ascend.ops.triton.query_gather_prep import prep_query_head_major  # noqa: E402
from vllm_ascend.utils import enable_custom_op  # noqa: E402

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


def _on_demand_batch(rank, mixed, *, shared_only=False, queries=4, full_pages=None):
    history, block = 262144, 128
    requests = 3 if mixed else 1
    starts = torch.arange(requests + 1, dtype=torch.int32) * queries
    lengths = torch.full((requests,), history + queries, dtype=torch.int32)
    # Reverse physical page order. S,F,S share a prefix and the two long
    # histories use distinct final pages. The Full table has stale tail IDs.
    # Each sender owns an equal share of the 2048 history pages. The query
    # starts on a new page, so the two tails use physical IDs 0 and H+1.
    history_pages = history // (block * RANKS)
    local = torch.arange(history_pages, -1, -1, dtype=torch.int32).repeat(requests, 1)
    if mixed:
        lengths[1] = 2048 if shared_only else 1024
        local[2, -1] = history_pages + 1
        if full_pages:
            # Interleave Full and private Selected pages in the compact dictionary.
            local[:, :-1] = torch.cat((local[:, :-1:2], local[:, 1:-1:2]), dim=1)
            lengths[1] = full_pages * block * RANKS

    def build_metadata():
        # Give each path its own compact dictionary and asynchronous gather state.
        seq, pages = lengths.npu(), local.npu()
        columns = torch.arange(pages.shape[1] * RANKS, dtype=torch.int32, device="npu")
        ids, table = build_sfa_dcp_compact_kv_metadata(pages, columns, RANKS, block, block, seq_lens=seq)
        assert ids.numel() == history_pages + (2 if mixed else 1)
        slots = torch.full((queries * requests,), -1, dtype=torch.int32, device="npu")
        local_seq = get_dcp_local_seq_lens(seq, dcp_size=RANKS, dcp_rank=rank, cp_kv_cache_interleave_size=block)
        return AscendSFADCPMetadata(
            num_actual_tokens=slots.numel(),
            num_input_tokens=slots.numel(),
            num_prefills=requests,
            slot_mapping=slots,
            seq_lens=seq,
            seq_lens_cpu=lengths.clone(),
            cum_query_lens=starts[1:].npu(),
            block_table=table,
            sin=None,
            cos=None,
            block_size=block,
            dcp_context=DCPContext(slots, pages, local_seq, ids, table),
        )

    baseline, metadata = build_metadata(), build_metadata()
    options = AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False), sfa_dcp_on_demand_kv=True)
    metadata.on_demand = AscendSFADCPSelectedContext.create(metadata, starts, options, block, RANKS)
    assert baseline.dcp_context is not metadata.dcp_context
    assert baseline.on_demand is None and metadata.on_demand is not None
    topk = torch.full((requests, queries, 2048), -1, dtype=torch.int32)
    selected = torch.zeros(RANKS, baseline.dcp_context.kv_gather_block_ids.numel(), block, dtype=torch.bool)
    compact = baseline.dcp_context.kv_gather_block_table.cpu().long()
    for request in range(requests):
        for row in range(queries):
            if request == 1:
                visible = int(lengths[1]) - queries + row + 1
                topk[request, row, :visible] = torch.arange(max(0, visible - topk.shape[-1]), visible)
                continue
            # Every rank sees the same TopK. Moving the final hit to the
            # current query makes owner 0 busier than the last owner.
            if shared_only:
                candidates = torch.arange(2048)
            else:
                candidates = torch.arange(0, history, block) + row + request * 32
                candidates[-1] = history + row
            topk[request, row] = candidates
            slots = compact[request, candidates // block] * block + candidates % block
            selected.view(-1)[slots] = True
    full = torch.zeros_like(selected)
    if mixed:
        full.view(-1, block)[compact[1, : int(lengths[1]) // block]] = True
        selected &= ~full
    return baseline, metadata, topk.view(-1, 1, 2048).npu(), selected, full


def _on_demand_cache(pages, rank, dtype, rng):
    shape = (pages, 128, 1)
    if dtype == torch.int8:
        # A3 QSFA dequantizes four groups of 128 latent values per row.
        latent = torch.randint(-32, 33, (*shape, 512), dtype=dtype, generator=rng)
        rope = torch.randn(*shape, 64, dtype=torch.bfloat16, generator=rng)
        scales = torch.rand(*shape, 4, dtype=torch.float32, generator=rng) * 0.04 + 0.03
        return (torch.cat((latent, rope.view(dtype), scales.view(dtype)), dim=-1).npu(),)
    if dtype == torch.float8_e4m3fn:
        # A3 transports FP8 as bytes. Include signed zeros and NaN payloads.
        raw = torch.randint(256, (*shape, 656), dtype=torch.uint8, generator=rng)
        raw[..., :4] = torch.tensor([0, 128, 127, 255], dtype=torch.uint8)
        return (raw.npu().view(dtype),)
    # One sender has strided rows. All senders must agree on the wire.
    gap = int(rank == 1)
    return tuple(
        torch.randn(pages * 128, width + gap, dtype=dtype, generator=rng).npu()[:, gap:].view(*shape, width)
        for width in (512, 64)
    )


def _on_demand_layers(rank, group, dtype, topk, *, enabled):
    buffer = torch.full_like(topk, -1)
    prefix = "model" if enabled else "baseline"

    def layer(index):
        impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
        impl.layer_name = f"{prefix}.layers.{index}.attn"
        impl._on_demand_candidate = enabled
        impl.dcp_rank, impl.dcp_size, impl.dcp_group = rank, RANKS, group
        impl.has_indexer, impl._is_mtp_layer = True, False
        impl.enable_sparse_sfa_c8 = dtype.itemsize == 1
        impl.enable_sparse_sfa_turboquant = impl.is_kimi_k31 = False
        impl.use_glm_int8_qsfa = dtype == torch.int8
        impl.qk_rope_head_dim, impl.scale = 64, 1 / 24
        impl.topk_indices_buffer = buffer
        impl.use_index_cache = True
        impl.skip_topk = index > 0
        return impl

    layers = [layer(i) for i in range(8)]
    if enabled:
        context = {impl.layer_name: SimpleNamespace(impl=impl) for impl in layers}
        _bind_index_groups(SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context)))
    return layers


def _require_on_demand_support(group, *, require_sk=False):
    # All ranks must agree before any of them skips, fails or starts HCCL.
    is_a3, error = True, None
    try:
        device = torch.npu.current_device()
        is_a3 = torch.npu.get_device_name(device) in ("Ascend910_9382", "Ascend910_9391")
        if is_a3:
            parallel = SimpleNamespace(decode_context_parallel_size=RANKS)
            builder = SimpleNamespace(
                device=torch.device("npu", device),
                dcp_size=RANKS,
                vllm_config=SimpleNamespace(parallel_config=parallel),
                kernel_block_size=128,
                nope=False,
            )
            # These tests construct the attention implementation directly,
            # bypassing worker startup's registration of sparse flash attention.
            if not enable_custom_op():
                error = "SFA custom operators unavailable"
            elif not can_use_on_demand(builder):
                error = f"DCP{RANKS} on-demand Triton support unavailable"
            elif require_sk and _get_scatter_sk(builder.device) is None:
                error = "SK scatter unavailable"
    except Exception as exc:
        error = repr(exc)
    reports: list[tuple[bool, str | None]] = [(False, None)] * RANKS
    dist.all_gather_object(reports, (is_a3, error), group=group.cpu_group)
    if not all(supported for supported, _ in reports):
        pytest.skip("on-demand KV requires Atlas A3 on every rank")
    failures = {rank: message for rank, (_, message) in enumerate(reports) if message}
    if failures:
        pytest.fail(f"on-demand KV probe failed by rank {failures}")


@pytest.mark.parametrize(
    "batch,dtype",
    [
        ("selected", torch.bfloat16),
        ("mixed", torch.bfloat16),
        ("mixed_68", torch.bfloat16),
        ("selected_sk", torch.bfloat16),
        ("mixed_sk", torch.bfloat16),
        ("shared", torch.bfloat16),
        ("mixed", torch.float16),
        ("mixed", torch.int8),
        ("selected", torch.float8_e4m3fn),
        ("mixed", torch.float8_e4m3fn),
    ],
)
def test_on_demand_followers_against_full(context, batch, dtype):
    rank, group, _ = context
    # With 56 queries, owner zero has 257 pages of hits or two sets of 256 after excluding Full.
    sk_rows = {"selected_sk": 257 * 56, "mixed_sk": 2 * 256 * 56}.get(batch)
    if sk_rows and RANKS != 8:
        pytest.skip("Selected SK scatter requires DCP8")
    mixed = batch in ("mixed", "mixed_68", "mixed_sk", "shared")
    full_sk = mixed and RANKS == 8 and dtype == torch.bfloat16
    _require_on_demand_support(group, require_sk=full_sk or sk_rows is not None)
    baseline, metadata, topk, selected, full = _on_demand_batch(
        rank,
        mixed,
        shared_only=batch == "shared",
        queries=56 if sk_rows else 4,
        full_pages=68 if batch == "mixed_68" else None,
    )
    native = _on_demand_layers(rank, group, dtype, topk, enabled=False)
    layers = _on_demand_layers(rank, group, dtype, topk, enabled=True)
    by_layer = {impl.layer_name: baseline for impl in native}
    by_layer.update({impl.layer_name: metadata for impl in layers})
    with (
        override_forward_context(ForwardContext(no_compile_layers={}, attn_metadata=by_layer, slot_mapping={})),
        patch.object(dist, "all_reduce", side_effect=AssertionError("unexpected runtime AllReduce")),
    ):
        native[0]._update_indexcache_topk_indices(topk, baseline)
        layers[0]._update_indexcache_topk_indices(topk, metadata)
        assert native[0].topk_indices_buffer is not layers[0].topk_indices_buffer
        assert native[1]._index_group is None and layers[1]._index_group is not None
        assert metadata.on_demand.pending is not None
        sk_widths = ([8192, 1024] if full_sk else []) + ([512, 64] if sk_rows else [])
        elapsed = _compare_followers(
            native[1:], layers[1:], baseline, metadata, topk, selected, full, dtype, sk_rows, sk_widths
        )
        for owner in (native[0], layers[0]):
            assert torch.equal(owner.topk_indices_buffer.cpu(), topk.cpu())

    # Reporting only. Reduce both CPU timings outside the measured intervals and the KV protocol.
    dist.reduce(elapsed, dst=0, op=dist.ReduceOp.MAX, group=group.cpu_group)
    if rank == 0:
        for enabled, ms in zip((False, True), elapsed.tolist()):
            print(f"DCP{RANKS} {batch=} {dtype=} {enabled=} slowest rank {ms:.3f} ms/follower")


def _compare_followers(native, followers, baseline, metadata, topk, selected, full, dtype, sk_rows, sk_widths):
    rank, group = native[0].dcp_rank, native[0].dcp_group
    dcp, selection = metadata.dcp_context, metadata.on_demand
    pages = dcp.kv_gather_block_ids.numel()
    live = (selected | full).flatten().nonzero().flatten().int().npu()
    rng = torch.Generator().manual_seed(941 + rank)

    def gather(impl, batch, cache, *, attend=False):
        impl._on_kv_cache_written(cache, batch)
        if batch is baseline:
            assert baseline.on_demand is None and baseline.dcp_context.gather_context is not None
            assert selection.transfer is None
        else:
            assert selection.transfer is not None and dcp.gather_context is None
        if attend:
            indices = impl._get_indexcache_topk_indices(len(topk))
            return impl._execute_sparse_flash_attention_process(
                query, rope, cache, indices, batch, batch.cum_query_lens, batch.seq_lens
            )
        return tuple(x.contiguous() for x in impl._finish_dcp_kv_gather(cache, batch))

    query_dtype = torch.bfloat16 if native[0].enable_sparse_sfa_c8 else dtype
    query, rope = [torch.randn(topk.shape[0], 64, width, dtype=query_dtype, generator=rng).npu() for width in (512, 64)]
    for i, follower in enumerate(followers[:2]):
        cache = _on_demand_cache(pages, rank, dtype, rng)
        reference = gather(native[i], baseline, cache)
        result = gather(follower, metadata, cache)
        if i == 0:
            plan = selection.plan
            counts = selected.flatten(1).sum(1)
            assert plan is not None and plan.live == counts[rank].item()
            assert plan.local.numel() == max(1, counts.max().item())
            main_dest = plan.main_dest
            if sk_rows:
                assert main_dest is not None and counts.min().item() < sk_rows == plan.local.numel()
            actual = plan.dest.cpu().view(RANKS, plan.local.numel())
            assert torch.equal((actual >= 0).sum(1), counts)
            assert torch.equal(actual[actual >= 0], selected.flatten().nonzero().flatten().int())
            rows = selected[rank].flatten().nonzero().flatten()
            local = dcp.kv_gather_block_ids.cpu().long()[rows // 128] * 128 + rows % 128
            assert torch.equal(plan.local[: plan.live].cpu(), local)
            assert (plan.local[plan.live :].cpu() == -1).all()
        else:
            assert selection.plan is plan
            assert plan.main_dest is main_dest
        assert len(result) == len(reference)
        for field, expected in zip(result, reference):
            got = field.view(torch.uint8).flatten(0, 1)
            raw = expected.view(torch.uint8).flatten(0, 1)
            assert torch.equal(got.index_select(0, live).cpu(), raw.index_select(0, live).cpu())
            if native[i].enable_sparse_sfa_c8:
                # Check clear-once semantics for unused rows in every C8 page.
                holes = (~(selected | full)).flatten().nonzero().flatten()[::128].int().npu()
                assert not got.index_select(0, holes).cpu().any()
        if dtype != torch.float8_e4m3fn:
            # Exercise the normal DCP consumer, including contiguous restoration.
            tolerance = 2**-9 if query_dtype == torch.float16 else 2**-6
            expected_output = gather(native[i], baseline, cache, attend=True).float()
            if sk_widths:
                op = torch.ops._C_ascend.npu_scatter_nd_update_sk
                with patch.object(torch.ops._C_ascend, "npu_scatter_nd_update_sk", wraps=op) as scatter:
                    output = gather(follower, metadata, cache, attend=True).float()
                assert [call.args[0].shape[1] for call in scatter.call_args_list] == sk_widths
                scatter.reset_mock()  # Release the wire and caches before timing subsequent followers.
            else:
                output = gather(follower, metadata, cache, attend=True).float()
            torch.testing.assert_close(output, expected_output, rtol=tolerance, atol=tolerance)
            assert (output - expected_output).abs().max().item() <= (0.1 if query_dtype == torch.float16 else 1)

    # Include contiguous restoration on both paths and exclude SFA and validation.
    elapsed = []
    for timed, batch in ((native[2:], baseline), (followers[2:], metadata)):
        torch.npu.synchronize()
        dist.barrier(group=group.cpu_group)
        start = time.perf_counter()
        for follower in timed:
            gather(follower, batch, cache)
        torch.npu.synchronize()
        elapsed.append((time.perf_counter() - start) * 1000 / len(timed))
    return torch.tensor(elapsed, device="cpu")
