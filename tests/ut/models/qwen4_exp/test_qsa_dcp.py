# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Spawned ranks need the CPU test setup before vLLM discovers the NPU platform.
import tests.ut.conftest  # noqa: F401

# isort: split
from vllm.v1.worker.workspace import WorkspaceManager

from tests.ut.attention.utils import BatchSpec, create_common_attn_metadata
from vllm_ascend.models.qwen4_exp import qsa, qsa_dcp


def _gather_config(interleave, max_model_len, factor):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2, cp_kv_cache_interleave_size=interleave),
        model_config=SimpleNamespace(max_model_len=max_model_len),
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=factor),
    )


def _gather_inputs(page, lengths, table, local, seq_lens, allocated):
    n = len(local)
    # An idle rank has no query tokens but still contributes its global KV pages.
    batch = BatchSpec(seq_lens.tolist() or [0], [1] * n or [0])
    common = create_common_attn_metadata(batch, page, torch.device("cpu"))
    common.seq_lens_cpu_upper_bound = seq_lens
    common.block_table_tensor = table[local]
    if allocated is not None:
        common.pcp_cache_group_idx = 0
        common.pcp_context = SimpleNamespace(
            global_batch=SimpleNamespace(num_reqs=len(lengths), seq_lens_cpu_upper_bound=lengths),
            global_block_tables=(table,),
            global_block_table_num_blocks=(allocated,),
            local_to_global_req_indices=local,
        )
    return common, SimpleNamespace(
        num_actual_tokens=n, seq_lens=seq_lens, logical_positions=seq_lens - 1, token_to_req=torch.arange(n)
    )


@pytest.mark.parametrize(
    "changes,pages,threshold,expected",
    [
        ({}, [2, 2], 4, True),  # Aggregate the whole step, including multiple gather batches.
        ({}, [3], 4, False),
        ({}, [5], 4, True),
        ({}, [32], None, False),  # No opt-in, even for a large gather.
        ({"num_draft_tokens": 1}, [4], 4, False),
        ({"num_tokens_after_padding": 3}, [4], 4, False),
        ({"is_prefilling_np": np.array([False, True])}, [4], 4, False),
        ({"is_dummy": True}, [4], 4, False),
        ({"num_scheduled_tokens": np.array([2, 0])}, [4], 4, False),
    ],
)
def test_local_decode_routes_on_global_gather_extent(changes, pages, threshold, expected):
    fields = dict(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=2,
        num_tokens_after_padding=2,
        is_dummy=False,
        num_draft_tokens=0,
        num_scheduled_tokens=np.ones(2, dtype=int),
        is_prefilling_np=np.zeros(2, dtype=bool),
    )
    batch = SimpleNamespace(**(fields | changes))
    plans = [SimpleNamespace(blocks=torch.empty(n, device="meta")) for n in pages]
    assert qsa_dcp.use_local_decode_for_step(SimpleNamespace(global_batch=batch), plans, threshold) is expected


@pytest.mark.parametrize(
    "min_pages,for_capture,expected_local", [(2, False, True), (3, False, False), (2, True, False)]
)
def test_replicated_decode_builder_keeps_the_owner_table(monkeypatch, min_pages, for_capture, expected_local):
    # A replicated decode has no partitioned Q view, but still needs the rank's
    # original physical KV page IDs, not the read table for a gathered workspace.
    group = 1
    owner_table = torch.tensor([[7, 3], [9, 4]], dtype=torch.int32)
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        num_tokens=2,
        num_tokens_after_padding=2,
        is_dummy=False,
        num_draft_tokens=0,
        is_prefilling_np=np.zeros(2, dtype=bool),
        num_scheduled_tokens=np.ones(2, dtype=int),
        seq_lens_cpu_upper_bound=torch.tensor([127, 129]),
    )
    context = SimpleNamespace(
        global_batch=batch,
        global_block_tables=(torch.zeros_like(owner_table), owner_table),
        local_to_global_req_indices=None,
        global_block_table_num_blocks=None,
    )
    offsets = torch.arange(3, dtype=torch.int32)
    common = SimpleNamespace(
        pcp_context=context,
        pcp_cache_group_idx=group,
        query_start_loc_cpu=offsets,
        query_start_loc=offsets,
        num_actual_tokens=2,
        is_prefilling=torch.zeros(2, dtype=torch.bool),
    )
    builder = object.__new__(qsa.AscendQSAMetadataBuilder)
    builder.local_kv_min_pages = min_pages
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2, cp_kv_cache_interleave_size=128),
        model_config=SimpleNamespace(max_model_len=4096),
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=5),
    )
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder, "build", lambda *_: SimpleNamespace())
    metadata = builder.build(0, common, for_capture=for_capture)
    assert metadata.qsa_dcp_batches[0].views
    if expected_local:
        torch.testing.assert_close(metadata.qsa_local_decode_table, owner_table)
    else:
        assert not hasattr(metadata, "qsa_local_decode_table")


@pytest.mark.parametrize(
    ("index_capacity", "main_capacity", "local", "second_prefill", "expected"),
    [
        (1, 1, [0, 1], False, "sync start topk wait attn sync start topk wait attn"),
        (1, 2, [0, 1], True, "sync topk sync start topk wait attn"),
        (2, 1, [0, 1], True, "sync start topk wait attn sync attn"),
        (2, 2, [0, 2, 1], False, "sync start topk topk wait attn attn sync start topk wait attn"),
        (1, 1, [], False, "sync start wait"),
    ],
)
def test_topk_overlaps_main_gathers(monkeypatch, index_capacity, main_capacity, local, second_prefill, expected):
    page = qsa.GBSA_PAGE_SIZE
    n = len(local)
    num_reqs = max(1, n)
    workspace = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(qsa_dcp, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(qsa_dcp, "get_dcp_group", lambda: SimpleNamespace(world_size=2))
    for components, size in ((1, page // 4), (2, page)):
        qsa_dcp._workspace(2, 2, True, components, (size, 1, 1), torch.int32, 2)
    workspace.lock()
    events = []

    def gather(send, group, *, output, async_op):
        if async_op:
            events.append("start")
            return output, SimpleNamespace(wait=lambda: events.append("wait"))
        events.append("sync")
        output.copy_(send.repeat(2, 1, 1, 1))
        return output, None

    def select(query, keys, view, topk, ratio, out, *, out_prefilled):
        assert out_prefilled and (out == -1).all()
        events.append("topk")
        out[:, 0].copy_(keys[view.block_table[:, 0], 0, 0, 0])

    monkeypatch.setattr(qsa_dcp, "all_gather_async", gather)
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(qsa, "qsa_select_paged_tokens_lightning_v2", select)

    # Each request ends one compression group later so its position identifies its page.
    lengths = 4 * torch.arange(1, num_reqs + 1, dtype=torch.int32)
    table = torch.arange(num_reqs)[:, None]
    common, side = _gather_inputs(page, lengths, table, local, lengths[local], torch.ones_like(lengths))
    cache = torch.arange(num_reqs * page, dtype=torch.int32).reshape(num_reqs, page, 1, 1)
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compressed_key_cache = SimpleNamespace(prefix="compressed", kv_cache=cache[:, : page // 4])
    indexer.raw_key_cache = SimpleNamespace(prefix="raw")
    indexer.token_topk = indexer.compress_ratio = 4
    indexer.skip_topk = False
    indexer._update_and_compress = lambda *_, pcp_payload: None

    def batches(capacity, ratio):
        # One page per request lets the two plans split at independent boundaries.
        config = _gather_config(page, 2 * page, capacity)
        return qsa_dcp.qsa_gather_batches(common, config, side, page // ratio, ratio)

    main = SimpleNamespace(num_actual_tokens=n, max_query_len=1, slot_mapping=common.slot_mapping)
    main.qsa_dcp_batches = batches(main_capacity, 1)
    if second_prefill:
        _, _, view = main.qsa_dcp_batches[-1].views[-1]
        view.qsa_request_plan = SimpleNamespace(covered_rows=view.num_actual_tokens)
    compressed = SimpleNamespace(num_actual_tokens=n, qsa_dcp_batches=batches(index_capacity, 4))
    attn_metadata = {"main": main, "raw": side, "compressed": compressed}
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata=attn_metadata))

    def attention(query, key, value, compact, table, requests, positions, lengths, output, *plan, **kwargs):
        assert torch.all(output == 99)
        request_ids = positions // indexer.compress_ratio
        assert bool(plan) == (second_prefill and 1 in request_ids and not indexer.skip_topk)
        if not plan:
            assert (kwargs["query_start_loc"] is None) == indexer.skip_topk
        assert requests.tolist() == list(range(len(positions)))
        assert torch.equal(compact[:, 0], request_ids * page)
        events.append("attn")

    monkeypatch.setattr(qsa, "dispatch_qsa_attention", attention)
    monkeypatch.setattr(qsa, "qsa_gbsa_attention", attention)
    out = torch.full((n + 1, indexer.output_width), 99, dtype=torch.int32)
    impl = qsa.AscendQSAImpl(1, 1, 1.0, 1, "auto")
    impl.do_kv_cache_update = lambda *_: events.append("store")
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "main"
    layer.kv_cache = (cache + 10, cache + 20)
    layer.topk_indices_buffer = out
    layer.indexer = indexer
    layer.impl = impl
    query = torch.zeros(n, 1, 1)
    args = (query, side.logical_positions, query, query, query, torch.full_like(query, 99))
    # A merged projection no longer has a separate index_qk_proj.
    layer._run_qsa(*args, projected_index_query=query, projected_index_key=query)
    assert events == ["store", *expected.split()]
    assert out[:n, 0].tolist() == [i * page for i in local]
    assert (out[:n, 1:] == -1).all()
    assert (out[n:] == 99).all()
    if index_capacity > main_capacity:
        indexer.project_qk = lambda hidden, pos: (hidden, hidden)
        fresh, _ = indexer(query, side.logical_positions, attn=layer)
        torch.testing.assert_close(fresh, out[:n])
        events.clear()
        indexer.skip_topk = True
        layer._run_qsa(*args)
        assert events == ["store", "sync", "attn", "sync", "attn"]


def test_local_decode_consumes_selections_before_workspace_reuse(monkeypatch):
    # One shared indexer gather buffer is overwritten as the generator advances.
    topk = torch.full((2, 4), -1, dtype=torch.int32)
    slot = torch.zeros((), dtype=torch.int32)

    def batches():
        for row in range(2):
            slot.fill_(row + 7)
            yield row + 1, lambda row=row: topk[row].fill_(slot)

    def local(query, key, value, compact, table, requests, positions, lengths, output, group):
        output.copy_(compact[:, :1, None].expand_as(output))

    monkeypatch.setattr(qsa, "get_dcp_group", lambda: SimpleNamespace(device_group=None))
    monkeypatch.setattr(qsa, "qsa_local_decode", local)
    layer = SimpleNamespace(
        use_local_decode=True,
        indexer=SimpleNamespace(compress_ratio=4, token_topk=4, skip_topk=False),
        topk_indices_buffer=topk,
    )
    query = torch.ones(2, 2, 1)
    cache = torch.zeros(1, 128, 1, 1)
    metadata = SimpleNamespace(num_actual_tokens=2, qsa_local_decode_table=torch.zeros(2, 1))
    rows = torch.arange(2)
    result = qsa.AscendQSAImpl._dispatch_qsa(
        None, layer, query, (cache, cache), metadata, torch.empty_like(query), rows, rows, rows + 1, dcp_topk=batches()
    )
    torch.testing.assert_close(result, torch.tensor([[[7.0], [7.0]], [[8.0], [8.0]]]))


def _check_gather(rank, interleave, ratio, factor, *, decode=False, hnd=False, heads=1):
    page = 128
    lengths = torch.tensor([3, 1023, 779], dtype=torch.int32)
    table = torch.arange(1, 16).view(5, 3).T.clone()
    if rank:
        table = 16 - table
    if decode:
        local = [0, 1, 2]
        seq_lens = lengths[local]
    else:
        # Both ranks own KV for request 2, while only rank 0 has non-contiguous queries for it.
        local = [0, 1, 1] if rank == 1 else [0, 2, 1, 1, 2]
        offsets = [0, 0, 3 - rank, rank, 1] if rank == 0 else [0, 3 - rank, rank]
        seq_lens = lengths[local] - torch.tensor(offsets)
        if rank == 1:
            table[0, 0] = 999
    allocated = None if decode else torch.tensor([0 if rank else 1, 5, 5])
    common, metadata = _gather_inputs(page, lengths, table, local, seq_lens, allocated)
    config = _gather_config(interleave, 1024, factor)
    # Exercise packed K/V at a nonzero storage offset and separate storage on decode.
    page_shape = (heads, page) if hnd else (page, heads)
    slab = torch.full((17, 2 if ratio == 1 else 1, *page_shape, 1), -1)[1:]
    caches = (slab[:, 0], slab.clone()[:, 1]) if decode else slab.unbind(1)
    head_offsets = 100000 * torch.arange(heads)
    for req, length in enumerate(lengths.tolist()):
        pos = torch.arange(length // ratio)
        owned = pos[pos * ratio // interleave % 2 == rank]
        offset = torch.arange(len(owned))
        for component, cache in enumerate(caches):
            token_first = cache.transpose(1, 2) if hnd else cache
            token_first[table[req, offset // page], offset % page, :, 0] = (
                component * 10000 + req * 2000 + owned[:, None] + head_offsets
            )
    plans = qsa_dcp.qsa_gather_batches(common, config, metadata, page, ratio)
    assert [plan.request_end for plan in plans] == ([2, 3] if factor == 2 else [3])
    if not decode and len(plans) > 1:
        if rank == 1:
            assert not plans[-1].views
        else:
            assert [req for rows, _, _ in plans[-1].views for req in local[rows]] == [2, 2]
    seen: list[int] = []
    for plan in plans:
        if (interleave, ratio) == (32, 1):
            with patch.object(torch, "index_select", wraps=torch.index_select) as select:
                gathered = plan.gather(*caches)
            assert select.call_count == 1
            source = select.call_args.args[0]
            assert source.is_contiguous() and source.data_ptr() == slab.data_ptr()
            staged = select.call_args.kwargs["out"].data_ptr()
            assert (staged != gathered[0].data_ptr()) == (hnd and heads > 1)
        else:
            gathered = plan.gather(*caches)
        for rows, tokens, view in plan.views:
            seen.extend(range(rows.start, rows.stop))
            for row, req in enumerate(local[rows]):
                pos = torch.arange(lengths[req] // ratio)
                for component, cache in enumerate(gathered):
                    if cache.size(1) != page:
                        cache = cache.transpose(1, 2)
                    actual = cache[view.block_table[row, pos // page], pos % page, :, 0]
                    torch.testing.assert_close(actual, component * 10000 + req * 2000 + pos[:, None] + head_offsets)
            if ratio > 1:
                torch.testing.assert_close(view.token_to_req, metadata.token_to_req[tokens] - rows.start)
                torch.testing.assert_close(view.logical_positions, metadata.logical_positions[tokens])
    assert sorted(seen) == list(range(len(local)))


def _distributed_worker(rank, init_method):
    dist.init_process_group("gloo", init_method=init_method, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    group = SimpleNamespace(device_group=dist.group.WORLD, world_size=2)
    try:
        with (
            patch("torch.accelerator.empty_cache"),
            patch.object(qsa_dcp, "get_dcp_group", return_value=group),
            patch.object(qsa_dcp, "current_workspace_manager", return_value=WorkspaceManager(torch.device("cpu"))),
        ):
            # Cover whole pages and sub-page stripes for both main and compressed KV.
            for interleave, ratio, factor in ((32, 1, 2), (128, 4, 2), (512, 4, 2), (512, 4, 5)):
                _check_gather(rank, interleave, ratio, factor)
            _check_gather(rank, 128, 1, 2, decode=True)
            for heads in (1, 2):
                _check_gather(rank, 32, 1, 2, hnd=True, heads=heads)
            _check_gather(rank, 256, 1, 2, decode=True, hnd=True, heads=2)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_sharded_pages_match_global_history(tmp_path):
    mp.spawn(_distributed_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
