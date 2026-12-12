# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Spawned ranks need the CPU test setup before vLLM discovers the NPU platform.
import tests.ut.conftest  # noqa: F401

# isort: split
from vllm.config import CacheConfig
from vllm.v1.worker.workspace import WorkspaceManager

from tests.ut.attention.utils import BatchSpec, create_common_attn_metadata
from vllm_ascend.models.qwen4_exp import qsa, qsa_dcp
from vllm_ascend.worker.worker import NPUWorker


@pytest.mark.parametrize(
    ("index_ends", "main_ends", "local_reqs", "second_prefill", "expected"),
    [
        ((1, 2), (1, 2), 2, False, "start topk wait attn start topk wait attn"),
        ((1, 2), (2,), 2, True, "topk start topk wait attn attn"),
        ((2,), (1, 2), 2, True, "start topk topk wait attn attn"),
        ((1,), (1,), 0, False, "start wait"),
    ],
)
def test_topk_overlaps_main_gathers(monkeypatch, index_ends, main_ends, local_reqs, second_prefill, expected):
    page = qsa.GBSA_PAGE_SIZE
    workspace = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(qsa_dcp, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(qsa_dcp, "get_dcp_group", lambda: SimpleNamespace(world_size=2))
    for components in (1, 2):
        qsa_dcp._workspace(2, 2, True, components, (page, 1, 1), torch.int32, 2)
    workspace.lock()
    events = []

    def gather(send, group, *, output, async_op):
        if async_op:
            events.append("start")
            return output, SimpleNamespace(wait=lambda: events.append("wait"))
        output.copy_(send.repeat(2, 1, 1, 1))
        return output, None

    def select(query, keys, view, topk, ratio, out, *, out_prefilled):
        assert out_prefilled
        events.append("topk")
        out[:, 0].copy_(keys[view.block_table.item(), 0, 0, 0])

    monkeypatch.setattr(qsa_dcp, "all_gather_async", gather)
    monkeypatch.setattr(qsa, "qsa_select_paged_tokens_lightning_v2", select)
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda *_: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_: None)

    def batches(ends):
        result = []
        start = 0
        for end in ends:
            views = []
            for i in range(start, min(end, local_reqs)):
                rows = slice(i, i + 1)
                view = SimpleNamespace(block_table=torch.tensor([[i - start]]), query_start_loc=torch.arange(2))
                if i == 1 and second_prefill:
                    view.qsa_request_plan = object()
                views.append((rows, rows, view))
            result.append(qsa_dcp.QSAGatherBatch(torch.arange(start, end), views, page, 2, end))
            start = end
        return result

    cache = torch.arange(2 * page, dtype=torch.int32).reshape(2, page, 1, 1)
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compressed_key_cache = SimpleNamespace(prefix="compressed", kv_cache=cache)
    indexer.raw_key_cache = SimpleNamespace(prefix="raw")
    indexer.token_topk = indexer.compress_ratio = 4
    indexer.skip_topk = False
    side = SimpleNamespace(
        num_actual_tokens=local_reqs,
        token_to_req=torch.arange(local_reqs),
        logical_positions=torch.arange(local_reqs),
        seq_lens=torch.ones(local_reqs, dtype=torch.int32),
    )
    compressed_meta = SimpleNamespace(num_actual_tokens=local_reqs, qsa_dcp_batches=batches(index_ends))
    main_meta = SimpleNamespace(
        qsa_dcp_batches=batches(main_ends),
        num_actual_tokens=local_reqs,
        max_query_len=1,
        slot_mapping=torch.arange(local_reqs),
    )
    indexer.project_qk = lambda hidden, pos: (hidden, hidden)
    indexer._update_and_compress = lambda *_: None
    attn_metadata = {"main": main_meta, "raw": side, "compressed": compressed_meta}
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata=attn_metadata))

    def attention(query, key, value, compact, table, requests, positions, lengths, output, *plan, **kwargs):
        i = int(positions.item())
        assert bool(plan) == (i == 1 and second_prefill and not indexer.skip_topk)
        if not plan:
            assert (kwargs["query_start_loc"] is None) == indexer.skip_topk
        assert requests.tolist() == [0] and compact[0, 0] == page * i
        events.append("attn")

    monkeypatch.setattr(qsa, "dispatch_qsa_attention", attention)
    monkeypatch.setattr(qsa, "qsa_gbsa_attention", attention)
    out = torch.full((3, indexer.output_width), 99, dtype=torch.int32)
    impl = qsa.AscendQSAImpl(1, 1, 1.0, 1, "auto")
    impl.do_kv_cache_update = lambda *_: None
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "main"
    layer.kv_cache = (cache + 10, cache + 20)
    layer.topk_indices_buffer = out
    layer.indexer = indexer
    layer.impl = impl
    query = torch.zeros(local_reqs, 1, 1)
    layer._run_qsa(query, side.logical_positions, query, query, query, query.clone())
    assert events == expected.split()
    assert out[:local_reqs, 0].tolist() == [0, page][:local_reqs]
    assert (out[:local_reqs, 1:] == -1).all()
    if second_prefill and index_ends == (2,):
        events.clear()
        fresh, _ = indexer(query, side.logical_positions, attn=layer)
        assert fresh[:, 0].tolist() == [0, page] and (fresh[:, 1:] == -1).all()
        events.clear()
        indexer.skip_topk = True
        layer._run_qsa(query, side.logical_positions, query, query, query, query.clone())
        assert events == ["attn", "attn"]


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
    common = create_common_attn_metadata(BatchSpec(seq_lens.tolist(), [1] * len(local)), page, torch.device("cpu"))
    common.seq_lens_cpu_upper_bound = seq_lens
    common.block_table_tensor = table[local]
    metadata = SimpleNamespace(seq_lens=seq_lens, logical_positions=seq_lens - 1, token_to_req=torch.arange(len(local)))
    if not decode:
        common.pcp_cache_group_idx = 0
        common.pcp_context = SimpleNamespace(
            global_batch=SimpleNamespace(num_reqs=3, seq_lens_cpu_upper_bound=lengths),
            global_block_tables=(table,),
            global_block_table_num_blocks=(torch.tensor([0 if rank else 1, 5, 5]),),
            local_to_global_req_indices=local,
        )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2, cp_kv_cache_interleave_size=interleave),
        model_config=SimpleNamespace(max_model_len=1024),
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=factor),
    )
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


def _qsa_workspace_layer():
    compressed = SimpleNamespace(
        cache_config=CacheConfig(block_size=256),
        compress_ratio=4,
        head_size=128,
        dtype=torch.bfloat16,
        get_attn_backend=lambda: qsa.AscendPCPQSAIndexerBackend,
    )
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.vllm_config = SimpleNamespace(
        cache_config=compressed.cache_config,
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=5),
        model_config=SimpleNamespace(max_model_len=2048),
        parallel_config=SimpleNamespace(decode_context_parallel_size=4, cp_kv_cache_interleave_size=1),
    )
    layer.indexer = SimpleNamespace(compressed_key_cache=compressed)
    layer.num_kv_heads = 1
    layer.head_dim = 256
    layer.kv_cache_torch_dtype = torch.bfloat16
    layer.get_attn_backend = lambda: qsa.AscendQSABackend
    return layer


def test_set_kv_cache_layout_syncs_draft_interleave_before_qsa_workspace_reservation(monkeypatch):
    workspace = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(qsa_dcp, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))

    target = _qsa_workspace_layer()
    draft = _qsa_workspace_layer()
    spec_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=4, cp_kv_cache_interleave_size=1)
    )
    worker = NPUWorker.__new__(NPUWorker)
    worker.vllm_config = target.vllm_config
    worker.model_runner = SimpleNamespace(
        speculator=SimpleNamespace(vllm_config=spec_config, draft_vllm_config=draft.vllm_config)
    )
    dummy = torch.ones(1, 1, 1)

    with pytest.raises(ValueError, match="must be divisible by compression ratio 4"):
        draft._run_qsa(dummy, torch.zeros(1), None, None, None, dummy)
    worker.set_kv_cache_layout("BLNHC", 256)
    assert spec_config.parallel_config.cp_kv_cache_interleave_size == 256
    assert draft.vllm_config.parallel_config.cp_kv_cache_interleave_size == 256
    target._run_qsa(dummy, torch.zeros(1), None, None, None, dummy)
    workspace.lock()
    draft._run_qsa(dummy, torch.zeros(1), None, None, None, dummy)
