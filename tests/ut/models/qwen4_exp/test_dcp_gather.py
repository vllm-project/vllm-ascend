# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.models.qwen4_exp import qsa, qsa_dcp


@pytest.mark.parametrize("layout", ["paired", "padded", "separate"])
def test_main_page_pack(monkeypatch, layout):
    manager = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(qsa_dcp, "current_workspace_manager", lambda: manager)
    monkeypatch.setattr(qsa_dcp, "get_dcp_group", lambda: SimpleNamespace(world_size=2))
    # A layer can start partway through a shared allocation.
    planes = 3 if layout == "padded" else 2
    slab = torch.arange(6 * planes * 8, dtype=torch.uint8).view(6, planes, 4, 1, 2)[1:]
    key, value = slab[:, 0], slab[:, 1]
    if layout == "separate":
        value = slab.clone()[:, 1]
        value.add_(1)
    blocks = torch.tensor([4, 0, 0, 2])
    ids = torch.cat((blocks * 2, blocks * 2 + 1))
    batch = qsa_dcp.QSAGatherBatch(blocks, [], 4, 4, ids)
    expected = torch.cat((key[blocks], value[blocks]))

    def gather(send, group, *, output, async_op):
        torch.testing.assert_close(send, expected)
        return output, None

    monkeypatch.setattr(qsa_dcp, "all_gather_async", gather)
    with patch.object(torch, "index_select", wraps=torch.index_select) as select:
        batch.gather(key, value)
    assert select.call_count == (1 if layout == "paired" else 2)
    if layout == "paired":
        source = select.call_args.args[0]
        assert source.is_contiguous() and source.data_ptr() == key.data_ptr()


@pytest.mark.parametrize("interleave", [2, 4])
def test_topk_overlaps_first_main_gather(monkeypatch, interleave):
    manager = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(qsa_dcp, "current_workspace_manager", lambda: manager)
    monkeypatch.setattr(qsa_dcp, "get_dcp_group", lambda: SimpleNamespace(world_size=2))
    for components in (1, 2):
        qsa_dcp._workspace(2, 2, interleave, 4, components, 1, 1, torch.int32, 2)
    manager.lock()
    calls = []

    def gather(send, group, *, output, async_op):
        def finish():
            calls.append("wait")
            output.copy_(send.repeat(2, 1, 1, 1))

        if async_op:
            calls.append("start")
            return output, SimpleNamespace(wait=finish)
        calls.append("compressed" if send.shape[0] == 1 else "main")
        output.copy_(send.repeat(2, 1, 1, 1))
        return output, None

    def select(query, keys, view, topk, ratio, out):
        calls.append("topk")
        out.copy_(keys[0, 0, 0, 0])

    monkeypatch.setattr(qsa_dcp, "all_gather_async", gather)
    monkeypatch.setattr(qsa, "qsa_select_paged_tokens_lightning_v2", select)
    monkeypatch.setattr(qsa, "qsa_gbsa_attention", lambda *args, **kwargs: calls.append("gbsa"))
    view = SimpleNamespace(block_table=torch.zeros(1, 1), query_start_loc=torch.arange(2))
    batches = [
        qsa_dcp.QSAGatherBatch(torch.tensor([i]), [(slice(0, 1), slice(i, i + 1), view)], interleave, 2)
        for i in range(2)
    ]
    cache = torch.arange(8, dtype=torch.int32).reshape(2, 4, 1, 1)
    indexer = SimpleNamespace(
        compressed_key_cache=SimpleNamespace(kv_cache=cache), token_topk=4, compress_ratio=4, skip_topk=False
    )
    query = torch.zeros(2, 1, 1)
    out = torch.empty(2, 4, dtype=torch.int32)
    topk = qsa.AscendQSAIndexer._prepare_dcp_topk(indexer, query, batches, out)
    layer = SimpleNamespace(indexer=indexer, topk_indices_buffer=out)
    metadata = SimpleNamespace(qsa_dcp_batches=batches, num_actual_tokens=2, max_query_len=2)
    kv = (cache + 10, cache + 20)
    qsa.AscendQSAImpl._dispatch_qsa(
        None, layer, query, kv, metadata, query.clone(), torch.zeros(2), torch.arange(2), torch.ones(1), topk
    )
    assert calls == ["compressed", "topk", "compressed", "start", "topk", "wait", "gbsa", "main", "gbsa"]
    assert out[:, 0].tolist() == [0, 4]


def _check_gather(rank, interleave, ratio, pure_decode):
    page, world = 128, 2
    lengths = torch.tensor([1025, 3, 779], dtype=torch.int32)
    table = torch.tensor([[4, 8, 1, 6, 9], [15, 12, 11, 17, 13], [20, 19, 14, 16, 18]])
    if rank:
        table = 21 - table  # Physical block numbers are rank-local.
    # Dual chunks repeat request rows; the other rank contributes history
    # even for a whole collective containing none of its queries.
    local = [0, 1, 2] if pure_decode else ([2, 1, 2] if rank else [0, 0])
    starts = torch.arange(len(local) + 1, dtype=torch.int32)
    metadata = SimpleNamespace(seq_lens=lengths[local], logical_positions=lengths[local] - 1, token_to_req=starts[:-1])
    batch = SimpleNamespace(num_reqs=3, seq_lens_cpu_upper_bound=lengths)
    context = SimpleNamespace(
        global_batch=batch,
        global_block_tables=(table,),
        global_block_table_num_blocks=None,
        local_to_global_req_indices=local,
    )
    common = SimpleNamespace(
        pcp_context=None if pure_decode else context,
        pcp_cache_group_idx=0,
        block_table_tensor=table,
        num_reqs=len(local),
        num_actual_tokens=len(local),
        seq_lens_cpu_upper_bound=lengths,
        query_start_loc=starts,
        query_start_loc_cpu=starts,
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=world, cp_kv_cache_interleave_size=interleave),
        model_config=SimpleNamespace(max_model_len=1025),
    )
    # Non-dense page strides mirror descriptor-backed K/V.
    caches = torch.full((22, 2, page, 1, 1), -1, dtype=torch.int32).unbind(1)
    caches = caches[:1] if ratio > 1 else caches
    for req, length in enumerate(lengths.tolist()):
        for pos in range(length // ratio):
            token = pos * ratio
            if token // interleave % world != rank:
                continue
            offset = (token // (interleave * world) * interleave + token % interleave) // ratio
            for component, cache in enumerate(caches):
                cache[table[req, offset // page], offset % page] = component * 10000 + req * 2000 + pos
    plans = qsa_dcp.qsa_gather_batches(common, config, metadata, page, ratio)
    assert len(plans) > 1
    seen = []
    for plan in plans:
        # A rank without local queries still participates synchronously.
        topk = (lambda: None) if ratio == 1 and plan.views and not pure_decode else None
        gathered = plan.gather(*caches, topk=topk)
        for rows, tokens, view in plan.views:
            seen.extend(range(rows.start, rows.stop))
            for row, request in enumerate(local[rows]):
                pos = torch.arange(lengths[request] // ratio)
                for component, cache in enumerate(gathered):
                    actual = cache[view.block_table[row, pos // page], pos % page, 0, 0]
                    torch.testing.assert_close(actual, (component * 10000 + request * 2000 + pos).int())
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
            for interleave in (32, 128, 256):
                for ratio in (1, 4):
                    for pure_decode in (False, True):
                        _check_gather(rank, interleave, ratio, pure_decode)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_sharded_pages_match_global_history(tmp_path):
    mp.start_processes(_distributed_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, start_method="fork")
