# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.models.qwen4_exp import qsa_dcp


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
        gathered = plan.gather(*caches)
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
