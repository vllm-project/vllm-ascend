# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend import utils
from vllm_ascend.models.deepseek_v41.engram import parallel


@pytest.fixture
def runtime(monkeypatch):
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=False),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024, max_num_seqs=16),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    ascend = SimpleNamespace(scheduler_config=SimpleNamespace(recompute_scheduler_enable=True))
    context = SimpleNamespace(dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([7, 7])))
    group = SimpleNamespace(rank_in_group=0, world_size=2)
    monkeypatch.setattr(utils, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(parallel, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(parallel, "get_forward_context", lambda: context)
    monkeypatch.setattr(parallel, "get_potential_max_tokens", lambda: 96)
    monkeypatch.setattr(parallel, "get_dp_group", lambda: group)
    monkeypatch.setattr(parallel, "get_engram_dp_group", lambda: group)
    return config, ascend, context


def test_fixed_slot_ignores_rank_local_metadata(runtime):
    _, _, context = runtime
    # These are the unsynchronized metadata vectors seen by two DP ranks.
    # The slot is the chunk budget, above every local count here.
    for local_count in (0, 1, 42, 48, 96):
        context.dp_metadata.num_tokens_across_dp_cpu.fill_(local_count)
        assert parallel.engram_gathered_num_tokens() == 1024


@pytest.mark.parametrize("mode", ["prefill", "recompute_off", "profile", "uniform_warmup"])
def test_synchronized_paths_keep_metadata_slot(runtime, mode):
    config, ascend, context = runtime
    if mode == "prefill":
        config.kv_transfer_config.is_kv_consumer = False
        config.kv_transfer_config.is_kv_producer = True
    elif mode == "recompute_off":
        ascend.scheduler_config.recompute_scheduler_enable = False
    elif mode == "profile":
        context.in_profile_run = True
    else:
        context.engram_uniform_dp_warmup = True
    context.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([900, 1024])
    assert parallel.engram_gathered_num_tokens() == 1024


@pytest.mark.parametrize(
    "max_batched,potential,expected",
    [
        (2048, 512, 2048),
        (640, 512, 640),
        (1024, 32, 1024),
        # Graph padding above the chunk budget still sizes the slot.
        (256, 512, 512),
        # Decode node from #21159: 32 seqs x 6 tokens bound a decode batch at
        # 192, while a recompute chunk may hold up to max_num_batched_tokens.
        (400, 192, 400),
    ],
)
def test_fixed_slot_covers_recompute_chunks_and_graph_padding(runtime, monkeypatch, max_batched, potential, expected):
    config, _, _ = runtime
    config.scheduler_config.max_num_batched_tokens = max_batched
    monkeypatch.setattr(parallel, "get_potential_max_tokens", lambda: potential)
    assert parallel.engram_gathered_num_tokens() == expected


def test_overflow_fails_before_collective_and_bypasses_do_not_need_metadata(runtime, monkeypatch):
    config, _, _ = runtime
    # Keep the slot at the decode bound so 97 rows overflow it.
    config.scheduler_config.max_num_batched_tokens = 96
    hashes = torch.empty((97, 2, 24), dtype=torch.int32)
    with pytest.raises(ValueError, match="exceeds the DP token slot"):
        parallel.gather_engram_hashes(hashes)
    assert parallel.gather_engram_hashes(hashes, dp_shared_memory=True) is hashes
    monkeypatch.setattr(parallel, "get_engram_dp_group", lambda: None)
    assert parallel.gather_engram_hashes(hashes) is hashes


def _use_21159_decode_config(runtime, monkeypatch):
    # Decode node from #21159: 32 seqs x 6 tokens bound a decode batch at 192,
    # while a recompute chunk may hold up to max_num_batched_tokens (400).
    config, _, _ = runtime
    config.scheduler_config.max_num_batched_tokens = 400
    config.scheduler_config.max_num_seqs = 32
    monkeypatch.setattr(parallel, "get_potential_max_tokens", lambda: 192)


@pytest.mark.parametrize("chunk", [193, 396, 400])
def test_recompute_chunk_fits_fixed_slot(runtime, monkeypatch, chunk):
    _use_21159_decode_config(runtime, monkeypatch)
    hashes = torch.arange(chunk * 2 * 24, dtype=torch.int32).view(chunk, 2, 24)
    gathered_locals = []

    def all_gather(local, dim):
        assert dim == 0
        gathered_locals.append(local.clone())
        return local.repeat(2, 1, 1)

    group = SimpleNamespace(world_size=2, rank_in_group=0, all_gather=all_gather)
    monkeypatch.setattr(parallel, "get_engram_dp_group", lambda: group)

    gathered = parallel.gather_engram_hashes(hashes)

    # Every rank pads to the 400-token slot before the collective.
    assert gathered_locals[0].shape == (400, 2, 24)
    torch.testing.assert_close(gathered_locals[0][:chunk], hashes)
    assert (gathered_locals[0][chunk:] == parallel.DEAD_ID).all()
    assert gathered.shape == (800, 2, 24)


def test_recompute_chunk_above_budget_fails_before_collective(runtime, monkeypatch):
    _use_21159_decode_config(runtime, monkeypatch)
    hashes = torch.empty((401, 2, 24), dtype=torch.int32)

    def all_gather(local, dim):
        raise AssertionError("the collective must not run")

    group = SimpleNamespace(world_size=2, rank_in_group=0, all_gather=all_gather)
    monkeypatch.setattr(parallel, "get_engram_dp_group", lambda: group)
    with pytest.raises(ValueError, match="exceeds the DP token slot"):
        parallel.gather_engram_hashes(hashes)


@pytest.mark.parametrize("counts", [(3, 0, 1, 0), (6, 6, 6, 6)])
def test_dp_pcp_split_table_round_trip_preserves_query_and_head_order(runtime, monkeypatch, counts):
    config, _, _ = runtime
    config.scheduler_config.max_num_batched_tokens = 8
    monkeypatch.setattr(parallel, "get_potential_max_tokens", lambda: 8)
    hashes = [torch.arange(count, dtype=torch.int32).view(-1, 1, 1) + rank * 10 for rank, count in enumerate(counts)]
    padded = torch.cat([torch.cat((ids, ids.new_full((8 - len(ids), 1, 1), parallel.DEAD_ID))) for ids in hashes])

    def lookup(owner):
        ids = padded[:, 0, 0].view(-1, 1, 1)
        heads = torch.arange(owner * 2, owner * 2 + 2).view(1, 2, 1)
        return torch.where(ids == parallel.DEAD_ID, 0, ids * 100 + heads)

    for rank, ids in enumerate(hashes):

        def all_gather(local, dim, rank=rank):
            assert dim == 0
            torch.testing.assert_close(local, padded[rank * 8 : (rank + 1) * 8])
            return padded

        group = SimpleNamespace(world_size=4, rank_in_group=rank, device_group=object(), all_gather=all_gather)
        monkeypatch.setattr(parallel, "get_engram_dp_group", lambda group=group: group)
        gathered = parallel.gather_engram_hashes(ids)
        torch.testing.assert_close(gathered, padded)

        def all_to_all(recv, staged, *, group, rank=rank):
            torch.testing.assert_close(staged, lookup(rank))
            recv.copy_(torch.cat([lookup(owner)[rank * 8 : (rank + 1) * 8] for owner in range(4)]))

        monkeypatch.setattr(parallel.dist, "all_to_all_single", all_to_all)
        output = parallel.exchange_engram_rows(lookup(rank), len(ids))
        expected = ids[:, 0, 0].view(-1, 1, 1) * 100 + torch.arange(8).view(1, 8, 1)
        torch.testing.assert_close(output, expected)
        assert parallel.gather_engram_hashes(ids, dp_shared_memory=True) is ids


@pytest.mark.parametrize(
    "dp_size,pcp_size,engram_size,counts,expected_slices",
    [
        # Single-node DP4 x PCP2 -> engram_size=8 spans all 4 DP ranks.
        (4, 2, 8, [512, 1024, 64, 128], {(d, p): 1024 for d in range(4) for p in range(2)}),
        # Two-node DP8 x PCP2 -> engram_size=8 spans DP0..3 on node 0 and DP4..7 on node 1.
        (
            8,
            2,
            8,
            [512, 1024, 64, 128, 32, 48, 256, 16],
            {
                **{(d, p): 1024 for d in range(4) for p in range(2)},
                **{(d, p): 256 for d in range(4, 8) for p in range(2)},
            },
        ),
        # Sub-DP PCP slice (DP1 x PCP8, engram_size=4).
        (1, 8, 4, [777], {(0, p): 777 for p in range(8)}),
    ],
)
def test_dp_pcp_engram_slot_maps_flattened_ranks_to_dp_slice(
    runtime, monkeypatch, dp_size, pcp_size, engram_size, counts, expected_slices
):
    _, ascend, context = runtime
    ascend.scheduler_config.recompute_scheduler_enable = False
    context.dp_metadata.num_tokens_across_dp_cpu = torch.tensor(counts)

    for (dp_rank, pcp_rank), expected in expected_slices.items():
        flat_rank = dp_rank * pcp_size + pcp_rank
        engram_rank = flat_rank % engram_size
        dp_group = SimpleNamespace(rank_in_group=dp_rank, world_size=dp_size)
        pcp_group = SimpleNamespace(rank_in_group=pcp_rank, world_size=pcp_size)
        engram_group = SimpleNamespace(rank_in_group=engram_rank, world_size=engram_size)
        monkeypatch.setattr(parallel, "get_dp_group", lambda g=dp_group: g)
        monkeypatch.setattr(parallel, "get_pcp_group", lambda g=pcp_group: g)
        monkeypatch.setattr(parallel, "get_engram_dp_group", lambda g=engram_group: g)
        assert parallel.engram_gathered_num_tokens() == expected
