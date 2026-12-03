# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend import utils
from vllm_ascend.models import get_model_dp_token_policy
from vllm_ascend.models.deepseek_v41.engram import parallel


@pytest.fixture
def runtime(monkeypatch):
    config = SimpleNamespace(
        engram_config=SimpleNamespace(dp_shared_memory=False),
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM", hf_text_config=SimpleNamespace(engram_layer_ids=[1])
        ),
        parallel_config=SimpleNamespace(data_parallel_size=8, prefill_context_parallel_size=1),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=False),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512, max_num_seqs=72),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )
    ascend = SimpleNamespace(scheduler_config=SimpleNamespace(recompute_scheduler_enable=True))
    context = SimpleNamespace(
        dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.full((8,), 7)), additional_kwargs={}
    )
    group = SimpleNamespace(rank_in_group=0, world_size=8, all_gather=lambda ids, dim: ids)
    monkeypatch.setattr(utils, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(parallel, "get_forward_context", lambda: context)
    monkeypatch.setattr(parallel, "get_potential_max_tokens", lambda: 432)
    monkeypatch.setattr(parallel, "get_dp_group", lambda: group)
    monkeypatch.setattr(parallel, "get_engram_dp_group", lambda: group)
    monkeypatch.setattr(parallel, "get_engram_dp_size", lambda: group.world_size)
    monkeypatch.setattr(parallel, "get_pcp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    context.additional_kwargs["engram_decode_slot"] = get_model_dp_token_policy(config).decode_slot
    return config, ascend, context


@pytest.mark.parametrize("max_batched,active_tokens,expected_slot", [(432, 72, 432), (512, 480, 480)])
def test_decode_slot_with_idle_peers(runtime, max_batched, active_tokens, expected_slot):
    config, _, context = runtime
    config.scheduler_config.max_num_batched_tokens = max_batched
    policy = get_model_dp_token_policy(config)
    assert policy.requires_sync is (max_batched > 432)
    context.additional_kwargs["engram_decode_slot"] = policy.decode_slot
    group = parallel.get_dp_group()
    counts = [active_tokens] + [0] * (group.world_size - 1)
    for rank, count in enumerate(counts):
        group.rank_in_group = rank
        # Without synchronization each rank only sees its own count.
        context.dp_metadata.num_tokens_across_dp_cpu = torch.tensor(
            counts if policy.requires_sync else [count] * len(counts)
        )
        hashes = torch.empty((count, 1), dtype=torch.int32)
        assert parallel.gather_engram_hashes(hashes).shape == (expected_slot, 1)


@pytest.mark.parametrize("mode", ["prefill", "recompute_off", "profile"])
def test_synchronized_paths_keep_metadata_slot(runtime, mode):
    config, ascend, context = runtime
    if mode == "prefill":
        config.kv_transfer_config.is_kv_consumer = False
        config.kv_transfer_config.is_kv_producer = True
    elif mode == "recompute_off":
        ascend.scheduler_config.recompute_scheduler_enable = False
    context.additional_kwargs["engram_decode_slot"] = (
        None if mode == "profile" else get_model_dp_token_policy(config).decode_slot
    )
    for batch in (12, 512):
        context.dp_metadata.num_tokens_across_dp_cpu.fill_(batch)
        assert parallel.engram_gathered_num_tokens() == batch


def test_compile_warmup_above_decode_capacity(runtime, monkeypatch):
    from vllm_ascend.worker import worker as worker_module

    config, ascend, context = runtime
    ascend.get_mc2_comm_alg = lambda: "fullmesh"
    monkeypatch.setattr(utils, "is_mega_moe_supported", lambda: False)
    assert not utils.should_skip_allreduce_across_dp_group(config)
    assert context.additional_kwargs["engram_decode_slot"] == 432
    config.compilation_config = SimpleNamespace(
        compile_sizes=[512],
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        cudagraph_capture_sizes=[432],
        get_compile_ranges=lambda: [],
        compilation_time=0.0,
    )

    def dummy_run(size):
        context.dp_metadata.num_tokens_across_dp_cpu.fill_(size)
        hashes = torch.empty((size, 1), dtype=torch.int32)
        assert parallel.gather_engram_hashes(hashes).shape == hashes.shape

    worker = SimpleNamespace(
        vllm_config=config,
        model_config=SimpleNamespace(enforce_eager=False, seed=0),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=1),
        model_runner=SimpleNamespace(_dummy_run=Mock(side_effect=dummy_run), capture_model=lambda: 0),
    )
    hardware = SimpleNamespace(supports=lambda _: False)
    monkeypatch.setattr(worker_module, "get_current_hardware_profile", lambda: hardware)
    monkeypatch.setattr(worker_module, "get_ascend_config", lambda: SimpleNamespace(enable_cpu_binding=False))
    monkeypatch.setattr(worker_module, "set_random_seed", lambda _: None)
    with patch("vllm_ascend.model_executor.warmup.kernel_warmup.kernel_warmup"):
        worker_module.NPUWorker.compile_or_warm_up_model(worker)
    worker.model_runner._dummy_run.assert_called_once_with(512)


@pytest.mark.parametrize(
    "max_batched,max_seqs,spec,potential,expected",
    [
        (2048, 128, 5, 512, 768),
        (640, 128, 5, 512, 640),
        (1024, 16, None, 32, 32),
    ],
)
def test_fixed_slot_covers_eager_decode_and_graph_padding(
    runtime, monkeypatch, max_batched, max_seqs, spec, potential, expected
):
    config, _, _ = runtime
    config.scheduler_config.max_num_batched_tokens = max_batched
    config.scheduler_config.max_num_seqs = max_seqs
    config.speculative_config = None if spec is None else SimpleNamespace(num_speculative_tokens=spec)
    monkeypatch.setattr(parallel, "get_potential_max_tokens", lambda: potential)
    assert get_model_dp_token_policy(config).decode_slot == expected


def test_overflow_fails_before_collective_and_bypasses_do_not_need_metadata(runtime, monkeypatch):
    _, _, context = runtime
    hashes = torch.empty((433, 2, 24), dtype=torch.int32)
    with pytest.raises(ValueError, match="exceeds the DP token slot"):
        parallel.gather_engram_hashes(hashes)
    context.dp_metadata = None
    assert parallel.gather_engram_hashes(hashes, dp_shared_memory=True) is hashes
    monkeypatch.setattr(parallel, "get_engram_dp_group", lambda: None)
    assert parallel.gather_engram_hashes(hashes) is hashes


@pytest.mark.parametrize("pcp_size,counts", [(4, (3, 0, 1, 0)), (2, (6, 6, 6, 6))])
def test_dp_pcp_split_table_round_trip_preserves_query_and_head_order(runtime, monkeypatch, pcp_size, counts):
    _, _, context = runtime
    dp = parallel.get_dp_group()
    pcp = SimpleNamespace(world_size=pcp_size)
    monkeypatch.setattr(parallel, "get_pcp_group", lambda: pcp)
    context.additional_kwargs = {"max_tokens_across_pcp": 8}
    dp.world_size = 1 if pcp_size == 4 else 4
    if dp.world_size == 1:
        context.dp_metadata = None
    else:
        # This node owns DP ranks 2 and 3, whose common slot is 8.
        context.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([15, 14, 6, 8])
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
        dp.rank_in_group = 0 if dp.world_size == 1 else 2 + rank // pcp_size
        pcp.rank_in_group = rank % pcp_size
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
