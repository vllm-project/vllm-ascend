# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native scheduler/manager checkpoint materialization with HBM APC disabled."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import CacheConfig, SchedulerConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request

from vllm_ascend.patch.platform import patch_mamba_block_aligned_split as patch
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="Native manager policy is on main")
BLOCK_SIZE = 2176


def _native_scheduler(monkeypatch, dcp, *, store=True, apc=False, patched=True, mamba=True):
    from vllm.v1.core import single_type_kv_cache_manager as managers
    from vllm.v1.core.sched import scheduler as core
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec

    from vllm_ascend.patch.platform import patch_balance_schedule

    init_none_hash(sha256)
    attention = AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32)
    groups = [KVCacheGroup.from_layers({"attention": managers.FullAttentionManager.layer_config(attention)})]
    if mamba:
        state = MambaSpec(block_size=BLOCK_SIZE, shapes=((1,),), dtypes=(torch.float32,))
        groups.append(
            KVCacheGroup.from_layers(
                {
                    "kda": managers.MambaManager.layer_config(
                        state, enable_prefix_caching=store or apc, num_speculative_blocks=5
                    )
                }
            )
        )
    cache = CacheConfig(block_size=BLOCK_SIZE, enable_prefix_caching=apc)
    cache.num_gpu_blocks = 256
    cache.mamba_block_size = 133120  # The scheduler-side validated default remains untouched.
    config = SimpleNamespace(
        cache_config=cache,
        scheduler_config=SchedulerConfig(
            max_model_len=133120,
            max_num_batched_tokens=34816,
            max_num_seqs=4,
            long_prefill_token_threshold=0,
            is_encoder_decoder=False,
            enable_chunked_prefill=True,
        ),
        model_config=SimpleNamespace(
            uses_mrope=False,
            is_encoder_decoder=False,
            max_model_len=133120,
            runner_type="generate",
            is_diffusion=False,
            supports_multimodal_inputs=False,
            return_sampling_mask=False,
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(index_kpool=4, index_topk=2048),
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=4,
            pipeline_parallel_size=2,
            data_parallel_size=1,
            data_parallel_index=0,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="AscendStoreConnector" if store else "MooncakeConnectorV2",
            kv_role="kv_producer",
            is_kv_producer=True,
            is_kv_consumer=False,
            kv_load_failure_policy="recompute",
        ),
        lora_config=None,
        kv_events_config=None,
        ec_events_config=None,
        ec_transfer_config=None,
        speculative_config=None,
        observability_config=SimpleNamespace(
            per_request_spec_decode_metrics=False, kv_cache_metrics=False, enable_mfu_metrics=False
        ),
        ec_manager_config=SimpleNamespace(get_encoder_cache_manager_obj=lambda: None),
        aux_output_config=SimpleNamespace(enabled=False),
        is_mm_encoder_only=False,
        num_scheduled_spec_tokens=0,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        num_hash_lookahead_tokens=0,
        max_in_flight_tokens=0,
        max_concurrent_batches=2,
        additional_config={},
        profiler_config=SimpleNamespace(profiler=None),
    )
    native = KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        hash_block_size=BLOCK_SIZE,
        cache_hit_alignment_tokens=BLOCK_SIZE * dcp,
    )
    connector = MagicMock(requires_kv_delivery=False)
    connector.supports_divergent_local_hybrid_hits = False
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.build_connector_meta.return_value = None
    connector.take_events.return_value = ()
    # Only transport creation is replaced; real Scheduler/KVCacheManager and
    # native per-group managers perform all policy/allocation work below.
    monkeypatch.setattr(core.KVConnectorFactory, "create_connector", lambda **_kwargs: connector)
    monkeypatch.setattr(
        patch_balance_schedule,
        "init_ascend_config",
        lambda _config: SimpleNamespace(
            scheduler_config=SimpleNamespace(short_request_first_config=SimpleNamespace(enabled=False))
        ),
    )
    scheduler = core.Scheduler.__new__(core.Scheduler)
    init = core.Scheduler.__init__ if patched else patch._original_scheduler_init
    init(scheduler, config, native, MagicMock(), block_size=BLOCK_SIZE * dcp, hash_block_size=BLOCK_SIZE)
    return scheduler


@pytest.mark.parametrize("dcp", [1, 4])
@pytest.mark.parametrize(
    "store,apc,mamba",
    [(True, False, True), (True, True, True), (False, False, True), (False, True, True), (True, False, False)],
)
def test_real_scheduler_keeps_hbm_policy_separate(monkeypatch, dcp, store, apc, mamba):
    scheduler = _native_scheduler(monkeypatch, dcp, store=store, apc=apc, mamba=mamba)
    assert scheduler.need_mamba_block_aligned_split is (mamba and (store or apc))
    assert (scheduler.pp_microbatch_cap is None) is scheduler.need_mamba_block_aligned_split
    assert scheduler.cache_config.enable_prefix_caching is apc
    assert scheduler.cache_config.mamba_block_size == 133120
    assert scheduler.kv_cache_manager.enable_caching is apc
    assert all(manager.enable_caching is apc for manager in scheduler.kv_cache_manager.coordinator.single_type_managers)
    if not apc:
        assert not scheduler.mamba_partial_cache_hit
        assert not scheduler.mamba_shared_prefix_checkpoint


@pytest.mark.parametrize(
    "dcp,prompt_tokens,boundary", [(1, 14756, 13056), (4, 14756, 8704), (1, 117975, 117504), (4, 117975, 113152)]
)
@pytest.mark.parametrize("budget", [1000, 34816])
def test_public_checkpoint_key_requires_actual_split(monkeypatch, dcp, prompt_tokens, boundary, budget):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import AscendStoreCoordinator
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
        ChunkedTokenDatabase,
        KeyMetadata,
        ReqMeta,
    )

    def public_keys(patched):
        scheduler = _native_scheduler(monkeypatch, dcp, patched=patched)
        request = Request(
            "warm",
            [1] * prompt_tokens,
            SamplingParams(max_tokens=1),
            None,
            block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
        )
        database = ChunkedTokenDatabase(
            [KeyMetadata("glm", 0, 0, 0), KeyMetadata("glm", 0, 0, 0)],
            [BLOCK_SIZE * dcp, BLOCK_SIZE],
            None,
            hash_block_size=BLOCK_SIZE,
        )
        database.cache_coordinator = AscendStoreCoordinator(
            scheduler.kv_cache_config.kv_cache_groups,
            scheduler.block_size,
            BLOCK_SIZE,
            database.block_size,
            ["default", "default"],
            retention_interval=0,
        )
        worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
        worker.cache_coordinator = database.cache_coordinator
        worker.token_database = database
        worker.cache_transfer_granularity = scheduler.block_size
        worker.grouped_block_size = database.block_size
        worker.group_uses_align_state = [False, True]
        worker.num_kv_cache_groups = 2
        worker.can_put = worker.layerwise_offload = worker.use_layerwise_transfer = True
        # This fixture contains only full attention and KDA, no sliding window.
        worker._get_continuation_window_pages = lambda *_args: []
        ends, keys = [], {}
        while request.num_computed_tokens < prompt_tokens:
            width = min(budget, prompt_tokens - request.num_computed_tokens)
            count = (
                scheduler._mamba_block_aligned_split(request, width)
                if scheduler.need_mamba_block_aligned_split
                else width
            )
            assert count > 0
            assert scheduler.kv_cache_manager.allocate_slots(request, count) is not None
            request.num_computed_tokens += count
            ends.append(request.num_computed_tokens)
            group = scheduler.kv_cache_manager.coordinator.single_type_managers[1]
            block_ids = [block.block_id for block in group.req_to_blocks[request.request_id]]
            # Layerwise Store publishes whole common pages. NULL recurrent
            # slots are omitted by the production key iterator.
            end = request.num_computed_tokens // scheduler.block_size * scheduler.block_size
            meta = ReqMeta(
                "warm",
                save_end_token=end,
                target_token_len=request.num_computed_tokens,
                can_save=True,
                num_prompt_tokens=prompt_tokens,
                block_ids_by_group=[[], block_ids],
            )
            masks = worker._compute_reachable_store_masks(meta)
            for _, stop, key, _, block_id in database.process_token_key_strings_with_block_ids(
                end, request.block_hashes, block_ids, kv_cache_group_id=1, skip_null_blocks=True, chunk_mask=masks[1]
            ):
                if patched:
                    assert stop in ends, "A private mid-block state must not become a public checkpoint"
                keys[stop] = (key, block_id)
        return scheduler, request, database, ends, keys

    _, _, _, old_ends, old_keys = public_keys(False)
    scheduler, request, database, ends, keys = public_keys(True)
    assert boundary not in old_ends
    if budget >= prompt_tokens:
        assert boundary not in old_keys
    assert boundary in ends and boundary in keys
    assert "@partial@" not in keys[boundary][0]
    # A different request with the same prefix must produce the same public key.
    sibling = Request(
        "hot",
        [1] * prompt_tokens + [2],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )
    lookup = list(database.process_token_key_strings(boundary, sibling.block_hashes, kv_cache_group_id=1))
    assert lookup[-1][2] == keys[boundary][0]
    assert request.request_id != sibling.request_id
    assert not scheduler.cache_config.enable_prefix_caching
    assert not scheduler.kv_cache_manager.enable_caching


@pytest.mark.parametrize("dcp,boundary", [(1, 13056), (4, 8704)])
@pytest.mark.parametrize("budget", [1000, 3000, 34816])
def test_real_waiting_and_running_schedule_reaches_checkpoint(monkeypatch, dcp, boundary, budget):
    from tests.ut.core.test_mamba_split_scheduler import _prefill_intervals

    scheduler = _native_scheduler(monkeypatch, dcp)
    scheduler.max_num_scheduled_tokens = budget
    request = Request(
        "warm",
        [1] * 14756,
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )
    intervals = _prefill_intervals(scheduler, request)
    assert boundary in [end for _, end in intervals]
    if budget >= request.num_prompt_tokens:
        assert intervals[0] == (0, boundary)
    if budget < scheduler.block_size:
        assert any(start % scheduler.block_size for start, _ in intervals)
    assert not scheduler.cache_config.enable_prefix_caching
