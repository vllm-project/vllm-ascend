# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.core.scheduler_dynamic_batch import SchedulerDynamicBatch


def _make_scheduler(
    block_size: int,
    *,
    num_blocks: int = 4,
    max_num_seqs: int = 1,
    policy: str = "fcfs",
    mamba_prefix_cache: bool = False,
) -> SchedulerDynamicBatch:
    spec: MambaSpec | FullAttentionSpec
    if mamba_prefix_cache:
        spec = MambaSpec(block_size=block_size, shapes=((1,),), dtypes=(torch.float32,), mamba_cache_mode="all")
    else:
        spec = FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        ec_transfer_config=None,
        kv_events_config=None,
        speculative_config=None,
        lora_config=None,
        observability_config=SimpleNamespace(kv_cache_metrics=False),
        use_v2_model_runner=False,
        max_concurrent_batches=1,
    )
    config.model_config = SimpleNamespace(
        max_model_len=2 * block_size, is_encoder_decoder=False, enable_return_routed_experts=False
    )
    config.scheduler_config = SimpleNamespace(
        policy=policy,
        max_num_seqs=max_num_seqs,
        async_scheduling=False,
        max_num_scheduled_tokens=None,
        max_num_batched_tokens=2 * block_size,
        scheduler_reserve_full_isl=False,
        SLO_limits_for_dynamic_batch=0,
        long_prefill_token_threshold=0,
        enable_chunked_prefill=True,
    )
    config.cache_config = SimpleNamespace(
        num_gpu_blocks=num_blocks, enable_prefix_caching=mamba_prefix_cache, mamba_cache_mode="all"
    )
    config.parallel_config = SimpleNamespace(
        data_parallel_index=0, decode_context_parallel_size=1, prefill_context_parallel_size=1, pipeline_parallel_size=1
    )
    mm_registry = MagicMock()
    mm_registry.supports_multimodal_inputs.return_value = False
    return SchedulerDynamicBatch(config, kv_cache_config, MagicMock(), block_size, mm_registry=mm_registry)


def _make_request(request_id: str, prompt_len: int, priority: int = 0) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(prompt_len)),
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        priority=priority,
    )


def test_schedule_after_async_kv_receive():
    block_size = 16
    scheduler = _make_scheduler(block_size)
    scheduler.connector = MagicMock()
    scheduler.connector.get_num_new_matched_tokens.return_value = (block_size, True)
    scheduler.connector.take_events.return_value = ()
    request = _make_request("async-kv", block_size + 1)
    scheduler.add_request(request)

    # The first step reserves a remote block without scheduling model work.
    first_step = scheduler.schedule()
    assert first_step.num_scheduled_tokens == {}
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.num_computed_tokens == block_size

    # Signal completion as the worker would. Only the uncached token remains.
    scheduler.finished_recving_kv_req_ids.add(request.request_id)
    output = scheduler.schedule()

    assert request.status == RequestStatus.RUNNING
    assert output.num_scheduled_tokens == {request.request_id: 1}
    assert output.scheduled_new_reqs[0].num_computed_tokens == block_size
    scheduler.connector.get_num_new_matched_tokens.assert_called_once_with(request, 0)


def test_priority_preemption_restores_scheduling_state():
    block_size = 16
    # One null block, one per request and one spare for the next decode.
    scheduler = _make_scheduler(block_size, num_blocks=5, max_num_seqs=3, policy="priority")
    victim = _make_request("victim", block_size - 1, priority=2)
    urgent = _make_request("urgent", block_size, priority=0)
    follower = _make_request("follower", block_size - 1, priority=1)

    # Admit the victim first so it takes the spare block before urgent needs it.
    scheduler.add_request(victim)
    scheduler.schedule()
    victim.append_output_token_ids(1)
    scheduler.add_request(urgent)
    scheduler.add_request(follower)
    scheduler.schedule()
    for request in (victim, urgent, follower):
        request.append_output_token_ids(1)

    # The follower needs both tokens refunded by preemption and a corrected loop index.
    scheduler.max_num_scheduled_tokens = 3
    victim.spec_token_ids = [2]
    follower.spec_token_ids = [3]
    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"urgent": 1, "follower": 2}
    assert output.total_num_scheduled_tokens == 3
    assert output.scheduled_cached_reqs.req_ids == ["urgent", "follower"]
    assert output.scheduled_spec_decode_tokens == {"follower": [3]}
    assert output.preempted_req_ids == {victim.request_id}
    assert list(scheduler.waiting) == [victim]
    assert victim.status == RequestStatus.PREEMPTED
    assert victim.num_computed_tokens == 0
    assert victim.num_preemptions == 1
    assert victim.spec_token_ids == []


def test_fcfs_preemption_requeues_current_request_once():
    block_size = 16
    # The prompt fills the only usable block, leaving no room for decode.
    scheduler = _make_scheduler(block_size, num_blocks=2)
    request = _make_request("fcfs", block_size)
    scheduler.add_request(request)
    scheduler.schedule()
    request.append_output_token_ids(1)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {}
    assert output.preempted_req_ids == {request.request_id}
    assert list(scheduler.waiting) == [request]
    assert request.num_preemptions == 1


def test_mamba_prefix_is_reusable_only_on_the_next_step():
    block_size = 16
    scheduler = _make_scheduler(block_size, max_num_seqs=2, mamba_prefix_cache=True)
    first = _make_request("first", block_size + 1)
    second = _make_request("second", block_size + 1)
    for request in (first, second):
        request.block_hashes = [BlockHash(b"shared-prefix")]
        scheduler.add_request(request)

    # Mamba cannot reuse state that another request is still computing.
    first_step = scheduler.schedule()
    assert first_step.num_scheduled_tokens == {"first": block_size + 1}
    assert second.status == RequestStatus.WAITING

    first.append_output_token_ids(1)
    next_step = scheduler.schedule()
    assert next_step.num_scheduled_tokens == {"first": 1, "second": 1}
    assert next_step.scheduled_new_reqs[0].num_computed_tokens == block_size
