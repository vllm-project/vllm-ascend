# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Real-Scheduler regressions for the V2 Mooncake connectors.

Mirrors tests/ut/distributed/kv_transfer/kv_p2p/test_hybrid_prefix_truncation.py: the producer
scheduler truncates the last prompt token before the local prefix-cache
lookup. Building the real Scheduler mutates process-global state (KVCacheSpec
registry, prefix-cache hash seed); the autouse fixture below restores it.
"""

from unittest.mock import MagicMock

import pytest
import torch
from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_scheduler,
    create_vllm_config,
)
from tests.ut.distributed.kv_transfer.kv_p2p.mooncake import test_push_sending
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    KVCacheGroupSpec,
    KVCacheSpecRegistry,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec

# Factory registration names -> registered class, mirroring
# vllm_ascend/distributed/kv_transfer/__init__.py: both load the same V2
# pull connector implementation.
CONNECTOR_CLASSES = {
    "MooncakeConnectorV2": "MooncakeConnector",
    "MooncakePullConnector": "MooncakePullConnector",
}
NUM_SPECULATIVE_TOKENS = 5
RING_BLOCK_SIZE = 32
WARM_PREFIX_BLOCKS = 5
HIT_BOUNDARY_BLOCKS = 4
worker = test_push_sending.worker


@pytest.fixture(autouse=True)
def _preserve_global_kv_state():
    """Restore the KVCacheSpec registry and prefix-cache hash state on exit."""
    registries = (KVCacheSpecRegistry._managers, KVCacheSpecRegistry._uniform_types)
    saved_registries = [registry.copy() for registry in registries]
    none_hash_seed = kv_cache_utils._NONE_HASH_SEED
    none_hash = getattr(kv_cache_utils, "NONE_HASH", None)
    yield
    for registry, saved in zip(registries, saved_registries, strict=True):
        registry.clear()
        registry.update(saved)
    kv_cache_utils._NONE_HASH_SEED = none_hash_seed
    if none_hash is not None:
        kv_cache_utils.NONE_HASH = none_hash
    elif hasattr(kv_cache_utils, "NONE_HASH"):
        del kv_cache_utils.NONE_HASH


@pytest.mark.parametrize("block_size", [128, 64])
@pytest.mark.parametrize("kv_connector", list(CONNECTOR_CLASSES))
@pytest.mark.parametrize("speculative_method", [None, "mtp", "dspark"])
def test_prefill_truncation_precedes_local_prefix_lookup(speculative_method, kv_connector, block_size, monkeypatch):
    monkeypatch.setattr(KVConnectorFactory, "_registry", KVConnectorFactory._registry.copy())
    # Exercise the Ascend implementation even when vLLM has registered the same name.
    KVConnectorFactory._registry.pop(kv_connector, None)
    KVConnectorFactory.register_connector(
        kv_connector,
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector",
        CONNECTOR_CLASSES[kv_connector],
    )
    config = create_vllm_config(
        max_num_batched_tokens=2 * block_size,
        block_size=block_size,
        speculative_method=speculative_method,
        num_speculative_tokens=NUM_SPECULATIVE_TOKENS,
        kv_transfer_config=KVTransferConfig(kv_connector=kv_connector, kv_role="kv_producer"),
    )
    config.model_config.hf_config.compress_ratios = [1, 2]
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    full = AscendMLAAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    swa = AscendSlidingWindowMLASpec(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, sliding_window=block_size
    )
    ring = CircularBufferSpec(
        block_size=RING_BLOCK_SIZE, num_kv_heads=1, head_size=16, head_size_v=0, dtype=torch.float32
    )
    plan = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], full),
            KVCacheGroupSpec(["state"], ring),
            KVCacheGroupSpec(["swa"], swa, is_eagle_group=speculative_method is not None),
        ],
    )
    plan.kv_transfer_config = config.kv_transfer_config
    config.cache_config.num_gpu_blocks = plan.num_blocks
    register_all_kvcache_specs(None)
    init_none_hash(sha256)
    resolved_block_size, hash_size = resolve_kv_cache_block_sizes(plan, config)
    # Match EngineCore initialization because the connector reads the cache config.
    plan.hash_block_size = hash_size
    scheduler = Scheduler(
        config, plan, StructuredOutputManager(config), block_size=resolved_block_size, hash_block_size=hash_size
    )
    # The producer scheduler normally starts its metadata thread when workers
    # register; this regression exercises scheduling only, so stub the thread.
    scheduler.connector.connector_scheduler._sending_thread = MagicMock(get_and_clear_finished_requests=lambda: set())

    def run(req_id, length):
        request = Request(
            request_id=req_id,
            prompt_token_ids=list(range(length)),
            pooling_params=None,
            sampling_params=SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": {"do_remote_decode": True}}),
            block_hasher=get_request_block_hasher(hash_size, sha256, config.num_hash_lookahead_tokens),
        )
        scheduler.add_request(request)
        starts = []
        for _ in range(12):
            output = scheduler.schedule()
            scheduled = output.num_scheduled_tokens.get(req_id, 0)
            if scheduled:
                starts.append(request.num_computed_tokens - scheduled)
            result = create_model_runner_output([request] if scheduled else [])
            if scheduled and request.num_computed_tokens < request.num_prompt_tokens:
                result.sampled_token_ids = [[]]
            scheduler.update_from_output(output, result)
            if request.is_finished():
                # Remote transport completion is downstream of the failing lookup.
                output = scheduler.schedule()
                result = create_model_runner_output([])
                result.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
                scheduler.update_from_output(output, result)
                scheduler.schedule()
                break
        assert request.is_finished()
        assert request.num_prompt_tokens == length - 1
        assert_scheduler_empty(scheduler)
        return starts

    def expected_first_start(raw_length):
        # One token truncated by the producer, one reserved by the
        # always-recomputed last token, then floored to the block boundary.
        return (raw_length - 2) // block_size * block_size

    run("warm", WARM_PREFIX_BLOCKS * block_size + 1)
    starts = run("hit", HIT_BOUNDARY_BLOCKS * block_size + 1)
    assert starts[0] == expected_first_start(HIT_BOUNDARY_BLOCKS * block_size + 1)
    assert run("shorter", HIT_BOUNDARY_BLOCKS * block_size)[0] == expected_first_start(HIT_BOUNDARY_BLOCKS * block_size)
    assert run("longer", HIT_BOUNDARY_BLOCKS * block_size + 2)[0] == expected_first_start(
        HIT_BOUNDARY_BLOCKS * block_size + 2
    )


@pytest.mark.parametrize("warm_blocks", [0, 1, 2])
def test_push_same_step_prefix_contents(worker, monkeypatch, warm_blocks):
    """Only previously populated pages of B may be sent before A runs forward."""
    name = "MooncakePushConnector"
    monkeypatch.setattr(KVConnectorFactory, "_registry", KVConnectorFactory._registry.copy())
    KVConnectorFactory._registry.pop(name, None)
    KVConnectorFactory.register_connector(name, "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector", name)
    size = worker.transfer_metadata.block_size
    config = create_vllm_config(
        block_size=size, kv_transfer_config=KVTransferConfig(kv_connector=name, kv_role="kv_producer")
    )
    register_all_kvcache_specs(None)
    init_none_hash(sha256)
    scheduler = create_scheduler(config, num_blocks=100)

    def add(req_id, length, params=None):
        req = Request(
            request_id=req_id,
            prompt_token_ids=list(range(length)),
            pooling_params=None,
            sampling_params=SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": params}),
            block_hasher=get_request_block_hasher(size, sha256, config.num_hash_lookahead_tokens),
        )
        scheduler.add_request(req)
        return req

    if warm_blocks:
        warm = add("warm", warm_blocks * size)
        scheduler.update_from_output(scheduler.schedule(), create_model_runner_output([warm]))
    # Leave one extra token so the last-token recompute rule allows A
    # to reuse both pages in the fully warm control case.
    add("A", 2 * size + 1)
    params = test_push_sending.target_params()
    params.update(do_remote_decode=True, remote_block_ids=[[10, 11, 12]], remote_num_external_tokens=3 * size)
    add("B", 3 * size, params)
    output = scheduler.schedule()
    ids = scheduler.kv_cache_manager.get_block_ids("B")[0]
    assert ids[:2] == scheduler.kv_cache_manager.get_block_ids("A")[0][:2]
    assert output.num_scheduled_tokens["A"] == (2 - warm_blocks) * size + 1
    assert output.num_scheduled_tokens["B"] == size

    # The worker fixture uses synthetic P/D base addresses and 32-byte pages.
    stride = worker.transfer_metadata.block_strides[0][0]
    src = bytearray([5] * (100 * stride))
    dst = bytearray(3 * stride)
    fresh = bytes([7]) * stride

    def populate(blocks):
        for block in blocks:
            src[block * stride : (block + 1) * stride] = fresh

    def write(session, sources, targets, lengths):
        for p, d, n in zip(sources, targets, lengths, strict=True):
            start = d - 10000 - 10 * stride
            dst[start : start + n] = src[p - 1000 : p - 1000 + n]
        return 0

    populate(ids[:warm_blocks])
    worker.engine.batch_transfer_sync_write.side_effect = write
    worker.start_load_kv(output.kv_connector_metadata)
    dest = worker._reqs_send_state["d-request"].destinations[(0, 0, 0)]
    test_push_sending.drive(worker, lambda: dest.required_layers is not None and not worker._pending_sends)
    before = bytes(dst)
    populate(ids[warm_blocks:])
    worker.save_kv_layer("model.layers.0.attn")
    worker.wait_for_save()
    test_push_sending.wait_for_completions(worker)
    assert dst == fresh * 3
    assert before == fresh * warm_blocks + bytes((3 - warm_blocks) * stride)
    worker._send_done.assert_called_once()
