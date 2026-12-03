# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression contracts for HBM-only prefix eviction before RPC return."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest


def sentinel_for(manager, plans, events):
    from vllm_ascend.core.hbm_recovery import AscendEngineCoreSentinel

    def rpc(method, **kwargs):
        if method == "handle_ft_command":
            events.append("workers")
        else:
            events.append("plans")
            return plans

    sentinel = AscendEngineCoreSentinel.__new__(AscendEngineCoreSentinel)
    sentinel.engine = NS(
        model_executor=NS(collective_rpc=rpc), batch_queue=None, scheduler=NS(kv_cache_manager=manager)
    )
    sentinel._initial_dp_size = 1
    sentinel._reinit_groups = Mock()
    return sentinel


def request(instruction="retry", abort=True):
    return NS(instruction=instruction, request_id="round", params={"abort": abort})


@pytest.mark.parametrize("mode", ["hbm", "other_dp", "ordinary", "scale_down"])
def test_prefix_eviction_precedes_vote(mode):
    events = []
    blocks = [3] if mode == "hbm" else []
    plan = dict(request_id="round", blocks=blocks, hbm_detected=mode in ("hbm", "other_dp"))
    manager = NS(block_pool=NS(blocks=range(8)), evict_blocks=lambda ids: events.append(ids))
    sentinel = sentinel_for(manager, [plan, plan], events)
    sentinel._recover_and_vote(request("scale_down" if mode == "scale_down" else "retry"), False)
    expected = ["workers"] if mode == "scale_down" else ["workers", "plans"]
    assert events == (expected + [set(blocks)] if plan["hbm_detected"] else expected)


@pytest.mark.parametrize("failure", ["missing", "stale", "disagree", "invalid_id", "evict", "no_abort"])
def test_prefix_eviction_failure_prevents_resume(failure):
    events = []
    plan = dict(
        request_id="stale" if failure == "stale" else "round",
        blocks=[8 if failure == "invalid_id" else 1],
        hbm_detected=True,
    )
    plans = [] if failure == "missing" else [plan, {} if failure == "disagree" else plan]
    manager = NS(
        block_pool=NS(blocks=range(8)), evict_blocks=Mock(side_effect=RuntimeError() if failure == "evict" else None)
    )
    sentinel = sentinel_for(manager, plans, events)
    with pytest.raises(RuntimeError):
        sentinel._recover_and_vote(request(abort=failure != "no_abort"), False)
    with pytest.raises(RuntimeError, match="engine restart required"):
        sentinel._recover_and_vote(request("scale_down"), False)


@pytest.mark.parametrize("damaged_index", [0, 1])
def test_warmed_prompt_recomputed_after_recovery(damaged_index):
    """Use the native cache index to reject a damaged page on the same prompt."""
    # Keep native dependencies isolated from the lightweight RPC contract tests.
    torch = pytest.importorskip("torch")
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1 import kv_cache_interface as kvi
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    block_size = 16
    tokens = list(range(2 * block_size + 1))
    init_none_hash(sha256)

    def prompt(request_id):
        return Request(
            request_id=request_id,
            prompt_token_ids=tokens.copy(),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=get_request_block_hasher(block_size, sha256),
        )

    layout = dict(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    if hasattr(kvi, "KVCacheGroup"):
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        group = kvi.KVCacheGroup({"layer": kvi.AttentionSpec(**layout)}, FullAttentionManager.config(), block_size)
    else:
        group = kvi.KVCacheGroupSpec(["layer"], kvi.FullAttentionSpec(**layout))
    manager = KVCacheManager(
        kvi.KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=[group]),
        max_model_len=64,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )
    warm = prompt("warm")
    assert manager.allocate_slots(warm, num_new_tokens=len(tokens)) is not None
    ids = manager.get_block_ids(warm.request_id)[0]
    manager.cache_blocks(warm, len(tokens))
    manager.free(warm)
    cached, num_cached, *_ = manager.get_computed_blocks(prompt("before"))
    assert num_cached == 2 * block_size
    damaged_id = ids[damaged_index]
    assert damaged_id in cached.get_block_ids()[0]

    plan = dict(request_id="round", blocks=[damaged_id], hbm_detected=True)
    sentinel_for(manager, [plan, plan], [])._recover_and_vote(request(), False)

    repeated = prompt("after")
    cached, num_cached, *_ = manager.get_computed_blocks(repeated)
    assert num_cached == damaged_index * block_size
    assert damaged_id not in cached.get_block_ids()[0]
    assert (
        manager.allocate_slots(
            repeated,
            num_new_tokens=len(tokens) - num_cached,
            num_new_computed_tokens=num_cached,
            new_computed_blocks=cached,
        )
        is not None
    )
    # The damaged suffix is scheduled for recomputation, not reused as KV.
    manager.cache_blocks(repeated, len(tokens))
    manager.free(repeated)
    assert manager.get_computed_blocks(prompt("rewarmed"))[1] == 2 * block_size
