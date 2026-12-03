# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression contracts for DP-local prefix reset before the recovery vote."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest


def sentinel_for(manager, hits, events):
    from vllm_ascend.core.hbm_recovery import AscendEngineCoreSentinel

    workers = [NS(worker_sentinel=NS(prefix_reset_required=hit)) for hit in hits]

    def rpc(method, **kwargs):
        if method == "handle_ft_command":
            events.append("workers")
        else:
            events.append("hits")
            return [method(worker) for worker in workers]

    sentinel = AscendEngineCoreSentinel.__new__(AscendEngineCoreSentinel)
    sentinel.engine = NS(model_executor=NS(collective_rpc=rpc), batch_queue=None, scheduler=manager)
    sentinel._initial_dp_size = 1
    sentinel._reinit_groups = Mock()
    return sentinel


def request(instruction="retry", abort=True):
    return NS(instruction=instruction, request_id="round", params={"abort": abort})


@pytest.mark.parametrize("mode", ["hbm", "other_dp", "ordinary", "scale_down"])
def test_prefix_reset_precedes_vote(mode):
    events = []
    hits = [False, mode == "hbm"]
    scheduler = NS(reset_prefix_cache=Mock(return_value=True))
    sentinel = sentinel_for(scheduler, hits, events)
    sentinel._recover_and_vote(request("scale_down" if mode == "scale_down" else "retry"), False)
    assert events == (["workers"] if mode == "scale_down" else ["workers", "hits"])
    assert scheduler.reset_prefix_cache.call_count == int(mode == "hbm")


@pytest.mark.parametrize("failure", ["missing", "invalid", "in_use", "no_abort"])
def test_prefix_reset_failure_prevents_resume(failure):
    hits = [] if failure == "missing" else [None] if failure == "invalid" else [True]
    scheduler = NS(reset_prefix_cache=Mock(return_value=failure != "in_use"))
    sentinel = sentinel_for(scheduler, hits, [])
    with pytest.raises(RuntimeError):
        sentinel._recover_and_vote(request(abort=failure != "no_abort"), False)
    with pytest.raises(RuntimeError, match="engine restart required"):
        sentinel._recover_and_vote(request("scale_down"), False)


def test_warmed_prompt_recomputed_after_recovery():
    """Repeat a warmed prompt after resetting all cached prefixes."""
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
    manager.cache_blocks(warm, len(tokens))
    manager.free(warm)
    cached, num_cached, *_ = manager.get_computed_blocks(prompt("before"))
    assert num_cached == 2 * block_size
    sentinel_for(manager, [False, True], [])._recover_and_vote(request(), False)

    repeated = prompt("after")
    cached, num_cached, *_ = manager.get_computed_blocks(repeated)
    assert num_cached == 0
    assert (
        manager.allocate_slots(
            repeated,
            num_new_tokens=len(tokens) - num_cached,
            num_new_computed_tokens=num_cached,
            new_computed_blocks=cached,
        )
        is not None
    )
    # The full prompt is scheduled for recomputation.
    manager.cache_blocks(repeated, len(tokens))
    manager.free(repeated)
    assert manager.get_computed_blocks(prompt("rewarmed"))[1] == 2 * block_size
