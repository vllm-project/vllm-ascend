# SPDX-License-Identifier: Apache-2.0
from copy import copy
from weakref import WeakKeyDictionary

from vllm.config import VllmConfig
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import BlockHash, get_request_block_hasher
from vllm.v1.request import Request

from vllm_ascend.utils import vllm_version_is


def partial_pool_lookahead(config: VllmConfig, partial_hits: bool) -> int:
    """Extra lookahead required by the store when Core uses plain HBM hashes."""
    # Newer Core computes exactly the drafter's dependency for every backend.
    if not vllm_version_is("0.34.0") or not partial_hits or config.num_hash_lookahead_tokens:
        return 0
    needs_eagle_block_drop = getattr(config.speculative_config, "needs_eagle_block_drop", None)
    if needs_eagle_block_drop is not None and needs_eagle_block_drop() is True:
        return config.num_prefill_lookahead_tokens
    return 0


class PoolBlockHashes:
    """Core lookahead hashes for external pages, independent of the HBM chain."""

    def __init__(self, config: VllmConfig, hash_block_size: int, lookahead: int) -> None:
        self.hash_block_size = hash_block_size
        self.lookahead = lookahead
        self._hasher = get_request_block_hasher(
            hash_block_size, get_hash_fn_by_name(config.cache_config.prefix_caching_hash_algo), lookahead
        )
        self._requests: WeakKeyDictionary[Request, list[BlockHash]] = WeakKeyDictionary()

    def __call__(self, request: Request) -> list[BlockHash]:
        # Streaming updates can replace a previously hashed lookahead token.
        hashes = [] if request.resumable else self._requests.setdefault(request, [])
        if (request.num_tokens - self.lookahead) // self.hash_block_size > len(hashes):
            view = copy(request)
            view.block_hashes = hashes
            hashes.extend(self._hasher(view))
        return hashes
