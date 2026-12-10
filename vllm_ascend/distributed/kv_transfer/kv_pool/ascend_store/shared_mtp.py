# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Identity of a draft page whose final slots consume subsequent input tokens."""

from vllm.utils.hashing import sha256_cbor
from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import block_hash_to_str


def transfers_mtp_cache(config):
    transfer = config.kv_transfer_config
    speculative = getattr(config, "speculative_config", None)
    return (
        getattr(transfer, "kv_connector", None) == "LayerwisePoolConnector"
        and getattr(speculative, "method", None) == "mtp"
    )


def draft_key_suffixes(request, block_size: int, lookahead: int, token_limit: int | None = None) -> list[int | str]:
    """One suffix per full Core hash block with a known prefill lookahead."""
    tokens = request.all_token_ids
    limit = len(tokens) if token_limit is None else min(token_limit, len(tokens))
    stop = limit - lookahead + 1
    if lookahead == 1 and not request.mm_features and request.prompt_embeds is None:
        # Core's prefix hash already identifies the adapter and cache salt.
        return list(tokens[block_size:stop:block_size]) if stop > block_size else []

    suffixes = []
    for end in range(block_size, stop, block_size):
        extras, _ = generate_block_hash_extra_keys(request, end, end + lookahead, 0)
        suffixes.append(sha256_cbor((tuple(tokens[end : end + lookahead]), extras)).hex())
    return suffixes


def draft_block_digest(hashes, index, suffixes):
    if index >= len(hashes) or index >= len(suffixes):
        return None
    return f"mtp2_{block_hash_to_str(hashes[index])}_{suffixes[index]}"
