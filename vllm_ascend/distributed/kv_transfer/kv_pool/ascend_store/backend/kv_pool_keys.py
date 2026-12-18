# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import base64
import hashlib
import threading
from collections.abc import Mapping
from typing import Any

import regex as re

# Whitelist the two full-key grammars that reach supported KV pool SDKs.
# Besides preventing unsupported key families from being rewritten, anchoring
# the complete string ensures that DSpark's identity digest cannot be mistaken
# for the block digest. Keep these patterns aligned with PoolKey.to_string(),
# make_full_key(), and LayerwiseKeyBuilder._add_shard_coordinates().
_ORDINARY_FULL_KEY = re.compile(
    r"^.+@dcp:\d+@head_or_tp_rank:\d+@pp_rank:\d+@group:\d+"
    r"@cache_role:[^@]+@cache_family:[^@]+@(?P<hash>[0-9a-f]{64})$"
)
_LAYERWISE_FULL_KEY = re.compile(
    r"^.+?(?:@\d+)?(?:@pp\d+)?@(?P<hash>[0-9a-f]{64})@\d+"
    r"(?:@layout:[^@]+)?"
    r"(?:@pcp_size:\d+@pcp_rank:\d+)?"
    r"(?:@dcp_size:\d+@dcp_rank:\d+)?$"
)
_SUPPORTED_KEY_PATTERNS = (_ORDINARY_FULL_KEY, _LAYERWISE_FULL_KEY)
_KEY_FORMAT_CONFIG = "kv_pool_key_format"
_COMPACT_FORMAT = "compact-template-sha256-128"
_SHARD_ID_BYTES = 16
# Protocol data, not a backend name: changing this historical domain would
# change every fingerprint and split existing compact-pool key namespaces.
_SHARD_ID_DOMAIN = b"vllm-ascend:memcache-key-compaction:v1\0"
_LENGTH_BYTES = 8


def _derive_shard_id(prefix: str, suffix: str) -> bytes:
    """Return a stable, domain-separated fingerprint of one physical shard."""
    digest = hashlib.sha256(_SHARD_ID_DOMAIN)
    for field in (prefix, suffix):
        encoded = field.encode("utf-8")
        digest.update(len(encoded).to_bytes(_LENGTH_BYTES, "big"))
        digest.update(encoded)
    return digest.digest()[:_SHARD_ID_BYTES]


class KVPoolKeyCodec:
    """Compact supported keys using automatically recorded shard fingerprints.

    The cache contains one entry per physical key template, not per block. Its
    deterministic IDs are identical in independently initialized processes.
    """

    def __init__(self) -> None:
        self._ids: dict[tuple[str, str], bytes] = {}
        self._shards: dict[bytes, tuple[str, str]] = {}
        self._recording_lock = threading.Lock()

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> KVPoolKeyCodec | None:
        additional_config: Mapping[str, Any] = getattr(vllm_config, "additional_config", None) or {}
        return cls() if additional_config.get(_KEY_FORMAT_CONFIG) == _COMPACT_FORMAT else None

    def _shard_id(self, shard: tuple[str, str]) -> bytes:
        try:
            return self._ids[shard]
        except KeyError:
            pass

        # Recording is cold-path only. Readers share immutable bytes objects;
        # the double check avoids duplicate entries when threads discover the
        # same template concurrently.
        with self._recording_lock:
            shard_id = self._ids.get(shard)
            if shard_id is not None:
                return shard_id
            shard_id = _derive_shard_id(*shard)
            previous = self._shards.get(shard_id)
            if previous is not None and previous != shard:
                raise ValueError("KV pool key compaction shard fingerprint collision")
            self._shards[shard_id] = shard
            self._ids[shard] = shard_id
            return shard_id

    def encode(self, key: str) -> str:
        match = None
        for pattern in _SUPPORTED_KEY_PATTERNS:
            match = pattern.fullmatch(key)
            if match is not None:
                break
        # Partial, DSpark, and unknown key families retain their original
        # identity instead of being partially rewritten.
        if match is None:
            return key
        shard = (key[: match.start("hash")], key[match.end("hash") :])
        payload = self._shard_id(shard) + bytes.fromhex(match.group("hash"))
        return "~" + base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
