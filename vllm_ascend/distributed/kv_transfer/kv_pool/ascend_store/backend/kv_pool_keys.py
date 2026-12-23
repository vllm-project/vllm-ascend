# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import base64
import hashlib
import threading
from collections.abc import Mapping
from typing import Any

import regex as re

# Locate a canonical SHA-256 hex digest as a complete @-delimited field. The
# surrounding template deliberately has no fixed grammar: future coordinates
# belong to the prefix/suffix without requiring a codec change. Keeping the
# field boundaries prevents a digest embedded in a namespace from being
# mistaken for the block digest.
_BLOCK_HASH = re.compile(r"(?<=@)[0-9a-f]{64}(?=@|$)")
_PARTIAL_KEY_MARKER = "@partial@"
_KEY_FORMAT_CONFIG = "kv_pool_key_format"
_LEGACY_FORMAT = "legacy"
_COMPACT_FORMAT = "compact-template-sha256-128"
_SHARD_ID_BYTES = 16
# Domain separation for the neutral KV pool compact-key wire format. This is
# protocol data: changing it changes every fingerprint and compact key.
_SHARD_ID_DOMAIN = b"vllm-ascend:kv-pool-key-compaction:v1\0"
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
        transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        extra_config: Mapping[str, Any] = getattr(transfer_config, "kv_connector_extra_config", None) or {}
        key_format = extra_config.get(_KEY_FORMAT_CONFIG, _LEGACY_FORMAT)
        if key_format == _LEGACY_FORMAT:
            return None
        if key_format == _COMPACT_FORMAT:
            return cls()
        raise ValueError(
            f"Invalid {_KEY_FORMAT_CONFIG} {key_format!r} in kv_connector_extra_config: "
            f"expected {_LEGACY_FORMAT!r} or {_COMPACT_FORMAT!r}"
        )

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
        # Request-scoped partial objects are renamed to their full hash key
        # only after the last write commits; never compact a hash-looking
        # request ID as though it were the final block digest.
        if _PARTIAL_KEY_MARKER in key:
            return key
        matches = list(_BLOCK_HASH.finditer(key))
        # DSpark has separate identity and block digests. Any other ambiguous
        # multi-digest format also remains untouched rather than guessing.
        if len(matches) != 1:
            return key
        match = matches[0]
        shard = (key[: match.start()], key[match.end() :])
        payload = self._shard_id(shard) + bytes.fromhex(match.group())
        return "~" + base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
