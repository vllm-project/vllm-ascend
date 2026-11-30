# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import base64
from collections.abc import Mapping

import regex as re

_HASH_FIELD = "{hash}"
# Match canonical SHA-256 hex as a complete field, including in layerwise keys
# where the rank and any PCP suffix follow the hash.
_BLOCK_HASH = re.compile(r"(?<=@)[0-9a-f]{64}(?=@|$)")
_SHARD_ID_BYTES = 8


class MemcacheKeyCodec:
    """Translate configured physical shards at the MemCache SDK boundary."""

    def __init__(self, shards: Mapping[str, int]) -> None:
        self._ids: dict[tuple[str, str], bytes] = {}
        used_ids: set[int] = set()
        for template, shard_id in shards.items():
            prefix, field, suffix = template.partition(_HASH_FIELD)
            if (
                not field
                or not prefix.endswith("@")
                or (suffix and not suffix.startswith("@"))
                or _HASH_FIELD in suffix
                or _BLOCK_HASH.search(template)
            ):
                raise ValueError("A memcache_key_shards template must contain one @{hash} field and no other digest")
            if type(shard_id) is not int or not 0 <= shard_id < 1 << (8 * _SHARD_ID_BYTES):
                raise ValueError("memcache_key_shards IDs must be unsigned 64-bit integers")
            if shard_id in used_ids:
                raise ValueError(f"Duplicate memcache_key_shards ID {shard_id}")
            used_ids.add(shard_id)
            self._ids[prefix, suffix] = shard_id.to_bytes(_SHARD_ID_BYTES, "big")

    def encode(self, key: str) -> str:
        for match in _BLOCK_HASH.finditer(key):
            shard = self._ids.get((key[: match.start()], key[match.end() :]))
            if shard is not None:
                payload = shard + bytes.fromhex(match.group())
                return "~" + base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
        return key
