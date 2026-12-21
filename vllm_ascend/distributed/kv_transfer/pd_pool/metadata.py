# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request handoff, separate from pool object keys and physical addresses."""

from dataclasses import dataclass, field
from hashlib import sha256

import cbor2
import numpy as np
import numpy.typing as npt
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.utils.hashing import sha256_cbor
from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata

POOL_PD_PROTOCOL = "ascend_shared_softpin_v1"
POOL_PD_MTP_PROTOCOL = "ascend_shared_mtp_softpin_v2"
PAGE_PROTOCOL_SUFFIX = "_pages_v1"


def _page_ends(pages, cache_end):
    # One digest per distinct full page boundary, independent of layer count,
    # Store TP, DCP and the number of intermediate Core hash blocks.
    return sorted({end for page in set(pages) if page for end in range(page, cache_end + 1, page)})


def producer_manifest(tail, pages, hash_size, lookahead, dcp_layouts):
    ends = _page_ends(pages, tail.cache_tokens - lookahead)
    if ends and ends[-1] > len(tail.block_hashes) * hash_size:
        raise ValueError("Missing pool PD producer prefix hash")
    return {
        "prompt": tail.prompt_digest,
        "pages": pages,
        "hash_size": hash_size,
        "dcp_layouts": dcp_layouts,
        "hashes": [tail.block_hashes[end // hash_size - 1].hex() for end in ends],
    }


def read_producer_manifest(manifest, digest, cache_end, local_pages, lookahead):
    """Recover just the producer hash slots used by the PD object planner."""
    if not isinstance(manifest, dict) or manifest.get("prompt") != digest:
        raise ValueError("Pool PD manifest does not match the decode prompt")
    pages = manifest.get("pages")
    size = manifest.get("hash_size")
    hashes = manifest.get("hashes")
    dcp_layouts = manifest.get("dcp_layouts")
    if "dcp_layouts" in manifest and (
        not isinstance(dcp_layouts, dict)
        or any(
            not isinstance(owner, str)
            or not isinstance(geometry, list)
            or len(geometry) != 3
            or any(type(value) is not int or value <= 0 for value in geometry)
            for owner, geometry in dcp_layouts.items()
        )
    ):
        raise ValueError("Invalid pool PD producer DCP layout")
    if (
        type(size) is not int
        or size <= 0
        or not isinstance(pages, list)
        or len(pages) != len(local_pages)
        or any(
            type(p) is not int or p < 0 or p % size or bool(p) != bool(local)
            for p, local in zip(pages, local_pages, strict=True)
        )
        or not isinstance(hashes, list)
    ):
        raise ValueError("Invalid pool PD producer page geometry")
    hash_end = max(0, cache_end - lookahead)
    ends = _page_ends(pages, hash_end)
    if len(hashes) != len(ends):
        raise ValueError("Incomplete pool PD producer hashes")
    blocks = [b""] * (hash_end // size)
    for end, value in zip(ends, hashes, strict=True):
        if not isinstance(value, str) or not value or len(value) > 128 or bytes.fromhex(value).hex() != value:
            raise ValueError("Invalid pool PD producer hash")
        blocks[end // size - 1] = bytes.fromhex(value)
    return pages, size, blocks, dcp_layouts


def _encode_prompt_tokens(tokens: list[int]) -> bytes:
    """Encode a flat uint32 token sequence with the canonical CBOR integer widths."""
    values = np.asarray(tokens, dtype=np.uint32)
    small, byte, short = values < 24, values < 256, values < 65536
    widths = np.select((small, byte, short), (1, 2, 3), default=5)
    encoded: npt.NDArray[np.uint8] = np.empty((len(values), 5), dtype=np.uint8)
    encoded[:, 0] = np.select((small, byte, short), (values, np.uint32(24), np.uint32(25)), default=np.uint32(26))
    encoded[:, 1] = np.select((byte, short), (values, values >> 8), default=values >> 24)
    encoded[:, 2] = np.where(short, values, values >> 16)
    encoded[:, 3] = values >> 8
    encoded[:, 4] = values
    return encoded[np.arange(5) < widths[:, None]].tobytes()


def prompt_digest(request) -> str:
    """Include the same salt/LoRA/MM/embedding identity as prefix caching.

    Hash the complete prompt once at the handoff boundary. A tail is never
    identified by its last few token IDs alone. No Python hash() or rank seed.
    """
    tokens = request.prompt_token_ids
    if tokens is None:
        raise ValueError("Pool PD requires prompt token IDs")
    extras, _ = generate_block_hash_extra_keys(request, 0, len(tokens), 0)
    if len(tokens) < 65536 or len(tokens) >= 1 << 32 or min(tokens) < 0 or max(tokens) >= 1 << 32:
        return sha256_cbor((POOL_PD_PROTOCOL, tuple(tokens), extras)).hex()

    # Three-element array, protocol, definite-length token array, and extras.
    # Keep the digest and every handoff object key wire-compatible.
    digest = sha256(b"\x83" + cbor2.dumps(POOL_PD_PROTOCOL, canonical=True))
    digest.update(b"\x9a" + len(tokens).to_bytes(4, "big"))
    digest.update(_encode_prompt_tokens(tokens))
    digest.update(cbor2.dumps(extras, canonical=True))
    return digest.hexdigest()


@dataclass
class PoolPDRequest:
    request_id: str
    prompt_tokens: int
    prompt_digest: str
    block_ids: list[list[int]]
    block_hashes: list[bytes]
    local_tokens: int = 0
    cache_tokens: int | None = None
    handoff_ttl_s: float = 0
    unhashed_block_ids: list[list[int]] | None = None
    load_error: str | None = None
    draft_key_suffixes: list[int | str] = field(default_factory=list)
    handoff_id: str | None = None
    store_tp: int | None = None
    handoff_schema: str | None = None
    producer_pages: list[int] | None = None
    producer_hash_size: int | None = None
    # None denotes a legacy handoff. An empty mapping means unstriped P.
    producer_dcp: dict[str, list[int]] | None = None


@dataclass
class PoolPDMetadata(KVConnectorMetadata):
    pool: AscendConnectorMetadata
    receives: list[PoolPDRequest] = field(default_factory=list)
    tails: list[PoolPDRequest] = field(default_factory=list)
    releases: list[PoolPDRequest] = field(default_factory=list)
