# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request handoff, separate from pool object keys and physical addresses."""

from array import array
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


def _encode_prompt_tokens(tokens: list[int]) -> bytes:
    """Encode a flat uint32 token sequence with the canonical CBOR integer widths."""
    # array checks the unsigned range while packing. Keep a view and avoid
    # two Python scans plus NumPy's per-item list conversion on both hosts.
    packed = array("I", tokens)
    values = np.frombuffer(packed, dtype=np.uint32) if packed.itemsize == 4 else np.asarray(tokens, dtype=np.uint32)
    # A fixed integer width needs neither a per-element mask nor a
    # variable-width gather. Mixed widths still use the canonical encoder.
    if values.size:
        low, high = int(values.min()), int(values.max())
        if high < 24:
            return values.astype(np.uint8).tobytes()
        layout = None
        for lower, upper, tag, nbytes in ((24, 256, 24, 1), (256, 65536, 25, 2), (65536, 1 << 32, 26, 4)):
            if lower <= low and high < upper:
                layout = tag, nbytes
                break
        if layout is not None:
            tag, nbytes = layout
            fixed = np.empty((values.size, 1 + nbytes), dtype=np.uint8)
            fixed[:, 0] = tag
            for offset in range(nbytes):
                fixed[:, nbytes - offset] = values >> (8 * offset)
            return fixed.tobytes()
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
    if len(tokens) < 65536 or len(tokens) >= 1 << 32:
        return sha256_cbor((POOL_PD_PROTOCOL, tuple(tokens), extras)).hex()
    try:
        body = _encode_prompt_tokens(tokens)
    except (TypeError, OverflowError):
        return sha256_cbor((POOL_PD_PROTOCOL, tuple(tokens), extras)).hex()

    # Three-element array, protocol, definite-length token array, and extras.
    # Keep the digest and every handoff object key wire-compatible.
    digest = sha256(b"\x83" + cbor2.dumps(POOL_PD_PROTOCOL, canonical=True))
    digest.update(b"\x9a" + len(tokens).to_bytes(4, "big"))
    digest.update(body)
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


@dataclass
class PoolPDMetadata(KVConnectorMetadata):
    pool: AscendConnectorMetadata
    receives: list[PoolPDRequest] = field(default_factory=list)
    tails: list[PoolPDRequest] = field(default_factory=list)
    releases: list[PoolPDRequest] = field(default_factory=list)
