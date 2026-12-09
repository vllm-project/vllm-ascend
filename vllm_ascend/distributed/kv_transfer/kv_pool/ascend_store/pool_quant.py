"""PoolQuant: int8 KV staging for the AscendStore KV pool.

One contiguous staging buffer per role (save/load) with a wraparound
byte-cursor allocator. Quantization itself (per-token int8 payload +
per-row f32 scale via npu_dynamic_quant) and the batch wire layout live
in pool_quant_bridge.py, which drives the staging buffer through the
backend's synchronous put/get calls.

Key namespaces: with PoolQuant active, pool objects are stored under
q8-prefixed keys so bf16 and q8 objects are disjoint. A format mismatch
(asymmetric enable across builds, toggle without a pool flush) then
degrades to a benign miss + recompute instead of interpreting int8
bytes as bf16. Every backend interaction on token-database keys (put /
get / exists) must go through q8_key()/q8_keys(), which gate on the
effective activation set by init_from_pool_worker (not just the env),
so gate-refused modes (load_async/layerwise/tp_mismatch) keep lookups
on raw keys and consistent with the raw-key writes.
"""

import torch

try:
    import torch_npu
except ImportError:  # CPU-only hosts (unit tests); NPU ops are not exercised there
    torch_npu = None  # type: ignore[assignment]

Q8_PREFIX = "q8:"

# Effective activation: env alone is not enough - init_from_pool_worker may
# refuse quantization (unsupported modes, non-bf16 caches), and exists/lookup
# sites must then stay on raw keys to match the raw-key native writes.
_ACTIVE = False


def set_pool_quant_active(active: bool) -> None:
    global _ACTIVE
    _ACTIVE = bool(active)


def q8_key(key: str) -> str:
    return key if key.startswith(Q8_PREFIX) else Q8_PREFIX + key


def q8_keys(keys):
    """Prefix every key when PoolQuant is active (one activation check per call).

    Use this for whole-key-list backend interactions (exists/lookups) that
    run outside the bridge; inside the bridge the activation is already
    known true, so ``q8_key`` is used directly. When inactive, the input
    list is returned as-is: callers must treat it as read-only (no
    mutation), and must not rely on it being a fresh copy.
    """
    if _ACTIVE:
        return [q8_key(k) for k in keys]
    return keys


class PoolQuant:
    """Contiguous staging buffer with a wraparound byte-cursor allocator."""

    def __init__(self, max_staging_bytes: int, device: str = "npu"):
        if max_staging_bytes % 512:
            raise ValueError("staging must be 512-aligned")
        self.max_staging_bytes = int(max_staging_bytes)
        self._buf = torch.empty(self.max_staging_bytes, dtype=torch.uint8, device=device)
        self._base = self._buf.data_ptr()
        self._cursor = 0
        self.backend = None

    def register(self, backend) -> None:
        if self.backend is None:
            backend.register_buffer([self._base], [self.max_staging_bytes])
            self.backend = backend

    def reset(self) -> None:
        """Restart the cursor: the ring then holds at most one chunk.

        Called at every chunk boundary; chunks are capped below the ring
        size, so a single chunk never wraps.
        """
        self._cursor = 0

    def _alloc(self, nbytes: int) -> int:
        if nbytes > self.max_staging_bytes:
            raise MemoryError("staging too small for one batch")
        if self._cursor + nbytes > self.max_staging_bytes:
            self._cursor = 0
        off = self._cursor
        self._cursor = off + nbytes
        return self._base + off
