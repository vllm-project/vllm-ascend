"""PoolQuant: int8 KV staging for the AscendStore KV pool.

One contiguous staging buffer per role (save/load) with a wraparound
byte-cursor allocator. Quantization itself (per-token int8 payload +
per-row f32 scale via npu_dynamic_quant) and the batch wire layout live
in pool_quant_bridge.py, which drives the staging buffer through the
backend's synchronous put/get calls.

Key namespaces: with PoolQuant enabled, pool objects are stored under
q8-prefixed keys so bf16 and q8 objects are disjoint. A format mismatch
(asymmetric enable across builds, toggle without a pool flush) then
degrades to a benign miss + recompute instead of interpreting int8
bytes as bf16. Every backend interaction on token-database keys (put /
get / exists) must go through pool_quant_key().
"""

import torch

try:
    import torch_npu
except ImportError:  # CPU-only hosts (unit tests); NPU ops are not exercised there
    torch_npu = None  # type: ignore[assignment]

from vllm_ascend import envs

Q8_PREFIX = "q8:"


def q8_key(key: str) -> str:
    return key if key.startswith(Q8_PREFIX) else Q8_PREFIX + key


def is_q8_key(key: str) -> bool:
    return key.startswith(Q8_PREFIX)


def pool_quant_key(key: str) -> str:
    """Return the key under which the pool object is stored for ``key``."""
    if envs.VLLM_ASCEND_KV_POOL_QUANT:
        return q8_key(key)
    return key


def q8_keys(keys):
    """Prefix every key when PoolQuant is enabled (one env read per call).

    Use this for whole-key-list backend interactions (exists/lookups) that
    run outside the bridge; inside the bridge the gate is already known
    true, so ``q8_key`` is used directly.
    """
    if envs.VLLM_ASCEND_KV_POOL_QUANT:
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

    def _alloc(self, nbytes: int) -> int:
        if nbytes > self.max_staging_bytes:
            raise MemoryError("staging too small for one batch")
        if self._cursor + nbytes > self.max_staging_bytes:
            self._cursor = 0
        off = self._cursor
        self._cursor = off + nbytes
        return self._base + off
