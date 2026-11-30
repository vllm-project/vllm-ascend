"""T2' PoolQuant bridge: hook PoolQuant v2 into the pool save/load paths.

Scope (flat request-level paths, memcache backend): KVCacheStoreSendingThread
put, KVCacheStoreKeyLayerSendingThread put, KVCacheStoreKeyLayerRecvingThread
get, and pool_worker.start_load_kv get. The mooncake layerwise paths stay
native bf16; their quantized integration lands separately once validated.

Wire format per key: segments appear in engine segment order, each segment
contributing ``(payload int8 rows*dkv, scale f32 rows*4)`` adjacent pairs
(``payload_0, scale_0, payload_1, scale_1, ...``). Per-token wire cost is
dkv+4 bytes vs bf16 2*dkv (-49.65% at dkv=576). Views are reconstructed
from raw cache addresses via a bisect over the stashed engine cache
tensors (pool_worker registration loop).

Sync model: the memcache backend put/get calls return per-key status
codes and complete their DMA before returning; completion barriers
(`_bridge_sync`) are still inserted at every staging-reuse boundary so
the ring allocator stays correct even if a future backend defers DMA.
With VLLM_ASCEND_KV_POOL_QUANT_STREAM_SYNC=1 the barrier scopes to the
current NPU stream (best effort under multi-stream backends); by default
it is device-wide.

Flag: VLLM_ASCEND_KV_POOL_QUANT=1. Pool objects are stored under
q8-prefixed keys (see pool_quant.q8_key; exists/lookup paths go through
pool_quant.q8_keys), so bf16 and q8 objects never collide: an asymmetric
enable or a toggle without a pool flush degrades to a benign miss +
recompute. Modes that drive raw-key native paths (load_async, layerwise,
tp_mismatch) are gated off at init.
"""

from __future__ import annotations

import bisect
from typing import Any

import torch

try:
    import torch_npu
except ImportError:  # CPU-only hosts (unit tests); NPU ops are not exercised there
    torch_npu = None  # type: ignore[assignment]

from vllm.logger import logger

from vllm_ascend import envs

from .pool_quant import PoolQuant, q8_key, set_pool_quant_active

STAGING_BYTES = 256 * 1024 * 1024
MAX_CHUNK_WIRE_BYTES = 112 * 1024 * 1024
# Mutable module state: written once by init_from_pool_worker (registration
# time), read by every consumer thread afterwards. ``gen`` guards against a
# re-initialization with different engine cache tensors: bridges snapshot the
# bases at construction and must not survive a mismatched generation.
_state: dict[str, Any] = {
    "ready": False,
    "tensors": [],
    "tokens_per_block": 0,
    "gen": 0,
    "save_q": None,
    "load_q": None,
}
_BRIDGE: PoolQuantBridge | None = None


def _bridge_sync() -> None:
    if envs.VLLM_ASCEND_KV_POOL_QUANT_STREAM_SYNC:
        torch.npu.current_stream().synchronize()
    else:
        torch.npu.synchronize()


def pool_quant_enabled() -> bool:
    return envs.VLLM_ASCEND_KV_POOL_QUANT


def init_from_pool_worker(
    flat_tensors,
    tokens_per_block,
    *,
    load_async=False,
    layerwise=False,
    tp_mismatch=False,
) -> bool:
    """Snapshot the engine cache tensors and preallocate the staging rings.

    Called once per process from the pool_worker registration loop, off the
    request path. Re-initialization bumps the generation: existing bridges
    detect the mismatch and are rebuilt (or fall back) by try_bridge.

    Only the synchronous flat path is supported: ``load_async``, layerwise
    and tp_mismatch modes drive raw-key native put/get paths that would
    never see the q8-prefixed objects, so quantization refuses to enable
    when any of them is on (N1 gate; silent 100%-miss otherwise). The
    enable check comes first: with quantization off there is nothing to
    guard, so unsupported modes must not emit a spurious warning.
    """
    global _BRIDGE
    if not pool_quant_enabled():
        logger.debug("pool_quant[init]: SKIP (VLLM_ASCEND_KV_POOL_QUANT not enabled in this process)")
        set_pool_quant_active(False)
        return False
    if load_async or layerwise or tp_mismatch:
        # Fail-closed: a refusal must not leave a previously-initialized
        # state (or stale bridge) behind in this process.
        _state["ready"] = False
        _BRIDGE = None
        set_pool_quant_active(False)
        logger.warning(
            "pool_quant[init]: SKIP (VLLM_ASCEND_KV_POOL_QUANT supports only the synchronous "
            "flat path; load_async=%s layerwise=%s tp_mismatch=%s use raw-key native paths)",
            load_async,
            layerwise,
            tp_mismatch,
        )
        return False
    if any(t.dtype != torch.bfloat16 for t in flat_tensors):
        # Fail closed: the quantization kernels and the bf16 view reconstruction
        # assume bf16 engine caches; anything else would corrupt silently.
        logger.warning(
            "pool_quant[init]: SKIP (non-bf16 engine cache tensors: %s)",
            sorted({str(t.dtype) for t in flat_tensors}),
        )
        set_pool_quant_active(False)
        return False
    _state["tensors"] = list(flat_tensors)
    _state["tokens_per_block"] = int(tokens_per_block)
    _state["gen"] += 1
    _state["save_q"] = PoolQuant(STAGING_BYTES // 2)
    _state["load_q"] = PoolQuant(STAGING_BYTES // 2)
    _state["ready"] = True
    set_pool_quant_active(True)
    _BRIDGE = None
    logger.info(
        "pool_quant[init]: OK tensors=%d tokens_per_block=%d gen=%d",
        len(flat_tensors),
        int(tokens_per_block),
        _state["gen"],
    )
    return True


def try_bridge(m_store) -> PoolQuantBridge | None:
    """Return the process-wide bridge, creating it on first use.

    One bridge per process (not per thread): the save and load staging
    rings are separate PoolQuant instances, so sender and loader threads
    never share a buffer. Re-created when init_from_pool_worker runs again
    with a new generation.
    """
    global _BRIDGE
    if not _state["ready"]:
        logger.debug("pool_quant[bridge]: SKIP (state not ready in this process)")
        return None
    if _BRIDGE is not None and _BRIDGE.gen == _state["gen"]:
        return _BRIDGE
    try:
        bridge = PoolQuantBridge()
        bridge.save_q.register(m_store)
        bridge.load_q.register(m_store)
        _BRIDGE = bridge
        set_pool_quant_active(True)
    except Exception:
        # Fail closed: without a bridge the flat paths go native raw-key;
        # lookups must match (raw keys) instead of querying q8-prefixed keys.
        set_pool_quant_active(False)
        raise
    logger.info(
        "pool_quant[bridge]: CREATED staging=2x%dMB sync=%s gen=%d",
        (STAGING_BYTES // 2) >> 20,
        "stream" if envs.VLLM_ASCEND_KV_POOL_QUANT_STREAM_SYNC else "device",
        bridge.gen,
    )
    return bridge


class PoolQuantBridge:
    def __init__(self) -> None:
        self.gen = _state["gen"]
        self.save_q = _state["save_q"]
        self.load_q = _state["load_q"]
        pairs = sorted((t.data_ptr(), t) for t in _state["tensors"])
        self._bases = [p[0] for p in pairs]
        self._tensors = [p[1] for p in pairs]
        self._tp = _state["tokens_per_block"]
        if self._tp <= 0:
            raise ValueError("pool_quant: tokens_per_block must be positive")
        self._first_save = True
        self._first_load = True

    def _key_segments(self, addrs_j, sizes_j):
        """Map raw cache addresses to bf16 [rows, dkv] views.

        Returns one entry per input segment, index-aligned: ``None`` marks
        zero-size segments (they are passed through untouched so the wire
        call keeps the native shape and per-key status codes stay aligned).
        """
        segs: list[tuple[int, int, torch.Tensor, int] | None] = []
        for addr, size in zip(addrs_j, sizes_j):
            if size <= 0:
                segs.append(None)
                continue
            i = bisect.bisect_right(self._bases, addr) - 1
            if i < 0:
                raise ValueError(f"pool_quant: addr {addr} below first registered cache")
            t = self._tensors[i]
            if t.dtype != torch.bfloat16:
                raise ValueError(f"pool_quant: cache tensor dtype {t.dtype} is not bf16")
            dkv = int(t.shape[-1])
            if dkv <= 0 or dkv % 16 or size % (2 * dkv):
                raise ValueError(f"pool_quant: segment size {size} unaligned for dkv {dkv}")
            rows = size // (2 * dkv)
            limit = self._bases[i] + t.numel() * t.element_size()
            if addr + size > limit:
                raise ValueError(f"pool_quant: addr {addr} crosses registered cache end")
            flat = t.view(torch.uint8).flatten()
            off = addr - self._bases[i]
            view = flat[off : off + size].view(torch.bfloat16).view(rows, dkv)
            segs.append((rows, dkv, view, size))
        return segs

    def _chunk_keys(self, keyed):
        """Group keys into chunks bounded by MAX_CHUNK_WIRE_BYTES.

        ``keyed`` items are ``(key, segs, addrs_j, sizes_j)``. Keys with no
        quantizable segments are still emitted (zero-size passthrough keeps
        the wire call native-shaped), so per-key status codes stay aligned
        with the input key order on both put and get.
        """
        chunks = []
        cur: list[tuple[str, list, list, list, int]] = []
        cur_bytes = 0
        for kstr, segs, addrs_j, sizes_j in keyed:
            wire = sum(r * (d + 4) for r, d, _v, _s in (seg for seg in segs if seg is not None))
            if cur and cur_bytes + wire > MAX_CHUNK_WIRE_BYTES:
                chunks.append(cur)
                cur, cur_bytes = [], 0
            cur.append((kstr, segs, addrs_j, sizes_j, wire))
            cur_bytes += wire
        if cur:
            chunks.append(cur)
        return chunks

    def put_quantized(self, m_store, keys, addrs2d, sizes2d) -> bool:
        try:
            q = self.save_q
            keyed = [(k, self._key_segments(a, s), a, s) for k, a, s in zip(keys, addrs2d, sizes2d)]
            chunks = self._chunk_keys(keyed)
            total_wire = 0
            total_bf16 = 0
            for chunk in chunks:
                q.reset()
                groups: dict = {}
                group_rows: dict = {}
                for ci, (_kstr, segs, _a, _s, _w) in enumerate(chunk):
                    for si, seg in enumerate(segs):
                        if seg is None:
                            continue
                        rows, dkv, view, _size = seg
                        r0 = group_rows.get(dkv, 0)
                        groups.setdefault(dkv, []).append((ci, si, r0, rows, view))
                        group_rows[dkv] = r0 + rows
                addr_map: dict = {}
                for dkv, items in groups.items():
                    total = sum(it[3] for it in items)
                    flat = torch.cat([it[4] for it in items], 0)
                    qi, qs = torch_npu.npu_dynamic_quant(flat)
                    pay_ptr = q._alloc(total * dkv)
                    sca_ptr = q._alloc(total * 4)
                    pay_off, scale_off = pay_ptr - q._base, sca_ptr - q._base
                    q._buf[pay_off : pay_off + total * dkv].view(torch.int8).view(-1).copy_(qi.reshape(-1))
                    q._buf[scale_off : scale_off + total * 4].view(torch.float32).copy_(qs)
                    for ci, si, r0, rows, _view in items:
                        addr_map[(ci, si)] = (pay_ptr + r0 * dkv, sca_ptr + r0 * 4)
                _bridge_sync()
                wire_addrs, wire_sizes = [], []
                for ci, (_kstr, segs, addrs_j, _sizes_j, _w) in enumerate(chunk):
                    k_addrs, k_sizes = [], []
                    for si, seg in enumerate(segs):
                        if seg is None:
                            k_addrs.append(addrs_j[si])
                            k_sizes.append(0)
                            continue
                        rows, dkv, _view, _size = seg
                        pay_addr, sca_addr = addr_map[(ci, si)]
                        k_addrs.extend((pay_addr, sca_addr))
                        k_sizes.extend((rows * dkv, rows * 4))
                    wire_addrs.append(k_addrs)
                    wire_sizes.append(k_sizes)
                put_ok = m_store.put([q8_key(k) for k, _s, _a, _sz, _w in chunk], wire_addrs, wire_sizes)
                _bridge_sync()
                if put_ok is False:
                    logger.error("pool_quant[save]: chunk put failed keys=%d", len(chunk))
                    return False
                total_wire += sum(w for _k, _s, _a, _sz, w in chunk)
                total_bf16 += sum(seg[3] for _k, segs, _a, _s, _w in chunk for seg in segs if seg is not None)
            if self._first_save and chunks:
                self._first_save = False
                first_segs = chunks[0][0][1]
                dkvs = sorted({seg[1] for seg in first_segs if seg is not None})
                logger.info(
                    "pool_quant[save]: ACTIVE first call keys=%d wire=%dB (bf16=%dB) first_key_segs=%d dkvs=%s",
                    len(keys),
                    total_wire,
                    total_bf16,
                    sum(1 for seg in first_segs if seg is not None),
                    dkvs,
                )
            return True
        except Exception as exc:
            logger.error("pool_quant[save]: FALLBACK to native raw-key path error=%s", exc)
            return m_store.put(keys, addrs2d, sizes2d)

    def get_quantized(self, m_store, keys, addrs2d, sizes2d):
        try:
            q = self.load_q
            keyed = [(k, self._key_segments(a, s), a, s) for k, a, s in zip(keys, addrs2d, sizes2d)]
            chunks = self._chunk_keys(keyed)
            rets: list[int] = []
            for chunk in chunks:
                q.reset()
                groups: dict = {}
                group_rows: dict = {}
                for ki, (_kstr, segs, _a, _s, _w) in enumerate(chunk):
                    for si, seg in enumerate(segs):
                        if seg is None:
                            continue
                        rows, dkv, view, _size = seg
                        off = group_rows.get(dkv, 0)
                        groups.setdefault(dkv, []).append((ki, si, off, rows, view))
                        group_rows[dkv] = off + rows
                staging: dict = {}
                for dkv, items in groups.items():
                    rows_total = sum(it[3] for it in items)
                    staging[dkv] = (q._alloc(rows_total * dkv), q._alloc(rows_total * 4))
                seg_off: dict = {}
                for dkv, items in groups.items():
                    for ki, si, off, _rows, _view in items:
                        seg_off[(ki, si)] = off
                wire_addrs, wire_sizes = [], []
                for ki, (_kstr, segs, addrs_j, _sizes_j, _w) in enumerate(chunk):
                    k_addrs, k_sizes = [], []
                    for si, seg in enumerate(segs):
                        if seg is None:
                            k_addrs.append(addrs_j[si])
                            k_sizes.append(0)
                            continue
                        rows, dkv, _view, _size = seg
                        pay_ptr, sca_ptr = staging[dkv]
                        off = seg_off[(ki, si)]
                        k_addrs.extend((pay_ptr + off * dkv, sca_ptr + off * 4))
                        k_sizes.extend((rows * dkv, rows * 4))
                    wire_addrs.append(k_addrs)
                    wire_sizes.append(k_sizes)
                r = m_store.get([q8_key(k) for k, _s, _a, _sz, _w in chunk], wire_addrs, wire_sizes)
                if r is None:
                    # Backend-level failure: order out whatever partial DMA
                    # happened before touching the ring again.
                    _bridge_sync()
                    return None
                _bridge_sync()
                rets.extend(int(x) for x in r)
                failed_count = sum(1 for x in r if int(x) != 0)
                if failed_count and not getattr(self, "_get_fail_logged", False):
                    self._get_fail_logged = True
                    logger.info(
                        "pool_quant[load]: per-key get failures n_failed=%d n_keys=%d (failed blocks will recompute)",
                        failed_count,
                        len(r),
                    )
                dests, srcs = [], []
                for dkv, items in groups.items():
                    pay_ptr, sca_ptr = staging[dkv]
                    rows_total = sum(it[3] for it in items)
                    if not rows_total:
                        continue
                    pay_off, scale_off = pay_ptr - q._base, sca_ptr - q._base
                    payload = q._buf[pay_off : pay_off + rows_total * dkv].view(torch.int8).view(rows_total, dkv)
                    scale = q._buf[scale_off : scale_off + rows_total * 4].view(torch.float32)
                    deq = (payload.to(torch.float32) * scale.unsqueeze(1)).to(torch.bfloat16)
                    for ki, si, off, rows, view in items:
                        if int(r[ki]) != 0:
                            continue
                        dests.append(view)
                        srcs.append(deq[off : off + rows])
                if dests:
                    torch._foreach_copy_(dests, srcs)
                    _bridge_sync()
            if self._first_load and chunks:
                self._first_load = False
                logger.info("pool_quant[load]: ACTIVE first call keys=%d", len(keys))
            return rets
        except Exception as exc:
            logger.error("pool_quant[load]: FALLBACK to native raw-key path error=%s", exc)
            return m_store.get(keys, addrs2d, sizes2d)
