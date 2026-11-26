"""T2' PoolQuant bridge: hook PoolQuant v2 into the pool save/load paths.

Two integration surfaces:
- Flat request-level paths (memcache backend): KVCacheStoreSendingThread
  put and pool_worker.start_load_kv get. Per-key segments arrive as
  layer lists (list[list[int]]); every engine segment is replaced by an
  int8 payload segment plus an f32 scale segment, order preserved.
- Range layerwise paths (mooncake): wrap_save/wrap_load/finish_load on
  LayerRangeReqMeta (dormant on memcache).

Views are reconstructed from raw cache addresses via a bisect over the
stashed engine cache tensors (pool_worker registration loop). The dkv of
each flat segment is taken from the owning tensor's last dimension.

Flag: VLLM_ASCEND_KV_POOL_QUANT=1. Toggling requires a pool flush: keys
are not prefixed, so stale bf16 objects would collide with q8 objects.

Sync policy: torch.npu.synchronize() after quant copies (save) and after
get (load, before dequant scatter). With VLLM_ASCEND_KV_POOL_QUANT_STREAM_SYNC=1
the sync is scoped to the current NPU stream instead of the whole device.
"""

import bisect
import threading

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend import envs

STAGING_BYTES = 256 * 1024 * 1024
MAX_CHUNK_WIRE_BYTES = 112 * 1024 * 1024
_state = {"ready": False, "tensors": [], "tokens_per_block": 0}


def _bridge_sync() -> None:
    if envs.VLLM_ASCEND_KV_POOL_QUANT_STREAM_SYNC:
        torch.npu.current_stream().synchronize()
    else:
        torch.npu.synchronize()


def pool_quant_enabled() -> bool:
    return envs.VLLM_ASCEND_KV_POOL_QUANT


def init_from_pool_worker(flat_tensors, tokens_per_block) -> bool:
    if not pool_quant_enabled():
        logger.info("pool_quant[init]: SKIP (VLLM_ASCEND_KV_POOL_QUANT not enabled in this process)")
        return False
    _state["tensors"] = list(flat_tensors)
    _state["tokens_per_block"] = int(tokens_per_block)
    _state["ready"] = True
    logger.info("pool_quant[init]: OK tensors=%d tokens_per_block=%d", len(flat_tensors), int(tokens_per_block))
    return True


def try_bridge(m_store) -> "PoolQuantBridge | None":
    if not _state["ready"]:
        logger.info(
            "pool_quant[bridge]: SKIP (state not ready in this process, thread=%s)",
            threading.current_thread().name,
        )
        return None
    bridge = PoolQuantBridge()
    bridge.pq.register(m_store)
    bridge.pq_get.register(m_store)
    mode = "stream" if envs.VLLM_ASCEND_KV_POOL_QUANT_STREAM_SYNC else "device"
    logger.info(
        "pool_quant[bridge]: CREATED thread=%s staging=2x%dMB sync=%s",
        threading.current_thread().name,
        (STAGING_BYTES // 2) >> 20,
        mode,
    )
    return bridge


class PoolQuantBridge:
    def __init__(self):
        from .pool_quant import PoolQuant

        ring = STAGING_BYTES // 2
        self.pq = PoolQuant(576, ring, device="npu")
        self.pq_get = PoolQuant(576, ring, device="npu")
        pairs = sorted((t.data_ptr(), t) for t in _state["tensors"])
        self._bases = [p[0] for p in pairs]
        self._tensors = [p[1] for p in pairs]
        self._tp = _state["tokens_per_block"]
        if self._tp <= 0:
            raise ValueError("pool_quant: tokens_per_block must be positive")
        self._metas = None
        self._first_save = True
        self._first_load = True

    def _view(self, addr, size, dkv):
        i = bisect.bisect_right(self._bases, addr) - 1
        if i < 0:
            raise ValueError(f"pool_quant: addr {addr} below first registered cache")
        limit = self._bases[i] + self._tensors[i].numel() * self._tensors[i].element_size()
        if addr + size > limit:
            raise ValueError(f"pool_quant: addr {addr} crosses registered cache end")
        flat = self._tensors[i].view(torch.uint8).flatten()
        off = addr - self._bases[i]
        return flat[off: off + size].view(torch.bfloat16).view(self._tp, dkv)

    def _bucket_views(self, req_meta):
        buckets = {}
        pos = {}
        for i, (buffers, sizes) in enumerate(zip(req_meta.all_buffers, req_meta.all_sizes)):
            for j, (addr, size) in enumerate(zip(buffers, sizes)):
                if size <= 0:
                    continue
                if size % (2 * self._tp):
                    raise ValueError(f"pool_quant: segment size {size} not token aligned")
                dkv = size // (2 * self._tp)
                pos[(i, j)] = len(buckets.setdefault(dkv, []))
                buckets[dkv].append(self._view(addr, size, dkv))
        return buckets, pos

    def _emit(self, orig_sizes, pos, qinfo):
        all_b, all_s, all_o = [], [], []
        for i, sizes in enumerate(orig_sizes):
            rb, rs, ro = [], [], []
            pay_off = 0
            for j, size in enumerate(sizes):
                if size <= 0:
                    continue
                dkv = size // (2 * self._tp)
                k = pos[(i, j)]
                rb.append(qinfo[dkv][0] + k * self._tp * dkv)
                rs.append(size // 2)
                ro.append(pay_off)
                pay_off += size // 2
            for j, size in enumerate(sizes):
                if size <= 0:
                    continue
                dkv = size // (2 * self._tp)
                k = pos[(i, j)]
                rb.append(qinfo[dkv][1] + k * self._tp * 4)
                rs.append(self._tp * 4)
                ro.append(pay_off)
                pay_off += self._tp * 4
            all_b.append(rb)
            all_s.append(rs)
            all_o.append(ro)
        return all_b, all_s, all_o

    def wrap_save(self, req_meta) -> None:
        pq = self.pq
        buckets, pos = self._bucket_views(req_meta)
        orig_sizes = [list(s) for s in req_meta.all_sizes]
        qinfo = {}
        for dkv, views in buckets.items():
            flat = torch.cat(views, 0)
            qi, qs = torch_npu.npu_dynamic_quant(flat)
            pay_ptr = pq._alloc(len(views) * self._tp * dkv)
            sca_ptr = pq._alloc(len(views) * self._tp * 4)
            po, so = pay_ptr - pq._base, sca_ptr - pq._base
            total = len(views) * self._tp
            pq._buf[po: po + total * dkv].view(torch.int8).copy_(qi.reshape(-1))
            pq._buf[so: so + total * 4].view(torch.float32).copy_(qs)
            qinfo[dkv] = (pay_ptr, sca_ptr)
        req_meta.all_buffers, req_meta.all_sizes, req_meta.all_offsets = self._emit(orig_sizes, pos, qinfo)
        torch.npu.synchronize()
        if self._first_save:
            self._first_save = False
            wire = sum(sum(r) for r in req_meta.all_sizes)
            bf16 = sum(sum(s // 2 for s in r if s > 0) for r in orig_sizes) * 2
            logger.info(
                "pool_quant[save]: ACTIVE first call keys=%d wire=%dB (bf16-equiv=%dB)",
                len(req_meta.keys), wire, bf16,
            )

    def wrap_load(self, req_meta) -> None:
        pq = self.pq
        buckets, pos = self._bucket_views(req_meta)
        orig_sizes = [list(s) for s in req_meta.all_sizes]
        qinfo = {}
        for dkv, views in buckets.items():
            pay_ptr = pq._alloc(len(views) * self._tp * dkv)
            sca_ptr = pq._alloc(len(views) * self._tp * 4)
            qinfo[dkv] = (pay_ptr, sca_ptr, views)
        req_meta.all_buffers, req_meta.all_sizes, req_meta.all_offsets = self._emit(orig_sizes, pos, qinfo)
        self._metas = qinfo
        if self._first_load:
            self._first_load = False
            logger.info("pool_quant[load]: ACTIVE first call keys=%d", len(req_meta.keys))

    def finish_load(self) -> None:
        qinfo, self._metas = self._metas, None
        if not qinfo:
            return
        torch.npu.synchronize()
        pq = self.pq
        for dkv, (pay_ptr, sca_ptr, views) in qinfo.items():
            po, so = pay_ptr - pq._base, sca_ptr - pq._base
            total = len(views) * self._tp
            payload = pq._buf[po: po + total * dkv].view(torch.int8).view(total, dkv)
            scale = pq._buf[so: so + total * 4].view(torch.float32)
            deq = (payload.to(torch.float32) * scale.unsqueeze(1)).to(torch.bfloat16)
            torch._foreach_copy_(views, [deq[k * self._tp:(k + 1) * self._tp] for k in range(len(views))])

    def _key_segments(self, addrs_j, sizes_j):
        segs = []
        for addr, size in zip(addrs_j, sizes_j):
            if size <= 0:
                continue
            i = bisect.bisect_right(self._bases, addr) - 1
            if i < 0:
                raise ValueError(f"pool_quant: addr {addr} below first registered cache")
            t = self._tensors[i]
            if t.element_size() != 2:
                raise ValueError("pool_quant: cache tensor is not bf16")
            dkv = int(t.shape[-1])
            if dkv <= 0 or dkv % 16 or size % (2 * dkv):
                raise ValueError(f"pool_quant: segment size {size} unaligned for dkv {dkv}")
            rows = size // (2 * dkv)
            limit = self._bases[i] + t.numel() * t.element_size()
            if addr + size > limit:
                raise ValueError(f"pool_quant: addr {addr} crosses registered cache end")
            flat = t.view(torch.uint8).flatten()
            off = addr - self._bases[i]
            view = flat[off: off + size].view(torch.bfloat16).view(rows, dkv)
            segs.append((rows, dkv, view, size))
        return segs

    def _chunk_keys(self, keyed):
        chunks = []
        cur, cur_bytes = [], 0
        for kstr, segs in keyed:
            if not segs:
                continue
            wire = sum(r * (d + 4) for r, d, _v, _s in segs)
            if cur and cur_bytes + wire > MAX_CHUNK_WIRE_BYTES:
                chunks.append(cur)
                cur, cur_bytes = [], 0
            cur.append((kstr, segs, wire))
            cur_bytes += wire
        if cur:
            chunks.append(cur)
        return chunks

    def put_quantized(self, m_store, keys, addrs2d, sizes2d) -> bool:
        try:
            pq = self.pq
            keyed = [(k, self._key_segments(a, s)) for k, a, s in zip(keys, addrs2d, sizes2d)]
            chunks = self._chunk_keys(keyed)
            total_wire = 0
            total_bf16 = 0
            for chunk in chunks:
                groups: dict = {}
                group_rows: dict = {}
                for ci, (kstr, segs, _w) in enumerate(chunk):
                    for si, (rows, dkv, view, size) in enumerate(segs):
                        r0 = group_rows.get(dkv, 0)
                        groups.setdefault(dkv, []).append((ci, si, r0, rows, view))
                        group_rows[dkv] = r0 + rows
                addr_map: dict = {}
                for dkv, items in groups.items():
                    total = sum(it[3] for it in items)
                    flat = torch.cat([it[4] for it in items], 0)
                    qi, qs = torch_npu.npu_dynamic_quant(flat)
                    pay_ptr = pq._alloc(total * dkv)
                    sca_ptr = pq._alloc(total * 4)
                    po, so = pay_ptr - pq._base, sca_ptr - pq._base
                    pq._buf[po: po + total * dkv].view(torch.int8).view(-1).copy_(qi.reshape(-1))
                    pq._buf[so: so + total * 4].view(torch.float32).copy_(qs)
                    for ci, si, r0, rows, _view in items:
                        addr_map[(ci, si)] = (pay_ptr + r0 * dkv, sca_ptr + r0 * 4)
                _bridge_sync()
                wire_addrs, wire_sizes = [], []
                for ci, (kstr, segs, _w) in enumerate(chunk):
                    k_addrs, k_sizes = [], []
                    for si, (rows, dkv, view, size) in enumerate(segs):
                        pa, sa = addr_map[(ci, si)]
                        k_addrs.extend((pa, sa))
                        k_sizes.extend((rows * dkv, rows * 4))
                    wire_addrs.append(k_addrs)
                    wire_sizes.append(k_sizes)
                put_ok = m_store.put([k for k, _s, _w in chunk], wire_addrs, wire_sizes)
                if put_ok is False:
                    logger.error("pool_quant[save]: chunk put failed keys=%d", len(chunk))
                    return False
                total_wire += sum(w for _k, _s, w in chunk)
                total_bf16 += sum(s for _k, segs, _w in chunk for _r, _d, _v, s in segs)
            if self._first_save and chunks:
                self._first_save = False
                first_segs = chunks[0][0][1]
                dkvs = sorted({d for _r, d, _v, _s in first_segs})
                logger.info(
                    "pool_quant[save]: ACTIVE first call keys=%d wire=%dB (bf16=%dB) first_key_segs=%d dkvs=%s",
                    len(keys),
                    total_wire,
                    total_bf16,
                    len(first_segs),
                    dkvs,
                )
            return True
        except Exception as exc:
            logger.error("pool_quant[save]: FALLBACK to bf16 error=%s", exc)
            return m_store.put(keys, addrs2d, sizes2d)

    def get_quantized(self, m_store, keys, addrs2d, sizes2d):
        try:
            pq = self.pq_get
            keyed = [(k, self._key_segments(a, s)) for k, a, s in zip(keys, addrs2d, sizes2d)]
            chunks = self._chunk_keys(keyed)
            rets = []
            for chunk in chunks:
                groups: dict = {}
                g_rows: dict = {}
                for ki, (kstr, segs, _w) in enumerate(chunk):
                    for si, (r, d, v, _s) in enumerate(segs):
                        off = g_rows.get(d, 0)
                        groups.setdefault(d, []).append((ki, si, off, r, v))
                        g_rows[d] = off + r
                gptr: dict = {}
                for d, items in groups.items():
                    total = sum(it[3] for it in items)
                    gptr[d] = (pq._alloc(total * d), pq._alloc(total * 4))
                seg_off: dict = {}
                for d, items in groups.items():
                    for ki, si, off, rr, vv in items:
                        seg_off[(ki, si)] = off
                wire_addrs, wire_sizes = [], []
                for ki, (kstr, segs, _w) in enumerate(chunk):
                    k_addrs, k_sizes = [], []
                    for si, (r, d, v, _s) in enumerate(segs):
                        off = seg_off[(ki, si)]
                        pay_ptr, sca_ptr = gptr[d]
                        k_addrs.extend((pay_ptr + off * d, sca_ptr + off * 4))
                        k_sizes.extend((r * d, r * 4))
                    wire_addrs.append(k_addrs)
                    wire_sizes.append(k_sizes)
                r = m_store.get([k for k, _s, _w in chunk], wire_addrs, wire_sizes)
                if r is None:
                    return None
                rets.extend(int(x) for x in r)
                _nfail = sum(1 for x in r if int(x) != 0)
                if _nfail and not getattr(self, "_pq_get_fail_logged", False):
                    self._pq_get_fail_logged = True
                    logger.info(
                        "pool_quant[load]: per-key get failures n_failed=%d n_keys=%d (failed blocks will recompute)",
                        _nfail,
                        len(r),
                    )
                dests, srcs = [], []
                for d, items in groups.items():
                    pay_ptr, sca_ptr = gptr[d]
                    rows_total = sum(it[3] for it in items)
                    if not rows_total:
                        continue
                    po, so = pay_ptr - pq._base, sca_ptr - pq._base
                    payload = pq._buf[po: po + rows_total * d].view(torch.int8).view(rows_total, d)
                    scale = pq._buf[so: so + rows_total * 4].view(torch.float32)
                    deq = (payload.to(torch.float32) * scale.unsqueeze(1)).to(torch.bfloat16)
                    for ki, si, off, rr, vv in items:
                        if int(r[ki]) != 0:
                            continue
                        dests.append(vv)
                        srcs.append(deq[off: off + rr])
                if dests:
                    torch._foreach_copy_(dests, srcs)
                    _bridge_sync()
            if self._first_load and chunks:
                self._first_load = False
                logger.info("pool_quant[load]: ACTIVE first call keys=%d", len(keys))
            return rets
        except Exception as exc:
            logger.error("pool_quant[load]: FALLBACK to bf16 error=%s", exc)
            return m_store.get(keys, addrs2d, sizes2d)
