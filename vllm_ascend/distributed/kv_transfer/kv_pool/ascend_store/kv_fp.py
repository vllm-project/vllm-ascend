"""KV pool in-path micro-fingerprint content check (env-gated).

VLLM_ASCEND_KV_FP=1 enables a per-key content fingerprint that travels as a
small pool sidecar entry (key + FP_KEY_SUFFIX, one FP_BLOB_W-byte blob) so
that a silent key->content misdelivery by the pool is detected at load
time, with references shared by ALL engine ranks on the node (the observed
failure channel is a same-node cross-DP-rank prefix-hit load):

  - save side: before the content put the hook probes exists(keys); after a
    successful put, for keys that did NOT exist before (NEW writes only) the
    head-of-first-segment fingerprint of the source HBM is batch-put as a
    sidecar entry. Keys that already existed are skipped (save_dup_skip):
    the pool does NOT overwrite the blob for an existing key (memcache
    duplicate-put is a no-op), so fingerprinting the new source would write
    a sidecar that disagrees with the actual pool blob and every later load
    would false-mismatch (store window 4).
  - load side: after a successful pool get, the sidecars are batched-fetched
    (one extra batched RPC) and the loaded HBM head is fingerprinted and
    compared. No sidecar (saved before fp was enabled / probe failed) ->
    unverified (noref), the pre-fp behaviour. On mismatch one retry-get
    under the read lease classifies transient (DMA race -> retry_ok) from
    persistent (true key->content misdelivery). enforce mode additionally
    fails the request via the supplied callback so the router can retry
    elsewhere.

Known residual (accepted): if a blob is evicted and later re-created as a
NEW write while its sidecar key survived the eviction, the sidecar put is a
no-op (the sidecar key exists) and the stale sidecar will report persistent
mismatches for that key until the sidecar itself is evicted. Low frequency
under the 400GB pool; shadow mode logs it as content_shadow for calibration.

Fingerprint = blake2b-128 of the first FP_SAMPLE_W (default 128) bytes of
the first segment plus a (nseg, size0, size_last) meta tuple. A foreign KV
block differs in essentially every byte, so detection probability per
checked key is ~1. Undetectable residual: the source buffer itself being
wrong before the store read (engine-side) - no pool-side check can see it.

Sidecar blob layout (FP_BLOB_W=64): fp[16] + struct "<HII" (nseg, size0,
size_last) + zero padding.

Env:
  VLLM_ASCEND_KV_FP=1                  enable
  VLLM_ASCEND_KV_FP_MODE=shadow|enforce
  VLLM_ASCEND_KV_FP_WIDTH=128          sample width in bytes
  VLLM_ASCEND_KV_FP_DIR=<dir>             mismatch JSONL dir (default: tmp/kv_fp)
"""

from __future__ import annotations

import bisect as _bisect
import hashlib
import json
import os
import struct
import tempfile
import threading
import time

import numpy as np
import torch
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_verify import (
    HbmReader,
    _flat_ints,
)

FP_KEY_SUFFIX = "@fp1"
FP_BLOB_W = 64
FP_PAYLOAD_W = 16 + struct.calcsize("<HII")  # fp16 + meta10
FP_SAMPLE_W = int(os.environ.get("VLLM_ASCEND_KV_FP_WIDTH", "128"))
_DIR = os.environ.get(
    "VLLM_ASCEND_KV_FP_DIR",
    os.path.join(tempfile.gettempdir(), "kv_fp"),
)
_MAX_BYTES = 64 * 1024 * 1024
_keep = 4
_MAX_KEYS_PER_CALL = 4096
_MAX_KEY_LEN = 240  # store key max length is 256; keep a margin for the suffix


def enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_KV_FP", "0") == "1"


def enforce_mode() -> bool:
    return enabled() and os.environ.get("VLLM_ASCEND_KV_FP_MODE", "shadow") == "enforce"


def compute_fp_bytes(reader: HbmReader | _CpuReader, key_addrs, key_sizes) -> bytes | None:
    """Fingerprint one key's HBM sample.

    Samples only the head of the first segment: the save-side addrs/sizes
    pairing beyond index 0 is not guaranteed to be aligned (lists can have
    different lengths), and index 0 is the pairing the load path validates
    (len(addr) == len(size)) and kv_verify has exercised in production.
    A foreign KV block differs in essentially every byte, so the head
    sample detects a key->content swap with probability ~1.

    Returns FP_PAYLOAD_W bytes (fp16 + meta10) or None when the sample
    cannot be read (address not in a registered tensor, misaligned, zero
    size).
    """
    a = _flat_ints(key_addrs)
    s = _flat_ints(key_sizes)
    if not a or not s:
        return None
    nseg = min(len(a), len(s))
    try:
        addr = int(a[0])
        size = int(s[0])
    except (TypeError, ValueError):
        return None
    if size <= 0:
        return None
    b = reader.read(addr, min(FP_SAMPLE_W, size))
    if b is None:
        return None
    digest = hashlib.blake2b(b, digest_size=16).digest()
    meta = struct.pack("<HII", nseg, int(s[0]), int(s[nseg - 1]))
    return digest + meta


class FpScratch:
    """Small NPU-side staging buffer for sidecar blobs (FP_BLOB_W each)."""

    def __init__(self, device, slots: int = _MAX_KEYS_PER_CALL):
        self._buf = torch.empty(slots * FP_BLOB_W, dtype=torch.uint8, device=device)
        self._cap_slots = slots
        self._offset = 0
        self._lock = threading.Lock()

    def _alloc(self, n: int) -> int | None:
        with self._lock:
            if n <= 0 or n > self._cap_slots:
                return None
            start = (self._offset // FP_BLOB_W) % (self._cap_slots - n + 1)
            self._offset += n * FP_BLOB_W
            return start * FP_BLOB_W

    def addr(self, off: int) -> int:
        """Map a slot-relative offset (from _alloc) to an absolute address."""
        return self._buf.data_ptr() + off

    def fill(self, data: bytes) -> int | None:
        """Stage sidecar bytes; returns the absolute base address."""
        if len(data) % FP_BLOB_W != 0:
            data = data[: len(data) // FP_BLOB_W * FP_BLOB_W]
        off = self._alloc(len(data) // FP_BLOB_W)
        if off is None:
            return None
        arr = torch.from_numpy(np.frombuffer(data, dtype=np.uint8))
        self._buf[off : off + len(data)].copy_(arr)
        return self._buf.data_ptr() + off

    def fetch(self, base: int, nbytes: int) -> bytes | None:
        """D2H read of staged bytes (store DMA must have completed first)."""
        off = base - self._buf.data_ptr()
        if off < 0 or off + nbytes > self._buf.numel():
            return None
        try:
            return self._buf[off : off + nbytes].to("cpu").numpy().tobytes()
        except Exception:
            return None


def get_scratch(reader: HbmReader | None) -> FpScratch | None:
    if reader is None:
        return None
    scratch = getattr(reader, "_kv_fp_scratch", None)
    if scratch is None:
        if not reader._ranges:
            return None
        device = reader._ranges[0][4]
        try:
            scratch = FpScratch(device)
        except Exception as e:
            logger.warning("kv_fp scratch alloc failed: %r", e)
            return None
        reader._kv_fp_scratch = scratch  # type: ignore[attr-defined]
    return scratch


_counters: dict[str, int] = {}
_counters_lock = threading.Lock()
_last_status = 0.0
_log_lock = threading.Lock()


def record(name: str, n: int = 1) -> None:
    with _counters_lock:
        _counters[name] = _counters.get(name, 0) + n


def counters() -> dict[str, int]:
    with _counters_lock:
        return dict(_counters)


def status_maybe(rank: int) -> None:
    global _last_status
    now = time.monotonic()
    if now - _last_status < 60:
        return
    with _counters_lock:
        if not _counters:
            return
        snapshot = dict(_counters)
    _last_status = now
    body = " ".join(f"{k}={v}" for k, v in sorted(snapshot.items()) if v)
    logger.info("[kv_fp] rank=%d %s", rank, body)


def _rotate(path: str) -> None:
    try:
        if os.path.exists(path) and os.path.getsize(path) > _MAX_BYTES:
            for k in range(_keep - 1, 0, -1):
                src = f"{path}.{k}"
                if os.path.exists(src):
                    os.replace(src, f"{path}.{k + 1}")
            os.replace(path, f"{path}.1")
    except Exception:
        pass


def mismatch_log(rank: int, payload: dict) -> None:
    try:
        os.makedirs(_DIR, exist_ok=True)
        path = f"{_DIR}/fp_mismatch_{rank}.jsonl"
        _rotate(path)
        payload = {"ts": round(time.time(), 3), "rank": rank, **payload}
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with _log_lock, open(path, "a") as f:
            f.write(line + "\n")
    except Exception as e:
        logger.warning("kv_fp mismatch log error: %r", e)


def _ok_mask(put_result, n: int) -> list[bool] | None:
    if put_result is None or put_result is False:
        return None
    if put_result is True:
        return [True] * n
    if isinstance(put_result, (list, tuple)):
        mask = [bool(x) for x in put_result]
        if len(mask) != n:
            return None
        return mask
    return None


def read_fail_reason(reader, addr: int, size: int) -> str:
    """Why reader.read(addr, size) would return None (pure arithmetic)."""
    ranges = getattr(reader, "_ranges", None) or []
    if not ranges:
        return "no_ranges_registered"
    bases = [r[0] for r in ranges]
    i = _bisect.bisect_right(bases, addr) - 1
    if i < 0:
        return f"addr {addr:#x} < first range base {bases[0]:#x}"
    base, nbytes, _flat, esize, _dev = ranges[i]
    off = addr - base
    if off + size > nbytes:
        return f"oob range[{i}] nbytes={nbytes} off={off} +sample={size}"
    if esize <= 0 or off % esize != 0 or size % esize != 0:
        return f"misalign range[{i}] off={off} esize={esize} sample={size}"
    return "torch_copy_exception"


_nosample_diag_done: set[str] = set()


def _diag_nosample_once(where: str, reader, addrs, sizes, key: str) -> None:
    tag = f"{where}_nosample"
    if tag in _nosample_diag_done:
        return
    _nosample_diag_done.add(tag)
    a = _flat_ints(addrs)
    s = _flat_ints(sizes)
    addr: int | None
    size: int | None
    try:
        addr = int(a[0])
        size = int(s[0])
    except (TypeError, ValueError, IndexError):
        addr = None
        size = None
    mismatch_log(
        -1,
        {
            "kind": "diag_nosample",
            "where": where,
            "key": str(key)[:120],
            "nseg": min(len(a), len(s)),
            "len_a": len(a),
            "len_s": len(s),
            "addr0": hex(addr) if addr else None,
            "size0": size,
            "reason": read_fail_reason(reader, addr, min(FP_SAMPLE_W, size)) if addr and size else "bad_first_pair",
            "ranges": len(getattr(reader, "_ranges", None) or []),
        },
    )


def on_save(
    m_store, reader, tp_rank: int, req_id: str, keys: list[str], addrs, sizes, put_result, pre_exist: list[int] | None
) -> None:
    """Save-side hook: batch-put sidecar fingerprints for NEW pool writes.

    pre_exist: per-key 0/1 from exists() probed BEFORE the content put
    (None -> probe failed; no sidecars are written for this batch, because
    writing a sidecar for a key whose blob was not (re)written would
    desync the reference from the pool).
    """
    if not enabled() or not keys:
        return
    try:
        mask = _ok_mask(put_result, len(keys))
        if mask is None:
            record("save_skip")
            return
        scratch = get_scratch(reader)
        if scratch is None:
            record("save_noreader")
            return
        valid_keys: list[str] = []
        valid_fps: list[bytes] = []
        for i, key in enumerate(keys):
            if not mask[i]:
                continue
            if pre_exist is None or pre_exist[i]:
                # Key already in the pool before this put: the blob was not
                # (re)written by this put, so the source fingerprint is NOT
                # a valid reference. Writing a sidecar here is exactly the
                # window-4 desync (stale reference, false mismatches later).
                record("save_dup_skip")
                continue
            if len(key) + len(FP_KEY_SUFFIX) > _MAX_KEY_LEN:
                record("key_long")
                continue
            fpb = compute_fp_bytes(reader, addrs[i], sizes[i])
            if fpb is None:
                record("save_nosample")
                _diag_nosample_once("save", reader, addrs[i], sizes[i], key)
                continue
            valid_keys.append(key + FP_KEY_SUFFIX)
            valid_fps.append(fpb)
        for start in range(0, len(valid_keys), _MAX_KEYS_PER_CALL):
            chunk_keys = valid_keys[start : start + _MAX_KEYS_PER_CALL]
            data = b"".join(f.ljust(FP_BLOB_W, b"\x00") for f in valid_fps[start : start + _MAX_KEYS_PER_CALL])
            base = scratch.fill(data)
            if base is None:
                record("save_scratch_fail")
                continue
            fp_addrs = [[base + j * FP_BLOB_W] for j in range(len(chunk_keys))]
            fp_sizes = [[FP_BLOB_W]] * len(chunk_keys)
            res = m_store.put(chunk_keys, fp_addrs, fp_sizes)
            if isinstance(res, list) and len(res) == len(chunk_keys):
                for ok in res:
                    if ok:
                        record("sidecar_put_ok")
                    else:
                        record("sidecar_put_fail")
            elif res is True:
                record("sidecar_put_ok", len(chunk_keys))
            else:
                record("sidecar_put_fail", len(chunk_keys))
        record("save_checked", len(valid_keys))
        status_maybe(tp_rank)
    except Exception as e:
        import traceback as _tb

        mismatch_log(tp_rank, {"kind": "save_exc", "req": req_id, "err": repr(e), "tb": _tb.format_exc()[-1200:]})
        record("save_exc")


def _parse_sidecar(blob: bytes) -> tuple[bytes, tuple[int, int, int]] | None:
    if len(blob) < FP_PAYLOAD_W:
        return None
    fp = blob[:16]
    nseg, size0, sizelast = struct.unpack_from("<HII", blob, 16)
    return fp, (nseg, size0, sizelast)


def on_load(m_store, reader, tp_rank: int, req_id: str, keys: list[str], addrs, sizes, ret, on_fail=None) -> bool:
    """Load-side hook: verify loaded content against sidecar fingerprints.

    Returns True when the request was failed (enforce mode, persistent
    mismatch) and the caller must stop processing this request. Must run
    while the sync read lease is still held (the retry get relies on it).
    """
    if not enabled() or not keys:
        return False
    try:
        if ret is None:
            record("load_skip_getfail")
            return False
        ret_flat = _flat_ints(ret)
        if ret_flat and any(r != 0 for r in ret_flat):
            record("load_skip_getfail")
            return False
        scratch = get_scratch(reader)
        if scratch is None:
            record("load_noreader")
            return False
        # only sidecar-eligible keys join the batched get; map results back
        slot_of_key: list[int] = []
        fp_keys: list[str] = []
        for i, key in enumerate(keys):
            if len(key) + len(FP_KEY_SUFFIX) > _MAX_KEY_LEN:
                record("key_long")
                slot_of_key.append(-1)
            else:
                slot_of_key.append(len(fp_keys))
                fp_keys.append(key + FP_KEY_SUFFIX)
        n = len(fp_keys)
        if n:
            base = scratch._alloc(n)
            if base is None:
                record("load_scratch_fail")
                return False
            fp_addrs = [[scratch.addr(base + j * FP_BLOB_W)] for j in range(n)]
            fp_sizes = [[FP_BLOB_W]] * n
            res2 = m_store.get(fp_keys, fp_addrs, fp_sizes)
            res2_flat = _flat_ints(res2) if res2 is not None else None
            if res2_flat is None or len(res2_flat) != n:
                record("sidecar_get_fail")
                return False
            blob_data = scratch.fetch(scratch.addr(base), n * FP_BLOB_W)
            if blob_data is None:
                record("sidecar_fetch_fail")
                return False
        else:
            res2_flat = []
            blob_data = b""
        failed = False
        for i, key in enumerate(keys):
            slot = slot_of_key[i]
            if slot < 0:
                continue
            if res2_flat[slot] != 0:
                record("noref")
                continue
            expected = _parse_sidecar(blob_data[slot * FP_BLOB_W : (slot + 1) * FP_BLOB_W])
            if expected is None:
                record("noref")
                continue
            exp_fp, exp_meta = expected
            actual = compute_fp_bytes(reader, addrs[i], sizes[i])
            if actual is None:
                record("load_nosample")
                _diag_nosample_once("load", reader, addrs[i], sizes[i], key)
                continue
            act_fp = actual[:16]
            act_meta = struct.unpack("<HII", actual[16 : 16 + 10])
            if act_meta != exp_meta:
                record("layout_mismatch")
                mismatch_log(
                    tp_rank,
                    {
                        "kind": "layout",
                        "req": req_id,
                        "key": key,
                        "exp_meta": list(exp_meta),
                        "act_meta": list(act_meta),
                    },
                )
                continue
            if act_fp == exp_fp:
                record("ok")
                continue
            # content mismatch: retry the get once (read lease still held ->
            # blob pinned) to separate a transient DMA race from a true
            # key->content misdelivery.
            m_store.get([key], [addrs[i]], [sizes[i]])
            actual2 = compute_fp_bytes(reader, addrs[i], sizes[i])
            ok2 = (
                actual2 is not None
                and actual2[:16] == exp_fp
                and struct.unpack("<HII", actual2[16 : 16 + 10]) == exp_meta
            )
            if ok2:
                record("retry_ok")
                mismatch_log(
                    tp_rank,
                    {
                        "kind": "content_retry_ok",
                        "req": req_id,
                        "key": key,
                        "exp_fp": exp_fp.hex(),
                        "act_fp": act_fp.hex(),
                    },
                )
                continue
            record("retry_fail")
            mismatch_log(
                tp_rank,
                {
                    "kind": "content_shadow" if not enforce_mode() else "content_fail",
                    "req": req_id,
                    "key": key,
                    "exp_fp": exp_fp.hex(),
                    "act_fp": act_fp.hex(),
                    "retry_fp": actual2[:16].hex() if actual2 is not None else None,
                },
            )
            if not enforce_mode():
                continue
            if on_fail is not None:
                on_fail()
            failed = True
        status_maybe(tp_rank)
        return failed
    except Exception as e:
        import traceback as _tb

        mismatch_log(tp_rank, {"kind": "load_exc", "req": req_id, "err": repr(e), "tb": _tb.format_exc()[-1200:]})
        record("load_exc")
        return False


class _FakeStore:
    """CPU fake of the backend store for the integration selftest.

    put/get move bytes inside a shared bytearray that stands in for HBM.
    Duplicate puts do NOT overwrite the stored blob (the memcache window-4
    semantics the save-side gate must respect).
    """

    def __init__(self, hbm: bytearray, corrupt: dict[str, bytes] | None = None):
        self.hbm = hbm
        self.pool: dict[str, bytes] = {}
        self.corrupt = corrupt or {}
        self.get_log: list[str] = []

    def put(self, keys, addrs, sizes):
        out = []
        for k, a, s in zip(keys, addrs, sizes):
            a = _flat_ints(a)
            s = _flat_ints(s)
            if not a or not s:
                out.append(False)
                continue
            if k not in self.pool:
                self.pool[k] = bytes(self.hbm[a[0] : a[0] + s[0]])
            out.append(True)
        return out

    def get(self, keys, addrs, sizes):
        out = []
        for k, a, s in zip(keys, addrs, sizes):
            self.get_log.append(k)
            a = _flat_ints(a)
            s = _flat_ints(s)
            if k not in self.pool:
                out.append(-3001)
                continue
            content = self.corrupt.get(k, self.pool[k])
            self.hbm[a[0] : a[0] + s[0]] = content[: s[0]]
            out.append(0)
        return out

    def exists(self, keys):
        return [1 if k in self.pool else 0 for k in keys]


class _CpuReader:
    def __init__(self, buf: bytearray):
        self.buf = buf
        self._ranges = [(0, len(buf), None, 1, "cpu")]

    def read(self, addr: int, size: int):
        if addr < 0 or addr + size > len(self.buf):
            return None
        return bytes(self.buf[addr : addr + size])


class _FakeScratch:
    """Bytearray-backed stand-in for FpScratch (region inside the hbm)."""

    def __init__(self, hbm, start, slots=64):
        self.hbm = hbm
        self.start = start
        self.slots = slots
        self._nxt = 0

    def _alloc(self, n):
        if n <= 0 or n > self.slots:
            return None
        off = (self._nxt // FP_BLOB_W) % (self.slots - n + 1)
        self._nxt += n
        return self.start + off * FP_BLOB_W

    def addr(self, off):
        return off

    def fill(self, data):
        off = self._alloc(len(data) // FP_BLOB_W)
        if off is None:
            return None
        self.hbm[off : off + len(data)] = data
        return off

    def fetch(self, base, nbytes):
        off = base - self.start
        if off < 0 or off + nbytes > len(self.hbm) - self.start:
            return None
        return bytes(self.hbm[self.start + off : self.start + off + nbytes])


def integration_selftest() -> bool:
    """Exercise on_save/on_load end to end on CPU (no NPU, no real store)."""
    saved_env = {
        "VLLM_ASCEND_KV_FP": os.environ.get("VLLM_ASCEND_KV_FP"),
        "VLLM_ASCEND_KV_FP_MODE": os.environ.get("VLLM_ASCEND_KV_FP_MODE"),
    }
    os.environ["VLLM_ASCEND_KV_FP"] = "1"
    os.environ.pop("VLLM_ASCEND_KV_FP_MODE", None)  # shadow

    ok = True
    KEY_SIZE = 1024
    n_keys = 4
    SCRATCH_START = n_keys * KEY_SIZE
    hbm = bytearray(SCRATCH_START + SCRATCH_START)
    for i in range(n_keys):
        hbm[i * KEY_SIZE : (i + 1) * KEY_SIZE] = bytes([i % 251]) * KEY_SIZE

    def addrs(i):
        return [[i * KEY_SIZE]]

    def sizes(i):
        return [[KEY_SIZE]]

    reader = _CpuReader(hbm)
    reader._kv_fp_scratch = _FakeScratch(hbm, SCRATCH_START)  # type: ignore[attr-defined]
    store = _FakeStore(hbm)
    keys = [f"k{i}" for i in range(n_keys)]
    A = [addrs(i) for i in range(n_keys)]
    S = [sizes(i) for i in range(n_keys)]

    with _counters_lock:
        _counters.clear()

    # 1) new saves: absent before put -> sidecars written, loads verified ok.
    pre = store.exists(keys)  # probe BEFORE put (production order)
    put_result = store.put(keys, A, S)
    on_save(store, reader, 0, "req-save1", keys, A, S, put_result, pre)
    sidecars = [k for k in store.pool if k.endswith(FP_KEY_SUFFIX)]
    if sorted(sidecars) != sorted([k + FP_KEY_SUFFIX for k in keys]):
        print(f"FAIL: sidecar set {sidecars}")
        ok = False
    ret = store.get(keys, A, S)
    failed = on_load(store, reader, 0, "req-load1", keys, A, S, ret, on_fail=None)
    with _counters_lock:
        c = dict(_counters)
    if failed or c.get("ok") != n_keys:
        print(f"FAIL: fresh loads (failed={failed} c={c})")
        ok = False

    # 2) window-4 duplicate save: the pool keeps the OLD blob and the source
    #    changed -> the gate must NOT write a sidecar for it (no desync).
    hbm[KEY_SIZE : 2 * KEY_SIZE] = bytes([0xEE]) * KEY_SIZE  # k1 source changed
    pre = store.exists(keys)  # all present
    put_result = store.put(keys, A, S)  # no-op on the blobs
    sidecars_before = {k: bytes(store.pool[k]) for k in store.pool if k.endswith(FP_KEY_SUFFIX)}
    on_save(store, reader, 0, "req-save2", keys, A, S, put_result, pre)
    sidecars_after = {k: bytes(store.pool[k]) for k in store.pool if k.endswith(FP_KEY_SUFFIX)}
    if sidecars_before != sidecars_after:
        print("FAIL: duplicate save must not touch the sidecars")
        ok = False
    with _counters_lock:
        c = dict(_counters)
    if c.get("save_dup_skip") != n_keys:
        print(f"FAIL: dup gate counters {c}")
        ok = False
    ret = store.get(keys, A, S)  # loads the OLD blob (0x01 for k1)
    failed = on_load(store, reader, 0, "req-load2", keys, A, S, ret, on_fail=None)
    with _counters_lock:
        c = dict(_counters)
    if failed or c.get("ok") != 2 * n_keys:
        print(f"FAIL: dup-save loads (failed={failed} c={c})")
        ok = False

    # 3) noref: a key in the pool without a sidecar (pre-fp) loads
    #    unverified, never as mismatch.
    store2 = _FakeStore(hbm)
    for i, k in enumerate(keys):
        store2.pool[k] = bytes(hbm[i * KEY_SIZE : (i + 1) * KEY_SIZE])
    reader2 = _CpuReader(hbm)
    reader2._kv_fp_scratch = _FakeScratch(hbm, SCRATCH_START)  # type: ignore[attr-defined]
    with _counters_lock:
        _counters.clear()
    ret = store2.get(keys, A, S)
    failed = on_load(store2, reader2, 0, "req-load3", keys, A, S, ret, on_fail=None)
    with _counters_lock:
        c = dict(_counters)
    if failed or c.get("noref") != n_keys:
        print(f"FAIL: noref loads (failed={failed} c={c})")
        ok = False

    # 4) persistent pool misdelivery: shadow counts retry_fail, request kept.
    with _counters_lock:
        _counters.clear()
    store_bad = _FakeStore(hbm, corrupt={"k2": bytes([0xDD]) * KEY_SIZE})
    store_bad.pool = {k: bytes(v) for k, v in store.pool.items()}
    reader3 = _CpuReader(hbm)
    reader3._kv_fp_scratch = _FakeScratch(hbm, SCRATCH_START)  # type: ignore[attr-defined]
    fails = []
    ret = store_bad.get(["k2"], addrs(2), sizes(2))
    failed = on_load(
        store_bad, reader3, 0, "req-load4", ["k2"], addrs(2), sizes(2), ret, on_fail=lambda: fails.append("x")
    )
    with _counters_lock:
        c = dict(_counters)
    if failed or fails or c.get("retry_fail") != 1:
        print(f"FAIL: shadow misdelivery (failed={failed} fails={fails} c={c})")
        ok = False

    # 5) enforce mode: persistent misdelivery fails the request.
    os.environ["VLLM_ASCEND_KV_FP_MODE"] = "enforce"
    with _counters_lock:
        _counters.clear()
    fails.clear()
    ret = store_bad.get(["k2"], addrs(2), sizes(2))
    failed = on_load(
        store_bad, reader3, 0, "req-load5", ["k2"], addrs(2), sizes(2), ret, on_fail=lambda: fails.append("x")
    )
    with _counters_lock:
        c = dict(_counters)
    if not failed or fails != ["x"]:
        print(f"FAIL: enforce persistent (failed={failed} fails={fails} c={c})")
        ok = False

    # 6) enforce mode: transient corruption -> retry repairs, request kept.
    class _Transient(_FakeStore):
        def __init__(self, hbm):
            super().__init__(hbm, corrupt={"k3": bytes([0xEE]) * KEY_SIZE})
            self.k3_gets = 0

        def get(self, keys, addrs, sizes):
            if any(k == "k3" for k in keys):
                self.k3_gets += 1
                if self.k3_gets == 2:
                    self.corrupt.clear()  # repaired before the retry get
            return super().get(keys, addrs, sizes)

    hbm2 = bytearray(SCRATCH_START + SCRATCH_START)
    for i in range(n_keys):
        hbm2[i * KEY_SIZE : (i + 1) * KEY_SIZE] = bytes([i % 251]) * KEY_SIZE
    reader4 = _CpuReader(hbm2)
    reader4._kv_fp_scratch = _FakeScratch(hbm2, SCRATCH_START)  # type: ignore[attr-defined]
    store3 = _Transient(hbm2)
    pre = store3.exists(["k3"])
    on_save(store3, reader4, 0, "req-save6", ["k3"], addrs(3), sizes(3), store3.put(["k3"], addrs(3), sizes(3)), pre)
    with _counters_lock:
        _counters.clear()
    fails.clear()
    ret = store3.get(["k3"], addrs(3), sizes(3))
    failed = on_load(
        store3, reader4, 0, "req-load6", ["k3"], addrs(3), sizes(3), ret, on_fail=lambda: fails.append("y")
    )
    with _counters_lock:
        c = dict(_counters)
    if failed or fails or c.get("retry_ok") != 1:
        print(f"FAIL: enforce transient (failed={failed} fails={fails} c={c})")
        ok = False

    for k, v in saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    print("kv_fp integration selftest:", "PASS" if ok else "FAIL")
    return ok


def selftest() -> bool:
    """Pure-CPU selftest (no NPU, no store): fingerprint + scratch + parse."""
    ok = True

    content_a = bytes(range(256)) * 16  # 4KB
    content_b = bytes(reversed(range(256))) * 16
    blob_a = bytearray(content_a)
    reader_a = _CpuReader(blob_a)
    blob_b = bytearray(content_b)
    reader_b = _CpuReader(blob_b)

    fp1 = compute_fp_bytes(reader_a, [0], [4096])
    fp2 = compute_fp_bytes(reader_a, [0], [4096])
    fp3 = compute_fp_bytes(reader_b, [0], [4096])
    if fp1 is None or fp1 != fp2:
        print("FAIL: fp stability")
        return False
    if fp3 is None or fp3 == fp1:
        print("FAIL: fp sensitivity")
        return False
    nseg, size0, sizelast = struct.unpack("<HII", fp1[16 : 16 + 10])
    if (nseg, size0, sizelast) != (1, 4096, 4096):
        print(f"FAIL: meta {nseg} {size0} {sizelast}")
        ok = False

    # scratch staging roundtrip (CPU buffer stands in for the NPU tensor)
    scratch = _FakeScratch(bytearray(FP_BLOB_W * 8), 0)
    data = fp1.ljust(FP_BLOB_W, b"\x00") + fp3.ljust(FP_BLOB_W, b"\x00")
    off = scratch.fill(data)
    back = scratch.fetch(off, len(data)) if off is not None else None
    if back != data:
        print("FAIL: scratch roundtrip")
        ok = False
    parsed = _parse_sidecar(back[:FP_BLOB_W]) if back else None
    if parsed is None or parsed[0] != fp1[:16] or parsed[1] != (1, 4096, 4096):
        print("FAIL: sidecar parse")
        ok = False

    mask = _ok_mask([True, False, True], 3)
    if mask != [True, False, True]:
        print("FAIL: ok_mask list")
        ok = False
    if _ok_mask(True, 2) != [True, True]:
        print("FAIL: ok_mask true")
        ok = False
    if _ok_mask(False, 2) is not None:
        print("FAIL: ok_mask false")
        ok = False
    if _ok_mask(None, 2) is not None:
        print("FAIL: ok_mask none")
        ok = False
    if _ok_mask([True, True], 3) is not None:
        print("FAIL: ok_mask length")
        ok = False

    print("kv_fp selftest:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys

    sys.exit(0 if selftest() and integration_selftest() else 1)
