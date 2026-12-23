"""KV pool load/save content-verify instrumentation (env-gated, fail-open).

VLLM_ASCEND_KV_VERIFY=1 enables:
  - save-side: sampled sha1 of source HBM bytes before pool put (key,hash)
  - load-side: sampled sha1 of loaded HBM bytes after pool get, plus one
    re-get of the head key inside the lease (blob stability probe)

JSONL logs to /tmp/pool_hashes/{save,load}_<tp_rank>.jsonl (rotated).

Post-hoc discrimination:
  LH(key) == SH(key)            -> pool round-trips faithfully (mechanism
                                   is NOT pool content; check load HBM
                                   addressing / D side)
  LH(key) != SH(key),
  LH(key) == SH(other_key)      -> pool returned another key's content
                                   (save cross-write or meta GVA
                                   miss-resolution; identify via other_key)
  h1 != h2 (double read)        -> blob content changed within ms window
                                   (meta/GVA flapping / DRAM-side race)
"""

import bisect
import hashlib
import json
import os
import threading
import time

import torch

_DIR = os.environ.get("VLLM_ASCEND_KV_VERIFY_DIR", "/workspace/pool_hashes")
_SAMPLE_WIDTH = int(os.environ.get("VLLM_ASCEND_KV_VERIFY_WIDTH", "4096"))
_SAMPLE_REGIONS = int(os.environ.get("VLLM_ASCEND_KV_VERIFY_REGIONS", "1"))
_MAX_BYTES = 64 * 1024 * 1024
_keep = 4

_log_lock = threading.Lock()
_log_exc_once = False


def enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_KV_VERIFY", "0") == "1"


def _sha(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def sample_regions(addrs, sizes, width: int = _SAMPLE_WIDTH, n: int = _SAMPLE_REGIONS):
    out = []
    for a, s in list(zip(addrs, sizes))[:n]:
        if s and s > 0:
            out.append((a, min(width, s)))
    return out


class HbmReader:
    """Reads raw bytes from registered NPU tensors by absolute address."""

    def __init__(self):
        self._ranges = []
        self._lock = threading.Lock()

    def add_tensor(self, t):
        try:
            if not t.is_contiguous():
                return
            f = t.flatten()
            nbytes = f.numel() * f.element_size()
            if nbytes <= 0:
                return
            with self._lock:
                self._ranges.append((t.data_ptr(), nbytes, f, f.element_size(), t.device))
                self._ranges.sort(key=lambda r: r[0])
        except Exception:
            pass

    def read(self, addr: int, size: int):
        with self._lock:
            ranges = list(self._ranges)
        if not ranges:
            return None
        bases = [r[0] for r in ranges]
        i = bisect.bisect_right(bases, addr) - 1
        if i < 0:
            return None
        base, nbytes, flat, esize, dev = ranges[i]
        off = addr - base
        if off + size > nbytes:
            return None
        if esize <= 0 or off % esize != 0 or size % esize != 0:
            return None
        ne = size // esize
        if ne <= 0:
            return None
        try:
            with torch.device(dev):
                chunk = flat.narrow(0, off // esize, ne).to("cpu")
                return chunk.view(torch.uint8).numpy().tobytes()
        except Exception:
            return None


def _rotate(path: str):
    try:
        if os.path.exists(path) and os.path.getsize(path) > _MAX_BYTES:
            for k in range(_keep - 1, 0, -1):
                src = f"{path}.{k}"
                if os.path.exists(src):
                    os.replace(src, f"{path}.{k + 1}")
            os.replace(path, f"{path}.1")
    except Exception:
        pass


def log(kind: str, rank: int, payload: dict):
    global _log_exc_once
    try:
        if not enabled():
            return
        os.makedirs(_DIR, exist_ok=True)
        path = f"{_DIR}/{kind}_{rank}.jsonl"
        _rotate(path)
        payload = {"ts": round(time.time(), 3), **payload}
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with _log_lock, open(path, "a") as f:
            f.write(line + "\n")
    except Exception as e:
        if not _log_exc_once:
            _log_exc_once = True
            print(f"[kv_verify] instrumentation error (suppressed): {e!r}")


def _flat_ints(x):
    out: list[int] = []
    if x is None:
        return out
    if isinstance(x, (list, tuple)):
        for e in x:
            out.extend(_flat_ints(e))
    else:
        out.append(x)
    return out


def hash_sampled(reader: HbmReader, addrs, sizes) -> dict | None:
    """Hash the first _SAMPLE_REGIONS regions (each _SAMPLE_WIDTH bytes).

    addrs/sizes may be scalars, flat lists, or nested per-layer descriptors;
    they are flattened and paired positionally."""
    a = _flat_ints(addrs)
    s = _flat_ints(sizes)
    if not a or not s:
        return None
    out = {}
    for k in range(min(min(len(a), len(s)), _SAMPLE_REGIONS)):
        try:
            addr = int(a[k])
            size = int(s[k])
        except (TypeError, ValueError):
            continue
        if not addr or size <= 0:
            continue
        b = reader.read(addr, min(_SAMPLE_WIDTH, size))
        if b is None:
            return None
        out[f"{addr:x}:{size}"] = _sha(b)
    return out or None
