# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Experimental whole-block 3FS vnext backend using the optional csrc/threefs bridge."""

import ctypes as c
import hashlib
import threading

import torch
from vllm.logger import init_logger

from ..buffer import MemoryLocation
from .base import Backend

logger = init_logger(__name__)


def _load(path):
    lib = c.CDLL(path)
    ptr = c.c_void_p
    lib.three_open.argtypes = [c.c_char_p, c.c_char_p, c.POINTER(ptr)]
    lib.three_close.argtypes = [ptr]
    lib.three_close.restype = None
    lib.three_buffer.argtypes = [ptr, c.c_size_t, c.POINTER(ptr)]
    lib.three_io.argtypes = [ptr, c.c_char_p, c.c_size_t, c.c_int]
    lib.three_check.argtypes = [ptr, c.POINTER(c.c_char_p), c.c_size_t, c.POINTER(c.c_int)]
    return lib


class ThreeFSBackend(Backend):
    strict_get_results = True

    @classmethod
    def create_scheduler_client(cls, parallel_config):
        # Whole-block lookups run on the worker. Only close() is called here.
        return _SchedulerHandle()

    def __init__(self, parallel_config, lazy_init=False, *, extra_config):
        if extra_config.get("use_layerwise") or "store_tp_size" in extra_config:
            raise ValueError("ThreeFS supports whole-block KV with matching layouts only")
        if parallel_config.tensor_parallel_size != 1 or parallel_config.pipeline_parallel_size != 1:
            raise ValueError("The experimental 3FS backend requires TP1 and PP1")
        self.device_id = torch.npu.current_device()
        self._lock = threading.RLock()
        self._config = extra_config["threefs_config"].encode()
        self._table = extra_config["threefs_table"].encode()
        self._namespace = extra_config["threefs_namespace"].encode()
        if not self._namespace:
            raise ValueError("Use a nonempty namespace unique to the model revision and KV layout")
        self._trace = extra_config.get("threefs_trace", False)
        self._lib = _load(extra_config["threefs_library"])
        self._session = c.c_void_p()
        self._ranges = []
        self._closed = False
        if not lazy_init:
            self.ensure_initialized()

    def ensure_initialized(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("3FS backend is closed")
            if not self._session.value and self._lib.three_open(self._config, self._table, c.byref(self._session)):
                raise RuntimeError("3FS table initialization failed")

    def set_device(self):
        torch.npu.set_device(self.device_id)

    def register_buffer(self, buffers):
        if any(b.memory_location != MemoryLocation.DEVICE for b in buffers):
            raise ValueError("Only NPU buffers are supported")
        with self._lock:
            self._ranges = [(b.address, b.address + b.size_bytes) for b in buffers]

    def unregister_kv_caches(self):
        with self._lock:
            self._ranges.clear()

    def remove_all(self):
        raise RuntimeError("Cannot clear a shared 3FS table. Restart with a fresh threefs_namespace.")

    def _key(self, key):
        return hashlib.sha256(self._namespace + b"\0" + key.encode()).hexdigest().encode()

    def exists(self, keys):
        n = len(keys)
        if not n:
            return []
        names = (c.c_char_p * n)(*(self._key(k) for k in keys))
        hits = (c.c_int * n)()
        with self._lock:
            self.ensure_initialized()
            if self._lib.three_check(self._session, names, n, hits):
                logger.warning("3FS check failed, treating batch as misses")
                return [0] * n
        if self._trace:
            logger.info("THREEFS_CHECK %d/%d", sum(hits), n)
        return list(hits)

    def _transfer(self, keys, addrs, sizes, location, put):
        import acl

        if location not in (None, MemoryLocation.DEVICE):
            raise ValueError("Only device KV is supported")
        results = []
        self.set_device()
        with self._lock:
            self.ensure_initialized()
            for key, addresses, lengths in zip(keys, addrs, sizes, strict=True):
                segments = list(zip(addresses, lengths, strict=True))
                if not segments or any(
                    n <= 0 or not any(lo <= a and a + n <= hi for lo, hi in self._ranges) for a, n in segments
                ):
                    raise ValueError("KV segment outside registered NPU ranges")
                size = sum(n for _, n in segments)
                host = c.c_void_p()
                rc = self._lib.three_buffer(self._session, size, c.byref(host))
                name = self._key(key)
                if not rc and not put:
                    rc = self._lib.three_io(self._session, name, size, 0)
                if not rc:
                    offset = 0
                    for device, n in segments:
                        p = host.value + offset
                        # ACL_MEMCPY_DEVICE_TO_HOST = 2, ACL_MEMCPY_HOST_TO_DEVICE = 1.
                        rc = acl.rt.memcpy(p, n, device, n, 2) if put else acl.rt.memcpy(device, n, p, n, 1)
                        if rc:
                            break
                        offset += n
                if not rc and put:
                    rc = self._lib.three_io(self._session, name, size, 1)
                results.append(rc)
                if rc:
                    logger.error("3FS transfer failed, rc=%d", rc)
                elif self._trace:
                    digest = hashlib.sha256((c.c_ubyte * size).from_address(host.value)).hexdigest()
                    logger.info(
                        "THREEFS_%s key=%s bytes=%d rc=%d digest=%s",
                        "PUT" if put else "GET",
                        name[:12].decode(),
                        size,
                        rc,
                        digest,
                    )
        return results

    def put(self, keys, addrs, sizes, session_ids=None, *, memory_location=None):
        return [rc == 0 for rc in self._transfer(keys, addrs, sizes, memory_location, True)]

    def get(self, keys, addrs, sizes, *, memory_location=None):
        return self._transfer(keys, addrs, sizes, memory_location, False)

    def close(self):
        with self._lock:
            self._closed = True
            if self._session.value:
                self._lib.three_close(self._session)
                self._session = c.c_void_p()


class _SchedulerHandle:
    def close(self):
        pass
