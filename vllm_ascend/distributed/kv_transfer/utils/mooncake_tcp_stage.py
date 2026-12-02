# SPDX-License-Identifier: Apache-2.0
"""Host-only Mooncake transport for the packaged Ascend connector's pull API."""
import ctypes
import json
import logging
import os
from pathlib import Path
import threading
import time
from multiprocessing.connection import Client, Listener

import torch
from vllm_ascend.distributed.kv_transfer.utils.mooncake_incoming_mla import IncomingMLA


LOG = logging.getLogger(__name__)
WINDOW = 16 << 20


def check(rc):
    if rc != 0:
        raise RuntimeError(f"TCP staging returned {rc}")


def batches(local, remote, lengths):
    batch, used = [], 0
    for dst, src, length in zip(local, remote, lengths, strict=True):
        while length > 0:
            n = min(WINDOW - used, length)
            batch.append((dst, src, n))
            used += n
            src, dst, length = src + n, dst + n, length - n
            if used == WINDOW or len(batch) == 1024:
                yield batch
                batch, used = [], 0
    if batch:
        yield batch


class HostStage:
    def __init__(self, hostname, role, options):
        from mooncake.engine import TransferEngine

        key_file = options.get("host_tcp_auth_file")
        key = Path(key_file).read_text(encoding="ascii").strip() if key_file else os.environ.get("GLM_STAGE_KEY", "")
        self.key = bytes.fromhex(key)
        if len(self.key) != 32:
            raise ValueError("GLM_STAGE_KEY must contain 32 hex-encoded bytes")
        basis = options.get("incoming_mla_basis_dir")
        peer = options.get("incoming_mla_prefill_host")
        if bool(basis) != bool(peer) or (basis and role != "kv_consumer"):
            raise ValueError("Incoming MLA requires both a basis and a prefill host on the consumer")
        self.incoming_mla = IncomingMLA(basis, peer, options.get("incoming_mla_backend", "cpu")) if basis else None
        self.host = hostname
        self.device = torch.npu.current_device()
        self.engine = TransferEngine()
        check(self.engine.initialize(hostname, "P2PHANDSHAKE", "tcp", ""))
        self.window = torch.empty(WINDOW, dtype=torch.uint8, pin_memory=True)
        self.host_ptr = self.window.data_ptr()
        check(self.engine.register_memory(self.host_ptr, WINDOW))
        self.copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
        self.copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                              ctypes.c_size_t, ctypes.c_int]
        self.lock = threading.Lock()
        self.regions = []
        self.listener = None
        if role == "kv_producer":
            self.listener = Listener((hostname, 0), authkey=self.key)

    def get_rpc_port(self):
        return self.listener.address[1] if self.listener else self.engine.get_rpc_port()

    def register_buffer(self, ptrs, sizes):
        self.regions = [(p, p + n) for p, n in zip(ptrs, sizes, strict=True)]
        if self.listener and not getattr(self, "_serving", False):
            self._serving = True
            threading.Thread(target=self.serve, daemon=True).start()

    def validate(self, addr, size):
        if size <= 0 or not any(lo <= addr and addr + size <= hi for lo, hi in self.regions):
            raise ValueError("transfer outside registered KV cache")

    def serve(self):
        torch.npu.set_device(self.device)
        while True:
            try:
                with self.listener.accept() as conn:
                    while conn.poll(30):
                        spans = json.loads(conn.recv_bytes(65536))
                        if not spans:
                            break
                        if len(spans) > 1024 or sum(n for _, n in spans) > WINDOW:
                            raise ValueError("oversize transfer")
                        for addr, n in spans:
                            self.validate(addr, n)
                        offset = 0
                        for addr, n in spans:
                            check(self.copy(self.host_ptr + offset, n, addr, n, 2))
                            offset += n
                        conn.send_bytes(json.dumps([self.engine.get_rpc_port(), self.host_ptr]).encode())
                        # The next request is issued only after the synchronous read.
            except EOFError:
                pass
            except Exception:
                LOG.exception("producer staging failed")

    def batch_transfer_sync_read(self, session_id, local, remote, sizes, request_id):
        host, port = session_id.rsplit(":", 1)
        start = time.monotonic()
        net = pack = copy = 0.0
        with self.lock, Client((host, int(port)), authkey=self.key) as conn:
            for batch in batches(local, remote, sizes):
                for dst, _, n in batch:
                    self.validate(dst, n)
                t0=time.monotonic()
                conn.send_bytes(json.dumps([(src, n) for _, src, n in batch]).encode())
                if not conn.poll(30):
                    raise TimeoutError("producer staging timeout")
                te_port, ptr = json.loads(conn.recv_bytes(128))
                total = sum(n for _, _, n in batch)
                t1=time.monotonic()
                pack += t1-t0
                check(self.engine.batch_transfer_sync_read(f"{host}:{te_port}", [self.host_ptr], [ptr], [total]))
                t2=time.monotonic()
                net += t2-t1
                offset = 0
                for dst, _, n in batch:
                    check(self.copy(dst, n, self.host_ptr + offset, n, 1))
                    offset += n
                copy += time.monotonic()-t2
            conn.send_bytes(b"[]")
        record=dict(req=request_id, pid=os.getpid(), start=start, end=time.monotonic(), network_read_s=net,
                    producer_staging_and_control_s=pack, h2d_s=copy, byte_count=sum(sizes))
        LOG.info("Mooncake host TCP pull %s", json.dumps(record))
        return 0

