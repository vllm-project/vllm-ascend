# SPDX-License-Identifier: Apache-2.0
"""Experimental worker adapter. No transport, IPC, or external device users."""

import ctypes as c
import gc
import logging
import os
import subprocess
import time
from pathlib import Path

import card
import torch
import torch_npu
from rank_gate import coordinated, unanimous

log = logging.getLogger("vllm.ascend.ckpt")


class Inventory(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in ("regions", "keep", "discard", "mapped", "saved")]


class Resident:
    def __init__(self, device):
        self.run = Path(__file__).resolve().parent / "current"
        self.idle = card.usage((self.run / "idle2.txt").read_text())
        self.cycle = 0
        from triton_rebind import track_kernels

        track_kernels()
        self.device = device
        self.bridge = c.CDLL(str(Path(__file__).resolve().parent / "libtorch_checkpoint.so"))
        self.bridge.ckpt_events_enable.restype = None
        self.bridge.ckpt_events_enable()
        self.lib = c.CDLL(str(Path(__file__).resolve().parent / "libcheckpoint.so"))
        self.lib.ckpt_backup.argtypes = self.lib.ckpt_restore.argtypes = [c.c_uint64]
        self.lib.ckpt_covers.argtypes = [c.c_void_p, c.c_size_t]
        self.identity = (os.getpid(), Path("/proc/self/stat").read_text().split()[21])
        self.check(self.lib.ckpt_start, device)
        self.asleep = False
        self.queue = c.CDLL(str(Path(__file__).resolve().parent / "libqueue_context.so"))
        self.queue.ckpt_queue_bind.argtypes = [c.c_void_p, c.c_int]

    def refresh_queue(self, restore):
        stream = torch.npu.current_stream().npu_stream
        self.check(self.queue.ckpt_queue_bind, stream, int(restore))

    def check(self, f, *args):
        t = time.monotonic()
        rc = f(*args)
        log.warning(
            "resident %s device=%s %s rc=%d state=%s seconds=%.4f",
            self.identity,
            self.device,
            f.__name__,
            rc,
            self.lib.ckpt_state_get(),
            time.monotonic() - t,
        )
        if rc:
            raise RuntimeError((f.__name__, rc, self.lib.ckpt_state_get()))

    def inventory(self):
        stat = Inventory()
        self.check(self.lib.ckpt_describe, c.byref(stat))
        result = {k: getattr(stat, k) for k, _ in stat._fields_}
        log.warning("resident %s inventory %s", self.identity, result)
        return stat

    def collective(self, operation):
        from vllm.distributed.parallel_state import get_world_group

        start = time.monotonic()
        coordinated(self.lib, get_world_group().cpu_group, operation, 8 << 30)
        log.warning(
            "resident %s device=%s ckpt_%s rc=0 state=%s seconds=%.4f",
            self.identity,
            self.device,
            operation,
            self.lib.ckpt_state_get(),
            time.monotonic() - start,
        )

    def barrier(self):
        from vllm.distributed.parallel_state import get_world_group

        torch.distributed.barrier(group=get_world_group().cpu_group)

    def preflight(self):
        from vllm_ascend.device_allocator.camem import CaMemAllocator

        if self.identity != (
            os.getpid(),
            Path("/proc/self/stat").read_text().split()[21],
        ):
            raise RuntimeError("worker identity changed")
        manager = CaMemAllocator.get_instance()
        unknown = []
        trimmed = getattr(manager, "checkpoint_trimmed", set())
        skipped = 0
        for seg in torch.npu.memory_snapshot():
            addr, size = seg["address"], seg["total_size"]
            if addr in manager.pointer_to_data:
                continue
            pool = tuple(seg.get("segment_pool_id") or ())
            if (
                (pool, addr, size) in trimmed
                and seg["allocated_size"] == 0
                and seg["active_size"] == 0
                and all(b["state"] == "inactive" for b in seg["blocks"])
            ):
                skipped += 1
                continue
            if not self.lib.ckpt_covers(addr, size):
                unknown.append((hex(addr), size, pool, seg["allocated_size"], seg["active_size"]))
        log.warning("resident verified unmapped CaMem blocks %d of %d", skipped, len(trimmed))
        if unknown:
            raise RuntimeError(("untracked NPU segments", len(unknown), unknown[:12]))
        self.inventory()
        return manager

    def sleep(self, worker):
        hccl = worker.sleep_wakeup_manager.hccl
        if hccl._skip_hccl_cleanup_for_cycle:
            raise RuntimeError("incomplete HCCL teardown")
        if not hccl.release_lifecycle_anchor():
            raise RuntimeError("missing HCCL anchor")
        self.barrier()
        gc.collect()
        torch.npu.synchronize()
        torch.npu.empty_cache()
        torch.npu.host_empty_cache()
        manager = self.preflight()
        for item in manager.pointer_to_data.values():
            if not item.is_asleep:
                raise RuntimeError("CaMem still active")
            if item.cpu_backup_tensor is not None:
                manager._release_cpu_backup(item.cpu_backup_tensor)
        self.refresh_queue(False)
        self.collective("backup")
        self.barrier()
        self.check(self.bridge.ckpt_events_detach)
        self.check(self.lib.ckpt_release)
        self.asleep = True
        self.barrier()
        stat = self.inventory()
        from vllm.distributed.parallel_state import get_world_group

        group = get_world_group().cpu_group
        ok = not stat.mapped and stat.saved == stat.keep
        if torch.distributed.get_rank(group) == 0:
            try:
                # HBM accounting can lag context teardown. The wait is inside
                # /sleep and timed. Save every reading, including any overage.
                deadline = time.monotonic() + 15
                attempt = 0
                while True:
                    raw = subprocess.check_output(
                        ["npu-smi", "info"],
                        text=True,
                        timeout=8,
                        env={k: v for k, v in os.environ.items() if k != "LD_PRELOAD"},
                    )
                    try:
                        delta = card.confirm_release(self.idle, raw)
                    except RuntimeError:
                        (self.run / f"pending{self.cycle}-{attempt}.txt").write_text(raw)
                        if time.monotonic() >= deadline:
                            raise
                        attempt += 1
                        time.sleep(0.25)
                        continue
                    (self.run / f"release{self.cycle}.txt").write_text(raw)
                    log.warning(
                        "resident released card delta MiB %s after %s retries",
                        delta,
                        attempt,
                    )
                    break
            except Exception:
                ok = False
                log.exception("cannot confirm release")
        if not unanimous(group, ok):
            raise RuntimeError("incomplete physical release, do not lend devices")
        self.cycle += 1

    def wake(self):
        if not self.asleep:
            return
        self.collective("restore")
        torch_npu._C._recovery_all_npu_stream(self.device)
        self.refresh_queue(True)
        count = c.c_size_t()
        self.check(
            self.bridge.ckpt_events_attach,
            c.c_void_p(torch.npu.current_stream().npu_stream),
            c.byref(count),
        )
        torch.npu.synchronize()
        log.warning("resident device=%d restored %d events", self.device, count.value)
        from triton_rebind import reload_kernels

        reload_kernels(self.device)
        self.barrier()
        self.check(self.lib.ckpt_unlock)
        self.asleep = False
        self.inventory()
        prime_metadata(self.device)
        if self.cycle == 1 and (self.run / "trace_qli").exists():
            from diagnose import install

            install()
        self.barrier()


def prime_metadata(dev):
    q, k, r = [torch.tensor(a, dtype=torch.int32, device="npu") for a in ([0, 1], [64], [1])]
    y = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
        num_heads_q=64,
        num_heads_k=1,
        head_dim=128,
        topk=32,
        quant_mode=2,
        cu_seqlens_q=q,
        seqused_k=k,
        cmp_residual_k=r,
        batch_size=1,
        max_seqlen_q=1,
        max_seqlen_k=257,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=4,
        device=f"npu:{dev}",
    )
    torch.npu.synchronize()
    if y.numel() != 1024 or y[0].item() != 1:
        raise RuntimeError("AICPU warmup metadata mismatch")
    log.warning("resident device %d AICPU metadata ready", dev)
