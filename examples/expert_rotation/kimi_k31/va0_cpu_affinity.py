"""Give VA0 expert copies and operator submission separate CPU cores on A5."""

import ctypes as C
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import get_native_id


class Transfer(C.Structure):
    _fields_ = [
        ("dst", C.c_void_p),
        ("src", C.c_void_p),
        ("bytes", C.c_size_t),
        ("stream", C.c_void_p),
        ("kind", C.c_int),
    ]


H2D, D2D = 1, 3  # aclrtMemcpyKind
_copy = None


def cpu_list(value):
    cpus: set[int] = set()
    for item in value.strip().split(","):
        start, _, end = item.partition("-")
        cpus.update(range(int(start), int(end or start) + 1))
    return cpus


def core_roles(pool, siblings):
    copy_cpu = min(pool)
    copy_core = siblings(copy_cpu)
    op_candidates = pool - copy_core
    if not op_candidates:
        raise RuntimeError("VA0 copy and operator submission need distinct physical cores")
    op_cpu = min(op_candidates)
    op_core = siblings(op_cpu)
    auxiliary = op_candidates - op_core
    if not auxiliary or copy_core & op_core:
        raise RuntimeError("A5 affinity pool has no separate core for auxiliary threads")
    return copy_cpu, op_cpu, auxiliary, copy_core, op_core


def _thread_names():
    names = {}
    for task in Path("/proc/self/task").iterdir():
        try:
            names[int(task.name)] = (task / "comm").read_text().strip()
        except FileNotFoundError:
            continue
    return names


def _function(lib, name, *argtypes):
    func = getattr(lib, name)
    func.argtypes = argtypes
    func.restype = C.c_int
    return func


def _check(status, action):
    if status:
        raise RuntimeError(f"{action} failed with ACL status {status}")


class CopySubmitter:
    def __init__(self, copy_cpu, op_cpu, device, record):
        self.copy_cpu = copy_cpu
        self.op_cpu = op_cpu
        self.device = device
        self.record = record
        self.first_batch = True
        native = C.CDLL(str(Path(__file__).with_name("libk31_va0_bound.so")))
        acl = C.CDLL("libascendcl.so")
        self._stream = _function(native, "k31_va0_bound_stream", C.POINTER(C.c_void_p))
        self._copy = _function(native, "k31_va0_bound_copy", C.POINTER(Transfer), C.c_size_t, C.POINTER(C.c_size_t))
        self._set_device = _function(acl, "aclrtSetDevice", C.c_int)
        self._get_context = _function(acl, "aclrtGetCurrentContext", C.POINTER(C.c_void_p))
        self._set_context = _function(acl, "aclrtSetCurrentContext", C.c_void_p)
        self._context = C.c_void_p()
        _check(self._get_context(C.byref(self._context)), "Reading the model worker ACL context")
        self.executor = ThreadPoolExecutor(max_workers=1)
        try:
            self.tid = self.executor.submit(self._prepare).result()
        except BaseException:
            self.executor.shutdown()
            raise

    def _prepare(self):
        Path("/proc/thread-self/comm").write_text("k31_va0_copy\n")
        os.sched_setaffinity(0, {self.copy_cpu})
        _check(self._set_device(self.device), "Selecting the copy thread NPU")
        context = C.c_void_p()
        _check(self._get_context(C.byref(context)), "Reading the copy thread ACL context")
        if self._context.value != context.value:
            _check(self._set_context(self._context), "Sharing the model worker ACL context")
        if os.sched_getaffinity(0) != {self.copy_cpu}:
            raise RuntimeError("VA0 copy thread is not bound to the selected CPU")
        return get_native_id()

    def stream(self):
        handle = C.c_void_p()
        _check(self._stream(C.byref(handle)), "Acquiring the ordered VA0 copy stream")
        if not handle.value:
            raise RuntimeError("VA0 bound submission requires an explicit stream")
        return handle.value

    def submit(self, transfers):
        # Keep references to the batch until every native launch has returned.
        # The caller can then record completion events on both device streams.
        batch = (Transfer * len(transfers))(*transfers)
        self.executor.submit(self._submit, batch).result()

    def _submit(self, batch):
        failed = C.c_size_t()
        _check(
            self._copy(batch, len(batch), C.byref(failed)), f"Submitting the bound VA0 copy batch (span {failed.value})"
        )
        if self.first_batch:
            mask = os.sched_getaffinity(0)
            if get_native_id() != self.tid or mask != {self.copy_cpu}:
                raise RuntimeError("VA0 copies were submitted outside the dedicated CPU")
            self.record(
                "copy_affinity_first_batch",
                worker_pid=os.getpid(),
                copy_tid=self.tid,
                copy_cpu=self.copy_cpu,
                op_cpu=self.op_cpu,
                h2d_spans=sum(t.kind == H2D for t in batch),
                d2d_spans=sum(t.kind == D2D for t in batch),
            )
            self.first_batch = False


def active_copy():
    return _copy


def install(record):
    import torch

    from vllm_ascend.cpu_binding import CpuAlloc

    def bind_threads(binder):
        global _copy
        npu = binder.current_npu
        pool = set(binder.assign_main[npu])
        numa = binder.get_single_numa_node(sorted(pool))
        affinity = set(binder.device_info.npu_affinity[npu])
        if numa is None or numa != binder.get_single_numa_node(sorted(affinity)):
            raise RuntimeError(f"CPU pool for NPU {npu} is not NUMA-local")

        def siblings(cpu):
            path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            return cpu_list(path.read_text())

        copy_cpu, op_cpu, auxiliary, copy_core, op_core = core_roles(pool, siblings)
        main_tid = get_native_id()
        names = _thread_names()
        acl_tids = sorted(tid for tid, name in names.items() if name.startswith("acl_thread"))
        if not acl_tids:
            raise RuntimeError("Torch NPU operator submission thread was not found after warmup")
        op_tids = {os.getpid(), main_tid, *acl_tids}
        for tid in names:
            try:
                os.sched_setaffinity(tid, {op_cpu} if tid in op_tids else auxiliary)
            except ProcessLookupError:
                if tid in op_tids:
                    raise
        submitter = CopySubmitter(copy_cpu, op_cpu, torch.npu.current_device(), record)
        for tid in op_tids:
            if os.sched_getaffinity(tid) != {op_cpu}:
                raise RuntimeError(f"Operator submission thread {tid} has the wrong CPU affinity")
        record(
            "copy_affinity_ready",
            worker_pid=os.getpid(),
            npu=npu,
            numa=numa,
            copy_tid=submitter.tid,
            copy_cpu=copy_cpu,
            copy_core=sorted(copy_core),
            op_cpu=op_cpu,
            op_core=sorted(op_core),
            acl_tids=acl_tids,
            main_tid=main_tid,
            op_tids=sorted(op_tids),
            auxiliary=sorted(auxiliary),
            worker_pool=sorted(pool),
        )
        _copy = submitter

    CpuAlloc.bind_ascend_950_threads = bind_threads
