# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One CPU gather per DP step, with a node-local, double-buffered transport.

Collectives on a given CPU group have the usual c10d ordering contract. All
members must register the same auxiliary width. Discovery is collective and
runs once per group. After an epoch starts a transport failure is terminal:
retrying one rank on Gloo would desynchronize its peers.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import importlib.util
import mmap
import os
import shutil
import socket
import struct
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, Protocol
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist
from vllm.logger import logger

_MAX_ELEMS = 1024
_MAX_RANKS = 64
_DEFAULT_SPIN_ITERS = 20000
_DEFAULT_LEADER_TRANSPORT = "gloo"
_OPS = {dist.ReduceOp.SUM: 0, dist.ReduceOp.MAX: 1, dist.ReduceOp.MIN: 2}
_TYPES = {torch.int64: "i64", torch.int32: "i32", torch.float32: "f32"}


@dataclass(frozen=True, slots=True)
class StepMetaPayload:
    num_tokens: int
    cg_mode_value: int
    uniform_token_count: int = 0
    max_query_len: int = -1
    allow_ubatching: int = 0
    num_reqs: int = 0
    allow_skip_drafts: int = 0
    lmhead_fast_eligible: int = -1
    lmhead_num_logits: int = 0
    lmhead_host_min_tokens: int = 0


@dataclass(frozen=True, slots=True)
class SyncedStepMeta:
    dp_matrix: torch.Tensor
    aux_matrix: torch.Tensor
    aux_per_rank: torch.Tensor
    live_dp_ranks: tuple[int, ...]
    aux_max: tuple[int, ...]
    aux_min: tuple[int, ...]
    aux_sum: tuple[int, ...]
    lmhead_decision: tuple[bool, int, bool] | None
    transport: str


_AUX_PROVIDER: ContextVar[Callable[[], tuple[int, ...]] | None] = ContextVar("dp_step_aux", default=None)
_LAST_STEP: ContextVar[SyncedStepMeta | None] = ContextVar("dp_last_step", default=None)
_PENDING_LM: ContextVar[tuple[int, int, int] | None] = ContextVar("dp_pending_lm", default=None)
_LM_DECISION: ContextVar[tuple[bool, int, bool] | None] = ContextVar("dp_lm_decision", default=None)
_PACK_GRAPH_VOTES: ContextVar[bool] = ContextVar("dp_pack_graph_votes", default=False)
_BYPASS_SHM: ContextVar[bool] = ContextVar("dp_bypass_shm", default=False)


def is_shm_bypassed() -> bool:
    return _BYPASS_SHM.get()


@contextmanager
def pack_graph_votes():
    """Only intercept the upstream graph negotiator's seven-row reduction."""
    token = _PACK_GRAPH_VOTES.set(True)
    try:
        yield
    finally:
        _PACK_GRAPH_VOTES.reset(token)


def try_sync_step_matrix(group: Any, votes: torch.Tensor) -> bool:
    if not _PACK_GRAPH_VOTES.get() or votes.shape != (7, group.world_size) or votes.dtype != torch.int32:
        return False
    if votes.device.type != "cpu":
        return False
    rank = group.rank_in_group
    local = StepMetaPayload(*votes[:, rank].tolist())
    provider = get_step_aux_provider()
    synced = sync_step_metadata(
        local,
        provider() if provider is not None else (),
        dp_group=group,
        dp_size=group.world_size,
        dp_rank=rank,
        dead_dp_ranks=group.dead_dp_ranks,
    )
    votes.copy_(synced.dp_matrix)
    return True


def register_step_aux_provider(provider: Callable[[], tuple[int, ...]] | None) -> None:
    _AUX_PROVIDER.set(provider)


def get_step_aux_provider() -> Callable[[], tuple[int, ...]] | None:
    return _AUX_PROVIDER.get()


def get_last_synced_step_meta() -> SyncedStepMeta | None:
    return _LAST_STEP.get()


def set_pending_lmhead_piggyback(local_ok: bool, local_num_logits: int, local_host_min_tokens: bool) -> None:
    _LM_DECISION.set(None)
    _PENDING_LM.set((int(local_ok), int(local_num_logits), int(local_host_min_tokens)))


def clear_pending_lmhead_piggyback() -> None:
    _PENDING_LM.set(None)
    _LM_DECISION.set(None)


def consume_piggybacked_lmhead_decision() -> tuple[bool, int, bool] | None:
    decision = _LM_DECISION.get()
    _LM_DECISION.set(None)
    return decision


def _is_fast_dp_sync_enabled() -> bool:
    """Return whether node-local SHM DP metadata sync is enabled in AscendConfig."""
    from vllm_ascend import ascend_config

    cfg = ascend_config._ASCEND_CONFIG
    return bool(cfg is not None and getattr(cfg, "enable_fast_dp_metadata_sync", False))


def _report_fallback(reason: str, detail: str) -> None:
    logger.warning("DP metadata SHM sync fell back (%s): %s", reason, detail)


def _import_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} at {path}")
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    return extension


def _build_or_load_ext() -> ModuleType:
    source = Path(__file__).with_name("_shm_dp_sync.cpp")
    name = "_shm_dp_sync" + sysconfig.get_config_var("EXT_SUFFIX")
    root = Path(tempfile.gettempdir()) / "vllm_ascend_shm_ext_cache"
    for binary in (source.with_name(name), root / name):
        if binary.is_file():
            if binary.stat().st_uid not in (0, os.geteuid()) or binary.stat().st_mode & 0o022:
                raise PermissionError(f"Unsafe SHM extension permissions at {binary}")
            return _import_module("_shm_dp_sync", binary)

    # Separate users and source revisions. Never load a different build just
    # because an earlier checkout populated the same host cache.
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    cache = root / f"{os.geteuid()}-{digest}"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    if cache.is_symlink() or cache.stat().st_uid != os.geteuid() or cache.stat().st_mode & 0o077:
        raise PermissionError(f"Unsafe SHM build directory at {cache}")
    binary = cache / name
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            compiler = shutil.which("g++") or shutil.which("c++")
            if not compiler:
                raise FileNotFoundError("no C++17 compiler available")
            temp = binary.with_suffix(f".so.{os.getpid()}")
            args = [compiler, "-O3", "-shared", "-fPIC", "-std=c++17", "-I" + sysconfig.get_path("include")]
            args += [str(source), "-o", str(temp), "-lpthread"]
            args += ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-lrt"]
            try:
                result = subprocess.run(args, capture_output=True, text=True, timeout=60, check=False)
                if result.returncode:
                    raise ImportError(result.stderr[-1500:])
                os.replace(temp, binary)
            finally:
                temp.unlink(missing_ok=True)
        # Serialize the first dynamic load as well. Concurrent workers would
        # otherwise all fault the same freshly linked image at once.
        return _import_module("_shm_dp_sync", binary)


@lru_cache(maxsize=2)
def _extension(pure_python: bool) -> ModuleType | None:
    if pure_python:
        _report_fallback("python_mmap", "pure_python=True")
        return None
    try:
        return _build_or_load_ext()
    except (OSError, ImportError, subprocess.SubprocessError) as exc:
        _report_fallback("python_mmap", str(exc))
        return None


def _load_shm_ext(*, pure_python: bool = False) -> ModuleType | None:
    return _extension(pure_python)


class _NativeCollective(Protocol):
    """Buffer interface of the dynamically loaded CPython type."""

    def all_gather_i64(self, data: np.ndarray, out: np.ndarray, width: int, /) -> None: ...
    def gather_to_leader_i64(self, data: np.ndarray, out: np.ndarray | None, width: int, /) -> bool: ...
    def close(self) -> None: ...
    def unlink(self) -> None: ...


class _MmapCollective:
    """Portable slow path. flock gives reads/writes interprocess ordering.

    Keep the same two-slot lifetime as the native transport. Headers store
    the most recent released epoch, attachment count and each arrival epoch.
    """

    _WORD = struct.Struct("=Q")
    _STRIDE = 8 * _MAX_ELEMS
    _HEADER = 64 * (_MAX_RANKS + 1)

    def __init__(self, path: str, rank: int, size: int, timeout_ms: int, early_unlink: bool):
        self._fd = -1
        self.rank, self.size = rank, size
        self.path = Path(path)
        self.timeout = timeout_ms / 1000
        self.epoch = 0
        self._size = self._HEADER + 2 * (size + 1) * self._STRIDE
        self._owner = rank == 0
        deadline = time.monotonic() + self.timeout
        flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT | os.O_EXCL if self._owner else 0)
        while True:
            try:
                self._fd = os.open(path, flags, 0o600)
                break
            except FileNotFoundError:
                if self._owner or time.monotonic() >= deadline:
                    raise
                time.sleep(0.001)
        try:
            if self._owner:
                if hasattr(os, "posix_fallocate"):
                    try:
                        os.posix_fallocate(self._fd, 0, self._size)
                    except OSError as exc:
                        if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS):
                            raise
                os.ftruncate(self._fd, self._size)
            else:
                while os.fstat(self._fd).st_size != self._size:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"SHM rank {rank} timed out attaching {path}")
                    time.sleep(0.001)
            self._mapping = mmap.mmap(self._fd, self._size)
            with self._locked():
                if self._read(64 * (rank + 1) + 8):
                    raise ValueError(f"rank {rank} already attached")
                self._write(64 * (rank + 1) + 8, 1)
                self._write(8, self._read(8) + 1)
            if self._owner and early_unlink:
                self._wait(lambda: self._read(8) == size, deadline)
                self.unlink()
        except BaseException:
            self.close()
            raise

    @contextmanager
    def _locked(self):
        fcntl.flock(self._fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(self._fd, fcntl.LOCK_UN)

    def _write(self, offset: int, value: int) -> None:
        self._WORD.pack_into(self._mapping, offset, value)

    def _read(self, offset: int) -> int:
        return self._WORD.unpack_from(self._mapping, offset)[0]

    def _wait(self, ready: Callable[[], bool], deadline: float) -> None:
        while True:
            with self._locked():
                if self._read(16):
                    raise RuntimeError("a peer failed the SHM collective")
                if ready():
                    return
                if time.monotonic() >= deadline:
                    self._write(16, 1)
                    raise TimeoutError(f"SHM rank {self.rank} timed out at epoch {self.epoch}")
            time.sleep(0.00005)

    def _slot(self, row: int) -> int:
        return self._HEADER + ((self.epoch & 1) * (self.size + 1) + row) * self._STRIDE

    def _arrive(self, data: np.ndarray, operation: int, split: bool) -> None:
        self.epoch += 1
        # Reserve operation 3 for gather. A mismatch must fail the entire
        # cohort, just as it does in the native arrival protocol.
        signature = data.size | (operation << 12) | (data.dtype.num << 16) | (int(split) << 32)
        with self._locked():
            start = self._slot(self.rank)
            self._mapping[start : start + data.nbytes] = data.tobytes()
            self._write(64 * (self.rank + 1) + 16, signature)
            self._write(64 * (self.rank + 1), self.epoch)
        if self.rank == 0:
            self._wait(
                lambda: all(self._read(64 * (r + 1)) == self.epoch for r in range(self.size)),
                time.monotonic() + self.timeout,
            )
            with self._locked():
                if any(self._read(64 * (r + 1) + 16) != signature for r in range(1, self.size)):
                    self._write(16, 1)
                    raise RuntimeError("mismatched SHM collectives")

    def _release(self) -> None:
        if self.rank == 0:
            with self._locked():
                self._write(0, self.epoch)
        else:
            self._wait(lambda: self._read(0) >= self.epoch, time.monotonic() + self.timeout)

    def _rows(self, data: np.ndarray) -> np.ndarray:
        return np.ndarray(
            (self.size, data.size),
            dtype=data.dtype,
            buffer=self._mapping,
            offset=self._slot(0),
            strides=(self._STRIDE, data.itemsize),
        )

    def reduce(self, data: np.ndarray, op: int, split: bool) -> bool:
        self._arrive(data, op, split)
        if self.rank == 0:
            fn = (np.add, np.maximum, np.minimum)[op]
            fn.reduce(self._rows(data), axis=0, dtype=data.dtype, out=data.reshape(-1))
        if not split:
            self.broadcast(data)
        return self.rank == 0

    def gather(self, data: np.ndarray, out: np.ndarray | None, split: bool) -> bool:
        self._arrive(data, 3, split)
        if not split:
            self._release()
        if self.rank == 0 or not split:
            assert out is not None
            out[:] = self._rows(data)
        return self.rank == 0

    def broadcast(self, data: np.ndarray) -> None:
        start = self._slot(self.size)
        if self.rank == 0:
            self._mapping[start : start + data.nbytes] = data.tobytes()
        self._release()
        if self.rank:
            data.reshape(-1)[:] = np.frombuffer(self._mapping, dtype=data.dtype, count=data.size, offset=start)

    def unlink(self) -> None:
        if self._owner:
            self.path.unlink(missing_ok=True)
            self._owner = False

    def close(self) -> None:
        if self._fd != -1:
            try:
                self.unlink()
                if hasattr(self, "_mapping"):
                    self._mapping.close()
            finally:
                os.close(self._fd)
                self._fd = -1

    def __del__(self) -> None:
        self.close()


def _shm_location(group_name: str | None) -> tuple[tuple[str, int, int], str]:
    directory = Path("/dev/shm") if sys.platform == "linux" else Path(tempfile.gettempdir())
    stat = directory.stat()
    # Mount namespaces and container hostnames can differ while sharing the
    # same tmpfs. The boot id disambiguates identical device ids on other hosts.
    boot_id = Path("/proc/sys/kernel/random/boot_id")
    host = boot_id.read_text().strip() if boot_id.is_file() else socket.gethostname()
    tag = hashlib.sha256((group_name or "dp").encode()).hexdigest()[:8]
    path = directory / f"vllm_ascend_dpsync_{os.geteuid()}_{os.getpid()}_{tag}_{uuid4().hex}"
    return (host, stat.st_dev, stat.st_ino), str(path)


LeaderReduce = Callable[[torch.Tensor, dist.ReduceOp], torch.Tensor | None]
LeaderGather = Callable[[torch.Tensor], torch.Tensor]


class _Peer(NamedTuple):
    hostname: str
    shm_identity: tuple[str, int, int] | None
    path: str
    global_rank: int
    native: bool
    transport: str
    error: str = ""
    fatal: bool = False


class HierarchicalDPControlPlane:
    """Reusable node-local handle and one inter-node operation per epoch.

    Explicit topologies are node-major with equal cohort sizes. A leader
    reduction hook takes (partial, op) and can mutate or return a tensor. A
    gather hook takes [local_size, K] and returns [world_size, K] in DP order.
    Only local rank zero executes hooks, while followers block in broadcast.
    """

    def __init__(
        self,
        local_rank: int,
        local_world_size: int,
        node_rank: int,
        num_nodes: int,
        shm_path: str,
        leader_reduce_fn: LeaderReduce | None = None,
        leader_gather_fn: LeaderGather | None = None,
        *,
        spin_iters: int | None = None,
        timeout_ms: int = 30000,
        unlink_after_attach: bool = True,
        pure_python: bool = False,
    ) -> None:
        if not 0 <= local_rank < local_world_size <= _MAX_RANKS or not 0 <= node_rank < num_nodes:
            raise ValueError("invalid local rank, cohort size or node rank")
        self.local_rank = local_rank
        self.local_world_size = local_world_size
        self.node_rank = node_rank
        self.num_nodes = num_nodes
        self.world_size = local_world_size * num_nodes
        self.rank_in_group = node_rank * local_world_size + local_rank
        self.transport = "shm" if num_nodes == 1 else "hierarchical_shm"
        self.leader_pg: dist.ProcessGroup | None = None
        self._reduce_fn, self._gather_fn = leader_reduce_fn, leader_gather_fn
        self._rank_rows: list[int] | None = None
        self._closed = False
        self._failed = False
        self._in_buf = bytearray(_MAX_ELEMS * 8)
        self._in_mv = memoryview(self._in_buf).cast("q")
        self._out_cache: dict[int, np.ndarray] = {}
        self._local_cache: dict[int, np.ndarray] = {}
        self._struct_cache: dict[int, struct.Struct] = {}
        extension = None if pure_python else _load_shm_ext()
        self._shm: _NativeCollective | _MmapCollective
        if extension is None:
            self._shm = _MmapCollective(shm_path, local_rank, local_world_size, timeout_ms, unlink_after_attach)
        else:
            if spin_iters is None:
                spin_iters = _DEFAULT_SPIN_ITERS
            self._shm = extension.ShmCollective.create_or_attach(
                shm_path, local_rank, local_world_size, local_rank == 0, unlink_after_attach, spin_iters, timeout_ms
            )

    @classmethod
    def from_process_group(
        cls,
        cpu_group: Any,
        group_name: str | None = None,
        *,
        leader_reduce_fn: LeaderReduce | None = None,
        leader_gather_fn: LeaderGather | None = None,
        leader_sockets: Sequence[socket.socket] = (),
    ) -> HierarchicalDPControlPlane | None:
        """Discover cohorts once and agree on setup failure before falling back.

        In custom/tcp_nodelay mode hooks own the link and its sockets. Any
        operation without a hook uses the dedicated Gloo leader group.
        """
        size = dist.get_world_size(cpu_group)
        if size <= 1:
            return None
        rank = dist.get_rank(cpu_group)
        transport = _DEFAULT_LEADER_TRANSPORT
        try:
            identity, path = _shm_location(group_name)
            have_native = _load_shm_ext() is not None
            info = _Peer(socket.gethostname(), identity, path, dist.get_rank(), have_native, transport)
        except OSError as exc:
            info = _Peer("", None, "", dist.get_rank(), False, transport, str(exc))
        except (ImportError, RuntimeError) as exc:
            # A strict fallback policy can reject a missing compiler on
            # only one node. Publish the failure before leaving discovery.
            info = _Peer("", None, "", dist.get_rank(), False, transport, str(exc), fatal=True)
        members = [info] * size
        dist.all_gather_object(members, info, group=cpu_group)
        for member in members:
            if member.fatal:
                raise RuntimeError(f"DP sync setup failed on global rank {member.global_rank}: {member.error}")
        nodes: dict[tuple[str, int, int], list[int]] = {}
        for index, member in enumerate(members):
            if member.shm_identity is None:
                _report_fallback("shm_unavailable", member.error)
                return None
            if member.transport != transport or transport not in ("gloo", "tcp_nodelay", "custom"):
                _report_fallback("leader_transport", "inconsistent or unknown leader transport")
                return None
            nodes.setdefault(member.shm_identity, []).append(index)
        cohorts = sorted(nodes.values(), key=lambda ranks: members[ranks[0]].global_rank)
        if max(map(len, cohorts)) > _MAX_RANKS:
            _report_fallback("shm_capacity", "more than 64 ranks share a node")
            return None
        assert info.shm_identity is not None
        local = nodes[info.shm_identity]
        plane = None
        try:
            plane = cls(
                local.index(rank),
                len(local),
                cohorts.index(local),
                len(cohorts),
                members[local[0]].path,
                leader_reduce_fn,
                leader_gather_fn,
                unlink_after_attach=False,
                pure_python=not all(members[i].native for i in local),
            )
            error = ""
        except (OSError, ValueError, OverflowError) as exc:
            error = str(exc)
        # This startup barrier doubles as consensus. Even if /dev/shm is
        # private or full on just one rank, all members keep the same backend.
        ready = torch.tensor([int(plane is not None)], dtype=torch.int32, device="cpu")
        try:
            dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=cpu_group)
            if not int(ready[0]):
                if plane is not None:
                    plane.close()
                _report_fallback("shm_attach", error or "a peer failed to attach")
                return None
            assert plane is not None
            plane.world_size, plane.rank_in_group = size, rank
            order = [r for ranks in cohorts for r in ranks]
            if any(len(ranks) != len(local) for ranks in cohorts) or order != list(range(size)):
                plane._rank_rows = local
            if plane.local_rank == 0:
                plane._shm.unlink()
            if len(cohorts) > 1:
                leader_ok = 1
                leader_error = ""
                if plane.local_rank == 0:
                    try:
                        # The DP group may itself be a strict subgroup of WORLD.
                        # Nonleaders and unrelated groups must never have to join.
                        leaders = [members[ranks[0]].global_rank for ranks in cohorts]
                        plane.leader_pg = dist.new_group(leaders, backend="gloo", use_local_synchronization=True)
                        if transport == "tcp_nodelay":
                            for sock in leader_sockets:
                                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        if transport == "gloo":
                            plane._reduce_fn = plane._gather_fn = None
                    except Exception as exc:
                        leader_ok = 0
                        leader_error = str(exc)
                # Consensus across ALL ranks (leaders + followers) so a leader
                # group setup failure rolls every member back to Gloo together.
                leader_ready = torch.tensor([leader_ok], dtype=torch.int32, device="cpu")
                dist.all_reduce(leader_ready, op=dist.ReduceOp.MIN, group=cpu_group)
                if not int(leader_ready[0]):
                    plane.close()
                    _report_fallback("leader_pg", leader_error or "a leader failed to initialize inter-node group")
                    return None
            return plane
        except BaseException:
            if plane is not None:
                plane.close()
            raise

    def _check_open(self) -> None:
        if self._closed or self._failed:
            raise RuntimeError("DP control plane is closed or failed")

    def _broadcast(self, data: np.ndarray, suffix: str) -> None:
        if not isinstance(self._shm, _MmapCollective):
            getattr(self._shm, f"broadcast_from_leader_{suffix}")(data, data.size)
        else:
            self._shm.broadcast(data)

    def all_reduce_(self, tensor: torch.Tensor, op: dist.ReduceOp = dist.ReduceOp.SUM) -> torch.Tensor:
        self._check_open()
        if not _eligible(tensor, op):
            raise ValueError("unsupported SHM tensor or reduction")
        data = tensor.detach().numpy()
        suffix, code = _TYPES[tensor.dtype], _OPS[op]
        split = self.num_nodes > 1
        try:
            if not isinstance(self._shm, _MmapCollective):
                if not split:
                    getattr(self._shm, f"all_reduce_{suffix}")(data, data.size, code)
                    return tensor
                leader = getattr(self._shm, f"reduce_to_leader_{suffix}")(data, data.size, code)
            else:
                leader = self._shm.reduce(data, code, split)
            if split:
                if leader:
                    if self._reduce_fn is not None:
                        result = self._reduce_fn(tensor, op)
                        if result is not None and result is not tensor:
                            tensor.copy_(result)
                    elif self.leader_pg is not None:
                        dist.all_reduce(tensor, op=op, group=self.leader_pg)
                    else:
                        raise RuntimeError("missing inter-node reduction")
                self._broadcast(data, suffix)
            return tensor
        except BaseException:
            self._failed = True
            raise

    def _leader_gather(self, local: torch.Tensor, result: torch.Tensor) -> None:
        if self._gather_fn is not None:
            result.copy_(self._gather_fn(local))
        elif self.leader_pg is None:
            raise RuntimeError("missing inter-node gather")
        elif self._rank_rows is None:
            dist.all_gather_into_tensor(result, local, group=self.leader_pg)
        else:
            # Unequal nodes or interleaved group ranks. Disjoint rank rows
            # make SUM an exact gather with identical shapes on all leaders.
            result.zero_()
            result[self._rank_rows] = local
            dist.all_reduce(result, group=self.leader_pg)

    def can_gather(self, width: int) -> bool:
        return 0 < width <= _MAX_ELEMS and (self.num_nodes == 1 or width * self.world_size <= _MAX_ELEMS)

    def _all_gather_i64_into(self, local_vals: Sequence[int], out: np.ndarray) -> np.ndarray:
        self._check_open()
        width = len(local_vals)
        if not self.can_gather(width):
            raise ValueError("gather exceeds the SHM slot size")
        packer = self._struct_cache.get(width)
        if packer is None:
            packer = self._struct_cache[width] = struct.Struct(f"={width}q")
        packer.pack_into(self._in_buf, 0, *local_vals)
        try:
            if self.num_nodes == 1:
                if not isinstance(self._shm, _MmapCollective):
                    self._shm.all_gather_i64(self._in_buf, out, width)
                else:
                    self._shm.gather(np.frombuffer(self._in_buf, dtype=np.int64, count=width), out, False)
            else:
                local: np.ndarray | None = None
                if self.local_rank == 0:
                    local = self._local_cache.get(width)
                    if local is None or local.shape != (self.local_world_size, width):
                        local = self._local_cache[width] = np.empty((self.local_world_size, width), dtype=np.int64)
                if not isinstance(self._shm, _MmapCollective):
                    leader = self._shm.gather_to_leader_i64(self._in_buf, local, width)
                else:
                    leader = self._shm.gather(
                        np.frombuffer(self._in_buf, dtype=np.int64, count=width), local, True
                    )
                if leader:
                    assert local is not None
                    self._leader_gather(torch.from_numpy(local), torch.from_numpy(out))
                self._broadcast(out, "i64")
            return out
        except BaseException:
            self._failed = True
            raise

    def all_gather_i64_np(self, local_vals: Sequence[int]) -> np.ndarray:
        width = len(local_vals)
        out = self._out_cache.get(width)
        if out is None or out.shape != (self.world_size, width):
            out = self._out_cache[width] = np.empty((self.world_size, width), dtype=np.int64)
        return self._all_gather_i64_into(local_vals, out)

    def all_gather_i64(self, local_vals: Sequence[int]) -> torch.Tensor:
        out = np.empty((self.world_size, len(local_vals)), dtype=np.int64)
        self._all_gather_i64_into(local_vals, out)
        return torch.from_numpy(out)

    def close(self) -> None:
        if not self._closed:
            self._shm.close()
            self._closed = True
            if self.leader_pg is not None:
                dist.destroy_process_group(self.leader_pg)
                self.leader_pg = None


# Process groups own the cache lifetime. The lock only protects construction
# and teardown; hot lookups do not serialize independent groups.
_PLANES: weakref.WeakKeyDictionary[Any, HierarchicalDPControlPlane | None] = weakref.WeakKeyDictionary()
_PLANE_LOCK = threading.Lock()


def destroy_dp_control_plane(cpu_group: Any) -> None:
    """Called by the coordinator before destroying its CPU process group."""
    if not isinstance(cpu_group, dist.ProcessGroup):
        return
    with _PLANE_LOCK:
        plane = _PLANES.pop(cpu_group, None)
    if plane is not None:
        plane.close()


def _cpu_group(group: Any) -> Any:
    return getattr(group, "cpu_group", group)


def _guarded(group: Any) -> bool:
    return bool(
        getattr(group, "dead_dp_ranks", None)
        or getattr(group, "cpu_timeout", None) is not None
        or getattr(group, "enable_fault_tolerance", False)
    )


def _control_plane(
    group: Any, name: str | None = None, *, require_explicit_env: bool = False
) -> HierarchicalDPControlPlane | None:
    del require_explicit_env
    if is_shm_bypassed():
        return None
    if not _is_fast_dp_sync_enabled() or _guarded(group):
        return None
    if isinstance(group, HierarchicalDPControlPlane):
        return group
    cpu_group = _cpu_group(group)
    if not dist.is_initialized():
        return None
    if cpu_group is None:
        cpu_group = dist.group.WORLD
    if not isinstance(cpu_group, dist.ProcessGroup):
        return None
    try:
        return _PLANES[cpu_group]
    except KeyError:
        with _PLANE_LOCK:
            if cpu_group not in _PLANES:
                plane = None
                if dist.get_backend(cpu_group) == "gloo" and dist.get_world_size(cpu_group) > 1:
                    plane = HierarchicalDPControlPlane.from_process_group(cpu_group, name)
                _PLANES[cpu_group] = plane
            return _PLANES[cpu_group]


def _eligible(tensor: torch.Tensor, op: dist.ReduceOp) -> bool:
    return (
        tensor.device.type == "cpu"
        and tensor.dtype in _TYPES
        and op in _OPS
        and tensor.is_contiguous()
        and 0 < tensor.numel() <= _MAX_ELEMS
    )


def fast_cpu_all_reduce_(
    tensor: torch.Tensor,
    group: Any | None = None,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    *,
    group_name: str | None = None,
    timeout: Any = None,
    require_explicit_env: bool = False,
) -> torch.Tensor:
    """In-place c10d-compatible CPU reduction, including the Gloo slow path."""
    if timeout is None and _eligible(tensor, op):
        plane = _control_plane(group, group_name, require_explicit_env=require_explicit_env)
        if plane is not None and plane.world_size > 1:
            return plane.all_reduce_(tensor, op)
    dist.all_reduce(tensor, op=op, group=_cpu_group(group))
    return tensor


def _group_size(group: Any) -> int:
    if hasattr(group, "world_size"):
        return group.world_size
    return dist.get_world_size(_cpu_group(group)) if dist.is_initialized() else 1


def _group_rank(group: Any) -> int:
    if hasattr(group, "rank_in_group"):
        return group.rank_in_group
    return dist.get_rank(_cpu_group(group)) if dist.is_initialized() else 0


def fast_cpu_all_gather_i64(
    local_vals: Sequence[int], group: Any | None = None, *, group_name: str | None = None
) -> torch.Tensor:
    size, width = _group_size(group), len(local_vals)
    if size > 1 and width:
        plane = _control_plane(group, group_name)
        if plane is not None and plane.can_gather(width):
            return plane.all_gather_i64(local_vals)
    local = torch.tensor(local_vals, dtype=torch.int64, device="cpu")
    if size == 1 or not width:
        return local.reshape(1, width).expand(size, width)
    out = torch.empty((size, width), dtype=torch.int64, device="cpu")
    dist.all_gather_into_tensor(out.view(-1), local, group=_cpu_group(group))
    return out


def _gloo_step(packed: tuple[int, ...], group: Any, size: int, rank: int) -> torch.Tensor:
    # Each cell has exactly one writer. Retain vLLM's original failure and
    # timeout handling when the caller supplied a GroupCoordinator, while
    # guaranteeing this Gloo fallback can never re-enter SHM (e.g. when
    # explicit dead_dp_ranks were passed while group.dead_dp_ranks is empty).
    matrix = torch.zeros((len(packed), size), dtype=torch.int64, device="cpu")
    matrix[:, rank] = torch.tensor(packed, dtype=torch.int64, device="cpu")
    token = _BYPASS_SHM.set(True)
    try:
        if hasattr(group, "cpu_all_reduce_"):
            group.cpu_all_reduce_(matrix)
        else:
            dist.all_reduce(matrix, group=_cpu_group(group))
    finally:
        _BYPASS_SHM.reset(token)
    return matrix.T


def sync_step_metadata(
    local_meta: StepMetaPayload,
    aux_i64: tuple[int, ...] = (),
    *,
    dp_group: Any | None = None,
    dp_size: int | None = None,
    dp_rank: int | None = None,
    skip_coordination: bool = False,
    dead_dp_ranks: set[int] | frozenset[int] = frozenset(),
) -> SyncedStepMeta:
    """Gather the seven graph votes, three LMHead votes and all R1 fields once."""
    _LAST_STEP.set(None)
    pending = _PENDING_LM.get()
    clear_pending_lmhead_piggyback()
    size = _group_size(dp_group) if dp_size is None else dp_size
    rank = dp_rank if dp_rank is not None else (0 if size == 1 or skip_coordination else _group_rank(dp_group))
    if not 0 <= rank < size:
        raise ValueError(f"invalid DP rank {rank} for size {size}")
    dead = dead_dp_ranks | getattr(dp_group, "dead_dp_ranks", frozenset())
    if dead and all(i in dead for i in range(size)):
        raise ValueError("a DP step requires at least one live rank")
    lm = pending or (local_meta.lmhead_fast_eligible, local_meta.lmhead_num_logits, local_meta.lmhead_host_min_tokens)
    packed = (
        local_meta.num_tokens,
        local_meta.cg_mode_value,
        local_meta.uniform_token_count,
        local_meta.max_query_len,
        local_meta.allow_ubatching,
        local_meta.num_reqs,
        local_meta.allow_skip_drafts,
        *lm,
        *aux_i64,
    )
    table_np: np.ndarray | None = None
    if size == 1 or skip_coordination:
        table = torch.tensor([packed] * size, dtype=torch.int64, device="cpu")
        transport = "local"
    else:
        plane = None if dead else _control_plane(dp_group, "dp")
        if plane is not None and plane.can_gather(len(packed)):
            table_np = plane.all_gather_i64_np(packed)
            transport = plane.transport
        else:
            table = _gloo_step(packed, dp_group, size, rank)
            transport = "gloo"
            # The monitored reduction itself may have discovered a new
            # dead rank, or replaced the coordinator's set during recovery.
            dead = dead_dp_ranks | getattr(dp_group, "dead_dp_ranks", frozenset())

    # Avoid parallel tensor reductions on these tiny CPU tables. Python ints
    # also preserve exact sums of near-limit int64 contributions.
    live = tuple(i for i in range(size) if i not in dead)
    if not live:
        raise ValueError("no live DP rank remained after synchronization")
    if table_np is not None:
        rows = table_np[:, 7:].tolist()
        dp_matrix = torch.from_numpy(np.ascontiguousarray(table_np[:, :7].T, dtype=np.int32))
        aux = torch.from_numpy(np.ascontiguousarray(table_np[:, 10:], dtype=np.int64))
    else:
        rows = table[:, 7:].tolist()
        dp_matrix = table[:, :7].T.to(dtype=torch.int32).contiguous()
        aux = table[:, 10:]
    live_rows = rows if len(live) == size else [rows[i] for i in live]
    columns = tuple(zip(*(row[3:] for row in live_rows))) if aux_i64 else ()
    decision = None
    if all(row[0] >= 0 for row in live_rows):
        decision = (
            all(row[0] == 1 for row in live_rows),
            max(1, max(row[1] for row in live_rows)),
            any(row[2] > 0 for row in live_rows),
        )
    synced = SyncedStepMeta(
        dp_matrix=dp_matrix,
        aux_matrix=aux.T,
        aux_per_rank=aux,
        live_dp_ranks=live,
        aux_max=tuple(map(max, columns)),
        aux_min=tuple(map(min, columns)),
        aux_sum=tuple(map(sum, columns)),
        lmhead_decision=decision,
        transport=transport,
    )
    _LAST_STEP.set(synced)
    # A replicated local matrix is not evidence of a cross-rank agreement.
    if not skip_coordination or size == 1:
        _LM_DECISION.set(decision)
    return synced
