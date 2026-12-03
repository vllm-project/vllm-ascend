# SPDX-License-Identifier: Apache-2.0
"""Precompiled A3 Chunk64 runtime with stream-local borrowed output/state buffers."""

import hashlib
import math
from collections import OrderedDict
from functools import cache, lru_cache
from pathlib import Path
from typing import Any, TypedDict

import torch

from .specification import Specification, validate_boundaries

MAX_CHUNKS = 256
MAX_SEQUENCES = 128
RING_SIZE = 8


class DescriptorSlot(TypedDict):
    cu: tuple[int, ...] | None
    event: Any
    dirty: bool
    pair: tuple[torch.Tensor, torch.Tensor, int] | None


class DescriptorRing:
    def __init__(self, device, max_chunks=MAX_CHUNKS, max_sequences=MAX_SEQUENCES):
        self.max_chunks = max_chunks
        self.desc_elements = max_chunks * 3
        slot_elements = ((self.desc_elements + max_sequences + 1 + 31) // 32) * 32
        self.host = torch.zeros((RING_SIZE, slot_elements), dtype=torch.int32, pin_memory=True)
        self.device = torch.empty((RING_SIZE, slot_elements), dtype=torch.int32, device=device)
        self.host_array = self.host.numpy()
        self.slots: list[DescriptorSlot] = [
            {"cu": None, "event": None, "dirty": False, "pair": None} for _ in range(RING_SIZE)
        ]
        self.lookup = {}
        self.cursor = 0
        self.hits = 0
        self.uploads = 0
        self.overflow_waits = 0
        self.active_index = None

    def protect_previous(self, cu):
        # Record only at a descriptor change, after all preceding consumers on
        # this stream. Repeated calls with identical cu never rewrite the data,
        # and do not need a per-layer NPU EventRecord.
        if self.active_index is None:
            return
        slot = self.slots[self.active_index]
        if slot["cu"] == cu or not slot["dirty"]:
            return
        event = slot["event"]
        if event is None:
            event = torch.npu.Event(enable_timing=False)
            slot["event"] = event
        assert event is not None
        event.record()
        slot["dirty"] = False

    def get(self, cu, rows, offsets):
        self.protect_previous(cu)
        index = self.lookup.get(cu)
        if index is not None:
            self.hits += 1
        else:
            index = None
            for step in range(RING_SIZE):
                candidate = (self.cursor + step) % RING_SIZE
                event = self.slots[candidate]["event"]
                if event is None or event.query():
                    index = candidate
                    break
            if index is None:
                index = self.cursor
                self.slots[index]["event"].synchronize()
                self.overflow_waits += 1
            old = self.slots[index]["cu"]
            if old is not None:
                del self.lookup[old]
            self.host_array[index, : self.desc_elements].reshape(self.max_chunks, 3)[: len(rows)] = rows
            self.host_array[index, self.desc_elements : self.desc_elements + len(offsets)] = offsets
            self.device[index].copy_(self.host[index], non_blocking=True)
            self.slots[index]["cu"] = cu
            self.lookup[cu] = index
            self.cursor = (index + 1) % RING_SIZE
            self.uploads += 1
            desc = self.device[index, : self.desc_elements].view(self.max_chunks, 3)[: len(rows)]
            off = self.device[index, self.desc_elements : self.desc_elements + len(offsets)]
            self.slots[index]["pair"] = (desc, off, index)
        self.active_index = index
        return self.slots[index]["pair"]

    def consumed(self, index):
        self.slots[index]["dirty"] = True

    def statistics(self):
        return {
            "host_allocations": 1,
            "device_allocations": 1,
            "slots": RING_SIZE,
            "hits": self.hits,
            "uploads": self.uploads,
            "overflow_waits": self.overflow_waits,
        }


def physical_span(tensor, heads, dim=None):
    shape, strides = tuple(tensor.shape), tuple(tensor.stride())
    rank = 3 if dim else 2
    if len(shape) == rank + 1:
        if shape[0] != 1:
            raise ValueError("batch must be one")
        shape, strides = shape[1:], strides[1:]
    if len(shape) != rank or shape[1] != heads or (dim and shape[-1] != dim):
        raise ValueError("unsupported tensor shape")
    if dim and strides[-1] != 1:
        raise ValueError("last stride must be one")
    if any(s < 1 for s in strides):
        raise ValueError("nonpositive stride")
    span = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    if not 0 < span < 2**31 or any(s >= 2**31 for s in strides):
        raise ValueError("span/stride exceeds int32")
    return strides[0], strides[1], span


def descriptors(cu, chunk, spec=None):
    spec = spec or Specification()
    if chunk != spec.chunk:
        raise ValueError("Chunk size does not match bundle")
    validate_boundaries(cu, spec)
    if len(cu) < 2 or cu[0] != 0 or any(a > b for a, b in zip(cu, cu[1:])):
        raise ValueError("invalid CPU sequence boundaries")
    rows: list[tuple[int, int, int]] = []
    off = [0]
    for s, (a, b) in enumerate(zip(cu, cu[1:])):
        rows.extend((s, t, min(chunk, b - t)) for t in range(a, b, chunk))
        off.append(len(rows))
    return rows, off


@lru_cache(maxsize=128)
def cached_descriptors(cu, chunk, spec):
    return descriptors(cu, chunk, spec)


def workspace_manager():
    from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

    return current_workspace_manager() if is_workspace_manager_initialized() else None


class WorkspaceUnavailable(RuntimeError):
    """The active execution stream or lane was not reserved during profiling."""


def check_workspace_growth():
    manager = workspace_manager()
    if manager is not None and manager.is_locked():
        raise WorkspaceUnavailable("ChunkGDN workspace is locked on an unprofiled execution stream")


@cache
def shared_resources(root):
    # One pool per bundle; core and norm own identical stream-ordered workspaces.
    return {}, {}


class FusedGDNRuntime:
    def __init__(self, post_norm, root):
        from .compiler import load_artifacts, load_specification

        self.root = Path(root).expanduser().resolve()
        self.spec = load_specification(str(self.root))
        self.chunk, self.post_norm = self.spec.chunk, post_norm
        self.label = "Fused TileLang ChunkGDN"
        entries, self.handles = load_artifacts(self.root)
        self.entries = {n: entries[n] for n in ("prepare", "ho_norm" if post_norm else "ho_core")}
        specs = {}
        outputs: list[str] = []
        for entry in self.entries.values():
            specs.update(entry["buffers"])
            outputs.extend(n for n in entry["outputs"] if n not in outputs)
        self.entry: dict[str, Any] = {
            "outputs": outputs,
            "buffers": specs,
            "sha256": hashlib.sha256("".join(e["sha256"] for e in self.entries.values()).encode()).hexdigest(),
        }
        self.views = OrderedDict()
        self.reported = False

    def resources(self):
        manager = workspace_manager()
        if manager is not None:
            try:
                return manager.get_persistent_resource(("fused_chunkgdn", str(self.root)), lambda: ({}, {}))
            except AssertionError as exc:
                # vLLM rejects a new resource in an unprofiled ubatch/lane after lock().
                if manager.is_locked():
                    raise WorkspaceUnavailable("ChunkGDN workspace is locked on an unprofiled execution lane") from exc
                raise
        # Standalone operator validation has no model runner/WorkspaceManager.
        return shared_resources(str(self.root))

    @property
    def arenas(self):
        return self.resources()[0]

    @property
    def descriptor_rings(self):
        return self.resources()[1]

    def descriptor_ring(self, device, stream_id):
        key = (str(device), stream_id)
        rings = self.descriptor_rings
        if key not in rings:
            check_workspace_growth()
            rings[key] = DescriptorRing(device, self.spec.max_chunks, self.spec.max_sequences)
        return rings[key]

    def prepare_workspace(self, device, stream_id):
        self.arena(device, stream_id, need_output=False)
        self.descriptor_ring(device, stream_id)

    def __call__(
        self, q, k, v, g, beta, initial, scale, meta, output=None, z=None, weight=None, *, stream_ordered=False
    ):
        if q.device.type != "npu" or any(t.device != q.device for t in [k, v, g, beta, initial]):
            raise ValueError("inputs must use the same NPU")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Fused ChunkGDN requires an uncaptured attention call")
        if any(t.dtype != torch.bfloat16 for t in [q, k, v, beta]) or g.dtype != torch.float32:
            raise ValueError("requires BF16 QKV/processed beta and FP32 gates")
        if not math.isclose(float(scale), 128**-0.5, rel_tol=1e-7):
            raise ValueError("unsupported scale")
        if getattr(meta, "head_sharded_pcp", False):
            raise ValueError("PCP not qualified")
        hk, hv = self.spec.key_heads, self.spec.value_heads
        cu = tuple(int(x) for x in meta.cu_seqlens_host)
        rows, off = cached_descriptors(cu, self.chunk, self.spec)
        ns, nt, nc = len(cu) - 1, cu[-1], len(rows)
        if tuple(initial.shape) != (ns, hv, 128, 128) or initial.dtype != torch.float32 or not initial.is_contiguous():
            raise ValueError("initial state requires contiguous FP32 [N,HV,V,K]")
        if nt == 0:
            return (output.unsqueeze(0) if output is not None else v), initial
        for t, heads, dim in [(q, hk, 128), (k, hk, 128), (v, hv, 128), (g, hv, None), (beta, hv, None)]:
            shape = tuple(t.shape)
            if len(shape) == (4 if dim else 3):
                shape = shape[1:]
            if shape[0] != nt:
                raise ValueError("token count mismatch")
            physical_span(t, heads, dim)
        if self.post_norm:
            if z is None or weight is None or z.device != q.device or weight.device != q.device:
                raise ValueError("fused norm requires Z and weight on same device")
            if z.dtype != q.dtype or weight.dtype != q.dtype or weight.shape != (128,) or not weight.is_contiguous():
                raise ValueError("unsupported fused norm types/shapes")
            shape = z.shape[1:] if z.ndim == 4 else z.shape
            if shape != (nt, hv, 128):
                raise ValueError("invalid Z token count")
        if output is not None:
            if (
                output.device != q.device
                or output.dtype != q.dtype
                or output.shape != (nt, hv, 128)
                or not output.is_contiguous()
            ):
                raise ValueError("invalid dense output")
            if any(
                torch._C._is_alias_of(output, t)
                for t in [q, k, v, g, beta, initial] + ([z, weight] if self.post_norm else [])
            ):
                raise ValueError("output must not alias inputs")
        stream = torch.npu.current_stream(q.device).stream_id
        arena = self.arena(q.device, stream, need_output=output is None)
        if torch._C._is_alias_of(initial, arena["SN"]):
            raise ValueError("Borrowed state must be cloned before use as initial state")
        ring = self.descriptor_ring(q.device, stream)
        pair = ring.get(cu, rows, off)
        buffers = dict(arena, Q=q, K=k, V=v, G=g, B=beta, S0=initial, SN=arena["SN"][:ns], Desc=pair[0], Off=pair[1])
        if output is not None:
            buffers["O"] = output
        if self.post_norm:
            buffers.update(Z=z, Weight=weight)
        scalars = {"nc": nc, "nseq": ns, "z2_s0": 128, "zh": 128, "zspan": 128}
        for n, t, heads, dim in [
            ("Q", q, hk, 128),
            ("K", k, hk, 128),
            ("V", v, hv, 128),
            ("G", g, hv, None),
            ("B", beta, hv, None),
        ]:
            st, sh, span = physical_span(t, heads, dim)
            low = n.lower()
            scalars.update({low + "span": span, low + "2_s0": st, low + "_h": sh})
        if self.post_norm:
            scalars["z2_s0"], scalars["zh"], scalars["zspan"] = physical_span(z, hv, 128)
        self.launch(buffers, scalars, stream_ordered=stream_ordered)
        ring.consumed(pair[2])
        e = self.entry
        if not self.reported:
            print(
                f"[{getattr(self, 'label', 'FullGDN')} dispatch] chunk={self.chunk}"
                f" post_norm={self.post_norm} kernel_sha={e['sha256']}",
                flush=True,
            )
            self.reported = True
        return buffers["O"][:nt].unsqueeze(0), buffers["SN"]

    def arena(self, device, stream_id, need_output=True):
        key = (str(device), stream_id)
        if key not in self.arenas:
            check_workspace_growth()
            buffers = {}
            for n in self.entry["outputs"]:
                if n == "O":
                    continue
                spec = self.entry["buffers"][n]
                shape = [
                    int(x)
                    if x.isdecimal()
                    else {"nc": self.spec.max_chunks, "nseq": self.spec.max_sequences}[x.replace(" ", "")]
                    for x in spec["shape"]
                ]
                buffers[n] = torch.empty(shape, dtype=getattr(torch, spec["dtype"]), device=device)
            buffers["MaskStrict"] = torch.tril(torch.ones(64, 64), diagonal=-1).to(device)
            buffers["MaskIncl"] = torch.tril(torch.ones(64, 64)).to(device)
            buffers["GateIndex"] = (torch.arange(64, dtype=torch.int64) * 32).to(dtype=torch.uint32, device=device)
            buffers["BetaIndex"] = (torch.arange(64, dtype=torch.int64) * 64).to(dtype=torch.uint32, device=device)
            buffers["Weight"] = torch.ones(128, dtype=torch.bfloat16, device=device)
            buffers["Z"] = buffers["Weight"]
            self.arenas[key] = buffers
        if need_output and "O" not in self.arenas[key]:
            check_workspace_growth()
            self.arenas[key]["O"] = torch.empty(
                (self.spec.max_tokens, self.spec.value_heads, 128), dtype=torch.bfloat16, device=device
            )
        return self.arenas[key]

    def launch(self, buffers, scalars, *, stream_ordered=False):
        nc = scalars["nc"]
        key = (str(buffers["Q"].device), torch.npu.current_stream(buffers["Q"].device).stream_id, nc, id(buffers["QP"]))
        views = self.views.get(key)
        if views is None:
            views = {}
            for n, h, tail in [
                ("QP", self.spec.key_heads, (64, 128)),
                ("KP", self.spec.key_heads, (64, 128)),
                ("U", self.spec.value_heads, (64, 128)),
                ("W", self.spec.value_heads, (64, 128)),
                ("GC", self.spec.value_heads, (64,)),
            ]:
                total = h * nc
                for size in tail:
                    total *= size
                views[n] = buffers[n].flatten()[:total].view(h, nc, *tail)
            self.views[key] = views
            if len(self.views) > 128:
                self.views.popitem(last=False)
        self.views.move_to_end(key)
        buffers.update(views)
        for name, e in self.entries.items():
            torch.ops.ascend_tilelang_gdn.launch_out(
                self.handles[name],
                [buffers[n] for n in e["inputs"]],
                [buffers[n] for n in e["outputs"]],
                [int(scalars[p["key"]]) for p in e["scalars"]],
                stream_ordered,
            )


@cache
def get_runtime(post_norm, root):
    # One runtime per artifact directory/norm mode per worker. Arenas and
    # descriptor events are keyed by device and stream; workers are single-threaded.
    return FusedGDNRuntime(post_norm, root)
