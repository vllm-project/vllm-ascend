# SPDX-License-Identifier: Apache-2.0
"""Precompiled A3 Chunk64 runtime with stream-local borrowed output/state buffers."""

import hashlib
import math
from collections import OrderedDict
from functools import cache, lru_cache
from pathlib import Path

import torch

from .descriptors import DescriptorRing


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


def descriptors(cu, chunk):
    if len(cu) < 2 or cu[0] != 0 or any(a > b for a, b in zip(cu, cu[1:])):
        raise ValueError("invalid CPU sequence boundaries")
    if cu[-1] > 8192 or len(cu) - 1 > 128:
        raise ValueError("exceeds precompiled capacity")
    rows, off = [], [0]
    for s, (a, b) in enumerate(zip(cu, cu[1:])):
        rows.extend((s, t, min(chunk, b - t)) for t in range(a, b, chunk))
        off.append(len(rows))
    return rows, off


@lru_cache(maxsize=128)
def cached_descriptors(cu, chunk):
    return descriptors(cu, chunk)


class FusedGDNRuntime:
    def __init__(self, post_norm, root):
        from .artifacts import load_artifacts

        self.root = Path(root).expanduser().resolve()
        self.chunk, self.post_norm = 64, post_norm
        self.label = "Fused TileLang ChunkGDN"
        self.entries, self.handles = load_artifacts(self.root, post_norm)
        specs, outputs = {}, []
        for entry in self.entries.values():
            specs.update(entry["buffers"])
            outputs.extend(n for n in entry["outputs"] if n not in outputs)
        self.entry = {
            "outputs": outputs,
            "buffers": specs,
            "sha256": hashlib.sha256("".join(e["sha256"] for e in self.entries.values()).encode()).hexdigest(),
        }
        self.arenas, self.views, self.descriptor_rings = {}, OrderedDict(), {}
        self.reported = False

    def __call__(self, q, k, v, g, beta, initial, scale, meta, output=None, z=None, weight=None):
        if q.device.type != "npu" or any(t.device != q.device for t in [k, v, g, beta, initial]):
            raise ValueError("inputs must use the same NPU")
        if any(t.dtype != torch.bfloat16 for t in [q, k, v, beta]) or g.dtype != torch.float32:
            raise ValueError("requires BF16 QKV/processed beta and FP32 gates")
        if not math.isclose(float(scale), 128**-0.5, rel_tol=1e-7):
            raise ValueError("unsupported scale")
        if getattr(meta, "head_sharded_pcp", False):
            raise ValueError("PCP not qualified")
        cu = tuple(int(x) for x in meta.cu_seqlens_host)
        rows, off = cached_descriptors(cu, self.chunk)
        ns, nt, nc = len(cu) - 1, cu[-1], len(rows)
        if tuple(initial.shape) != (ns, 24, 128, 128) or initial.dtype != torch.float32 or not initial.is_contiguous():
            raise ValueError("initial state requires contiguous FP32 [N,24,V,K]")
        if nt == 0:
            return (output.unsqueeze(0) if output is not None else v), initial
        for t, heads, dim in [(q, 8, 128), (k, 8, 128), (v, 24, 128), (g, 24, None), (beta, 24, None)]:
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
            if shape != (nt, 24, 128):
                raise ValueError("invalid Z token count")
        if output is not None:
            if (
                output.device != q.device
                or output.dtype != q.dtype
                or output.shape != (nt, 24, 128)
                or not output.is_contiguous()
            ):
                raise ValueError("invalid dense output")
            if any(
                torch._C._is_alias_of(output, t)
                for t in [q, k, v, g, beta, initial] + ([z, weight] if self.post_norm else [])
            ):
                raise ValueError("output must not alias inputs")
        stream = torch.npu.current_stream(q.device).stream_id
        arena = self.arena(q.device, stream)
        key = (str(q.device), stream)
        ring = self.descriptor_rings.get(key)
        if ring is None:
            ring = DescriptorRing(q.device)
            self.descriptor_rings[key] = ring
        pair = ring.get(cu, rows, off)
        buffers = dict(arena, Q=q, K=k, V=v, G=g, B=beta, S0=initial, SN=arena["SN"][:ns], Desc=pair[0], Off=pair[1])
        if output is not None:
            buffers["O"] = output
        if self.post_norm:
            buffers.update(Z=z, Weight=weight)
        scalars = {"nc": nc, "nseq": ns, "zt": 128, "zh": 128, "zspan": 128}
        for n, t, heads, dim in [
            ("Q", q, 8, 128),
            ("K", k, 8, 128),
            ("V", v, 24, 128),
            ("G", g, 24, None),
            ("B", beta, 24, None),
        ]:
            st, sh, span = physical_span(t, heads, dim)
            low = n.lower()
            scalars.update({low + "span": span, low + "2_s0": st, low + "_t": st, low + "_h": sh})
            scalars[{"Q": "qh", "K": "khstride", "V": "vh", "G": "gh", "B": "bh"}[n]] = sh
        if self.post_norm:
            scalars["zt"], scalars["zh"], scalars["zspan"] = physical_span(z, 24, 128)
        scalars["z2_s0"] = scalars["zt"]
        self.launch(buffers, scalars)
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

    def arena(self, device, stream_id):
        key = (str(device), stream_id)
        if key not in self.arenas:
            buffers = {}
            for n in self.entry["outputs"]:
                spec = self.entry["buffers"][n]
                shape = [
                    int(x) if x.isdecimal() else {"nc": 256, "nseq": 128}[x.replace(" ", "")] for x in spec["shape"]
                ]
                buffers[n] = torch.empty(shape, dtype=getattr(torch, spec["dtype"]), device=device)
            buffers["MaskStrict"] = torch.tril(torch.ones(64, 64), diagonal=-1).to(device)
            buffers["MaskIncl"] = torch.tril(torch.ones(64, 64)).to(device)
            buffers["GateIndex"] = (torch.arange(64, dtype=torch.int64) * 32).to(dtype=torch.uint32, device=device)
            buffers["BetaIndex"] = (torch.arange(64, dtype=torch.int64) * 64).to(dtype=torch.uint32, device=device)
            buffers["Weight"] = torch.ones(128, dtype=torch.bfloat16, device=device)
            buffers["Z"] = buffers["Weight"]
            self.arenas[key] = buffers
        return self.arenas[key]

    def launch(self, buffers, scalars):
        nc = scalars["nc"]
        key = (str(buffers["Q"].device), torch.npu.current_stream(buffers["Q"].device).stream_id, nc)
        views = self.views.get(key)
        if views is None:
            views = {}
            for n, h, tail in [
                ("QP", 8, (64, 128)),
                ("KP", 8, (64, 128)),
                ("U", 24, (64, 128)),
                ("W", 24, (64, 128)),
                ("GC", 24, (64,)),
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
            )


@cache
def get_runtime(post_norm, root):
    # One runtime per artifact directory/norm mode per worker. Arenas and
    # descriptor events are keyed by device and stream; workers are single-threaded.
    return FusedGDNRuntime(post_norm, root)
