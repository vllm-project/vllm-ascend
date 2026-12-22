# SPDX-License-Identifier: Apache-2.0
"""Capture real C8 MTP2 selections with --worker-extension-cls qsa_trace.TraceWorker.

One benchmark per pair of TP workers. Start after service warmup and flush
after all requests drain. Both timestamps use the host's perf_counter clock.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

QSA_LAYERS = tuple(range(3, 48, 4))
LAYERS = len(QSA_LAYERS)
WIDTH = 515  # 512 group IDs followed by three residual token IDs
HEADER = 32  # before, after, graph totals (4 int64 counters each), then padding
HISTORY = 288
MIN_STEPS = 80
WARMUP = 32
PROMPT = 131072
GROUP_BYTES = 2080


class _GraphTrace:
    """One shared device frame. All operations in record are captured in the target graph."""

    def __init__(self, config):
        self.config = config
        self.batch = config["batch"]
        if self.batch not in (48, 52, 56) or config["dp"] not in (0, 1):
            raise ValueError("Expected two decode services with 48, 52 or 56 requests each")
        self.rows = self.batch * 3
        self.words = (HEADER + self.rows * (WIDTH + 2) + 31) // 32 * 32

    def bind(self, layer, pool, index, device):
        if not hasattr(pool, "_qsa_trace"):
            pool._qsa_trace = torch.zeros((LAYERS, self.words), dtype=torch.int32, device=device)
        layer._qsa_trace = pool._qsa_trace
        layer._qsa_trace_index = index

    def record(self, layer, states, ids, positions, compact, stats, d):
        if d != self.batch or compact.shape != (self.rows, WIDTH):
            return None
        frame = layer._qsa_trace[layer._qsa_trace_index]
        frame[:8].copy_(stats.view(torch.int32))
        # Scheduled rows can move between steps. Save the persistent state ID
        # and original logical position for each of the three verification rows.
        valid = (ids >= 0) & (ids < d)
        stable = states.index_select(0, ids.clamp(0, d - 1)).masked_fill(~valid, -1)
        rows = self.rows
        frame[HEADER : HEADER + rows].copy_(stable)
        frame[HEADER + rows : HEADER + 2 * rows].copy_(positions[:rows])
        frame[HEADER + 2 * rows : HEADER + rows * (2 + WIDTH)].view(rows, WIDTH).copy_(compact)
        return frame[8:16]  # Product code snapshots the counters here after refill.


class _Recorder:
    """Keep ordered pinned snapshots, without host reads or synchronizations during generation."""

    def __init__(self, worker, hook):
        runner = worker.model_runner
        self.manager = runner.cudagraph_manager
        self.run = self.manager.run_fullgraph
        self.rows = hook.rows
        self.names = [""] * LAYERS
        self.events = []
        self.calls = 0
        self.hook = hook
        start = None
        for name, layer in runner.compilation_config.static_forward_context.items():
            i = getattr(layer, "_qsa_trace_index", None)
            if i is None:
                continue
            first, end = layer._qsa_cold_range
            if (start is not None and first != start) or end - first != hook.config["cold_pages"]:
                raise ValueError(f"Unexpected cold range on {name}")
            if start is None:
                start = first
                self.data = layer._qsa_trace
                self.stats = layer._qsa_offload_stats
            if self.data is not layer._qsa_trace or self.stats is not layer._qsa_offload_stats:
                raise ValueError("Expected one shared QSA pool")
            self.names[i] = name
        if not all(self.names) or tuple(int(n.split(".layers.")[1].split(".")[0]) for n in self.names) != QSA_LAYERS:
            raise ValueError("Expected all twelve QSA layers in model order")
        self.start = start
        self.ring = torch.empty((HISTORY, LAYERS, hook.words), dtype=torch.int32, device="cpu", pin_memory=True)

    def __call__(self, desc):
        result = self.run(desc)
        stamp = perf_counter()
        if desc.num_tokens == self.rows and desc.num_reqs == self.hook.batch:
            # One D2H copy per full graph. Also record the shared end-of-graph
            # counters independently from per-layer before/after samples.
            self.data[0, 16:24].copy_(self.stats.view(torch.int32), non_blocking=True)
            self.ring[len(self.events) % HISTORY].copy_(self.data, non_blocking=True)
            self.events.append((self.calls, stamp))
        self.calls += 1
        return result

    def export(self, worker, lo, hi):
        frames = [(i, step, t) for i, (step, t) in enumerate(self.events) if lo <= t <= hi]
        # The first full graph establishes the counter baseline. Never
        # silently drop a missing graph or truncate a measurement window.
        if len(frames) <= MIN_STEPS:
            raise ValueError(f"Need a baseline plus {MIN_STEPS} full decode steps, found {len(frames)} frames")
        if frames[0][0] < len(self.events) - HISTORY:
            raise ValueError("Trace ring wrapped over the measurement window, shorten the run")
        steps = [f[1] for f in frames]
        if any(b != a + 1 for a, b in zip(steps, steps[1:])):
            raise ValueError("Non-full graph inside the measurement window")
        ring = self.ring.numpy()
        # Only gather the small headers and IDs. Write the much larger TopK
        # matrices directly from the pinned ring, even if it wrapped.
        slots = np.array([f[0] for f in frames]) % HISTORY
        counts = ring[slots, :, :24].view("<i8")
        delta = counts[1:, :, 4:8] - counts[1:, :, :4]
        expected = np.diff(counts[:, 0, 8:12], axis=0)
        if (
            not np.array_equal(delta.sum(axis=1), expected)
            or np.any(delta[:, :, 2:])
            or np.any(delta[:, :, 0] < 0)
            or np.any(delta[:, :, 1] != GROUP_BYTES * delta[:, :, 0])
        ):
            raise ValueError("Layer refill counts disagree with device counters or include non-decode transfers")
        rows = self.rows
        offset = HEADER + 2 * rows
        ids = ring[slots[1:], :, HEADER : HEADER + rows]
        pos = ring[slots[1:], :, HEADER + rows : offset]
        _check_requests(ids, pos)
        config = self.hook.config
        rank = int(worker.rank)
        root = Path(config["directory"])
        dest = root / f"d{config['dp']}t{rank}"
        dest.mkdir(mode=0o700, parents=True)
        with (dest / "topk.bin").open("wb") as stream:
            for slot in slots[1:]:
                np.ascontiguousarray(ring[slot, :, offset : offset + rows * WIDTH]).tofile(stream)
        ids[:, 0].tofile(dest / "ids.bin")
        pos[:, 0].tofile(dest / "positions.bin")
        np.save(dest / "groups.npy", delta[:, :, 0])
        cache = worker.model_runner.kv_cache_config
        meta = dict(
            job=root.name,
            dp=config["dp"],
            rank=rank,
            layers=self.names,
            batch=self.hook.batch,
            steps=len(steps) - 1,
            warmup=WARMUP,
            graph_steps=steps[1:],
            origin=str(dest),
            cold_start=self.start,
            cold_pages=config["cold_pages"],
            device_blocks=cache.num_blocks,
            host_blocks=getattr(cache, "hisparse_host_num_blocks", None),
            max_model_len=worker.model_config.max_model_len,
            topk_width=WIDTH,
            query_rows=rows,
            profiled=False,
            h2d_bytes=int(expected[:, 1].sum()),
            stable_begin=frames[1][2],
            stable_end=frames[-1][2],
            min_position=int(pos.min()),
            max_position=int(pos.max()),
            prompt_sha256=config.get("prompt_sha256"),
        )
        (dest / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta


def _check_requests(ids, pos):
    if np.any(ids < 0) or np.any(pos < PROMPT) or np.any(ids != ids[:, :1]) or np.any(pos != pos[:, :1]):
        raise ValueError("Dummy, padded, prefill or inconsistent layer rows in the decode window")
    if np.any(np.diff(ids[:, 0].reshape(-1, 3))) or np.any(np.diff(pos[:, 0].reshape(-1, 3)) != 1):
        raise ValueError("Expected three consecutive MTP2 verification positions per request")
    states = ids[:, 0, ::3]
    order = np.argsort(states, axis=1)
    stable = np.take_along_axis(states, order, axis=1)
    advance = np.diff(np.take_along_axis(pos[:, 0, ::3], order, axis=1), axis=0)
    if (
        np.any(stable != stable[:1])
        or np.unique(stable[0]).size != states.shape[1]
        or np.any((advance < 1) | (advance > 3))
    ):
        raise ValueError("Decode requests changed or advanced outside the MTP2 range")


class TraceWorker:
    """Worker extension for local, idle-only benchmark control."""

    def init_worker_extension(self):
        # vLLM calls this in each worker after device setup, before graph capture.
        from vllm_ascend.models.qwen4_exp import hisparse_offload

        hook = _GraphTrace(json.loads(Path("trace_config.json").read_bytes()))
        hisparse_offload.trace_hook = self._qsa_hook = hook
        self._qsa_recorder = None

    def start_trace(self, directory: str, dp: int, batch: int, cold_pages: int):
        config = self._qsa_hook.config
        if not Path(directory).is_absolute() or (directory, dp, batch, cold_pages) != (
            config["directory"],
            config["dp"],
            config["batch"],
            config["cold_pages"],
        ):
            raise ValueError("Trace settings must match the local trace_config.json")
        if self._qsa_recorder is not None:
            raise RuntimeError("Trace already started")
        recorder = _Recorder(self, self._qsa_hook)
        self._qsa_recorder = recorder
        recorder.manager.run_fullgraph = recorder
        return dict(dp=dp, rank=int(self.rank), batch=batch)

    def flush_trace(self, lo: float, hi: float):
        recorder = self._qsa_recorder
        if recorder is None:
            raise RuntimeError("Call start_trace first")
        recorder.manager.run_fullgraph = recorder.run
        self._qsa_recorder = None
        torch.npu.synchronize()
        return recorder.export(self, lo, hi)
