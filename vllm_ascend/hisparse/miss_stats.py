# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in eager MRV2 snapshots of native HiSparse swap counts.

The running model only copies existing tensors into preallocated buffers.
Masking, summation, reference counting and ratios belong to miss_stats_analysis.
No Resident classification, scheduler patch, benchmark controller or new kernel.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

import torch


@dataclass
class GroupInfo:
    name: str
    role: str
    topk_width: int
    reference_prefix: int
    tail_start: int
    tail_stop: int
    rows_capacity: int
    history_only: bool = False


class NativeSnapshots:
    """One independent resolver, with bounded storage and a CPU call cursor."""

    def __init__(self, info: GroupInfo, max_calls: int, device: torch.device):
        self.info = info
        self.max_calls = max_calls
        self.calls: list[dict[str, int]] = []
        self.dropped_calls = 0
        shape = (max_calls, info.rows_capacity)
        self.swaps = torch.empty(shape, dtype=torch.int32, device=device)
        self.slots = torch.empty_like(self.swaps)
        self.errors = torch.empty_like(self.swaps)
        self.valid_rows = torch.empty((max_calls, 1), dtype=torch.int32, device=device)
        self.tail = torch.empty((*shape, info.tail_stop - info.tail_start), dtype=torch.int32, device=device)

    @property
    def storage_bytes(self) -> int:
        return sum(
            x.numel() * x.element_size() for x in (self.swaps, self.slots, self.errors, self.valid_rows, self.tail)
        )

    def capture(self, step: int, workspace: Any, arguments: dict[str, Any]) -> None:
        """Only copy native outputs/views; never reduce or synchronize here."""
        rows, width = arguments["global_indices"].shape
        if len(self.calls) >= self.max_calls or rows > self.info.rows_capacity or width != self.info.topk_width:
            self.dropped_calls += 1
            return
        index = len(self.calls)
        self.swaps[index, :rows].copy_(arguments["swap_counts"][:rows])
        self.slots[index, :rows].copy_(arguments["request_ids"][:rows])
        # The paired Ascend resolver writes its diagnostic code in column zero
        # of the request-union leader row. Other rows are ignored offline.
        self.errors[index, :rows].copy_(workspace.errors[:rows, 0])
        self.valid_rows[index].copy_(arguments["num_valid_rows"].reshape(1))
        # A tiny raw boundary view permits OFFLINE validation/counting of the
        # full history prefix without copying the entire TopK tensor.
        self.tail[index, :rows].copy_(arguments["global_indices"][:, self.info.tail_start : self.info.tail_stop])
        self.calls.append({"step": step, "rows": rows})

    def export(self) -> list[dict[str, Any]]:
        count = len(self.calls)
        swaps, slots, errors, valid, tail = (
            x[:count].cpu().tolist() for x in (self.swaps, self.slots, self.errors, self.valid_rows, self.tail)
        )
        records = []
        for index, meta in enumerate(self.calls):
            rows = meta["rows"]
            records.append(
                {
                    "group": self.info.name,
                    "call": index,
                    "step": meta["step"],
                    "row_count": rows,
                    "num_valid_rows": valid[index][0],
                    "swap_counts": swaps[index][:rows],
                    "request_slots": slots[index][:rows],
                    "native_errors": errors[index][:rows],
                    "topk_tail": tail[index][:rows],
                }
            )
        return records


def _groups(runner: Any) -> list[tuple[GroupInfo, Any]]:
    """Discover resolver leaders, including independent DFly sharing readers."""
    from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps

    root = runner.vllm_config.model_config.hf_config
    prefix = root.get_text_config().index_topk
    spec = runner.vllm_config.speculative_config
    query_width = spec.num_speculative_tokens + 1 if spec is not None else 1
    groups = []
    seen = set()
    for name, layer in runner.compilation_config.static_forward_context.items():
        cache = getattr(layer, "hisparse_cache", None)
        if cache is None or not cache.runtime.is_group_leader:
            continue
        runtime = cache.runtime
        ops = runtime.cache_ops
        if id(runtime.index_group) in seen:
            continue
        if not isinstance(ops, HiSparseNPUOps) or ops.workspace is None:
            raise ValueError("Miss capture requires the paired native Ascend HiSparse resolver")
        seen.add(id(runtime.index_group))
        role = "draft" if layer.is_draft_layer else "main"
        base = root.dfly_target_index_topk if role == "draft" else prefix
        width = ops.workspace.max_topk
        # Private DFly KV bypasses the resolver. Keep just the last history
        # column and the padding sentinel. Old inline drafts include a suffix.
        history_only = role == "draft" and bool(getattr(getattr(layer, "impl", None), "dfly_query_width", 0))
        if history_only:
            base += getattr(root, "dfly_context_local_window", None) or 0
            stop = base + 1
        else:
            stop = min(width, base + query_width + 1) if role == "draft" else width
        if width < base or stop > width or (role == "main" and width != base) or stop <= base - 1:
            raise ValueError("Unexpected Hy4 TopK geometry for miss capture")
        groups.append((GroupInfo(name, role, width, base, base - 1, stop, ops.workspace.max_rows, history_only), ops))
    if not groups:
        raise ValueError("No initialized HiSparse resolver groups found")
    return groups


class MissCollection:
    """Worker-owned eager collection; all wrappers are local to this instance."""

    def __init__(self, runner: Any, rank: int, collection_id: str, directory: Path, max_calls: int):
        self.runner = runner
        self.rank = rank
        self.collection_id = collection_id
        self.directory = directory
        self.steps: list[dict[str, Any]] = []
        self.problems: list[str] = []
        self.current: dict[str, Any] | None = None
        self.pending: dict[str, Any] | None = None
        self.inside_execution = False
        self.restorations: list[tuple[Any, str, Any, Any]] = []
        self.bindings = _groups(runner)
        self.snapshots = {info.name: NativeSnapshots(info, max_calls, runner.device) for info, _ in self.bindings}
        self.max_calls = max_calls

    def _wrap(self, owner: Any, name: str, replacement: Any) -> None:
        original = getattr(owner, name)
        setattr(owner, name, replacement)
        self.restorations.append((owner, name, original, replacement))

    def install(self) -> None:
        """Observe the MRV2 target batch and its later draft on the same step."""
        runner = self.runner
        execute = runner.execute_model
        execute_signature = inspect.signature(execute)
        gather = runner.gather_batch_req_state
        sample = runner.sample_tokens

        @wraps(execute)
        def observed_execute(*args, **kwargs):
            bound = execute_signature.bind_partial(*args, **kwargs).arguments
            real = not bound.get("dummy_run", False) and not bound.get("is_profile", False)
            if not real:
                return execute(*args, **kwargs)
            if self.pending is not None:
                self.problems.append("A new execution began before the previous sample step completed")
            self.current = None
            self.inside_execution = True
            try:
                result = execute(*args, **kwargs)
                state = runner.execute_model_state
                self.pending = self.current if state is not None else None
                if self.current is not None:
                    self.current["draft_expected"] = bool(
                        state is not None and runner.speculator is not None and state.num_spec_tokens_to_schedule > 0
                    )
                    if state is None:
                        self.current["complete"] = True
                return result
            except BaseException:
                self.problems.append("Model execution failed during collection")
                raise
            finally:
                self.inside_execution = False
                self.current = None

        @wraps(gather)
        def observed_gather(*args, **kwargs):
            result = gather(*args, **kwargs)
            batch = result[0]
            if self.inside_execution and batch is not None:
                ids = list(batch.req_ids)
                scheduled = [int(x) for x in batch.num_scheduled_tokens]
                prefill = [bool(x) for x in batch.is_prefilling_np]
                step = {
                    "step": len(self.steps),
                    "request_ids": ids,
                    "scheduled_tokens": scheduled,
                    "is_prefill": prefill,
                    "draft_expected": False,
                    "complete": False,
                }
                self.steps.append(step)
                self.current = step
            return result

        @wraps(sample)
        def observed_sample(*args, **kwargs):
            step = self.pending
            self.current = step
            self.inside_execution = step is not None
            try:
                result = sample(*args, **kwargs)
                if step is not None:
                    step["complete"] = True
                return result
            except BaseException:
                self.problems.append("Sampling or drafting failed during collection")
                raise
            finally:
                self.inside_execution = False
                self.current = None
                self.pending = None

        self._wrap(runner, "execute_model", observed_execute)
        self._wrap(runner, "gather_batch_req_state", observed_gather)
        self._wrap(runner, "sample_tokens", observed_sample)
        for info, ops in self.bindings:
            original = ops._resolve
            snapshot = self.snapshots[info.name]

            @wraps(original)
            def observed_resolve(workspace, arguments, original=original, snapshot=snapshot):
                result = original(workspace, arguments)
                if self.inside_execution:
                    if self.current is None:
                        self.problems.append("Resolver call has no MRV2 batch metadata")
                    else:
                        snapshot.capture(self.current["step"], workspace, arguments)
                return result

            self._wrap(ops, "_resolve", observed_resolve)

    def finish(self) -> dict[str, Any]:
        """Detach first, synchronize once at end, then export raw snapshots."""
        if self.pending is not None:
            self.problems.append("Collection ended between execution and sampling")
        try:
            if [(x.name, id(ops)) for x, ops in _groups(self.runner)] != [
                (x.name, id(ops)) for x, ops in self.bindings
            ]:
                self.problems.append("HiSparse resolver bindings changed during collection")
        except Exception:
            self.problems.append("HiSparse resolver bindings could not be inspected at end")
        for owner, name, original, replacement in reversed(self.restorations):
            if getattr(owner, name) is replacement:
                setattr(owner, name, original)
            else:
                self.problems.append(f"Collection wrapper changed: {name}")
        self.restorations.clear()
        if self.runner.device.type != "cpu":
            torch.accelerator.synchronize(self.runner.device)
        raw_path = self.directory / f"{self.collection_id}.rank{self.rank}.jsonl"
        manifest_path = raw_path.with_suffix(".json")
        records = [record for snapshot in self.snapshots.values() for record in snapshot.export()]
        with raw_path.open("x") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")
        config = self.runner.vllm_config
        manifest = {
            "schema_version": 1,
            "collection_id": self.collection_id,
            "rank": self.rank,
            "tp_rank": self.rank,
            "tp_size": config.parallel_config.tensor_parallel_size,
            "dp_rank": 0,
            "load_format": config.load_config.load_format,
            "model": config.model_config.model,
            "capture_mode": "raw_native_copies_eager",
            "raw_file": raw_path.name,
            "groups": [vars(info) for info, _ in self.bindings],
            "steps": self.steps,
            "max_calls_per_group": self.max_calls,
            "dropped_calls": sum(s.dropped_calls for s in self.snapshots.values()),
            "problems": self.problems,
            "raw_records": len(records),
        }
        with manifest_path.open("x") as stream:
            json.dump(manifest, stream)
        return {
            "collection_id": self.collection_id,
            "rank": self.rank,
            "manifest": str(manifest_path),
            "raw_file": str(raw_path),
            "records": len(records),
            "dropped_calls": manifest["dropped_calls"],
            "problems": self.problems,
        }


class MissStatsExtension:
    """Use --worker-extension-cls; collection starts only via explicit RPC."""

    model_runner: Any
    rank: int

    def init_worker_extension(self) -> None:
        self._hisparse_miss_collection: MissCollection | None = None

    def hisparse_miss_begin(self, collection_id: str, output_dir: str, max_calls: int | str = 4096) -> dict[str, Any]:
        if self._hisparse_miss_collection is not None:
            raise ValueError("A miss collection is already active")
        if (
            not collection_id
            or len(collection_id) > 64
            or not all(c.isascii() and (c.isalnum() or c in "-_") for c in collection_id)
        ):
            raise ValueError("collection_id must contain 1..64 ASCII letters, digits, '-' or '_'")
        max_calls = int(max_calls)
        if not 1 <= max_calls <= 65536:
            raise ValueError("max_calls must be in 1..65536")
        # Attributes are supplied by NPUWorker through the extension mixin.
        runner = self.model_runner
        config = runner.vllm_config
        parallel = config.parallel_config
        if any(
            getattr(parallel, name) != 1
            for name in (
                "data_parallel_size",
                "pipeline_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        ):
            raise ValueError("This miss collector requires DP1/PP1/PCP1/DCP1")
        if not config.model_config.enforce_eager or parallel.use_ubatching:
            raise ValueError("Raw miss capture requires eager execution without microbatching")
        root = config.model_config.hf_config
        if root.model_type != "hy_v4_vl" or getattr(root, "dfly_context_local_window", None) not in (None, 0):
            raise ValueError("This raw collector targets formal Hy4 with no DFly local window")
        if config.attention_config.hisparse_config is None:
            raise ValueError("Enable HiSparse before beginning miss collection")
        directory = Path(output_dir)
        if not directory.is_absolute():
            raise ValueError("output_dir must be absolute")
        directory.mkdir(parents=True, exist_ok=True)
        rank = self.rank
        if not 0 <= rank < parallel.tensor_parallel_size:
            raise ValueError("Unexpected TP worker rank")
        if any((directory / f"{collection_id}.rank{rank}{suffix}").exists() for suffix in (".json", ".jsonl")):
            raise ValueError("Collection output already exists; use a new collection_id")
        collection = MissCollection(runner, rank, collection_id, directory, max_calls)
        try:
            collection.install()
        except BaseException:
            for owner, name, original, replacement in reversed(collection.restorations):
                if getattr(owner, name) is replacement:
                    setattr(owner, name, original)
            raise
        self._hisparse_miss_collection = collection
        return {
            "collection_id": collection_id,
            "rank": rank,
            "groups": [vars(x) for x, _ in collection.bindings],
            "storage_bytes": sum(s.storage_bytes for s in collection.snapshots.values()),
            "max_calls_per_group": max_calls,
            "capture_mode": "raw_native_copies_eager",
        }

    def hisparse_miss_end(self, collection_id: str) -> dict[str, Any]:
        collection = self._hisparse_miss_collection
        if collection is None or collection.collection_id != collection_id:
            raise ValueError("No active collection with that ID")
        try:
            return collection.finish()
        finally:
            self._hisparse_miss_collection = None
