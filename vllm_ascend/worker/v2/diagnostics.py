# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in MRV2 diagnostics. Importing this module does not initialize a device."""

import faulthandler
import importlib.metadata
import inspect
import json
import os
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from functools import partial, wraps
from pathlib import Path


def validate_options(options):
    required = {"directory", "synchronize"}
    if not isinstance(options, dict) or not required <= set(options) or set(options) - required - {"gather_backend"}:
        raise ValueError("vq2a8_diagnostics requires directory and synchronize")
    if not isinstance(options["directory"], str) or not Path(options["directory"]).is_absolute():
        raise ValueError("Diagnostic directory must be an absolute path")
    if type(options["synchronize"]) is not bool:
        raise ValueError("Diagnostic synchronize must be a boolean")
    if options.get("gather_backend", "triton") not in ("triton", "torch"):
        raise ValueError("Diagnostic gather_backend must be triton or torch")
    return options


def check_block_ids(block_ids, capacity):
    if capacity <= 0:
        raise ValueError(f"Invalid physical KV capacity: {capacity}")
    for block_id in block_ids:
        if not 0 <= block_id < capacity:
            raise ValueError(f"Physical KV block {block_id} outside [0, {capacity})")


def check_append(tables, capacity, req_index, new_block_ids, overwrite):
    if not 0 <= req_index < tables.max_num_reqs:
        raise ValueError(f"Block-table request index out of range: {req_index}")
    if len(new_block_ids) != tables.num_kv_cache_groups:
        raise ValueError("Block-table group count mismatch")
    updates = []
    for group, ids in enumerate(new_block_ids):
        check_block_ids(ids, capacity)
        start = 0 if overwrite else int(tables.num_blocks.np[group, req_index])
        end = start + len(ids) * tables.blocks_per_kv_block[group]
        width = tables.block_tables[group].gpu.shape[1]
        if not 0 <= start <= end <= width:
            raise ValueError(f"Block-table overflow: request={req_index} group={group} [{start},{end}) width={width}")
        updates.append({"group": group, "start": start, "end": end, "capacity": width})
    return updates


def check_gather(indices, counts, widths, num_reqs_padded, max_num_reqs):
    if not len(indices) <= num_reqs_padded <= max_num_reqs:
        raise ValueError("Gather request/padding count exceeds block-table capacity")
    for req_index in indices:
        if not 0 <= req_index < max_num_reqs:
            raise ValueError(f"Gather request index out of range: {req_index}")
        for group, width in enumerate(widths):
            count = counts[group][req_index]
            if not 0 <= count <= width:
                raise ValueError(f"Gather block count out of range: request={req_index} group={group} count={count}")


def check_slots(indices, query_starts, positions, counts, kernel_sizes, enabled, capacity):
    if len(query_starts) < len(indices) + 1 or query_starts[0] != 0:
        raise ValueError("Invalid query start offsets")
    for batch_index, req_index in enumerate(indices):
        start, end = query_starts[batch_index : batch_index + 2]
        if not 0 <= start <= end <= min(capacity, len(positions)):
            raise ValueError("Slot mapping token range exceeds capacity")
        if start == end:
            continue  # Padded empty requests may have a -1 sentinel index.
        for group, kernel_size in enumerate(kernel_sizes):
            if not enabled[group]:
                continue  # Circular state groups do not use token-position slots.
            if not 0 <= req_index < len(counts[group]):
                raise ValueError(f"Slot request index out of range: {req_index}")
            for position in positions[start:end]:
                if position < 0 or position // kernel_size >= counts[group][req_index]:
                    raise ValueError(
                        f"Slot reads beyond assigned blocks: group={group} request={req_index} pos={position}"
                    )


def scheduler_record(output):
    """Keep request shapes, never prompt token contents or full block-ID lists."""
    cached = output.scheduled_cached_reqs
    states = {
        req_id: {
            "computed": int(cached.num_computed_tokens[i]),
            "output": int(cached.num_output_tokens[i]),
        }
        for i, req_id in enumerate(cached.req_ids)
    }
    requests = [
        {"id": req_id, "scheduled": int(count), **states.get(req_id, {"computed": None, "output": None})}
        for req_id, count in output.num_scheduled_tokens.items()
    ]
    mixed = (
        len(requests) == 2
        and any(r["scheduled"] == 1 and (r["output"] or 0) > 0 for r in requests)
        and any(r["scheduled"] == 8191 and (r["computed"] or 0) >= 8191 and r["output"] == 0 for r in requests)
    )
    ids = output.new_block_ids_to_zero or []
    return {
        "requests": requests,
        "total_tokens": output.total_num_scheduled_tokens,
        "mixed_1_8191": mixed,
        "zero_blocks": {"count": len(ids), "min": min(ids, default=None), "max": max(ids, default=None)},
    }


def tensor_record(tensor):
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "pointer": hex(tensor.data_ptr()),
    }


class WorkerDiagnostics:
    """Own files and instance-local hooks for one diagnostic worker's lifetime.

    Trace mode does no device reads or synchronization. Sync mode deliberately
    changes timing and reads metadata back; neither mode measures throughput.
    Hooks are inactive during startup warmup and graph capture.
    """

    def __init__(self, directory, rank, synchronize=False, sync=None, memory=None, gather_backend="triton"):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix = f"rank{rank}-pid{os.getpid()}"
        self.events = (self.directory / f"{self.prefix}.jsonl").open("a", buffering=1, encoding="utf-8")
        self.faults = (self.directory / f"{self.prefix}.faults.log").open("a", buffering=1, encoding="utf-8")
        self.synchronize = synchronize
        self.sync = sync
        self.memory = memory
        self.step = 0
        self.active = False
        self.saw_mixed = False
        self.gather_backend = gather_backend
        self.mixed_step = False

    def enable_faults(self):
        # Python 3.11 limits all-thread dumps to 100 threads and can omit the
        # faulting thread. Keep fatal dumps focused; SIGUSR2 still dumps all.
        faulthandler.enable(file=self.faults, all_threads=False)
        # A targeted kill -USR2 <worker-pid> can dump a hung worker without exit.
        if hasattr(signal, "SIGUSR2"):
            faulthandler.register(signal.SIGUSR2, file=self.faults, all_threads=True)

    def emit(self, phase, event, **details):
        self.events.write(
            json.dumps({"time_ns": time.time_ns(), "step": self.step, "phase": phase, "event": event, **details}) + "\n"
        )
        self.events.flush()

    def snapshot_runtime(self, label):
        versions = {}
        for name in ("vllm", "vllm-ascend", "torch", "torch-npu", "triton", "triton-ascend"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        roots = ("vllm", "vllm_ascend", "torch_npu", "triton")
        modules = {
            name: str(module.__file__)
            for name, module in tuple(sys.modules.items())
            if name.startswith(roots) and getattr(module, "__file__", None)
        }
        # Only known runtime settings; do not dump credentials from the environment.
        environment = {
            name: os.environ.get(name)
            for name in (
                "ASCEND_HOME_PATH",
                "ASCEND_OPP_PATH",
                "TRITON_CACHE_DIR",
                "PYTORCH_NPU_ALLOC_CONF",
                "ASCEND_RT_VISIBLE_DEVICES",
                "LD_LIBRARY_PATH",
            )
        }
        cann = {}
        root = Path(environment["ASCEND_HOME_PATH"] or "/usr/local/Ascend/ascend-toolkit/latest")
        for path in (root / "version.cfg", root / "aarch64-linux/ascend_toolkit_install.info"):
            if path.is_file():
                cann[str(path)] = path.read_text(errors="replace")
        record = {"versions": versions, "modules": modules, "environment": environment, "cann": cann}
        (self.directory / f"{self.prefix}.{label}.runtime.json").write_text(json.dumps(record, indent=2) + "\n")
        for source, suffix in (
            (Path("/proc/self/maps"), "maps"),
            (Path("/proc/sys/kernel/core_pattern"), "core_pattern"),
        ):
            if source.is_file():
                (self.directory / f"{self.prefix}.{label}.{suffix}").write_bytes(source.read_bytes())

    @contextmanager
    def phase(self, name, **details):
        self.emit(name, "begin", **details)
        try:
            if self.synchronize:
                self.emit(name, "sync_before")
                self.sync()
            yield
            if self.synchronize:
                self.emit(name, "sync_after")
                self.sync()
        except BaseException as error:
            self.emit(name, "error", error=f"{type(error).__name__}: {error}")
            traceback.print_exc(file=self.faults)
            self.faults.flush()
            raise
        else:
            self.emit(name, "end")

    @contextmanager
    def execution(self, output):
        self.step += 1
        self.active = True
        try:
            record = scheduler_record(output)
            self.mixed_step = record["mixed_1_8191"]
            with self.phase("execute_model", **record, memory=self.memory() if self.memory else {}):
                if record["mixed_1_8191"] and not self.saw_mixed:
                    self.saw_mixed = True
                    self.snapshot_runtime("first_mixed")
                yield
        finally:
            self.active = False
            self.mixed_step = False

    def wrap(self, owner, method, phase, validate=None):
        original = getattr(owner, method)
        signature = inspect.signature(original)

        @wraps(original)
        def traced(*args, **kwargs):
            if not self.active:
                return original(*args, **kwargs)
            with self.phase(phase):
                if validate is not None:
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    validate(bound.arguments)
                return original(*args, **kwargs)

        # Only this diagnostic instance is changed; upstream classes stay intact.
        setattr(owner, method, traced)

    def install(self, runner):
        tables = runner.block_tables
        capacity = runner.kv_cache_config.num_blocks
        if self.gather_backend == "torch":
            # Load tensor operators only inside the explicitly selected worker.
            from vllm_ascend.worker.v2.gather_reference import torch_gather_block_tables

            tables.gather_block_tables = partial(torch_gather_block_tables, tables)

        def append(arguments):
            updates = check_append(tables, capacity, **arguments)
            self.emit("append_block_ids", "bounds", request=arguments["req_index"], groups=updates)

        def zero(arguments):
            check_block_ids(arguments["block_ids"], capacity)

        def gather(arguments):
            num_reqs = arguments["idx_mapping"].shape[0]
            padded = arguments["num_reqs_padded"]
            if not num_reqs <= padded <= tables.max_num_reqs:
                raise ValueError("Gather request/padding count exceeds capacity")
            self.emit("gather_block_tables", "buffers", counts=tensor_record(tables.num_blocks.gpu))
            if self.synchronize:
                indices = arguments["idx_mapping"].cpu().tolist()
                counts = tables.num_blocks.gpu.cpu().tolist()
                widths = [table.gpu.shape[1] for table in tables.block_tables]
                check_gather(indices, counts, widths, padded, tables.max_num_reqs)
                for group in range(tables.num_kv_cache_groups):
                    for index in indices:
                        if counts[group][index] != int(tables.num_blocks.np[group, index]):
                            raise ValueError(f"Stale block count: group={group} request={index}")
                details = {}
                if self.mixed_step:
                    output = arguments.get("out")
                    output = tables.input_block_tables if output is None else output
                    output_ptrs = arguments.get("out_ptrs")
                    output_ptrs = tables.input_block_table_ptrs if output_ptrs is None else output_ptrs
                    details = {
                        "indices": indices,
                        "counts": [[row[index] for index in indices] for row in counts],
                        "source_ptrs": tables.block_table_ptrs.cpu().tolist(),
                        "destination_ptrs": output_ptrs.cpu().tolist(),
                        "strides": tables.block_table_strides.cpu().tolist(),
                        "expected_source_ptrs": [table.gpu.data_ptr() for table in tables.block_tables],
                        "expected_destination_ptrs": [table.data_ptr() for table in output],
                        "expected_strides": [table.gpu.stride(0) for table in tables.block_tables],
                    }
                self.emit("gather_block_tables", "validated", backend=self.gather_backend, **details)

        def slots(arguments):
            if not self.synchronize:
                return
            enabled = tables.slot_mapping_enabled
            if hasattr(enabled, "cpu"):
                enabled = enabled.cpu().tolist()
            if enabled is None:
                enabled = [True] * tables.num_kv_cache_groups
            check_slots(
                arguments["idx_mapping"].cpu().tolist(),
                arguments["query_start_loc"].cpu().tolist(),
                arguments["positions"].cpu().tolist(),
                tables.num_blocks.cpu.tolist(),
                tables.kernel_block_sizes,
                enabled,
                tables.max_num_batched_tokens,
            )

        for method in ("add_requests", "update_requests", "prepare_inputs", "prepare_attn"):
            self.wrap(runner, method, method)
        self.wrap(tables, "append_block_ids", "append_block_ids", append)
        self.wrap(tables, "apply_staged_writes", "apply_staged_writes")
        self.wrap(tables, "gather_block_tables", "gather_block_tables", gather)
        self.wrap(tables, "compute_slot_mappings", "compute_slot_mappings", slots)
        if runner.kv_block_zeroer is not None:
            self.wrap(runner.kv_block_zeroer, "zero_block_ids", "zero_block_ids", zero)
        self.wrap(runner.model, "forward", "model_forward")
        self.emit(
            "install",
            "ready",
            synchronize=self.synchronize,
            gather_backend=self.gather_backend,
            physical_blocks=capacity,
            block_tables=[tensor_record(table.gpu) for table in tables.block_tables],
            input_block_tables=[tensor_record(table) for table in tables.input_block_tables],
            kernel_block_sizes=tables.kernel_block_sizes,
            count_buffer_pool=[
                {"type": type(buffer).__name__, "real_uva": getattr(buffer, "_use_real_uva", None)}
                for buffer in tables.num_blocks.pool._uva_bufs
            ],
        )
