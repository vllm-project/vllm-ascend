# SPDX-License-Identifier: Apache-2.0
"""SSD embedding cache used by both chunked prefill and decode."""

from __future__ import annotations

import logging
import os
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass

import torch
import torch.distributed as dist

from vllm_ascend.models.deepseek_v41.engram.npu import gather_dequantize_host_uva
from vllm_ascend.ops.triton.engram_pack import pack_rows

from .engine import SSDFillEngine
from .planes import SSDPlanes
from .shared_directory import SharedDirectory

logger = logging.getLogger(__name__)
PARALLEL_PLAN_ROWS = 2048
MAX_WORKSPACE_BYTES = 500_000_000


@dataclass
class PreparedEngram:
    step_id: int
    layer_outputs: dict[int, torch.Tensor]


class _Bank:
    def __init__(self, tokens, columns, window, device):
        self.rows = torch.empty(2 * tokens * columns, dtype=torch.int32, device=device)
        self.host_rows = torch.empty(self.rows.numel(), dtype=torch.int32, device="cpu", pin_memory=True)
        self.slots = torch.empty((2, window), dtype=torch.int32, device=device)
        self.host_slots = torch.empty((2, window), dtype=torch.int32, device="cpu", pin_memory=True)
        self.slot_arrays = self.host_slots.numpy()
        self.outputs = None
        self.mask = None
        self.tokens = tokens
        self.reader_done = None


@dataclass
class _Lookup:
    bank: int
    ready: tuple[Future, Future]
    inputs_ready: torch.npu.Event | None
    producer: Future


@dataclass
class _Prefetch:
    key: tuple
    lookup: _Lookup
    inputs: dict


class UnifiedEngramSSDRuntime:
    """One shared directory and physical reader per node-local TP position."""

    def __init__(
        self,
        cfg,
        manifest,
        *,
        device,
        num_layers,
        total_hash_cols,
        col_start,
        col_count,
        max_tokens,
        tp_size=1,
        prefill_max_tokens=None,
        local_rank=0,
        local_world_size=1,
        group=None,
        epoch_fn=None,
    ):
        specs = manifest.specs
        if num_layers != 2 or len(specs) != 2 or col_count <= 0 or max_tokens <= 0:
            raise ValueError("Engram SSD requires two layers and positive token/head capacity")
        if not 0 <= col_start <= total_hash_cols - col_count:
            raise ValueError("invalid local Engram head slice")
        self.device = device
        self.cfg = cfg
        self.max_tokens = max_tokens
        self.col_start = col_start
        self.col_count = col_count
        self.total_hash_cols = total_hash_cols
        self.layer_ids = tuple(s.layer_id for s in specs)
        self.bases = tuple(s.packed_global_base for s in specs)
        self.sizes = tuple(s.logical_rows for s in specs)
        self.layerwise_overlap = self.layerwise_active = tp_size == 1
        self.prefill_lookahead = self.layerwise_active and bool(cfg.prefill_lookahead)
        next_tokens = (
            (max_tokens if prefill_max_tokens is None else prefill_max_tokens) if self.prefill_lookahead else 0
        )
        if not 0 <= next_tokens <= max_tokens or (self.prefill_lookahead and not next_tokens):
            raise ValueError("invalid Engram prefill bank capacity")
        self._epoch_fn = epoch_fn
        self._wants_prefetch = False
        self._empty_spec = None
        participants = 1 if group is None else group.world_size
        if local_world_size != participants * tp_size:
            raise ValueError("Engram SSD requires a node-local DP x PCP group per TP position")
        if participants == 1:
            group = None  # No discovery collectives are needed for a single participant.
        layout = cfg.shared_layout(
            manifest.row_bytes,
            participants=participants,
            rank_query_rows=max_tokens * col_count,
            prefetch_query_rows=next_tokens * col_count,
        )
        self.window = layout.window_rows
        # Include the runner's persistent full-width outputs. TP>1 also needs a
        # local shard buffer before the caller's ordered all-gather.
        output_rows = max_tokens * total_hash_cols + next_tokens * col_count
        if tp_size > 1:
            output_rows += max_tokens * col_count
        self.workspace_bytes = (
            output_rows * 2 * 256 * 2
            + (max_tokens + next_tokens) * (2 * col_count * 4 + 1)
            + (1 + bool(next_tokens)) * 2 * self.window * 4
        )
        if self.workspace_bytes > MAX_WORKSPACE_BYTES:
            raise ValueError(
                f"Engram SSD buffers need {self.workspace_bytes} bytes/rank; "
                "reduce max-num-batched-tokens or graph capture size"
            )
        self._closed = False
        self._poisoned = False
        self._generation = 0
        self._active = None
        self._pending = None
        self._staging = None
        self._prefetch_bank = None
        self._stream = torch.npu.Stream(device=device)
        self._banks = [_Bank(n, col_count, self.window, device) for n in (max_tokens, next_tokens) if n]
        with ExitStack() as rollback:
            self.engine = self.planes = None
            self.directory = SharedDirectory(layout, manifest.intervals(), group=group)
            rollback.callback(self._close_cache)
            self.capacity = self.directory.capacity
            dtype = torch.int8 if specs[0].codes_dtype == "I8" else torch.float8_e4m3fn
            self.planes = SSDPlanes(self.capacity, device, group=group, codes_dtype=dtype)
            owner = self.directory.rank == 0
            cpus = []
            reader_error = None
            if owner:
                try:
                    self.engine = SSDFillEngine(
                        cfg.table_paths,
                        layer_rows=list(self.sizes),
                        layer_bases=list(self.bases),
                        threads_per_disk=cfg.threads_per_disk,
                        qd=cfg.queue_depth,
                        io_nr=cfg.io_setup_events,
                        row_bytes=manifest.row_bytes,
                    )
                    cpus = cfg.io_cpus_for_rank(local_rank % tp_size, tp_size)
                    if cpus:
                        self.engine.bind_workers(cpus)
                    self.directory.start_reader(self.engine, *self.planes.numpy_views())
                except Exception as exc:
                    if group is None:
                        raise
                    reader_error = f"{type(exc).__name__}: {exc}"
            if group is not None:
                status = [reader_error]
                dist.broadcast_object_list(status, src=dist.get_global_rank(group.cpu_group, 0), group=group.cpu_group)
                if status[0] is not None:
                    raise RuntimeError(f"Cannot start shared Engram SSD reader: {status[0]}")
            self._producer = ThreadPoolExecutor(
                1, thread_name_prefix="engram-ssd", initializer=torch.npu.set_device, initargs=(device,)
            )
            rollback.callback(self._producer.shutdown)
            self._producer.submit(torch.npu.current_device).result()
            self._planner = ThreadPoolExecutor(1, thread_name_prefix="engram-l14")
            rollback.pop_all()
        if owner:
            logger.info(
                "Engram SSD TP group=%s participants=%s regular_slots=%s resident_bytes=%s "
                "resident_budget_pct=%.2f peak_bytes=%s budget_bytes=%s scratch_bytes=%s plane_padding_bytes=%s "
                "directory_bytes=%s directory_page_table_upper_bound_bytes=%s "
                "pinned_bytes=%s planner_bytes=%s merged_bytes=%s io_bytes=%s",
                local_rank % tp_size,
                layout.participants,
                layout.regular_slots,
                layout.resident_bytes,
                100 * layout.resident_bytes / cfg.total_host_budget_bytes,
                layout.peak_bytes,
                cfg.total_host_budget_bytes,
                layout.scratch_bytes,
                layout.plane_padding_bytes,
                layout.directory_bytes,
                layout.directory_page_table_bytes,
                layout.pinned_bytes,
                layout.planner_bytes,
                layout.merged_bytes,
                layout.io_bytes,
            )
        logger.info(
            "Engram SSD shared_wait_all rank=%s/%s slots=%s window_rows=%s output/staging_bytes=%s "
            "io_workers_per_disk=%s io_cpus=%s lookahead=%s force_full_read=%s",
            local_rank,
            local_world_size,
            self.capacity,
            self.window,
            self.workspace_bytes,
            cfg.threads_per_disk,
            cpus,
            self.prefill_lookahead,
            cfg.force_full_read,
        )

    def bind_outputs(self, buffers, mask):
        if self.layerwise_active:
            bank = self._banks[0]
            bank.outputs = {layer: buffers[layer].view(-1, self.col_count, 256) for layer in self.layer_ids}
            bank.mask = mask

    def _outputs(self, bank):
        if bank.outputs is None:
            bank.outputs = {
                layer_id: torch.empty((bank.tokens, self.col_count, 256), dtype=torch.bfloat16, device=self.device)
                for layer_id in self.layer_ids
            }
            bank.mask = torch.empty(bank.tokens, dtype=torch.bool, device=self.device)
        return bank.outputs

    def _queue(self, bank_id, hashes, mask, outputs, external=None, *, speculative=False):
        if self._closed or self._poisoned:
            raise RuntimeError("Engram SSD runtime unavailable")
        n = hashes.size(0)
        bank = self._banks[bank_id]
        if (
            hashes.shape[1:] != (2, self.total_hash_cols)
            or hashes.dtype != torch.int32
            or n > bank.tokens
            or (mask is not None and (mask.numel() != n or not mask.is_contiguous()))
        ):
            raise ValueError("invalid Engram hash, mask or local batch size")
        count = n * self.col_count
        # Pack while the runner still owns the input and on its producing stream.
        pack_rows(hashes, mask, bank.rows, self.col_start, self.col_count, self.bases, self.sizes)
        bank.host_rows[: 2 * count].copy_(bank.rows[: 2 * count], non_blocking=True)
        inputs_ready = torch.npu.Event()
        inputs_ready.record()
        ready = (Future(), Future())
        producer = self._producer.submit(
            self._produce,
            bank_id,
            count,
            outputs,
            inputs_ready,
            ready,
            external,
            speculative,
            self._wants_prefetch and not speculative,
        )
        return _Lookup(bank_id, ready, inputs_ready, producer)

    def _queue_empty(self, bank_id, *, speculative=False):
        # No hash, D2H, or output buffers for an idle/cached local lookup.
        ready = (Future(), Future())
        producer = self._producer.submit(
            self._produce, bank_id, 0, None, None, ready, None, speculative, self._wants_prefetch and not speculative
        )
        return _Lookup(bank_id, ready, None, producer)

    def prepare(
        self, hashes, token_mask, *, step_id=-1, output_buffers=None, graph_ready_events=None, skip_layerwise=False
    ):
        if self._active is not None:
            raise RuntimeError("previous Engram lookup has not been retired")
        if self._epoch_fn is not None and not self._epoch_fn():
            raise RuntimeError("real Engram SSD demand before worker activation")
        bank = self._banks[0]
        if bank.reader_done is not None:
            torch.npu.current_stream().wait_event(bank.reader_done)
        n = hashes.size(0)
        buffers = self._outputs(bank) if output_buffers is None else output_buffers
        outputs = {layer_id: buffers[layer_id][:n].view(n, self.col_count, 256) for layer_id in self.layer_ids}
        self._active = self._queue(0, hashes, token_mask, outputs, graph_ready_events)
        if not self.layerwise_active or skip_layerwise:
            self._active.producer.result()
        return PreparedEngram(step_id, outputs)

    def _reserve(self, bank_id, layer, keys, w, generation, speculative):
        offset = w * self.window
        part = keys[offset : offset + self.window]
        return self.directory.reserve(
            bank_id,
            layer,
            generation,
            part,
            self._banks[bank_id].slot_arrays[layer, : len(part)],
            window=w,
            channel=int(speculative),
            force_full_reads=self.cfg.force_full_read,
        )

    def _produce(self, bank_id, count, outputs, inputs_ready, ready, external, speculative, wants_prefetch):
        """Reserve local slots and submit each UVA gather as its misses complete."""
        bank = self._banks[bank_id]
        live = {}
        published = set()
        planned = None
        events = [None, None]
        local_windows = max(1, (count + self.window - 1) // self.window)
        windows = local_windows
        group_prefetch = False
        self._generation += 1
        generation = self._generation
        try:
            if inputs_ready is not None:
                inputs_ready.synchronize()
            rows = bank.host_rows[: 2 * count].numpy().reshape(2, count)
            with torch.inference_mode(), torch.npu.stream(self._stream):
                for li, layer in enumerate(self.layer_ids):
                    out = outputs[layer].view(-1, 256) if count else None
                    w = 0
                    while w < windows:
                        offset = w * self.window
                        if li == 1 and w == 0 and planned is not None:
                            lease = planned.result()
                            planned = None
                        else:
                            lease = self._reserve(bank_id, li, rows[li], w, generation, speculative)
                        live[li] = lease
                        if li == 0 and w == 0 and count >= PARALLEL_PLAN_ROWS:
                            planned = self._planner.submit(
                                self._reserve, bank_id, 1, rows[1], 0, generation, speculative
                            )
                        max_count, has_next = self.directory.publish(
                            lease, total_count=count, wants_prefetch=wants_prefetch
                        )
                        if li == 0 and w == 0:
                            # A short/idle rank joins every remaining window with an empty slice.
                            windows = max(1, (max_count + self.window - 1) // self.window)
                            group_prefetch = has_next
                        published.add(li)
                        length = max(0, min(self.window, count - offset))
                        if length:
                            slots = bank.slots[li, :length]
                            slots.copy_(bank.host_slots[li, :length], non_blocking=True)
                            gather_dequantize_host_uva(
                                self.planes.codes,
                                self.planes.scales,
                                slots,
                                output=out[offset : offset + length],
                                vocab_start=0,
                                vocab_end=self.capacity,
                            )
                        if length or w == 0:
                            event = torch.npu.Event()
                            event.record(self._stream)
                            events[li] = event
                        if w + 1 == local_windows:
                            if external is not None:
                                external[layer].record(self._stream)
                            ready[li].set_result(event)
                        if w + 1 < windows:
                            # The same pinned staging and spill slots serve the next window.
                            if length:
                                event.synchronize()
                            self.directory.retire(lease)
                            del live[li]
                            published.remove(li)
                        w += 1
            for li, event in enumerate(events):
                event.synchronize()
                self.directory.retire(live.pop(li))
                published.remove(li)
            return group_prefetch
        except BaseException as error:
            self.directory.fail()
            # A replay may already be inside its device wait. Release each unpublished
            # layer with a defined output, then propagate the original failure at retirement.
            try:
                with torch.inference_mode(), torch.npu.stream(self._stream):
                    for li, layer_id in enumerate(self.layer_ids):
                        if not ready[li].done():
                            if external is not None:
                                outputs[layer_id].zero_()
                                external[layer_id].record(self._stream)
                            ready[li].set_exception(error)
                self._stream.synchronize()
            except BaseException:
                self._poisoned = True
                if external is not None:
                    logger.exception("Cannot release a captured Engram device wait")
                    os._exit(87)
                raise
            finally:
                for future in ready:
                    if not future.done():
                        future.set_exception(error)
            if planned is not None and not planned.cancel():
                with suppress(Exception):
                    live[1] = planned.result()
            for li, lease in live.items():
                if li in published:
                    self.directory.retire(lease)
                else:
                    self.directory.abort(lease)
            raise

    def consume_layer(self, layer):
        if self._active is not None:
            event = self._active.ready[self.layer_ids.index(layer)].result()
            torch.npu.current_stream().wait_event(event)

    def prepare_idle(self):
        # Warmup/capture are not synchronized across DP engines. Only serving
        # demand participates, after the parents have activated every worker.
        if self._epoch_fn is None or self._epoch_fn():
            if self._active is not None:
                raise RuntimeError("previous Engram lookup has not been retired")
            self._active = self._queue_empty(0)

    def defer_prefill(self, stage_inputs):
        if self._active is None or self._pending is not None or self._staging is not None:
            raise RuntimeError("incorrect Engram prefill lifecycle")
        self._prefetch_bank = 1 - self._active.bank
        self._staging = self._producer.submit(stage_inputs)

    def queue_prefill(self, key, hashes, mask, padded_tokens, gather_stream):
        bank_id = self._prefetch_bank
        bank = self._banks[bank_id]
        n = hashes.size(0)
        if not n <= padded_tokens <= bank.tokens or self._pending is not None:
            raise ValueError("invalid prefetched Engram batch")
        out = self._outputs(bank)
        if bank.reader_done is not None:
            torch.npu.current_stream().wait_event(bank.reader_done)
        m = bank.mask[:padded_tokens]
        m[:n].copy_(mask)
        m[n:].zero_()
        for tensor in out.values():
            tensor[n:padded_tokens].zero_()
        staged_inputs = dict(
            engram_lookups={layer_id: out[layer_id][:padded_tokens].flatten(1) for layer_id in self.layer_ids},
            engram_mask=m,
        )
        lookup = self._queue(
            bank_id,
            hashes,
            mask,
            {layer_id: out[layer_id][:n] for layer_id in self.layer_ids},
            speculative=True,
        )
        staged_inputs["engram_mask_ready_event"] = lookup.inputs_ready
        self._pending = _Prefetch(key, lookup, staged_inputs)

    def queue_failed_prefill(self, key):
        # Speculative input staging was drained by its caller. Recompute from
        # authoritative demand inputs when the scheduler actually selects it.
        self._pending = None

    def _wait_staging(self):
        if self._staging is not None:
            try:
                self._staging.result()
            except BaseException:
                self.directory.fail()
                raise
            finally:
                self._staging = None

    def take_prefill(self, key, *, wants_prefetch=False):
        self._wants_prefetch = wants_prefetch
        self._wait_staging()
        if self._empty_spec is not None:
            prior, self._empty_spec = self._empty_spec, None
            prior.result()
        pending, self._pending = self._pending, None
        if pending is None:
            return None
        if key is None or pending.key != key:
            pending.lookup.producer.result()
            return None
        if self._active is not None:
            raise RuntimeError("previous Engram lookup has not been retired")
        # Join the demand round even when this rank can use its staged output.
        # A peer can miss its prediction and need a read in the same wave.
        joined = self._queue_empty(pending.lookup.bank)
        self._active = _Lookup(pending.lookup.bank, pending.lookup.ready, pending.lookup.inputs_ready, joined.producer)
        stream = torch.npu.current_stream()
        for tensor in pending.inputs["engram_lookups"].values():
            tensor.record_stream(stream)
        pending.inputs["engram_mask"].record_stream(stream)
        return pending.inputs

    def finish_execution(self, *, failed=False):
        active, self._active = self._active, None
        group_prefetch = False
        if failed:
            self.directory.fail()
        try:
            if active is not None:
                try:
                    event = torch.npu.Event()
                    event.record(torch.npu.current_stream())
                    self._banks[active.bank].reader_done = event
                except BaseException:
                    try:
                        torch.npu.current_stream().synchronize()
                    except BaseException:
                        self._poisoned = True
                        raise
                    raise
                finally:
                    group_prefetch = active.producer.result()
        except BaseException:
            failed = True
            self.directory.fail()
            raise
        finally:
            self._wait_staging()
            if group_prefetch and self._pending is None and not failed:
                # Includes decode/idle peers and failed speculative input staging.
                # Enqueue before the next demand on this rank's single producer.
                self._empty_spec = self._queue_empty(1 - active.bank, speculative=True).producer
            if self._pending is not None:
                # The next step may rewrite the input token-history. The SSD
                # read and gather may still overlap that step.
                torch.npu.current_stream().wait_event(self._pending.lookup.inputs_ready)
                if failed or active is None:
                    self.take_prefill(None)

    def _close_cache(self):
        # The directory's reader can still write after a publisher times out.
        # A failed drain must keep its engine and registered mappings intact.
        self.directory.close()
        if self.engine is not None:
            self.engine.close()
        if self.planes is not None:
            self.planes.close()

    def close(self):
        if self._closed:
            return
        try:
            self.finish_execution()
            self.take_prefill(None)
        finally:
            self._producer.shutdown(wait=True)
            self._planner.shutdown(wait=True)
            if self._poisoned:
                raise RuntimeError("Engram device reads could not be drained; retaining registered planes")
            self._close_cache()
            self._closed = True
