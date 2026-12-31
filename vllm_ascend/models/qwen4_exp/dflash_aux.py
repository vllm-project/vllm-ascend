# SPDX-License-Identifier: Apache-2.0
"""Explicit, request-scoped Qwen4 DFlash tail capture and coverage contracts.

This module does not own a transport, request registry, or cache lifetime. The
caller supplies the existing aux-object writer/reader and their completion
barrier. A valid descriptor alone never means that an object has been written.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class DFlashAuxSchema:
    source: str
    layer_ids: tuple[int, ...]
    hidden_size: int
    window: int = 2048

    def __post_init__(self):
        if self.source not in ("hc_mean", "hc_mix"):
            raise ValueError("DFlash aux source must be explicitly hc_mean or hc_mix")
        if not isinstance(self.layer_ids, tuple) or not self.layer_ids:
            raise ValueError("DFlash aux layer_ids must be a nonempty tuple of resolved capture indices")
        if any(type(i) is not int or i <= 0 for i in self.layer_ids):
            raise ValueError("DFlash capture indices must be positive integers")
        if tuple(sorted(set(self.layer_ids))) != self.layer_ids:
            raise ValueError("DFlash capture indices must be unique and increasing")
        if type(self.hidden_size) is not int or self.hidden_size <= 0:
            raise ValueError("DFlash aux hidden_size must be positive")
        if type(self.window) is not int or not 0 < self.window <= 2048:
            raise ValueError("DFlash aux window must be in [1, 2048]")

    def owns(self, index: int, start_layer: int, end_layer: int) -> bool:
        # Mean index a is after layer a-1; mix index a is inside layer a.
        layer = index - 1 if self.source == "hc_mean" else index
        return start_layer <= layer < end_layer

    def metadata(self) -> str:
        return json.dumps([1, self.source, self.layer_ids, self.hidden_size, self.window], separators=(",", ":"))


@dataclass(frozen=True)
class DFlashAuxSpan:
    """Request incarnation plus half-open absolute positions, never cache slots."""

    request_id: str
    generation: int
    endpoint: int
    start: int
    end: int
    schema: DFlashAuxSchema

    def __post_init__(self):
        if not self.request_id or type(self.generation) is not int or self.generation < 0:
            raise ValueError("DFlash aux requires a request identity and nonnegative generation")
        if any(type(i) is not int for i in (self.endpoint, self.start, self.end)):
            raise ValueError("DFlash aux positions must be integers")
        if not max(0, self.endpoint - self.schema.window) <= self.start < self.end <= self.endpoint:
            raise ValueError("DFlash aux span is outside the required tail")

    def metadata(self) -> dict[str, str]:
        return {
            "qwen4_dflash_aux_schema": self.schema.metadata(),
            "qwen4_dflash_aux_identity": json.dumps(
                [self.request_id, self.generation, self.endpoint, self.start, self.end], separators=(",", ":")
            ),
        }

    def validate_metadata(self, metadata):
        if any(metadata.get(k) != v for k, v in self.metadata().items()):
            raise ValueError("DFlash aux schema/request incarnation/position mismatch")


def require_complete_tail(spans, request_id, generation, endpoint, schema):
    """Validate descriptors after successful reads; retries may repeat a span."""
    cursor = max(0, endpoint - schema.window)
    for span in sorted(set(spans), key=lambda value: (value.start, value.end)):
        if (span.request_id, span.generation, span.endpoint, span.schema) != (request_id, generation, endpoint, schema):
            raise ValueError("DFlash aux spans belong to another request incarnation/schema")
        if span.start > cursor:
            raise ValueError("DFlash aux tail has a coverage gap")
        cursor = max(cursor, span.end)
    if cursor != endpoint:
        raise ValueError("DFlash aux tail is incomplete")


def bound_prefix_for_aux_recompute(request, endpoint: int, schema: DFlashAuxSchema, checkpoint: int):
    """Retain APC but recompute the tail from an existing legal checkpoint.

    Call before prefix lookup/truncation on P when no durable aux coverage is
    available. Upstream Request also disables external KV reads for a bounded
    request, which prevents an external hit from silently skipping these rows.
    """
    if type(checkpoint) is not int or checkpoint <= 0 or type(endpoint) is not int or endpoint < 0:
        raise ValueError("DFlash aux recompute requires a nonnegative endpoint and positive checkpoint")
    limit = max(0, endpoint - schema.window) // checkpoint * checkpoint
    previous = request.prefix_cache_hit_limit
    request.prefix_cache_hit_limit = limit if previous is None else min(previous, limit)
    return request.prefix_cache_hit_limit


class DFlashAuxCapture:
    """One eager PP-stage capture, independent of the model's MTP aux outputs.

    Install around exactly one forward, with packed batch row slices already
    clipped to the requested absolute tail span. Hooks clone their snapshots;
    downstream mutations and allocator/slot reuse cannot alter captured rows.
    No hooks or extra HC combine run outside this explicit context.
    """

    def __init__(self, model, schema: DFlashAuxSchema, row_slices):
        self.model = model
        self.schema = schema
        self.row_slices = tuple(row_slices)
        self.taps = {}
        self._handles = []
        if getattr(model, "use_hc_sequence_parallel", False):
            raise ValueError("DFlash independent aux capture currently requires unsharded token rows")
        if model.config.hidden_size != schema.hidden_size:
            raise ValueError("DFlash aux hidden size does not match target")
        if schema.layer_ids[-1] >= model.config.num_hidden_layers:
            raise ValueError("DFlash independent capture currently supports interior decoder taps only")

    def _save(self, index, rows):
        import torch

        if index in self.taps:
            raise ValueError("DFlash aux tap executed twice in one capture")
        if rows.ndim != 2 or rows.shape[1] != self.schema.hidden_size:
            raise ValueError("DFlash aux tap shape mismatch")
        for part in self.row_slices:
            if part.step not in (None, 1) or part.start is None or part.stop is None:
                raise ValueError("DFlash aux capture requires explicit contiguous row slices")
            if not 0 <= part.start <= part.stop <= rows.shape[0]:
                raise ValueError("DFlash aux row slice is outside packed batch")
        self.taps[index] = torch.cat([rows[part] for part in self.row_slices]).clone()

    def __enter__(self):
        from functools import partial

        if self._handles or self.taps or not self.row_slices:
            raise ValueError("DFlash aux capture must be fresh and have row slices")
        try:
            for index in self.schema.layer_ids:
                if not self.schema.owns(index, self.model.start_layer, self.model.end_layer):
                    continue
                layer_index = index - 1 if self.schema.source == "hc_mean" else index
                layer = self.model.layers[layer_index]
                if self.schema.source == "hc_mean":
                    handle = layer.register_forward_hook(partial(self._mean_hook, index))
                else:
                    attention = getattr(layer, "linear_attn", None)
                    if attention is None:
                        attention = layer.self_attn
                    handle = attention.register_forward_pre_hook(partial(self._mix_hook, index), with_kwargs=True)
                self._handles.append(handle)
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def _mean_hook(self, index, layer, args, output):
        hidden, block_output, injection = output[:3]
        if block_output is not None and injection is not None:
            hidden = layer.mlp_hyper_connection.combine(hidden, block_output, injection)
        hidden = hidden.unflatten(-1, (self.model.config.hc_count, self.schema.hidden_size)).mean(dim=1)
        self._save(index, hidden)

    def _mix_hook(self, index, attention, args, kwargs):
        rows = kwargs.get("hidden_states")
        if rows is None:
            if not args:
                raise ValueError("DFlash attention tap has no hidden_states")
            rows = args[0]
        self._save(index, rows)

    def __exit__(self, *exc):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def require_local_taps(self):
        expected = {
            index
            for index in self.schema.layer_ids
            if self.schema.owns(index, self.model.start_layer, self.model.end_layer)
        }
        if self.taps.keys() != expected:
            raise ValueError("DFlash PP-stage aux capture is incomplete")
        return dict(self.taps)


def aux_relay_key(index):
    return f"qwen4_dflash_aux_tap_{index}"


def configure_aux_relay(model, schema):
    """Declare receive buffers before the upstream runner allocates them."""
    import torch
    from vllm.sequence import IntermediateTensors

    if schema.hidden_size != model.config.hidden_size or schema.layer_ids[-1] >= model.config.num_hidden_layers:
        raise ValueError("DFlash auxiliary schema does not match interior target decoder taps")
    original = model.make_empty_intermediate_tensors

    def allocate(batch_size, dtype, device):
        tensors = original(batch_size, dtype, device)
        values = dict(tensors.tensors)
        for index in schema.layer_ids:
            physical_layer = index - 1 if schema.source == "hc_mean" else index
            if physical_layer < model.start_layer:
                values[aux_relay_key(index)] = torch.zeros((batch_size, schema.hidden_size), dtype=dtype, device=device)
        return IntermediateTensors(values)

    model.make_empty_intermediate_tensors = allocate


def finish_aux_relay(model, schema, local_taps, intermediate, output, num_rows, *, dtype, device):
    """Relay only compact captured rows; native PP buffers preserve their prefix.

    Every PP rank uses the same per-step row plan. Empty steps send one zero
    sentinel row to avoid a zero-byte collective; that row is never imported.
    """
    import torch
    from vllm.sequence import IntermediateTensors

    taps = dict(local_taps)
    for index in schema.layer_ids:
        physical_layer = index - 1 if schema.source == "hc_mean" else index
        if physical_layer < model.start_layer and num_rows:
            key = aux_relay_key(index)
            if intermediate is None or key not in intermediate.tensors:
                raise ValueError("DFlash aux upstream PP tap is missing")
            rows = intermediate[key]
            if rows.shape[0] < num_rows or rows.shape[1:] != (schema.hidden_size,):
                raise ValueError("DFlash aux upstream PP tap coverage is incomplete")
            taps[index] = rows[:num_rows].clone()
    if model.end_layer == model.config.num_hidden_layers:
        if num_rows and taps.keys() != set(schema.layer_ids):
            raise ValueError("DFlash final PP stage lacks target taps")
        return output, taps
    if not isinstance(output, IntermediateTensors):
        raise ValueError("DFlash aux PP relay requires intermediate model output")
    values = dict(output.tensors)
    for index in schema.layer_ids:
        physical_layer = index - 1 if schema.source == "hc_mean" else index
        if physical_layer < model.end_layer:
            if num_rows:
                if index not in taps:
                    raise ValueError("DFlash aux local PP tap is missing")
                values[aux_relay_key(index)] = taps[index]
            else:
                values[aux_relay_key(index)] = torch.zeros((1, schema.hidden_size), dtype=dtype, device=device)
    return IntermediateTensors(values), taps


def snapshot_aux_object(span: DFlashAuxSpan, taps):
    """Use native aux-object BF16 serialization; writer owns store chunking."""
    import torch
    from vllm.distributed.aux_output_connector.fields import snapshot_field_tensor

    if taps.keys() != set(span.schema.layer_ids):
        raise ValueError("DFlash aux object requires every tap, including upstream PP taps")
    fields, metadata = {}, span.metadata()
    for index in span.schema.layer_ids:
        rows = taps[index]
        if rows.dtype != torch.bfloat16 or tuple(rows.shape) != (span.end - span.start, span.schema.hidden_size):
            raise ValueError("DFlash aux object tensor coverage does not match descriptor")
        name = f"qwen4_dflash_tap_{index}"
        fields[name], dtype_metadata = snapshot_field_tensor(name, rows, rows.shape[0])
        metadata.update(dtype_metadata)
    return fields, metadata


def queue_aux_objects(writer, key_prefix, chunks, *, on_staged=None):
    """Queue native objects; returned AuxObject tuples are descriptors, not ready.

    Existing AuxObjectWriter.on_done fires after serialization (also on some
    errors), before a successful store write. Never treat on_staged as ACK.
    Request/generation/schema/span identity prevents cache-slot reuse aliases.
    """
    import hashlib

    if not isinstance(key_prefix, str) or not key_prefix:
        raise ValueError("DFlash aux requires a nonempty object key prefix")
    objects, descriptors = [], []
    for span, taps in chunks:
        fields, metadata = snapshot_aux_object(span, taps)
        identity = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
        key = f"{key_prefix}/qwen4-dflash-v1/{hashlib.sha256(identity).hexdigest()}"
        objects.append((key, {name: rows.cpu().numpy().copy() for name, rows in fields.items()}, metadata))
        descriptors.append((key, span))
    if not objects:
        raise ValueError("DFlash aux cannot queue empty coverage")
    writer.put(objects, on_done=on_staged)
    return descriptors


def fetch_aux_objects(store, descriptors, *, timeout_s):
    """Use the existing aux store retry/drop-marker/checksum implementation."""
    import time

    from vllm.distributed.aux_output_connector.object_store import _get_batch, _load

    if timeout_s <= 0:
        raise ValueError("DFlash aux read timeout must be positive")
    raw = _get_batch(store, [key for key, _ in descriptors], time.monotonic() + timeout_s, timeout_s)
    result = []
    for key, span in descriptors:
        fields, metadata = _load(key, raw[key])
        span.validate_metadata(metadata)
        result.append((span, fields, metadata))
    return result


def restore_aux_object(span: DFlashAuxSpan, fields, metadata):
    """Validate a successfully fetched native aux object before restoring BF16."""
    import torch

    span.validate_metadata(metadata)
    taps = {}
    for index in span.schema.layer_ids:
        name = f"qwen4_dflash_tap_{index}"
        rows = fields.get(name)
        if rows is None or metadata.get(f"{name}_dtype") != "bfloat16":
            raise ValueError("DFlash aux object has missing tap/BF16 metadata")
        # Native safetensors decode may expose a read-only NumPy view. Own its
        # storage before creating a tensor; do not hand PyTorch that view.
        rows = rows.clone() if isinstance(rows, torch.Tensor) else torch.tensor(rows)
        if rows.dtype != torch.int16 or tuple(rows.shape) != (span.end - span.start, span.schema.hidden_size):
            raise ValueError("DFlash aux object serialized tensor is malformed")
        taps[index] = rows.view(torch.bfloat16).clone()
    return taps


def project_complete_aux_tail(draft_model, chunks, request_id, generation, endpoint, schema, slots, *, device):
    """Verify fetched chunks, then use the existing combine/projector entrypoints.

    Caller must wait for this operation's device event before draft execution
    or ACK/release. Slots are the draft's private bank mapping for these exact
    absolute positions, not target block ids. No coverage is inferred from APC.
    """
    import torch

    spans = [span for span, _, _ in chunks]
    require_complete_tail(spans, request_id, generation, endpoint, schema)
    start = max(0, endpoint - schema.window)
    nrows = endpoint - start
    mappings = slots if isinstance(slots, list) else [slots]
    if not mappings or any(mapping is None or tuple(mapping.shape) != (nrows,) for mapping in mappings):
        raise ValueError("DFlash aux requires complete private context slot mappings")
    for mapping in mappings:
        if mapping.dtype not in (torch.int32, torch.int64) or torch.any(mapping < 0):
            raise ValueError("DFlash aux requires valid integer private slots")
        if torch.unique(mapping).numel() != nrows:
            raise ValueError("DFlash aux tail aliases private slots before projection")
    # Strict abutting chunks, with identical retries allowed. Distinct overlap
    # is rejected instead of accepting whichever transport completion ran last.
    unique = {}
    for span, fields, metadata in chunks:
        taps = restore_aux_object(span, fields, metadata)
        key = (span.start, span.end)
        if key in unique:
            if any(not torch.equal(unique[key][index], taps[index]) for index in schema.layer_ids):
                raise ValueError("DFlash aux retry changed object payload")
        else:
            unique[key] = taps
    ordered = sorted(unique)
    cursor = start
    for left, right in ordered:
        if left != cursor:
            raise ValueError("DFlash aux chunks overlap or have a gap")
        cursor = right
    if not ordered:
        raise ValueError("DFlash aux requires nonempty context")
    rows = torch.cat([torch.cat([unique[key][index] for index in schema.layer_ids], dim=-1) for key in ordered]).to(
        device=device
    )
    combined = draft_model.combine_hidden_states(rows)
    positions = torch.arange(start, endpoint, device=device, dtype=torch.int64)
    draft_model.precompute_and_store_context_kv(combined, positions, slots)
    return positions
