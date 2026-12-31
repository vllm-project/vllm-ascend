# SPDX-License-Identifier: Apache-2.0
"""Strict request-incarnation wire bridge for native DFlash aux objects.

Manifests and descriptors are locators, never write ACKs or device readiness.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import tempfile
import time
from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import regex as re

from vllm_ascend.models.qwen4_exp.dflash_aux import (
    DFlashAuxSchema,
    DFlashAuxSpan,
    bound_prefix_for_aux_recompute,
    require_complete_tail,
)

WIRE_KEY = "qwen4_dflash_aux"
_EXTRA_KEYS = {"producer": "_ascend_dflash_aux_producer", "consumer": "_ascend_dflash_aux_consumer"}
_MAX_MANIFEST_CHUNKS = 2048


def validate_namespace(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", value):
        raise ValueError("DFlash aux namespace must be 1-96 ASCII letters, digits, '_' or '-'")
    return value


def _integer(value, name, *, minimum=0):
    if type(value) is not int or not minimum <= value < 2**63:
        raise ValueError(f"invalid DFlash aux {name}")
    return value


def _schema_wire(schema):
    return {
        "source": schema.source,
        "layer_ids": list(schema.layer_ids),
        "hidden_size": schema.hidden_size,
        "window": schema.window,
    }


def _schema_from_wire(value):
    if type(value) is not dict or set(value) != {"source", "layer_ids", "hidden_size", "window"}:
        raise ValueError("invalid DFlash aux wire schema")
    layers = value["layer_ids"]
    if type(layers) is not list or not 0 < len(layers) <= 128:
        raise ValueError("invalid DFlash aux layer list")
    return DFlashAuxSchema(value["source"], tuple(layers), value["hidden_size"], value["window"])


def _manifest_key(namespace, request_id, generation, endpoint, schema):
    identity = json.dumps(
        [request_id, generation, endpoint, _schema_wire(schema)], sort_keys=True, separators=(",", ":")
    )
    return f"{validate_namespace(namespace)}/{hashlib.sha256(identity.encode()).hexdigest()}/manifest"


@dataclass(frozen=True)
class DFlashAuxTransfer:
    source_request_id: str
    generation: int
    endpoint: int
    schema: DFlashAuxSchema
    manifest_key: str

    def __post_init__(self):
        if type(self.source_request_id) is not str or not 0 < len(self.source_request_id) <= 1024:
            raise ValueError("invalid DFlash aux source request identity")
        _integer(self.generation, "generation")
        _integer(self.endpoint, "endpoint", minimum=1)
        if not isinstance(self.schema, DFlashAuxSchema):
            raise ValueError("invalid DFlash aux transfer schema")
        if type(self.manifest_key) is not str:
            raise ValueError("invalid DFlash aux manifest locator")
        namespace = self.manifest_key.split("/", 1)[0]
        expected = _manifest_key(namespace, self.source_request_id, self.generation, self.endpoint, self.schema)
        if self.manifest_key != expected:
            raise ValueError("DFlash aux manifest locator is not bound to transfer identity")

    @property
    def key_prefix(self):
        return self.manifest_key.removesuffix("/manifest")


def encode_transfer(transfer):
    return {
        "version": 1,
        "source_request_id": transfer.source_request_id,
        "generation": transfer.generation,
        "endpoint": transfer.endpoint,
        "schema": _schema_wire(transfer.schema),
        "manifest_key": transfer.manifest_key,
    }


def decode_transfer(value):
    expected = {"version", "source_request_id", "generation", "endpoint", "schema", "manifest_key"}
    if type(value) is not dict or set(value) != expected or type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("invalid DFlash aux transfer descriptor")
    return DFlashAuxTransfer(
        value["source_request_id"],
        value["generation"],
        value["endpoint"],
        _schema_from_wire(value["schema"]),
        value["manifest_key"],
    )


def _bind_worker_extra(request, role, transfer):
    params = copy(request.sampling_params)
    if params is None:
        raise ValueError("DFlash aux transfer requires sampling parameters")
    extras = dict(params.extra_args or {})
    if any(key in extras for key in _EXTRA_KEYS.values()):
        raise ValueError("reserved DFlash aux worker request metadata already supplied")
    extras[_EXTRA_KEYS[role]] = encode_transfer(transfer)
    params.extra_args = extras
    request.sampling_params = params


def transfer_from_worker_request(data, *, role):
    if role not in _EXTRA_KEYS:
        raise ValueError("DFlash aux worker role must be producer or consumer")
    params = data.sampling_params
    extras = params.extra_args if params is not None else None
    value = (extras or {}).get(_EXTRA_KEYS[role])
    return None if value is None else decode_transfer(value)


def prepare_scheduler_request(request, config, cache_config, *, producer, consumer, need_truncate):
    """Called before P truncation and before any local/external prefix lookup."""
    if not config.enabled:
        return
    params = request.kv_transfer_params
    if params is None or params.get("do_virtual", False):
        return
    schema = config.schema()
    if producer and params.get("do_remote_decode"):
        if not need_truncate or request.prompt_token_ids is None or request.num_prompt_tokens <= 1:
            raise ValueError("DFlash aux producer requires a truncated token-ID prompt with at least two tokens")
        old = transfer_from_worker_request(request, role="producer")
        if old is not None:
            if old.source_request_id != request.request_id or old.schema != schema:
                raise ValueError("DFlash aux producer incarnation changed")
            return
        checkpoint = cache_config.cache_hit_alignment_tokens
        if type(checkpoint) is not int or checkpoint < 1:
            raise ValueError("DFlash aux producer requires resolved legal prefix-cache checkpoint alignment")
        endpoint = request.num_prompt_tokens - 1
        bound_prefix_for_aux_recompute(request, endpoint, schema, checkpoint)
        generation = secrets.randbits(63)
        transfer = DFlashAuxTransfer(
            request.request_id,
            generation,
            endpoint,
            schema,
            _manifest_key(config.namespace, request.request_id, generation, endpoint, schema),
        )
        _bind_worker_extra(request, "producer", transfer)
    if consumer and params.get("do_remote_prefill"):
        if WIRE_KEY not in params:
            raise ValueError("DFlash aux consumer requires the producer descriptor")
        transfer = decode_transfer(params[WIRE_KEY])
        if (
            transfer.source_request_id != params.get("remote_request_id")
            or transfer.schema != schema
            or transfer.endpoint != request.num_prompt_tokens - 1
            or transfer.manifest_key.split("/", 1)[0] != config.namespace
        ):
            raise ValueError(
                "DFlash aux descriptor does not match source request, prompt, schema or namespace: "
                f"source_matches={transfer.source_request_id == params.get('remote_request_id')}, "
                f"schema_matches={transfer.schema == schema}, "
                f"transfer_endpoint={transfer.endpoint}, request_endpoint={request.num_prompt_tokens - 1}, "
                f"namespace_matches={transfer.manifest_key.split('/', 1)[0] == config.namespace}"
            )
        old = transfer_from_worker_request(request, role="consumer")
        if old is None:
            _bind_worker_extra(request, "consumer", transfer)
        elif old != transfer:
            raise ValueError("DFlash aux consumer incarnation changed")


def attach_producer_transfer(request, result):
    """Expose only the scheduled locator; it is not a write-completion ACK."""
    transfer = transfer_from_worker_request(request, role="producer")
    if transfer is not None:
        if transfer.source_request_id != request.request_id or transfer.endpoint != request.num_prompt_tokens:
            raise ValueError("DFlash aux producer completion identity changed")
        result[WIRE_KEY] = encode_transfer(transfer)
    return result


def _manifest_entries(transfer, descriptors):
    if not 0 < len(descriptors) <= _MAX_MANIFEST_CHUNKS:
        raise ValueError("DFlash aux manifest has invalid chunk count")
    require_complete_tail(
        [span for _, span in descriptors],
        transfer.source_request_id,
        transfer.generation,
        transfer.endpoint,
        transfer.schema,
    )
    cursor = max(0, transfer.endpoint - transfer.schema.window)
    for span in sorted({span for _, span in descriptors}, key=lambda span: (span.start, span.end)):
        if span.start != cursor:
            raise ValueError("DFlash aux manifest has overlapping chunks or a gap")
        cursor = span.end
    entries = []
    for key, span in descriptors:
        prefix = transfer.key_prefix + "/qwen4-dflash-v1/"
        if type(key) is not str or not key.startswith(prefix) or not re.fullmatch(r"[0-9a-f]{64}", key[len(prefix) :]):
            raise ValueError("DFlash aux object locator is outside its request incarnation")
        entries.append({"key": key, "start": span.start, "end": span.end})
    return entries


def queue_transfer_manifest(writer, transfer, descriptors):
    entries = _manifest_entries(transfer, descriptors)
    metadata = {
        "qwen4_dflash_transfer": json.dumps(encode_transfer(transfer), sort_keys=True, separators=(",", ":")),
        "qwen4_dflash_chunks": json.dumps(entries, separators=(",", ":")),
    }
    writer.put([(transfer.manifest_key, {}, metadata)])


def read_transfer_manifest(store, transfer, *, timeout_s):
    from vllm.distributed.aux_output_connector.object_store import _get_batch, _load

    if not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("DFlash aux manifest timeout must be finite and positive")
    raw = _get_batch(store, [transfer.manifest_key], time.monotonic() + timeout_s, timeout_s)
    fields, metadata = _load(transfer.manifest_key, raw[transfer.manifest_key])
    user_metadata = set(metadata) - {"xxh3_64", "crc32", "checksum"}
    if fields or user_metadata != {"qwen4_dflash_transfer", "qwen4_dflash_chunks"}:
        raise ValueError("invalid DFlash aux manifest payload")
    if decode_transfer(json.loads(metadata["qwen4_dflash_transfer"])) != transfer:
        raise ValueError("DFlash aux manifest identity mismatch")
    entries = json.loads(metadata["qwen4_dflash_chunks"])
    if type(entries) is not list or not 0 < len(entries) <= _MAX_MANIFEST_CHUNKS:
        raise ValueError("invalid DFlash aux manifest entries")
    descriptors = []
    for entry in entries:
        if type(entry) is not dict or set(entry) != {"key", "start", "end"}:
            raise ValueError("invalid DFlash aux manifest span")
        span = DFlashAuxSpan(
            transfer.source_request_id,
            transfer.generation,
            transfer.endpoint,
            entry["start"],
            entry["end"],
            transfer.schema,
        )
        descriptors.append((entry["key"], span))
    _manifest_entries(transfer, descriptors)
    return descriptors


class SharedDirectoryAuxStore:
    """Same-host immutable backend for the existing native AuxObjectWriter API."""

    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        if type(key) is not str or not key or len(key) > 1024:
            raise ValueError("invalid DFlash aux object key")
        parts = key.split("/")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.dropped)?", part) for part in parts):
            raise ValueError("invalid DFlash aux object path")
        path = self.root.joinpath(*parts).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("DFlash aux object escaped shared directory")
        return path

    def put_batch(self, keys, values):
        if len(keys) != len(values):
            raise ValueError("DFlash aux object key/value count mismatch")
        for key, value in zip(keys, values):
            path = self._path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
            try:
                with os.fdopen(fd, "wb") as out:
                    out.write(value)
                    out.flush()
                    os.fsync(out.fileno())
                with suppress(FileExistsError):
                    os.link(tmp, path)
            finally:
                os.unlink(tmp)

    def get(self, key):
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            return None

    def remove(self, keys):
        for key in keys:
            self._path(key).unlink(missing_ok=True)

    def remove_prefix(self, prefix):
        # Native writer cleanup is explicit; never recursively remove a store.
        directory = self._path(prefix.rstrip("/"))
        if directory.is_dir():
            for path in directory.rglob("*"):
                if path.is_file():
                    path.unlink()

    def close(self):
        pass


def make_aux_store(config):
    if not config.enabled or not config.shared_directory:
        raise ValueError("DFlash auxiliary shared store is not configured")
    return SharedDirectoryAuxStore(config.shared_directory)
