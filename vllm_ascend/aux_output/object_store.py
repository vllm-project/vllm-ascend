#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
"""Filesystem-backed shared object store for auxiliary outputs.

The store is intentionally small and strict: objects are immutable (the first
write of a key wins), a reader sees either no object or a whole one, and a
manifest lists the objects of one finished request in position order.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

import numpy as np
from safetensors.numpy import load, save


class AuxObjectStoreError(RuntimeError):
    """An auxiliary-output object is missing or unreadable."""


def _encoded_request_id(request_id: str) -> str:
    encoded = quote(request_id, safe="")
    if not encoded:
        raise ValueError("auxiliary-output request id must not be empty")
    return encoded


def _safe_key_path(key: str) -> str:
    if not key:
        raise ValueError("auxiliary-output object key must not be empty")
    segments = key.strip("/").split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise ValueError(f"invalid auxiliary-output object key: {key!r}")
    return os.path.join(*segments)


class FileSystemAuxObjectStore:
    """Write-once object store rooted at ``base`` on a shared filesystem."""

    def __init__(self, base: str) -> None:
        self.base = os.path.abspath(base)
        self._objects = os.path.join(self.base, "objects")
        self._manifests = os.path.join(self.base, "manifests")

    # -- objects ---------------------------------------------------------
    def object_path(self, key: str) -> str:
        return os.path.join(self._objects, _safe_key_path(key) + ".safetensors")

    def put(self, key: str, arrays: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
        """Store one object; an existing key keeps its first payload."""
        path = self.object_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = save(
            {name: np.ascontiguousarray(array) for name, array in arrays.items()},
            metadata or {},
        )
        fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
            with contextlib.suppress(FileExistsError):
                # First write wins.
                os.link(tmp_path, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_path)

    def get(self, key: str) -> dict[str, np.ndarray] | None:
        path = self.object_path(key)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as handle:
            return load(handle.read())

    def contains(self, key: str) -> bool:
        return os.path.exists(self.object_path(key))

    def remove(self, keys: Sequence[str]) -> None:
        """Remove the objects `keys`; missing keys are skipped."""
        for key in keys:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self.object_path(key))

    # -- manifests -------------------------------------------------------
    def manifest_path(self, request_id: str) -> str:
        return os.path.join(self._manifests, _encoded_request_id(request_id) + ".json")

    def put_manifest(self, manifest: dict[str, Any]) -> None:
        """Atomically publish the listing of one finished request."""
        request_id = manifest["request_id"]
        path = self.manifest_path(request_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, sort_keys=True)
            os.replace(tmp_path, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_path)

    def get_manifest(self, request_id: str) -> dict[str, Any] | None:
        path = self.manifest_path(request_id)
        if not os.path.exists(path):
            path = self._find_manifest_by_prefix(request_id)
            if path is None:
                return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def _find_manifest_by_prefix(self, request_id: str) -> str | None:
        """Find the engine-side manifest of a client request id.

        The engine core may append a per-request suffix to the client request
        id (for example ``0-a522e0de``) and the generate route may prefix it
        (``generate-tokens-0-a522e0de``); the response only carries the client
        id, so fall back to the newest manifest that contains it.
        """
        import glob

        encoded = _encoded_request_id(request_id)
        patterns = (
            encoded + "-*.json",
            "*-" + encoded + ".json",
            "*-" + encoded + "-*.json",
        )
        candidates = [path for pattern in patterns for path in glob.glob(os.path.join(self._manifests, pattern))]
        if not candidates:
            return None
        return max(candidates, key=os.path.getmtime)

    def remove_prefix(self, prefix: str) -> None:
        """Remove every object whose key starts with ``prefix``."""
        root = os.path.join(self._objects, _safe_key_path(prefix.rstrip("/")))
        for directory, _, files in os.walk(root):
            for name in files:
                os.unlink(os.path.join(directory, name))


class AuxSampleReleaser:
    """Release the objects of samples that share one cache salt, one by one.

    ``add`` registers the ``[key, start, end]`` entries of a sample's response
    (every turn of a multi-turn sample; a released sample is ignored).
    ``release`` removes the sample's objects that no unreleased sample
    registered; the objects of the shared prefix (``start < num_shared_tokens``)
    stay until the last of ``num_samples`` releases, which removes every object
    the group registered, including the shared prefix.

    This is the filesystem port of the upstream ``AuxSampleReleaser``
    (vllm-project/vllm#69771). The upstream version removes the salt's key
    prefix on the last release; this store is not salt-directory scoped, so the
    last release removes the union of the keys the group registered.
    """

    def __init__(
        self,
        store: FileSystemAuxObjectStore,
        key_prefix: str,
        cache_salt: str | None,
        num_samples: int,
        num_shared_tokens: int,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        self._store = store
        self._key_prefix = key_prefix
        self._cache_salt = cache_salt
        self._num_samples = num_samples
        self._num_shared_tokens = num_shared_tokens
        self._lock = threading.Lock()
        self._keys: dict[Any, set[str]] = {}
        self._shared: set[str] = set()
        self._counts: dict[str, int] = {}
        self._released: set[Any] = set()

    def add(self, sample: Any, objects: Sequence[Sequence[Any]] | None) -> None:
        """Register the ``[key, start, end]`` entries of one response."""
        with self._lock:
            if sample in self._released:
                return
            own = self._keys.setdefault(sample, set())
            for key, start, _ in objects or ():
                if start < self._num_shared_tokens:
                    self._shared.add(key)
                elif key not in own:
                    own.add(key)
                    self._counts[key] = self._counts.get(key, 0) + 1

    def release(self, sample: Any) -> None:
        """Release one sample and remove its objects no other sample holds."""
        with self._lock:
            self._released.add(sample)
            own = self._keys.get(sample, set())
            if len(self._released) >= self._num_samples:
                remaining = set().union(*self._keys.values()) | self._shared
                self._store.remove(sorted(remaining))
                self._keys.clear()
                self._counts.clear()
                self._shared.clear()
                return
            unlisted = sorted(key for key in own if self._counts[key] == 1)
            if unlisted:
                self._store.remove(unlisted)
            for key in self._keys.pop(sample, ()):  # type: ignore[arg-type]
                self._counts[key] -= 1
                if not self._counts[key]:
                    del self._counts[key]


def read_aux_manifest(base: str, request_id: str) -> dict[str, Any]:
    """Read the listing of one finished request."""
    manifest = FileSystemAuxObjectStore(base).get_manifest(request_id)
    if manifest is None:
        raise AuxObjectStoreError(f"no auxiliary-output manifest for request {request_id!r}")
    return manifest


def read_aux_rows(
    base: str,
    manifest: dict[str, Any],
    field: str = "routed_experts",
    *,
    keys: Sequence[str] | None = None,
) -> np.ndarray:
    """Concatenate ``field`` of the manifest's objects, in position order."""
    store = FileSystemAuxObjectStore(base)
    entries = manifest["objects"]
    if keys is not None:
        by_key = {entry[0]: entry for entry in entries}
        entries = [by_key[key] for key in keys]
    parts = []
    for key, _, _ in entries:
        payload = store.get(key)
        if payload is None:
            raise AuxObjectStoreError(f"auxiliary-output object {key!r} is missing")
        parts.append(payload[field])
    if not parts:
        return np.empty(0)
    return np.concatenate(parts)
