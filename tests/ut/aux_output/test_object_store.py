# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the filesystem auxiliary-output object store."""

import numpy as np
import pytest

from vllm_ascend.aux_output.object_store import (
    AuxObjectStoreError,
    AuxSampleReleaser,
    FileSystemAuxObjectStore,
    read_aux_manifest,
    read_aux_rows,
)


def _rows(block_size=4, layers=2, topk=2, value=0):
    return np.full((block_size, layers, topk), value, dtype=np.uint8)


def test_put_get_and_first_write_wins(tmp_path):
    store = FileSystemAuxObjectStore(str(tmp_path))
    key = "vllm-artifact/0/abc"
    store.put(key, {"routed_experts": _rows(value=1)}, {"start": "0"})
    np.testing.assert_array_equal(store.get(key)["routed_experts"], _rows(value=1))
    # An object is immutable: the first payload stays.
    store.put(key, {"routed_experts": _rows(value=2)}, {"start": "0"})
    np.testing.assert_array_equal(store.get(key)["routed_experts"], _rows(value=1))
    assert store.contains(key)
    assert store.get("vllm-artifact/0/missing") is None


def test_invalid_keys_are_rejected(tmp_path):
    store = FileSystemAuxObjectStore(str(tmp_path))
    for key in ("", "a//b", "../b", "a/../b"):
        with pytest.raises(ValueError):
            store.put(key, {"routed_experts": _rows()})


def test_manifest_roundtrip_and_prefix_lookup(tmp_path):
    store = FileSystemAuxObjectStore(str(tmp_path))
    manifest = {
        "request_id": "0-a522e0de",
        "block_size": 4,
        "generation": 0,
        "num_tokens": 12,
        "num_computed_tokens": 11,
        "objects": [["vllm-artifact/0/a", 0, 4]],
    }
    store.put_manifest(manifest)
    loaded = read_aux_manifest(str(tmp_path), "0-a522e0de")
    assert loaded == manifest
    # The frontend only knows the client request id.
    assert read_aux_manifest(str(tmp_path), "0") == manifest
    assert store.get_manifest("1") is None


def test_read_aux_rows_concatenates_objects(tmp_path):
    store = FileSystemAuxObjectStore(str(tmp_path))
    keys = ["vllm-artifact/0/a", "vllm-artifact/0/b"]
    store.put(keys[0], {"routed_experts": _rows(value=1)}, {"start": "0"})
    store.put(keys[1], {"routed_experts": _rows(value=2)}, {"start": "4"})
    manifest = {
        "request_id": "r0",
        "block_size": 4,
        "generation": 0,
        "num_tokens": 12,
        "num_computed_tokens": 11,
        "objects": [[keys[0], 0, 4], [keys[1], 4, 8]],
    }
    store.put_manifest(manifest)
    rows = read_aux_rows(str(tmp_path), manifest)
    assert rows.shape == (8, 2, 2)
    np.testing.assert_array_equal(rows[:4], _rows(value=1))
    np.testing.assert_array_equal(rows[4:], _rows(value=2))
    np.testing.assert_array_equal(read_aux_rows(str(tmp_path), manifest, keys=[keys[1]]), _rows(value=2))


def test_missing_object_raises(tmp_path):
    manifest = {
        "request_id": "r0",
        "block_size": 4,
        "generation": 0,
        "num_tokens": 12,
        "num_computed_tokens": 11,
        "objects": [["vllm-artifact/0/missing", 0, 4]],
    }
    with pytest.raises(AuxObjectStoreError):
        read_aux_rows(str(tmp_path), manifest)
    with pytest.raises(AuxObjectStoreError):
        read_aux_manifest(str(tmp_path), "not-there")


def test_remove_prefix(tmp_path):
    store = FileSystemAuxObjectStore(str(tmp_path))
    store.put("vllm-artifact/0/a", {"routed_experts": _rows()}, {})
    store.put("vllm-artifact/0/b", {"routed_experts": _rows()}, {})
    store.put("vllm-artifact/1/c", {"routed_experts": _rows()}, {})
    store.remove_prefix("vllm-artifact/0")
    assert store.get("vllm-artifact/0/a") is None
    assert store.get("vllm-artifact/0/b") is None
    assert store.get("vllm-artifact/1/c") is not None


def test_releaser_keeps_shared_objects_until_the_last_sample(tmp_path):
    store = FileSystemAuxObjectStore(str(tmp_path))
    shared = ["vllm-artifact/0/shared-a", "vllm-artifact/0/shared-b"]
    private = ["vllm-artifact/0/private-a", "vllm-artifact/0/private-b"]
    for key in shared + private:
        store.put(key, {"routed_experts": _rows()}, {})

    releaser = AuxSampleReleaser(store, key_prefix="run", cache_salt="g1", num_samples=2, num_shared_tokens=8)
    releaser.add(0, [[shared[0], 0, 4], [private[0], 8, 12]])
    releaser.add(1, [[shared[1], 0, 4], [private[1], 8, 12]])

    releaser.release(0)
    assert store.get(private[0]) is None
    for key in (shared[0], shared[1], private[1]):
        assert store.get(key) is not None

    # The last release removes every object the group registered.
    releaser.release(1)
    for key in shared + private:
        assert store.get(key) is None


def test_releaser_release_without_add_and_double_release(tmp_path):
    store = FileSystemAuxObjectStore(str(tmp_path))
    key = "vllm-artifact/0/only"
    store.put(key, {"routed_experts": _rows()}, {})
    releaser = AuxSampleReleaser(store, "run", "g1", num_samples=2, num_shared_tokens=0)
    releaser.add(0, [[key, 0, 4]])
    # A sample dropped before it returned is still releasable; the second
    # release of the same sample must not remove the other sample's objects.
    releaser.release(1)
    assert store.get(key) is not None
    releaser.release(0)
    assert store.get(key) is None


def test_remove_skips_missing_keys(tmp_path):
    store = FileSystemAuxObjectStore(str(tmp_path))
    store.put("vllm-artifact/0/a", {"routed_experts": _rows()}, {})
    store.remove(["vllm-artifact/0/a", "vllm-artifact/0/missing"])
    assert store.get("vllm-artifact/0/a") is None
