#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import os
import struct
import unittest
from unittest.mock import patch

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import kv_fp

# isort: on

KEY_SIZE = 1024
N_KEYS = 4
SCRATCH_START = N_KEYS * KEY_SIZE


def _make_hbm():
    hbm = bytearray(SCRATCH_START + SCRATCH_START)
    for i in range(N_KEYS):
        hbm[i * KEY_SIZE : (i + 1) * KEY_SIZE] = bytes([i % 251]) * KEY_SIZE
    return hbm


def _make_env(hbm, store=None):
    reader = kv_fp._CpuReader(hbm)
    reader._kv_fp_scratch = kv_fp._FakeScratch(hbm, SCRATCH_START)
    return reader, (store if store is not None else kv_fp._FakeStore(hbm))


def _addrs(i):
    return [[i * KEY_SIZE]]


def _sizes(i):
    return [[KEY_SIZE]]


class TestKvFpPure(unittest.TestCase):
    def test_selftest(self):
        self.assertTrue(kv_fp.selftest())

    def test_integration_selftest(self):
        self.assertTrue(kv_fp.integration_selftest())

    def test_parse_sidecar_roundtrip(self):
        payload = bytes(range(16)) + struct.pack("<HII", 2, 1024, 512)
        blob = payload.ljust(kv_fp.FP_BLOB_W, b"\x00")
        parsed = kv_fp._parse_sidecar(blob)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed[0], payload[:16])
        self.assertEqual(parsed[1], (2, 1024, 512))
        self.assertIsNone(kv_fp._parse_sidecar(b"\x00" * (kv_fp.FP_PAYLOAD_W - 1)))

    def test_fingerprint_stable_and_sensitive(self):
        a = bytearray(bytes(range(256)) * 16)
        b = bytearray(bytes(reversed(range(256))) * 16)
        ra = kv_fp._CpuReader(a)
        rb = kv_fp._CpuReader(b)
        fp_a1 = kv_fp.compute_fp_bytes(ra, [0], [4096])
        fp_a2 = kv_fp.compute_fp_bytes(ra, [0], [4096])
        fp_b = kv_fp.compute_fp_bytes(rb, [0], [4096])
        self.assertIsNotNone(fp_a1)
        self.assertEqual(fp_a1, fp_a2)
        self.assertNotEqual(fp_a1[:16], fp_b[:16])

    def test_fingerprint_bad_sample_returns_none(self):
        hbm = _make_hbm()
        reader = kv_fp._CpuReader(hbm)
        self.assertIsNone(kv_fp.compute_fp_bytes(reader, [0], [0]))
        self.assertIsNone(kv_fp.compute_fp_bytes(reader, [len(hbm)], [KEY_SIZE]))
        self.assertIsNone(kv_fp.compute_fp_bytes(reader, [], [KEY_SIZE]))

    def test_ok_mask(self):
        self.assertEqual(kv_fp._ok_mask([True, False, True], 3), [True, False, True])
        self.assertEqual(kv_fp._ok_mask(True, 2), [True, True])
        self.assertIsNone(kv_fp._ok_mask(False, 2))
        self.assertIsNone(kv_fp._ok_mask(None, 2))
        self.assertIsNone(kv_fp._ok_mask([True, True], 3))


class TestKvFpHooks(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, {"VLLM_ASCEND_KV_FP": "1"}, clear=False)
        self._env.start()
        os.environ.pop("VLLM_ASCEND_KV_FP_MODE", None)
        with kv_fp._counters_lock:
            kv_fp._counters.clear()

    def tearDown(self):
        self._env.stop()
        os.environ.pop("VLLM_ASCEND_KV_FP_MODE", None)

    def test_save_writes_sidecars_for_new_keys(self):
        hbm = _make_hbm()
        reader, store = _make_env(hbm)
        keys = [f"k{i}" for i in range(N_KEYS)]
        addrs = [_addrs(i) for i in range(N_KEYS)]
        sizes = [_sizes(i) for i in range(N_KEYS)]
        pre = store.exists(keys)
        kv_fp.on_save(store, reader, 0, "req", keys, addrs, sizes, store.put(keys, addrs, sizes), pre)
        sidecars = sorted(k for k in store.pool if k.endswith(kv_fp.FP_KEY_SUFFIX))
        self.assertEqual(sidecars, sorted(k + kv_fp.FP_KEY_SUFFIX for k in keys))
        self.assertEqual(kv_fp.counters().get("save_checked"), N_KEYS)

    def test_save_skips_when_probe_failed(self):
        hbm = _make_hbm()
        reader, store = _make_env(hbm)
        keys = ["k0"]
        put = store.put(keys, [_addrs(0)], [_sizes(0)])
        kv_fp.on_save(store, reader, 0, "req", keys, [_addrs(0)], [_sizes(0)], put, None)
        # A failed pre-exist probe must never write a sidecar (it would
        # desync on window-4 duplicate puts); the hook skips the key.
        self.assertFalse(any(k.endswith(kv_fp.FP_KEY_SUFFIX) for k in store.pool))
        self.assertEqual(kv_fp.counters().get("save_dup_skip"), 1)

    def test_save_skips_on_bad_put_result(self):
        hbm = _make_hbm()
        reader, store = _make_env(hbm)
        keys = ["k0"]
        kv_fp.on_save(store, reader, 0, "req", keys, [_addrs(0)], [_sizes(0)], None, [0])
        self.assertFalse(any(k.endswith(kv_fp.FP_KEY_SUFFIX) for k in store.pool))
        self.assertEqual(kv_fp.counters().get("save_skip"), 1)

    def test_load_ok(self):
        hbm = _make_hbm()
        reader, store = _make_env(hbm)
        keys = [f"k{i}" for i in range(N_KEYS)]
        addrs = [_addrs(i) for i in range(N_KEYS)]
        sizes = [_sizes(i) for i in range(N_KEYS)]
        pre = store.exists(keys)
        kv_fp.on_save(store, reader, 0, "save", keys, addrs, sizes, store.put(keys, addrs, sizes), pre)
        with kv_fp._counters_lock:
            kv_fp._counters.clear()
        failed = kv_fp.on_load(
            store, reader, 0, "load", keys, addrs, sizes, store.get(keys, addrs, sizes), on_fail=None
        )
        self.assertFalse(failed)
        self.assertEqual(kv_fp.counters().get("ok"), N_KEYS)

    def test_load_noref_is_not_mismatch(self):
        hbm = _make_hbm()
        reader, store = _make_env(hbm)
        keys = [f"k{i}" for i in range(N_KEYS)]
        addrs = [_addrs(i) for i in range(N_KEYS)]
        sizes = [_sizes(i) for i in range(N_KEYS)]
        for i, k in enumerate(keys):
            store.pool[k] = bytes(hbm[i * KEY_SIZE : (i + 1) * KEY_SIZE])
        failed = kv_fp.on_load(
            store, reader, 0, "load", keys, addrs, sizes, store.get(keys, addrs, sizes), on_fail=None
        )
        self.assertFalse(failed)
        self.assertEqual(kv_fp.counters().get("noref"), N_KEYS)

    def test_shadow_persistent_mismatch_does_not_fail(self):
        hbm = _make_hbm()
        reader, store = _make_env(hbm)
        keys = ["k1"]
        addrs, sizes = [_addrs(1)], [_sizes(1)]
        pre = store.exists(keys)
        kv_fp.on_save(store, reader, 0, "save", keys, addrs, sizes, store.put(keys, addrs, sizes), pre)
        store.corrupt["k1"] = bytes([0xDD]) * KEY_SIZE
        with kv_fp._counters_lock:
            kv_fp._counters.clear()
        failed = kv_fp.on_load(
            store, reader, 0, "load", keys, addrs, sizes, store.get(keys, addrs, sizes), on_fail=None
        )
        self.assertFalse(failed)
        self.assertEqual(kv_fp.counters().get("retry_fail"), 1)

    def test_enforce_persistent_mismatch_fails_request(self):
        os.environ["VLLM_ASCEND_KV_FP_MODE"] = "enforce"
        hbm = _make_hbm()
        reader, store = _make_env(hbm)
        keys = ["k1"]
        addrs, sizes = [_addrs(1)], [_sizes(1)]
        pre = store.exists(keys)
        kv_fp.on_save(store, reader, 0, "save", keys, addrs, sizes, store.put(keys, addrs, sizes), pre)
        store.corrupt["k1"] = bytes([0xDD]) * KEY_SIZE
        with kv_fp._counters_lock:
            kv_fp._counters.clear()
        fails = []
        failed = kv_fp.on_load(
            store,
            reader,
            0,
            "load",
            keys,
            addrs,
            sizes,
            store.get(keys, addrs, sizes),
            on_fail=lambda: fails.append("x"),
        )
        self.assertTrue(failed)
        self.assertEqual(fails, ["x"])

    def test_enforce_transient_retry_repairs(self):
        os.environ["VLLM_ASCEND_KV_FP_MODE"] = "enforce"
        hbm = _make_hbm()
        reader, store = _make_env(hbm)
        keys = ["k2"]
        addrs, sizes = [_addrs(2)], [_sizes(2)]
        pre = store.exists(keys)
        kv_fp.on_save(store, reader, 0, "save", keys, addrs, sizes, store.put(keys, addrs, sizes), pre)

        original_get = store.get

        def flaky_get(get_keys, get_addrs, get_sizes):
            # First post-save read returns foreign bytes; the retry get
            # (a later call) returns the real blob again.
            if get_keys == keys and not getattr(store, "_poisoned_once", False):
                store._poisoned_once = True
                store.corrupt["k2"] = bytes([0xEE]) * KEY_SIZE
                out = original_get(get_keys, get_addrs, get_sizes)
                store.corrupt.pop("k2", None)
                return out
            return original_get(get_keys, get_addrs, get_sizes)

        store.get = flaky_get
        with kv_fp._counters_lock:
            kv_fp._counters.clear()
        fails = []
        failed = kv_fp.on_load(
            store,
            reader,
            0,
            "load",
            keys,
            addrs,
            sizes,
            flaky_get(keys, addrs, sizes),
            on_fail=lambda: fails.append("y"),
        )
        self.assertFalse(failed)
        self.assertEqual(fails, [])
        self.assertEqual(kv_fp.counters().get("retry_ok"), 1)


if __name__ == "__main__":
    unittest.main()
