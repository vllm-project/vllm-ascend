# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for the PoolQuant bridge.

Covers the pieces that run without an NPU: the ring allocator, the
address-to-view math, chunking, the full put/get wire round-trip against
a fake byte-blob store, FALLBACK paths and the key-prefix gating. The
NPU quantization kernel is stubbed with an exact int8 round-trip so the
wire math is verified bit-exactly.
"""

import ctypes

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_quant_bridge as bridge_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_quant import (
    PoolQuant,
    q8_key,
    q8_keys,
    set_pool_quant_active,
)


class _FakeNpu:
    """Exact int8 round-trip: scale 1.0, integer-valued bf16 inputs."""

    @staticmethod
    def npu_dynamic_quant(flat):
        qi = flat.to(torch.float32).round().clamp(-127, 127).to(torch.int8)
        qs = torch.ones(flat.size(0), dtype=torch.float32)
        return qi, qs


class FakeStore:
    """Mimics memcache put/get: objects are flat blobs assembled from the
    wire segments in order; get copies them back into the staging buffers."""

    def __init__(self):
        self.objects = {}

    def register_buffer(self, bases, lens):
        pass

    def put(self, keys, addrs2d, sizes2d):
        for k, addrs, sizes in zip(keys, addrs2d, sizes2d):
            blob = bytearray()
            for a, s in zip(addrs, sizes):
                blob += ctypes.string_at(a, s)
            self.objects[k] = bytes(blob)
        return True

    def get(self, keys, addrs2d, sizes2d):
        rc = []
        for k, addrs, sizes in zip(keys, addrs2d, sizes2d):
            obj = self.objects.get(k)
            if obj is None:
                rc.append(1)
                continue
            off = 0
            ok = True
            for a, s in zip(addrs, sizes):
                if s == 0:
                    continue
                if off + s > len(obj):
                    ok = False
                    break
                ctypes.memmove(a, bytes(obj[off : off + s]), s)
                off += s
            rc.append(0 if ok else 2)
        return rc

    def exists(self, keys):
        return [1 if k in self.objects else 0 for k in keys]


@pytest.fixture(autouse=True)
def _cpu_bridge(monkeypatch):
    """Fresh state, stubbed NPU kernel and sync for every test."""
    bridge_mod._state.update(
        {
            "ready": False,
            "tensors": [],
            "tokens_per_block": 0,
            "gen": 0,
            "save_q": None,
            "load_q": None,
        }
    )
    bridge_mod._BRIDGE = None
    monkeypatch.setattr(bridge_mod, "STAGING_BYTES", 4 * 1024 * 1024)
    monkeypatch.setattr(bridge_mod, "_bridge_sync", lambda: None)
    monkeypatch.setattr(bridge_mod, "torch_npu", _FakeNpu())
    yield


@pytest.fixture
def init_state(monkeypatch):
    def _init(enabled=True):
        if enabled:
            monkeypatch.setenv("VLLM_ASCEND_KV_POOL_QUANT", "1")
        else:
            monkeypatch.delenv("VLLM_ASCEND_KV_POOL_QUANT", raising=False)
        monkeypatch.setattr(bridge_mod, "PoolQuant", lambda nbytes: PoolQuant(nbytes, device="cpu"))
        tensors = [
            torch.zeros(16, 512, dtype=torch.bfloat16),
            torch.zeros(16, 64, dtype=torch.bfloat16),
        ]
        assert bridge_mod.init_from_pool_worker(tensors, 8) is enabled
        return tensors

    return _init


def test_alloc_wraparound():
    q = PoolQuant(1024, device="cpu")
    assert q._alloc(600) == q._base
    assert q._alloc(600) == q._base  # 600+600 > 1024 wraps back to the start
    with pytest.raises(MemoryError):
        q._alloc(2048)
    with pytest.raises(ValueError):
        PoolQuant(1000, device="cpu")  # not 512-aligned


def test_chunk_keys_boundaries_and_zero_seg_keys(monkeypatch):
    monkeypatch.setattr(bridge_mod, "MAX_CHUNK_WIRE_BYTES", 52000)
    b = bridge_mod.PoolQuantBridge.__new__(bridge_mod.PoolQuantBridge)
    big = (100, 512, None, 100 * 2 * 512)  # wire 100*(512+4) = 51600
    small = (1, 512, None, 1 * 2 * 512)  # wire 516
    keyed = [
        ("k0", [big], [1], [100 * 2 * 512]),
        ("k1", [small], [2], [1 * 2 * 512]),
        ("k2", [None], [3], [0]),  # zero-size segments only: retained, wire 0
    ]
    chunks = b._chunk_keys(keyed)
    # zero-wire keys ride along in the current chunk (native-shaped passthrough)
    assert [[item[0] for item in chunk] for chunk in chunks] == [["k0"], ["k1", "k2"]]


def test_key_segments_view_math_and_validation(init_state):
    tensors = init_state()
    bridge = bridge_mod.try_bridge(FakeStore())
    assert bridge is not None
    t = tensors[0]
    base = t.data_ptr()
    segs = bridge._key_segments([base + 1 * 2 * 512], [4 * 2 * 512])
    rows, dkv, view, size = segs[0]
    assert (rows, dkv, size) == (4, 512, 4 * 2 * 512)
    assert torch.equal(view, t[1:5])
    with pytest.raises(ValueError):
        bridge._key_segments([base - 8], [8])  # below first registered cache
    with pytest.raises(ValueError):
        bridge._key_segments([base], [(16 + 1) * 2 * 512])  # crosses cache end
    with pytest.raises(ValueError):
        bridge._key_segments([base], [4 * 2 * 512 + 2])  # not token aligned
    segs = bridge._key_segments([base, base + 2 * 2 * 512], [0, 2 * 2 * 512])
    assert segs[0] is None and segs[1] is not None  # index-aligned placeholders


def test_put_get_roundtrip(init_state):
    tensors = init_state()
    for t, base_val in zip(tensors, (0, 100)):
        t[:, :] = (torch.arange(16, dtype=torch.bfloat16) + base_val).unsqueeze(1)
    store = FakeStore()
    bridge = bridge_mod.try_bridge(store)
    assert bridge is not None

    keys = ["blk0", "blk1", "blk_zero"]
    addrs2d = [
        [tensors[0].data_ptr(), tensors[1].data_ptr()],
        [tensors[0].data_ptr() + 8 * 2 * 512, tensors[1].data_ptr() + 8 * 2 * 64],
        [tensors[0].data_ptr()],
    ]
    sizes2d = [
        [8 * 2 * 512, 8 * 2 * 64],
        [8 * 2 * 512, 8 * 2 * 64],
        [0],
    ]
    assert bridge.put_quantized(store, keys, addrs2d, sizes2d) is True
    for k in ("blk0", "blk1"):
        assert len(store.objects[f"q8:{k}"]) == 8 * (512 + 4) + 8 * (64 + 4)
    assert store.objects["q8:blk_zero"] == b""

    tensors[0].fill_(-7)
    tensors[1].fill_(-7)
    rets = bridge.get_quantized(store, keys, addrs2d, sizes2d)
    assert rets == [0, 0, 0] and len(rets) == len(keys)
    for t, base_val in zip(tensors, (0, 100)):
        assert torch.equal(
            t,
            (torch.arange(16, dtype=torch.bfloat16) + base_val).unsqueeze(1).expand(16, t.size(1)),
        )

    # unknown key: per-key miss, known keys still restored
    rets = bridge.get_quantized(store, ["missing", "blk0"], [addrs2d[0], addrs2d[0]], [sizes2d[0], sizes2d[0]])
    assert rets == [1, 0]
    assert torch.equal(
        tensors[0],
        torch.arange(16, dtype=torch.bfloat16).unsqueeze(1).expand(16, 512),
    )


def test_put_fallback_on_store_error(init_state):
    tensors = init_state()

    class BoomStore(FakeStore):
        def put(self, keys, addrs2d, sizes2d):
            raise RuntimeError("boom")

    bridge = bridge_mod.try_bridge(BoomStore())
    keys = ["k"]
    addrs2d = [[tensors[0].data_ptr()]]
    sizes2d = [[8 * 2 * 512]]
    with pytest.raises(RuntimeError, match="boom"):
        bridge.put_quantized(BoomStore(), keys, addrs2d, sizes2d)


def test_bridge_rebuild_on_reinit(init_state):
    tensors = init_state()
    store = FakeStore()
    bridge1 = bridge_mod.try_bridge(store)
    gen1 = bridge1.gen
    bridge_mod.init_from_pool_worker(tensors, 8)
    bridge2 = bridge_mod.try_bridge(store)
    assert bridge2.gen == gen1 + 1 and bridge2 is not bridge1


def test_disabled_state_is_native(init_state):
    init_state(enabled=False)
    assert bridge_mod.try_bridge(FakeStore()) is None


def test_prefix_gating(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_KV_POOL_QUANT", "1")
    set_pool_quant_active(True)
    assert q8_key("abc") == "q8:abc"
    assert q8_key("q8:abc") == "q8:abc"  # idempotent
    assert q8_keys(["abc"]) == ["q8:abc"]
    set_pool_quant_active(False)
    assert q8_keys(["abc"]) == ["abc"]  # inactive -> raw keys even with env on
    with pytest.raises(ValueError):
        monkeypatch.setenv("VLLM_ASCEND_KV_POOL_QUANT", "2")
        bridge_mod.pool_quant_enabled()  # strict binary env fails fast


def test_exists_namespace_and_q8_keys_helper(init_state, monkeypatch):
    """Put writes q8-prefixed keys; exists sees them only through the same
    prefix (raw-key lookups miss); q8_keys gates whole key lists."""
    tensors = init_state()
    store = FakeStore()
    bridge = bridge_mod.try_bridge(store)
    assert (
        bridge.put_quantized(
            store,
            ["blk0"],
            [[tensors[0].data_ptr()]],
            [[8 * 2 * 512]],
        )
        is True
    )
    assert store.exists(q8_keys(["blk0"])) == [1]
    assert store.exists(["blk0"]) == [0]  # raw key invisible under quant
    assert q8_keys(["a", "b"]) == ["q8:a", "q8:b"]
    set_pool_quant_active(False)
    assert q8_keys(["a", "b"]) == ["a", "b"]  # inactive -> raw namespace


def test_init_gate_unsupported_modes(monkeypatch):
    """load_async/layerwise/tp_mismatch drive raw-key native paths: quant
    must refuse to enable instead of silently missing on every lookup.
    The refusal also deactivates q8_keys so exists lookups stay raw-key
    (matching the raw-key writes)."""
    monkeypatch.setattr(bridge_mod, "PoolQuant", lambda nbytes: PoolQuant(nbytes, device="cpu"))
    tensors = [torch.zeros(16, 512, dtype=torch.bfloat16)]
    monkeypatch.delenv("VLLM_ASCEND_KV_POOL_QUANT", raising=False)
    assert bridge_mod.init_from_pool_worker(tensors, 8, load_async=True) is False  # silent skip path
    monkeypatch.setenv("VLLM_ASCEND_KV_POOL_QUANT", "1")
    for kwargs in ({"load_async": True}, {"layerwise": True}, {"tp_mismatch": True}):
        assert bridge_mod.init_from_pool_worker(tensors, 8, **kwargs) is False
        assert q8_keys(["k"]) == ["k"]  # gate refusal -> raw-key lookups (N1/R5)
        assert bridge_mod.try_bridge(FakeStore()) is None
    assert bridge_mod.init_from_pool_worker(tensors, 8) is True
    assert q8_keys(["k"]) == ["q8:k"]
    assert bridge_mod.try_bridge(FakeStore()) is not None


def test_init_rejects_non_bf16_caches(monkeypatch):
    """Fail closed: quantization assumes bf16 engine caches."""
    monkeypatch.setenv("VLLM_ASCEND_KV_POOL_QUANT", "1")
    monkeypatch.setattr(bridge_mod, "PoolQuant", lambda nbytes: PoolQuant(nbytes, device="cpu"))
    tensors = [torch.zeros(16, 512, dtype=torch.float16)]
    assert bridge_mod.init_from_pool_worker(tensors, 8) is False
    assert q8_keys(["k"]) == ["k"]


def test_ring_reset():
    q = PoolQuant(1024, device="cpu")
    q._alloc(600)
    q._alloc(600)  # wrapped
    q.reset()
    assert q._alloc(300) == q._base
