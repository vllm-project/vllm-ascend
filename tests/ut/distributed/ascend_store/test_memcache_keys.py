# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import base64
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_keys import MemcacheKeyCodec


def test_compact_wire_format():
    digest = bytes(range(32))
    ordinary = "model@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@cache_family:default@{hash}"
    layerwise = "model@2@pp1@{hash}@0@pcp_size:2@pcp_rank:1"
    shards = {ordinary: 0, layerwise: 2**64 - 1}
    writer = MemcacheKeyCodec(shards)
    reader = MemcacheKeyCodec(dict(reversed(shards.items())))
    for template, shard_id in shards.items():
        logical_key = template.format(hash=digest.hex())
        stored_key = writer.encode(logical_key)
        assert stored_key == reader.encode(logical_key)
        assert stored_key[0] == "~" and len(stored_key.encode("ascii")) == 55
        assert base64.urlsafe_b64decode(stored_key[1:] + "==") == shard_id.to_bytes(8, "big") + digest

    assert writer.encode(ordinary.format(hash="ff" * 32)) != writer.encode(ordinary.format(hash=digest.hex()))


def test_unmapped_keys_keep_their_original_identity():
    codec = MemcacheKeyCodec({"model@{hash}@0": 1})
    digest = "ab" * 32
    for key in (
        f"model@{digest}@1",
        f"other-model@{digest}@0",
        f"model@{digest}@0@pcp_size:2@pcp_rank:0",
        f"model@partial@{digest}@0@0@16@0",
        f"model@{digest[:32]}@0",
        f"model@{digest.upper()}@0",
    ):
        assert codec.encode(key) == key


@pytest.mark.parametrize(
    "shards",
    [
        {"model@{hash}": -1},
        {"model@{hash}": 2**64},
        {"model@{hash}": True},
        {"model@{hash}@0": 7, "model@{hash}@1": 7},
        {"model": 0},
        {"model@{hash}suffix": 0},
        {"model@{hash}@{hash}": 0},
        {"model@" + "ab" * 32 + "@{hash}": 0},
    ],
)
def test_invalid_shard_map(shards):
    with pytest.raises(ValueError, match="memcache_key_shards"):
        MemcacheKeyCodec(shards)


def test_ssd_rewarm_uses_the_same_wire_key_for_query_and_read():
    backend = MemcacheBackend.__new__(MemcacheBackend)
    backend._lazy_init = False
    backend._store_initialized = True
    backend.store = MagicMock()
    backend.configure_key_shards({"model@{hash}@0": 0})
    store = backend.store
    ssd = SimpleNamespace(size=lambda: 64, type_list=lambda: [2], gva_list=lambda: [0])
    store.batch_get_key_info.side_effect = [[ssd], ["rewarmed"]]
    store.register_buffer.return_value = 0
    store.batch_get_into.return_value = [0]
    key = "model@" + "00" * 32 + "@0"
    with patch("torch.empty") as empty:
        empty.return_value.data_ptr.return_value = 100
        assert backend.batch_get_key_info([key], for_load=True) == ["rewarmed"]
    expected = ["~" + "A" * 54]
    assert [call.args[0] for call in store.batch_get_key_info.call_args_list] == [expected, expected]
    assert store.batch_get_into.call_args.args[0] == expected


def test_compact_keys_reach_all_store_operations():
    backend = MemcacheBackend.__new__(MemcacheBackend)
    backend._store_initialized = True
    backend._lazy_init = False
    backend.store = MagicMock()
    backend.configure_key_shards({"model@{hash}@1": 0})
    key = "model@" + "00" * 32 + "@1"
    expected = "~" + "A" * 54
    store = backend.store
    store.batch_put_from_layers.return_value = [0]
    store.batch_get_into_layers.return_value = [0]
    store.batch_get_into.return_value = [0]
    backend.put([key], [[1]], [[8]])
    backend.get([key], [[1]], [[8]])
    backend.batch_get_into_buffers([key], [1], [8])
    backend.exists([key])
    backend.batch_alloc([key], [8])
    backend.batch_write_finish([key], [0])
    backend.batch_add_lease([key])
    backend.batch_remove_lease([key])
    backend.batch_get_key_info([key])
    backend.put_from(key, 1, 8)
    for method in (
        store.batch_put_from_layers,
        store.batch_get_into_layers,
        store.batch_get_into,
        store.batch_is_exist,
        store.batch_alloc,
        store.batch_write_finish,
        store.batch_add_lease,
        store.batch_remove_lease,
        store.batch_get_key_info,
    ):
        assert method.call_args.args[0] == [expected]
    assert store.put_from.call_args.args[0] == expected
