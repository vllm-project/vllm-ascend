# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.kv_pool_keys import KVPoolKeyCodec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import LayerwiseKeyBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
    MemcacheBackend,
    make_full_key,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise import make_block_key
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import DSparkPrefixKeys
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import KeyMetadata, PoolKey

_DIGEST = bytes(range(32))
_DIGEST_HEX = _DIGEST.hex()
_COMPACT_FORMAT = "compact-template-sha256-128"


def _ordinary_key(model: str = "model", rank: int = 0, digest: str = _DIGEST_HEX) -> str:
    return PoolKey(
        KeyMetadata(model_name=model, head_or_tp_rank=rank, dcp_rank=0, pp_rank=0),
        digest,
    ).to_string()


def _layerwise_builder() -> LayerwiseKeyBuilder:
    def make_base_key(group: int, block_hash: str, rank: int, stage: int) -> str:
        return make_full_key("model", group, block_hash, rank, 2, stage, 2)

    return LayerwiseKeyBuilder(
        make_base_key,
        pp_size=2,
        pcp_size=2,
        pcp_sharded_group_ids={1},
        dcp_size=2,
        dcp_sharded_group_ids={0, 1},
        namespace="memcache-cp-v2:" + "42" * 32,
    )


def _expected_wire_key(prefix: str, suffix: str, digest: bytes = _DIGEST) -> str:
    hasher = hashlib.sha256(b"vllm-ascend:kv-pool-key-compaction:v1\0")
    for field in (prefix, suffix):
        encoded = field.encode("utf-8")
        hasher.update(len(encoded).to_bytes(8, "big"))
        hasher.update(encoded)
    payload = hasher.digest()[:16] + digest
    return "~" + base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")


@pytest.mark.parametrize(
    "logical_key,prefix,suffix",
    [
        (_ordinary_key(), _ordinary_key()[:-64], ""),
        (make_full_key("model", 0, _DIGEST_HEX, 0, 1), "model@", "@0"),
        (
            "model@2@pp1@" + _DIGEST_HEX + "@0@pcp_size:2@pcp_rank:1",
            "model@2@pp1@",
            "@0@pcp_size:2@pcp_rank:1",
        ),
    ],
)
def test_compact_wire_format_is_stable_across_instances(logical_key, prefix, suffix):
    writer = KVPoolKeyCodec()
    reader = KVPoolKeyCodec()
    expected = _expected_wire_key(prefix, suffix)

    assert writer.encode(logical_key) == expected
    assert reader.encode(logical_key) == expected
    assert len(expected.encode("ascii")) == 65
    assert base64.urlsafe_b64decode(expected[1:] + "==")[-32:] == _DIGEST


@pytest.mark.parametrize(
    "logical_key,expected",
    [
        (
            "model@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@cache_family:default@"
            "1e3a8f88b80dfb5d0699642df60d5fc3bedf56f94c319a0becafbeadf737ffc7",
            "~1huKbNS-LRBkLQYRon97SR46j4i4DftdBplkLfYNX8O-31b5TDGaC-yvvq33N__H",
        ),
        (
            "model@e75c74b4e52c4fbd83e2d61e75162992e3fce353c565c4803f835666c90489cf@0",
            "~1PMXzqspcY83ovMfPM08YOdcdLTlLE-9g-LWHnUWKZLj_ONTxWXEgD-DVmbJBInP",
        ),
    ],
)
def test_neutral_domain_wire_vectors_are_frozen(logical_key, expected):
    # Unlike _expected_wire_key(), these literals fail if the domain,
    # derivation, and encoding drift together.
    assert KVPoolKeyCodec().encode(logical_key) == expected


def test_only_physical_templates_are_recorded():
    codec = KVPoolKeyCodec()
    first = codec.encode(_ordinary_key())
    second = codec.encode(_ordinary_key(digest="ff" * 32))

    assert first != second
    assert len(codec._ids) == 1
    assert len(codec._shards) == 1

    codec.encode(_ordinary_key(rank=1))
    assert len(codec._ids) == 2


def test_real_layerwise_generators_cover_final_parallel_layouts():
    builder = _layerwise_builder()
    logical_keys = [
        *builder.make_hit_check_keys(0, _DIGEST_HEX, num_ranks=2),
        *builder.make_hit_check_keys(1, _DIGEST_HEX, num_ranks=2),
    ]
    writer = KVPoolKeyCodec()
    reader = KVPoolKeyCodec()

    wire_keys = [writer.encode(key) for key in logical_keys]
    reverse_discovery = [reader.encode(key) for key in reversed(logical_keys)]

    assert len(logical_keys) == 24
    assert all(len(key) == 65 for key in wire_keys)
    assert len(set(wire_keys)) == len(logical_keys)
    assert list(reversed(reverse_discovery)) == wire_keys
    assert len(writer._ids) == len(logical_keys)


@pytest.mark.parametrize(
    "logical_key,prefix,suffix",
    [
        (
            "model@" + _DIGEST_HEX + "@0@future_coordinate:1",
            "model@",
            "@0@future_coordinate:1",
        ),
        (
            "model@future_coordinate:1@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0"
            "@cache_role:kv@cache_family:default@" + _DIGEST_HEX,
            "model@future_coordinate:1@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@cache_family:default@",
            "",
        ),
    ],
)
def test_future_fields_use_the_hash_prefix_and_suffix_complement(logical_key, prefix, suffix):
    assert KVPoolKeyCodec().encode(logical_key) == _expected_wire_key(prefix, suffix)


def test_partial_ambiguous_and_noncanonical_keys_pass_through():
    builder = _layerwise_builder()
    dspark = DSparkPrefixKeys("ab" * 32, pp_size=1, tp_size=1).make_key(_DIGEST_HEX, tp_rank=0)
    keys = [
        builder.make_partial_key("model", "request", 0, 1, 16, 0, dcp_rank=0),
        builder.make_partial_key("model", _DIGEST_HEX, 0, 1, 16, 0, dcp_rank=0),
        dspark,
        make_block_key("model", "request_lastblock", 0),
        make_block_key("model", "offload_v1:scope:128:0", 0),
        _ordinary_key(digest=_DIGEST_HEX.upper()),
        _ordinary_key(digest=_DIGEST_HEX[:32]),
        "model@unknown@0",
    ]
    codec = KVPoolKeyCodec()

    assert [codec.encode(key) for key in keys] == keys
    assert not codec._ids


def test_observed_fingerprint_collision_fails_closed():
    codec = KVPoolKeyCodec()
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.kv_pool_keys"
    with patch(module + "._derive_shard_id", return_value=bytes(16)):
        codec.encode(_ordinary_key(model="model-a"))
        with pytest.raises(ValueError, match="fingerprint collision"):
            codec.encode(_ordinary_key(model="model-b"))


def test_concurrent_template_discovery_is_idempotent():
    codec = KVPoolKeyCodec()
    key = _ordinary_key()
    with ThreadPoolExecutor(max_workers=8) as executor:
        wire_keys = list(executor.map(codec.encode, [key] * 64))

    assert len(set(wire_keys)) == 1
    assert len(codec._ids) == 1
    assert len(codec._shards) == 1


@pytest.mark.parametrize("backend_class", [MemcacheBackend, MooncakeBackend])
def test_extra_config_format_switch_constructs_codec_only_for_compact_v1(backend_class):
    def config(extra_config):
        return SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra_config))

    compact = config({"kv_pool_key_format": _COMPACT_FORMAT})
    legacy = config({"kv_pool_key_format": "legacy"})

    assert isinstance(backend_class.bind_key_codec(compact), KVPoolKeyCodec)
    assert backend_class.bind_key_codec(legacy) is None
    assert backend_class.bind_key_codec(config({})) is None
    with pytest.raises(ValueError, match="kv_pool_key_format"):
        backend_class.bind_key_codec(config({"kv_pool_key_format": "compact"}))


def _backend_with_codec() -> MemcacheBackend:
    backend = MemcacheBackend.__new__(MemcacheBackend)
    backend._lazy_init = False
    backend._store_initialized = True
    backend._key_codec = KVPoolKeyCodec()
    backend.store = MagicMock()
    return backend


def test_compact_keys_reach_all_store_operations():
    backend = _backend_with_codec()
    key = _ordinary_key()
    expected = backend._key_codec.encode(key)
    store = backend.store
    store.batch_put_from_layers.return_value = [0]
    store.batch_get_into_layers.return_value = [0]
    store.batch_get_into.return_value = [0]

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import MemoryLocation

    backend.put([key], [[1]], [[8]])
    backend.get([key], [[1]], [[8]])
    assert backend.get([key], [[1]], [[8]], memory_location=MemoryLocation.HOST) == [0]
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


def test_compact_keys_reach_session_affinity_operations():
    backend = _backend_with_codec()
    key = _ordinary_key()
    expected = backend._key_codec.encode(key)
    store = backend.store
    store.batch_put_from_layers.return_value = [0]
    store.batch_alloc.return_value = [0]
    store.put_from.return_value = 0
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend"

    with (
        patch(module + "._session_placement_supported", True),
        patch(module + "._make_session_replicate_config", return_value=object()),
    ):
        backend.put([key], [[1]], [[8]], session_ids=["request"])
        backend.batch_alloc([key], [8], session_ids=["request"])
        backend.put_from(key, 1, 8, session_id="request")

    assert store.batch_put_from_layers.call_args.args[0] == [expected]
    assert store.batch_alloc.call_args.args[0] == [expected]
    assert store.put_from.call_args.args[0] == expected


@pytest.mark.parametrize(
    "method_name,args,store_method_name",
    [
        ("batch_get_into_buffers", ([_ordinary_key()], [1], [8]), "batch_get_into"),
        ("put_from", (_ordinary_key(), 1, 8), "put_from"),
    ],
)
def test_backend_does_not_swallow_fingerprint_collisions(method_name, args, store_method_name):
    backend = _backend_with_codec()
    with (
        patch.object(backend._key_codec, "encode", side_effect=ValueError("fingerprint collision")),
        pytest.raises(ValueError, match="fingerprint collision"),
    ):
        getattr(backend, method_name)(*args)
    getattr(backend.store, store_method_name).assert_not_called()
