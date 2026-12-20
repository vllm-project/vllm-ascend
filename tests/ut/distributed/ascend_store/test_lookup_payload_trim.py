# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU tests for Issue #14145 lookup payload trimming."""

from __future__ import annotations

import dataclasses
import inspect
import logging
import math
import tempfile
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm.envs as envs
import zmq
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
# isort: on

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import (
    coordinator,
    metadata,
    pool_scheduler,
    pool_worker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker as layerwise_pool_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import (
    LOOKUP_MSG,
    LOOKUP_MSG_V2,
    RESP_ERR,
    LookupKeyClient,
    LookupKeyServer,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import KeyMetadata, PoolKey, get_block_hashes
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.token_database import ChunkedTokenDatabase


class ByteStore:
    requires_exists_before_put = True

    def __init__(self, keys=()):
        self.values = dict.fromkeys(keys, b"value")

    def exists(self, keys):
        return [int(key in self.values) for key in keys]


class RecordingSocket:
    """Delegate to the real REQ socket while recording multipart wire bytes."""

    def __init__(self, socket):
        self.socket = socket
        self.frames = []

    def send_multipart(self, frames, copy=False):
        self.frames = [bytes(frame) for frame in frames]
        return self.socket.send_multipart(frames, copy=copy)

    def recv_multipart(self):
        return self.socket.recv_multipart()

    def send(self, frame):
        return self.socket.send(frame)

    def recv(self):
        return self.socket.recv()

    def close(self, linger=None):
        return self.socket.close(linger=linger)

    @property
    def wire_bytes(self):
        return sum(map(len, self.frames))


def make_hashes(count):
    return [BlockHash(index.to_bytes(32, "big")) for index in range(1, count + 1)]


@pytest.fixture(autouse=True)
def short_rpc_base_path(monkeypatch):
    # pytest's default tmp_path can exceed macOS's 103-byte sun_path limit.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="zl-") as directory:
        monkeypatch.setattr(envs, "VLLM_RPC_BASE_PATH", directory)
        yield


def make_config(_tmp_path, _monkeypatch):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_index=0),
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={}),
        num_hash_lookahead_tokens=0,
    )


def attention_group(block_size=16):
    return KVCacheGroupSpec(
        [f"attention-{block_size}"],
        FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32),
    )


def mamba_group(block_size=32):
    return KVCacheGroupSpec(
        [f"mamba-{block_size}"],
        LegacyMambaSpec(
            block_size=block_size,
            shapes=((2,),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
        ),
    )


def make_coordinator(groups, partial=True, hash_block_size=4):
    # Specs in these tests have one distinct layout per group.
    block_sizes = [next(iter(group.kv_cache_specs.values())).block_size for group in groups]
    return coordinator.AscendStoreCoordinator(
        groups,
        math.lcm(*block_sizes),
        hash_block_size,
        group_block_sizes=block_sizes,
        group_cache_families=["default"] * len(groups),
        enable_partial_hash_hits=partial,
    )


def make_worker(groups, hashes, token_len, *, partial=True, use_coordinator=True, hash_block_size=4):
    block_sizes = [next(iter(group.kv_cache_specs.values())).block_size for group in groups]
    coord = make_coordinator(groups, partial, hash_block_size) if use_coordinator else None
    db = ChunkedTokenDatabase(
        [KeyMetadata("model", 0, 0, 0, group_id) for group_id in range(len(groups))],
        block_sizes,
        None,
        hash_block_size=hash_block_size,
    )
    db.cache_coordinator = coord
    if coord is not None and partial:
        keys = [db._get_key_prefix(group_id) + h.hex() for group_id in range(len(groups)) for h in hashes]
    else:
        keys = [
            key
            for group_id in range(len(groups))
            for _, _, key, _ in db.process_token_key_strings(token_len, hashes, kv_cache_group_id=group_id)
        ]
    worker = object.__new__(KVPoolWorker)
    worker.cache_coordinator = coord
    worker.token_database = db
    worker.m_store = ByteStore(keys)
    worker.num_kv_cache_groups = len(groups)
    worker.grouped_block_size = block_sizes
    worker.group_uses_align_state = [False] * len(groups)
    worker.cache_transfer_granularity = math.lcm(*block_sizes)
    worker.hash_block_size = hash_block_size
    worker.max_model_len = max(token_len, 1)
    worker._expand_lookup_keys_by_rank = lambda keys, group_id: list(keys)
    worker._expand_lookup_key_variants = lambda key, group_id, include_all_ranks: [key]
    return worker


def make_scheduler(worker, config, client, *, partial=True):
    scheduler = object.__new__(KVPoolScheduler)
    scheduler.vllm_config = config
    scheduler.client = client
    scheduler._failed_external_load_req_ids = set()
    scheduler.enable_lookup = True
    scheduler.enable_partial_hash_hits = partial
    scheduler._discard_partial_chunks = False
    scheduler.num_hash_lookahead_tokens = 0
    scheduler.cacheable_group_ids = list(range(worker.num_kv_cache_groups))
    scheduler.kv_cache_group_ids = list(range(worker.num_kv_cache_groups))
    scheduler.original_block_size = list(worker.grouped_block_size)
    scheduler.cache_transfer_granularity = worker.cache_transfer_granularity
    scheduler.hash_block_size = worker.hash_block_size
    scheduler.lcm_block_size = worker.cache_transfer_granularity
    scheduler.load_async = False
    scheduler.use_layerwise = False
    scheduler.use_eagle = False
    scheduler.load_specs = {}
    scheduler._process_hit_without_alloc = lambda _: False
    return scheduler


@contextmanager
def running_rpc(worker, config):
    server = LookupKeyServer(worker, config)
    client = LookupKeyClient(config)
    client.socket.setsockopt(zmq.RCVTIMEO, 5000)
    recorder = RecordingSocket(client.socket)
    client.socket = recorder
    try:
        yield client, recorder
    finally:
        client.close()
        server.close()


@contextmanager
def raw_req(config):
    ctx = zmq.Context()
    socket = ctx.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, 5000)
    socket.connect(f"ipc://{envs.VLLM_RPC_BASE_PATH}/lookup_rpc_port_0_dp_rank0")
    try:
        yield socket
    finally:
        socket.close(linger=0)
        ctx.term()


def v2_frames(
    token_len,
    hashes,
    hbm_hit_tokens,
    hash_block_size=4,
    group_ids=(0,),
    logical_hash_count=None,
):
    encoder = MsgpackEncoder()
    if logical_hash_count is None:
        logical_hash_count = token_len // hash_block_size
    return [
        LOOKUP_MSG_V2,
        token_len.to_bytes(4, "big"),
        *encoder.encode(list(group_ids)),
        hbm_hit_tokens.to_bytes(4, "big"),
        hash_block_size.to_bytes(4, "big"),
        logical_hash_count.to_bytes(4, "big"),
        *encoder.encode([h.hex() for h in hashes]),
    ]


def decode_hash_frames(frames):
    return MsgpackDecoder(list[str]).decode([frames[-1]])


def _construct_with_values(factory, values):
    """Bind known constructor arguments by name; Mock any other required ones."""
    kwargs = {}
    for name, parameter in inspect.signature(factory).parameters.items():
        if name == "self":
            continue
        if parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            continue
        if name in values:
            kwargs[name] = values[name]
        elif parameter.default is inspect.Parameter.empty:
            kwargs[name] = Mock()
    return factory(**kwargs)


def test_zero_hbm_uses_legacy_protocol_with_complete_hashes(tmp_path, monkeypatch):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(16)
    worker = make_worker([attention_group()], hashes, 64)
    with running_rpc(worker, config) as (client, recorder):
        result = client.lookup(64, hashes, [0], hbm_hit_tokens=0, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG
        assert len(recorder.frames) == 5
        assert decode_hash_frames(recorder.frames) == [h.hex() for h in hashes]
        assert result.hit_length == 64 - worker.hash_block_size


def test_full_hbm_scheduler_short_circuits_without_zmq(tmp_path, monkeypatch):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(24)
    worker = make_worker([attention_group()], hashes, 96, use_coordinator=False)
    client = Mock(closed=False)
    scheduler = make_scheduler(worker, config, client, partial=False)
    request = SimpleNamespace(request_id="full-hbm", prompt_token_ids=list(range(96)), block_hashes=hashes)
    assert scheduler._lookup_external_hit_tokens(request, num_computed_tokens=96) is None
    client.lookup.assert_not_called()


def test_full_hbm_direct_v2_sends_empty_suffix_and_restores_logical_view(tmp_path, monkeypatch):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(24)
    # The non-coordinator fallback retains the complete local block hit.
    worker = make_worker([attention_group()], hashes, 96, use_coordinator=False)
    with running_rpc(worker, config) as (client, recorder):
        result = client.lookup(96, hashes, [0], hbm_hit_tokens=96, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert len(recorder.frames) == 7
        assert decode_hash_frames(recorder.frames) == []
        assert result.hit_length == 96
        assert result.tail_key_boundaries == ()


@pytest.mark.parametrize("hbm_hit_tokens", [64, 80])
@pytest.mark.parametrize("partial", [True, False])
def test_partial_prefix_payload_and_result_are_identical(tmp_path, monkeypatch, hbm_hit_tokens, partial):
    config = make_config(tmp_path, monkeypatch)
    token_len = 240
    hashes = make_hashes(token_len // 4)
    worker = make_worker([attention_group()], hashes, token_len, partial=partial)
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0], hbm_hit_tokens=0, hash_block_size=0)
        full_bytes = recorder.wire_bytes

        trimmed = client.lookup(token_len, hashes, [0], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert len(recorder.frames) == 7
        expected_suffix = token_len // 4 - hbm_hit_tokens // 4
        sent_hashes = decode_hash_frames(recorder.frames)
        assert len(sent_hashes) == expected_suffix
        assert sent_hashes == [h.hex() for h in hashes[hbm_hit_tokens // 4 :]]
        assert recorder.wire_bytes < full_bytes
        assert trimmed == full


@pytest.mark.parametrize("use_coordinator", [True, False])
@pytest.mark.parametrize("hbm_hit_tokens", [64, 80])
def test_heterogeneous_groups_preserve_hit_boundaries_and_load_spec(
    tmp_path, monkeypatch, use_coordinator, hbm_hit_tokens
):
    config = make_config(tmp_path, monkeypatch)
    token_len = 256
    hashes = make_hashes(token_len // 4)
    groups = [attention_group(16), mamba_group(32)]
    worker = make_worker(groups, hashes, token_len, use_coordinator=use_coordinator)
    with running_rpc(worker, config) as (client, _):
        full = client.lookup(token_len, hashes, [0, 1], hbm_hit_tokens=0, hash_block_size=0)
        trimmed = client.lookup(token_len, hashes, [0, 1], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=4)
        assert trimmed == full

        scheduler = make_scheduler(worker, config, client)
        request = SimpleNamespace(
            request_id="heterogeneous",
            num_tokens=token_len,
            prompt_token_ids=list(range(token_len)),
            block_hashes=hashes,
        )
        full_plan = scheduler.get_num_new_matched_tokens(request, 0)
        full_spec = scheduler.load_specs.pop(request.request_id)
        scheduler.client = Mock(closed=False, lookup=Mock(return_value=full))
        trimmed_plan = scheduler.get_num_new_matched_tokens(request, hbm_hit_tokens)
        trimmed_spec = scheduler.load_specs[request.request_id]
        assert trimmed_plan[1] == full_plan[1]
        assert trimmed_plan[0] + hbm_hit_tokens == full_plan[0]
        assert trimmed_spec.kvpool_cached_tokens == full_spec.kvpool_cached_tokens
        assert trimmed_spec.vllm_cached_tokens == hbm_hit_tokens
        assert trimmed_spec.tail_key_boundaries == full_spec.tail_key_boundaries
        assert (
            trimmed_spec.can_load,
            trimmed_spec.kvpool_store_skip_tokens,
            trimmed_spec.token_len,
            trimmed_spec.layerwise_previous_step,
        ) == (
            full_spec.can_load,
            full_spec.kvpool_store_skip_tokens,
            full_spec.token_len,
            full_spec.layerwise_previous_step,
        )


def test_empty_group_list_retains_single_group_default(tmp_path, monkeypatch):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(16)
    worker = make_worker([attention_group()], hashes, 64)
    with running_rpc(worker, config) as (client, _):
        full = client.lookup(64, hashes, [], hbm_hit_tokens=0, hash_block_size=0)
        trimmed = client.lookup(64, hashes, [], hbm_hit_tokens=32, hash_block_size=4)
        assert trimmed == full


@pytest.mark.parametrize(
    ("token_len", "hbm", "hash_size", "hashes", "exception"),
    [
        (64, -1, 4, make_hashes(16), ValueError),
        (64, 65, 4, make_hashes(16), ValueError),
        (64, True, 4, make_hashes(16), TypeError),
        (64, 1 << 32, 4, make_hashes(16), ValueError),
        (64, 32, -4, make_hashes(16), ValueError),
        (-1, 0, 4, make_hashes(16), ValueError),
        (64, 32, True, make_hashes(16), TypeError),
    ],
)
def test_client_rejects_invalid_lookup_before_sending(token_len, hbm, hash_size, hashes, exception):
    client = object.__new__(LookupKeyClient)
    client.encoder = MsgpackEncoder()
    client.decoder = MsgpackDecoder(tuple[int, tuple[metadata.TailKeyBoundary, ...]])
    client.socket = Mock()
    client._closed = False
    with pytest.raises(exception):
        client.lookup(token_len, hashes, hbm_hit_tokens=hbm, hash_block_size=hash_size)
    client.socket.send_multipart.assert_not_called()


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "integer",
        "zero",
        "hbm",
        "few",
        "many",
        "short_suffix",
        "msgpack",
        "logical_count_overflow",
        "logical_count_width",
    ],
)
def test_server_rejects_malformed_v2_without_crashing(tmp_path, monkeypatch, kind):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(24)
    worker = make_worker([attention_group()], hashes, 96, use_coordinator=False)
    frames = v2_frames(96, hashes[16:], 64)
    if kind == "missing":
        frames = frames[:4]
    elif kind == "integer":
        frames[1] = b"\x00\x00\x00"
    elif kind == "zero":
        frames[4] = b"\x00\x00\x00\x00"
    elif kind == "hbm":
        frames[3] = (97).to_bytes(4, "big")
    elif kind == "few":
        frames = frames[:6]
    elif kind == "many":
        frames = frames + [b"extra"]
    elif kind == "short_suffix":
        frames = v2_frames(96, hashes[16:18], 64)
    elif kind == "logical_count_overflow":
        frames[5] = (25).to_bytes(4, "big")
    elif kind == "logical_count_width":
        frames[5] = b"\x00\x00\x01"
    else:
        frames[2] = b"\xc1"

    with running_rpc(worker, config), raw_req(config) as socket:
        socket.send_multipart(frames)
        assert socket.recv_multipart() == [RESP_ERR]
        # The REP loop remains alive and can process the next request.
        socket.send_multipart(v2_frames(96, hashes, 0))
        response = socket.recv_multipart()
        assert response != [RESP_ERR]


def test_v2_client_handles_legacy_error_response_safely(tmp_path, monkeypatch, caplog):
    config = make_config(tmp_path, monkeypatch)
    caplog.set_level(logging.DEBUG)
    ctx = zmq.Context()
    server = ctx.socket(zmq.REP)
    server.bind(f"ipc://{envs.VLLM_RPC_BASE_PATH}/lookup_rpc_port_0_dp_rank0")
    errors = []

    def serve():
        try:
            server.recv_multipart()
            server.send_multipart([RESP_ERR])
        except Exception as exc:  # pragma: no cover - defensive thread report
            errors.append(exc)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    client = LookupKeyClient(config)
    unique_hash = bytes.fromhex("deadbeef" * 8)
    try:
        result = client.lookup(64, [unique_hash] * 16, hbm_hit_tokens=32, hash_block_size=4)
        assert result == metadata.StoreLookupResult(0)
        assert client.closed
    finally:
        client.close()
        thread.join(timeout=5)
        server.close(linger=0)
        ctx.term()
    assert not errors
    assert unique_hash.hex() not in caplog.text


@pytest.mark.parametrize("partial", [True, False])
def test_v2_logs_never_contain_hash_payloads(tmp_path, monkeypatch, caplog, partial):
    config = make_config(tmp_path, monkeypatch)
    caplog.set_level(logging.DEBUG)
    unique_hash = BlockHash(bytes.fromhex("deadbeef" * 8))
    hashes = make_hashes(16)
    # H=16, B=4 omits hashes[:4]; index 5 stays inside the transmitted suffix
    # so the sentinel really crosses the ZMQ wire and the worker lookup.
    hashes[5] = unique_hash
    worker = make_worker([attention_group()], hashes, 64, partial=partial, use_coordinator=True)
    with running_rpc(worker, config) as (client, recorder):
        result = client.lookup(64, hashes, hbm_hit_tokens=16, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        sent_hashes = decode_hash_frames(recorder.frames)
        assert unique_hash.hex() in sent_hashes
        assert result.hit_length > 0
        with raw_req(config) as socket:
            # Malformed V2: suffix length 11 instead of the required 12.
            socket.send_multipart(v2_frames(64, hashes[4:15], 16))
            assert socket.recv_multipart() == [RESP_ERR]
    assert unique_hash.hex() not in caplog.text


@pytest.mark.parametrize(("token_len", "hbm_hit_tokens"), [(16_384, 12_288), (65_536, 49_152)])
def test_long_prompt_real_zmq_payload_shrinks_with_identical_result(tmp_path, monkeypatch, token_len, hbm_hit_tokens):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(token_len // 4)
    worker = make_worker([attention_group()], hashes, token_len)
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0], hbm_hit_tokens=0, hash_block_size=0)
        full_bytes = recorder.wire_bytes
        full_hashes = decode_hash_frames(recorder.frames)

        trimmed = client.lookup(token_len, hashes, [0], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=4)
        assert trimmed == full
        assert trimmed.hit_length == token_len - worker.hash_block_size
        assert len(recorder.frames) == 7
        expected_suffix = token_len // 4 - hbm_hit_tokens // 4
        trimmed_hashes = decode_hash_frames(recorder.frames)
        assert len(trimmed_hashes) == expected_suffix
        assert trimmed_hashes == [h.hex() for h in hashes[hbm_hit_tokens // 4 :]]
        assert len(trimmed_hashes) < len(full_hashes) // 2
        assert recorder.wire_bytes < full_bytes * 0.30


@pytest.mark.parametrize("partial", [True, False])
@pytest.mark.parametrize("use_coordinator", [True, False])
@pytest.mark.parametrize(("hbm_hit_tokens", "terminal_index"), [(32, 3), (100, 7)])
def test_unaligned_hbm_boundary_keeps_cross_group_terminal_hash(
    tmp_path, monkeypatch, hbm_hit_tokens, terminal_index, use_coordinator, partial
):
    # G=64, B=16: H=32 omits 2 hashes (group [0,64) terminal index 3 survives);
    # H=100 is unaligned (100 % 16 == 4) and omits 6 hashes, so the group
    # [64,128) terminal hash at index 7 must remain in the transmitted suffix.
    config = make_config(tmp_path, monkeypatch)
    token_len = 256
    hash_block_size = 16
    hashes = make_hashes(token_len // hash_block_size)
    worker = make_worker(
        [attention_group(64)],
        hashes,
        token_len,
        partial=partial,
        use_coordinator=use_coordinator,
        hash_block_size=hash_block_size,
    )
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0], hbm_hit_tokens=0, hash_block_size=0)
        trimmed = client.lookup(token_len, hashes, [0], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=hash_block_size)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        sent_hashes = decode_hash_frames(recorder.frames)
        assert sent_hashes == [h.hex() for h in hashes[hbm_hit_tokens // hash_block_size :]]
        assert hashes[terminal_index].hex() in sent_hashes
        assert trimmed == full
        assert trimmed.hit_length == full.hit_length
        assert trimmed.tail_key_boundaries == full.tail_key_boundaries


def test_non_integer_ratio_pool_keys_raises_value_error():
    with pytest.raises(ValueError) as excinfo:
        get_block_hashes(make_hashes(8), 24, 16)
    assert type(excinfo.value) is ValueError


def test_non_integer_ratio_coordinator_raises_value_error():
    with pytest.raises(ValueError) as excinfo:
        coordinator.AscendStoreCoordinator(
            [attention_group()],
            48,
            16,
            group_block_sizes=[24],
            group_cache_families=["default"],
        )
    assert type(excinfo.value) is ValueError


def test_non_integer_ratio_scheduler_init_raises_value_error(monkeypatch):
    groups = [attention_group()]
    monkeypatch.setattr(pool_scheduler, "infer_group_block_sizes", lambda *args, **kwargs: [24])
    monkeypatch.setattr(pool_scheduler, "infer_cacheable_group_ids", lambda *args, **kwargs: [0])
    monkeypatch.setattr(
        pool_scheduler,
        "get_group_layout",
        lambda group: next(iter(group.kv_cache_specs.values())),
        raising=False,
    )
    monkeypatch.setattr(pool_scheduler, "LookupKeyClient", Mock(), raising=False)
    monkeypatch.setattr(
        pool_scheduler,
        "resolve_backend",
        lambda extra_config: ("dummy", Mock()),
        raising=False,
    )
    monkeypatch.setattr(pool_scheduler, "uses_hybrid_kv_cache", lambda *args, **kwargs: False, raising=False)
    monkeypatch.setattr(
        pool_scheduler,
        "infer_group_cache_families",
        lambda *args, **kwargs: ["default"],
        raising=False,
    )
    monkeypatch.setattr(
        pool_scheduler.BaseKVPoolScheduler,
        "_infer_mamba_groups",
        lambda self: [],
        raising=False,
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_index=0,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        kv_transfer_config=SimpleNamespace(kv_role="kv_both", kv_connector_extra_config={}),
        kv_events_config=None,
        scheduler_config=SimpleNamespace(),
        cache_config=SimpleNamespace(block_size=24, prefix_cache_retention_interval=None),
        model_config=SimpleNamespace(hf_text_config=None, hf_config=None),
        speculative_config=None,
        num_hash_lookahead_tokens=0,
    )
    kv_cache_config = SimpleNamespace(hash_block_size=16, kv_cache_groups=groups, cache_hit_alignment_tokens=16)
    values = {
        "vllm_config": vllm_config,
        "kv_cache_config": kv_cache_config,
        "kv_cache_groups": groups,
        "kv_cache_group_specs": groups,
        "use_layerwise": False,
    }
    with pytest.raises(ValueError) as excinfo:
        _construct_with_values(KVPoolScheduler, values)
    assert type(excinfo.value) is ValueError


def test_non_integer_ratio_worker_init_raises_value_error(monkeypatch):
    groups = [attention_group()]
    monkeypatch.setattr(pool_worker, "infer_group_block_sizes", lambda *args, **kwargs: [24])
    monkeypatch.setattr(pool_worker, "infer_cacheable_group_ids", lambda *args, **kwargs: [0])
    worker = object.__new__(KVPoolWorker)
    worker.dcp_size = 1
    worker._compute_use_hybrid = lambda *args, **kwargs: False
    worker._uses_mamba_kv_cache = lambda *args, **kwargs: False
    vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_both"),
        speculative_config=None,
        num_hash_lookahead_tokens=0,
        cache_config=SimpleNamespace(block_size=24),
    )
    kv_cache_config = SimpleNamespace(kv_cache_groups=groups, hash_block_size=16)
    with pytest.raises(ValueError) as excinfo:
        worker._init_kv_transfer_config(vllm_config, {}, False, kv_cache_config)
    assert type(excinfo.value) is ValueError


@pytest.mark.parametrize("use_coordinator", [True, False])
@pytest.mark.parametrize("scenario", ["no_cacheable_groups", "empty_lookup_keys"])
def test_empty_kv_groups_with_hbm_prefix_do_not_crash(tmp_path, monkeypatch, use_coordinator, scenario):
    config = make_config(tmp_path, monkeypatch)
    token_len = 128
    hbm_hit_tokens = 32
    hashes = make_hashes(token_len // 4)
    worker = make_worker([attention_group()], hashes, token_len, use_coordinator=use_coordinator)
    if scenario == "no_cacheable_groups":
        if worker.cache_coordinator is not None:
            worker.cache_coordinator.cacheable_group_ids = []
    else:
        worker._build_lookup_keys = lambda *args, **kwargs: ([], [], [])
        if worker.cache_coordinator is not None:
            # Make the coordinator decline so the empty-key fallback is exercised.
            worker._lookup_with_coordinator = lambda *args, **kwargs: None
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=0)
        trimmed = client.lookup(token_len, hashes, [0], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert decode_hash_frames(recorder.frames) == [h.hex() for h in hashes[hbm_hit_tokens // 4 :]]
        assert trimmed == full
        if scenario == "no_cacheable_groups" and use_coordinator:
            # B3: no cacheable groups must short-circuit to zero, never fall back.
            assert trimmed == metadata.StoreLookupResult(0)
        elif scenario == "empty_lookup_keys":
            # Only the aligned local HBM prefix remains recoverable.
            assert trimmed.hit_length == hbm_hit_tokens
        else:
            assert 0 <= trimmed.hit_length <= token_len


@pytest.mark.parametrize("frame_hash_block_size", [8, 32])
def test_server_rejects_hash_block_size_mismatch(tmp_path, monkeypatch, caplog, frame_hash_block_size):
    config = make_config(tmp_path, monkeypatch)
    caplog.set_level(logging.DEBUG)
    token_len = 64
    hashes = [BlockHash((0xC0FFEE00 + index).to_bytes(32, "big")) for index in range(16)]
    worker = make_worker([attention_group(16)], hashes, token_len, hash_block_size=16)
    omitted = 16 // frame_hash_block_size
    num_hashes = token_len // frame_hash_block_size
    frames = v2_frames(token_len, hashes[omitted:num_hashes], 16, hash_block_size=frame_hash_block_size)
    with running_rpc(worker, config), raw_req(config) as socket:
        socket.send_multipart(frames)
        assert socket.recv_multipart() == [RESP_ERR]
        # The REP loop survives and still serves a matching-granularity request.
        socket.send_multipart(v2_frames(token_len, hashes[1:4], 16, hash_block_size=16))
        response = socket.recv_multipart()
        assert response != [RESP_ERR]
        hit_length, _ = MsgpackDecoder(tuple[int, tuple[metadata.TailKeyBoundary, ...]]).decode(response)
        assert hit_length > 0
    for block_hash in hashes:
        assert block_hash.hex() not in caplog.text


@pytest.mark.parametrize("partial", [True, False])
@pytest.mark.parametrize("use_coordinator", [True, False])
def test_full_hbm_direct_v2_coordinator_and_fallback_match_full_payload(
    tmp_path, monkeypatch, use_coordinator, partial
):
    config = make_config(tmp_path, monkeypatch)
    token_len = 96
    hashes = make_hashes(token_len // 4)
    worker = make_worker([attention_group()], hashes, token_len, partial=partial, use_coordinator=use_coordinator)
    exists_spy = Mock(wraps=worker.m_store.exists)
    worker.m_store.exists = exists_spy
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0], hbm_hit_tokens=token_len, hash_block_size=0)
        trimmed = client.lookup(token_len, hashes, [0], hbm_hit_tokens=token_len, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert len(recorder.frames) == 7
        assert decode_hash_frames(recorder.frames) == []
        assert trimmed == full
        if use_coordinator and partial:
            # B2: Core arbitrates the full HBM hit and keeps the last hash
            # block for recomputation; no external exists query is needed.
            assert trimmed.hit_length == token_len - worker.hash_block_size
            exists_spy.assert_not_called()
        else:
            assert trimmed.hit_length == token_len
        assert trimmed.tail_key_boundaries == ()


@pytest.mark.parametrize("use_coordinator", [True, False])
@pytest.mark.parametrize("hbm_hit_tokens", [32, 100])
def test_heterogeneous_missing_external_keys_match_full_payload(tmp_path, monkeypatch, use_coordinator, hbm_hit_tokens):
    config = make_config(tmp_path, monkeypatch)
    token_len = 256
    hash_block_size = 16
    hashes = make_hashes(token_len // hash_block_size)
    groups = [attention_group(16), mamba_group(64)]
    worker = make_worker(groups, hashes, token_len, use_coordinator=use_coordinator, hash_block_size=hash_block_size)
    # External store only holds a prefix of the later chunks: attention up to
    # token 160, mamba up to token 128, so missing keys truncate the hit early.
    db = worker.token_database
    partial_coordinator = worker.cache_coordinator is not None and worker.cache_coordinator.enable_partial_hash_hits
    keys = []
    for group_id, keep_tokens in enumerate((160, 128)):
        if partial_coordinator:
            keys.extend(db._get_key_prefix(group_id) + h.hex() for h in hashes[: keep_tokens // hash_block_size])
        else:
            keys.extend(
                key for _, _, key, _ in db.process_token_key_strings(keep_tokens, hashes, kv_cache_group_id=group_id)
            )
    worker.m_store = ByteStore(keys)
    with running_rpc(worker, config) as (client, _):
        full = client.lookup(token_len, hashes, [0, 1], hbm_hit_tokens=0, hash_block_size=0)
        assert 0 < full.hit_length < token_len
        trimmed = client.lookup(
            token_len, hashes, [0, 1], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=hash_block_size
        )
        assert trimmed == full
        assert trimmed.hit_length == full.hit_length
        assert trimmed.tail_key_boundaries == full.tail_key_boundaries

        scheduler = make_scheduler(worker, config, client)
        request = SimpleNamespace(
            request_id="heterogeneous-missing",
            num_tokens=token_len,
            prompt_token_ids=list(range(token_len)),
            block_hashes=hashes,
        )
        full_plan = scheduler.get_num_new_matched_tokens(request, 0)
        full_spec = scheduler.load_specs.pop(request.request_id)
        scheduler.client = Mock(closed=False, lookup=Mock(return_value=trimmed))
        trimmed_plan = scheduler.get_num_new_matched_tokens(request, hbm_hit_tokens)
        trimmed_spec = scheduler.load_specs[request.request_id]
        assert trimmed_plan[1] == full_plan[1]
        assert trimmed_plan[0] + hbm_hit_tokens == full_plan[0]
        for field in dataclasses.fields(full_spec):
            if field.name == "vllm_cached_tokens":
                assert getattr(trimmed_spec, field.name) == hbm_hit_tokens
            else:
                assert getattr(trimmed_spec, field.name) == getattr(full_spec, field.name)


def test_server_handler_always_disables_layerwise(tmp_path, monkeypatch):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(16)
    worker = make_worker([attention_group()], hashes, 64)
    recorded = []
    original = worker.lookup_scheduler

    def spy(token_len, block_hashes, kv_cache_group_ids=None, **kwargs):
        recorded.append(kwargs.get("use_layerwise"))
        return original(token_len, block_hashes, kv_cache_group_ids, **kwargs)

    worker.lookup_scheduler = spy
    with running_rpc(worker, config) as (client, _):
        client.lookup(64, hashes, [0], hbm_hit_tokens=0, hash_block_size=0)
        client.lookup(64, hashes, [0], hbm_hit_tokens=16, hash_block_size=4)
        with raw_req(config) as socket:
            socket.send_multipart(v2_frames(64, hashes[4:], 16))
            assert socket.recv_multipart() != [RESP_ERR]
    assert recorded == [False, False, False]


def test_layerwise_build_lookup_keys_supports_optional_mask_num():
    owner = next(
        obj
        for obj in vars(layerwise_pool_worker).values()
        if isinstance(obj, type)
        and obj.__module__ == layerwise_pool_worker.__name__
        and "_build_lookup_keys" in obj.__dict__
    )
    assert inspect.signature(owner._build_lookup_keys).parameters["mask_num"].default == 0

    worker = object.__new__(owner)
    worker.num_layers = 2
    pool_key = PoolKey(KeyMetadata("model", 0, 0, 0, 0), make_hashes(1)[0].hex())
    db = Mock()
    db.process_tokens.return_value = [(16, 32, pool_key)]
    worker.token_database = db
    hashes = make_hashes(16)

    keys, starts, ends = worker._build_lookup_keys(64, hashes, 0)
    db.process_tokens.assert_called_once_with(64, hashes, mask_num=0, kv_cache_group_id=0)
    assert len(keys) == worker.num_layers
    assert starts == [16]
    assert ends == [32]

    db.process_tokens.reset_mock()
    db.process_tokens.return_value = [(48, 64, pool_key)]
    keys, starts, ends = worker._build_lookup_keys(64, hashes, 0, mask_num=32)
    db.process_tokens.assert_called_once_with(64, hashes, mask_num=32, kv_cache_group_id=0)
    assert len(keys) == worker.num_layers
    assert starts == [48]
    assert ends == [64]


@pytest.mark.parametrize("group_sizes", [(16, 32), (16, 64)])
@pytest.mark.parametrize("hbm_hit_tokens", [48, 80, 100])
@pytest.mark.parametrize("external", ["all_miss", "partial_hit"])
def test_non_coordinator_heterogeneous_local_alignment_intersection(
    tmp_path, monkeypatch, group_sizes, hbm_hit_tokens, external
):
    # B1: with the coordinator disabled, unaligned HBM prefixes must still
    # yield the transfer-aligned local intersection instead of collapsing to 0.
    config = make_config(tmp_path, monkeypatch)
    token_len = 256
    hash_block_size = 4
    hashes = make_hashes(token_len // hash_block_size)
    groups = [attention_group(group_sizes[0]), mamba_group(group_sizes[1])]
    worker = make_worker(groups, hashes, token_len, use_coordinator=False)
    keys = []
    if external == "partial_hit":
        # Attention persists up to token 160, mamba up to token 128.
        for group_id, keep_tokens in enumerate((160, 128)):
            keys.extend(
                key
                for _, _, key, _ in worker.token_database.process_token_key_strings(
                    keep_tokens, hashes, kv_cache_group_id=group_id
                )
            )
    worker.m_store = ByteStore(keys)
    granularity = math.lcm(*group_sizes)
    if external == "all_miss":
        expected = min(hbm_hit_tokens // size * size // granularity * granularity for size in group_sizes)
    else:
        expected = 128
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0, 1], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=0)
        trimmed = client.lookup(
            token_len, hashes, [0, 1], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=hash_block_size
        )
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert decode_hash_frames(recorder.frames) == [h.hex() for h in hashes[hbm_hit_tokens // hash_block_size :]]
        assert trimmed == full
        assert trimmed.hit_length == expected


@pytest.mark.parametrize(
    ("group_sizes", "mamba_hit_ends", "expected"),
    [((16, 32), (64, 160), 160), ((16, 64), (128, 256), 128)],
)
@pytest.mark.parametrize("hbm_hit_tokens", [48, 80, 100])
def test_non_coordinator_mamba_align_state_discontinuous_intersection(
    tmp_path, monkeypatch, group_sizes, mamba_hit_ends, expected, hbm_hit_tokens
):
    # B1: align-state mamba groups collect discontinuous external hits; the
    # final intersection must keep the later common boundary, not truncate at
    # the first missing mamba chunk.
    config = make_config(tmp_path, monkeypatch)
    token_len = 256
    hash_block_size = 4
    hashes = make_hashes(token_len // hash_block_size)
    groups = [attention_group(group_sizes[0]), mamba_group(group_sizes[1])]
    worker = make_worker(groups, hashes, token_len, use_coordinator=False)
    worker.group_uses_align_state = [False, True]
    keys = []
    for group_id in range(len(groups)):
        for _, end, key, _ in worker.token_database.process_token_key_strings(
            token_len, hashes, kv_cache_group_id=group_id
        ):
            if (group_id == 0 and end <= 160) or (group_id == 1 and end in mamba_hit_ends):
                keys.append(key)
    worker.m_store = ByteStore(keys)
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0, 1], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=0)
        trimmed = client.lookup(
            token_len, hashes, [0, 1], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=hash_block_size
        )
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert decode_hash_frames(recorder.frames) == [h.hex() for h in hashes[hbm_hit_tokens // hash_block_size :]]
        assert trimmed == full
        assert trimmed.hit_length == expected


@pytest.mark.parametrize("token_len", [48, 64])
def test_non_coordinator_granularity_larger_than_group_block_aligns_local_hit(tmp_path, monkeypatch, token_len):
    # B1: a single group whose transfer granularity exceeds its block size
    # must report the aligned local prefix (32), never the raw HBM hit (48).
    config = make_config(tmp_path, monkeypatch)
    hbm_hit_tokens = 48
    hashes = make_hashes(16)
    worker = make_worker([attention_group(16)], hashes, token_len, use_coordinator=False)
    worker.cache_transfer_granularity = 32
    worker.m_store = ByteStore([])
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=0)
        trimmed = client.lookup(token_len, hashes, [0], hbm_hit_tokens=hbm_hit_tokens, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert trimmed == full
        assert trimmed.hit_length == 32


def test_full_hbm_partial_coordinator_lookahead_reserves_tail(tmp_path, monkeypatch):
    # B2: full HBM hit with lookahead keeps the lookahead arbitration and
    # never queries the external store.
    config = make_config(tmp_path, monkeypatch)
    token_len = 96
    lookahead = 16
    hashes = make_hashes(token_len // 4)
    worker = make_worker([attention_group()], hashes, token_len, partial=True, use_coordinator=True)
    worker.cache_coordinator.num_hash_lookahead_tokens = lookahead
    exists_spy = Mock(wraps=worker.m_store.exists)
    worker.m_store.exists = exists_spy
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0], hbm_hit_tokens=token_len, hash_block_size=0)
        trimmed = client.lookup(token_len, hashes, [0], hbm_hit_tokens=token_len, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert decode_hash_frames(recorder.frames) == []
        assert trimmed == full
        assert trimmed.hit_length == token_len - lookahead
        assert trimmed.tail_key_boundaries == ()
        exists_spy.assert_not_called()


def test_full_hbm_partial_coordinator_hybrid_groups_skip_external_exists(tmp_path, monkeypatch):
    # B2: hybrid Attention(16) + Mamba(64) full HBM hit obeys the joint
    # mixed-group and last-token arbitration without any external exists call.
    config = make_config(tmp_path, monkeypatch)
    token_len = 128
    hashes = make_hashes(token_len // 4)
    groups = [attention_group(16), mamba_group(64)]
    worker = make_worker(groups, hashes, token_len, partial=True, use_coordinator=True)
    exists_spy = Mock(wraps=worker.m_store.exists)
    worker.m_store.exists = exists_spy
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0, 1], hbm_hit_tokens=token_len, hash_block_size=0)
        trimmed = client.lookup(token_len, hashes, [0, 1], hbm_hit_tokens=token_len, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert decode_hash_frames(recorder.frames) == []
        assert trimmed == full
        assert trimmed.hit_length == token_len - worker.hash_block_size
        assert trimmed.tail_key_boundaries == ()
        exists_spy.assert_not_called()


def test_full_hbm_partial_coordinator_without_hashes_returns_zero(tmp_path, monkeypatch):
    # B2: token_len < hash_block_size leaves no request hashes to arbitrate.
    config = make_config(tmp_path, monkeypatch)
    token_len = 3
    hashes = make_hashes(1)
    worker = make_worker([attention_group()], hashes, token_len, partial=True, use_coordinator=True)
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0], hbm_hit_tokens=token_len, hash_block_size=0)
        trimmed = client.lookup(token_len, hashes, [0], hbm_hit_tokens=token_len, hash_block_size=4)
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert decode_hash_frames(recorder.frames) == []
        assert trimmed == metadata.StoreLookupResult(0)
        assert trimmed == full


@pytest.mark.parametrize(
    "frames",
    [
        [b""],
        [LOOKUP_MSG_V2],
        [LOOKUP_MSG_V2, b"\x00\x00\x00\x00", b"\x00", b"\x00"],
        v2_frames(96, make_hashes(8), 64)[:6],
        [LOOKUP_MSG, b"\x00\x00\x00\x00"],
    ],
    ids=[
        "empty_frame",
        "v2_header_only",
        "v2_below_minimum",
        "v2_missing_hash_payload",
        "legacy_below_minimum",
    ],
)
def test_server_rejects_truncated_frames_without_crashing(tmp_path, monkeypatch, frames):
    # B4: empty or below-minimum frames must yield RESP_ERR and keep serving.
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(24)
    worker = make_worker([attention_group()], hashes, 96, use_coordinator=False)
    with running_rpc(worker, config), raw_req(config) as socket:
        socket.send_multipart(frames)
        assert socket.recv_multipart() == [RESP_ERR]
        socket.send_multipart(v2_frames(96, hashes, 0))
        assert socket.recv_multipart() != [RESP_ERR]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hashes", "deadbeef"),
        ("hashes", {"k": "v"}),
        ("hashes", [1, 2]),
        ("kv_group_ids", "0"),
        ("kv_group_ids", {"a": 1}),
        ("kv_group_ids", [True]),
        ("kv_group_ids", ["0"]),
        ("kv_group_ids", 123),
    ],
)
def test_server_rejects_invalid_v2_field_types(tmp_path, monkeypatch, caplog, field, value):
    # B4: wrongly typed hashes/group-id fields are rejected without crashing
    # the REP loop and without ever logging request hash payloads.
    config = make_config(tmp_path, monkeypatch)
    caplog.set_level(logging.DEBUG)
    hashes = make_hashes(24)
    sentinel = BlockHash(bytes.fromhex("feedface" * 8))
    hashes[20] = sentinel
    worker = make_worker([attention_group()], hashes, 96, use_coordinator=False)
    frames = v2_frames(96, hashes[16:], 64)
    encoder = MsgpackEncoder()
    if field == "hashes":
        frames[6:] = encoder.encode(value)
    else:
        frames[2:3] = encoder.encode(value)
    with running_rpc(worker, config), raw_req(config) as socket:
        socket.send_multipart(frames)
        assert socket.recv_multipart() == [RESP_ERR]
        socket.send_multipart(v2_frames(96, hashes, 0))
        assert socket.recv_multipart() != [RESP_ERR]
    assert sentinel.hex() not in caplog.text


@pytest.mark.parametrize(
    ("hbm_hit_tokens", "omitted_hashes"),
    [(-1, 0), (65, 0), (16, -1), (16, 3), (0, 2)],
)
def test_lookup_scheduler_rejects_invalid_omitted_hashes(caplog, hbm_hit_tokens, omitted_hashes):
    # S4: direct entry points validate coordinates before touching hashes and
    # report a safe zero hit without leaking hash payloads into logs.
    caplog.set_level(logging.DEBUG)
    hashes = make_hashes(16)
    sentinel = BlockHash(bytes.fromhex("feedface" * 8))
    hashes[7] = sentinel
    worker = make_worker([attention_group()], hashes, 64)
    result = worker.lookup_scheduler(64, hashes, [0], hbm_hit_tokens=hbm_hit_tokens, omitted_hashes=omitted_hashes)
    assert result == metadata.StoreLookupResult(0)
    assert any(record.levelno >= logging.ERROR for record in caplog.records)
    assert sentinel.hex() not in caplog.text


@pytest.mark.parametrize("partial", [True, False])
@pytest.mark.parametrize("use_coordinator", [True, False])
def test_lookup_scheduler_omitted_hashes_matches_full_hashes(use_coordinator, partial):
    # S4: a suffix-only call with matching omitted_hashes is equivalent to the
    # complete hash sequence with omitted_hashes=0.
    hashes = make_hashes(16)
    worker = make_worker([attention_group()], hashes, 64, partial=partial, use_coordinator=use_coordinator)
    full = worker.lookup_scheduler(64, hashes, [0], hbm_hit_tokens=16, omitted_hashes=0)
    trimmed = worker.lookup_scheduler(64, hashes[4:], [0], hbm_hit_tokens=16, omitted_hashes=4)
    assert trimmed == full
    assert full.hit_length > 16


@pytest.mark.parametrize("response_kind", ["invalid_msgpack", "wrong_shape"])
def test_v2_client_sanitizes_response_decode_errors(tmp_path, monkeypatch, caplog, response_kind):
    # S4: a peer echoing a sentinel hash inside a malformed V2 response must
    # not leak it into any log line; the client fails closed and closes.
    config = make_config(tmp_path, monkeypatch)
    caplog.set_level(logging.DEBUG)
    sentinel_hex = "feedface" * 8
    ctx = zmq.Context()
    server = ctx.socket(zmq.REP)
    server.bind(f"ipc://{envs.VLLM_RPC_BASE_PATH}/lookup_rpc_port_0_dp_rank0")
    errors = []

    def serve():
        try:
            server.recv_multipart()
            if response_kind == "invalid_msgpack":
                server.send_multipart([b"\xc1" + sentinel_hex.encode()])
            else:
                server.send_multipart(MsgpackEncoder().encode((sentinel_hex,)))
        except Exception as exc:  # pragma: no cover - defensive thread report
            errors.append(exc)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    client = LookupKeyClient(config)
    try:
        result = client.lookup(64, make_hashes(16), [0], hbm_hit_tokens=32, hash_block_size=4)
        assert result == metadata.StoreLookupResult(0)
        assert client.closed is True
    finally:
        client.close()
        thread.join(timeout=5)
        server.close(linger=0)
        ctx.term()
    assert not errors
    assert sentinel_hex not in caplog.text


def _lookup_external_keys(worker, hashes, group_ids, hash_indices):
    keys = []
    for group_id in group_ids:
        prefix = worker.token_database._get_key_prefix(group_id)
        keys.extend(prefix + hashes[index].hex() for index in hash_indices)
    return keys


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param("aligned_boundary", id="A-aligned-hbm-prefix"),
        pytest.param("unaligned_boundary", id="B-unaligned-hbm-prefix"),
        pytest.param("heterogeneous_lookahead", id="C-heterogeneous-lookahead"),
        pytest.param("one_block_outside", id="D-tail-hash-outside-hbm"),
    ],
)
def test_tail_boundary_inside_hbm_prefix_matches_full_hashes(tmp_path, monkeypatch, scenario):
    if scenario == "aligned_boundary":
        groups = [attention_group(block_size=16)]
        token_len, hbm_hit_tokens, hash_block_size = 96, 64, 4
        external_hash_indices = ()
        lookahead_tokens = 0
    elif scenario == "unaligned_boundary":
        groups = [attention_group(block_size=64)]
        token_len, hbm_hit_tokens, hash_block_size = 192, 100, 16
        external_hash_indices = ()
        lookahead_tokens = 0
    elif scenario == "heterogeneous_lookahead":
        groups = [attention_group(block_size=16), mamba_group(block_size=64)]
        token_len, hbm_hit_tokens, hash_block_size = 192, 100, 16
        external_hash_indices = (6, 7, 8, 9, 10, 11)
        lookahead_tokens = 96
    else:
        groups = [attention_group(block_size=64)]
        token_len, hbm_hit_tokens, hash_block_size = 192, 100, 16
        external_hash_indices = (6, 7)
        lookahead_tokens = 0

    hashes = make_hashes(token_len // hash_block_size)
    group_ids = tuple(range(len(groups)))
    config = make_config(tmp_path, monkeypatch)
    worker = make_worker(
        groups,
        hashes,
        token_len,
        partial=True,
        use_coordinator=True,
        hash_block_size=hash_block_size,
    )
    worker.cache_coordinator.num_hash_lookahead_tokens = lookahead_tokens

    # The worker store represents external suffix availability. The HBM prefix
    # is supplied by the caller and therefore needs no external keys.
    if external_hash_indices:
        external_keys = _lookup_external_keys(worker, hashes, group_ids, external_hash_indices)
        worker.m_store = ByteStore(external_keys)
    else:
        worker.m_store = ByteStore()

    with running_rpc(worker, config) as (client, _):
        trimmed = client.lookup(
            token_len,
            hashes,
            list(group_ids),
            hbm_hit_tokens=hbm_hit_tokens,
            hash_block_size=hash_block_size,
        )
        full = worker.lookup_scheduler(
            token_len,
            hashes,
            list(group_ids),
            use_layerwise=False,
            hbm_hit_tokens=hbm_hit_tokens,
        )

    assert trimmed == full
    if scenario == "one_block_outside":
        assert full.hit_length > hbm_hit_tokens
        assert trimmed.tail_key_boundaries
        assert trimmed.tail_key_boundaries == full.tail_key_boundaries
    else:
        assert full.hit_length <= hbm_hit_tokens
        assert trimmed.tail_key_boundaries == ()
        assert trimmed.tail_key_boundaries == full.tail_key_boundaries


def test_server_exception_branch_redacts_hash_payloads(tmp_path, monkeypatch, caplog):
    config = make_config(tmp_path, monkeypatch)
    caplog.set_level(logging.DEBUG)
    sentinel_hex = "cafebabe" * 8
    hashes = make_hashes(16)
    worker = make_worker(
        [attention_group(block_size=16)],
        hashes,
        64,
        partial=True,
        use_coordinator=True,
        hash_block_size=4,
    )
    original_lookup = worker.lookup_scheduler

    def fail_lookup(*args, **kwargs):
        raise RuntimeError(f"backend failure on key={sentinel_hex}")

    with running_rpc(worker, config) as (client, _):
        monkeypatch.setattr(worker, "lookup_scheduler", fail_lookup)
        result = client.lookup(
            64,
            hashes,
            [0],
            hbm_hit_tokens=32,
            hash_block_size=4,
        )
        assert result == metadata.StoreLookupResult(0)

        # The first client is closed by the RESP_ERR path. A fresh client
        # proves that the Server REP loop survived the backend exception.
        monkeypatch.setattr(worker, "lookup_scheduler", original_lookup)
        recovered_client = LookupKeyClient(config)
        try:
            recovered_client.socket.setsockopt(zmq.RCVTIMEO, 5000)
            recovered = recovered_client.lookup(
                64,
                hashes,
                [0],
                hbm_hit_tokens=32,
                hash_block_size=4,
            )
            assert recovered.hit_length > 0
        finally:
            recovered_client.close()

    assert sentinel_hex not in caplog.text


@pytest.mark.parametrize("field", ["token_len", "hbm_hit_tokens"])
@pytest.mark.parametrize(
    "raw_bytes",
    [b"", b"\x00\x00\x01", b"\x00\x00\x00\x00\x01"],
    ids=["0_bytes", "3_bytes", "5_bytes"],
)
def test_server_rejects_legacy_malformed_u32_frames(tmp_path, monkeypatch, field, raw_bytes):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(24)
    worker = make_worker([attention_group()], hashes, 96, use_coordinator=False)
    worker.lookup_scheduler = Mock(wraps=worker.lookup_scheduler)
    encoder = MsgpackEncoder()
    token_len = 96
    hbm_hit_tokens = 64
    token_bytes = raw_bytes if field == "token_len" else token_len.to_bytes(4, "big")
    hbm_bytes = raw_bytes if field == "hbm_hit_tokens" else hbm_hit_tokens.to_bytes(4, "big")
    frames = [
        LOOKUP_MSG,
        token_bytes,
        encoder.encode([0])[0],
        hbm_bytes,
        *encoder.encode([h.hex() for h in hashes]),
    ]
    with running_rpc(worker, config) as (client, _), raw_req(config) as socket:
        socket.send_multipart(frames)
        assert socket.recv_multipart() == [RESP_ERR]
        assert worker.lookup_scheduler.call_count == 0
        result = client.lookup(96, hashes, [0], hbm_hit_tokens=64, hash_block_size=4)
        assert result.hit_length > 0


@pytest.mark.parametrize("payload_kind", ["ascii_hex", "raw_bytes"])
def test_server_unknown_msg_type_redacts_raw_bytes(tmp_path, monkeypatch, caplog, payload_kind):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(24)
    worker = make_worker([attention_group()], hashes, 96, use_coordinator=False)
    caplog.set_level(logging.DEBUG)
    sentinel_hex = "deadbeef" * 8
    sentinel_raw = bytes.fromhex(sentinel_hex)
    bad_msg = sentinel_hex.encode("ascii") if payload_kind == "ascii_hex" else sentinel_raw
    with running_rpc(worker, config) as (client, _), raw_req(config) as socket:
        socket.send_multipart([bad_msg])
        assert socket.recv_multipart() == [RESP_ERR]
        result = client.lookup(96, hashes, [0], hbm_hit_tokens=64, hash_block_size=4)
        assert result.hit_length > 0
    assert sentinel_hex not in caplog.text
    assert repr(sentinel_raw) not in caplog.text
    assert sentinel_raw[:4].hex() not in caplog.text
    assert "\\xde\\xad\\xbe\\xef" not in caplog.text
    assert f"len={len(bad_msg)}" in caplog.text


@pytest.mark.parametrize("msg_kind", ["legacy", "v2"])
@pytest.mark.parametrize("bad_groups", [[-1], [0, -2]], ids=["single_negative", "mixed_negative"])
def test_server_rejects_negative_group_id(tmp_path, monkeypatch, msg_kind, bad_groups):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(24)
    worker = make_worker([attention_group()], hashes, 96, use_coordinator=False)
    worker.lookup_scheduler = Mock(wraps=worker.lookup_scheduler)
    encoder = MsgpackEncoder()
    if msg_kind == "v2":
        frames = v2_frames(96, hashes, 64, group_ids=bad_groups)
    else:
        frames = [
            LOOKUP_MSG,
            (96).to_bytes(4, "big"),
            encoder.encode(bad_groups)[0],
            (64).to_bytes(4, "big"),
            *encoder.encode([h.hex() for h in hashes]),
        ]
    with running_rpc(worker, config) as (client, _), raw_req(config) as socket:
        socket.send_multipart(frames)
        assert socket.recv_multipart() == [RESP_ERR]
        assert worker.lookup_scheduler.call_count == 0
        result = client.lookup(96, hashes, [0], hbm_hit_tokens=64, hash_block_size=4)
        assert result.hit_length > 0


def _load_spec_fields(spec):
    if hasattr(spec, "__dict__"):
        return dict(vars(spec))
    fields = {}
    for cls in type(spec).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name not in {"__dict__", "__weakref__"} and hasattr(spec, name):
                fields[name] = getattr(spec, name)
    if not fields:
        fields = {
            name: getattr(spec, name)
            for name in dir(spec)
            if not name.startswith("_") and not callable(getattr(spec, name))
        }
    return fields


def _lookahead_round_trip(
    config,
    token_len,
    lookahead,
    hbm_hit_tokens,
    hash_block_size,
    use_coordinator,
    partial,
    *,
    want_spec=False,
):
    hash_count = max(0, (token_len - lookahead) // 16)
    hashes = make_hashes(hash_count)
    worker = make_worker(
        [attention_group()],
        hashes,
        token_len,
        hash_block_size=16,
        use_coordinator=use_coordinator,
        partial=partial,
    )
    with running_rpc(worker, config) as (client, recorder):
        spec = None
        if want_spec:
            scheduler = make_scheduler(worker, config, client, partial=partial)
            scheduler.num_hash_lookahead_tokens = lookahead
            scheduler.hash_block_size = hash_block_size
            scheduler.load_specs.clear()
            request = SimpleNamespace(
                request_id="lookahead-spec",
                num_tokens=token_len,
                prompt_token_ids=list(range(token_len)),
                block_hashes=hashes,
            )
            trimmed_plan = scheduler.get_num_new_matched_tokens(request, hbm_hit_tokens)
            assert recorder.frames[0] == (LOOKUP_MSG_V2 if hbm_hit_tokens > 0 and hash_block_size > 0 else LOOKUP_MSG)
            trimmed_spec = scheduler.load_specs.get(request.request_id)
            scheduler.load_specs.clear()
            scheduler.hash_block_size = 0
            full_plan = scheduler.get_num_new_matched_tokens(request, hbm_hit_tokens)
            full_spec = scheduler.load_specs.get(request.request_id)
            full_plan = scheduler.get_num_new_matched_tokens(request, hbm_hit_tokens)
            assert recorder.frames[0] == LOOKUP_MSG
            assert trimmed_plan == full_plan
            assert _load_spec_fields(trimmed_spec) == _load_spec_fields(full_spec)
            if trimmed_plan[0] > 0:
                assert trimmed_spec is not None
                assert full_spec is not None
            spec = trimmed_spec
        result = client.lookup(
            token_len,
            hashes,
            [0],
            hbm_hit_tokens=hbm_hit_tokens,
            hash_block_size=hash_block_size,
        )
        return result, list(recorder.frames), recorder.wire_bytes, spec


@pytest.mark.parametrize("lookahead", [1, 17], ids=["huangxinV587_L15", "huangxinV587_L14"])
@pytest.mark.parametrize("hbm_hit_tokens", [0, 64, 100, 240, 248])
@pytest.mark.parametrize("use_coordinator", [True, False])
@pytest.mark.parametrize("partial", [True, False])
def test_lookahead_fewer_hashes_v2_matches_legacy_and_load_spec(
    tmp_path,
    monkeypatch,
    caplog,
    lookahead,
    hbm_hit_tokens,
    use_coordinator,
    partial,
):
    caplog.set_level(logging.ERROR)
    config = make_config(tmp_path, monkeypatch)
    token_len = 256
    hash_block_size = 16
    logical_count = max(0, (token_len - lookahead) // hash_block_size)
    assert logical_count == (15 if lookahead == 1 else 14)
    hashes = make_hashes(logical_count)

    want_spec = use_coordinator and partial
    trimmed, frames, _, trimmed_spec = _lookahead_round_trip(
        config,
        token_len,
        lookahead,
        hbm_hit_tokens,
        hash_block_size,
        use_coordinator,
        partial,
        want_spec=want_spec,
    )
    full, full_frames, _, _ = _lookahead_round_trip(
        config, token_len, lookahead, hbm_hit_tokens, 0, use_coordinator, partial
    )
    assert full_frames[0] == LOOKUP_MSG
    assert trimmed == full
    assert trimmed.hit_length > 0
    assert "Remote connection failed in lookup" not in caplog.text

    if hbm_hit_tokens > 0:
        assert frames[0] == LOOKUP_MSG_V2
        assert len(frames) == 7
        expected_suffix = logical_count - min(hbm_hit_tokens // hash_block_size, logical_count)
        sent_hashes = decode_hash_frames(frames)
        assert len(sent_hashes) == expected_suffix
        assert sent_hashes == [h.hex() for h in hashes[logical_count - expected_suffix :]]

    if want_spec:
        if trimmed.hit_length > hbm_hit_tokens:
            assert trimmed_spec is not None
            assert trimmed_spec.kvpool_cached_tokens <= token_len - lookahead
            trimmed_fields = _load_spec_fields(trimmed_spec)
            for field_name in ("hit_length", "num_tokens", "num_computed_tokens", "load_length"):
                if field_name in trimmed_fields:
                    assert trimmed_fields[field_name] <= token_len - lookahead
        else:
            assert trimmed_spec is None


@pytest.mark.parametrize("lookahead", [0, 1, 15, 16, 17], ids=["A0", "A1", "B-1", "B", "B+1"])
@pytest.mark.parametrize("hbm_hit_tokens", [64, 240])
def test_lookahead_sweep_short_hash_counts_match_legacy(
    tmp_path,
    monkeypatch,
    lookahead,
    hbm_hit_tokens,
):
    config = make_config(tmp_path, monkeypatch)
    trimmed, frames, _, _ = _lookahead_round_trip(config, 256, lookahead, hbm_hit_tokens, 16, True, True)
    full, _, _, _ = _lookahead_round_trip(config, 256, lookahead, hbm_hit_tokens, 0, True, True)
    logical_count = max(0, (256 - lookahead) // 16)
    expected_suffix = logical_count - min(hbm_hit_tokens // 16, logical_count)
    assert frames[0] == LOOKUP_MSG_V2
    assert len(frames) == 7
    assert len(decode_hash_frames(frames)) == expected_suffix
    assert trimmed == full
    assert trimmed.hit_length == full.hit_length
    assert trimmed.tail_key_boundaries == full.tail_key_boundaries


def test_long_prompt_16k_lookahead_retains_payload_trimming(tmp_path, monkeypatch):
    config = make_config(tmp_path, monkeypatch)
    token_len = 16384
    lookahead = 1
    hash_block_size = 16
    hbm_hit_tokens = 15552
    logical_count = max(0, (token_len - lookahead) // hash_block_size)
    assert logical_count == 1023
    omitted = min(hbm_hit_tokens // hash_block_size, logical_count)
    assert omitted == 972
    expected_suffix = logical_count - omitted
    assert expected_suffix == 51
    hashes = make_hashes(logical_count)
    worker = make_worker(
        [attention_group()],
        hashes,
        token_len,
        hash_block_size=hash_block_size,
        use_coordinator=True,
        partial=True,
    )
    with running_rpc(worker, config) as (client, recorder):
        full = client.lookup(token_len, hashes, [0], hbm_hit_tokens=0, hash_block_size=0)
        full_bytes = recorder.wire_bytes
        assert len(decode_hash_frames(recorder.frames)) == 1023

        trimmed = client.lookup(
            token_len,
            hashes,
            [0],
            hbm_hit_tokens=hbm_hit_tokens,
            hash_block_size=hash_block_size,
        )
        assert trimmed == full
        assert recorder.frames[0] == LOOKUP_MSG_V2
        assert len(recorder.frames) == 7
        assert len(decode_hash_frames(recorder.frames)) == 51
        assert recorder.wire_bytes < full_bytes * 0.10


@pytest.mark.parametrize(
    ("logical_count", "hbm_hit_tokens"),
    [(15, 64), (15, 240), (14, 240)],
    ids=["L15_hbm64", "L15_hbm240", "L14_hbm240"],
)
def test_direct_worker_suffix_with_explicit_logical_hash_count(logical_count, hbm_hit_tokens, caplog):
    token_len = 256
    hash_block_size = 16
    hashes = make_hashes(logical_count)
    worker = make_worker(
        [attention_group()],
        hashes,
        token_len,
        hash_block_size=hash_block_size,
        use_coordinator=True,
        partial=True,
    )
    omitted = min(hbm_hit_tokens // hash_block_size, logical_count)
    full = worker.lookup_scheduler(token_len, hashes, [0], hbm_hit_tokens=hbm_hit_tokens)
    suffix = worker.lookup_scheduler(
        token_len,
        hashes[omitted:],
        [0],
        hbm_hit_tokens=hbm_hit_tokens,
        omitted_hashes=omitted,
        logical_hash_count=len(hashes),
    )
    assert suffix == full

    invalid_calls = [
        (logical_count + 1, omitted),
        (True, omitted),
        (-1, omitted),
        (logical_count, -1),
        (logical_count, logical_count + 1),
    ]
    if logical_count == 14:
        invalid_calls.append((logical_count, 4))
    for bad_count, bad_omitted in invalid_calls:
        caplog.clear()
        result = worker.lookup_scheduler(
            token_len,
            hashes[bad_omitted:],
            [0],
            hbm_hit_tokens=hbm_hit_tokens,
            omitted_hashes=bad_omitted,
            logical_hash_count=bad_count,
        )
        assert result == metadata.StoreLookupResult(0)
        assert any(record.levelno == logging.ERROR for record in caplog.records)


@pytest.mark.parametrize(
    "kind",
    ["count_overflow", "count_zero_width", "count_short_width", "count_long_width", "suffix_mismatch"],
)
def test_v2_lookahead_malformed_logical_count_redacts_logs(tmp_path, monkeypatch, caplog, kind):
    config = make_config(tmp_path, monkeypatch)
    caplog.set_level(logging.DEBUG)
    token_len = 96
    hash_block_size = 4
    hashes = make_hashes(24)
    sentinel = BlockHash(bytes.fromhex("feedface" * 8))
    hashes[20] = sentinel
    worker = make_worker([attention_group()], hashes, token_len, use_coordinator=False)
    frames = v2_frames(token_len, hashes[16:], 64, hash_block_size=hash_block_size)
    encoder = MsgpackEncoder()
    if kind == "count_overflow":
        frames[5] = (25).to_bytes(4, "big")
    elif kind == "count_zero_width":
        frames[5] = b""
    elif kind == "count_short_width":
        frames[5] = b"\x00\x00\x01"
    elif kind == "count_long_width":
        frames[5] = b"\x00\x00\x00\x18\x00"
    else:
        frames[6:7] = encoder.encode([sentinel.hex()])

    with running_rpc(worker, config), raw_req(config) as socket:
        socket.send_multipart(frames)
        assert socket.recv_multipart() == [RESP_ERR]
        socket.send_multipart(v2_frames(token_len, hashes, 0, hash_block_size=hash_block_size))
        assert socket.recv_multipart() != [RESP_ERR]
    assert sentinel.hex() not in caplog.text


@pytest.mark.parametrize(
    "logical_count,token_len,lookahead,hbm_hit_tokens,expected_hit",
    [
        (14, 256, 17, 240, 224),
        (14, 256, 17, 248, 224),
        (1, 64, 33, 32, 16),
    ],
)
def test_find_partial_hit_tokens_clamps_hbm_prefix_to_available_hashes(
    tmp_path,
    monkeypatch,
    caplog,
    logical_count,
    token_len,
    lookahead,
    hbm_hit_tokens,
    expected_hit,
):
    caplog.set_level(logging.ERROR)
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(logical_count)
    hash_block_size = 16
    worker = make_worker(
        [attention_group()],
        hashes,
        token_len,
        hash_block_size=hash_block_size,
        use_coordinator=True,
        partial=True,
    )
    cache_coord = worker.cache_coordinator
    cache_coord.hash_block_size = hash_block_size
    cache_coord.num_hash_lookahead_tokens = lookahead

    with running_rpc(worker, config) as (client, _):
        hit = cache_coord.find_partial_hit_tokens(
            hashes,
            token_len,
            coordinator.ExternalCachedBlockPool(hash_block_size, set(), num_hash_lookahead_tokens=lookahead),
            hbm_hit_tokens=hbm_hit_tokens,
        )
        full = client.lookup(
            token_len,
            hashes,
            [0],
            hbm_hit_tokens=hbm_hit_tokens,
            hash_block_size=0,
        )
        trimmed = client.lookup(
            token_len,
            hashes,
            [0],
            hbm_hit_tokens=hbm_hit_tokens,
            hash_block_size=hash_block_size,
        )

    assert "Remote connection failed in lookup" not in caplog.text
    assert hit == expected_hit
    assert full.hit_length == expected_hit
    assert trimmed == full


def test_client_clamps_logical_hash_count_when_hashes_exceed_token_len(tmp_path, monkeypatch):
    config = make_config(tmp_path, monkeypatch)
    token_len = 256
    hash_block_size = 16
    hashes = make_hashes(20)
    assert len(hashes) > token_len // hash_block_size
    worker = make_worker(
        [attention_group()],
        hashes,
        token_len,
        hash_block_size=hash_block_size,
        use_coordinator=False,
    )

    with running_rpc(worker, config) as (client, recorder):
        trimmed = client.lookup(
            token_len,
            hashes,
            [0],
            hbm_hit_tokens=64,
            hash_block_size=hash_block_size,
        )
        trimmed_frames = list(recorder.frames)
        full = client.lookup(
            token_len,
            hashes,
            [0],
            hbm_hit_tokens=64,
            hash_block_size=0,
        )

    assert trimmed_frames[0] == LOOKUP_MSG_V2
    assert len(trimmed_frames) == 7
    assert int.from_bytes(trimmed_frames[5], "big") == 16
    sent_suffix = decode_hash_frames(trimmed_frames)
    assert len(sent_suffix) == 12
    assert sent_suffix == [h.hex() for h in hashes[4:16]]
    assert trimmed == full


@pytest.mark.parametrize(
    ("token_len", "num_hashes"),
    [(16384, 1024), (65536, 4096), (131072, 8192)],
)
@pytest.mark.parametrize("shared_mtp", [False, True])
def test_v2_msgpack_encoder_keeps_large_payloads_in_one_frame(token_len, num_hashes, shared_mtp):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import SHARED_MTP_LOOKUP_MSG_V2

    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder()
    hash_strs = [f"{index:064x}" for index in range(num_hashes)]
    draft_suffixes = [index if index % 2 == 0 else f"draft-{index}" for index in range(num_hashes)]
    payload = [hash_strs, draft_suffixes] if shared_mtp else hash_strs
    hash_frames = encoder.encode(payload)
    kv_group_frames = encoder.encode([0])
    msg_type = SHARED_MTP_LOOKUP_MSG_V2 if shared_mtp else LOOKUP_MSG_V2
    frames = [
        msg_type,
        token_len.to_bytes(4, "big"),
        *kv_group_frames,
        (0).to_bytes(4, "big"),
        (16).to_bytes(4, "big"),
        num_hashes.to_bytes(4, "big"),
        *hash_frames,
    ]

    assert len(hash_frames) == 1
    assert len(kv_group_frames) == 1
    assert len(frames) == 7
    assert decoder.decode(kv_group_frames) == [0]
    assert decoder.decode(frames[6:]) == payload


@pytest.mark.parametrize(
    ("hbm_hit_tokens", "draft_suffixes", "expected_kind", "expected_frame_count"),
    [
        (64, [7, "draft"], "shared_v2", 7),
        (64, [], "shared_v2", 7),
        (64, None, "flat_v2", 7),
        (0, [], "shared_legacy", 5),
    ],
)
def test_shared_mtp_lookup_client_wire_contract(
    tmp_path,
    monkeypatch,
    hbm_hit_tokens,
    draft_suffixes,
    expected_kind,
    expected_frame_count,
):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import (
        SHARED_MTP_LOOKUP_MSG,
        SHARED_MTP_LOOKUP_MSG_V2,
    )

    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(16)
    worker = make_worker(
        [attention_group()],
        [],
        256,
        hash_block_size=16,
        use_coordinator=False,
    )
    expected_type = {
        "shared_v2": SHARED_MTP_LOOKUP_MSG_V2,
        "flat_v2": LOOKUP_MSG_V2,
        "shared_legacy": SHARED_MTP_LOOKUP_MSG,
    }[expected_kind]

    with running_rpc(worker, config) as (client, recorder):
        result = client.lookup(
            256,
            hashes,
            [0],
            hbm_hit_tokens=hbm_hit_tokens,
            hash_block_size=16,
            draft_suffixes=draft_suffixes,
        )

    expected_hit = 64 if hbm_hit_tokens == 64 else 0
    assert result.hit_length == expected_hit
    assert recorder.frames[0] == expected_type
    assert len(recorder.frames) == expected_frame_count
    payload_frames = recorder.frames[6:] if expected_frame_count == 7 else recorder.frames[4:]
    payload = MsgpackDecoder().decode(payload_frames)
    omitted = hbm_hit_tokens // 16 if expected_frame_count == 7 else 0
    expected_hashes = [hash_value.hex() for hash_value in hashes[omitted:16]]
    if expected_kind == "flat_v2":
        assert payload == expected_hashes
    else:
        assert isinstance(payload, list)
        assert len(payload) == 2
        assert payload[0] == expected_hashes
        assert payload[1] == draft_suffixes


def _shared_mtp_v2_frames(token_len, hashes, draft_suffixes, hbm_hit_tokens=0, hash_block_size=16):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import SHARED_MTP_LOOKUP_MSG_V2

    encoder = MsgpackEncoder()
    logical_count = min(len(hashes), token_len // hash_block_size)
    omitted = min(hbm_hit_tokens // hash_block_size, logical_count)
    suffix_hashes = [hash_value.hex() for hash_value in hashes[omitted:logical_count]]
    return [
        SHARED_MTP_LOOKUP_MSG_V2,
        token_len.to_bytes(4, "big"),
        *encoder.encode([0]),
        hbm_hit_tokens.to_bytes(4, "big"),
        hash_block_size.to_bytes(4, "big"),
        logical_count.to_bytes(4, "big"),
        *encoder.encode([suffix_hashes, draft_suffixes]),
    ]


def test_shared_mtp_v2_server_rejects_malformed_requests_without_dying(tmp_path, monkeypatch):
    config = make_config(tmp_path, monkeypatch)
    hashes = make_hashes(16)
    worker = make_worker(
        [attention_group()],
        [],
        256,
        hash_block_size=16,
        use_coordinator=False,
    )
    valid = _shared_mtp_v2_frames(256, hashes, [7, "draft"], hbm_hit_tokens=64)
    encoder = MsgpackEncoder()
    malformed_requests = [
        valid[:-1],
        valid + list(encoder.encode([])),
        valid[:5] + [b""] + valid[6:],
        valid[:6] + encoder.encode([hash_value.hex() for hash_value in hashes[4:]]),
        valid[:6] + encoder.encode([[hash_value.hex() for hash_value in hashes[4:]], [True]]),
    ]

    with running_rpc(worker, config), raw_req(config) as socket:
        for frames in malformed_requests:
            socket.send_multipart(frames)
            assert socket.recv_multipart() == [RESP_ERR]
        socket.send_multipart(valid)
        assert socket.recv_multipart() != [RESP_ERR]


@pytest.mark.parametrize("response", [[RESP_ERR], [], [b"\xc1"]])
def test_shared_mtp_v2_client_degrades_and_closes_on_invalid_response(tmp_path, monkeypatch, response):
    config = make_config(tmp_path, monkeypatch)
    client = LookupKeyClient(config)
    try:
        monkeypatch.setattr(client.socket, "send_multipart", lambda *args, **kwargs: None)
        monkeypatch.setattr(client.socket, "recv_multipart", lambda: response)
        result = client.lookup(
            256,
            make_hashes(16),
            [0],
            hbm_hit_tokens=64,
            hash_block_size=16,
            draft_suffixes=[],
        )
        assert result == metadata.StoreLookupResult(0)
        assert client.closed
    finally:
        client.close()


def test_scheduler_shared_mtp_lookahead_uses_aligned_v2_hashes(tmp_path, monkeypatch):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_key_suffixes

    config = make_config(tmp_path, monkeypatch)
    tokens = list(range(256))
    hashes = make_hashes(16)
    request = SimpleNamespace(
        request_id="request",
        prompt_token_ids=tokens,
        all_token_ids=tokens,
        block_hashes=hashes,
        mm_features=None,
        prompt_embeds=None,
    )
    scheduler = object.__new__(KVPoolScheduler)
    scheduler._failed_external_load_req_ids = set()
    scheduler.enable_partial_hash_hits = False
    scheduler.vllm_config = config
    scheduler.cacheable_group_ids = [0]
    scheduler.original_block_size = [16]
    scheduler.num_hash_lookahead_tokens = 0
    scheduler._discard_partial_chunks = True
    scheduler.cache_transfer_granularity = 128
    scheduler.hash_block_size = 16
    scheduler.shared_mtp_lookahead = 1
    scheduler.kv_cache_group_ids = [0]
    scheduler.client = Mock()
    scheduler.client.closed = False
    scheduler.client.lookup.return_value = metadata.StoreLookupResult(128)
    expected_suffixes = draft_key_suffixes(request, 16, 1)

    assert scheduler._lookup_external_hit_tokens(request, 96).hit_length == 128
    scheduler_kwargs = scheduler.client.lookup.call_args.kwargs
    assert scheduler_kwargs["hash_block_size"] == 16
    assert scheduler_kwargs["draft_suffixes"] == expected_suffixes

    worker = make_worker(
        [attention_group()],
        [],
        256,
        hash_block_size=16,
        use_coordinator=False,
    )
    shared_lookup = Mock(return_value=128)
    worker.shared_pool = SimpleNamespace(lookup=shared_lookup)
    with running_rpc(worker, config) as (client, _recorder):
        scheduler.client = client
        client_lookup = Mock(wraps=client.lookup)
        client.lookup = client_lookup
        assert scheduler._lookup_external_hit_tokens(request, 96).hit_length == 128

    assert client_lookup.call_args.kwargs["hash_block_size"] == 16
    assert client_lookup.call_args.kwargs["draft_suffixes"] == expected_suffixes
    restored_hashes, restored_suffixes = shared_lookup.call_args.args[1:3]
    assert type(restored_hashes).__name__ == "_HBMPrefixBlockHashes"
    assert all(type(hash_value).__name__ == "_HBMBlockHash" for hash_value in restored_hashes[:6])
    assert list(restored_hashes[6:]) == [hash_value.hex() for hash_value in hashes[6:]]
    assert list(restored_suffixes) == expected_suffixes
    hash_index = 96 // 16
    assert restored_hashes[hash_index] == hashes[hash_index].hex()
    assert restored_suffixes[hash_index] == expected_suffixes[hash_index]


class _SharedLookupLayout:
    def __init__(self, name, *, state=False):
        self.name = name
        self.chunk_size = 32
        self.hash_block_size = 16
        self.state = state
        self.store_tp = 1

    def key(self, shard, digest):
        return f"{self.name}:{shard}:{digest}"


class _SharedLookupIO:
    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def batch_is_exist(self, keys):
        self.queries.extend(keys)
        return [key.rsplit(":", 1)[-1] in self.hits.get(key.split(":", 1)[0], set()) for key in keys]


def _shared_lookup_harness(*, role="kv_consumer", attention_hits=(), state_hits=(), with_state=False):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import shared_transfer

    original = make_hashes(16)
    restored = coordinator.restore_lookup_hashes(original[6:], omitted_hashes=6, num_hashes=16)
    io = _SharedLookupIO(
        {
            "attention": {metadata.block_hash_to_str(original[index]) for index in attention_hits},
            "state": {metadata.block_hash_to_str(original[index]) for index in state_hits},
        }
    )
    transfer = object.__new__(shared_transfer.SharedPoolTransfer)
    transfer.worker = SimpleNamespace(
        cache_transfer_granularity=128,
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_role=role,
                kv_connector_extra_config={},
            )
        ),
        m_store=SimpleNamespace(
            batch_is_exist=io.batch_is_exist, batch_is_readable=io.batch_is_exist, exists=io.batch_is_exist
        ),
    )
    transfer.io = io
    transfer.layouts = {0: _SharedLookupLayout("attention")}
    if with_state:
        transfer.layouts[1] = _SharedLookupLayout("state", state=True)
    transfer.draft_layouts = {}
    transfer._lookup_executor = None
    return transfer, io, original, restored


@pytest.mark.parametrize("role", ["kv_consumer", "kv_producer"])
def test_shared_lookup_skips_omitted_hashes_and_aligns_producer_coverage(role):
    transfer, io, original, restored = _shared_lookup_harness(role=role, attention_hits=(7,))

    assert transfer.lookup(256, restored, hbm_hit_tokens=96) == 128
    allowed = {metadata.block_hash_to_str(original[index]) for index in range(6, 16)}
    assert io.queries
    assert all(query.rsplit(":", 1)[-1] in allowed for query in io.queries)


@pytest.mark.parametrize("role", ["kv_consumer", "kv_producer"])
def test_shared_lookup_empty_store_returns_hbm_aligned_lower_bound(role):
    transfer, io, _original, restored = _shared_lookup_harness(role=role)

    hit = transfer.lookup(256, restored, hbm_hit_tokens=96)

    assert hit == 0
    assert hit <= 96
    assert io.queries


def test_shared_lookup_early_exit_performs_no_store_query():
    transfer, io, _original, restored = _shared_lookup_harness()

    assert transfer.lookup(128, restored, hbm_hit_tokens=128) == 128
    assert io.queries == []


def test_shared_lookup_recurrent_checkpoints_never_probe_lower_placeholder():
    transfer, io, original, restored = _shared_lookup_harness(
        attention_hits=tuple(range(7, 16)),
        state_hits=(7,),
        with_state=True,
    )

    assert transfer.lookup(256, restored, hbm_hit_tokens=96) == 128
    state_digests = {query.rsplit(":", 1)[-1] for query in io.queries if query.startswith("state:")}
    assert state_digests == {
        metadata.block_hash_to_str(original[15]),
        metadata.block_hash_to_str(original[7]),
    }
    allowed = {metadata.block_hash_to_str(original[index]) for index in range(6, 16)}
    assert all(query.rsplit(":", 1)[-1] in allowed for query in io.queries)


@pytest.mark.parametrize("role", ["kv_consumer", "kv_producer"])
def test_shared_lookup_zero_hbm_preserves_legacy_scan_behavior(role):
    transfer, io, original, _restored = _shared_lookup_harness(
        role=role,
        attention_hits=(1, 3, 5, 7),
    )

    assert transfer.lookup(256, original, hbm_hit_tokens=0) == 128
    assert io.queries


def test_shared_lookup_rejects_out_of_range_hbm_hit_tokens():
    transfer, io, _original, restored = _shared_lookup_harness()

    with pytest.raises(ValueError):
        transfer.lookup(256, restored, hbm_hit_tokens=-1)
    with pytest.raises(ValueError):
        transfer.lookup(256, restored, hbm_hit_tokens=257)
    assert io.queries == []
