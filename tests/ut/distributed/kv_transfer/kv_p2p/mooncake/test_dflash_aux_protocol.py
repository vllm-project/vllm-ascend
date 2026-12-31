# SPDX-License-Identifier: Apache-2.0
"""CPU pipeline tests through typed config, real scheduler and native aux store."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from pydantic import ValidationError
from vllm.distributed.aux_output_connector.object_store import AuxObjectWriter
from vllm.distributed.aux_output_connector.store import BlockObjectStoreError
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.ascend_config import DFlashAuxConfig, get_dflash_aux_config
from vllm_ascend.distributed.kv_transfer import dflash_aux_protocol as protocol
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler
from vllm_ascend.models.qwen4_exp.dflash_aux import (
    DFlashAuxSpan,
    fetch_aux_objects,
    project_complete_aux_tail,
    queue_aux_objects,
)


def config(directory, **kwargs):
    values = dict(
        enabled=True,
        source="hc_mix",
        layer_ids=(2, 4),
        hidden_size=2,
        window=4,
        shared_directory=str(directory),
        namespace="test-aux",
        timeout_s=2,
    )
    values.update(kwargs)
    return DFlashAuxConfig(**values)


def scheduler(cfg, producer=True):
    result = MooncakePullConnectorScheduler.__new__(MooncakePullConnectorScheduler)
    result._dflash_aux_config = cfg
    result.kv_transfer_config = SimpleNamespace(is_kv_producer=producer, is_kv_consumer=not producer)
    result.kv_cache_config = SimpleNamespace(hash_block_size=2, cache_hit_alignment_tokens=3)
    result.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=1, speculative_config=SimpleNamespace(method="mtp"))
    result.need_truncate = True
    result._heartbeat_thread = None
    result._reqs_recv_info, result._reqs_need_recv = {}, {}
    result._reqs_in_batch = set()
    result._sending_thread = MagicMock()
    result._get_transfer_block_ids = lambda blocks, length: ([],)
    result.engine_id, result.side_channel_host, result.side_channel_port = "p-engine", "127.0.0.1", 2000
    result._kv_lease_duration = 120
    return result


def request(name, params):
    result = Request(name, list(range(1, 10)), SamplingParams(max_tokens=1, extra_args={"user": 7}), None)
    result.kv_transfer_params = params
    return result


def admit(cfg):
    p = request("p-source", {"do_remote_decode": True})
    p_scheduler = scheduler(cfg)
    p_scheduler.on_new_request(p)
    # Repeated admission is idempotent after truncation.
    p_scheduler.on_new_request(p)
    transfer = protocol.transfer_from_worker_request(p, role="producer")
    p.append_output_token_ids(99)
    p.status = RequestStatus.FINISHED_LENGTH_CAPPED
    _, params = p_scheduler.request_finished(p, ([],))
    d = request("different-d-local-id", params)
    scheduler(cfg, False).on_new_request(d)
    data = NewRequestData.from_request(d, (), d.prefill_token_ids)
    return p, d, data, transfer


def test_real_scheduler_binds_source_and_limits_local_and_external_hits(tmp_path):
    cfg = config(tmp_path)
    p, d, data, transfer = admit(cfg)
    assert p.num_prompt_tokens == 8 and list(p.prompt_token_ids) == list(range(1, 9))
    assert p.prefix_cache_hit_limit == 3  # legal checkpoint <= E-window=4
    assert p.get_max_cache_hit_length() == 3
    assert p.skip_reading_external_kv is True
    assert d.request_id != transfer.source_request_id == "p-source"
    assert d.num_prompt_tokens == 9 and d.prefix_cache_hit_limit is None
    assert protocol.transfer_from_worker_request(data, role="consumer") == transfer
    assert protocol.WIRE_KEY in d.kv_transfer_params
    assert "ready" not in d.kv_transfer_params[protocol.WIRE_KEY]


def test_native_objects_manifest_read_and_project_pipeline(tmp_path):
    cfg = config(tmp_path)
    _, _, data, transfer = admit(cfg)
    store = protocol.make_aux_store(cfg)
    chunks = []
    for start, end in ((4, 6), (6, 8)):
        span = DFlashAuxSpan(transfer.source_request_id, transfer.generation, 8, start, end, cfg.schema())
        taps = {i: torch.full((end - start, 2), float(i), dtype=torch.bfloat16) for i in (2, 4)}
        chunks.append((span, taps))
    writer = AuxObjectWriter(store, timeout_s=2)
    try:
        descriptors = queue_aux_objects(writer, transfer.key_prefix, chunks)
        protocol.queue_transfer_manifest(writer, transfer, descriptors)
        writer.flush(timeout_s=2)
        consumer = protocol.transfer_from_worker_request(data, role="consumer")
        decoded = protocol.read_transfer_manifest(store, consumer, timeout_s=2)
        assert decoded == descriptors
        objects = fetch_aux_objects(store, decoded, timeout_s=2)
        draft = SimpleNamespace(combine_hidden_states=lambda rows: rows, precompute_and_store_context_kv=MagicMock())
        positions = project_complete_aux_tail(
            draft,
            objects,
            consumer.source_request_id,
            consumer.generation,
            consumer.endpoint,
            consumer.schema,
            torch.arange(4),
            device="cpu",
        )
        assert positions.tolist() == [4, 5, 6, 7]
        assert draft.precompute_and_store_context_kv.call_args.args[0].shape == (4, 4)
    finally:
        writer.close()
        store.close()


def test_descriptor_is_not_readiness_and_manifest_checksum_is_enforced(tmp_path):
    cfg = config(tmp_path)
    _, _, _, transfer = admit(cfg)
    store = protocol.make_aux_store(cfg)
    with pytest.raises(BlockObjectStoreError):
        protocol.read_transfer_manifest(store, transfer, timeout_s=0.005)
    span = DFlashAuxSpan(transfer.source_request_id, transfer.generation, 8, 4, 8, cfg.schema())
    key = transfer.key_prefix + "/qwen4-dflash-v1/" + "a" * 64
    writer = AuxObjectWriter(store, timeout_s=2)
    try:
        protocol.queue_transfer_manifest(writer, transfer, [(key, span)])
        writer.flush(timeout_s=2)
        descriptors = protocol.read_transfer_manifest(store, transfer, timeout_s=2)
        # Manifest can exist while its data objects do not. It cannot authorize projection.
        with pytest.raises(BlockObjectStoreError):
            fetch_aux_objects(store, descriptors, timeout_s=0.005)
        path = store._path(transfer.manifest_key)
        raw = bytearray(path.read_bytes())
        offset = raw.find(b'"qwen4_dflash_chunks"')
        assert offset > 0
        raw[offset + 1] = ord("X")
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            protocol.read_transfer_manifest(store, transfer, timeout_s=2)
    finally:
        writer.close()


def test_wire_rejects_wrong_incarnation_schema_path_and_unknown_fields(tmp_path):
    cfg = config(tmp_path)
    _, d, _, transfer = admit(cfg)
    wire = protocol.encode_transfer(transfer)
    for field, value in (("generation", True), ("endpoint", 0), ("version", True), ("manifest_key", "../escape")):
        bad = deepcopy(wire)
        bad[field] = value
        with pytest.raises(ValueError):
            protocol.decode_transfer(bad)
    bad = deepcopy(wire)
    bad["extra"] = 1
    with pytest.raises(ValueError):
        protocol.decode_transfer(bad)
    for changed in (
        {"remote_request_id": "other-p"},
        {protocol.WIRE_KEY: {**wire, "schema": {**wire["schema"], "source": "hc_mean"}}},
    ):
        d.kv_transfer_params.update(changed)
        with pytest.raises(ValueError):
            scheduler(cfg, False).on_new_request(d)
        d.kv_transfer_params = {"do_remote_prefill": True, "remote_request_id": "p-source", protocol.WIRE_KEY: wire}
    fresh = request("d2", {"do_remote_prefill": True, "remote_request_id": "p-source"})
    with pytest.raises(ValueError, match="descriptor"):
        scheduler(cfg, False).on_new_request(fresh)


def test_manifest_spans_do_not_accept_gaps_overlap_or_foreign_keys(tmp_path):
    cfg = config(tmp_path)
    _, _, _, transfer = admit(cfg)
    writer = MagicMock()
    prefix = transfer.key_prefix + "/qwen4-dflash-v1/"
    for ranges in (((4, 5), (6, 8)), ((4, 7), (6, 8))):
        descriptors = [
            (
                prefix + str(i) * 64,
                DFlashAuxSpan(transfer.source_request_id, transfer.generation, 8, a, b, cfg.schema()),
            )
            for i, (a, b) in enumerate(ranges)
        ]
        with pytest.raises(ValueError):
            protocol.queue_transfer_manifest(writer, transfer, descriptors)
    span = DFlashAuxSpan(transfer.source_request_id, transfer.generation, 8, 4, 8, cfg.schema())
    with pytest.raises(ValueError):
        protocol.queue_transfer_manifest(writer, transfer, [("foreign/" + "a" * 64, span)])
    writer.put.assert_not_called()


def test_typed_opt_in_and_disabled_normal_request_preserved(tmp_path):
    assert DFlashAuxConfig().enabled is False
    for change in (
        {"enabled": "true"},
        {"source": None},
        {"layer_ids": [True, 4]},
        {"layer_ids": [4, 2]},
        {"hidden_size": 0},
        {"window": 2049},
        {"shared_directory": "relative"},
        {"timeout_s": float("nan")},
        {"timeout_s": True},
        {"namespace": "../escape"},
        {"unknown": 1},
    ):
        with pytest.raises((ValueError, ValidationError)):
            config(tmp_path, **change)
    p = request("ordinary", {"do_remote_decode": True})
    old = p.sampling_params
    scheduler(DFlashAuxConfig()).on_new_request(p)
    assert p.num_prompt_tokens == 8  # Existing MTP truncation still happens.
    assert protocol.transfer_from_worker_request(p, role="producer") is None
    assert p.prefix_cache_hit_limit is None
    assert protocol.WIRE_KEY not in p.kv_transfer_params
    assert old.extra_args == {"user": 7}
    normal = request("non-PD", None)
    scheduler(config(tmp_path)).on_new_request(normal)
    assert normal.num_prompt_tokens == 9 and normal.sampling_params.extra_args == {"user": 7}


def test_pre_singleton_config_matches_typed_config_and_rejects_invalid_opt_in(tmp_path):
    raw = {
        "enabled": True,
        "source": "hc_mix",
        "layer_ids": [2, 4],
        "hidden_size": 2,
        "window": 4,
        "shared_directory": str(tmp_path),
        "namespace": "test-aux",
        "timeout_s": 2,
    }
    assert get_dflash_aux_config(SimpleNamespace(additional_config={"dflash_aux_config": raw})) == config(tmp_path)
    assert get_dflash_aux_config(SimpleNamespace(additional_config=None)) == DFlashAuxConfig()
    assert raw["layer_ids"] == [2, 4]
    for invalid in (None, {"enabled": True}, {"enabled": "false"}):
        with pytest.raises(ValueError):
            get_dflash_aux_config(SimpleNamespace(additional_config={"dflash_aux_config": invalid}))


def test_directory_backend_is_immutable_and_rejects_traversal(tmp_path):
    store = protocol.make_aux_store(config(tmp_path))
    store.put_batch(["safe/key"], [b"first"])
    store.put_batch(["safe/key"], [b"second"])
    assert store.get("safe/key") == b"first"
    for key in ("../escape", "safe//key", "/absolute", "safe/./key"):
        with pytest.raises(ValueError):
            store.get(key)
    store.put_batch(["safe/key.dropped"], [b"drop"])
    assert store.get("safe/key.dropped") == b"drop"
    store.remove_prefix("safe/")
    assert store.get("safe/key") is None
