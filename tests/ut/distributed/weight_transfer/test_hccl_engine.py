# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, MagicMock, call, patch

import pytest
import torch
from vllm.distributed.weight_transfer import ParamMeta
from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory
from vllm.distributed.weight_transfer.nccl_common import NCCLWeightTransferInitInfo, worker_init_payload
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerWeightTransferEngine,
    NCCLWeightTransferEngine,
)

from vllm_ascend.distributed.weight_transfer.hccl_common import HCCLWeightTransferInitInfo
from vllm_ascend.distributed.weight_transfer.hccl_engine import (
    HCCLTrainerInitInfo,
    HCCLTrainerWeightTransferEngine,
    HCCLWeightTransferEngine,
    HCCLWeightTransferUpdateInfo,
)
from vllm_ascend.distributed.weight_transfer.sparse_hccl_engine import SparseHCCLTrainerWeightTransferEngine
from vllm_ascend.utils import vllm_version_is


@pytest.fixture(autouse=True)
def _npu_context():
    with (
        patch.object(
            torch,
            "npu",
            SimpleNamespace(device=lambda _: nullcontext(), current_stream=MagicMock(), Stream=MagicMock()),
            create=True,
        ),
        patch("torch.accelerator.current_device_index", return_value=0),
        # empty_cache() asserts when no allocator is initialized (CPU-only run).
        patch("torch.accelerator.empty_cache"),
    ):
        yield


def _make_engine():
    engine = HCCLWeightTransferEngine(
        config=MagicMock(), vllm_config=MagicMock(), device=torch.device("cpu"), model=MagicMock()
    )
    engine._last_hccl_update_info = {}
    engine._bounded_streams = None
    return engine


def test_shutdown_closes_session_once():
    engine = _make_engine()
    group = MagicMock()
    engine.model_update_group = group

    engine.shutdown()
    engine.shutdown()

    group.close.assert_called_once_with()
    assert engine.model_update_group is None


@patch("torch.accelerator.current_device_index", return_value=0)
def test_reinit_closes_previous_session_before_creating_next(_mock_device):
    engine = _make_engine()
    engine.parallel_config = SimpleNamespace(data_parallel_index=0, world_size=1, rank=0)
    old_group = MagicMock()
    engine.model_update_group = old_group
    init_info = HCCLWeightTransferInitInfo(master_address="127.0.0.1", master_port=12345, rank_offset=1, world_size=2)

    def create_group(*args, **kwargs):
        old_group.close.assert_called_once_with()
        assert engine.model_update_group is None
        return MagicMock()

    with patch.object(HCCLWeightTransferEngine, "_stateless_init_process_group", side_effect=create_group) as init:
        engine.init_transfer_engine(init_info)

    init.assert_called_once_with("127.0.0.1", 12345, 1, 2, device=0)
    assert engine.model_update_group is not old_group


def test_inherits_upstream_orchestration():
    assert issubclass(HCCLWeightTransferEngine, NCCLWeightTransferEngine)
    assert issubclass(HCCLTrainerWeightTransferEngine, NCCLTrainerWeightTransferEngine)
    for name in ("start_weight_update", "finish_weight_update"):
        assert getattr(HCCLWeightTransferEngine, name) is getattr(NCCLWeightTransferEngine, name)
    assert HCCLTrainerWeightTransferEngine._checked_iter is NCCLTrainerWeightTransferEngine._checked_iter


def test_init_info_preserves_upstream_payload_contract():
    init_info = HCCLWeightTransferInitInfo(master_address="host", master_port=1234, rank_offset=1, world_size=2)

    assert isinstance(init_info, NCCLWeightTransferInitInfo)
    assert HCCLWeightTransferEngine.init_info_cls is HCCLWeightTransferInitInfo
    expected = dict(master_address="host", master_port=1234, rank_offset=1, world_size=2)
    expected["use_load_plan"] = False
    assert worker_init_payload(init_info) == expected
    restored = HCCLWeightTransferInitInfo(**worker_init_payload(init_info))
    assert restored == init_info
    assert restored.packed is None
    assert restored.packed_buffer_size_bytes is None
    assert restored.packed_num_buffers is None


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"master_address": None}, "master_address"),
        ({"master_port": None}, "master_port"),
        ({"nccl_unique_id_b64": "unsupported"}, "TCP rendezvous"),
    ],
)
def test_init_info_requires_tcp_rendezvous(overrides, match):
    args = dict(master_address="host", master_port=1234, rank_offset=1, world_size=2)
    with pytest.raises(ValueError, match=match):
        HCCLWeightTransferInitInfo(**(args | overrides))


@pytest.mark.parametrize("name,value", [("packed", True), ("packed_buffer_size_bytes", 64), ("packed_num_buffers", 3)])
def test_wire_params_preserve_legacy_updates_and_reject_init_conflicts(name, value):
    engine = _make_engine()
    engine.parallel_config = SimpleNamespace(data_parallel_index=0, world_size=1, rank=0)
    engine.model_update_group = None
    args: dict[str, Any] = dict(master_address="host", master_port=1234, rank_offset=1, world_size=2)
    update = HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[], **{name: value})
    with patch.object(engine, "_stateless_init_process_group", return_value=MagicMock()):
        engine.init_transfer_engine(HCCLWeightTransferInitInfo(**args))
        default = getattr(engine, name)
        assert engine._wire_params(update)[name] == value
        engine.init_transfer_engine(HCCLWeightTransferInitInfo(**args, **{name: value}))
        assert getattr(engine, name) == value
        assert engine._wire_params(update)[name] == value
        other = False if name == "packed" else value + 1
        with pytest.raises(ValueError, match=name):
            engine._wire_params(HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[], **{name: other}))
        engine.init_transfer_engine(HCCLWeightTransferInitInfo(**args))
        assert getattr(engine, name) == default
        assert engine._wire_params(HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[]))[name] != value


@pytest.mark.parametrize("name,value", [("packed", "yes"), ("packed_buffer_size_bytes", 0), ("packed_num_buffers", -1)])
def test_rejects_invalid_wire_params(name, value):
    with pytest.raises(ValueError, match=name):
        HCCLWeightTransferInitInfo(
            master_address="host", master_port=1234, rank_offset=1, world_size=2, **{name: value}
        )
    with pytest.raises(ValueError, match=name):
        HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[], **{name: value})


def _trainer(sender=True):
    return HCCLTrainerWeightTransferEngine(
        client=MagicMock(), source=MagicMock(), is_sender=sender, device=torch.device("cpu")
    )


def test_trainer_defaults_to_packed_like_upstream():
    info = HCCLTrainerInitInfo(rank=0, master_address="host", master_port=1234, world_size=2)
    assert info.packed is True
    assert _trainer().packed is True


@pytest.mark.parametrize("sender", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_trainer_init_builds_rank_zero_handshake(sender, packed):
    info = HCCLTrainerInitInfo(
        rank=0 if sender else 1, master_address="host", master_port=1234, world_size=3, packed=packed
    )
    client = MagicMock()
    with (
        patch.dict(WeightTransferTrainerFactory._registry, {"hccl": lambda: HCCLTrainerWeightTransferEngine}),
        patch("torch.accelerator.current_device_index", return_value=0),
        patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init", return_value=MagicMock()) as init,
    ):
        engine = WeightTransferTrainerFactory.trainer_init(info, client=client, source=MagicMock())
    assert engine.is_sender is sender
    if sender:
        payload = client.init_weight_transfer_engine.call_args.args[0]
        assert payload["rank_offset"] == 1
        assert payload["packed"] is packed
        assert init.call_args.kwargs["rank"] == 0
    else:
        client.init_weight_transfer_engine.assert_not_called()
        assert client.method_calls == []
        init.assert_not_called()


@pytest.mark.parametrize("engine_cls", [HCCLTrainerWeightTransferEngine, SparseHCCLTrainerWeightTransferEngine])
@pytest.mark.parametrize("paused", [False, True])
def test_trainer_init_preserves_caller_pause(engine_cls, paused):
    info = engine_cls.init_info_cls(rank=0, master_address="host", master_port=1234, world_size=2)
    source = MagicMock() if engine_cls is HCCLTrainerWeightTransferEngine else None
    client = MagicMock()
    client.is_paused.return_value = paused
    with patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init") as init:
        if engine_cls is SparseHCCLTrainerWeightTransferEngine and not vllm_version_is("0.35.0"):
            plan_info = replace(info, use_load_plan=True)
            with pytest.raises(ValueError, match="requires metadata"):
                engine_cls.trainer_init(plan_info, client=client)
            plan_info.metadata = [ParamMeta(name="w", dtype=torch.float32, shape=(1,))]
            with pytest.raises(NotImplementedError, match="use_load_plan"):
                engine_cls.trainer_init(plan_info, client=client)
            init.assert_not_called()
            assert client.method_calls == []
        engine = engine_cls.trainer_init(info, client=client, source=source)
    assert engine.model_update_group is init.return_value
    expected = [call.init_weight_transfer_engine(ANY)]
    if not vllm_version_is("0.35.0"):
        if not paused:
            expected = [call.pause_generation(mode="keep", clear_cache=False), *expected, call.resume_generation()]
        expected.insert(0, call.is_paused())
    assert client.method_calls == expected


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Trainer-managed pauses were added in vLLM #69034")
@pytest.mark.parametrize("engine_cls", [HCCLTrainerWeightTransferEngine, SparseHCCLTrainerWeightTransferEngine])
@pytest.mark.parametrize("failure", ["init_weight_transfer_engine", "resume_generation"])
def test_trainer_init_closes_group_on_failure(engine_cls, failure):
    info = engine_cls.init_info_cls(rank=0, master_address="host", master_port=1234, world_size=2)
    source = MagicMock() if engine_cls is HCCLTrainerWeightTransferEngine else None
    client = MagicMock()
    client.is_paused.return_value = False
    getattr(client, failure).side_effect = RuntimeError(failure)
    with (
        patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init") as init,
        pytest.raises(RuntimeError, match=failure),
    ):
        engine_cls.trainer_init(info, client=client, source=source)
    client.resume_generation.assert_called_once_with()
    init.return_value.close.assert_called_once_with()


@pytest.mark.parametrize("packed", [False, True])
def test_trainer_normalizes_source_for_both_modes(packed):
    engine = _trainer()
    engine.device = torch.device("cpu")  # CPU stand-in for the assigned NPU.
    engine.model_update_group = MagicMock()
    engine.packed = packed
    tensor = MagicMock()
    tensor.detach.return_value.to.return_value.contiguous.return_value = torch.ones(1)
    pairs = [("w", tensor)]
    namespace = "vllm_ascend.distributed.weight_transfer.hccl_engine"

    def pack(**kwargs):
        item = next(kwargs["iterator"])
        assert torch.equal(kwargs["post_iter_func"](item), torch.ones(1))

    with (
        patch.object(
            torch, "npu", SimpleNamespace(device=lambda _: nullcontext(), current_stream=MagicMock()), create=True
        ) as npu,
        patch.object(engine, "_checked_iter", return_value=iter(pairs)),
        patch(f"{namespace}.packed_broadcast_producer", side_effect=pack),
    ):
        # Main passes the metadata slice and the broadcasting group rank.
        engine._broadcast([], 0)
    tensor.detach.return_value.to.assert_called_once_with(engine.device)
    if not packed:
        assert torch.equal(engine.model_update_group.broadcast.call_args.args[0], torch.ones(1))
        npu.current_stream().synchronize.assert_called_once_with()


@pytest.mark.parametrize("available", [False, True])
def test_post_send_sync_only_when_npu_available(available):
    engine = _trainer()
    stream = MagicMock()
    device_context = MagicMock(return_value=nullcontext())
    with patch.object(
        torch,
        "npu",
        SimpleNamespace(
            is_available=lambda: available,
            device=device_context,
            current_stream=lambda: stream,
        ),
        create=True,
    ):
        engine._post_send_sync()
    if available:
        device_context.assert_called_once_with(engine.device)
        stream.synchronize.assert_called_once_with()
    else:
        device_context.assert_not_called()
        stream.synchronize.assert_not_called()


def test_non_sender_drains_source_without_validating_placeholder_tensors():
    engine = _trainer(False)
    seen = []

    def source():
        seen.append(True)
        yield "w", None

    iter_source = MagicMock()
    iter_source.iter_full.return_value = source()
    iter_source.__iter__.return_value = source()
    # Main drains ranks outside the transfer group inside send_weights,
    # before any _broadcast call.
    engine.source = iter_source
    iter_source.metadata = []
    engine.rank = 1
    with (
        patch.object(torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), create=True),
        patch.object(engine, "_post_send_sync"),
    ):
        engine.send_weights()
    assert seen == [True]
    engine.client.start_weight_update.assert_not_called()


@pytest.mark.parametrize("failure", [False, True])
def test_trainer_wraps_upstream_send_and_guards_failure_or_shutdown(failure):
    engine = _trainer()
    group = engine.model_update_group = MagicMock()
    error = RuntimeError("send failed")
    with patch.object(NCCLTrainerWeightTransferEngine, "send_weights", side_effect=error if failure else None) as send:
        if failure:
            with pytest.raises(RuntimeError, match="send failed") as caught:
                engine.send_weights()
            assert caught.value is error
        else:
            engine.send_weights()
            engine.shutdown()
        with pytest.raises(RuntimeError):
            engine.send_weights()
        send.assert_called_once_with()
    engine.shutdown()
    group.close.assert_called_once_with()


def test_worker_update_binds_assigned_device_for_base_sync():
    engine = _make_engine()
    engine.device = torch.device("cpu")
    context = MagicMock(return_value=nullcontext())
    with (
        patch.object(torch, "npu", SimpleNamespace(device=context), create=True),
        patch.object(NCCLWeightTransferEngine, "update_weights") as update,
    ):
        engine.update_weights({})
    context.assert_called_once_with(engine.device)
    update.assert_called_once_with({})


@pytest.mark.parametrize("sender", [False, True])
def test_send_reuses_real_upstream_round_trip(sender):
    engine = _trainer(sender)
    engine.client.is_paused.return_value = False
    param = ParamMeta(name="w", dtype=torch.float32, shape=(1,))
    # vLLM main exposes WeightSource.metadata as a property and sends one
    # slice per broadcasting rank.
    engine.source.metadata = [param]
    with patch.object(engine, "_broadcast") as broadcast, patch.object(engine, "_post_send_sync") as sync:
        engine.send_weights()
    broadcast.assert_called_once_with([param], 0)
    sync.assert_called_once_with()
    if sender:
        expected = ["start_weight_update", "update_weights", "finish_weight_update"]
        if not vllm_version_is("0.35.0"):
            expected = ["is_paused", "pause_generation", *expected, "resume_generation"]
        assert [call[0] for call in engine.client.method_calls] == expected
    else:
        assert engine.client.method_calls == []


@pytest.mark.parametrize("packed", [False, True])
def test_worker_loads_on_assigned_device_in_both_modes(packed):
    engine = _make_engine()
    engine._init_info = HCCLWeightTransferInitInfo(master_address="host", master_port=1234, rank_offset=1, world_size=2)
    engine.model_update_group = MagicMock()
    info = HCCLWeightTransferUpdateInfo(names=["w"], dtype_names=["float32"], shapes=[[1]], packed=packed)

    def receive(**kwargs):
        assert list(kwargs["iterator"]) == [("w", ([1], torch.float32))]
        assert "device" not in kwargs  # Keep the existing packed helper interface.
        kwargs["post_unpack_func"]([("w", torch.ones(1))])

    with patch("vllm_ascend.distributed.weight_transfer.hccl_engine.packed_broadcast_consumer", side_effect=receive):
        engine.receive_weights(info)
    assert engine.model.load_weights.call_args.args[0][0][0] == "w"


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("reuse_metadata", [False, True])
def test_worker_receives_two_updates(packed, reuse_metadata):
    engine = _make_engine()
    engine._init_info = HCCLWeightTransferInitInfo(
        master_address="host", master_port=1234, rank_offset=1, world_size=2, packed=packed
    )
    engine.model_update_group = MagicMock()
    full = HCCLWeightTransferUpdateInfo(names=["w"], dtype_names=["float32"], shapes=[[1]])
    empty = HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[])
    received = []

    def receive(**kwargs):
        received.extend(list(kwargs["iterator"]))

    with patch("vllm_ascend.distributed.weight_transfer.hccl_engine.packed_broadcast_consumer", side_effect=receive):
        engine.receive_weights(full)
        engine.receive_weights(empty if reuse_metadata else full)

    if packed:
        assert received == [("w", ([1], torch.float32))] * 2
    else:
        assert engine.model_update_group.broadcast.call_count == 2
        assert engine.model.load_weights.call_count == 2


def test_worker_metadata_is_per_model_and_cleared_on_reinit():
    engine = _make_engine()
    engine.parallel_config = SimpleNamespace(data_parallel_index=0, world_size=1, rank=0)
    init = HCCLWeightTransferInitInfo(master_address="host", master_port=1234, rank_offset=1, world_size=2)
    full = HCCLWeightTransferUpdateInfo(names=["w"], dtype_names=["float32"], shapes=[[1]])
    empty = HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[])
    with patch.object(engine, "_stateless_init_process_group", return_value=MagicMock()):
        engine.init_transfer_engine(init)
        original_model = engine.model
        engine.receive_weights(full)
        engine.model = MagicMock()
        engine.receive_weights(empty)
        engine.model.load_weights.assert_not_called()
        engine.model = original_model
        engine.receive_weights(empty)
        assert original_model.load_weights.call_count == 2
        engine.init_transfer_engine(init)
        engine.receive_weights(empty)
        assert original_model.load_weights.call_count == 2
        engine.model_update_group.broadcast.reset_mock()
        engine.receive_weights(full)
        engine.model_update_group.broadcast.assert_called_once()


@pytest.mark.parametrize("mode,packed", [("unknown", True), ("bounded", False), ("bounded", None)])
def test_rejects_invalid_bounded_configuration(mode, packed):
    args = dict(master_address="host", master_port=1234, world_size=2, packed=packed, packed_transfer_mode=mode)
    with pytest.raises(ValueError, match="packed"):
        HCCLWeightTransferInitInfo(rank_offset=1, **args)
    with pytest.raises(ValueError, match="packed"):
        HCCLTrainerInitInfo(rank=0, **args)


def test_bounded_handshake_is_explicit_and_rejected_by_legacy_peer():
    info = HCCLTrainerInitInfo(
        rank=0, master_address="host", master_port=1234, world_size=2, packed_transfer_mode="bounded"
    )
    client = MagicMock()
    group = MagicMock()

    def legacy_peer(payload):
        assert payload["packed_transfer_mode"] == "bounded"
        NCCLWeightTransferInitInfo(**payload)

    client.init_weight_transfer_engine.side_effect = legacy_peer
    with (
        patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init", return_value=group),
        pytest.raises(TypeError, match="packed_transfer_mode"),
    ):
        HCCLTrainerWeightTransferEngine.trainer_init(info, client=client, source=MagicMock())
    group.close.assert_called_once_with()


def test_bounded_worker_uses_native_loader_and_metadata_cache():
    engine = _make_engine()
    engine.model_config.quantization = None
    engine._init_info = HCCLWeightTransferInitInfo(
        master_address="host",
        master_port=1234,
        rank_offset=1,
        world_size=2,
        packed=True,
        packed_transfer_mode="bounded",
        packed_buffer_size_bytes=13,
        packed_num_buffers=2,
    )
    engine.model_update_group = MagicMock()
    full = HCCLWeightTransferUpdateInfo(names=["w"], dtype_names=["float32"], shapes=[[32]])
    received = []

    def receive(**kwargs):
        received.append(list(kwargs["metadata"]))
        assert kwargs["post_unpack_func"] == engine.model.load_weights
        assert kwargs["buffer_size_bytes"] == 13
        assert kwargs["num_buffers"] == 2

    with patch("vllm_ascend.distributed.weight_transfer.hccl_engine.bounded_broadcast_consumer", side_effect=receive):
        engine.receive_weights(full)
        engine.receive_weights(HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[]))
    assert received == [[("w", ([32], torch.float32))]] * 2
    assert torch.npu.Stream.call_count == 3
    with pytest.raises(TypeError, match="packed_transfer_mode"):
        HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[], packed_transfer_mode="legacy")


@pytest.mark.parametrize("name,value", [("packed_buffer_size_bytes", 64), ("packed_num_buffers", 3)])
def test_bounded_defaults_are_fixed_for_the_session(name, value):
    engine = _make_engine()
    engine._init_info = HCCLWeightTransferInitInfo(
        master_address="host",
        master_port=1234,
        rank_offset=1,
        world_size=2,
        packed=True,
        packed_transfer_mode="bounded",
    )
    with pytest.raises(ValueError, match=name):
        engine._wire_params(HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[], **{name: value}))


def test_bounded_failure_closes_worker_session():
    engine = _make_engine()
    engine._init_info = HCCLWeightTransferInitInfo(
        master_address="host",
        master_port=1234,
        rank_offset=1,
        world_size=2,
        packed=True,
        packed_transfer_mode="bounded",
    )
    group = engine.model_update_group = MagicMock()
    with (
        patch.object(NCCLWeightTransferEngine, "update_weights", side_effect=RuntimeError("copy failed")),
        pytest.raises(RuntimeError, match="copy failed"),
    ):
        engine.update_weights({})
    assert engine.model_update_group is None
    group.close.assert_called_once_with()


def test_bounded_init_rejects_quantized_model_before_rendezvous():
    engine = _make_engine()
    engine.model_config.quantization = "awq"
    info = HCCLWeightTransferInitInfo(
        master_address="host",
        master_port=1234,
        rank_offset=1,
        world_size=2,
        packed=True,
        packed_transfer_mode="bounded",
    )
    with (
        patch.object(engine, "_stateless_init_process_group") as rendezvous,
        pytest.raises(ValueError, match="non-quantized"),
    ):
        engine.init_transfer_engine(info)
    rendezvous.assert_not_called()


def test_bounded_trainer_passes_metadata_and_reuses_session_streams():
    engine = _trainer(True)
    engine.model_update_group = MagicMock()
    engine.packed_transfer_mode = "bounded"
    engine.packed_num_buffers = 2
    metadata = [ParamMeta(name="w", dtype=torch.float32, shape=(32,))]
    pair = ("w", torch.arange(32, dtype=torch.float32))
    calls = []

    def broadcast(**kwargs):
        assert list(kwargs["metadata"]) == [("w", ((32,), torch.float32))]
        received = list(kwargs["iterator"])
        assert len(received) == 1 and received[0][0] == "w"
        assert received[0][1] is pair[1]
        assert kwargs["group"] is engine.model_update_group
        assert kwargs["src"] == 0
        calls.append(kwargs["streams"])

    namespace = "vllm_ascend.distributed.weight_transfer.hccl_engine"
    with (
        patch.object(engine, "_checked_iter", side_effect=lambda *_: iter([pair])),
        patch(f"{namespace}.bounded_broadcast_producer", side_effect=broadcast),
        patch(f"{namespace}.packed_broadcast_producer") as legacy,
    ):
        for _ in range(2):
            engine._broadcast(metadata, 0)
    legacy.assert_not_called()
    assert calls[0] is calls[1]
    assert len(calls[0]) == 2
    assert torch.npu.Stream.call_count == 2
