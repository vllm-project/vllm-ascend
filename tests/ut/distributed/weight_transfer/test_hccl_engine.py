# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager, nullcontext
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
from vllm.model_executor.model_loader.reload import lifecycle
from vllm.model_executor.model_loader.reload.direct import record_checkpoint_layout, track_loaded_params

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
            SimpleNamespace(device=lambda _: nullcontext(), current_stream=MagicMock(), empty_cache=MagicMock()),
            create=True,
        ),
        patch("torch.accelerator.current_device_index", return_value=0),
        # empty_cache() asserts when no allocator is initialized (CPU-only run).
        patch("torch.accelerator.empty_cache"),
    ):
        yield


def _make_engine():
    engine = object.__new__(HCCLWeightTransferEngine)
    engine.model = MagicMock()
    engine.model_config = MagicMock()
    engine.device = torch.device("cpu")
    engine.rank_offset = 1
    engine._last_update_info = {}
    # Match the upstream constructor's disabled load-plan state.
    engine._plan_metadata = None
    engine._plan_manifest = None
    engine._plan = None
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
    assert (
        HCCLTrainerWeightTransferEngine.trainer_init.__func__ is NCCLTrainerWeightTransferEngine.trainer_init.__func__
    )
    assert HCCLTrainerWeightTransferEngine._broadcast_plan is NCCLTrainerWeightTransferEngine._broadcast_plan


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
@pytest.mark.parametrize("use_load_plan", [False, True])
def test_trainer_init_builds_rank_zero_handshake(sender, packed, use_load_plan):
    info = HCCLTrainerInitInfo(
        rank=0 if sender else 1,
        master_address="host",
        master_port=1234,
        world_size=3,
        packed=packed,
        use_load_plan=use_load_plan,
    )
    source = MagicMock(metadata=[ParamMeta("w", torch.float32, (2,))])
    client = MagicMock()
    with (
        patch.dict(WeightTransferTrainerFactory._registry, {"hccl": lambda: HCCLTrainerWeightTransferEngine}),
        patch("torch.accelerator.current_device_index", return_value=0),
        patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init", return_value=MagicMock()) as init,
    ):
        engine = WeightTransferTrainerFactory.trainer_init(info, client=client, source=source)
    assert engine.is_sender is sender
    if sender:
        payload = client.init_weight_transfer_engine.call_args.args[0]
        assert payload["rank_offset"] == 1
        assert payload["packed"] is packed
        assert payload["use_load_plan"] is use_load_plan
        assert payload.get("metadata") == ([("w", "float32", [2])] if use_load_plan else None)
        assert init.call_args.kwargs["rank"] == 0
    else:
        client.init_weight_transfer_engine.assert_not_called()
        assert client.method_calls == []
        init.assert_not_called()

    if use_load_plan:
        # Every rank must reject drift before an RPC, broadcast or trainer-side gather.
        client.reset_mock()
        source.metadata = [ParamMeta("w", torch.bfloat16, (2,))]
        with pytest.raises(ValueError, match="declared at init as"):
            engine.send_weights()
        assert client.method_calls == []
        source.iter_full.assert_not_called()


@pytest.mark.parametrize("engine_cls", [HCCLTrainerWeightTransferEngine, SparseHCCLTrainerWeightTransferEngine])
@pytest.mark.parametrize("paused", [False, True])
def test_trainer_init_preserves_caller_pause(engine_cls, paused):
    info = engine_cls.init_info_cls(rank=0, master_address="host", master_port=1234, world_size=2)
    source = MagicMock() if engine_cls is HCCLTrainerWeightTransferEngine else None
    client = MagicMock()
    client.is_paused.return_value = paused
    with patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init") as init:
        if engine_cls is SparseHCCLTrainerWeightTransferEngine and not vllm_version_is("0.36.0"):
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
    if not vllm_version_is("0.36.0"):
        if not paused:
            expected = [call.pause_generation(mode="keep", clear_cache=False), *expected, call.resume_generation()]
        expected.insert(0, call.is_paused())
    assert client.method_calls == expected


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="Trainer-managed pauses were added in vLLM #69034")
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
    engine.model_update_group = MagicMock(rank=0)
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
    engine.device = torch.device("cpu")
    seen = []
    active_device = None

    @contextmanager
    def fake_device(dev):
        nonlocal active_device
        prev, active_device = active_device, dev
        try:
            yield
        finally:
            active_device = prev

    def source():
        seen.append(active_device)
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
        patch.object(torch, "npu", SimpleNamespace(device=fake_device), create=True),
        patch.object(engine, "_post_send_sync"),
    ):
        engine.send_weights()
    assert seen == [engine.device]
    assert active_device is None
    assert engine.client.method_calls == []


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
        if not vllm_version_is("0.36.0"):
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


class _PlanModel(torch.nn.Module):
    """Map a checkpoint name to one live parameter and record ordinary loader visits."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        self.visits = []

    def load_weights(self, weights):
        for name, weight in weights:
            self.visits.append(name)
            self.w.copy_(weight)
        return {"w"}


def _plan_engine(model):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_index=0, world_size=1, rank=0),
        model_config=SimpleNamespace(
            word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.float32
        ),
    )
    transfer_config = SimpleNamespace(allow_partial_updates=False)
    return HCCLWeightTransferEngine(transfer_config, config, torch.device("cpu"), model)


@pytest.fixture
def plan_group():
    with (
        patch("vllm.distributed.utils.StatelessProcessGroup.create"),
        patch("vllm_ascend.distributed.device_communicators.pyhccl.PyHcclCommunicator") as group,
    ):
        group.return_value.disabled = False
        yield group.return_value


@pytest.fixture
def plan_info():
    return HCCLWeightTransferInitInfo(
        master_address="host",
        master_port=1234,
        rank_offset=1,
        world_size=2,
        use_load_plan=True,
        metadata=[("w", "float32", [2])],
    )


@pytest.mark.parametrize(
    "missing_metadata, error, match", [(True, ValueError, "metadata"), (False, RuntimeError, "layerwise")]
)
def test_worker_refuses_invalid_plan_after_rendezvous(plan_group, plan_info, missing_metadata, error, match):
    engine = _plan_engine(_PlanModel())
    if missing_metadata:
        # Isolate missing metadata from a model without a direct reload layout.
        record_checkpoint_layout(engine.model)
        plan_info.metadata = None
    with pytest.raises(error, match=match):
        engine.init_transfer_engine(plan_info)
    plan_group.close.assert_called_once()
    assert engine.model_update_group is None
    assert engine.model.visits == []


@pytest.fixture
def plan_worker(monkeypatch, plan_group):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    model = _PlanModel()
    # As at dummy startup, the first update establishes the required parameters.
    track_loaded_params(model)
    record_checkpoint_layout(model)
    return _plan_engine(model)


@pytest.mark.parametrize("packed", [False, True])
def test_worker_reuses_target_plan_across_draft_and_cached_updates(plan_worker, plan_info, packed):
    engine = plan_worker
    target, draft = engine.model, _PlanModel()
    record_checkpoint_layout(draft)
    address = target.w.data_ptr()
    engine.init_transfer_engine(replace(plan_info, packed=packed))
    assert target.visits == []

    def update(name, value):
        expected = torch.tensor([value, -value], dtype=torch.float32)

        def receive(**kwargs):
            [(key, _)] = kwargs["iterator"]
            assert kwargs["load_plan"] is (engine._plan if engine.model is target else None)
            kwargs["post_unpack_func"]([(key, expected)])

        engine.model_update_group.broadcast.side_effect = lambda tensor, **kw: tensor.copy_(expected)
        info = HCCLWeightTransferUpdateInfo()
        if name is not None:
            info = HCCLWeightTransferUpdateInfo(names=[name], dtype_names=["float32"], shapes=[[2]])
        with patch(
            "vllm_ascend.distributed.weight_transfer.hccl_engine.packed_broadcast_consumer", side_effect=receive
        ) as consume:
            engine.start_weight_update()
            engine.receive_weights(info)
            engine.finish_weight_update()
        assert consume.called is packed
        torch.testing.assert_close(engine.model.w, expected)

    update("w", 1)
    assert target._required_params == {"w"}
    original = target.w.clone()
    engine.set_weight_update_target(draft, engine.model_config)
    update("draft_w", 2)
    assert draft.visits == ["draft_w"]
    torch.testing.assert_close(target.w, original)
    engine.reset_weight_update_target()
    update(None, 3)
    # Only the first target update traces load_weights. Both writes must use the plan.
    assert target.visits == ["w"]
    assert target.w.data_ptr() == address

    engine.init_transfer_engine(replace(plan_info, packed=packed, metadata=[("new_w", "float32", [2])]))
    update("new_w", 4)
    assert target.visits == ["w", "new_w"]
    engine.shutdown()
    assert engine._plan is engine._plan_metadata is engine._plan_manifest is None


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"names": ["unknown"]}, "not declared"),
        ({"shapes": [[3]]}, "declared at init as"),
        ({"dtype_names": ["bfloat16"]}, "declared at init as"),
        ({"src": 1}, "src"),
    ],
)
def test_worker_rejects_invalid_update_before_broadcast(plan_worker, plan_info, overrides, match):
    engine = plan_worker
    engine.init_transfer_engine(plan_info)
    engine.start_weight_update()
    update = HCCLWeightTransferUpdateInfo(names=["w"], dtype_names=["float32"], shapes=[[2]])
    with pytest.raises(ValueError, match=match):
        engine.receive_weights(replace(update, **overrides))
    engine.model_update_group.broadcast.assert_not_called()


@pytest.mark.parametrize(
    "rank_offset,world_size,match",
    [
        (0, 2, "rank_offset >= 1"),
        (True, 2, "rank_offset >= 1"),
        (2, 2, "exceeding rank_offset"),
        (1, True, "exceeding rank_offset"),
    ],
)
def test_worker_init_validates_rank_offset_and_world_size(rank_offset, world_size, match):
    engine = _make_engine()
    engine.parallel_config = SimpleNamespace(data_parallel_index=0, world_size=1, rank=0)
    init = HCCLWeightTransferInitInfo(
        master_address="host", master_port=1234, rank_offset=rank_offset, world_size=world_size
    )
    with (
        patch.object(engine, "_stateless_init_process_group") as create_group,
        pytest.raises(ValueError, match=match),
    ):
        engine.init_transfer_engine(init)
    create_group.assert_not_called()


@pytest.mark.parametrize("packed", [False, True])
def test_worker_multi_source_caches_metadata_per_model_and_src(packed):
    engine = _make_engine()
    engine.parallel_config = SimpleNamespace(data_parallel_index=0, world_size=1, rank=0)
    init = HCCLWeightTransferInitInfo(
        master_address="host", master_port=1234, rank_offset=2, world_size=4, packed=packed
    )
    target = engine.model
    draft = MagicMock()
    received: list[tuple[Any, int, list[str]]] = []

    def receive(**kwargs):
        names = [name for name, _ in kwargs["iterator"]]
        received.append((engine.model, kwargs["src"], names))

    def send(model, src, names=None):
        engine.model = model
        info = HCCLWeightTransferUpdateInfo(
            names=[] if names is None else names,
            dtype_names=[] if names is None else ["float32"] * len(names),
            shapes=[] if names is None else [[1]] * len(names),
            src=src,
        )
        engine.receive_weights(info)

    with (
        patch.object(engine, "_stateless_init_process_group", return_value=MagicMock()),
        patch("vllm_ascend.distributed.weight_transfer.hccl_engine.packed_broadcast_consumer", side_effect=receive),
    ):
        engine.init_transfer_engine(init)
        for bad_src in (-1, 2, True):
            with pytest.raises(ValueError, match=r"sender rank in \[0, 2\)"):
                send(target, bad_src, ["bad"])

        send(target, 0, ["t0"])
        send(target, 1, ["t1"])
        send(draft, 0, ["d0"])
        send(draft, 1, ["d1"])
        send(draft, 1)
        send(target, 0)
        send(draft, 0)
        send(target, 1)

        if packed:
            expected_order = [
                (target, 0, ["t0"]),
                (target, 1, ["t1"]),
                (draft, 0, ["d0"]),
                (draft, 1, ["d1"]),
                (draft, 1, ["d1"]),
                (target, 0, ["t0"]),
                (draft, 0, ["d0"]),
                (target, 1, ["t1"]),
            ]
            assert received == expected_order
        else:
            assert [c.kwargs["src"] for c in engine.model_update_group.broadcast.call_args_list] == [
                0,
                1,
                0,
                1,
                1,
                0,
                0,
                1,
            ]
            assert [c.args[0][0][0] for c in target.load_weights.call_args_list] == ["t0", "t1", "t0", "t1"]
            assert [c.args[0][0][0] for c in draft.load_weights.call_args_list] == ["d0", "d1", "d1", "d0"]

        engine.init_transfer_engine(init)
        received.clear()
        engine.model_update_group.broadcast.reset_mock()
        send(target, 0)
        send(target, 1)
        if packed:
            assert received == [(target, 0, []), (target, 1, [])]
        else:
            engine.model_update_group.broadcast.assert_not_called()


def _two_stage_meta():
    return [
        ParamMeta("stage0.weight", torch.float32, (2,), owners=(0, 1)),
        ParamMeta("stage1.weight", torch.float32, (3,), owners=(2, 3)),
    ]


@pytest.mark.parametrize("rank,group_rank", [(0, 0), (1, None), (2, 1), (3, None)])
@pytest.mark.parametrize("use_load_plan", [False, True])
def test_trainer_init_supports_multi_source_ownership(rank, group_rank, use_load_plan):
    source = MagicMock()
    source.implements_iter_full.return_value = True
    source.metadata = _two_stage_meta()
    client = MagicMock()
    info = HCCLTrainerInitInfo(
        rank=rank, master_address="host", master_port=1234, world_size=4, use_load_plan=use_load_plan
    )
    with patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init", return_value=MagicMock()) as init:
        engine = HCCLTrainerWeightTransferEngine.trainer_init(info, client=client, source=source)
    if group_rank is None:
        init.assert_not_called()
        client.init_weight_transfer_engine.assert_not_called()
        assert engine.model_update_group is None
    elif rank == 0:
        payload = client.init_weight_transfer_engine.call_args.args[0]
        assert payload["rank_offset"] == 2
        assert payload["use_load_plan"] is use_load_plan
        expected_meta = (
            [("stage0.weight", "float32", [2]), ("stage1.weight", "float32", [3])] if use_load_plan else None
        )
        assert payload.get("metadata") == expected_meta
        assert init.call_args.kwargs["rank"] == 0
    else:
        client.init_weight_transfer_engine.assert_not_called()
        assert init.call_args.kwargs["rank"] == group_rank

    if use_load_plan:
        # Every rank must reject manifest drift before any RPC, broadcast, or gather.
        client.reset_mock()
        source.metadata = [
            ParamMeta("stage0.weight", torch.bfloat16, (2,), owners=(0, 1)),
            ParamMeta("stage1.weight", torch.float32, (3,), owners=(2, 3)),
        ]
        with pytest.raises(ValueError, match="declared at init as"):
            engine.send_weights()
        assert client.method_calls == []
        source.iter_full.assert_not_called()


class _TwoStagePlanModel(torch.nn.Module):
    """Map two disjoint checkpoint weights to live parameters and record loader visits."""

    def __init__(self):
        super().__init__()
        self.w0 = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        self.w1 = torch.nn.Parameter(torch.zeros(3), requires_grad=False)
        self.visits = []

    def load_weights(self, weights):
        loaded = set()
        for name, weight in weights:
            self.visits.append(name)
            getattr(self, name).copy_(weight)
            loaded.add(name)
        return loaded


@pytest.mark.parametrize("packed", [False, True])
def test_worker_reuses_target_plan_across_multi_source_and_cached_updates(monkeypatch, plan_group, packed):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    target = _TwoStagePlanModel()
    track_loaded_params(target)
    record_checkpoint_layout(target)
    engine = _plan_engine(target)
    init = HCCLWeightTransferInitInfo(
        master_address="host",
        master_port=1234,
        rank_offset=2,
        world_size=4,
        packed=packed,
        use_load_plan=True,
        metadata=[("w0", "float32", [2]), ("w1", "float32", [3])],
    )
    engine.init_transfer_engine(init)
    addr_w0, addr_w1 = target.w0.data_ptr(), target.w1.data_ptr()

    def apply_slice(src, name, values, *, send_meta=True):
        expected = torch.tensor(values, dtype=torch.float32)

        def receive(**kwargs):
            assert kwargs["src"] == src
            assert kwargs["load_plan"] is engine._plan
            [(key, _)] = kwargs["iterator"]
            kwargs["post_unpack_func"]([(key, expected)])

        engine.model_update_group.broadcast.side_effect = lambda tensor, **kw: tensor.copy_(expected)
        info = HCCLWeightTransferUpdateInfo(
            names=[name] if send_meta else [],
            dtype_names=["float32"] if send_meta else [],
            shapes=[list(expected.shape)] if send_meta else [],
            src=src,
        )
        with patch(
            "vllm_ascend.distributed.weight_transfer.hccl_engine.packed_broadcast_consumer", side_effect=receive
        ) as consume:
            engine.receive_weights(info)
        assert consume.called is packed
        if not packed:
            assert engine.model_update_group.broadcast.call_args.kwargs["src"] == src
        torch.testing.assert_close(getattr(target, name), expected)

    engine.start_weight_update()
    apply_slice(0, "w0", [1.0, -1.0])
    apply_slice(1, "w1", [2.0, -2.0, 3.0])
    engine.finish_weight_update()
    assert target.visits == ["w0", "w1"]
    assert target._required_params == {"w0", "w1"}
    plan_id = id(engine._plan)

    # Invalid src and manifest drift must fail before broadcast and must not pollute cache.
    engine.start_weight_update()
    engine.model_update_group.broadcast.reset_mock()
    for bad_src in (-1, 2, True):
        with pytest.raises(ValueError, match=r"sender rank in \[0, 2\)"):
            engine.receive_weights(
                HCCLWeightTransferUpdateInfo(names=["w0"], dtype_names=["float32"], shapes=[[2]], src=bad_src)
            )
    with pytest.raises(ValueError, match="declared at init as"):
        engine.receive_weights(
            HCCLWeightTransferUpdateInfo(names=["w1"], dtype_names=["bfloat16"], shapes=[[3]], src=1)
        )
    engine.model_update_group.broadcast.assert_not_called()

    # Round 2 reuses cached metadata per (model, src) and the same LoadPlan in place.
    apply_slice(0, "w0", [4.0, -4.0], send_meta=False)
    apply_slice(1, "w1", [5.0, -5.0, 6.0], send_meta=False)
    engine.finish_weight_update()
    assert target.visits == ["w0", "w1"]
    assert id(engine._plan) == plan_id
    assert target.w0.data_ptr() == addr_w0
    assert target.w1.data_ptr() == addr_w1


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("group_rank,src,is_local_src", [(1, 1, True), (1, 0, False)])
def test_trainer_broadcast_and_discard_multi_source(packed, group_rank, src, is_local_src):
    engine = _trainer(sender=False)
    engine.device = torch.device("cpu")
    engine.model_update_group = MagicMock(rank=group_rank)
    engine.packed = packed
    meta = [ParamMeta("w", torch.float32, (2,), owners=(2,))]
    tensor = MagicMock()
    tensor.detach.return_value.to.return_value.contiguous.return_value = torch.ones(2)
    stream = MagicMock()
    namespace = "vllm_ascend.distributed.weight_transfer.hccl_engine"
    with (
        patch.object(
            torch, "npu", SimpleNamespace(device=lambda _: nullcontext(), current_stream=lambda: stream), create=True
        ),
        patch.object(engine, "_checked_iter", return_value=iter([("w", tensor)])),
        patch(f"{namespace}.packed_broadcast_producer") as producer,
        patch(f"{namespace}.packed_broadcast_consumer") as consumer,
    ):
        engine._broadcast(meta, src)
    if is_local_src:
        consumer.assert_not_called()
        if packed:
            producer.assert_called_once()
            assert producer.call_args.kwargs["src"] == src
        else:
            assert engine.model_update_group.broadcast.call_args.kwargs["src"] == src
            stream.synchronize.assert_called_once_with()
    else:
        producer.assert_not_called()
        consumer.assert_not_called()
        assert engine.model_update_group.broadcast.call_args.kwargs["src"] == src
        assert engine.model_update_group.broadcast.call_args.kwargs["stream"] is stream
        if packed:
            received = engine.model_update_group.broadcast.call_args.args[0]
            assert received.dtype == torch.uint8
            assert received.numel() == 8
        stream.synchronize.assert_called_once_with()


def test_trainer_discard_packed_reuses_single_buffer_and_skips_empty_chunks():
    engine = _trainer(sender=False)
    engine.device = torch.device("cpu")
    engine.packed = True
    engine.packed_buffer_size_bytes = 32
    stream = MagicMock()
    recorded: list[tuple[int, int, int, int, Any]] = []

    def record_broadcast(tensor, *, src, stream):
        # Record metadata/pointers only so the stub does not extend tensor lifetime.
        storage = tensor.untyped_storage()
        recorded.append((tensor.numel(), storage.nbytes(), storage.data_ptr(), src, stream))

    engine.model_update_group = SimpleNamespace(rank=1, broadcast=record_broadcast)
    npu_stub = SimpleNamespace(device=lambda _: nullcontext(), current_stream=lambda: stream)

    # 1. Equal-size cross-chunk split with leading empty tensor.
    meta = [
        ParamMeta("empty", torch.float32, (0,), owners=(0,)),
        ParamMeta("a", torch.float32, (4,), owners=(0,)),  # 16 B
        ParamMeta("b", torch.float32, (12,), owners=(0,)),  # 48 B -> splits across chunks
    ]
    with (
        patch.object(torch, "npu", npu_stub, create=True),
        patch("vllm_ascend.distributed.weight_transfer.hccl_engine.packed_broadcast_consumer") as consumer,
    ):
        engine._discard(meta, src=0)
    consumer.assert_not_called()
    assert [r[0] for r in recorded] == [32, 32]
    assert [r[1] for r in recorded] == [32, 32]
    assert recorded[0][2] == recorded[1][2]
    assert all(r[3] == 0 and r[4] is stream for r in recorded)
    assert stream.synchronize.call_count == 2

    # 2. Short full chunk (20 B) followed by full capacity chunk (32 B): no reallocation.
    recorded.clear()
    stream.synchronize.reset_mock()
    growth_meta = [
        ParamMeta("p0", torch.float32, (5,), owners=(0,)),  # 20 B, full=True (alignment slack)
        ParamMeta("p1", torch.float32, (8,), owners=(0,)),  # 32 B, full=True
    ]
    with patch.object(torch, "npu", npu_stub, create=True):
        engine._discard(growth_meta, src=0)
    assert [r[0] for r in recorded] == [20, 32]
    assert [r[1] for r in recorded] == [32, 32]
    assert recorded[0][2] == recorded[1][2]
    assert all(r[3] == 0 and r[4] is stream for r in recorded)
    assert stream.synchronize.call_count == 2

    # 3. Single small non-full tail allocates exact nbytes rather than full capacity.
    recorded.clear()
    stream.synchronize.reset_mock()
    with patch.object(torch, "npu", npu_stub, create=True):
        engine._discard([ParamMeta("tiny", torch.float32, (2,), owners=(0,))], src=0)
    assert [(r[0], r[1], r[3]) for r in recorded] == [(8, 8, 0)]
    assert stream.synchronize.call_count == 1

    # 4. Empty-only input performs no broadcast or sync.
    recorded.clear()
    stream.synchronize.reset_mock()
    with patch.object(torch, "npu", npu_stub, create=True):
        engine._discard([ParamMeta("only_empty", torch.float32, (0,), owners=(0,))], src=0)
    assert recorded == []
    stream.synchronize.assert_not_called()


def test_trainer_discard_requires_group_and_syncs_each_unpacked_param():
    engine = _trainer(sender=False)
    engine.device = torch.device("cpu")
    meta = [
        ParamMeta("a", torch.float32, (2,), owners=(0,)),
        ParamMeta("b", torch.float32, (3,), owners=(0,)),
    ]
    with pytest.raises(RuntimeError, match="not initialized"):
        engine._discard(meta, src=0)

    engine.model_update_group = MagicMock(rank=1)
    engine.packed = False
    stream = MagicMock()
    npu_stub = SimpleNamespace(device=lambda _: nullcontext(), current_stream=lambda: stream)
    with patch.object(torch, "npu", npu_stub, create=True):
        engine._discard(meta, src=0)
    assert [c.kwargs["src"] for c in engine.model_update_group.broadcast.call_args_list] == [0, 0]
    assert all(c.kwargs["stream"] is stream for c in engine.model_update_group.broadcast.call_args_list)
    assert stream.synchronize.call_count == 2


@pytest.mark.parametrize("rank", [0, 2])
def test_trainer_send_weights_multi_source_round_trip(rank):
    source = MagicMock()
    source.metadata = _two_stage_meta()
    source.iter_full.return_value = (
        [("stage0.weight", torch.ones(2))] if rank == 0 else [("stage1.weight", torch.ones(3))]
    )
    engine = HCCLTrainerWeightTransferEngine(
        client=MagicMock(),
        source=source,
        is_sender=(rank == 0),
        rank=rank,
        device=torch.device("cpu"),
        packed=False,
    )
    engine.model_update_group = MagicMock(rank=0 if rank == 0 else 1)
    engine.client.is_paused.return_value = True
    stream = MagicMock()
    npu_stub = SimpleNamespace(
        device=lambda _: nullcontext(),
        current_stream=lambda: stream,
        is_available=lambda: False,
    )
    with patch.object(torch, "npu", npu_stub, create=True):
        engine.send_weights()

    assert [c.kwargs["src"] for c in engine.model_update_group.broadcast.call_args_list] == [0, 1]
    if rank == 0:
        payloads = [c.args[0] for c in engine.client.update_weights.call_args_list]
        assert len(payloads) == 2
        assert payloads[0]["names"] == ["stage0.weight"]
        assert "src" not in payloads[0]
        assert payloads[1]["names"] == ["stage1.weight"]
        assert payloads[1]["src"] == 1
    else:
        engine.client.update_weights.assert_not_called()


def test_release_group_preserves_original_error_but_raises_on_direct_shutdown():
    engine = _trainer()
    group = MagicMock()
    group.close.side_effect = RuntimeError("close boom")
    engine.model_update_group = group
    with pytest.raises(RuntimeError, match="close boom"):
        engine.shutdown()
    assert engine.model_update_group is None

    source = MagicMock()
    source.implements_iter_full.return_value = True
    source.metadata = [ParamMeta("w", torch.float32, (1,), owners=(0,))]
    client = MagicMock()
    client.is_paused.return_value = True
    client.init_weight_transfer_engine.side_effect = RuntimeError("worker refused")
    init_group = MagicMock()
    init_group.close.side_effect = RuntimeError("close boom")
    info = HCCLTrainerInitInfo(rank=0, master_address="host", master_port=1234, world_size=2)
    with (
        patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init", return_value=init_group),
        pytest.raises(RuntimeError, match="worker refused"),
    ):
        HCCLTrainerWeightTransferEngine.trainer_init(info, client=client, source=source)
    init_group.close.assert_called_once_with()
