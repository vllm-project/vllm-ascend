# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from dataclasses import replace
from threading import Event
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

from vllm_ascend.distributed.weight_transfer import hccl_common
from vllm_ascend.distributed.weight_transfer.hccl_common import HCCLWeightTransferInitInfo
from vllm_ascend.distributed.weight_transfer.hccl_engine import (
    HCCLTrainerInitInfo,
    HCCLTrainerWeightTransferEngine,
    HCCLWeightTransferEngine,
    HCCLWeightTransferUpdateInfo,
)
from vllm_ascend.distributed.weight_transfer.sparse_hccl_engine import SparseHCCLTrainerWeightTransferEngine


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
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_index=0, world_size=1, rank=0),
        model_config=SimpleNamespace(
            word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.float32
        ),
    )
    transfer_config = SimpleNamespace(allow_partial_updates=False)
    return HCCLWeightTransferEngine(transfer_config, config, torch.device("cpu"), MagicMock())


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
    old_group = MagicMock()
    engine.model_update_group = old_group
    engine.parallel_config = SimpleNamespace(data_parallel_index=1, world_size=2, rank=1)
    init_info = HCCLWeightTransferInitInfo(master_address="127.0.0.1", master_port=12345, rank_offset=1, world_size=5)

    def create_group(*args, **kwargs):
        old_group.close.assert_called_once_with()
        assert engine.model_update_group is None
        return MagicMock()

    with (
        patch("vllm.distributed.weight_transfer.nccl_common.stateless_init_metadata_group") as rendezvous,
        patch.object(hccl_common, "_create_communicator", side_effect=create_group) as init,
    ):
        engine.init_transfer_engine(init_info)

    rendezvous.assert_called_once_with("127.0.0.1", 12345, 4, 5)
    init.assert_called_once_with(rendezvous.return_value, 0)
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
    engine.model_update_group = None
    args: dict[str, Any] = dict(master_address="host", master_port=1234, rank_offset=1, world_size=2)
    update = HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[], **{name: value})
    with patch.object(hccl_common, "worker_init_process_group"):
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
        client=MagicMock(), source=MagicMock(), is_sender=sender, rank=0 if sender else 1, device=torch.device("cpu")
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
    assert engine.rank == info.rank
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


@pytest.mark.parametrize("at_init", [True, False])
def test_trainer_refuses_nonzero_first_owner_before_rendezvous_or_send(at_init):
    info = HCCLTrainerInitInfo(rank=0, master_address="host", master_port=1234, world_size=3, use_load_plan=True)
    source = MagicMock(metadata=[ParamMeta("w", torch.float32, (2,))])
    client = MagicMock()
    with patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init") as init:
        if not at_init:
            engine = HCCLTrainerWeightTransferEngine.trainer_init(info, client=client, source=source)
            init.reset_mock()
            client.reset_mock()
        source.metadata = [ParamMeta("w", torch.float32, (2,), owners=(1,))]
        with pytest.raises(ValueError, match="rank 0|first owner"):
            if at_init:
                HCCLTrainerWeightTransferEngine.trainer_init(info, client=client, source=source)
            else:
                engine.send_weights()
    init.assert_not_called()
    source.iter_full.assert_not_called()
    assert client.method_calls == []


@pytest.mark.parametrize("engine_cls", [HCCLTrainerWeightTransferEngine, SparseHCCLTrainerWeightTransferEngine])
@pytest.mark.parametrize("paused", [False, True])
def test_trainer_init_preserves_caller_pause(engine_cls, paused):
    info = engine_cls.init_info_cls(rank=0, master_address="host", master_port=1234, world_size=2)
    source = MagicMock() if engine_cls is HCCLTrainerWeightTransferEngine else None
    client = MagicMock()
    client.is_paused.return_value = paused
    with patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init") as init:
        if engine_cls is SparseHCCLTrainerWeightTransferEngine and hasattr(info, "use_load_plan"):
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
    worker_info = HCCLWeightTransferInitInfo(**client.init_weight_transfer_engine.call_args.args[0])
    assert (worker_info.rank_offset, worker_info.world_size) == (1, info.world_size)
    assert not worker_info.use_load_plan
    expected = [call.init_weight_transfer_engine(ANY)]
    if hasattr(engine_cls, "_pause_for_init"):
        if not paused:
            expected = [call.pause_generation(mode="keep", clear_cache=False), *expected, call.resume_generation()]
        expected.insert(0, call.is_paused())
    assert client.method_calls == expected


def test_dense_trainer_propagates_endpoint_failure_while_worker_is_waiting():
    """A failed trainer cannot complete the rendezvous that the worker is waiting for."""
    started, release, finished = Event(), Event(), Event()
    info = HCCLTrainerInitInfo(rank=0, master_address="host", master_port=1234, world_size=2)
    client = MagicMock()

    def init_worker(payload):
        started.set()
        release.wait(timeout=5)
        finished.set()

    def fail_endpoint(*args, **kwargs):
        assert started.wait(timeout=5)
        raise RuntimeError("trainer endpoint failed")

    client.init_weight_transfer_engine.side_effect = init_worker
    try:
        with (
            patch.object(hccl_common, "trainer_init", side_effect=fail_endpoint),
            pytest.raises(RuntimeError, match="trainer endpoint failed"),
        ):
            HCCLTrainerWeightTransferEngine.trainer_init(info, client=client, source=MagicMock())
        assert not finished.is_set()
    finally:
        release.set()
    assert finished.wait(timeout=5)


@pytest.mark.parametrize("engine_cls", [HCCLTrainerWeightTransferEngine, SparseHCCLTrainerWeightTransferEngine])
@pytest.mark.parametrize("failure", ["init_weight_transfer_engine", "resume_generation"])
def test_trainer_init_closes_group_on_failure(engine_cls, failure):
    manages_pause = hasattr(engine_cls, "_pause_for_init")
    if failure == "resume_generation" and not manages_pause:
        pytest.skip("Upstream trainer does not manage pauses during initialization")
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
    if manages_pause:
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
    device_context = MagicMock()
    seen = []

    def source():
        device_context.assert_called_once_with(engine.device)
        device_context.return_value.__enter__.assert_called_once()
        device_context.return_value.__exit__.assert_not_called()
        seen.append(True)
        yield "w", None

    iter_source = MagicMock()
    iter_source.iter_full.return_value = source()
    iter_source.__iter__.return_value = source()
    # Main drains ranks outside the transfer group inside send_weights,
    # before any _broadcast call.
    engine.source = iter_source
    iter_source.metadata = []
    with (
        patch.object(torch.npu, "device", device_context),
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
    sync.assert_called_once_with()
    if sender:
        broadcast.assert_called_once_with([param], 0)
        expected = ["start_weight_update", "update_weights", "finish_weight_update"]
        if hasattr(engine, "_pause_for_update"):
            expected = ["is_paused", "pause_generation", *expected, "resume_generation"]
        assert [call[0] for call in engine.client.method_calls] == expected
    else:
        broadcast.assert_not_called()
        engine.source.iter_full.assert_called_once_with()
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
    init = HCCLWeightTransferInitInfo(master_address="host", master_port=1234, rank_offset=1, world_size=2)
    full = HCCLWeightTransferUpdateInfo(names=["w"], dtype_names=["float32"], shapes=[[1]])
    empty = HCCLWeightTransferUpdateInfo(names=[], dtype_names=[], shapes=[])
    with patch.object(hccl_common, "worker_init_process_group"):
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
