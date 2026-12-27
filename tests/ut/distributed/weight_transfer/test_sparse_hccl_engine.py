# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend-specific sparse HCCL configuration and cleanup checks."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.weight_transfer.sparse_hccl_engine import (
    SparseHCCLTrainerInitInfo,
    SparseHCCLTrainerWeightTransferEngine,
    SparseHCCLWeightTransferEngine,
    SparseWeightPatch,
    _checkpoint_weight_loader_view,
    checkpoint_loader_views,
)
from vllm_ascend.utils import vllm_version_is


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "enable_eplb", True),
        ("model_config", "quantization", "awq"),
    ],
)
def test_unsupported_configuration(target, field, value):
    engine = object.__new__(SparseHCCLWeightTransferEngine)
    engine.parallel_config = SimpleNamespace(pipeline_parallel_size=1, enable_eplb=False)
    engine.model_config = SimpleNamespace(quantization=None)
    engine.model = torch.nn.Module()
    setattr(getattr(engine, target), field, value)
    with (
        patch(
            "vllm_ascend.distributed.weight_transfer.sparse_hccl_engine.HCCLWeightTransferEngine.init_transfer_engine"
        ) as initialize,
        pytest.raises(NotImplementedError),
    ):
        engine.init_transfer_engine(MagicMock(use_load_plan=False))
    initialize.assert_not_called()


@pytest.mark.parametrize("engine_class", [SparseHCCLWeightTransferEngine, SparseHCCLTrainerWeightTransferEngine])
def test_shutdown_closes_once(engine_class):
    engine = object.__new__(engine_class)
    group = MagicMock()
    engine.model_update_group = group
    engine.shutdown()
    engine.shutdown()
    group.close.assert_called_once()
    assert engine.model_update_group is None


def make_patch(**kwargs):
    fields = dict(
        name="checkpoint.weight",
        full_shape=(4, 4),
        indices=torch.tensor([0, 15], dtype=torch.int32),
        values=torch.tensor([2.0, 3.0]),
    )
    return SparseWeightPatch(**(fields | kwargs))


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Requires sparse LoadPlan support in vLLM")
def test_sparse_load_plan_round_trip(monkeypatch):
    from vllm.distributed.weight_transfer import ParamMeta
    from vllm.model_executor.model_loader.reload.direct import record_checkpoint_layout

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(4), requires_grad=False)

    def load_weights(weights):
        for name, weight in weights:
            getattr(model, name).data.copy_(weight)
        return {"weight"}

    model.load_weights = load_weights
    record_checkpoint_layout(model)
    original = model.weight.data_ptr()
    client = MagicMock()
    client.is_paused.return_value = True
    info = SparseHCCLTrainerInitInfo(
        "host", 1234, 2, rank=0, use_load_plan=True, metadata=[ParamMeta("weight", torch.float32, (4,))]
    )
    with patch("vllm_ascend.distributed.weight_transfer.hccl_common.trainer_init") as endpoint:
        trainer = SparseHCCLTrainerWeightTransferEngine.trainer_init(info, client=client)
    endpoint.assert_called_once_with(info, rank=0)
    payload = client.init_weight_transfer_engine.call_args.args[0]
    assert payload["metadata"] == [("weight", "float32", [4])]
    assert payload["use_load_plan"] is True
    with pytest.raises(ValueError, match="metadata"):
        trainer.send_weights([make_patch()])
    client.start_weight_update.assert_not_called()

    engine = object.__new__(SparseHCCLWeightTransferEngine)
    engine.model = engine._default_model = model
    engine.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1, enable_eplb=False, data_parallel_index=0, world_size=1, rank=0
    )
    engine.model_config = SimpleNamespace(quantization=None)
    engine.model_update_group = None
    engine.device = torch.device("cpu")
    group = MagicMock(device=engine.device)
    engine._stateless_init_process_group = MagicMock(return_value=group)
    monkeypatch.setattr(torch.npu, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _: nullcontext())
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda _: None)
    worker_info = engine.init_info_cls(**payload)
    engine.init_transfer_engine(worker_info)
    assert engine._plan is None
    engine.start_weight_update()
    plan = engine._plan
    assert plan is not None
    update = engine.update_info_cls(
        names=["weight"], dtype_names=["float32"], shapes=[[4]], num_updates_list=[2], wire_batch_bytes=1024
    )
    with patch.object(model, "load_weights", side_effect=AssertionError("unexpected staging")):
        for value in (1.0, 2.0):
            wire = iter([torch.tensor([0, 3], dtype=torch.int32), torch.tensor([value, -value])])
            group.broadcast.side_effect = lambda tensor, wire=wire, **kwargs: tensor.copy_(next(wire))
            engine.receive_weights(update)
            assert model.weight.data_ptr() == original
            torch.testing.assert_close(model.weight, torch.tensor([value, 0.0, 0.0, -value]))
            engine.start_weight_update()
            assert engine._plan is plan

    engine.shutdown()
    group.close.assert_called_once()
    assert engine._plan is engine._plan_metadata is engine._plan_manifest is None
    trainer.shutdown()


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Requires sparse LoadPlan support in vLLM")
def test_sparse_load_plan_refusal_closes_hccl_group():
    engine = object.__new__(SparseHCCLWeightTransferEngine)
    engine.model_update_group = None
    engine.model = engine._default_model = torch.nn.Module()
    group = MagicMock()
    module = "vllm_ascend.distributed.weight_transfer.sparse_hccl_engine"

    def connect(worker, info):
        worker.model_update_group = group

    with (
        patch(f"{module}.HCCLWeightTransferEngine.init_transfer_engine", connect),
        patch.object(engine, "_validate_model_support"),
        patch(f"{module}._checkpoint_loader_layers", return_value=iter([torch.nn.Module()])),
        pytest.raises(NotImplementedError, match="transposed expert"),
    ):
        engine.init_transfer_engine(SimpleNamespace(use_load_plan=True))
    group.close.assert_called_once()
    assert engine.model_update_group is None
    assert engine._plan is engine._plan_metadata is engine._plan_manifest is None


@pytest.mark.parametrize("empty_only", [False, True])
def test_upstream_broadcast_filters_empty_patches_and_syncs_npu(empty_only):
    from vllm.distributed.weight_transfer import sparse_nccl_engine

    engine = SparseHCCLTrainerWeightTransferEngine(client=MagicMock())
    engine.model_update_group = MagicMock(device=torch.device("cpu"))
    empty = make_patch(indices=torch.empty(0, dtype=torch.int32), values=torch.empty(0))
    full = make_patch()
    stream = MagicMock()
    with (
        patch("vllm_ascend.worker.v2.utils.torch_cuda_wrapper", return_value=nullcontext()) as wrapper,
        patch("torch.cuda.current_stream", return_value=stream),
        patch.object(torch.accelerator, "current_stream", return_value=stream),
        patch("torch.cuda.is_available", return_value=False),
        patch.object(torch.npu, "is_available", return_value=True),
        patch.object(torch.npu, "current_stream", return_value=stream),
    ):
        engine._broadcast_chunk([empty] if empty_only else [empty, full])
    if empty_only:
        wrapper.assert_not_called()
        engine.client.update_weights.assert_not_called()
        engine.model_update_group.broadcast.assert_not_called()
        stream.synchronize.assert_not_called()
    else:
        wrapper.assert_called_once()
        update = dict(names=[full.name], dtype_names=["float32"], shapes=[[4, 4]], num_updates_list=[2])
        update["wire_batch_bytes"] = sparse_nccl_engine._WIRE_BATCH_BYTES
        engine.client.update_weights.assert_called_once_with(update)
        assert engine.model_update_group.broadcast.call_count == 2
        stream.synchronize.assert_called_once()


@pytest.mark.parametrize("failure", [None, "entry", "loading"])
def test_checkpoint_loader_views_unwind_all_layers(monkeypatch, failure):
    events = []

    @contextmanager
    def view(layer):
        if failure == "entry" and layer.name == "second":
            raise RuntimeError("entry")
        events.append(("enter", layer.name))
        try:
            yield
        finally:
            events.append(("exit", layer.name))

    model = torch.nn.Module()
    for name in ("first", "second"):
        layer = torch.nn.Module()
        layer.name = name
        model.add_module(name, layer)
    module = "vllm_ascend.distributed.weight_transfer.sparse_hccl_engine"
    monkeypatch.setattr(f"{module}._checkpoint_loader_layers", lambda model: model.children())
    monkeypatch.setattr(f"{module}._checkpoint_weight_loader_view", view)
    expected = [("enter", "first")]
    if failure != "entry":
        expected.append(("enter", "second"))
    with pytest.raises(RuntimeError, match=failure) if failure else nullcontext(), checkpoint_loader_views(model):
        assert events == expected
        if failure == "loading":
            raise RuntimeError("loading")
    expected += [("exit", name) for _, name in reversed(expected)]
    assert events == expected


@pytest.mark.parametrize("fail", [False, True])
def test_checkpoint_loader_view_preserves_storage_and_restores_layout(monkeypatch, fail):
    monkeypatch.setattr("torch_npu.get_npu_format", lambda parameter: 2, raising=False)
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(torch.zeros(2, 3, 8))
    layer.w2_weight = torch.nn.Parameter(torch.zeros(2, 4, 3))
    addresses = [p.data_ptr() for p in layer.parameters()]
    try:
        with torch.no_grad(), _checkpoint_weight_loader_view(layer):
            assert layer.w13_weight.shape == (2, 8, 3)
            assert layer.w2_weight.shape == (2, 3, 4)
            layer.w13_weight[1, 7, 2] = 9
            layer.w2_weight[0, 2, 3] = 5
            if fail:
                raise RuntimeError("loader failed")
    except RuntimeError:
        assert fail
    assert layer.w13_weight.shape == (2, 3, 8)
    assert layer.w2_weight.shape == (2, 4, 3)
    assert layer.w13_weight[1, 2, 7] == 9
    assert layer.w2_weight[0, 3, 2] == 5
    assert [p.data_ptr() for p in layer.parameters()] == addresses


@pytest.mark.parametrize("nz", [False, True])
def test_checkpoint_loader_view_rejects_unsupported_expert_storage(monkeypatch, nz):
    monkeypatch.setattr("torch_npu.get_npu_format", lambda parameter: 29, raising=False)
    layer = SimpleNamespace()
    if nz:
        layer.w13_weight = layer.w2_weight = torch.nn.Parameter(torch.zeros(2, 3, 4))
    with pytest.raises(NotImplementedError), _checkpoint_weight_loader_view(layer):
        pytest.fail("unsupported layout entered")
