# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU storage/replay contracts, without simulating NPU streams or FIA kernels."""

import gc
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig, EncoderItemSpec

from vllm_ascend.worker import encoder_acl_graph as acl


class RecordingGraph(TorchDispatchMode):
    """Record real CPU tensor operations, including the captured output copy.

    This deliberately models only tensor data flow, not device graph execution.
    Replaying a Python forward alone would miss a copy outside capture.
    """

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        self.ops.append((func, args, kwargs, result))
        return result

    @torch.inference_mode()
    def replay(self):
        for func, args, kwargs, captured in self.ops:
            result = func(*args, **kwargs)
            if isinstance(result, torch.Tensor) and result.data_ptr() != captured.data_ptr():
                captured.copy_(result)


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(acl.torch.npu, "NPUGraph", RecordingGraph)

    @contextmanager
    def graph_context(graph, pool):
        with graph:
            yield

    monkeypatch.setattr(acl.torch.npu, "graph", graph_context)
    monkeypatch.setattr(acl, "update_encoder_graph_params", MagicMock())
    monkeypatch.setattr(acl, "weak_ref_workspaces", MagicMock())
    model = MagicMock()
    model.get_encoder_cudagraph_config.return_value = EncoderCudaGraphConfig(
        modalities=["image"], buffer_keys=["pixels", "scale"], out_hidden_size=2
    )
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            encoder_cudagraph_token_budgets=[4, 8],
            encoder_cudagraph_max_vision_items_per_batch=1,
            encoder_cudagraph_max_frames_per_batch=None,
            encoder_cudagraph_max_token_budget=8,
        ),
        model_config=SimpleNamespace(
            multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda _: 0, mm_encoder_tp_mode="tensor")
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )

    def prepare(budget, *args):
        return SimpleNamespace(values={"pixels": torch.full((budget, 2), float(budget)), "scale": torch.tensor(budget)})

    model.prepare_encoder_cudagraph_capture_inputs.side_effect = prepare
    model.encoder_cudagraph_forward.side_effect = lambda values, path: values["pixels"] + values["scale"]
    model.prepare_encoder_cudagraph_replay_buffers.side_effect = lambda kwargs, *args: SimpleNamespace(values=kwargs)
    model.get_encoder_cudagraph_item_specs.side_effect = lambda kwargs: [
        EncoderItemSpec(input_size=len(kwargs["pixels"]), output_tokens=len(kwargs["pixels"]))
    ]
    mgr = acl.EncoderAclGraphManager(config, torch.device("cpu"), torch.float32, model)
    acl.set_encoder_graph_params(mgr.path_token_budgets)
    yield mgr
    mgr.clear()


def capture_pair(mgr, path="default", axis_keys=()):
    mgr._capture_budget_graph(8, path, axis_keys)
    mgr._capture_budget_graph(4, path, axis_keys)
    graphs = mgr._get_graph_set(path)
    return [graphs[(budget, axis_keys) if axis_keys else budget] for budget in (8, 4)]


def same_storage(a, b):
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def test_path_and_axis_groups_do_not_alias(manager):
    original, _ = capture_pair(manager)
    for path, axes in [("other", ()), ("default", ("other-axis",))]:
        isolated, _ = capture_pair(manager, path, axes)
        assert not same_storage(original.input_buffers["pixels"], isolated.input_buffers["pixels"])
        assert not same_storage(original.output_buffer, isolated.output_buffer)


def test_capture_shares_buffers_and_replay_refreshes_outputs(manager):
    large, small = capture_pair(manager)
    assert same_storage(large.input_buffers["pixels"], small.input_buffers["pixels"])
    assert small.input_buffers["pixels"].shape == (4, 2)
    assert torch.all(small.input_buffers["pixels"] == 4)
    assert not same_storage(large.input_buffers["scale"], small.input_buffers["scale"])
    assert large.input_buffers["scale"].item() == 8
    assert same_storage(large.output_buffer, small.output_buffer)
    assert small.output_buffer.shape == (4, 2)
    assert manager._shared_input_keys[("default", ())] == {"pixels"}
    for budget, fill in [(8, 3), (4, 7), (8, 11)]:
        rows = budget - 1
        result = manager._run_budget_graph(
            {"pixels": torch.full((rows, 2), float(fill)), "scale": torch.tensor(fill)}, budget
        )
        assert torch.all(result[:rows] == fill * 2)
        assert torch.all(result[rows:] == fill)
    assert manager.graph_hits == 3


def test_shared_input_cannot_be_omitted(manager):
    capture_pair(manager)
    manager._get_item_specs = lambda _: [object()]
    with pytest.raises(RuntimeError, match="replay must provide"):
        manager._run_budget_graph({"scale": torch.tensor(1)}, 4)
    assert manager.graph_hits == 0


def test_oversize_replay_misses_before_any_copy(manager):
    _, small = capture_pair(manager)
    before = small.input_buffers["pixels"].clone()
    eager_output = torch.ones(5, 2)
    manager.model.encoder_eager_forward.return_value = eager_output
    result = manager._run_budget_graph({"pixels": torch.ones(5, 2), "scale": torch.tensor(10)}, 4)
    assert result is eager_output
    assert manager.graph_misses == 1
    assert torch.equal(before, small.input_buffers["pixels"])
    acl.update_encoder_graph_params.assert_not_called()


def test_clear_releases_backing_and_recapture_uses_new_storage(manager):
    large, small = capture_pair(manager)
    backing = weakref.ref(manager._shared_output_buffers[("default", ())])
    del large, small
    manager.clear()
    gc.collect()
    assert backing() is None
    assert not manager._shared_input_buffers
    assert not manager._shared_output_buffers
    assert not manager._shared_input_keys
    acl.set_encoder_graph_params(manager.path_token_budgets)
    capture_pair(manager)
    output = manager._run_budget_graph({"pixels": torch.ones(4, 2), "scale": torch.tensor(2)}, 4)
    assert torch.all(output == 3)


@pytest.mark.parametrize(
    "modern,expected",
    [
        (False, [0, 2, 6, 0, 0, 0, 0, 0, 0]),
        (True, [0, 2, 6, 6, 6, 6, 6, 6, 6]),
    ],
)
def test_replay_padding_contract(manager, monkeypatch, modern, expected):
    prepare = manager.model.prepare_encoder_cudagraph_capture_inputs.side_effect

    def with_lengths(budget, *args):
        values = prepare(budget, *args).values
        values["cu_seqlens"] = torch.arange(budget + 1, dtype=torch.int32)
        return SimpleNamespace(values=values)

    def pad_lengths(dst, src):
        dst.fill_(99)
        dst[: len(src)].copy_(src)

    def pad_cumulative(dst, src):
        dst[: len(src)].copy_(src)
        dst[len(src) :] = src[-1]

    def get_padding_logic(config, key):
        if not modern:
            pytest.fail("Legacy replay must not call the modern padding resolver")
        return config.padding_logics.get(key, pad_cumulative if key == "cu_seqlens" else manager._copy_padded_buffer)

    # Exercise both API contracts on every vLLM lane, with fixed expected values.
    monkeypatch.setattr(acl, "vllm_version_is", lambda version: version == "0.34.0" and not modern)
    monkeypatch.setattr(manager, "_get_padding_logic", get_padding_logic, raising=False)
    manager.model.prepare_encoder_cudagraph_capture_inputs.side_effect = with_lengths
    large, _ = capture_pair(manager)
    manager._run_budget_graph(
        {"pixels": torch.ones(6, 2), "scale": torch.tensor(1), "cu_seqlens": torch.tensor([0, 2, 6])},
        8,
    )
    assert large.input_buffers["cu_seqlens"].tolist() == expected

    manager.config.padding_logics["cu_seqlens"] = pad_lengths
    manager._run_budget_graph(
        {"pixels": torch.ones(6, 2), "scale": torch.tensor(1), "cu_seqlens": torch.tensor([0, 2, 6])},
        8,
    )
    assert large.input_buffers["cu_seqlens"].tolist() == [0, 2, 6, 99, 99, 99, 99, 99, 99]
