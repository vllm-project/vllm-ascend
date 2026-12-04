# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The parameter-level reload opt-out keeps host-offloaded tables out of the reload."""

import torch

from vllm.model_executor.model_loader.reload import layerwise, meta, utils
from vllm_ascend.patch.worker import patch_engram_reload_skip  # noqa: F401  (installs the filter)


def _layer() -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.zeros(4, 2))
    layer.weight._skip_layerwise_reload = True
    layer.plain = torch.nn.Parameter(torch.zeros(2))
    return layer


def test_marked_tensor_is_out_of_the_reload_tensors():
    layer = _layer()

    params, buffers = meta.get_layer_params_buffers(layer)
    assert set(params) == {"plain"}
    assert set(buffers) == set()
    assert set(meta.get_layer_tensors(layer)) == {"plain"}
    assert utils.get_layer_size(layer) == layer.plain.numel()


def test_marked_tensor_is_not_captured_to_meta():
    layer = _layer()

    params, buffers = meta.capture_layer_to_meta(layer)

    assert "weight" not in params
    assert "plain" in params
    assert "weight" not in buffers
    assert layer.weight.device.type == "cpu"


def test_marked_tensor_is_not_wrapped_for_the_replay():
    layer = _layer()

    layerwise._wrap_parameters_weight_loader(layer)

    assert getattr(layer.plain, "weight_loader").__name__ == "online_process_loader"
    assert getattr(layer.weight, "weight_loader", None) is None
