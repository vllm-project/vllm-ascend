# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep host-offloaded Engram tables out of the layerwise reload.

A CPU-offloaded Engram table is addressed through its registered host range, so the
layerwise reload must not capture its rows to the meta device and materialize them
on the device again: at the released sizes that is a 22.89 GiB-per-rank allocation
on top of the table's host range, i.e. the OOM this keeps away.

vLLM v0.34.0 has no reload opt-out at all, and newer pins only honour the
``_skip_layerwise_reload`` module marker when the marked module is the reload unit.
The table owns its parameters directly, so this patch lets the marker be read from
the *parameter* and applies it in the helpers every reload path goes through:

* ``get_layer_params_buffers`` / ``get_layer_tensors`` - capture, restore and
  materialize only see the parameters that take part;
* the wrappers above them - no deferred loader is installed for the marked tensor,
  so the finish replay does not stream the checkpoint for it either.
"""

import torch

from vllm.model_executor.model_loader.reload import layerwise, meta, utils

_MARKER = "_skip_layerwise_reload"


def _skipped(tensor: torch.Tensor) -> bool:
    return bool(getattr(tensor, _MARKER, False))


def _filtered(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor for name, tensor in tensors.items() if not _skipped(tensor)}


_original_get_layer_tensors = utils.get_layer_tensors
_original_get_layer_params_buffers = utils.get_layer_params_buffers


def get_layer_tensors(layer: torch.nn.Module) -> dict[str, torch.Tensor]:
    """``utils.get_layer_tensors`` without the opted-out tensors."""
    return _filtered(_original_get_layer_tensors(layer))


def get_layer_params_buffers(layer: torch.nn.Module) -> meta.LayerTensors:
    """``utils.get_layer_params_buffers`` without the opted-out tensors."""
    params, buffers = _original_get_layer_params_buffers(layer)
    return _filtered(params), _filtered(buffers)


utils.get_layer_tensors = get_layer_tensors
utils.get_layer_params_buffers = get_layer_params_buffers

# The reload modules bind these by name, so patch every namespace that holds one:
# meta.capture/restore/materialize and layerwise's loader wrapping and layer size.
for module in (meta, layerwise):
    if hasattr(module, "get_layer_tensors"):
        module.get_layer_tensors = get_layer_tensors
    if hasattr(module, "get_layer_params_buffers"):
        module.get_layer_params_buffers = get_layer_params_buffers
