# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Honor the layerwise reload opt-out on the vLLM v0.34.0 pin (#68048).

The layerwise metadata and loader wrapping must both ignore host-resident
Engram tables. Direct reload and normal model loading keep the original tensors.
"""

from vllm.model_executor.model_loader.reload import layerwise, meta, utils


def get_layer_params_buffers(layer):
    if getattr(layer, "_skip_layerwise_reload", False):
        return {}, {}
    return utils.get_layer_params_buffers(layer)


def get_layer_tensors(layer):
    params, buffers = get_layer_params_buffers(layer)
    return params | buffers


def get_layer_size(layer):
    if getattr(layer, "_skip_layerwise_reload", False):
        return 0
    return utils.get_layer_size(layer)


meta.get_layer_params_buffers = get_layer_params_buffers
meta.get_layer_tensors = get_layer_tensors
layerwise.get_layer_params_buffers = get_layer_params_buffers
layerwise.get_layer_tensors = get_layer_tensors
layerwise.get_layer_size = get_layer_size
