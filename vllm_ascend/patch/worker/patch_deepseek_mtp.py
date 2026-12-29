# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from functools import wraps
from inspect import signature

from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.models import deepseek_mtp

_mapping_signature = signature(fused_moe_make_expert_params_mapping)


@wraps(fused_moe_make_expert_params_mapping)
def _make_mtp_expert_params_mapping(model, *args, **kwargs):
    bound = _mapping_signature.bind(model, *args, **kwargs)
    if "num_redundant_experts" not in bound.arguments:
        bound.arguments["num_redundant_experts"] = model.num_redundant_experts
    return fused_moe_make_expert_params_mapping(*bound.args, **bound.kwargs)


# DeepSeekMTP.load_weights imports this helper into its own module.
deepseek_mtp.fused_moe_make_expert_params_mapping = _make_mtp_expert_params_mapping
