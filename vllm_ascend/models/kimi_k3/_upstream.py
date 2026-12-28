# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Import the Kimi base classes without probing a ROCm device."""

import sys
from types import ModuleType
from typing import Any

from vllm_ascend.utils import vllm_version_is


def _deferred_attn_res(*args: Any, **kwargs: Any) -> Any:
    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

    return attn_res(*args, **kwargs)


# vLLM #70999 queries the GPU architecture when the AMD kernel is imported.
# Ascend overrides AttnRes with _C_ascend.attn_res_fwd. Defer only this kernel
# while importing linear, without replacing vllm.platforms.rocm or a loaded op.
_op = "vllm.models.kimi_k3.amd.ops.attn_res"
_deferred = ModuleType(_op)
_deferred.__dict__["attn_res"] = _deferred_attn_res
if not vllm_version_is("0.36.0"):
    sys.modules.setdefault(_op, _deferred)
try:
    from vllm.models.kimi_k3.amd.linear import (
        KimiDecoderLayer,
        KimiLinearForCausalLM,
        KimiLinearModel,
        KimiMLAAttention,
        KimiMLP,
        KimiRoutedOutputTransform,
    )
finally:
    if sys.modules.get(_op) is _deferred:
        del sys.modules[_op]

from vllm.models.kimi_k3.amd.model import KimiK3ForConditionalGeneration  # noqa: E402
from vllm.models.kimi_k3.amd.mtp import (  # noqa: E402
    KimiK3MTP,
    KimiK3MultiTokenPredictor,
    KimiK3MultiTokenPredictorLayer,
    SharedHead,
)

__all__ = [
    "KimiDecoderLayer",
    "KimiLinearForCausalLM",
    "KimiLinearModel",
    "KimiMLAAttention",
    "KimiMLP",
    "KimiRoutedOutputTransform",
    "KimiK3ForConditionalGeneration",
    "KimiK3MTP",
    "KimiK3MultiTokenPredictor",
    "KimiK3MultiTokenPredictorLayer",
    "SharedHead",
]
