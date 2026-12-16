# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend adapter for upstream ``BailingMoeV3ForCausalLM`` (Ling) models.

The adapter owns every Bailing-specific requirement, so shared worker and
attention code only asks the model layer and carries no Bailing architecture
checks of its own:

* :func:`supports_kda` - the configuration and head-width gate for the Ascend
  KDA path.
* :func:`register_lazy_ops` - the operator registration hook the worker runs
  after device selection.
* :func:`gated_attention_output_width` - the rank-local head gate that decides
  the MLA output width.
* ``DECLARES_RECURRENT_LAYERS`` - the hybrid KDA/MLA layer declaration used by
  the GDN capability check.

Keep this module importable without touching the accelerator: upstream's
Bailing module imports FLA, which queries the device at import time, so the
operator module is imported from :func:`register_lazy_ops` only.
"""

import importlib
from typing import TYPE_CHECKING

import torch

from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type

if TYPE_CHECKING:
    from torch import nn
    from vllm.config import VllmConfig

# HF architectures owned by this adapter.
ARCHITECTURES = ("BailingMoeV3ForCausalLM",)

# The AscendC KDA kernels are compiled for the shipping checkpoint's head width.
KDA_HEAD_DIM = 128

# Ling interleaves KDA and MLA layers, and its checkpoint config does not
# describe them through ``layer_types``.
DECLARES_RECURRENT_LAYERS = True

_KDA_OPS_MODULE = "vllm_ascend.ops.bailing_moe_v3_kda"


def supports_kda(config: "VllmConfig") -> bool:
    """Return True when ``config`` can use the Ascend KDA path at all."""
    model = config.model_config
    return (
        model.dtype == torch.bfloat16
        and config.quant_config is None
        and model.hf_text_config.head_dim == KDA_HEAD_DIM
        and config.parallel_config.prefill_context_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
        and config.speculative_config is None
        and config.kv_transfer_config is None
        and get_ascend_device_type() == AscendDeviceType.A3
    )


def register_lazy_ops(config: "VllmConfig") -> None:
    """Register the OOT KDA layer once the worker selected its device."""
    if not supports_kda(config):
        return
    # Importing upstream Bailing imports FLA and must follow device selection.
    importlib.import_module(_KDA_OPS_MODULE)


def gated_attention_output_width(
    config: "VllmConfig", o_proj: "nn.Module", num_heads: int, v_head_dim: int
) -> int | None:
    """Return the width Ling's rank-local head gate produces, else None."""
    if not supports_kda(config):
        return None
    from vllm.model_executor.models.bailing_moe_v3 import _IdentityProjection

    # Ling gates rank-local attention heads before its dense projection.
    return num_heads * v_head_dim if isinstance(o_proj, _IdentityProjection) else None
