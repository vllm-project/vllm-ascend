# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Initialization-time providers for the existing GDN recovery cache ABI."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class GDNRecoverSSMOps:
    name: str
    verify: Callable[..., torch.Tensor]
    commit: Callable[..., None]
    compact: Callable[..., None]


def load_gdn_recoverssm_backend(name: str) -> GDNRecoverSSMOps:
    """Resolve once per layer/context; never silently change providers."""
    if name == "triton":
        from vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit import gdn_recoverssm_commit
        from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify
        from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state

        return GDNRecoverSSMOps(name, gdn_recoverssm_verify, gdn_recoverssm_commit, compact_conv_state)
    if name != "tilelang":
        raise ValueError(f"Unknown GDN RecoverSSM backend: {name}")
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    if not get_current_hardware_profile().supports(HardwareCapability.TILELANG_GDN_RECOVERY_FP32):
        raise ValueError("FP32 TileLang GDN RecoverSSM requires the Ascend A3 runtime")
    from vllm_ascend.ops.tilelang_recoverssm_a3.backend import commit, compact, verify_step

    return GDNRecoverSSMOps(name, verify_step, commit, compact)


def initialize_gdn_recoverssm_backend(layer: Any) -> None:
    if not layer.use_gdn_recoverssm:
        return
    from vllm_ascend.ascend_config import get_ascend_config

    name = get_ascend_config().gdn_recoverssm_backend
    if name == "tilelang" and (layer.head_k_dim, layer.head_v_dim) != (128, 128):
        raise ValueError("TileLang GDN RecoverSSM requires K=V=128")
    layer._gdn_recoverssm_verify = load_gdn_recoverssm_backend(name).verify
