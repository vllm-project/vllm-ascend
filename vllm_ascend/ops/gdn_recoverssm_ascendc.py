# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared dispatch constraints for the A3 RecoverSSM operators."""

import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


def supports_ascendc_cache(state, replay):
    """The A3 kernels index dense heads within a possibly padded page."""
    return (
        get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_WINDOW6)
        and state.dtype == replay.dtype == torch.float32
        and 0 < state.size(0) < 2**31
        and state.shape[1:] == (32, 128, 128)
        and state.stride()[1:] == (16384, 128, 1)
        and state.stride(0) >= 32 * 16384
        and replay.shape == (state.size(0), 32, 6, 257)
        and replay.stride()[1:] == (1542, 257, 1)
        and replay.stride(0) >= 32 * 1542
    )
