# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend A3 (910C) TileLang GDN RecoverSSM FP32 kernels and runtime helpers."""

from functools import cache

import torch

from vllm_ascend.device.hardware_profile import GDNRecoverSSMTileLangFamily, get_current_hardware_profile


@cache
def is_a3(device: torch.device) -> bool:
    return (
        device.type == "npu"
        and get_current_hardware_profile().gdn_recoverssm_tilelang_family is GDNRecoverSSMTileLangFamily.A3
    )


def launch_a3(kernel, *args) -> None:
    """Execute a prebuilt AscendC TileLang kernel on the active NPU stream."""
    kernel.adapter._forward_from_prebuild_lib(*args, stream=torch.npu.current_stream(args[0].device).npu_stream)


from .commit import commit_fp32  # noqa: E402
from .compact import compact_a3, select_compact_tile, wrap_compact  # noqa: E402
from .verify import verify_fp32  # noqa: E402

__all__ = [
    "commit_fp32",
    "compact_a3",
    "is_a3",
    "launch_a3",
    "select_compact_tile",
    "verify_fp32",
    "wrap_compact",
]
