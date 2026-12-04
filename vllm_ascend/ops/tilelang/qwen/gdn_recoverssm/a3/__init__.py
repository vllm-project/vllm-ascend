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


def _ready_npu_stream(device: torch.device) -> int:
    """Return the active NPU raw stream after draining torch_npu's host TaskQueue.

    PyTorch and Triton-Ascend kernels enqueue onto torch_npu's asynchronous host
    TaskQueue, whereas TileLang's prebuilt C++ adapter launches directly on the
    caller thread. Re-acquiring the raw stream immediately before launch drains
    the host queue (without device synchronization) so ACLGraph capture records
    preceding kernels strictly before the TileLang kernel.
    """
    stream = torch.npu.current_stream(device).npu_stream
    try:
        import torch_npu

        get_raw_stream = getattr(getattr(torch_npu, "_C", None), "_npu_getCurrentRawStream", None)
        if get_raw_stream is not None:
            device_index = device.index if device.index is not None else torch.npu.current_device()
            return int(get_raw_stream(device_index))
    except Exception:
        pass
    return stream


def launch_a3(kernel, *args) -> None:
    """Execute a prebuilt AscendC TileLang kernel on the active NPU stream."""
    kernel.adapter._forward_from_prebuild_lib(*args, stream=_ready_npu_stream(args[0].device))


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
