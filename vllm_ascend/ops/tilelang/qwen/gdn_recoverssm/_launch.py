# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime stream-readiness and prebuilt TileLang launch helpers."""

import torch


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


def is_npu_device(device: torch.device) -> bool:
    """Return whether a tensor resides on an NPU device (no SoC detection)."""
    return device.type == "npu"


def launch_prebuilt(kernel, *args) -> None:
    """Execute a prebuilt AscendC TileLang kernel on the active NPU stream."""
    kernel.adapter._forward_from_prebuild_lib(*args, stream=_ready_npu_stream(args[0].device))


__all__ = ["is_npu_device", "launch_prebuilt"]
