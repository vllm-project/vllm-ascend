# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bindings to packaged, ahead-of-time Ascend C Verify kernels.

No compiler, source loading, ctypes ABI or binary disk cache runs in Python.
The C++ extension owns immutable kernel bundles for each worker NPU context.
"""

import torch


def native_available() -> bool:
    return hasattr(torch.ops._C_ascend, "kda_recoverssm_verify_prepare") and hasattr(
        torch.ops._C_ascend, "kda_recoverssm_verify"
    )


def get_cube_core_count(device: torch.device) -> int:
    # Prepare all sixteen fixed binaries once, before memory profiling/capture.
    with torch.npu.device(device):
        return torch.ops._C_ascend.kda_recoverssm_verify_prepare()


class NativeVerifyExecutable:
    def __init__(self, window: int, bounded: bool, store_raw_gate: bool):
        self.window, self.bounded, self.store_raw_gate = window, bounded, store_raw_gate

    def __call__(self, *args) -> None:
        tensors, lower_bound, null_block = args[:-2], args[-2], args[-1]
        torch.ops._C_ascend.kda_recoverssm_verify(
            *tensors, self.window, self.bounded, self.store_raw_gate, lower_bound, null_block
        )
