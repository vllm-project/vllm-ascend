# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.ops.tilelang import is_ascend_tilelang_available

HEAD_DIM = 128
PROBE_ROWS = 16  # Each speculative token needs one Q and one K probe.
SUPPORTED_VERIFY_WINDOWS = range(2, PROBE_ROWS // 2 + 1)


def supports_kda(device: torch.device, state_dtype: torch.dtype) -> bool:
    return device.type == "npu" and state_dtype == torch.float32 and is_ascend_tilelang_available()
