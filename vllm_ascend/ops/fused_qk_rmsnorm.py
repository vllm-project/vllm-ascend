# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""NPU implementation of the upstream fused Q/K RMSNorm.

Registered through ``vllm_ascend.triton_kernel_overrides``: the upstream
kernel references ``tl.extra.cuda.gdc_wait`` and has no backend dispatch.
"""

import torch


def fused_q_kv_rmsnorm(
    qr: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Same math as the CUDA kernel: RMS in fp32, one cast at store.
    import torch_npu

    q_out, _ = torch_npu.npu_rms_norm(qr, q_weight, eps)
    kv_out, _ = torch_npu.npu_rms_norm(kv, kv_weight, eps)
    return q_out, kv_out
