# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed BF16 C2 score and KV projection with FP32 accumulation."""

import torch


@torch.library.custom_op("dsv41_decode::c2_project", mutates_args=(), device_types="npu")
def c2_project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)
    if x.shape[0]:
        from vllm_ascend.third_party.deepgemm import load_deepgemm

        load_deepgemm().bf16_gemm_nt(x, weight, out)
    return out


@c2_project.register_fake
def _fake(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)
