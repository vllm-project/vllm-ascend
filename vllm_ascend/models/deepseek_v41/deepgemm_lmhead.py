# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replicated DSV4.1 BF16 vocabulary projection for target and DSpark."""

from functools import cache
from importlib import import_module

import torch
import torch_npu
from vllm.config import VllmConfig


@cache
def _load_bf16_gemm_nt():
    return getattr(import_module("deep_gemm"), "bf16_gemm_nt", None)


def configure_deepgemm_lmhead(head, vllm_config: VllmConfig) -> None:
    if vllm_config.kernel_config.linear_backend != "deep_gemm":
        return

    try:
        kernel = _load_bf16_gemm_nt()
    except (ImportError, OSError, RuntimeError):
        return

    if callable(kernel):
        head.projection_hook = try_project


@torch.library.custom_op("dsv41_decode::local_vocab_bf16", mutates_args=(), device_types="npu")
def local_vocab_bf16(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((x.shape[0], weight.shape[0]))
    if x.shape[0]:
        _load_bf16_gemm_nt()(x, weight, out)
    return out


@local_vocab_bf16.register_fake
def _fake(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0]))


def try_project(head, hidden: torch.Tensor, head_dtype: torch.dtype | None) -> torch.Tensor | None:
    if head.tp_size != 1:
        return None
    weight = head.weight
    if head_dtype not in (None, torch.bfloat16) or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None

    # BF16 GEMM accepts strided weights with a single unit-stride axis.
    if weight.stride().count(1) != 1 or int(torch_npu.get_npu_format(weight)) not in (-1, 0, 2):
        return None
    return local_vocab_bf16(hidden, weight)
