# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replicated DSV4.1 BF16 vocabulary projection for target and DSpark."""

import torch
import torch_npu
from vllm.logger import init_logger

logger = init_logger(__name__)


@torch.library.custom_op("dsv41_decode::local_vocab_bf16", mutates_args=(), device_types="npu")
def local_vocab_bf16(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((x.shape[0], weight.shape[0]))
    if x.shape[0]:
        from vllm_ascend.third_party.deepgemm import load_deepgemm

        load_deepgemm().bf16_gemm_nt(x, weight, out)
    return out


@local_vocab_bf16.register_fake
def _fake(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0]))


def project(head, hidden):
    if not getattr(head, "_dsv41_local_weight_ready", False):
        weight = head.weight
        assert head.tp_size == 1 and tuple(weight.shape) == (129280, 5120)
        assert weight.dtype == torch.bfloat16 and hidden.dtype == weight.dtype
        fmt = torch_npu.get_npu_format(weight)
        if fmt not in (-1, 0, 2):
            weight.data = torch_npu.npu_format_cast(weight.data, 2)
        if not weight.is_contiguous():
            weight.data = weight.data.contiguous()
        logger.info("Replicated BF16 DeepGEMM LMHead ready, vocab=%s width=%s original_format=%s", *weight.shape, fmt)
        head._dsv41_local_weight_ready = True
    return local_vocab_bf16(hidden, head.weight)
