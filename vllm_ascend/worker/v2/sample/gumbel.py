# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/gumbel.py.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

from collections.abc import Callable

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["logits_stride", "vocab_size"])
def _temperature_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    temperature_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    temperature = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
    if temperature == 0.0 or temperature == 1.0:
        # Early return to avoid loading logits
        return

    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size

    logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask)
    logits = logits.to(tl.float32)
    logits = logits / temperature
    tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


def apply_temperature(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
) -> None:
    """
    Args:
        logits: Tensor of shape (num_tokens, vocab_size) containing the logits.
        expanded_idx_mapping: Tensor containing the mapping from token index
            to request index of tensor temperature.
        temperature: Tensor containing the temperature value for each request.
    """
    num_tokens, vocab_size = logits.shape
    # BLOCK_SIZE fits the FP32 working vector within the Ascend A2/A3 UB limit
    # (192 KB). Upstream restores the FP32 logit upcast (vllm #49033), so on
    # main / v0.27.1 the kernel gets FP32 logits and 44032 * 32 bits fits.
    BLOCK_SIZE = 44032
    num_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
    _temperature_kernel[(num_tokens, num_blocks)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        temperature,
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
        multibuffer=False,
    )


@triton.jit(
    do_not_specialize=[
        "local_argmax_stride",
        "local_max_stride",
        "logits_cache_stride_0",
        "logits_cache_stride_1",
        "logits_stride",
        "vocab_size",
        "num_blocks",
    ]
)
def _gumbel_sample_kernel(
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_cache_col_ptr,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    seeds_ptr,
    pos_ptr,
    temp_ptr,
    noise_token_ids_ptr,
    vocab_size,
    num_blocks,
    BLOCK_SIZE: tl.constexpr,
    IS_DRAFTING: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)

    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(tl.float32)

    for block_idx in range(num_blocks):
        block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(
            logits_ptr + token_idx * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        )
        logits = logits.to(tl.float32)

        if logits_cache_ptr is not None:
            # Cache logits before temperature scaling; rejection sampling applies
            # the same temperature on load, allowing low-precision caches.
            if logits_cache_col_ptr is not None:
                if PER_TOKEN_COL:
                    col = tl.load(logits_cache_col_ptr + token_idx)
                else:
                    col = tl.load(logits_cache_col_ptr)
            else:
                col = 0
            tl.store(
                logits_cache_ptr + req_state_idx * logits_cache_stride_0 + col * logits_cache_stride_1 + block,
                logits,
                mask=mask & is_valid_req,
            )

        if temp != 0.0 and APPLY_TEMPERATURE:
            logits = logits / temp

        if temp != 0.0:
            # Calculate the seed for gumbel noise.
            seed = tl.load(seeds_ptr + req_state_idx)
            # NOTE(Ronald1995): change pos's dtype to tl.int32, because triton-ascend's
            # compiler doesn't support uint64 of pos arg.
            pos = tl.load(pos_ptr + token_idx).to(tl.int32)
            if IS_DRAFTING:
                # Keep draft and target noise independent, as in upstream.
                DRAFT_NOISE_SALT: tl.constexpr = 1 << 30
                pos += DRAFT_NOISE_SALT
            gumbel_seed = tl.randint(seed, pos)

            # NOTE(Ronald1995): r is tl.float64 in vllm, change it to tl.float32,
            # because triton-ascend's compiler does not support float64.
            # DICE shares draws by target token ID. Argmax still returns a local column.
            keys = block
            if noise_token_ids_ptr is not None:
                keys = tl.load(noise_token_ids_ptr + block, mask=mask, other=0).to(tl.int32)
            r = tl.rand(gumbel_seed, keys).to(tl.float32)
            gumbel_noise = -tl.log(-tl.log(r + 1e-20) + 1e-20)

            # Apply gumbel noise.
            logits = tl.where(mask, logits + gumbel_noise, float("-inf"))

        idx = tl.argmax(logits, axis=0)
        token_id = block_idx * BLOCK_SIZE + idx
        value = tl.max(logits, axis=0)

        tl.store(local_argmax_ptr + token_idx * local_argmax_stride + block_idx, token_id)
        tl.store(local_max_ptr + token_idx * local_max_stride + block_idx, value)


def _gumbel_sample(
    logits: torch.Tensor,  # [num_tokens, vocab_size]
    expanded_idx_mapping: torch.Tensor,  # [num_tokens]
    temperature: torch.Tensor,  # [max_num_reqs]
    seed: torch.Tensor,  # [max_num_reqs]
    pos: torch.Tensor,  # [num_tokens]
    apply_temperature: bool,
    logits_cache: torch.Tensor | None = None,  # [max_num_reqs, num_cols, vocab_size]
    logits_cache_col: torch.Tensor | None = None,  # scalar or [num_tokens]
    use_fp64: bool = False,
    *,
    is_drafting: bool = False,
    noise_token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    if use_fp64:
        raise NotImplementedError("FP64 Gumbel sampling is not supported on NPU.")
    expanded_idx_mapping = expanded_idx_mapping.contiguous()
    pos = pos.contiguous()
    if logits_cache_col is not None:
        logits_cache_col = logits_cache_col.contiguous()
    num_tokens, vocab_size = logits.shape
    if noise_token_ids is not None:
        if logits_cache is not None:
            raise ValueError("Mapped Gumbel draws cannot write a draft logits cache.")
        if noise_token_ids.shape != (vocab_size,) or noise_token_ids.device != logits.device:
            raise ValueError("Expected one target token ID per logit column on the logits device.")
        if noise_token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Target token IDs must be int32 or int64.")
        noise_token_ids = noise_token_ids.to(torch.int32).contiguous()
    if logits_cache is not None:
        assert logits_cache.size(-1) >= vocab_size, (
            f"draft logits cache vocab dim ({logits_cache.size(-1)}) is narrower "
            f"than the sampled logits ({vocab_size}). Cached logits would be truncated."
        )
    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
    local_argmax = torch.empty(
        num_tokens,
        num_blocks,
        dtype=torch.int64,
        device=logits.device,
    )
    local_max = torch.empty(
        num_tokens,
        num_blocks,
        dtype=torch.float32,
        device=logits.device,
    )
    per_token_col = logits_cache_col is not None and logits_cache_col.dim() > 0
    _gumbel_sample_kernel[(num_tokens,)](
        local_argmax,
        local_argmax.stride(0),
        local_max,
        local_max.stride(0),
        logits_cache,
        logits_cache.stride(0) if logits_cache is not None else 0,
        logits_cache.stride(1) if logits_cache is not None else 0,
        logits_cache_col,
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        seed,
        pos,
        temperature,
        noise_token_ids,
        vocab_size,
        num_blocks,
        BLOCK_SIZE=BLOCK_SIZE,
        IS_DRAFTING=is_drafting,
        APPLY_TEMPERATURE=apply_temperature,
        PER_TOKEN_COL=per_token_col,
    )
    # NOTE(woosuk): Use int64 for later indexing.
    max_block_idx = local_max.argmax(dim=-1, keepdim=True)
    sampled = local_argmax.gather(dim=-1, index=max_block_idx).view(-1)
    return sampled


gumbel_sample: Callable[..., torch.Tensor]


def _gumbel_sample_main(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool,
    is_drafting: bool,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
    noise_token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    return _gumbel_sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature,
        logits_cache,
        logits_cache_col,
        use_fp64,
        is_drafting=is_drafting,
        noise_token_ids=noise_token_ids,
    )


gumbel_sample = _gumbel_sample_main


def sample_dice_draft(
    logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    draft_temperature: torch.Tensor,
    seeds: torch.Tensor,
    source_positions: torch.Tensor,
    *,
    use_fp64: bool,
    noise_token_ids: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Use the unsalted target stream for both full and reduced draft vocabularies."""
    if bias is not None:
        # Match DSpark's logits-dtype rounding before applying draft temperature.
        logits = (logits.float() + bias.float()).to(logits.dtype)
    return gumbel_sample(
        logits,
        idx_mapping,
        draft_temperature,
        seeds,
        source_positions,
        apply_temperature=True,
        is_drafting=False,
        use_fp64=use_fp64,
        noise_token_ids=noise_token_ids,
    )
