# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 stateless n-gram hashing and Ascend JIT warmup."""

from itertools import product
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.models.deepseek_v41.common.engram import DEAD_ID, NgramHashState
from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID, image_sentinel_mask
from vllm.triton_utils import triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.engram_hash import _engram_req_index_kernel, _hash_ids_kernel

_HASH_BLOCK_TOKENS = 32


class _EngramJitKernel(AscendTritonJitKernel[tuple[tuple[str, Any], ...]]):
    """Compile the same launch arguments used by Engram forward."""

    def __init__(self, kernel):
        self.kernel = kernel
        super().__init__()

    def get_warmup_keys(self, cases):
        return [tuple(launch_args.items()) for launch_args in cases]

    def warmup_inputs(self, compile_key):
        return {"launch_args": dict(compile_key)}

    def __call__(self, launch_args, grid=(1,)):
        return self.launch((grid, launch_args), {})


_REQUEST_INDEX = _EngramJitKernel(_engram_req_index_kernel)
_HASH_IDS = _EngramJitKernel(_hash_ids_kernel)


def _request_index_args(query_start_loc, req_ids, num_tokens):
    return dict(
        query_start_loc=query_start_loc,
        req_ids=req_ids,
        num_tokens=num_tokens,
        num_query_rows=query_start_loc.shape[0] - 1,
        query_stride=query_start_loc.stride(0),
        BLOCK_T=_HASH_BLOCK_TOKENS,
    )


class AscendNgramHashState(NgramHashState):
    """Use the upstream hash state with a split NPU launch (see #29391)."""

    def hash_tokens(self, input_ids, positions, query_start_loc, lookback_token_ids, is_padding=None):
        """Image spans break n-grams. Padding also has to bypass the gate."""
        dead = image_sentinel_mask(input_ids)
        if is_padding is not None:
            dead |= is_padding
        hashes = self(
            input_ids,
            positions,
            query_start_loc,
            dead,
            lookback_token_ids,
            image_sentinel_mask(lookback_token_ids),
        )
        return hashes, ~dead

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        dead_mask: torch.Tensor | None,
        lookback_token_ids: torch.Tensor,
        lookback_dead_mask: torch.Tensor | None,
        *,
        is_padding: torch.Tensor | None = None,
        mask_out: torch.Tensor | None = None,
        blocked_mask: bool = False,
        layer_first: bool = False,
    ) -> torch.Tensor:
        """Compute [tokens, layers, hash columns] (or layer-first) int32 hashes.

        When ``dead_mask`` is None, image-sentinel and valid-token masking plus
        keep-mask emission are fused into ``_hash_ids_kernel``.
        """
        num_tokens = input_ids.shape[0]
        num_layers, max_ngram = self.multipliers.shape
        num_heads = self.primes.shape[-1]
        num_cols = (max_ngram - 1) * num_heads
        out_shape = (num_layers, num_tokens, num_cols) if layer_first else (num_tokens, num_layers, num_cols)
        output = input_ids.new_empty(out_shape, dtype=torch.int32)
        if num_tokens == 0:
            return output
        # FULL can append a synthetic request after the last lookback row.
        # Only real requests need history. Keep padded lanes in bounds as well.
        query_start_loc = query_start_loc[: lookback_token_ids.shape[0] + 1]
        req_ids = input_ids.new_empty(num_tokens, dtype=torch.int32)
        grid = triton.cdiv(num_tokens, _HASH_BLOCK_TOKENS)
        _REQUEST_INDEX(_request_index_args(query_start_loc, req_ids, num_tokens), (grid,))
        _HASH_IDS(
            self._hash_launch_args(
                input_ids,
                positions,
                query_start_loc,
                dead_mask,
                lookback_token_ids,
                lookback_dead_mask,
                req_ids,
                output,
                is_padding=is_padding,
                mask_out=mask_out,
                blocked_mask=blocked_mask,
                layer_first=layer_first,
            ),
            (grid, num_layers),
        )
        return output

    def register_hash_warmup(self, *, row_sharded: bool, layer_first: bool) -> None:
        # MRV2 uses contiguous input and lookback buffers. Token and request
        # counts are dynamic, but masking and the output layout specialize.
        i32 = TritonWarmupTensor(torch.int32)
        i64 = TritonWarmupTensor(torch.int64)
        boolean = TritonWarmupTensor(torch.bool)
        query = TritonWarmupTensor(torch.int32, shape=(2,))
        lookback = TritonWarmupTensor(torch.int32, shape=(1, self.lookback_depth))
        lookback_mask = TritonWarmupTensor(torch.bool, shape=lookback.shape)

        _REQUEST_INDEX.register_warmup((_request_index_args(query, i32, 1),))
        cases = [self._hash_launch_args(i32, i64, query, boolean, lookback, lookback_mask, i32, i32)]
        if row_sharded:
            # FULL reuses the device padding mask. The packed gate
            # consumes the blocked mask, and the ordinary gate the active mask.
            for has_padding, blocked_mask in product((False, True), repeat=2):
                cases.append(
                    self._hash_launch_args(
                        i32,
                        i64,
                        query,
                        None,
                        lookback,
                        None,
                        i32,
                        i32,
                        is_padding=boolean if has_padding else None,
                        mask_out=boolean,
                        blocked_mask=blocked_mask,
                        layer_first=layer_first,
                    )
                )
        _HASH_IDS.register_warmup(tuple(cases))

    def _hash_launch_args(
        self,
        input_ids,
        positions,
        query_start_loc,
        dead_mask,
        lookback_token_ids,
        lookback_dead_mask,
        req_ids,
        output,
        *,
        is_padding=None,
        mask_out=None,
        blocked_mask=False,
        layer_first=False,
    ):
        num_heads = self.primes.shape[-1]
        # Compile-only inputs need pointer dtypes, while forward uses the
        # actual buffers owned by this hash state.
        warming = isinstance(input_ids, TritonWarmupTensor)
        return dict(
            input_ids=input_ids,
            token_map=TritonWarmupTensor(self.token_map.dtype) if warming else self.token_map,
            dead_mask=dead_mask,
            positions=positions,
            query_start_loc=query_start_loc,
            req_ids=req_ids,
            multipliers=TritonWarmupTensor(self.multipliers.dtype) if warming else self.multipliers,
            primes=TritonWarmupTensor(self.primes.dtype) if warming else self.primes,
            offsets=TritonWarmupTensor(self.offsets.dtype) if warming else self.offsets,
            lookback_token_ids=lookback_token_ids,
            lookback_dead_mask=lookback_dead_mask,
            output=output,
            num_tokens=input_ids.shape[0],
            pad_id=self.pad_id,
            input_stride=input_ids.stride(0),
            mask_stride=0 if dead_mask is None else dead_mask.stride(0),
            position_stride=positions.stride(0),
            query_stride=query_start_loc.stride(0),
            MAX_NGRAM=self.multipliers.shape[-1],
            num_heads=num_heads,
            BLOCK_T=_HASH_BLOCK_TOKENS,
            BLOCK_H=triton.next_power_of_2(num_heads),
            dead_id=DEAD_ID,
            lookback_depth=lookback_token_ids.shape[1],
            lookback_row_stride=lookback_token_ids.stride(0),
            lookback_col_stride=lookback_token_ids.stride(1),
            lookback_mask_row_stride=0 if lookback_dead_mask is None else lookback_dead_mask.stride(0),
            lookback_mask_col_stride=0 if lookback_dead_mask is None else lookback_dead_mask.stride(1),
            is_padding_ptr=is_padding,
            mask_out=mask_out,
            IMAGE_TOKEN_ID=IMAGE_SENTINEL_BASE_ID,
            FUSED_DEAD_MASK=dead_mask is None,
            HAS_PADDING=is_padding is not None,
            WRITE_MASK=mask_out is not None,
            BLOCKED_MASK=blocked_mask,
            LAYER_FIRST=layer_first,
            num_warps=4,
        )
