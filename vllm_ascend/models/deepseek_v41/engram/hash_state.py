# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend KV-slot adapter for the upstream Engram hash state.

Upstream ``NgramHashState`` reads exactly two things from its
``swa_cache_module``: ``block_size`` once at construction, and ``kv_cache`` on
every ``ensure_cache()`` to size (and re-size) the slot-keyed history. The
Ascend SWA cache differs in ways the adapter absorbs:

* the storage block size comes from the Ascend block-size table
  (``DSV4_BLOCK_SIZES``) and is not the logical block size the scheduler uses;
* ``kv_cache`` is a one-element list and is absent until the KV allocator binds
  it, so ``numel()``/``shape[0]`` must not be called on the raw attribute.

The subclass retains upstream history allocation and lifecycle. Its hash
launch is split into request search and hashing for the Ascend compiler.
"""

from itertools import product
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

# Upstream #56741 normalized the V4.1 model package name.
from vllm.models.deepseek_v41.common.engram import (
    DEAD_ID,
    EngramLayout,
    NgramHashState,
)
from vllm.triton_utils import triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.engram_hash import _engram_req_index_kernel, _hash_ids_kernel
from vllm_ascend.tree_config import TreeSpecDecodeConfig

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


class AscendEngramSlotCache:
    """``swa_cache_module`` view for upstream ``NgramHashState``."""

    def __init__(self, swa_cache_layer) -> None:
        self._layer = swa_cache_layer
        self.block_size = int(swa_cache_layer.block_size)

    @property
    def kv_cache(self) -> torch.Tensor:
        """The SWA KV cache as a single tensor, or an empty one when unbound."""
        cache = getattr(self._layer, "kv_cache", None)
        while isinstance(cache, (list, tuple)) and len(cache) == 1:
            cache = cache[0]
        if cache is None or isinstance(cache, (list, tuple)):
            # Unbound (profiling pass) or a multi-plane cache we do not index.
            return torch.empty(0, dtype=torch.int32)
        return cache


def engram_dead_mask(
    token_ids: torch.Tensor,
    image_token_id: int,
    image_pad_token_id: int,
) -> torch.Tensor:
    """Positions that must not take part in an n-gram.

    Covers both image sentinels, for the current chunk and for the lookback
    window alike. A ``-1`` lookback padding entry is not an image: callers pass
    the window through the same sentinel check and rely on the negative value
    staying a non-match.
    """
    return (token_ids == image_token_id) | (token_ids == image_pad_token_id)


def create_engram_hash_state(
    vllm_config,
    config,
    swa_cache_layer,
    *,
    row_sharded: bool,
    layer_first: bool,
) -> NgramHashState:
    """Bind the upstream hash state to the Ascend SWA cache."""
    layout = EngramLayout.from_config(config)
    assert layout is not None, "Engram hash state needs at least one Engram layer"
    state = AscendNgramHashState(vllm_config, layout, AscendEngramSlotCache(swa_cache_layer))
    tree = TreeSpecDecodeConfig.parse((vllm_config.additional_config or {}).get("tree_spec_decode", {}))
    state.register_hash_warmup(
        tree_width=tree.budget if tree.enabled else 0,
        image_token_id=config.image_token_id,
        image_pad_token_id=getattr(config, "image_pad_token_id", config.image_token_id + 1),
        row_sharded=row_sharded,
        layer_first=layer_first,
    )
    return state


class AscendNgramHashState(NgramHashState):
    """Reuse upstream history lifecycle, splitting only the NPU hash launch.

    Triton-Ascend cannot compile the combined request-search/hash kernel.
    Keep that compiler workaround in this subclass, without changing vLLM.
    """

    # Ascend callers share the slotless and legacy launch adapter.
    use_slot_cache = False

    @property
    def block_size(self) -> int:
        return self.swa_cache_module.block_size

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        dead_mask: torch.Tensor | None,
        lookback_token_ids: torch.Tensor,
        lookback_dead_mask: torch.Tensor | None,
        slot_mapping: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        *,
        image_token_id: int = -1,
        image_pad_token_id: int = -1,
        valid_token_count: torch.Tensor | None = None,
        mask_out: torch.Tensor | None = None,
        blocked_mask: bool = False,
        layer_first: bool = False,
        tree_parents: torch.Tensor | None = None,
        tree_num_nodes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute [tokens, layers, hash columns] (or layer-first) int32 hashes.

        When ``dead_mask`` is None, image-sentinel and valid-token masking plus
        keep-mask emission are fused into ``_hash_ids_kernel``.
        """
        if tree_parents is not None or tree_num_nodes is not None:
            requests = query_start_loc.numel() - 1
            if (
                self.use_slot_cache
                or tree_parents is None
                or tree_num_nodes is None
                or tree_parents.ndim != 2
                or tree_parents.shape[0] != requests
                or tree_num_nodes.shape != (requests,)
                or not tree_parents.is_contiguous()
                or not tree_num_nodes.is_contiguous()
            ):
                raise ValueError("Tree hashing requires contiguous slotless parent and count tensors")
        cache = self._cache if self.use_slot_cache else None
        num_tokens = input_ids.shape[0]
        num_layers, max_ngram = self.multipliers.shape
        num_heads = self.primes.shape[-1]
        num_cols = (max_ngram - 1) * num_heads
        out_shape = (num_layers, num_tokens, num_cols) if layer_first else (num_tokens, num_layers, num_cols)
        output = input_ids.new_empty(out_shape, dtype=torch.int32)
        if num_tokens == 0:
            return output
        # Ascend needs the request search out of the hash body (E3); one launch
        # still covers every layer.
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
                cache=cache,
                block_table=block_table,
                image_token_id=image_token_id,
                image_pad_token_id=image_pad_token_id,
                valid_token_count=valid_token_count,
                mask_out=mask_out,
                blocked_mask=blocked_mask,
                layer_first=layer_first,
                tree_parents=tree_parents,
                tree_num_nodes=tree_num_nodes,
            ),
            (grid, num_layers),
        )
        return output

    def register_hash_warmup(
        self, *, image_token_id: int, image_pad_token_id: int, row_sharded: bool, layer_first: bool, tree_width: int = 0
    ) -> None:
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
            # FULL capture uses an extra count pointer. The packed gate
            # consumes the blocked mask, and the ordinary gate the active mask.
            for has_valid_count, blocked_mask in product((False, True), repeat=2):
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
                        image_token_id=image_token_id,
                        image_pad_token_id=image_pad_token_id,
                        valid_token_count=i32 if has_valid_count else None,
                        mask_out=boolean,
                        blocked_mask=blocked_mask,
                        layer_first=layer_first,
                    )
                )
        if tree_width:
            # Parents and counts match allocate_layout's root-excluded INT32
            # storage. Keep the linear signatures for prefill and dummy runs.
            parents = TritonWarmupTensor(torch.int32, shape=(1, tree_width))
            counts = TritonWarmupTensor(torch.int32, shape=(1,))
            cases += [dict(case, tree_parents=parents, tree_num_nodes=counts, TREE_WIDTH=tree_width) for case in cases]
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
        cache=None,
        block_table=None,
        image_token_id=-1,
        image_pad_token_id=-1,
        valid_token_count=None,
        mask_out=None,
        blocked_mask=False,
        layer_first=False,
        tree_parents=None,
        tree_num_nodes=None,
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
            block_table=block_table,
            query_start_loc=query_start_loc,
            req_ids=req_ids,
            multipliers=TritonWarmupTensor(self.multipliers.dtype) if warming else self.multipliers,
            primes=TritonWarmupTensor(self.primes.dtype) if warming else self.primes,
            offsets=TritonWarmupTensor(self.offsets.dtype) if warming else self.offsets,
            cache=cache,
            lookback_token_ids=lookback_token_ids,
            lookback_dead_mask=lookback_dead_mask,
            output=output,
            num_tokens=input_ids.shape[0],
            num_slots=cache.shape[0] if cache is not None else 0,
            pad_id=self.pad_id,
            input_stride=input_ids.stride(0),
            mask_stride=0 if dead_mask is None else dead_mask.stride(0),
            position_stride=positions.stride(0),
            table_stride=block_table.stride(0) if block_table is not None else 0,
            table_col_stride=block_table.stride(1) if block_table is not None else 0,
            query_stride=query_start_loc.stride(0),
            num_table_rows=block_table.shape[0] if block_table is not None else 0,
            max_blocks=block_table.shape[1] if block_table is not None else 0,
            cache_block_size=self.block_size,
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
            valid_token_count_ptr=valid_token_count,
            mask_out=mask_out,
            image_token_id=image_token_id,
            image_pad_token_id=image_pad_token_id,
            FUSED_DEAD_MASK=dead_mask is None,
            HAS_VALID_COUNT=valid_token_count is not None,
            WRITE_MASK=mask_out is not None,
            BLOCKED_MASK=blocked_mask,
            LAYER_FIRST=layer_first,
            tree_parents=tree_parents,
            tree_num_nodes=tree_num_nodes,
            TREE_WIDTH=0 if tree_parents is None else tree_parents.shape[1],
            num_warps=4,
        )
