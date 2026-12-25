# SPDX-License-Identifier: Apache-2.0
"""Precompile eager DSpark request kernels before graph capture on A5.

Triton-Ascend 3.6.0.post3 evaluates block batching using the grid and tensor
layouts. Use the runtime JITFunction objects and compile-only warmup with
real tensor descriptors. No live KV, block-table or sampler state is written.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import logger
from vllm.v1.worker.gpu.block_table import _gather_block_tables_kernel
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import _compute_local_logits_stats_kernel
from vllm.v1.worker.utils import _zero_kv_blocks_kernel

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

# Observed launch domains for DeepSeek V4 Flash K15. These are representatives,
# not dimensions to impose on the scheduler or the runtime kernels.
_KV_COUNTS = (2955, 8448)
_BF16_ROWS = (16, 17, 18, 19, 33, 34, 35, 36)
_TABLE_ROWS = (16, 64)
_VOCAB_TILE = 8192
_TABLE_TILE = 1024
_ACTIVE_ROWS = 4


@dataclass(frozen=True)
class _Key:
    device: torch.device
    grid: tuple[int, ...]
    tile: int
    capacity: int = 0
    vocab: int = 0
    dtype: torch.dtype | None = None
    mask_sliding_window: bool = False


class _RequestWarmup(AscendTritonJitKernel[_Key]):
    """Use the same JITFunction as serving without changing its call sites."""

    @property
    def supports_parallel_compile(self) -> bool:
        # Finish each Auto decision on the worker thread before capture.
        return False

    def get_warmup_keys(self, key: _Key) -> list[_Key]:
        return [key]

    def compile(self, compile_key: _Key) -> None:
        # The generic helper substitutes grid=(1,), bypassing Auto on post3.
        # These are compile-only descriptors. Never launch kernel[grid] on them.
        result = self.kernel.warmup(grid=compile_key.grid, **self.warmup_inputs(compile_key))
        selection = getattr(result, "block_auto_selection", None) or {}
        logger.debug(
            "DSpark JIT warmup kernel=%s grid=%s tile=%s dtype=%s factor=%s reason=%s key=%s",
            self.kernel.__name__,
            compile_key.grid,
            compile_key.tile,
            compile_key.dtype,
            selection.get("selected_factor"),
            selection.get("reason"),
            str(getattr(result, "hash", ""))[:20],
        )


class _KVWarmup(_RequestWarmup):
    kernel = _zero_kv_blocks_kernel

    def warmup_inputs(self, compile_key: _Key) -> dict[str, Any]:
        blocks, segments, _ = compile_key.grid
        device = compile_key.device
        # Only four 1-D metadata tensors are needed. Never allocate the KV pool.
        return dict(
            seg_addrs_ptr=torch.empty(segments, device=device, dtype=torch.uint64),
            seg_block_strides_ptr=torch.empty(segments, device=device, dtype=torch.int64),
            seg_page_sizes_ptr=torch.empty(segments, device=device, dtype=torch.int64),
            block_ids_ptr=torch.empty(blocks, device=device, dtype=torch.int64),
            BLOCK_SIZE=compile_key.tile,
        )


class _LogitsWarmup(_RequestWarmup):
    kernel = _compute_local_logits_stats_kernel

    def warmup_inputs(self, compile_key: _Key) -> dict[str, Any]:
        rows, width = compile_key.grid
        device = compile_key.device
        target = torch.empty((rows, compile_key.vocab), dtype=compile_key.dtype, device=device)
        draft = target.new_empty((1, 1, 1))
        args: dict[str, Any] = dict(
            target_logits_ptr=target,
            target_logits_stride=target.stride(0),
            draft_logits_ptr=draft,
            draft_logits_stride_0=draft.stride(0),
            draft_logits_stride_1=draft.stride(1),
            draft_logits_row_mapping_ptr=None,
            expanded_idx_mapping_ptr=torch.empty(rows, device=device, dtype=torch.int64),
            expanded_local_pos_ptr=torch.empty(rows, device=device, dtype=torch.int32),
            temp_ptr=torch.empty(compile_key.capacity, device=device, dtype=torch.float32),
            vocab_size=compile_key.vocab,
            num_logits=rows,
            BLOCK_SIZE=compile_key.tile,
            HAS_DRAFT_LOGITS=False,
            has_auto_blockify_blacklist_op=True,
        )
        # Match the no-draft launch on both vLLM 0.34 and newer sampler ABIs.
        if "draft_vocab_size" in self.kernel.arg_names:
            args["draft_vocab_size"] = compile_key.vocab
        if "draft_temp_ptr" in self.kernel.arg_names:
            args["draft_temp_ptr"] = args["temp_ptr"]
        for name in (
            "target_local_argmax",
            "target_local_max",
            "target_local_sumexp",
            "draft_local_max",
            "draft_local_sumexp",
        ):
            dtype = torch.int64 if name == "target_local_argmax" else torch.float32
            buf = torch.empty((rows, width), device=device, dtype=dtype)
            args[name + "_ptr"] = buf
            args[name + "_stride"] = buf.stride(0)
        return args


class _GatherWarmup(_RequestWarmup):
    kernel = _gather_block_tables_kernel

    def warmup_inputs(self, compile_key: _Key) -> dict[str, Any]:
        groups, _ = compile_key.grid
        device = compile_key.device
        counts = torch.empty((groups, compile_key.capacity), device=device, dtype=torch.int32)
        reach = torch.empty(groups, device=device, dtype=torch.int32)
        computed = (
            torch.empty(compile_key.capacity, device=device, dtype=torch.int32)
            if compile_key.mask_sliding_window
            else reach
        )
        return dict(
            batch_idx_to_req_idx=torch.empty(_ACTIVE_ROWS, device=device, dtype=torch.int64),
            src_block_table_ptrs=torch.empty(groups, device=device, dtype=torch.uint64),
            dst_block_table_ptrs=torch.empty(groups, device=device, dtype=torch.uint64),
            block_table_strides=torch.empty(groups, device=device, dtype=torch.int64),
            num_blocks_ptr=counts,
            num_blocks_stride=counts.stride(0),
            num_reqs=_ACTIVE_ROWS,
            num_computed_tokens_ptr=computed,
            sliding_window_reach_ptr=reach,
            block_sizes_ptr=torch.empty_like(reach),
            MASK_SLIDING_WINDOW=compile_key.mask_sliding_window,
            BLOCK_SIZE=compile_key.tile,
        )


_KV = _KVWarmup()
_LOGITS = _LogitsWarmup()
_GATHER = _GatherWarmup()


def register_dspark_request_kernels(runner: Any) -> None:
    """Register only the observed V2 Flash profile, in the active runner registry."""
    if runner.vocab_size != 129280 or runner.dtype != torch.bfloat16:
        return
    device, capacity = runner.device, runner.max_num_reqs
    zeroer = getattr(runner, "kv_block_zeroer", None)
    for component in getattr(zeroer, "_zeroers", ()):
        meta = getattr(component, "_meta", None)
        if meta is None:
            continue
        _, _, _, chunks, tile, segments = meta
        for count in _KV_COUNTS:
            _KV.register_warmup(_Key(device, (count, segments, chunks), tile))

    if getattr(runner, "rejection_sampler", None) is not None:
        vocab = runner.vocab_size
        width = (vocab + _VOCAB_TILE - 1) // _VOCAB_TILE
        for rows in _BF16_ROWS:
            _LOGITS.register_warmup(_Key(device, (rows, width), _VOCAB_TILE, capacity, vocab, torch.bfloat16))
        # The functional check uses a distinct FP32 specialization.
        _LOGITS.register_warmup(_Key(device, (16, width), _VOCAB_TILE, capacity, vocab, torch.float32))

    if runner.speculative_config.enable_adaptive_verification:
        # V2 prepare_attn supplies per-request token counts. Match the
        # constexpr selected by BlockTables.gather_block_tables.
        groups = runner.block_tables.num_kv_cache_groups
        mask = getattr(runner.block_tables, "has_sliding_window_groups", False)
        for rows in _TABLE_ROWS:
            if groups > 0 and rows <= capacity:
                _GATHER.register_warmup(_Key(device, (groups, rows), _TABLE_TILE, capacity, mask_sliding_window=mask))
