# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile the bounded V4.1 paged MQA row layouts before graph capture."""

from dataclasses import dataclass

import torch
from vllm.logger import logger
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.paged_mqa_rows import (
    _MQA_MAX_PAGES_PER_TILE,
    _PREFILL_MIN_REQ_BLOCK,
    _paged_mqa_rows_kernel,
)


@dataclass(frozen=True)
class _RowsKey:
    req_block: int
    pages: int
    stride: int
    topk: int
    ratio: int
    page_rows: int
    slots: bool
    lengths: bool


class _PagedMQARowsWarmup(AscendTritonJitKernel[_RowsKey]):
    kernel = _paged_mqa_rows_kernel

    def get_warmup_keys(self, *, max_reqs, pages, stride, topk, ratio, page_rows):
        # Eager prefill and slot-masked decode both write lengths. Only a
        # split C1 consumer rebuilds the row table without writing lengths.
        blocks = [1 << i for i in range((max_reqs - 1).bit_length() + 1)]
        keys = [_RowsKey(b, pages, stride, topk, ratio, page_rows, True, True) for b in blocks]
        for block in sorted({max(_PREFILL_MIN_REQ_BLOCK, b) for b in blocks}):
            keys.append(_RowsKey(block, pages, stride, topk, ratio, page_rows, False, True))
            if ratio == 1:
                keys.append(_RowsKey(block, pages, stride, topk, ratio, page_rows, False, False))
        return keys

    def warmup_inputs(self, key):
        i32 = TritonWarmupTensor(torch.int32)
        i64 = TritonWarmupTensor(torch.int64)
        return dict(
            # Prefill split starts are aligned to eight rows by _mqa_chunk_size.
            query_start_loc=i32,
            positions=i64,
            slots=i64,
            used=i32,
            request_pages=i32,
            owners=i32,
            visible=i32,
            row_pages=i32,
            lengths=i32,
            row_offset=0,
            Tokens=1,
            Requests=key.req_block,
            ReqBlock=key.req_block,
            Pages=key.pages,
            PageBlock=min(_MQA_MAX_PAGES_PER_TILE, triton.next_power_of_2(key.pages)),
            PageStride=key.stride,
            TopK=key.topk,
            HasSlots=key.slots,
            HasLengths=key.lengths,
            Ratio=key.ratio,
            PageRows=key.page_rows,
        )

    def __call__(self, **kwargs):
        # compile() selects kernel.warmup(). Keep runtime launches direct.
        return self.launch(((1,), kwargs), {})


_ROWS = _PagedMQARowsWarmup()


def register_paged_mqa_rows_warmup(runner):
    from vllm_ascend.core.kv_cache_interface import get_kv_cache_compression_ratio
    from vllm_ascend.utils import get_config_value, use_deepselect_indexer

    attn_groups = getattr(runner, "attn_groups", None)
    if not attn_groups:
        return

    config = runner.vllm_config
    tables = getattr(getattr(runner, "block_tables", None), "input_block_tables", None)
    for gid, groups in enumerate(attn_groups):
        for group in groups:
            if getattr(getattr(group, "backend", None), "metadata_role", None) != "Indexer":
                continue
            builder = group.get_metadata_builder(0)
            if not getattr(builder, "_uses_a5_packed_cache", False) or not use_deepselect_indexer(config):
                continue
            if tables is None or gid >= len(tables) or tables[gid] is None:
                logger.warning_once("Skipping paged MQA row warmup for group %d with no input block table.", gid)
                continue
            spec = builder.kv_cache_spec
            table = tables[gid]
            _ROWS.register_warmup(
                max_reqs=config.scheduler_config.max_num_seqs,
                pages=table.shape[1],
                stride=table.stride(0),
                topk=int(get_config_value(config.model_config.hf_text_config, "index_topk")),
                ratio=get_kv_cache_compression_ratio(spec),
                page_rows=spec.num_states,
            )
