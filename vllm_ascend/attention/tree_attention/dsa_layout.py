# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Mapping
from typing import NamedTuple

import torch

from vllm_ascend.attention.tree_attention.common_tree import get_glm_tree_spec_config, max_decode_width
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec

PAGE = 128
# Two private pages hold a partial prefix (at most PAGE - 1 keys) and the entire path.
MAX_WIDTH = PAGE + 1
MAX_PAGE_COUNT = (1 << 31) // PAGE
IndexerCacheTensors = tuple[torch.Tensor, torch.Tensor]


def indexer_scratch_blocks(vllm_config) -> int:
    return 2 * max_decode_width(vllm_config) * vllm_config.scheduler_config.max_num_seqs


def indexer_scratch_bytes(vllm_config, layouts: Mapping[str, object]) -> int:
    """Reserve the private K and scale pages once per physical indexer layer."""
    if get_glm_tree_spec_config(vllm_config) is None:
        return 0
    page_bytes = sum(spec.page_size_bytes for spec in layouts.values() if isinstance(spec, AscendSFAIndexerCacheSpec))
    return indexer_scratch_blocks(vllm_config) * page_bytes


def index_rows(
    widths: Iterable[int],
    prefills: Iterable[bool],
    padded_rows: int,
    device: torch.device,
    *,
    tree_width: int = MAX_WIDTH,
) -> torch.Tensor:
    if not 2 <= tree_width <= MAX_WIDTH or padded_rows < 0:
        raise ValueError("Invalid GLM tree width or capture row count")
    entries = []
    cursor = 0
    for request, (width, prefill) in enumerate(zip(widths, prefills, strict=True)):
        if width < 0 or (not prefill and width > tree_width):
            raise ValueError(f"Invalid GLM tree verification width {width}")
        if not prefill and width > 1:
            entries.extend((request, i, cursor + i + 1, width) for i in range(width))
        elif width:
            entries.append((request, -1, cursor + width, width))
        cursor += width
    if padded_rows:
        if padded_rows < len(entries):
            raise ValueError("GLM tree capture has fewer slots than active QLI sequences")
        entries.extend([(0, -1, cursor, 0)] * (padded_rows - len(entries)))
    return torch.tensor(entries, device=device, dtype=torch.int32).view(-1, 4)


class TreeIndexPlan(NamedTuple):
    ends: torch.Tensor
    lengths: torch.Tensor
    block_table: torch.Tensor
    sources: torch.Tensor
    prefix: torch.Tensor
    path: torch.Tensor
