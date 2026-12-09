# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.core.kv_cache_compat import SlidingWindowSpec, UniformTypeKVCacheSpecs
from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Trimming costs a few fixed launches, so skip unless at least this many rows drop.
MIN_TRIMMED_CONTEXT_ROWS = 2048


def _iter_leaf_kv_cache_specs(spec: Any) -> Iterator[Any]:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        for inner in spec.kv_cache_specs.values():
            yield from _iter_leaf_kv_cache_specs(inner)
    else:
        yield spec


class DFlashContextTrimMixin:
    """Trim windowed DFlash/DSpark draft context rows to each request's tail."""

    vllm_config: "VllmConfig"
    device: torch.device
    num_speculative_steps: int
    num_query_per_req: int
    kv_cache_config: Any
    attn_groups: list[list[Any]]
    context_positions: torch.Tensor
    _context_slot_mappings: torch.Tensor

    # Defaults keep __new__()-constructed unit test stubs safe.
    _ascend_kept_context_len: int | None = None
    _ascend_kept_rows: torch.Tensor | None = None
    _ascend_kept_invalid: torch.Tensor | None = None
    _ascend_context_compacted: bool = False

    def _draft_kv_window_info(self) -> tuple[list[int], bool] | None:
        if not vllm_version_is("0.34.0"):
            kv_cache_config = getattr(self, "kv_cache_config", None)
            if kv_cache_config is None:
                return None
            gids = [gid for gid, groups in enumerate(self.attn_groups) if groups]
            if not gids:
                return None
            kv_groups = kv_cache_config.kv_cache_groups
            if any(gid >= len(kv_groups) for gid in gids):
                return None
            draft_groups = [kv_groups[gid] for gid in gids]
            windows = [
                kv_group.sliding_window_reach + 1 if issubclass(kv_group.manager_cls, SlidingWindowManager) else 0
                for kv_group in draft_groups
            ]
            return windows, any(kv_group.prefix_cacheable for kv_group in draft_groups)

        specs = [
            leaf
            for groups in self.attn_groups
            for group in groups
            for leaf in _iter_leaf_kv_cache_specs(getattr(group, "kv_cache_spec", None))
        ]
        if not specs or any(spec is None for spec in specs):
            return None
        windows = [spec.sliding_window if isinstance(spec, SlidingWindowSpec) else 0 for spec in specs]
        return windows, any(is_prefix_cacheable(spec) for spec in specs)

    def _init_ascend_context_trim(self) -> None:
        self._ascend_kept_context_len = None
        self._ascend_kept_rows = None
        self._ascend_kept_invalid = None
        self._ascend_context_compacted = False

        # Yield to upstream context trimming once it lands in vLLM.
        if hasattr(DFlashSpeculator, "_select_context_rows"):
            return
        # Under target PCP, last_hidden_states may stay rank-local and global
        # query_start_loc may include padding; draft DCP shards KV across ranks.
        if getattr(self, "pcp_manager", None) is not None or getattr(self, "dcp_size", 1) > 1:
            return
        window_info = self._draft_kv_window_info()
        num_steps = getattr(self, "num_speculative_steps", None)
        num_query = getattr(self, "num_query_per_req", None)
        if window_info is None or num_steps is None or num_query is None:
            return
        windows, any_prefix_cacheable = window_info
        cache_config = getattr(self.vllm_config, "cache_config", None)
        reusable = any_prefix_cacheable and (
            bool(cache_config and cache_config.enable_prefix_caching)
            or getattr(self.vllm_config, "kv_transfer_config", None) is not None
        )
        if (
            min(windows) <= num_steps
            or reusable
            or getattr(type(self), "prepare_context_anchor", None)
            is not getattr(DFlashSpeculator, "prepare_context_anchor", None)
        ):
            return

        # The query block can shift the window when clamped at max_model_len.
        self._ascend_kept_context_len = max(windows) + num_query

    def _select_ascend_context_rows(self, input_batch: InputBatch, num_reqs: int) -> int:
        self._ascend_kept_rows = None
        self._ascend_kept_invalid = None
        self._ascend_context_compacted = False
        if self._ascend_kept_context_len is None or num_reqs <= 0 or getattr(self, "pcp_manager", None) is not None:
            return int(getattr(input_batch, "num_tokens", 0))
        num_tokens = input_batch.num_tokens
        if num_tokens <= MIN_TRIMMED_CONTEXT_ROWS:
            return num_tokens
        kept_lens = np.minimum(input_batch.num_scheduled_tokens[:num_reqs], self._ascend_kept_context_len)
        num_kept = int(kept_lens.sum())
        if num_kept <= 0 or num_tokens - num_kept < MIN_TRIMMED_CONTEXT_ROWS:
            return num_tokens

        # Stage each H2D upload in a fresh pinned host tensor so concurrent
        # steps never overwrite a slot while an earlier copy is still in flight.
        kept_lens_dev = async_tensor_h2d(kept_lens, device=self.device, dtype=torch.int64)
        # Count back from device query_start_loc, which adaptive verification may shorten;
        # mark rows falling before their request's start so their KV slots become PAD.
        qsl = input_batch.query_start_loc[: num_reqs + 1].to(device=self.device, dtype=torch.int64)
        offsets = qsl[1:] - kept_lens_dev.cumsum(0)
        rows = torch.arange(num_kept, dtype=torch.int64, device=self.device)
        rows += offsets.repeat_interleave(kept_lens_dev, output_size=num_kept)
        req_starts = qsl[:num_reqs].repeat_interleave(kept_lens_dev, output_size=num_kept)
        self._ascend_kept_invalid = rows < req_starts
        self._ascend_kept_rows = rows.clamp_min_(0)
        return num_kept

    @contextmanager
    def _ascend_context_trim_step(self, input_batch: InputBatch, num_reqs: int, skip_trim: bool) -> Iterator[None]:
        if skip_trim or self._ascend_kept_context_len is None:
            self._ascend_kept_rows = None
            self._ascend_kept_invalid = None
            self._ascend_context_compacted = False
        else:
            self._select_ascend_context_rows(input_batch, num_reqs)
        try:
            yield
        finally:
            self._ascend_kept_rows = None
            self._ascend_kept_invalid = None
            self._ascend_context_compacted = False

    def _compact_ascend_context_buffers(self) -> None:
        rows = self._ascend_kept_rows
        if rows is None or self._ascend_context_compacted:
            return
        num_kept = rows.shape[0]
        self.context_positions[:num_kept] = self.context_positions.index_select(0, rows)
        slots = self._context_slot_mappings.index_select(1, rows)
        if self._ascend_kept_invalid is not None:
            slots.masked_fill_(self._ascend_kept_invalid.unsqueeze(0), PAD_SLOT_ID)
        self._context_slot_mappings[:, :num_kept] = slots
        self._ascend_context_compacted = True

    def _store_hidden_states(
        self,
        num_tokens: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_graph_tokens: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        rows = self._ascend_kept_rows
        if rows is None:
            super()._store_hidden_states(  # type: ignore[misc]
                num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens, *args, **kwargs
            )
            return
        self._compact_ascend_context_buffers()
        num_tokens = rows.shape[0]
        if aux_hidden_states:
            aux_hidden_states = [h.index_select(0, rows) for h in aux_hidden_states]
        else:
            last_hidden_states = last_hidden_states.index_select(0, rows)
        super()._store_hidden_states(  # type: ignore[misc]
            num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens, *args, **kwargs
        )

    def _precompute_context_kv(self, start: int, end: int, dummy_run: bool = False, *args: Any, **kwargs: Any) -> None:
        rows = self._ascend_kept_rows
        if rows is None:
            super()._precompute_context_kv(start, end, dummy_run, *args, **kwargs)  # type: ignore[misc]
            return
        self._compact_ascend_context_buffers()
        end = min(end, rows.shape[0])
        if start >= end:
            return
        super()._precompute_context_kv(start, end, dummy_run, *args, **kwargs)  # type: ignore[misc]

    def _prepare_graph_replay(
        self,
        input_batch: InputBatch,
        num_graph_reqs: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_rejected: torch.Tensor,
        dummy_run: bool,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        rows = self._ascend_kept_rows
        if rows is None:
            super()._prepare_graph_replay(  # type: ignore[misc]
                input_batch,
                num_graph_reqs,
                last_hidden_states,
                aux_hidden_states,
                num_rejected,
                dummy_run,
                *args,
                **kwargs,
            )
            return
        self._compact_ascend_context_buffers()
        trimmed_batch = replace(input_batch, num_tokens=rows.shape[0])
        try:
            super()._prepare_graph_replay(  # type: ignore[misc]
                trimmed_batch,
                num_graph_reqs,
                last_hidden_states,
                aux_hidden_states,
                num_rejected,
                dummy_run,
                *args,
                **kwargs,
            )
        finally:
            self._ascend_kept_rows = None
            self._ascend_kept_invalid = None
            self._ascend_context_compacted = False
