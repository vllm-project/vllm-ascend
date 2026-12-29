# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache metadata and execution backends for the GLM-Next pooled indexer."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn
from vllm import envs as vllm_envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode, decode_cudagraph_capture_max_tokens, decode_cudagraph_capture_shapes
from vllm.distributed import (
    get_dcp_group,
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import logger
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpec, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import (
    _index_select_kv_blocks,
    as_byte_view,
    build_sfa_dcp_compact_kv_metadata,
    get_sfa_dcp_local_block_table,
    get_sfa_dcp_max_local_block_table_cols,
    get_sfa_pcp_global_metadata,
)
from vllm_ascend.attention.context_parallel.sharded_indexer import distributed_topk
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    KVCacheRuntimeShapes,
    has_requests_to_run_as_prefill,
    split_decodes_and_prefills,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    get_kv_cache_compression_ratio,
)
from vllm_ascend.device.hardware_profile import AttentionBackendFamily, get_current_hardware_profile
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.hisparse.utils import CANN_KPOOL_MAX_POOLED_ROWS, is_hisparse_enabled
from vllm_ascend.ops.keypool import KeyPoolOp, TileLangKeyPoolOp, build_keypool_op, symmetric_int8
from vllm_ascend.ops.tilelang import is_ascend_tilelang_available
from vllm_ascend.ops.tilelang.pool_key_indexer.pool_cache_layout import score_hint_args
from vllm_ascend.utils import is_mtp_layer, is_pd_decode_recompute_scheduler_enabled

# Below this many query rows per rank, keep every rank scoring the whole
# batch: short batches spend more on the extra TP gather than the removed
# duplicate scoring saves (mirrors the upstream vLLM total-rows gate).
MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK = 1024

# Sharding also needs enough cumulative scoring work to amortize the padded
# TP gather and its synchronization. A boundary-sized batch of shallow rows
# (one fresh 8k-token prompt at the TP8 floor = 8192 rows x ~1024 pooled keys
# = 8Mi pairs) measurably regressed tail TTFT under saturation on 910C, while
# deep-context steps of the same row count (>= ~25Mi pairs, e.g. the second
# 8k chunk of a 32k prompt) gain. Gate on the work actually saved: twice the
# boundary fresh-prompt work. The floor is TP-independent and conservative
# for TP < 8 (smaller boundary prompts carry less work).
MIN_GLM53_INDEXER_TP_SHARD_COST = 16 * 1024 * 1024


def balanced_indexer_row_shard(
    seq_lens_cpu: torch.Tensor,
    query_lens_cpu: torch.Tensor,
    pool_size: int,
    tp_size: int,
    min_rows_per_rank: int,
) -> tuple[int, ...] | None:
    """Return contiguous per-rank query row counts balanced by scoring work.

    Row cost is the number of pooled keys the row must score, which grows
    with its visible history; contiguous slices keep the request order intact.
    Declines below the per-rank row floor or the cumulative-cost floor, in
    which case every rank scores the whole batch on the original path.
    """
    query_lens = query_lens_cpu.to(dtype=torch.int64, device="cpu")
    seq_lens = seq_lens_cpu[: query_lens.shape[0]].to(dtype=torch.int64, device="cpu")
    num_rows = int(query_lens.sum().item())
    if tp_size < 2 or num_rows < min_rows_per_rank * tp_size:
        return None

    first_key = torch.repeat_interleave(seq_lens - query_lens + 1, query_lens)
    row_in_request = torch.arange(num_rows, dtype=torch.int64, device="cpu") - torch.repeat_interleave(
        torch.cumsum(query_lens, dim=0) - query_lens,
        query_lens,
    )
    cumulative_cost = torch.cumsum((first_key + row_in_request) // pool_size, dim=0)
    total_cost = int(cumulative_cost[-1].item()) if cumulative_cost.numel() else 0
    if total_cost < MIN_GLM53_INDEXER_TP_SHARD_COST:
        return None

    targets = torch.arange(1, tp_size, dtype=torch.int64, device="cpu") * total_cost // tp_size
    boundaries = [0, *torch.searchsorted(cumulative_cost, targets).tolist(), num_rows]
    # Keep >= 1 row per rank; this also handles repeated costs from pooling.
    for index in range(1, tp_size):
        boundaries[index] = max(boundaries[index], boundaries[index - 1] + 1)
    for index in range(tp_size - 1, 0, -1):
        boundaries[index] = min(boundaries[index], boundaries[index + 1] - 1)
    return tuple(boundaries[index + 1] - boundaries[index] for index in range(tp_size))


@dataclass(frozen=True)
class AscendIndexerKPoolRowShard:
    """One TP rank's contiguous slice of the replicated indexer query rows.

    The scoring metadata below covers only the slice's active (non-empty)
    requests, rebased to the rank-local frame; ``positions`` keeps global
    values so per-row index packing is unchanged. Cache writes stay
    replicated and never consult this shard.
    """

    start: int
    stop: int
    sizes: tuple[int, ...]
    positions: torch.Tensor
    cum_query_lens: torch.Tensor
    seq_lens: torch.Tensor
    pool_tail: torch.Tensor
    block_table: torch.Tensor
    max_visible_pools: int | None = None


_ROW_SHARD_EXCHANGE_WORKSPACE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _row_shard_exchange_chunk_rows(capacity: int, world_size: int) -> int:
    """Per-rank row chunk size that bounds the gathered output to O(capacity).

    With ``chunk_rows = ceil(capacity / world_size)``, ``gather_out`` holds
    ``world_size * chunk_rows`` rows (~1x ``topk_buffer``) and ``scratch``
    holds ``chunk_rows`` rows (~1/tp), reducing the permanent shared workspace
    from ``(1 + tp) * capacity`` to ``(1 + 1 / tp) * capacity`` (a ``1 / tp``
    factor, e.g. -87.5% at TP8). Balanced splits (``max_rows <= chunk_rows``)
    still run in a single collective; skewed splits exchange in chunks with
    identical total communication bytes.
    """
    if capacity <= 0 or world_size <= 1:
        return capacity
    return (capacity + world_size - 1) // world_size


def _row_shard_exchange_reservation_supported(parallel_config: Any, cudagraph_mode: Any) -> bool:
    """Config-level precheck: can the sharded exchange ever run here?

    The per-batch floors (row count, cumulative cost) are judged at planning
    time; this deployment-shape predicate only gates the workspace
    reservation made at model-build time.
    """
    return (
        parallel_config.tensor_parallel_size > 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and cudagraph_mode != CUDAGraphMode.FULL
    )


def _ensure_row_shard_exchange_workspace(
    topk_buffer: torch.Tensor, width: int, world_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single scratch/gather pair per device, shared by every indexer layer.

    Indexer layers execute sequentially within a step, each writing into the
    shared ``topk_indices_buffer``; the exchange transients share that
    lifetime, so one workspace serves all layers (and the MTP draft layers).
    Slots are sized to ``chunk_rows = ceil(capacity / world_size)`` so the
    gathered tensor stays ``O(capacity)`` (~1x ``topk_buffer``, matching
    upstream ``all_gatherv``) instead of ``world_size * capacity``: total
    workspace is ``(1 + 1 / tp) * capacity * width * element_size`` bytes
    (72 MiB vs 577 MiB at TP8 / 8192 rows / 2051 int32 columns, -87.5%),
    allocated once per process at backend init -- before the memory profile --
    so the KV-cache budget accounts for it on every model runner (MRv2 profiles
    with skip_attn and never executes the exchange).
    """
    workspace = _ROW_SHARD_EXCHANGE_WORKSPACE.get(topk_buffer.device)
    if workspace is None:
        chunk_rows = _row_shard_exchange_chunk_rows(topk_buffer.shape[0], world_size)
        workspace = (
            torch.empty((chunk_rows, width), dtype=topk_buffer.dtype, device=topk_buffer.device),
            torch.empty((world_size * chunk_rows, width), dtype=topk_buffer.dtype, device=topk_buffer.device),
        )
        _ROW_SHARD_EXCHANGE_WORKSPACE[topk_buffer.device] = workspace
    assert workspace[0].shape[1] == width, "shared exchange workspace width mismatch"
    return workspace


def _exchange_row_shard_topk(
    topk_buffer: torch.Tensor,
    shard: AscendIndexerKPoolRowShard,
    width: int,
) -> None:
    """Gather per-rank index slices back into the global row order.

    Ascend's TP communicator lacks a non-blocking variadic all-gatherv, so
    pad each rank's slice to the largest per-rank row count and slice the
    gathered tensor by rank offsets. Slices exceeding ``chunk_rows =
    ceil(capacity / world_size)`` are exchanged in chunks reusing the same
    ``O(capacity)`` workspace without extra allocations; balanced splits still
    execute in a single collective.
    """
    tp_group = get_tp_group()
    scratch, gather_out = _ensure_row_shard_exchange_workspace(topk_buffer, width, tp_group.world_size)
    local_rows = topk_buffer[shard.start : shard.stop, :width]
    num_rows = local_rows.shape[0]
    max_rows = max(shard.sizes)
    chunk_rows = scratch.shape[0]
    assert chunk_rows > 0 and gather_out.shape[0] >= len(shard.sizes) * chunk_rows
    group = tp_group.device_group
    for row_offset in range(0, max_rows, chunk_rows):
        chunk_len = min(chunk_rows, max_rows - row_offset)
        local = scratch[:chunk_len]
        local_valid = max(0, min(num_rows - row_offset, chunk_len))
        if local_valid:
            local[:local_valid].copy_(local_rows[row_offset : row_offset + local_valid])
        if local_valid < chunk_len:
            local[local_valid:].fill_(-1)
        gathered = gather_out[: len(shard.sizes) * chunk_len]
        torch.distributed.all_gather_into_tensor(gathered, local, group=group)
        offset = 0
        for rank, size in enumerate(shard.sizes):
            rank_valid = max(0, min(size - row_offset, chunk_len))
            # This rank's slice is already in place at [shard.start:shard.stop],
            # and peer slices write strictly disjoint [offset:offset+size] ranges.
            if rank_valid and not (offset == shard.start and offset + size == shard.stop):
                topk_buffer[offset + row_offset : offset + row_offset + rank_valid, :width].copy_(
                    gathered[rank * chunk_len : rank * chunk_len + rank_valid]
                )
            offset += size


def _get_kpool_pcp_global_metadata(
    common: CommonAttentionMetadata, pcp_context: Any, cache_group_idx: int, *, decode_sharded: bool = False
) -> CommonAttentionMetadata:
    global_batch = pcp_context.global_batch
    num_reqs = global_batch.num_reqs
    num_tokens = global_batch.num_tokens
    if decode_sharded and not has_requests_to_run_as_prefill(global_batch):
        # Capture and replay must compress the same global extent even when
        # fewer requests are scheduled. Padding has zero lengths and -1 slots.
        num_reqs = global_batch.num_reqs_after_padding
        num_tokens = global_batch.num_tokens_after_padding
    query_lens = global_batch.query_start_loc_np[1 : num_reqs + 1] - global_batch.query_start_loc_np[:num_reqs]
    seq_lens = global_batch.seq_lens[:num_reqs]
    if seq_lens.numel() < num_reqs:
        # Some global batch views expose only live request lengths. Graph
        # padding must remain inactive in the compressed-cache write metadata.
        seq_lens = torch.nn.functional.pad(seq_lens, (0, num_reqs - seq_lens.numel()))
    return get_sfa_pcp_global_metadata(common, pcp_context, cache_group_idx).replace(
        num_reqs=num_reqs,
        num_input_tokens=num_tokens,
        seq_lens=seq_lens,
        slot_mapping=pcp_context.global_slot_mappings[cache_group_idx, :num_tokens],
        max_query_len=int(max(query_lens, default=0)),
    )


def _pool_score_block_table(table: torch.Tensor, table_page_size: int, cache_page_size: int) -> torch.Tensor:
    """Convert block-table subpage IDs to the physical pages shared by K and its scales."""
    if table_page_size <= 0 or cache_page_size <= 0 or cache_page_size % table_page_size:
        raise ValueError("FP8 KPool cache pages must contain whole block-table subpages.")
    if table_page_size == cache_page_size:
        return table
    subpages = cache_page_size // table_page_size
    if table.shape[1] % subpages:
        raise ValueError("FP8 KPool block-table width must cover whole cache pages.")
    # Each wide page has consecutive subpage IDs. Floor division keeps -1 padding invalid.
    return torch.div(table[:, ::subpages], subpages, rounding_mode="floor")


@dataclass
class _DCPPoolSelection:
    """Per-query CANN inputs and merge bounds shared by all scoring layers."""

    interleave: int
    query_ends: torch.Tensor
    pool_lens: torch.Tensor
    pool_tail: torch.Tensor
    block_table: torch.Tensor
    visible_lengths: torch.Tensor


@dataclass
class AscendIndexerKPoolMetadata:
    """Metadata for compressed indexer cache writes and top-k reads."""

    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    positions: torch.Tensor
    block_size: int
    compress_ratio: int
    cache_role: str = "indexer"
    cum_query_lens: torch.Tensor | None = None
    raw_seq_lens: torch.Tensor | None = None
    seq_lens_cpu: torch.Tensor | None = None
    num_actual_tokens: int = 0
    query_start_loc: torch.Tensor | None = None
    start_pos: torch.Tensor | None = None
    pool_tail: torch.Tensor | None = None
    keypool_state_table: torch.Tensor | None = None
    keypool_start_offsets: torch.Tensor | None = None
    pooled_slot_mapping: torch.Tensor | None = None
    write_metadata: "AscendIndexerKPoolMetadata | None" = None
    pcp_hidden_restore_indices: torch.Tensor | None = None
    pcp_local_token_count: int = 0
    # Per-rank contiguous scoring slice, or None for the replicated path.
    indexer_row_shard: AscendIndexerKPoolRowShard | None = None
    dcp_selection: _DCPPoolSelection | None = None
    # Prefill with DCP uses a transient, rank-major view of the active history.
    kv_gather_block_ids: torch.Tensor | None = None
    max_visible_pools: int | None = None
    is_pcp_prefill: bool = False
    pcp_queries_cover_pool: bool = False
    uniform_score_tiles: torch.Tensor | None = None


def _can_use_tilelang_pool(config: VllmConfig, cache_dtype: torch.dtype) -> bool:
    return (
        cache_dtype == torch.float8_e4m3fn
        and config.parallel_config.decode_context_parallel_size == 1
        and not vllm_envs.VLLM_BATCH_INVARIANT
        and config.kernel_config.enable_jit_warmup
        and is_ascend_tilelang_available()
    )


def _pcp_uses_live_metadata(context: ForwardContext) -> bool:
    # PIECEWISE breaks at mla_forward. A merged FULL capture can report NONE.
    if context.cudagraph_runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
        return False
    return not context.additional_kwargs.get("capturing", False)


def _pcp_queries_cover_pool(common: CommonAttentionMetadata, pool_size: int) -> bool:
    """Every local segment must guarantee work before dropping CANN's dummy request."""
    starts = common.query_start_loc_cpu
    n = common.num_reqs
    if not n or starts is None or starts.device.type != "cpu" or starts.numel() < n + 1:
        return False
    offsets = starts[: n + 1].numpy()
    return bool(
        offsets[0] == 0 and offsets[-1] == common.num_actual_tokens and (offsets[1:] - offsets[:-1] >= pool_size).all()
    )


@dataclass
class _KPoolMetadataBuffers:
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    cum_query_lens: torch.Tensor
    raw_seq_lens: torch.Tensor
    positions: torch.Tensor
    query_start_loc: torch.Tensor
    start_pos: torch.Tensor
    pool_tail: torch.Tensor
    start_offsets: torch.Tensor
    pooled_slot_mapping: torch.Tensor
    uniform_score_tiles: torch.Tensor | None = None


class AscendIndexerKPoolMetadataBuilder(AttentionMetadataBuilder):
    """Build pool-level addressing for the compressed indexer cache."""

    @classmethod
    def get_varlen_cudagraph_max_query_len(cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec) -> int | None:
        return max_decode_query_len(vllm_config)

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec,
    ) -> AttentionCGSupport:
        # This cache-only builder still participates in graph capability
        # reduction. Its decode metadata uses persistent buffers refreshed in
        # place, so it must not disable the main model's uniform decode graph.
        return AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: MLAAttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        if not isinstance(kv_cache_spec, MLAAttentionSpec):
            raise TypeError(
                f"Ascend Indexer KPool backend requires MLAAttentionSpec, got {type(kv_cache_spec).__name__}."
            )
        compress_ratio = get_kv_cache_compression_ratio(kv_cache_spec)
        if compress_ratio <= 1:
            raise ValueError(f"Ascend Indexer KPool cache requires compress_ratio > 1, got {compress_ratio}.")
        if not layer_names or any(not name.endswith(".indexer.k_cache") for name in layer_names):
            raise ValueError(f"Invalid Indexer KPool cache layer names: {layer_names}.")
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        use_hisparse = is_hisparse_enabled(vllm_config)
        # The HiSparse indexer has its own packed manager pages; its table and
        # slot mapping are not split like the ordinary main/Indexer group.
        self.logical_block_size = kv_cache_spec.block_size if use_hisparse else vllm_config.cache_config.block_size
        # AttentionGroup.create_metadata_builders() passes a copied spec whose
        # block_size is the final per-group kernel block size.
        self.kernel_block_size = kv_cache_spec.block_size
        if self.kernel_block_size <= 0 or self.logical_block_size % self.kernel_block_size:
            raise ValueError(
                "GLM-Next logical block size must contain whole kernel blocks: "
                f"logical={self.logical_block_size}, kernel={self.kernel_block_size}."
            )
        self.compress_ratio = compress_ratio
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.dcp_pool_interleave = 0
        if self.dcp_size > 1:
            interleave = vllm_config.parallel_config.cp_kv_cache_interleave_size
            if interleave < self.kernel_block_size or interleave % self.kernel_block_size:
                raise ValueError("GLM KPool DCP interleave must contain whole indexer kernel pages.")
            self.dcp_pool_interleave = interleave // compress_ratio
        spec_config = getattr(vllm_config, "speculative_config", None)
        self.decode_threshold = 1 + (spec_config.num_speculative_tokens if spec_config is not None else 0)
        self.is_pcp_decode_sharded = vllm_config.parallel_config.pcp_shard_decode_requests
        if self.kernel_block_size % self.compress_ratio:
            raise ValueError(
                "GLM-Next kernel block size must be divisible by the compression "
                f"ratio: kernel={self.kernel_block_size}, ratio={self.compress_ratio}."
            )
        self.kernel_row_block_size = self.kernel_block_size // self.compress_ratio
        if use_hisparse and (
            self.kernel_row_block_size > CANN_KPOOL_MAX_POOLED_ROWS or self.kernel_row_block_size % 16
        ):
            raise ValueError(
                f"HiSparse KPool needs 16-{CANN_KPOOL_MAX_POOLED_ROWS} pooled rows per page in multiples of 16, "
                f"got {self.kernel_row_block_size}."
            )
        # MTP tables count expanded kernel pages.
        self.kernel_blocks_per_logical_block = self.logical_block_size // self.kernel_block_size
        self._dcp_local_cols = get_sfa_dcp_max_local_block_table_cols(
            vllm_config.model_config.max_model_len,
            self.logical_block_size,
            self.dcp_size,
            self.kernel_blocks_per_logical_block,
        )
        self._dcp_columns = torch.arange(self._dcp_local_cols * self.dcp_size, device=device, dtype=torch.int32)
        scheduler_config = vllm_config.scheduler_config
        # Builders also run in CPU unit tests without the distributed runtime;
        # treat that as TP1 so the sharding gate stays closed there.
        self.tp_size = get_tensor_model_parallel_world_size() if torch.distributed.is_initialized() else 1
        self._max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        # FULL draft graphs can pad requests beyond max_num_seqs.
        self._max_num_metadata_reqs = max(scheduler_config.max_num_seqs, self._max_num_batched_tokens)
        self._max_num_write_tokens = self._max_num_batched_tokens * self.pcp_size
        self._prepare_score_hint = _can_use_tilelang_pool(vllm_config, kv_cache_spec.dtype)
        # Keep captured storage isolated between MTP draft steps.
        self._metadata_buffers: dict[int, _KPoolMetadataBuffers] = {}
        self._write_metadata_buffers: dict[int, _KPoolMetadataBuffers] = {}
        self._captured_state_tables: dict[tuple[int, int, int], torch.Tensor] = {}
        self._captured_dcp_selections: dict[tuple[int, int, int], _DCPPoolSelection] = {}
        self._state_table_scratch: dict[int, torch.Tensor] = {}
        self._state_table_shapes: dict[int, tuple[int, int]] = {}

    def _indexer_row_sharding_supported(self, num_rows: int, graph_capture: bool) -> bool:
        """Row sharding applies to pure-TP, non-graph-captured prefills only.

        The exchange adds one collective per layer, so batches below the row
        threshold keep the fully replicated path with zero new communication.
        """
        return (
            self.tp_size > 1
            and self.pcp_size == 1
            and self.vllm_config.parallel_config.decode_context_parallel_size == 1
            and not graph_capture
            and self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL
            and num_rows >= MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK * self.tp_size
        )

    def _build_indexer_row_shard(
        self, common_attn_metadata: CommonAttentionMetadata, graph_capture: bool
    ) -> AscendIndexerKPoolRowShard | None:
        """Plan this rank's cost-balanced contiguous slice of the query rows.

        Every rank runs this deterministically on the same scheduler batch,
        so the slices agree without any extra synchronization. Each sliced
        request keeps scoring its full visible key history: a request cut by
        a slice boundary reports the last covered row's visible length, and
        CANN's causal masking derives the remaining rows from it.
        """
        num_rows = int(common_attn_metadata.num_actual_tokens)
        if not self._indexer_row_sharding_supported(num_rows, graph_capture):
            return None
        num_reqs = common_attn_metadata.num_reqs
        # With adaptive verification enabled, only pure prefill batches can use row sharding.
        spec = getattr(self.vllm_config, "speculative_config", None)
        if getattr(spec, "enable_adaptive_verification", False) and (
            common_attn_metadata.is_prefilling is None
            or common_attn_metadata.is_prefilling[:num_reqs].count_nonzero().item() != num_reqs
        ):
            return None
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1].to(
            dtype=torch.int64, device="cpu"
        )
        query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        # seq_lens_cpu can be None in async spec-decode mode; try the CPU
        # mirrors first and only pay the device copy as a last resort. In
        # non-async mode the mirror matches the device seq_lens exactly
        # (same source values), and the copy is a few hundred int64s on
        # sharded prefill batches only.
        if common_attn_metadata._seq_lens_cpu is not None:
            seq_lens_source = common_attn_metadata._seq_lens_cpu
        elif common_attn_metadata.seq_lens_cpu is not None:
            seq_lens_source = common_attn_metadata.seq_lens_cpu
        else:
            seq_lens_source = common_attn_metadata.seq_lens.cpu()
        seq_lens_cpu = seq_lens_source[:num_reqs].to(dtype=torch.int64, device="cpu")
        sizes = balanced_indexer_row_shard(
            seq_lens_cpu,
            query_lens_cpu,
            self.compress_ratio,
            self.tp_size,
            MIN_GLM53_INDEXER_TP_SHARD_ROWS_PER_RANK,
        )
        if sizes is None:
            return None

        rank = get_tensor_model_parallel_rank()
        start = int(sum(sizes[:rank]))
        stop = start + sizes[rank]
        request_starts = query_start_loc_cpu[:-1]
        local_starts = (start - request_starts).clamp(min=0).minimum(query_lens_cpu)
        local_stops = (stop - request_starts).clamp(min=0).minimum(query_lens_cpu)
        local_lens = local_stops - local_starts
        active = local_lens > 0
        if not bool(active.any()):
            return None
        local_query_lens = local_lens[active]
        # The slice's last covered row of each request keeps its global
        # visible token count; earlier rows follow from CANN's causal mask.
        local_visible = seq_lens_cpu[active] - (query_lens_cpu[active] - local_stops[active]).clamp(min=0)
        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        cum_query_lens = torch.cumsum(local_query_lens, dim=0)
        seq_lens = local_visible // self.compress_ratio
        pool_tail = local_visible % self.compress_ratio
        block_table = common_attn_metadata.block_table_tensor[:num_reqs]
        if self.device.type == "npu" and block_table.device == self.device:
            # Avoid synchronizing with the preceding step's queued compute.
            row_metadata = torch.stack((active_indices, cum_query_lens, seq_lens, pool_tail)).pin_memory()
            device_metadata = row_metadata.to(self.device, non_blocking=True)
            active_indices, cum_query_lens, seq_lens, pool_tail = device_metadata.unbind(0)
            block_table = block_table.index_select(0, active_indices)
        else:
            block_table = block_table.index_select(0, active_indices.to(block_table.device))
            cum_query_lens = cum_query_lens.to(self.device)
            seq_lens = seq_lens.to(self.device)
            pool_tail = pool_tail.to(self.device)
        return AscendIndexerKPoolRowShard(
            start=start,
            stop=stop,
            sizes=sizes,
            positions=common_attn_metadata.positions[start:stop],
            cum_query_lens=cum_query_lens,
            seq_lens=seq_lens,
            pool_tail=pool_tail,
            block_table=block_table,
            max_visible_pools=(
                max(0, int(local_visible.max())) // self.compress_ratio if self._prepare_score_hint else None
            ),
        )

    def _get_metadata_buffers(
        self, common_attn_metadata: CommonAttentionMetadata, *, write: bool = False, step_key: int | None = None
    ) -> _KPoolMetadataBuffers:
        key = common_attn_metadata.slot_mapping.data_ptr() if step_key is None else step_key
        metadata_buffers = self._write_metadata_buffers if write else self._metadata_buffers
        buffers = metadata_buffers.get(key)
        if buffers is None:
            reqs = self._max_num_metadata_reqs
            tokens = self._max_num_write_tokens if write else self._max_num_batched_tokens
            buffers = _KPoolMetadataBuffers(
                slot_mapping=torch.empty(tokens, dtype=torch.int64, device=self.device),
                seq_lens=torch.empty(reqs, dtype=torch.int64, device=self.device),
                cum_query_lens=torch.empty(reqs, dtype=torch.int64, device=self.device),
                raw_seq_lens=torch.empty(reqs, dtype=torch.int32, device=self.device),
                positions=torch.empty(tokens, dtype=torch.int64, device=self.device),
                query_start_loc=torch.empty(reqs + 1, dtype=torch.int32, device=self.device),
                start_pos=torch.empty(reqs, dtype=torch.int32, device=self.device),
                pool_tail=torch.empty(reqs, dtype=torch.int64, device=self.device),
                start_offsets=torch.empty(reqs, dtype=torch.int32, device=self.device),
                pooled_slot_mapping=torch.empty(tokens + 1, dtype=torch.int64, device=self.device),
                uniform_score_tiles=torch.empty(reqs + 2, dtype=torch.int64, device=self.device)
                if self._prepare_score_hint and not write
                else None,
            )
            metadata_buffers[key] = buffers
        return buffers

    def _build_dcp_history(self, metadata: AscendIndexerKPoolMetadata, common: AscendCommonAttentionMetadata) -> None:
        pcp_context = common.pcp_context
        if pcp_context is None:
            _, num_prefills, _, _ = split_decodes_and_prefills(
                common,
                decode_threshold=self.decode_threshold,
                treat_short_extends_as_decodes=is_pd_decode_recompute_scheduler_enabled(self.vllm_config),
            )
            if not num_prefills:
                return
            global_table = global_counts = None
        else:
            if not has_requests_to_run_as_prefill(pcp_context.global_batch):
                return
            group_idx = common.pcp_cache_group_idx
            if group_idx is None or pcp_context.global_block_table_num_blocks is None:
                raise RuntimeError("PCP+DCP KPool prefill requires global cache-group block counts.")
            global_table = get_sfa_dcp_local_block_table(
                pcp_context.global_block_tables[group_idx], pcp_context.global_batch.num_reqs, self._dcp_local_cols
            )
            global_counts = pcp_context.global_block_table_num_blocks[group_idx]
        local_table = get_sfa_dcp_local_block_table(metadata.block_table, common.num_reqs, self._dcp_local_cols)
        metadata.kv_gather_block_ids, metadata.block_table = build_sfa_dcp_compact_kv_metadata(
            local_table,
            self._dcp_columns,
            self.dcp_size,
            self.kernel_block_size,
            self.vllm_config.parallel_config.cp_kv_cache_interleave_size,
            seq_lens=common.seq_lens,
            global_dcp_block_table=global_table,
            global_dcp_num_blocks=global_counts,
        )

    def _build_dcp_selection(self, metadata: AscendIndexerKPoolMetadata, graph_capture: bool) -> _DCPPoolSelection:
        # Capture the padded shape, not just the live rows. Replay and MTP
        # rebuild the contents even when the slot buffer address is unchanged.
        rows, cols = metadata.positions.numel(), metadata.block_table.shape[1]
        key = (metadata.slot_mapping.data_ptr(), rows, cols)
        selection = self._captured_dcp_selections.get(key)
        if selection is None:
            selection = _DCPPoolSelection(
                interleave=self.dcp_pool_interleave,
                query_ends=torch.arange(1, rows + 1, dtype=torch.int64, device=self.device),
                pool_lens=metadata.positions.new_empty(rows),
                pool_tail=metadata.positions.new_zeros(rows),
                block_table=metadata.block_table.new_empty((rows, cols)),
                visible_lengths=torch.empty(rows, dtype=torch.int32, device=self.device),
            )
            if graph_capture:
                self._captured_dcp_selections[key] = selection

        ends = metadata.cum_query_lens
        assert ends is not None
        if not ends.numel():
            selection.pool_lens.zero_()
            selection.visible_lengths.zero_()
            selection.block_table.zero_()
            return selection
        # Each MTP row has its own causal bound. One-based row ends map to
        # the first request whose cumulative end is at least that large.
        request_ids = torch.searchsorted(ends, selection.query_ends)
        local_pools = get_dcp_local_seq_lens(
            (metadata.positions + 1) // self.compress_ratio,
            self.dcp_size,
            dcp_rank=get_dcp_group().rank_in_group,
            cp_kv_cache_interleave_size=self.dcp_pool_interleave,
        )
        local_pools.masked_fill_(request_ids == ends.numel(), 0)
        selection.pool_lens.copy_(local_pools)
        selection.visible_lengths.copy_(local_pools)
        torch.index_select(metadata.block_table, 0, request_ids.clamp_max_(ends.numel() - 1), out=selection.block_table)
        # The nonempty adapter reads one pool even for an empty rank or padding.
        selection.block_table[:, 0].masked_fill_(local_pools == 0, 0)
        return selection

    def _get_state_table(self, common: CommonAttentionMetadata, graph_capture: bool, step: int) -> torch.Tensor:
        # Capture owns each table; eager shapes reuse one growing allocation.
        width = getattr(common, "max_query_len", common.num_input_tokens)
        cols = 1 + (width + self.compress_ratio - 1) // self.compress_ratio
        shape = (common.num_reqs, cols)
        key = (step, *shape)
        table = self._captured_state_tables.get(key)
        initialize = table is None
        if table is None:
            if graph_capture:
                table = torch.empty(shape, dtype=torch.int32, device=self.device)
                self._captured_state_tables[key] = table
            else:
                size = common.num_reqs * cols
                scratch = self._state_table_scratch.get(step)
                if scratch is None or scratch.numel() < size:
                    scratch = torch.empty(size, dtype=torch.int32, device=self.device)
                    self._state_table_scratch[step] = scratch
                table = scratch[:size].view(shape)
                initialize = self._state_table_shapes.get(step) != shape
                self._state_table_shapes[step] = shape
        if initialize:
            # This table depends only on shape, so initialize it once.
            host = torch.empty(shape, dtype=torch.int32, pin_memory=self.device.type != "cpu")
            rows = torch.arange(1, common.num_reqs + 1, dtype=torch.int32)
            host.copy_((rows + common.num_reqs)[:, None].expand(shape))
            host[:, 0].copy_(rows)
            table.copy_(host, non_blocking=True)
        return table

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs,
    ) -> AscendIndexerKPoolMetadata:
        graph_capture = kwargs.pop("_graph_capture", False)
        del common_prefix_len, fast_build
        metadata = self._build_metadata(common_attn_metadata, graph_capture)
        if self.dcp_size > 1:
            if not graph_capture:
                self._build_dcp_history(metadata, common_attn_metadata)
            if metadata.kv_gather_block_ids is None:
                metadata.dcp_selection = self._build_dcp_selection(metadata, graph_capture)
        metadata.indexer_row_shard = self._build_indexer_row_shard(common_attn_metadata, graph_capture)
        pcp_context = common_attn_metadata.pcp_context
        if pcp_context is not None:
            metadata.is_pcp_prefill = has_requests_to_run_as_prefill(pcp_context.global_batch)
            if self._prepare_score_hint and metadata.is_pcp_prefill and not graph_capture:
                metadata.pcp_queries_cover_pool = _pcp_queries_cover_pool(common_attn_metadata, self.compress_ratio)
        if pcp_context is not None and (self.is_pcp_decode_sharded or metadata.is_pcp_prefill):
            cache_group_idx = common_attn_metadata.pcp_cache_group_idx
            if cache_group_idx is None:
                raise RuntimeError("KPool PCP metadata requires the PCP cache-group index.")
            global_common = _get_kpool_pcp_global_metadata(
                common_attn_metadata, pcp_context, cache_group_idx, decode_sharded=self.is_pcp_decode_sharded
            )
            # PCP-local requests already describe separate contiguous chunks.
            # CANN compresses the original requests in causal order, while
            # selection retains the local chunk boundaries and block tables.
            # DCP writes only the owned slots supplied by the global batch.
            # The compressor still consumes every input token in causal order.
            metadata.write_metadata = self._build_metadata(
                global_common, graph_capture, write=True, step_key=common_attn_metadata.slot_mapping.data_ptr()
            )
            metadata.pcp_hidden_restore_indices = pcp_context.hidden_restore_idx[: global_common.num_input_tokens]
            if pcp_context.local_num_tokens is None:
                raise RuntimeError("KPool PCP requires the padded local token count.")
            metadata.pcp_local_token_count = pcp_context.local_num_tokens
        return metadata

    def _build_metadata(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        graph_capture: bool,
        *,
        write: bool = False,
        step_key: int | None = None,
    ) -> AscendIndexerKPoolMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_input_tokens = common_attn_metadata.num_input_tokens
        buffers = self._get_metadata_buffers(common_attn_metadata, write=write, step_key=step_key)
        num_cache_tokens = num_input_tokens
        if num_cache_tokens > buffers.positions.numel():
            raise RuntimeError("KPool metadata token count exceeds its persistent buffer capacity.")
        num_source_tokens = min(
            num_input_tokens, common_attn_metadata.positions.shape[0], common_attn_metadata.slot_mapping.shape[0]
        )
        if num_source_tokens < common_attn_metadata.num_actual_tokens:
            raise ValueError("KPool positions and slot mapping must cover every actual token.")
        from vllm_ascend.ops.triton.glm5_next_cann_keypool import build_keypool_metadata  # type: ignore[import-untyped]

        state_table = self._get_state_table(common_attn_metadata, graph_capture, buffers.slot_mapping.data_ptr())
        hint = buffers.uniform_score_tiles[: num_reqs + 2] if buffers.uniform_score_tiles is not None else None
        hint_args = score_hint_args(num_cache_tokens, num_reqs, hint) if hint is not None else ()
        (
            positions,
            slot_mapping,
            seq_lens,
            raw_seq_lens,
            query_start_loc,
            cum_query_lens,
            start_pos,
            pool_tail,
        ) = build_keypool_metadata(
            common_attn_metadata,
            buffers,
            num_cache_tokens,
            num_source_tokens,
            self.logical_block_size,
            self.compress_ratio,
            *hint_args,
        )
        block_table = common_attn_metadata.block_table_tensor[:num_reqs]
        if self.dcp_size > 1:
            block_table = block_table[:, : self._dcp_local_cols]
        max_visible_pools = None
        if self._prepare_score_hint and not graph_capture and not write and num_reqs:
            host_seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
            if host_seq_lens is not None and host_seq_lens.device.type == "cpu" and host_seq_lens.numel() >= num_reqs:
                max_visible_pools = max(0, int(host_seq_lens[:num_reqs].max())) // self.compress_ratio
        return AscendIndexerKPoolMetadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_lens=seq_lens,
            positions=positions,
            block_size=self.kernel_row_block_size,
            compress_ratio=self.compress_ratio,
            cum_query_lens=cum_query_lens,
            raw_seq_lens=raw_seq_lens,
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            query_start_loc=query_start_loc,
            start_pos=start_pos,
            pool_tail=pool_tail,
            pooled_slot_mapping=buffers.pooled_slot_mapping[
                1 : 1 + min(num_cache_tokens, num_cache_tokens // self.compress_ratio + num_reqs)
            ],
            keypool_state_table=state_table,
            keypool_start_offsets=buffers.start_offsets[:num_reqs],
            max_visible_pools=max_visible_pools,
            uniform_score_tiles=hint,
        )

    def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata) -> AscendIndexerKPoolMetadata:
        return self.build_for_graph_capture(common_attn_metadata)

    def build_for_graph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        attn_state: Any = None,
        **kwargs,
    ) -> AscendIndexerKPoolMetadata:
        del attn_state
        return self.build(0, common_attn_metadata, _graph_capture=True, **kwargs)

    def build_for_drafting(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        draft_index: int,
        **kwargs,
    ) -> AscendIndexerKPoolMetadata:
        del draft_index
        return self.build(0, common_attn_metadata, fast_build=True, **kwargs)


_SUPPORTED_KV_CACHE_LAYOUTS = (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC, KVCacheLayout.BLHNC)


class AscendIndexerKPoolBackend(AttentionBackend):
    """Cache-only backend for the compressed indexer keys."""

    @staticmethod
    def get_impl_cls():
        return None

    @staticmethod
    def get_name() -> str:
        return "ASCEND_INDEXER_KPOOL"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @staticmethod
    def get_builder_cls() -> type[AscendIndexerKPoolMetadataBuilder]:
        return AscendIndexerKPoolMetadataBuilder

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return _SUPPORTED_KV_CACHE_LAYOUTS

    @staticmethod
    def get_runtime_shapes_and_dtypes(
        spec: AscendMLAAttentionSpec | MLAAttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        """Describe compressed indexer keys (and optional per-state scales) in physical [B, N, H, C] order."""
        if layout not in _SUPPORTED_KV_CACHE_LAYOUTS:
            raise ValueError(f"Indexer KPool cache does not support KV cache layout {layout.name}.")
        if spec.num_kv_heads != 1:
            raise ValueError(f"Indexer KPool cache requires one KV head, got {spec.num_kv_heads}.")
        compression_ratio = get_kv_cache_compression_ratio(spec)
        token_block_size = spec.block_size if kernel_block_size is None else kernel_block_size
        if token_block_size <= 0 or token_block_size % compression_ratio or spec.block_size % token_block_size:
            raise ValueError(
                f"Invalid KPool kernel block size {token_block_size} for block_size={spec.block_size} "
                f"and compression_ratio={compression_ratio}."
            )
        states = int(spec.get_num_kernel_states(token_block_size))
        blocks = num_blocks * (spec.block_size // token_block_size)
        key_shape = (blocks, states, spec.num_kv_heads, spec.head_size)
        scale_dim = getattr(spec, "scale_dim", 0)
        if scale_dim:
            assert isinstance(spec, AscendMLAAttentionSpec)
            return (key_shape, (blocks, states, spec.num_kv_heads, scale_dim)), (spec.dtype, spec.scale_dtype)
        return (key_shape,), (spec.dtype,)

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_type: str = "",
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del cache_type, cache_dtype_str
        if num_kv_heads != 1:
            raise ValueError(f"Indexer KPool cache requires one KV head, got {num_kv_heads}.")
        return (num_blocks, block_size, num_kv_heads, head_size)


@dataclass
class AscendIndexerKPoolTailMetadata:
    """Addressing required to update the compressor tail cache."""

    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    block_size: int
    cann_inputs: Any = None
    write_block_table: torch.Tensor | None = None
    write_slot_mapping: torch.Tensor | None = None
    decode_query_bound: int = 0


class AscendIndexerKPoolTailMetadataBuilder(AttentionMetadataBuilder):
    """Build independent metadata for the GLM-Next compressor tail."""

    @classmethod
    def get_varlen_cudagraph_max_query_len(cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec) -> int | None:
        return max_decode_query_len(vllm_config)

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec,
    ) -> AttentionCGSupport:
        # Full-graph tail writes use the fixed-shape sentinel path. Do not let
        # the base class default NEVER downgrade FULL_DECODE_ONLY for the main
        # model merely because this cache-only builder is in the cache group.
        return AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AscendIndexerKPoolTailSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        if not isinstance(kv_cache_spec, AscendIndexerKPoolTailSpec):
            raise TypeError(
                "Ascend Indexer KPool tail backend requires "
                f"AscendIndexerKPoolTailSpec, got {type(kv_cache_spec).__name__}."
            )
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.block_size = kv_cache_spec.ring_capacity
        self.is_pcp_decode_sharded = vllm_config.parallel_config.pcp_shard_decode_requests
        # Persistent rings are separate from temporary CANN state pages.
        self._max_num_metadata_reqs = max(
            vllm_config.scheduler_config.max_num_seqs, vllm_config.scheduler_config.max_num_batched_tokens
        )
        self._tail_inputs: dict[int, dict[str, torch.Tensor]] = {}
        self._pool_size = kv_cache_spec.compress_ratio
        self._page_rows = kv_cache_spec.page_size_bytes // (2 * kv_cache_spec.head_size * 4)
        self._lookahead = self.block_size > self._pool_size

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
        draft_index: int | None = None,
        **kwargs,
    ) -> AscendIndexerKPoolTailMetadata:
        del common_prefix_len, fast_build
        num_reqs = common_attn_metadata.num_reqs
        num_input_tokens = common_attn_metadata.num_input_tokens
        key = common_attn_metadata.slot_mapping.data_ptr()
        block_table = common_attn_metadata.block_table_tensor[:num_reqs, :1]
        slot_mapping = common_attn_metadata.slot_mapping[:num_input_tokens]
        pcp_context = common_attn_metadata.pcp_context
        write_common = common_attn_metadata
        if pcp_context is not None and (
            self.is_pcp_decode_sharded or has_requests_to_run_as_prefill(pcp_context.global_batch)
        ):
            cache_group_idx = common_attn_metadata.pcp_cache_group_idx
            if cache_group_idx is None:
                raise RuntimeError("KPool tail PCP metadata requires the PCP cache-group index.")
            write_common = _get_kpool_pcp_global_metadata(
                common_attn_metadata, pcp_context, cache_group_idx, decode_sharded=self.is_pcp_decode_sharded
            )
        from vllm_ascend.ops.triton.glm5_next_cann_keypool import build_tail_inputs  # type: ignore[import-untyped]

        if key not in self._tail_inputs:
            n, width = self._max_num_metadata_reqs, self.block_size
            self._tail_inputs[key] = {
                "history": torch.empty(n, self._pool_size, dtype=torch.int64, device=self.device),
                **{
                    name: torch.empty(n, width, dtype=torch.int64, device=self.device)
                    for name in ("writes", "state", "retained")
                },
            }
        max_query_len = getattr(write_common, "max_query_len", self.block_size)
        spec = getattr(self.vllm_config, "speculative_config", None)
        # V2 builds metadata directly. Only later autoregressive steps are
        # fixed at one token, even when the initial pass captured one token.
        if draft_index is None:
            draft_index = getattr(common_attn_metadata, "draft_index", 0)
        single_token_draft = draft_index > 0 and max_query_len == 1
        if getattr(spec, "enable_adaptive_verification", False) and not single_token_draft:
            max_query_len = max(max_query_len, max_decode_query_len(self.vllm_config))
        retained_width = min(self.block_size, max_query_len) if self._lookahead else 0
        page_rows = self._page_rows
        if is_hisparse_enabled(self.vllm_config):
            (tail,) = self.vllm_config.compilation_config.static_forward_context[self.layer_names[0]].kv_cache
            # The logical ring lives inside a shared block-outermost slab.
            page_rows, remainder = divmod(tail.stride(0), tail.shape[-1])
            if remainder:
                raise ValueError("HiSparse KeyPool tail stride must cover complete FP32 rows.")
        cann_inputs = build_tail_inputs(
            write_common,
            self._pool_size,
            self.block_size,
            page_rows,
            max(1, retained_width) if self._lookahead else 0,
            self._tail_inputs[key],
            use_slot_mapping=False,
        )
        # FULL decode replay uses a descriptor with a bounded query width.
        # The kernel reserves R - 1 slots for history before the first query.
        safe_query_bound = self.block_size - self._pool_size + 1
        # A short prefill chunk can satisfy the query-width bound too. The
        # fused update writes the speculative rollback ring and is only
        # validated for decode batches, so mixed/prefill batches use CANN.
        # Use the per-request phase mask instead of attn_state: MRv2 tags
        # MTP verify batches as ChunkedPrefill when chunked prefill is on.
        if pcp_context is not None:
            has_prefill = has_requests_to_run_as_prefill(pcp_context.global_batch)
        else:
            is_prefilling = getattr(common_attn_metadata, "is_prefilling", None)
            has_prefill = bool(is_prefilling is not None and is_prefilling[:num_reqs].any())
        decode_query_bound = safe_query_bound if not has_prefill and max_query_len <= safe_query_bound else 0
        return AscendIndexerKPoolTailMetadata(
            block_table=block_table,
            slot_mapping=slot_mapping,
            block_size=self.block_size,
            cann_inputs=cann_inputs,
            decode_query_bound=decode_query_bound,
            write_block_table=write_common.block_table_tensor[: write_common.num_reqs, :1],
            write_slot_mapping=write_common.slot_mapping[: write_common.num_input_tokens],
        )

    def build_for_graph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        attn_state: Any = None,
        **kwargs,
    ) -> AscendIndexerKPoolTailMetadata:
        del attn_state
        return self.build(0, common_attn_metadata, **kwargs)

    def build_for_drafting(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        draft_index: int,
        **kwargs,
    ) -> AscendIndexerKPoolTailMetadata:
        return self.build(0, common_attn_metadata, fast_build=True, draft_index=draft_index, **kwargs)


class AscendIndexerKPoolTailBackend(AttentionBackend):
    """Cache-only backend for the GLM-Next compressor tail."""

    @staticmethod
    def get_impl_cls():
        return None

    @staticmethod
    def get_name() -> str:
        return "ASCEND_INDEXER_KPOOL_TAIL"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # Kernel selection uses the logical pool size. The builder addresses
        # the entire physical ring through spec.ring_capacity.
        return [MultipleOf(1)]

    @staticmethod
    def get_builder_cls() -> type[AscendIndexerKPoolTailMetadataBuilder]:
        return AscendIndexerKPoolTailMetadataBuilder

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return _SUPPORTED_KV_CACHE_LAYOUTS

    @staticmethod
    def get_runtime_shapes_and_dtypes(
        spec: AscendIndexerKPoolTailSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        """Describe the per-request FP32 [k | gate] tail ring over shared small pages."""
        del kernel_block_size
        if layout not in _SUPPORTED_KV_CACHE_LAYOUTS:
            raise ValueError(f"Indexer KPool tail cache does not support KV cache layout {layout.name}.")
        return ((num_blocks, spec.ring_capacity, 2 * spec.head_size),), (spec.dtype,)

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_type: str = "",
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        del cache_type, cache_dtype_str
        if num_kv_heads != 1:
            raise ValueError(f"Indexer KPool tail cache requires one KV head, got {num_kv_heads}.")
        return (num_blocks, block_size, 2 * head_size)


@dataclass
class _ProjectedPoolGather:
    finish: Callable[[], torch.Tensor]

    def __call__(self) -> torch.Tensor:
        return self.finish()


_PCP_PROJECTED_ROWS_PER_GATHER = 4096


def _gather_projected_pool_rows(rows: torch.Tensor, restore_indices: torch.Tensor, group: Any) -> _ProjectedPoolGather:
    count, width = rows.shape
    chunk = _PCP_PROJECTED_ROWS_PER_GATHER
    ranks = group.world_size
    gathered = rows.new_empty((ranks * count, width))
    handles = []
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        _, handle = all_gather_async(rows[start:stop], group, output=gathered[ranks * start : ranks * stop])
        if handle is not None:
            handles.append(handle)

    def finish() -> torch.Tensor:
        # Keep the send allocation alive until every asynchronous slice is consumed.
        _ = rows
        for handle in handles:
            handle.wait()
        # Each receive slice contains one chunk from every rank.
        rank = torch.div(restore_indices, count, rounding_mode="floor")
        local = restore_indices - rank * count
        within = local % chunk
        base = local - within
        indices = ranks * base + rank * (count - base).clamp(max=chunk) + within
        return torch.index_select(gathered, 0, indices)

    return _ProjectedPoolGather(finish)


def _pool_warmup_batches(config: VllmConfig, draft: bool) -> tuple[set[tuple[int, int, bool]], set[int]]:
    """Pair query rows with request counts for the runner's graphs and uncaptured batches."""
    scheduler = config.scheduler_config
    max_reqs = scheduler.max_num_seqs
    max_rows = scheduler.max_num_batched_tokens
    compilation = config.compilation_config
    mode = compilation.cudagraph_mode
    spec = config.speculative_config
    if config.model_config.enforce_eager or (draft and spec is not None and spec.enforce_eager):
        mode = CUDAGraphMode.NONE
    widths = config.get_decode_cudagraph_query_lens(config.uniform_decode_query_len)
    batches = {(1, 1, False)}
    if mode.decode_mode() == CUDAGraphMode.FULL:
        limit = decode_cudagraph_capture_max_tokens(compilation)
        sizes = compilation.decode_cudagraph_capture_request_sizes or []
        if mode.separate_routine() and spec is not None and spec.enable_adaptive_verification:
            for rows in config.get_varlen_decode_cudagraph_token_sizes(max(widths)):
                batches.add((rows, min(rows, max_reqs), True))
        elif mode.separate_routine():
            for count, width in decode_cudagraph_capture_shapes(sizes, widths, limit):
                batches.add((count * width, count, True))
        if draft:
            sizes = config.get_draft_decode_cudagraph_request_sizes()
            for count, _ in decode_cudagraph_capture_shapes(sizes, {1: max_reqs}, limit):
                batches.add((count, count, True))
    if mode.mixed_mode():
        full = mode.mixed_mode() == CUDAGraphMode.FULL
        for rows in compilation.prefill_cudagraph_capture_token_sizes or []:
            if rows <= max_reqs * config.model_config.max_model_len:
                batches.add((rows, min(rows, max_reqs), full))

    # Cached prompts and later autoregressive steps can use a single query.
    if draft or config.kv_transfer_config is not None:
        widths[1] = max_reqs
    for width, limit in widths.items():
        count = min(limit, max_rows // width)
        if mode.decode_mode() != CUDAGraphMode.FULL:
            # Outside FULL, attention sees the live request count even in a padded graph bucket.
            batches.update((n * width, n, False) for n in range(1, count + 1))
        elif count:
            batches.add((count * width, count, False))
    transfer = config.kv_transfer_config
    decode_only = transfer is not None and transfer.is_kv_consumer and not transfer.is_kv_producer
    if config.parallel_config.prefill_context_parallel_size == 1 and not decode_only:
        batches.add((min(max_rows, config.model_config.max_model_len), 1, False))
    return batches, set(widths)


class Glm5NextKPoolIndexerBackend(nn.Module):
    """Model-side implementation of the unified seven-argument indexer API.

    The cache-only backends above own the engine-facing attention contracts.
    Keep execution independent of the standard SFA indexer and its operators.
    """

    _tilelang_pool_ops = None
    _pcp_producer = False
    _head_weight_f32: torch.Tensor | None
    _keypool_op: KeyPoolOp | None = None
    use_hisparse = False

    def __init__(self, vllm_indexer: nn.Module, qk_rope_head_dim: int) -> None:
        super().__init__()
        if qk_rope_head_dim != 0:
            raise ValueError(
                f"GLM-Next KPool indexing supports NoPE queries only, got qk_rope_head_dim={qk_rope_head_dim}."
            )
        if get_current_hardware_profile().attention_backend_family is AttentionBackendFamily.COMPATIBILITY:
            raise NotImplementedError("KPool sparse attention requires Ascend A2, A3 or A5.")
        self.n_head: int = vllm_indexer.n_head
        self.head_dim: int = vllm_indexer.head_dim
        self.topk_tokens: int = vllm_indexer.topk_tokens
        self.q_lora_rank: int = vllm_indexer.q_lora_rank
        self.index_kpool: int = vllm_indexer.index_kpool
        self.wq_b = vllm_indexer.wq_b
        self.wk_weights_proj = vllm_indexer.wk_weights_proj
        # Linear post-processing runs before the attention backend's hook.
        # Keep the fused source in ND for slicing and FP32 head-weight casts:
        # ACLNN-only devices cannot cast NZ weights to FP32. The key slice is
        # consumed directly by CANN key_pool, rather than the linear method.
        self.wk_weights_proj.skip_weight_nz_conversion = True
        self.k_norm = vllm_indexer.k_norm
        self.softmax_scale = vllm_indexer.softmax_scale
        self.index_kpool_compress_ape = vllm_indexer.index_kpool_compress_ape
        self.index_kpool_compress_gate = vllm_indexer.index_kpool_compress_gate
        self.k_cache: Any = vllm_indexer.k_cache
        cache_dtype = getattr(self.k_cache, "dtype", torch.bfloat16)
        self.kpool_int8 = cache_dtype == torch.int8
        self.tail_cache: Any = vllm_indexer.tail_cache
        self.topk_indices_buffer: torch.Tensor | None = vllm_indexer.topk_indices_buffer
        self.use_hisparse = is_hisparse_enabled(vllm_indexer.vllm_config)
        # Reserve the shared exchange workspace at model-build time: backend
        # init runs before the memory profile on every runner, so the KV-cache
        # budget accounts for the worst sharded step even when profiling skips
        # attention (MRv2). All layers and the draft layers share one pair.
        parallel_config = vllm_indexer.vllm_config.parallel_config
        if self.topk_indices_buffer is not None and _row_shard_exchange_reservation_supported(
            parallel_config,
            vllm_indexer.vllm_config.compilation_config.cudagraph_mode,
        ):
            _ensure_row_shard_exchange_workspace(
                self.topk_indices_buffer,
                self.topk_output_width,
                parallel_config.tensor_parallel_size,
            )
        if _can_use_tilelang_pool(vllm_indexer.vllm_config, cache_dtype):
            self._tilelang_pool_ops = import_module("vllm_ascend.ops.tilelang.pool_key_indexer.pool_key_indexer")
            transfer = vllm_indexer.vllm_config.kv_transfer_config
            self._pcp_producer = (
                parallel_config.prefill_context_parallel_size > 1
                and transfer is not None
                and transfer.is_kv_producer
                and not transfer.is_kv_consumer
            )
        self._keypool_op = build_keypool_op(
            head_dim=self.head_dim,
            pool_size=self.index_kpool,
            cache_dtype=cache_dtype,
            offload_config=getattr(vllm_indexer.vllm_config, "offload_config", None),
            wk_weights_proj=self.wk_weights_proj,
            compress_gate=self.index_kpool_compress_gate,
            compress_ape=self.index_kpool_compress_ape,
            k_norm=self.k_norm,
            tail_cache=self.tail_cache,
            tilelang_ops=self._tilelang_pool_ops,
            num_heads=self.n_head,
        )
        if self._tilelang_pool_ops is not None:
            kernel = self._tilelang_pool_ops.pool_key_kernel(self.index_kpool_compress_ape.device)
            kernel.register_warmup(self._bound_pool_layout, vllm_indexer.vllm_config)
        self._init_cann_ops()
        self._head_weight_f32 = None

    @property
    def topk_output_width(self) -> int:
        return self.topk_tokens + self.index_kpool - 1

    def get_topk_lengths(self, positions: torch.Tensor) -> torch.Tensor:
        visible = (positions + 1).clamp_min(0)
        history = (visible // self.index_kpool * self.index_kpool).clamp(max=self.topk_tokens)
        return history + visible % self.index_kpool

    @property
    def enable_sparse_li_c8(self) -> bool:
        return self.k_cache.dtype == torch.float8_e4m3fn

    @property
    def num_cache_tensors(self) -> int:
        return 2 if self.enable_sparse_li_c8 or self.kpool_int8 else 1

    def _refresh_keypool_parameters(self) -> None:
        if self._keypool_op is not None:
            self._keypool_op.update_parameters(
                compress_gate=self.index_kpool_compress_gate,
                compress_ape=self.index_kpool_compress_ape,
            )

    def process_weights_after_loading(self) -> None:
        """Refill derived weights without moving their captured addresses."""
        head_weight = (
            self.wk_weights_proj.weight[self.head_dim :].detach().to(dtype=torch.float32, copy=True).contiguous()
        )
        # TODO: Use upstream refill_derived once all vLLM versions supported
        # by vllm-ascend main provide it.
        if self._head_weight_f32 is None:
            self._head_weight_f32 = head_weight
        else:
            self._head_weight_f32.copy_(head_weight)
        if self._keypool_op is not None:
            self._refresh_keypool_parameters()
            self._keypool_op.process_weights_after_loading()

    @staticmethod
    def _bound_caches(layer: Any, virtual_engine: int | None = None) -> tuple[torch.Tensor, ...]:
        cache = layer.kv_cache
        if isinstance(cache, list):
            if virtual_engine is None:
                virtual_engine = getattr(get_forward_context(), "virtual_engine", 0) or 0
            if virtual_engine >= len(cache):
                raise IndexError(f"Cache virtual engine {virtual_engine} is out of range.")
            cache = cache[virtual_engine]
        if isinstance(cache, torch.Tensor):
            cache = (cache,)
        if not isinstance(cache, (list, tuple)) or not cache or any(not isinstance(t, torch.Tensor) for t in cache):
            raise TypeError(f"GLM KPool cache {layer.prefix!r} is not bound to a tensor.")
        if len(cache) != (2 if cache[0].dtype in (torch.float8_e4m3fn, torch.int8) else 1):
            raise TypeError("GLM KPool cache requires a key tensor and, for FP8 or INT8, one scale tensor.")
        return tuple(cache)

    def _bound_pool_layout(self, config: VllmConfig):
        tiled = self._tilelang_pool_ops
        assert tiled is not None
        key, scale = self._bound_caches(self.k_cache, virtual_engine=0)
        scales = scale.view(*key.shape[:2])
        (tail,) = self._bound_caches(self.tail_cache, virtual_engine=0)
        update = isinstance(self._keypool_op, TileLangKeyPoolOp) and self._keypool_op.supports_layout(key, scales, tail)
        score = tiled.supports_pool_layout(key, scales, self.n_head, self.head_dim, self.index_kpool, self.topk_tokens)
        if not update and not score:
            return None
        draft = is_mtp_layer(config.model_config.hf_config, self.k_cache.prefix)
        batches, widths = _pool_warmup_batches(config, draft)
        columns = 0
        if score:
            group = KVCacheGroup.from_layers({self.k_cache.prefix: self.k_cache.get_kv_cache_config(config)})
            blocks = group.block_table_width(config, config.model_config.max_model_len)
            columns = blocks * group.block_size // (self.index_kpool * key.shape[1])
        else:
            batches.clear()
        projected_widths = set()
        parallel = config.parallel_config
        if update and parallel.prefill_context_parallel_size > 1 and parallel.pcp_shard_decode_requests:
            # Multi-request updates use a separate tail. A single request can
            # fold the retained rows into the store when top-k is shared.
            projected_widths.add(0)
            if tail.shape[1] > self.index_kpool:
                projected_widths.update(min(width, tail.shape[1]) for width in widths)
            else:
                projected_widths.add(self.index_kpool)
        return tiled.PoolWarmupLayout(
            key,
            scales,
            tail if update else None,
            self.index_kpool,
            self.topk_tokens,
            self.topk_indices_buffer,
            columns,
            batches,
            projected_widths,
            self._pcp_producer,
        )

    def prepare_pcp_hidden(
        self, k_hidden_states: torch.Tensor, indexer_metadata: AscendIndexerKPoolMetadata
    ) -> torch.Tensor | Callable[[], torch.Tensor]:
        """Launch KPool PCP inputs before the independent MLA/indexer queries."""
        restore_indices = indexer_metadata.pcp_hidden_restore_indices
        if restore_indices is None:
            return k_hidden_states
        num_tokens = k_hidden_states.shape[0]
        # SFA already selects the query rows; keep the same rows for keys.
        k_hidden = k_hidden_states[:num_tokens]
        projected = False
        # The global PCP phase must choose the same collective layout on every rank.
        if not indexer_metadata.is_pcp_prefill and isinstance(self._keypool_op, TileLangKeyPoolOp):
            key, scale = self._bound_caches(self.k_cache)
            (tail,) = self._bound_caches(self.tail_cache)
            inputs = get_forward_context().attn_metadata[self.tail_cache.prefix].cann_inputs
            scales = scale.view(*key.shape[:2])
            projected = (
                inputs is not None
                and self._keypool_op.supports_layout(key, scales, tail, hidden=k_hidden, page_rows=inputs.page_rows)
                and self._tilelang_pool_ops.projected_update_ready(
                    key, scales, tail, inputs.retained_indices is not None, inputs.write_indices
                )
            )
            if projected:
                k_hidden = self._keypool_op.project(k_hidden)
        padding = indexer_metadata.pcp_local_token_count - num_tokens
        if padding < 0:
            raise ValueError("KPool PCP keys exceed the rank-local padded token count.")
        if padding:
            k_hidden = F.pad(k_hidden, (0, 0, 0, padding))
        k_hidden = k_hidden.contiguous()
        group = get_pcp_group()
        if projected and k_hidden.shape[0] > _PCP_PROJECTED_ROWS_PER_GATHER:
            return _gather_projected_pool_rows(k_hidden, restore_indices, group)
        gathered_hidden, handle = all_gather_async(k_hidden, group)
        logger.info_once("KPool PCP hidden AllGather overlaps query projections.")

        def finish() -> torch.Tensor:
            # Retain the contiguous send until HCCL has finished reading it.
            _ = k_hidden
            if handle is not None:
                handle.wait()
            return torch.index_select(gathered_hidden, 0, restore_indices)

        return _ProjectedPoolGather(finish) if projected else finish

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k_hidden_states: torch.Tensor | Callable[[], torch.Tensor],
        indexer_metadata: Any,
        compute_topk: bool = True,
    ) -> torch.Tensor | None:
        if not isinstance(indexer_metadata, AscendIndexerKPoolMetadata):
            raise TypeError("GLM KPool backend requires AscendIndexerKPoolMetadata.")
        context = get_forward_context()
        if not isinstance(context.attn_metadata, dict):
            raise TypeError("GLM KPool backend requires per-layer metadata.")
        tail_metadata = context.attn_metadata[self.tail_cache.prefix]
        if not isinstance(tail_metadata, AscendIndexerKPoolTailMetadata):
            raise TypeError("GLM KPool backend requires tail-cache metadata.")

        # SFA owns token trimming, including padded PCP and graph query rows.
        if isinstance(k_hidden_states, torch.Tensor):
            k_hidden_states = self.prepare_pcp_hidden(k_hidden_states, indexer_metadata)
        num_tokens = hidden_states.shape[0]
        hidden = hidden_states[:num_tokens]
        if self._head_weight_f32 is None:
            self.process_weights_after_loading()
        assert self._head_weight_f32 is not None
        q_values = None
        weights = None
        if compute_topk and isinstance(q_c, tuple):
            raise TypeError("GLM KPool backend requires an unquantized q_c tensor.")
        # At exactly top-k CANN can already return the pools in score order.
        all_visible = (
            compute_topk
            and self._tilelang_pool_ops is not None
            and indexer_metadata.is_pcp_prefill
            and indexer_metadata.indexer_row_shard is None
            and indexer_metadata.positions.shape[0] == num_tokens
            and indexer_metadata.max_visible_pools is not None
            and indexer_metadata.max_visible_pools * self.index_kpool < self.topk_tokens
            and _pcp_uses_live_metadata(context)
        )
        if compute_topk and not all_visible:
            assert isinstance(q_c, torch.Tensor)
            # Under TP row sharding only the rank's slice of the query
            # projections is scored; the cache writes below still consume the
            # full batch hidden states.
            row_shard = indexer_metadata.indexer_row_shard
            row_start, row_stop = 0, num_tokens
            if row_shard is not None:
                row_start, row_stop = row_shard.start, row_shard.stop
            q_values = self.wq_b(q_c[row_start:row_stop])[0].view(row_stop - row_start, self.n_head, self.head_dim)
            weights = F.linear(hidden[row_start:row_stop].float(), self._head_weight_f32).to(q_values.dtype)
            weights = weights * (self.softmax_scale * self.n_head**-0.5)

        indexer_cache, *scale_caches = self._bound_caches(self.k_cache)
        (tail_cache,) = self._bound_caches(self.tail_cache)
        indexer_scale_cache = scale_caches[0] if scale_caches else None
        k_hidden = k_hidden_states[:num_tokens] if isinstance(k_hidden_states, torch.Tensor) else k_hidden_states()
        return self._forward_cann(
            k_hidden,
            q_values,
            weights,
            indexer_cache,
            tail_cache,
            indexer_metadata,
            tail_metadata,
            compute_topk=compute_topk,
            indexer_scale_cache=indexer_scale_cache,
            keys_projected=isinstance(k_hidden_states, _ProjectedPoolGather),
            all_visible=all_visible,
        )

    def _init_cann_ops(self) -> None:
        try:
            import_module("cann_ops_transformer")
            adapters = import_module("vllm_ascend.ops.cann_keypool")
            fused = import_module("vllm_ascend.ops.triton.glm5_next_cann_keypool")
            self._pack_keypool_indices = fused.pack_keypool_indices
            self._pool_key_indexer = adapters.pool_key_indexer_nonempty
            self._cann_pool_key_indexer = torch.ops.cann_ops_transformer.pool_key_indexer
            if self._keypool_op is not None:
                self._keypool_op.bind_ops(
                    prepare_keypool_state=adapters.prepare_keypool_state,
                    key_pool=torch.ops.cann_ops_transformer.key_pool,
                    gather_retained_hidden=adapters.gather_retained_hidden,
                    write_keypool_caches=fused.write_keypool_caches,
                    fused_keypool_and_write_caches=fused.fused_keypool_and_write_caches,
                )
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "GLM-5.3-Flash KPool requires cann_ops_transformer with key_pool and pool_key_indexer, "
                "the matching CANN ops-transformer operator package and Triton cache/index adapters."
            ) from exc

    def _pool_key_indexer_quantized(self, query, cache, weights, tails, *, k_descale, **kwargs):
        if cache.dtype == torch.float8_e4m3fn:
            query, q_descale = torch_npu.npu_dynamic_quant(query, dst_type=torch.float8_e4m3fn)
            # Zero rows, including the sentinel, use a unit descale.
            q_descale.masked_fill_(q_descale == 0, 1.0)
            quant_mode = 0
        else:
            query, q_descale = symmetric_int8(query)
            quant_mode = 2
        return self._cann_pool_key_indexer(
            query, cache, weights, tails, q_descale=q_descale, k_descale=k_descale, quant_mode=quant_mode, **kwargs
        )

    def _select_dcp_pools(self, select, query, cache, weights, selection: _DCPPoolSelection, *select_args, **kwargs):
        """Score local completed pools, then merge pool IDs in global order."""
        rows = query.shape[0]
        pool_topk = self.topk_tokens // self.index_kpool
        indices, scores = select(
            *select_args,
            query,
            cache,
            weights,
            selection.pool_tail[:rows],
            actual_seq_q=selection.query_ends[:rows],
            actual_seq_k=selection.pool_lens[:rows],
            block_table=selection.block_table[:rows],
            topk=pool_topk,
            pool_size=1,
            return_value=True,
            **kwargs,
        )
        return distributed_topk(
            indices.unsqueeze(1),
            scores.unsqueeze(1),
            get_dcp_group(),
            pool_topk,
            selection.interleave,
            visible_lengths=selection.visible_lengths[:rows],
        ).squeeze(1)

    @staticmethod
    def _gather_dcp_history(cache, scale_cache, blocks):
        if blocks is None or not blocks.numel():
            return cache, scale_cache
        group = get_dcp_group()
        # Exchange FP8 keys as bytes. Scales use the identical page order.
        key_pages = as_byte_view(_index_select_kv_blocks(cache, blocks))
        gathered, _ = all_gather_async(key_pages, group, async_op=False)
        if scale_cache is not None:
            scale_cache, _ = all_gather_async(scale_cache.index_select(0, blocks), group, async_op=False)
        return gathered.view(cache.dtype), scale_cache

    def _forward_cann(
        self,
        hidden_states: torch.Tensor,
        q_values: torch.Tensor | None,
        weights: torch.Tensor | None,
        indexer_cache: torch.Tensor,
        tail_cache: torch.Tensor,
        indexer_metadata: AscendIndexerKPoolMetadata,
        tail_metadata: AscendIndexerKPoolTailMetadata,
        *,
        compute_topk: bool,
        indexer_scale_cache: torch.Tensor | None = None,
        keys_projected: bool = False,
        all_visible: bool = False,
    ) -> torch.Tensor | None:
        cache_metadata = indexer_metadata.write_metadata or indexer_metadata
        num_tokens = q_values.shape[0] if q_values is not None else indexer_metadata.positions.shape[0]
        output_width = self.topk_tokens + self.index_kpool - 1
        result_width = output_width
        if compute_topk and self.topk_indices_buffer is not None:
            if (
                self.topk_indices_buffer.ndim != 2
                or self.topk_indices_buffer.dtype != torch.int32
                or self.topk_indices_buffer.device != hidden_states.device
                or self.topk_indices_buffer.stride(1) != 1
                or (num_tokens > 1 and self.topk_indices_buffer.stride(0) < self.topk_indices_buffer.shape[1])
            ):
                raise ValueError("GLM KPool output buffer requires int32 contiguous columns on the query device.")
            if self.topk_indices_buffer.shape[0] < num_tokens or self.topk_indices_buffer.shape[1] < output_width:
                raise ValueError("GLM KPool output buffer must cover the token rows and top-k width.")
            if self.use_hisparse:
                result_width = self.topk_indices_buffer.shape[1]
        if self.index_kpool <= 0 or self.topk_tokens <= 0 or self.topk_tokens % self.index_kpool:
            raise ValueError("KPool top-k must be divisible by its positive pool size.")
        gather_blocks = indexer_metadata.kv_gather_block_ids
        if hidden_states.shape[0] == 0:
            if not compute_topk:
                return None
            # Peers still need this rank's key and scale pages when it has no local queries.
            self._gather_dcp_history(indexer_cache, indexer_scale_cache, gather_blocks)
            if self.topk_indices_buffer is not None:
                return self.topk_indices_buffer[:0, :result_width].unsqueeze(1)
            return torch.empty((0, 1, output_width), dtype=torch.int32, device=hidden_states.device)
        inputs = tail_metadata.cann_inputs
        if (
            cache_metadata.cum_query_lens is None
            or cache_metadata.query_start_loc is None
            or cache_metadata.start_pos is None
            or cache_metadata.pool_tail is None
            or cache_metadata.pooled_slot_mapping is None
            or inputs is None
        ):
            raise ValueError("GLM KPool metadata requires CANN request boundaries and pooled-key row indices.")
        fp8 = indexer_cache.dtype == torch.float8_e4m3fn
        int8 = indexer_cache.dtype == torch.int8
        if indexer_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn, torch.int8):
            raise TypeError("GLM KPool compressed cache must be bfloat16, float8_e4m3fn or int8.")
        if fp8 and (indexer_scale_cache is None or indexer_scale_cache.dtype != torch.float32):
            raise ValueError("GLM KPool FP8 cache requires FP32 per-pool scales.")
        if int8 and (indexer_scale_cache is None or indexer_scale_cache.dtype != torch.float16):
            raise ValueError("GLM KPool INT8 cache requires FP16 per-pool scales.")
        if not (fp8 or int8) and indexer_scale_cache is not None:
            raise ValueError("GLM KPool BF16 cache must not have quantization scales.")
        if tail_cache.dtype != torch.float32:
            raise TypeError("GLM KPool compressor tail must be float32.")
        if tail_cache.ndim != 3 or tail_cache.shape[1] < self.index_kpool or tail_cache.shape[2] != 2 * self.head_dim:
            raise ValueError("GLM KPool tail requires [blocks, capacity, 2 * head_dim] K/gate storage.")
        if tail_metadata.block_size != tail_cache.shape[1]:
            raise ValueError("GLM KPool tail metadata capacity must match the bound cache.")
        if (
            self.index_kpool_compress_ape.shape != (self.index_kpool, self.head_dim)
            or self.index_kpool_compress_ape.dtype != torch.float32
        ):
            raise ValueError("GLM KPool APE must be FP32 with shape [pool_size, head_dim].")

        if compute_topk and not all_visible and (q_values is None or weights is None):
            raise ValueError("GLM KPool top-k requires query and head weights.")

        tiled = None if indexer_metadata.is_pcp_prefill else self._tilelang_pool_ops
        scales = None
        if tiled is not None and fp8 and indexer_scale_cache is not None:
            scales = indexer_scale_cache.view(*indexer_cache.shape[:2])
        row_shard = indexer_metadata.indexer_row_shard
        scoring: AscendIndexerKPoolMetadata | AscendIndexerKPoolRowShard = (
            indexer_metadata if row_shard is None else row_shard
        )
        score_table = scoring.block_table
        if (
            compute_topk
            and self._tilelang_pool_ops is not None
            and fp8
            and not all_visible
            and gather_blocks is None
            and indexer_metadata.dcp_selection is None
        ):
            score_table = _pool_score_block_table(score_table, indexer_metadata.block_size, indexer_cache.shape[1])
        max_visible_pools = None
        use_tilelang_indexer = False
        if (
            compute_topk
            and tiled is not None
            and scales is not None
            and tiled.supports_pool_key_indexer(q_values, indexer_cache, scales, self.index_kpool, self.topk_tokens)
        ):
            context = get_forward_context()
            runtime_mode = context.cudagraph_runtime_mode
            # Merged draft steps record with mode NONE and replay with live history lengths.
            full_graph = runtime_mode == CUDAGraphMode.FULL or (
                runtime_mode == CUDAGraphMode.NONE and getattr(context, "additional_kwargs", {}).get("capturing", False)
            )
            if runtime_mode == CUDAGraphMode.NONE and not full_graph:
                max_visible_pools = scoring.max_visible_pools
            use_tilelang_indexer = tiled.supports_pool_score_workspace(
                num_tokens,
                score_table.shape[1],
                indexer_cache.shape[1],
                max_visible_pools,
                full_graph=full_graph,
            )
        assert self._keypool_op is not None
        self._refresh_keypool_parameters()
        # The native and joint updates both publish state before selection runs.
        output_buffer = self.topk_indices_buffer
        if row_shard is not None and output_buffer is not None:
            output_buffer = output_buffer[row_shard.start :]
        score_positions = scoring.positions
        score_hint = indexer_metadata.uniform_score_tiles if row_shard is None else None
        if use_tilelang_indexer and score_positions.shape[0] > num_tokens:
            # NoPE trims replicated decode rows. Padding forces the uniform flag
            # to zero, but the request prefix was built for the padded group size.
            score_positions = score_positions[:num_tokens]
            if score_hint is not None:
                score_hint = score_hint[:1]
        selection_plan = None
        if use_tilelang_indexer and tiled is not None and num_tokens and score_table.shape[0]:
            selection_plan = tiled.prepare_pool_selection(
                indexer_cache,
                scales,
                self.index_kpool,
                self.topk_tokens,
                output_buffer,
                num_tokens,
                score_table.shape,
                max_visible_pools,
                score_hint,
                joint=keys_projected,
                pcp_producer=self._pcp_producer,
            )
            use_tilelang_indexer = selection_plan is not None
        update_args = (
            hidden_states,
            indexer_cache,
            tail_cache,
            indexer_scale_cache,
            indexer_metadata,
            cache_metadata,
            tail_metadata,
        )
        prepared = None
        if isinstance(self._keypool_op, TileLangKeyPoolOp):
            prepared = self._keypool_op.update_caches(
                *update_args,
                query=q_values if use_tilelang_indexer else None,
                weights=weights,
                keys_projected=keys_projected,
                pairwise_prob_sum=keys_projected and not use_tilelang_indexer,
            )
        else:
            self._keypool_op.update_caches(*update_args)
        # Sharing top-k still advances the compressed cache and raw tail.
        if not compute_topk:
            return None
        # PCP ranks without query rows must still supply their owned history.
        indexer_cache, indexer_scale_cache = self._gather_dcp_history(indexer_cache, indexer_scale_cache, gather_blocks)
        # Empty batches must update caches but skip CANN's unsafe no-work path.
        # FULL capture retains selection because replay may have live queries.
        if num_tokens == 0 or (
            indexer_metadata.num_actual_tokens == 0
            and not (use_tilelang_indexer and full_graph)
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
        ):
            if self.topk_indices_buffer is not None:
                output = self.topk_indices_buffer[:num_tokens]
                output.fill_(-1)
                return output[:, :result_width].unsqueeze(1)
            return torch.full((num_tokens, 1, output_width), -1, dtype=torch.int32, device=hidden_states.device)
        if all_visible:
            # The packer masks each row at its own position and appends the unpooled tail.
            indices = torch.arange(self.topk_tokens, device=hidden_states.device, dtype=torch.int32)
            output = self.topk_indices_buffer
            if output is None:
                output = indices.new_empty((num_tokens, output_width))
            output = self._pack_keypool_indices(
                indices.expand(num_tokens, -1), scoring, self.topk_tokens, self.index_kpool, output
            )
        elif use_tilelang_indexer and tiled is not None:
            output = tiled.pool_key_indexer_from_supported_layout(
                q_values,
                indexer_cache,
                weights,
                scales,
                score_table,
                scoring.cum_query_lens,
                score_positions,
                self.index_kpool,
                self.topk_tokens,
                output_buffer,
                prepared=prepared,
                max_visible_pools=max_visible_pools,
                uniform_score_tiles=score_hint,
                plan=selection_plan,
            )
        else:
            assert q_values is not None and weights is not None
            dcp_selection = indexer_metadata.dcp_selection
            select_args: tuple[Callable, ...] = ()
            if (
                dcp_selection is None
                and gather_blocks is None
                and fp8
                and self._tilelang_pool_ops is not None
                and indexer_metadata.is_pcp_prefill
                and indexer_metadata.pcp_queries_cover_pool
                and row_shard is None
                and num_tokens == indexer_metadata.num_actual_tokens
                and _pcp_uses_live_metadata(get_forward_context())
            ):
                assert indexer_scale_cache is not None
                query = q_values
                select = self._pool_key_indexer_quantized
                extra = dict(k_descale=indexer_scale_cache[..., 0])
                score_table = score_table.contiguous()
            elif fp8 or (int8 and dcp_selection is not None):
                assert indexer_scale_cache is not None
                query = q_values
                select = self._pool_key_indexer
                select_args = (self._pool_key_indexer_quantized,)
                extra = dict(k_descale=indexer_scale_cache[..., 0])
            elif int8:
                assert indexer_scale_cache is not None
                query, q_descale = symmetric_int8(q_values)
                select = self._cann_pool_key_indexer
                extra = dict(q_descale=q_descale, k_descale=indexer_scale_cache[..., 0], quant_mode=2)
            else:
                query = q_values.to(indexer_cache.dtype)
                select = self._pool_key_indexer
                select_args = (self._cann_pool_key_indexer,)
                extra = {}
            weights = weights.to(torch.float16 if int8 else torch.bfloat16)
            if dcp_selection is not None:
                indices = self._select_dcp_pools(
                    select, query, indexer_cache, weights, dcp_selection, *select_args, **extra
                )
                return self._pack_keypool_indices(
                    indices, indexer_metadata, self.topk_tokens, self.index_kpool, output_buffer, pooled_indices=True
                )
            indices, _ = select(
                *select_args,
                query,
                indexer_cache,
                weights,
                scoring.pool_tail,
                actual_seq_q=scoring.cum_query_lens,
                actual_seq_k=scoring.seq_lens,
                block_table=score_table,
                layout_q="TND",
                layout_k="PA_BBND",
                topk=self.topk_tokens,
                pool_size=self.index_kpool,
                mask_mode=3,
                **extra,
            )
            output = self._pack_keypool_indices(indices, scoring, self.topk_tokens, self.index_kpool, output_buffer)
        if row_shard is not None and self.topk_indices_buffer is not None:
            _exchange_row_shard_topk(self.topk_indices_buffer, row_shard, output_width)
            restored = self.topk_indices_buffer[: sum(row_shard.sizes), :result_width]
            if result_width > output_width:
                restored[:, output_width:].fill_(-1)
            return restored.unsqueeze(1)
        if result_width > output_width:
            # The packer already fills the backing's columns beyond the KPool
            # selection with -1. Expose those columns to the HiSparse resolver.
            assert self.topk_indices_buffer is not None
            return self.topk_indices_buffer[: output.shape[0]].unsqueeze(1)
        return output
