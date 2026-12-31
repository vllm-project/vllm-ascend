from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, fields, replace
from math import ceil
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Protocol, TypeVar, cast

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from vllm.compilation import backends
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed.parallel_state import get_dcp_group, get_pcp_group
from vllm.logger import logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.attention.mla_attention import (
    MLAAttention,
    MLACommonMetadataBuilder,
    plan_mla_context_chunks,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.offloader.base import NoopOffloader, get_offloader
from vllm.model_executor.utils import replace_parameter
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.attention.backend import (
    AttentionBackend,  # type: ignore
    AttentionCGSupport,
    MLAAttentionImpl,
)
from vllm.v1.attention.backends.utils import (
    PAD_SLOT_ID,  # type: ignore
    get_dcp_local_seq_lens,
)
from vllm.v1.attention.ops.pcp import _gather_prefill_cache_inputs  # type: ignore[import-not-found]
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode, MLAAttentionSpec, compute_layer_kv_cache_shape_bytes
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.common_cp import (
    get_pcp_num_replicated_tokens,
)
from vllm_ascend.attention.mla_draft_window import MLADraftWindow
from vllm_ascend.attention.utils import (
    ATTENTION_UPDATE_MAX_INPUTS,
    MLAPO_MAX_SUPPORTED_TOKENS,
    AscendCommonAttentionMetadata,
    KVCacheRuntimeShapes,
    PreprocessType,
    apply_prefill_as_decode_mask,
    ascend_chunked_prefill_workspace_size,
    enabling_mlapo,
    has_requests_to_run_as_prefill,
    is_dcp_enabled,
    is_pcp_enabled,
    mark_fused_preprocess_lora_unsupported,
    maybe_save_kv_layer_to_connector,
    merge_prefill_chunks,
    notify_kv_cache_written,
    split_decodes_and_prefills,
    supports_strided_mla_cache,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.compilation.updatable_graph import get_capture_resource, register_task
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, MLADecodeParams
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.device.paged_mla_cache_read import load_mla_cache_context_rows, load_mla_cache_rows_by_slots
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import (
    uses_sfa_dspark_kv_transfer,
)
from vllm_ascend.ops.rotary_embedding import gather_mla_rope, get_cos_and_sin_mla, get_mla_rotary_buffers
from vllm_ascend.ops.triton.flash_attention_output import flash_attention_gate, register_flash_attention_gate_warmup
from vllm_ascend.quantization.methods import (
    AscendW8A8DynamicLinearMethod,
    AscendW8A8LinearMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.utils import enable_fa_quant
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    HIF8_C8_KV_CACHE_DTYPE,
    enable_sfa,
    is_internal_npu_format,
    is_pd_decode_recompute_scheduler_enabled,
    maybe_trans_nz,
    speculator_uses_target_hidden_states,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import BatchReqState
    from vllm.v1.worker.utils import AttentionGroup

    from vllm_ascend.attention.flash_attention_v3_mla import A3MLAAdapter
    from vllm_ascend.attention.flashmla import FlashMLAImpl, QuantFlashMLAImpl

BUILD_METADATA_STEP_PREFILL = 0
BUILD_METADATA_STEP_DECODE = 1


# Exclusive batch * K limit of the fused op with perm_x1=(1, 0, 2).
TRANSPOSE_BMM_MAX_SUPPORTED_DIM = 65536

PROLOG_V3_SUPPORTED_INPUT_SIZES = (1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192)
PROLOG_V3_MAX_BLOCK_SIZE = 1024


def _quantize_flashmla_query(q_nope, q_rope, kv_descale):
    # The cache stores RoPE at unit scale. Compensate before computing one
    # dynamic scale per token/head across all latent and positional channels.
    q_rope = (q_rope.float() / kv_descale).to(q_nope.dtype)
    return torch_npu.npu_dynamic_quant(torch.cat((q_nope, q_rope), dim=-1), dst_type=torch.float8_e4m3fn)


def _quantize_flashmla_kv_rows(pages, num_tokens, scale):
    rows = pages.flatten(0, 1)[:num_tokens]
    return torch_npu.npu_quantize(rows.flatten(1).float(), scale, None, torch.float8_e4m3fn, -1, False).view_as(rows)


def is_k3_dspark_draft(config: VllmConfig) -> bool:
    # V2 can load the draft under the target config, so use the live loader tag.
    spec = config.speculative_config
    draft = getattr(spec, "draft_model_config", None)
    return (
        (config.model_config.runner_type == "draft" or backends.model_tag in ("eagle_head", "dspark_head"))
        and getattr(spec, "method", None) == "dspark"
        and getattr(getattr(draft, "hf_config", None), "model_type", None) == "k3_dspark"
    )


@dataclass(frozen=True)
class MLADecodeKernels:
    """Only static operator inputs. The model can still adjust the scale during construction."""

    ops: tuple[Callable, Callable]
    window: int | None = None
    quantized: bool = False


def _mla_decode_params(impl) -> MLADecodeParams | None:
    kernels = getattr(impl, "decode_kernels", None)
    if not isinstance(kernels, MLADecodeKernels):
        return None
    # DFlash passes the window to the kernel. DSpark applies it to history only.
    return MLADecodeParams(
        impl.num_heads, impl.scale, kernels.window, impl.sliding_window, impl.use_quant_flashmla, impl.use_mla_rope
    )


@dataclass
class MLADecodeLayer:
    """Layer attributes available before KV allocation and attention grouping."""

    vllm_config: VllmConfig
    num_heads: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    sliding_window: int | None
    fa_quant_layer: bool
    dtype: torch.dtype
    use_pcp: bool
    supports_split_query_dcp: bool = False

    # Upstream dense MLAAttention always uses one latent KV head.
    num_kv_heads = 1

    @property
    def use_dcp(self) -> bool:
        return is_dcp_enabled(self.vllm_config)


FLASHMLA_QK_DIM = 576
FLASHMLA_V_DIM = 512
FLASHMLA_BLOCK_SIZE = 128
FLASHMLA_NUM_KV_HEADS = 1
FLASHMLA_NON_CAUSAL_MASK_MODE = 0
FLASHMLA_CAUSAL_MASK_MODE = 3
FLASHMLA_BAND_MASK_MODE = 4
FLASHMLA_MAX_BATCH_SIZE = 65535


def mla_history_num_heads(local_heads: int, dcp_size: int, pcp_size: int) -> int:
    # Match DCPImplMixin._dcp_all_gather_fragments: PCP ranks replicate Q.
    return local_heads * max(1, dcp_size // pcp_size)


def target_attn_groups_without_draft_flashmla(
    attn_groups: list[list["AttentionGroup"]], draft_layer_names: set[str]
) -> list[list["AttentionGroup"]]:
    """Keep cache-group indices while leaving draft metadata to its own runner.

    Only dedicated A3 MLA draft groups are removed. Other backends and
    mixed target/draft groups retain their existing metadata preparation.
    """
    target_groups = attn_groups
    for index, groups in enumerate(attn_groups):
        kept = [
            group
            for group in groups
            if not (
                group.layer_names
                and all(name in draft_layer_names for name in group.layer_names)
                and group.metadata_builders
                and getattr(group.get_metadata_builder(0), "use_a3_mla_sink", False)
            )
        ]
        if len(kept) != len(groups):
            if target_groups is attn_groups:
                target_groups = attn_groups.copy()
            target_groups[index] = kept
    return target_groups


def prepare_flashmla_batch_req_state(
    batch_state: "BatchReqState", uniform_token_count: int | None
) -> tuple["BatchReqState", int | None]:
    """Order real decode before prefill for input preparation and graph dispatch.

    Reorder the release request-state fields together so positions, KV slots
    and sampling indices inherit the same order. Cached one-token prompt tails
    use the PCP decode classification, while fresh one-token prompts remain
    prefills.
    """
    effective_is_prefilling = apply_prefill_as_decode_mask(
        batch_state.is_prefilling_np, getattr(batch_state, "prefill_runs_as_decode_np", None)
    )
    order = np.argsort(effective_is_prefilling, kind="stable")
    reordered_fields: dict[str, Any] = dict(
        req_ids=[batch_state.req_ids[index] for index in order],
        num_scheduled_tokens=batch_state.num_scheduled_tokens[order],
        idx_mapping_np=batch_state.idx_mapping_np[order],
        prefill_len_np=batch_state.prefill_len_np[order],
        num_computed_prefill_tokens_np=batch_state.num_computed_prefill_tokens_np[order],
        is_prefilling_np=batch_state.is_prefilling_np[order],
    )
    # Main carries additional per-request arrays; release lanes may omit them.
    for field in ("num_draft_tokens_np", "prefill_runs_as_decode_np", "max_seq_len_np"):
        if field in batch_state._fields:
            values = getattr(batch_state, field)
            reordered_fields[field] = values[order] if values is not None else None
    batch_state = batch_state._replace(**reordered_fields)
    if effective_is_prefilling.any():
        if "decode_graph_eligible" in batch_state._fields:
            batch_state = batch_state._replace(decode_graph_eligible=False)
        uniform_token_count = None
    elif "decode_graph_eligible" in batch_state._fields and not batch_state.decode_graph_eligible:
        # Retain upstream's restrictive graph gate after PD reclassification.
        uniform_token_count = None
    return batch_state, uniform_token_count


def split_flashmla_requests(common) -> tuple[int, int, int, int]:
    """Split real generation stages after the runner's stable phase ordering.

    Read only CPU scheduler metadata. Query length alone must never opt a
    fresh prompt into FlashMLA; PCP supplies an explicit override for cached
    one-token prompt tails.
    """
    flags = common.is_prefilling
    offsets = common.query_start_loc_cpu[: common.num_reqs + 1]
    if flags is None or flags.device.type != "cpu" or offsets.device.type != "cpu":
        raise RuntimeError("FlashMLA requires CPU is_prefilling and query boundaries from the runner")
    boundaries = offsets.clamp_max(common.num_actual_tokens).tolist()
    stages = flags[: common.num_reqs].tolist()
    if len(stages) < common.num_reqs:
        if any(boundaries[i + 1] != boundaries[i] for i in range(len(stages), common.num_reqs)):
            raise RuntimeError("FlashMLA is_prefilling does not cover the active request batch")
        stages.extend([False] * (common.num_reqs - len(stages)))
    # FIA may append a dummy request to own graph padding. Exclude trailing
    # empty rows so they cannot change our captured buffer capacity or route.
    request_count = common.num_reqs
    while request_count and boundaries[request_count] == boundaries[request_count - 1]:
        request_count -= 1
    first_prefill = request_count
    for index, is_prefill in enumerate(stages[:request_count]):
        if boundaries[index + 1] == boundaries[index]:
            continue
        if is_prefill:
            first_prefill = min(first_prefill, index)
        elif first_prefill != request_count:
            raise RuntimeError("FlashMLA requires real decode requests before prefill requests; check runner ordering")
    decode_tokens = boundaries[first_prefill]
    return first_prefill, request_count - first_prefill, decode_tokens, common.num_actual_tokens - decode_tokens


@dataclass
class FlashMLACurrent:
    """Replicated current chunk, independent of persistent KV and prefix pages."""

    adapter: Any
    query: torch.Tensor | None
    schedule: torch.Tensor | None
    cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    block_table: torch.Tensor
    slots: torch.Tensor
    attn_mask: torch.Tensor | None
    output_mask: torch.Tensor | None = None

    @classmethod
    def allocate_split(cls, adapter, tokens, rows, columns, device):
        adapter = adapter.for_capacity(columns, tokens)
        return cls(
            adapter=adapter,
            query=None,
            schedule=None,
            cache=adapter.allocate_cache(columns + rows, device=device),
            block_table=torch.zeros((rows, columns), dtype=torch.int32, device=device),
            slots=torch.full((tokens,), -1, dtype=torch.int64, device=device),
            attn_mask=None,
            output_mask=torch.empty(tokens, dtype=torch.bool, device=device),
        )


@dataclass
class FlashMLADraftWindow:
    cu: torch.Tensor
    used_q: torch.Tensor
    cache_lens: torch.Tensor
    block_table: torch.Tensor

    def refresh(self, flash: "FlashMLADecode", window_size: int) -> None:
        token_live = flash.token_live
        assert token_live is not None
        # Treat each query as a separate one-token sequence. The right-aligned
        # band then ends at the same last KV token for every draft query.
        reqs = torch.searchsorted(flash.cu[1:], self.cu[:-1], right=True).clamp_max(flash.used_q.numel() - 1)
        lengths = flash.cache_lens.index_select(0, reqs)
        first_pages = (lengths - window_size).clamp_min(0) // FLASHMLA_BLOCK_SIZE
        columns = first_pages[:, None] + torch.arange(self.block_table.shape[1], device=self.cu.device)
        columns = columns.clamp_max(flash.block_table.shape[1] - 1)
        self.used_q.copy_(token_live)
        self.cache_lens.copy_(lengths - first_pages * FLASHMLA_BLOCK_SIZE)
        self.cache_lens.masked_fill_(~token_live, 0)
        self.block_table.copy_(flash.block_table[reqs[:, None], columns])


@dataclass
class FlashMLADecode:
    adapter: "FlashMLAImpl | QuantFlashMLAImpl | A3MLAAdapter"
    query: torch.Tensor | None
    schedule: torch.Tensor | None
    cu: torch.Tensor
    used_q: torch.Tensor
    cache_lens: torch.Tensor
    block_table: torch.Tensor
    slots: torch.Tensor
    positions: torch.Tensor
    token_live: torch.Tensor | None
    live_boundaries: torch.Tensor | None
    attn_mask: torch.Tensor | None
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    current: FlashMLACurrent | None = None
    draft_window: FlashMLADraftWindow | None = None
    output_mask: torch.Tensor | None = None


class MLADeviceMetadataBuilder:
    """Shared A3/A5 decode schedule, device buffers and graph replay updates."""

    def __init__(
        self,
        impl,
        device: torch.device,
        max_num_reqs: int,
        attn_mask: torch.Tensor | None,
        adapter: "FlashMLAImpl | QuantFlashMLAImpl | A3MLAAdapter",
        *,
        max_query_len: int | None = None,
    ):
        self.dcp_size = getattr(impl, "dcp_size", 1)
        self.dcp_rank = getattr(impl, "dcp_rank", 0)
        # Materialize once: an integer rank would trigger a blocking H2D copy
        # inside get_dcp_local_seq_lens on every metadata refresh.
        self.dcp_rank_tensor = (
            torch.tensor(self.dcp_rank, dtype=torch.int32, device=device) if self.dcp_size > 1 else None
        )
        # Keep the DCP execution structure fixed across capture and replay.
        # Ordinary decode reads current KV from its owning rank's cache;
        # speculative causal queries need the replicated current chunk.
        self.use_spec_decode = impl.vllm_config.speculative_config is not None
        spec_config = impl.vllm_config.speculative_config
        is_dspark = spec_config is not None and getattr(spec_config, "method", None) == "dspark"
        sliding_window = getattr(impl, "sliding_window", None) if is_dspark else None
        if sliding_window is not None and self.dcp_size > 1:
            # Refuse rather than drop the window, which is what reading it only
            # at dcp_size == 1 used to do: the draft then attends over the whole
            # cache instead of the band it was trained on, which costs
            # acceptance without raising anything.
            #
            # FlashMLADraftWindow.refresh takes the band as a contiguous run of
            # block-table columns from (length - window) // block_size. Under
            # DCP the table and the lengths are the rank's own, and the sequence
            # is interleaved across ranks by cp_kv_cache_interleave_size, so a
            # band that is contiguous in global positions is not a contiguous
            # run of local columns. Masking it would need a different layout.
            raise NotImplementedError(
                "A windowed DSpark draft does not support decode context parallelism "
                f"(effective draft DCP is {self.dcp_size}): the sliding window cannot "
                "be masked across interleaved DCP shards. Run the draft with "
                "decode_context_parallel_size=1, or use an unwindowed draft."
            )
        self.window_size = sliding_window
        self.cp_interleave = impl.vllm_config.parallel_config.cp_kv_cache_interleave_size if self.dcp_size > 1 else 1
        self._query_position_limit: tuple[torch.Tensor, int] | None = None
        self.split_query = impl.use_a3_mla_sink
        self.current_adapter = adapter
        self.adapters = {True: adapter}
        self._split_window_queries = self.split_query and adapter.config.mask_mode == FLASHMLA_BAND_MASK_MODE
        if adapter.config.mask_mode == FLASHMLA_BAND_MASK_MODE:
            if self.dcp_size > 1:
                raise ValueError("FlashMLA BAND requires the full unsharded KV sequence")
        else:
            pcp_size = impl.pcp_group.world_size if self.dcp_size > 1 else 1
            history_config = replace(
                adapter.config,
                num_heads=mla_history_num_heads(impl.num_heads, self.dcp_size, pcp_size),
                mask_mode=FLASHMLA_NON_CAUSAL_MASK_MODE,
            )
            history_adapter = replace(adapter, config=history_config)
            self.adapters[False] = history_adapter
            if self.dcp_size > 1:
                self.adapters[True] = history_adapter
            if self.window_size is not None:
                self.adapters[False] = replace(
                    history_adapter,
                    config=replace(history_config, mask_mode=FLASHMLA_BAND_MASK_MODE, sliding_window=self.window_size),
                )
        self.device = device
        self.dtype = impl.dtype
        self.rope_dtype = getattr(getattr(impl.vllm_config, "model_config", None), "dtype", impl.dtype)
        self.use_rope = impl.use_mla_rope
        self.rope_metadata_source = getattr(impl, "rope_metadata_source", None)
        self.max_num_reqs = max_num_reqs
        self.quant_max_cache_len = impl.vllm_config.model_config.max_model_len if impl.use_quant_flashmla else None
        # Use the parent's stable decode/speculative capacity for every graph
        # shape and replay. Batch/padding storage capacity is not a query length.
        self.quant_max_query_len = max_query_len if self.quant_max_cache_len is not None else None
        if self.quant_max_cache_len is not None and (
            not isinstance(max_query_len, int) or isinstance(max_query_len, bool) or max_query_len < 1
        ):
            raise ValueError("QuantFlashMLA requires a positive per-request decode query capacity")
        self.buffers: dict[tuple, FlashMLADecode] = {}
        self.attn_mask = attn_mask

    @contextmanager
    def limit_query_positions(self, first_positions: torch.Tensor, max_model_len: int) -> Iterator[None]:
        """Limit this build to query positions strictly below the model length."""
        previous = self._query_position_limit
        self._query_position_limit = (first_positions, max_model_len)
        try:
            yield
        finally:
            self._query_position_limit = previous

    def _metadata_bounds(self, *, current: bool = False) -> dict[str, int]:
        max_cache_len = self.quant_max_cache_len
        if max_cache_len is None:
            return {}
        max_query_len = self.quant_max_query_len
        assert max_query_len is not None
        # With inferred maxima an entirely empty DCP shard produces a zero
        # tiling extent in QuantFlashMlaMetadata. These are capacity bounds;
        # cache_lens/used_q still carry the actual lengths, including zero.
        return {
            "max_seqlen_q": max_query_len,
            "max_seqlen_kv": max_query_len if current else max_cache_len,
        }

    def _allocate_schedule(self, adapter, tokens, columns, lengths, cu, used):
        if self.split_query:
            return adapter.for_capacity(columns, tokens), None
        schedule_meta = adapter.build_metadata(
            torch.empty_like(lengths, device="meta"),
            torch.empty_like(cu, device="meta"),
            torch.empty_like(used, device="meta"),
            **self._metadata_bounds(),
        )
        return adapter, torch.empty_like(schedule_meta, device=self.device)

    def _refresh_schedule(self, batch, lengths, cu, used):
        schedule = batch.adapter.build_metadata(lengths, cu, used, **self._metadata_bounds())
        if batch.schedule is None:
            # The first real A3 schedule provides the buffer retained by graph capture.
            batch.schedule = schedule
        else:
            batch.schedule.copy_(schedule)

    def _allocate(self, tokens: int, rows: int, columns: int, causal: bool) -> FlashMLADecode:
        ints = {"dtype": torch.int32, "device": self.device}
        cu = torch.zeros(rows + 1, **ints)
        used = torch.zeros(rows, **ints)
        lengths = torch.zeros(rows, **ints)
        if causal not in self.adapters:
            raise ValueError("FlashMLA sliding-window drafts require causal attention")
        draft_window = None
        if not causal and self.window_size is not None:
            # Include one partial page at the beginning of the window.
            pages = (self.window_size + 2 * FLASHMLA_BLOCK_SIZE - 2) // FLASHMLA_BLOCK_SIZE
            draft_window = FlashMLADraftWindow(
                cu=torch.arange(tokens + 1, **ints),
                used_q=torch.zeros(tokens, **ints),
                cache_lens=torch.zeros(tokens, **ints),
                block_table=torch.zeros((tokens, min(pages, columns)), **ints),
            )
        schedule_inputs = (lengths, cu, used)
        if draft_window is not None:
            schedule_inputs = (draft_window.cache_lens, draft_window.cu, draft_window.used_q)
        adapter, schedule = self._allocate_schedule(self.adapters[causal], tokens, columns, *schedule_inputs)
        rope_shape = (tokens, 1, 1, FLASHMLA_QK_DIM - FLASHMLA_V_DIM)
        split_current = self.dcp_size > 1 and causal and self.use_spec_decode
        use_boundaries = not (self.split_query and split_current)
        flash = FlashMLADecode(
            adapter=adapter,
            query=torch.empty((tokens, adapter.config.num_heads, FLASHMLA_QK_DIM), dtype=self.dtype, device=self.device)
            if not self.split_query
            else None,
            schedule=schedule,
            cu=cu,
            used_q=used,
            cache_lens=lengths,
            block_table=torch.zeros((rows, columns), **ints),
            slots=torch.full((tokens,), -1, dtype=torch.int64, device=self.device),
            positions=torch.zeros(tokens, dtype=torch.int64, device=self.device),
            token_live=torch.zeros(tokens, dtype=torch.bool, device=self.device) if use_boundaries else None,
            live_boundaries=torch.zeros(tokens + 1, **ints) if use_boundaries else None,
            attn_mask=self.attn_mask if adapter.config.mask_mode != FLASHMLA_NON_CAUSAL_MASK_MODE else None,
            cos=torch.empty(rope_shape, dtype=self.rope_dtype, device=self.device) if self.use_rope else None,
            sin=torch.empty(rope_shape, dtype=self.rope_dtype, device=self.device) if self.use_rope else None,
            draft_window=draft_window,
            output_mask=torch.empty(tokens, dtype=torch.bool, device=self.device) if self.split_query else None,
        )
        if self.dcp_size > 1 and causal and self.use_spec_decode:
            # As in split DCP attention, each rank retains every current row.
            # Only persistent history writes use the runner's rank-owned slots.
            block_columns = (tokens + FLASHMLA_BLOCK_SIZE - 1) // FLASHMLA_BLOCK_SIZE
            if flash.query is None:
                flash.current = FlashMLACurrent.allocate_split(
                    self.current_adapter, tokens, rows, block_columns, self.device
                )
                return flash
            current_schedule = self.current_adapter.build_metadata(
                torch.empty_like(used, device="meta"),
                torch.empty_like(cu, device="meta"),
                torch.empty_like(used, device="meta"),
                **self._metadata_bounds(current=True),
            )
            flash.current = FlashMLACurrent(
                adapter=self.current_adapter,
                query=torch.empty(
                    (tokens, self.current_adapter.config.num_heads, FLASHMLA_QK_DIM),
                    dtype=self.dtype,
                    device=self.device,
                ),
                schedule=torch.empty_like(current_schedule, device=self.device),
                cache=torch.empty(
                    (block_columns + rows, FLASHMLA_BLOCK_SIZE, 1, FLASHMLA_QK_DIM),
                    dtype=self.dtype,
                    device=self.device,
                ),
                block_table=torch.zeros((rows, block_columns), **ints),
                slots=torch.full_like(flash.slots, -1),
                attn_mask=self.attn_mask,
            )
        return flash

    def build(
        self, common, num_decodes: int, num_decode_tokens: int, has_prefill: bool, *, retain_for_graph: bool = False
    ) -> FlashMLADecode:
        max_query_len = self.quant_max_query_len
        if max_query_len is not None:
            # Use only decode rows: a mixed batch's global max_query_len may
            # belong to prefill. CPU boundaries also exclude graph padding.
            decode_cu = common.query_start_loc_cpu[: num_decodes + 1].clamp_max(num_decode_tokens)
            query_lengths = decode_cu[1:] - decode_cu[:-1]
            if query_lengths.numel() and (int(query_lengths.min()) < 0 or int(query_lengths.max()) > max_query_len):
                raise ValueError(
                    "QuantFlashMLA decode query length exceeds configured per-request capacity "
                    f"{max_query_len}: {query_lengths.tolist()}"
                )
        # Mixed batches run outside FULL graph. Do not retain every prefill
        # shape. Retain only explicitly captured decode capacities: retaining
        # every eager token count grows total query storage quadratically.
        # Replay (and eager with that capacity) reuses the captured addresses.
        tokens = num_decode_tokens if has_prefill else max(common.num_actual_tokens, common.num_input_tokens)
        rows = num_decodes + 1 if has_prefill else max(num_decodes, min(tokens, self.max_num_reqs)) + 1
        padding_tokens = tokens - num_decode_tokens
        padding_rows = ceil(padding_tokens / max_query_len) if max_query_len is not None else 0
        if max_query_len is not None and num_decodes + padding_rows > FLASHMLA_MAX_BATCH_SIZE:
            raise ValueError("QuantFlashMLA decode and padding rows exceed the metadata batch limit")
        # The A3 ABI takes packed Q boundaries. Reserve a zero-KV segment after
        # each real request for its clipped suffix, keeping query token offsets stable.
        stride = 2 if self._split_window_queries else 1
        rows = (rows - 1) * stride + 1
        columns = common.block_table_tensor.shape[1]
        key = tokens, rows, columns, common.causal
        if has_prefill and retain_for_graph:
            raise ValueError("FlashMLA graph buffers require a decode-only batch")
        flash = None if has_prefill else self.buffers.get(key)
        if flash is None:
            if not has_prefill and max_query_len is not None:
                if retain_for_graph:
                    # Replay can have fewer live tokens than capture, even an empty rank.
                    rows += max(0, ceil(tokens / max_query_len) - 1)
                rows = min(FLASHMLA_MAX_BATCH_SIZE, max(rows, num_decodes + padding_rows))
            flash = self._allocate(tokens, rows, columns, common.causal)

        def refresh():
            flash.cu.fill_(tokens)
            real_rows = slice(0, num_decodes * stride, stride)
            query_starts = flash.cu[::stride][: num_decodes + 1]
            query_starts.copy_(common.query_start_loc[: num_decodes + 1].clamp_max(num_decode_tokens))
            if padding_rows > 1:
                # QuantFlashMLA can inspect padded spans even when their used Q is zero.
                width = ceil(padding_tokens / padding_rows)
                torch.arange(
                    num_decode_tokens + width,
                    tokens,
                    width,
                    out=flash.cu[num_decodes + 1 : num_decodes + padding_rows],
                )
            flash.used_q.zero_()
            used_q = query_starts[1:] - query_starts[:-1]
            if flash.adapter.config.mask_mode == FLASHMLA_BAND_MASK_MODE and self._query_position_limit is not None:
                first_positions, limit = self._query_position_limit
                available = (limit - first_positions[:num_decodes]).clamp_min_(0)
                used_q = torch.minimum(used_q, available)
            flash.used_q[real_rows].copy_(used_q)
            flash.used_q[real_rows].masked_fill_(common.seq_lens[:num_decodes] <= 0, 0)
            if self._split_window_queries:
                flash.cu[1 : num_decodes * stride : stride].copy_(query_starts[:-1] + flash.used_q[real_rows])
            flash.cache_lens.zero_()
            lengths = common.seq_lens[:num_decodes]
            if flash.current is not None:
                # Remove the query globally before interleave-aware sharding.
                # Ordinary decode and noncausal draft see the entire local sequence.
                lengths = (lengths - flash.used_q[:num_decodes]).clamp_min(0)
            if self.dcp_size > 1:
                lengths = get_dcp_local_seq_lens(
                    lengths,
                    dcp_size=self.dcp_size,
                    dcp_rank=self.dcp_rank_tensor,
                    cp_kv_cache_interleave_size=self.cp_interleave,
                )
            flash.cache_lens[real_rows].copy_(lengths)
            flash.cache_lens.masked_fill_(flash.used_q == 0, 0)
            flash.block_table.zero_()
            flash.block_table[real_rows].copy_(common.block_table_tensor[:num_decodes])
            flash.slots.fill_(-1)
            slots = common.slot_mapping[:num_decode_tokens]
            flash.slots[: slots.numel()].copy_(slots)
            current = flash.current
            if current is not None and current.output_mask is not None:
                indices = torch.arange(tokens, device=self.device, dtype=torch.int32)
                requests = torch.searchsorted(flash.cu[1:], indices, right=True)
                # Empty local history and an empty replicated query are independent.
                torch.le(flash.cache_lens[requests], 0, out=flash.output_mask)
                padding = current.output_mask
                torch.eq(flash.used_q[requests], 0, out=padding)
            else:
                assert flash.live_boundaries is not None and flash.token_live is not None
                flash.live_boundaries.zero_()
                live = (flash.used_q > 0).to(torch.int32)
                flash.live_boundaries.scatter_add_(0, flash.cu[:-1].long(), live)
                flash.live_boundaries.scatter_add_(0, (flash.cu[:-1] + flash.used_q).long(), -live)
                flash.token_live.copy_(flash.live_boundaries.cumsum(0)[:tokens] > 0)
                padding = ~flash.token_live
            flash.slots.masked_fill_(padding, -1)
            flash.positions.zero_()
            positions = common.positions[:num_decode_tokens]
            flash.positions[: positions.numel()].copy_(positions)
            if self.use_rope:
                assert flash.cos is not None and flash.sin is not None
                if self.rope_metadata_source is None:
                    cos, sin = get_cos_and_sin_mla(flash.positions)
                else:
                    cos, sin = gather_mla_rope(self.rope_metadata_source.cos_sin_cache, flash.positions)
                flash.cos.copy_(cos)
                flash.sin.copy_(sin)
            if flash.draft_window is not None:
                assert self.window_size is not None
                flash.draft_window.refresh(flash, self.window_size)
            schedule_inputs = flash.draft_window or flash
            self._refresh_schedule(flash, schedule_inputs.cache_lens, schedule_inputs.cu, schedule_inputs.used_q)
            if flash.output_mask is not None and flash.current is None:
                adapter = cast("A3MLAAdapter", flash.adapter)
                flash.output_mask.copy_(adapter.build_output_mask(flash.cache_lens, flash.cu, tokens))
            if flash.current is not None:
                current = flash.current
                page_counts = (flash.used_q + FLASHMLA_BLOCK_SIZE - 1) // FLASHMLA_BLOCK_SIZE
                page_starts = page_counts.cumsum(0) - page_counts
                columns = torch.arange(current.block_table.shape[1], device=self.device)
                current.block_table.copy_(page_starts[:, None] + columns)
                current.block_table.masked_fill_(columns >= page_counts[:, None], 0)
                if current.output_mask is None:
                    indices = torch.arange(tokens, device=self.device)
                    requests = torch.searchsorted(flash.cu[1:], indices.to(torch.int32), right=True)
                current.slots.copy_(page_starts[requests] * FLASHMLA_BLOCK_SIZE + indices - flash.cu[requests])
                current.slots.masked_fill_(padding, -1)
                schedule = current.adapter.build_metadata(
                    flash.used_q, flash.cu, flash.used_q, **self._metadata_bounds(current=True)
                )
                if current.schedule is None:
                    current.schedule = schedule
                else:
                    current.schedule.copy_(schedule)

        # Refresh on the caller's stream before return; captured buffer caching
        # preserves the addresses used by graph replay.
        refresh()
        if retain_for_graph:
            self.buffers[key] = flash
        return flash


class AscendMLACommonBackend(AttentionBackend):
    """Shared KV layout and capabilities for all dense MLA backends."""

    accept_output_buffer: bool = True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return num_blocks, block_size, num_kv_heads, head_size

    @staticmethod
    def uses_contiguous_cache_components(spec: AscendMLAAttentionSpec) -> bool:
        return spec.contiguous_cache_components

    @staticmethod
    def get_runtime_shapes_and_dtypes(
        spec: AscendMLAAttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        """MLA kernels consume physical [B, N, H, C] views in storage dtype elements."""
        del layout
        if spec.mla_cache_layout is None:
            raise ValueError("MLA runtime views require an explicit mla_cache_layout.")
        if spec.kv_lora_rank is None or spec.qk_rope_head_dim is None:
            raise ValueError("MLA runtime views require component dimensions in the cache spec.")
        # Keep the legacy 640-byte budget per token for 8-bit NoPE and 16-bit RoPE.
        # QuantFlashMLA stores both in FP8, so the block stride skips the unused bytes.
        # TODO(#23913): Size QuantFlashMLA pages for the fused FP8 storage format
        # (576 bytes per token) once the cache manager supports that stride.
        width = spec.kv_lora_rank + spec.qk_rope_head_dim
        if width > spec.head_size:
            raise ValueError("MLA component widths exceed the cache head size.")
        block_size = spec.block_size if kernel_block_size is None else kernel_block_size
        if block_size <= 0 or spec.block_size % block_size:
            raise ValueError("MLA kernel block size must divide the manager block size.")
        # Dense MLA leaves num_head_slots unset, so spec.num_heads matches the
        # num_kv_heads used to size each page in AscendMLAAttentionSpec.
        blocks, heads, states, _ = compute_layer_kv_cache_shape_bytes(spec, num_blocks, kernel_block_size)
        prefix = (blocks, states, heads)
        if spec.mla_cache_layout == "token_interleaved":
            return ((*prefix, width),), (spec.dtype,)
        shapes = ((*prefix, spec.kv_lora_rank), (*prefix, spec.qk_rope_head_dim))
        return shapes, (spec.dtype, spec.dtype)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [128]


class AscendFIAMLABackend(AscendMLACommonBackend):
    """Default dense MLA backend, including the DCP and MLA-NoPE paths."""

    @staticmethod
    def get_name() -> str:
        return "ASCEND_MLA"

    @staticmethod
    def get_builder_cls():
        use_dcp = is_dcp_enabled()
        if use_dcp:
            from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPMetadataBuilder

            return AscendMlaDCPMetadataBuilder
        return FIAMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["MLAAttentionImpl"]:
        use_dcp = is_dcp_enabled()
        if use_dcp:
            from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl

            return AscendMlaDCPImpl
        return FIADecodeImpl


# Keep the platform import path and callers selecting the default backend stable.
AscendMLABackend = AscendFIAMLABackend


class AscendMLAAttention(MLAAttention):
    """Ascend ``MLAAttention`` layer.

    Upstream gates PCP+DCP on the layer ``supports_pcp_dcp`` ClassVar (default
    False) inside ``__init__``, so the Ascend opt-in must live on the class
    (mirroring upstream ``DeepseekV32Attention``) rather than being assigned
    onto the shared upstream ``MLAAttention``. PCP+DCP is implemented by the
    Ascend attention impls (AscendMlaDCPImpl / AscendSFADCPImpl) selected
    by the Ascend backends.
    """

    supports_pcp_dcp: ClassVar[bool] = True
    binds_materialized_kv_cache: ClassVar[bool] = True

    def bind_kv_cache(self, kv_cache: torch.Tensor | tuple[torch.Tensor, ...]) -> None:
        # A5 uses a fused tensor. A3 keeps the two views and packed SFA keeps its one-element tuple.
        if isinstance(kv_cache, tuple) and len(kv_cache) == 1 and getattr(self.impl, "use_flashmla", False):
            kv_cache = kv_cache[0]
        self.kv_cache = kv_cache

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        config = super().get_kv_cache_config(vllm_config)
        is_draft = config.is_draft or self.is_draft_layer
        spec = self._get_ascend_cache_layout(vllm_config, config.spec, is_draft)
        manager_config = config.manager_config
        if isinstance(spec, AscendMLAAttentionSpec):
            if isinstance(manager_config.params, SlidingWindowManager.Params) and manager_config.params.bounded_replay:
                raise NotImplementedError("Ascend MLA full-context caches do not support bounded replay.")
            spec = replace(
                spec,
                is_draft=is_draft,
                non_causal_multi_token_decode=self.non_causal_multi_token_decode,
                mla_decode_params=_mla_decode_params(self.impl),
            )
            speculative_config = getattr(vllm_config, "speculative_config", None)
            if (
                is_draft
                and config.manager_cls is SlidingWindowManager
                and getattr(speculative_config, "method", None) == "dflash"
            ):
                # DFlash precomputes every context row. Its attention kernel applies the window.
                manager_config = FullAttentionManager.config()
        return replace(config, spec=spec, manager_config=manager_config, is_draft=is_draft)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MLAAttentionSpec:
        """Publish the complete cache demand using the selected execution format."""
        return self.get_kv_cache_config(vllm_config).spec

    def _get_ascend_cache_layout(self, vllm_config: VllmConfig, spec: MLAAttentionSpec, is_draft: bool):
        if (hisparse_cache := getattr(self, "hisparse_cache", None)) is not None:
            assert isinstance(spec, MLAAttentionSpec)
            return self._get_hisparse_kv_cache_spec(spec, hisparse_cache)
        values = {field.name: getattr(spec, field.name) for field in fields(spec) if field.init}
        model_type = getattr(vllm_config.model_config.hf_text_config, "model_type", None)
        is_kimi = model_type == "kimi_linear"
        query_heads = spec.num_heads if is_kimi else self.num_heads
        # Only the A5 adapters read token-interleaved pages. Paired SFA sets its own layout.
        use_flashmla = getattr(self.impl, "use_flashmla", None)
        if use_flashmla is not None:
            values["mla_cache_layout"] = "token_interleaved" if use_flashmla else "component_major"
            # Kimi FIA and FA3 split each page. Other FIA layers use global NoPE/RoPE planes.
            values["contiguous_cache_components"] = not use_flashmla and not is_kimi
        head_size, dtype, cache_dtype_str, use_sfa_turboquant, use_sfa_c8, use_sfa_hif8 = self._get_kv_cache_format(
            spec
        )
        speculative_config = getattr(vllm_config, "speculative_config", None)
        draft_config = getattr(speculative_config, "draft_model_config", None)
        if (
            (is_draft or self.is_draft_layer)
            and getattr(speculative_config, "method", None) == "dspark"
            and getattr(getattr(draft_config, "hf_config", None), "model_type", None) == "k3_dspark"
            and not (use_sfa_turboquant or use_sfa_c8 or use_sfa_hif8 or getattr(self.impl, "fa_quant_layer", False))
            and self.impl.dtype in (torch.bfloat16, torch.float16)
        ):
            # The target may request FP8 while the draft is unquantized. Keep
            # the layer's floating format before the backend customizes pages.
            dtype, cache_dtype_str = self.impl.dtype, None
            values["kv_quant_mode"] = KVQuantMode.NONE
        if spec.cache_dtype_str == HIF8_C8_KV_CACHE_DTYPE and not use_sfa_hif8:
            values["kv_quant_mode"] = KVQuantMode.NONE

        # Preserve upstream metadata and apply all owner fields together.
        # Reuse the physical packing selected by the execution implementation.
        values.update(
            num_query_heads=query_heads,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            model_version=spec.model_version or getattr(self, "model_version", None),
            indexes_kv_by_block_stride=bool(
                getattr(spec, "indexes_kv_by_block_stride", False) or getattr(self, "indexes_kv_by_block_stride", False)
            ),
            cache_sparse_sfa_turboquant=use_sfa_turboquant,
            cache_sparse_sfa_c8=use_sfa_c8,
            cache_sparse_sfa_hif8=use_sfa_hif8,
            store_on_host=(
                # Only draft layers owned by the DSpark resident protocol stay
                # device-resident; an MTP head under another method has no
                # DSPARK_DRAFT_KV path and must ride the host pipeline (the
                # blanket is_draft exclusion broke non-dspark MTP PD).
                not ((is_draft or self.is_draft_layer) and uses_sfa_dspark_kv_transfer(vllm_config))
                and getattr(self.impl, "store_kv_cache_on_host", False)
            ),
            head_size=head_size,
            dtype=dtype,
            cache_dtype_str=cache_dtype_str,
        )
        return AscendMLAAttentionSpec(**values)

    def _get_hisparse_kv_cache_spec(self, spec: MLAAttentionSpec, hisparse_cache: Any) -> MLAAttentionSpec:
        """Publish Core's row-packed source spec and index-group leadership."""
        head_size = spec.head_size
        dtype = spec.dtype
        if getattr(self.impl, "enable_sparse_sfa_c8", False):
            from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

            head_size = getattr(self.impl, "sfa_qsfa_packed_kv_head_dim", C8_ROW_BYTES)
            dtype = self.impl.c8_cache_dtype
        return replace(
            spec,
            head_size=head_size,
            dtype=dtype,
            is_index_group_leader=hisparse_cache.runtime.is_group_leader,
        )

    def _get_kv_cache_format(self, spec: MLAAttentionSpec) -> tuple[int, torch.dtype, str | None, bool, bool, bool]:
        """Resolve cache dimensions, dtype and SFA flags from the execution format."""
        # Keep TurboQuant's existing precedence when both SFA switches are set.
        use_sfa_turboquant = getattr(self.impl, "enable_sparse_sfa_turboquant", False)
        use_sfa_c8 = not use_sfa_turboquant and getattr(self.impl, "enable_sparse_sfa_c8", False)
        use_packed_sfa = use_sfa_turboquant or use_sfa_c8
        use_fa_quant = getattr(self.impl, "fa_quant_layer", False)
        # HIF8 C8 is per-layer (ModelSlim QK_HIF8_PER_TENSOR recipe) and never
        # coexists with the packed C8/TurboQuant layouts or dense FA quant.
        use_sfa_hif8 = (
            not use_packed_sfa and not use_fa_quant and bool(getattr(self.impl, "enable_sparse_sfa_hif8", False))
        )
        head_size = spec.head_size
        dtype = spec.dtype
        cache_dtype_str = spec.cache_dtype_str
        if use_packed_sfa:
            head_size = self.impl.sfa_qsfa_packed_kv_head_dim
            cache_dtype_str = self.impl.kv_cache_dtype
            if use_sfa_turboquant:
                dtype = torch.int8
            else:
                dtype = self.impl.c8_cache_dtype
        elif use_fa_quant:
            # FA quantization is selected per layer. The backend class hook
            # must not reselect it from global configuration.
            head_size = self.impl.head_size + self.qk_rope_head_dim
            dtype = self.impl.dtype
            cache_dtype_str = None
        elif use_sfa_hif8:
            dtype = torch.uint8
        elif cache_dtype_str == HIF8_C8_KV_CACHE_DTYPE:
            # The global dtype does not select layers without a ModelSlim recipe.
            dtype = self.impl.vllm_config.model_config.dtype
            cache_dtype_str = "auto"

        return head_size, dtype, cache_dtype_str, use_sfa_turboquant, use_sfa_c8, use_sfa_hif8


def _mask_empty_context_lse(lse: torch.Tensor, query_ends: list[int], kv_ends: list[int]) -> None:
    """Mark queries without KV in this chunk as absent for npu_attention_update."""
    # FIA with concatenated Q/K can zero the output but leave its LSE unwritten.
    # Use the same +inf sentinel as split-RoPE FIA. Coalesce adjacent empty
    # requests using the host-side cumulative lengths, without reading the NPU.
    query_start = kv_start = 0
    for index, (query_end, kv_end) in enumerate(zip(query_ends, kv_ends)):
        if kv_end != kv_start:
            query_start = query_end
            kv_start = kv_end
        elif index + 1 == len(kv_ends) or kv_ends[index + 1] != kv_end:
            lse[query_start:query_end].fill_(float("inf"))


@dataclass
class ChunkedContextMetadata:
    """
    Metadata for chunked context handling in MLA attention.

    Manages sequence boundaries and workspace for chunked prefill processing.
    """

    cu_seq_lens: torch.Tensor
    starts: torch.Tensor
    seq_tot: list[int]
    max_seq_lens: list[int]
    workspace: torch.Tensor
    chunk_seq_lens: torch.Tensor
    chunk_seq_lens_npu: torch.Tensor
    chunk_actual_seq_lengths_kv_list: list[list[int]]


@dataclass
class AscendMLAPrefillMetadata:
    """Prefill Specific Metadata for Ascend"""

    attn_mask: torch.Tensor
    query_lens: torch.Tensor
    seq_lens: list[int]
    context_lens: torch.Tensor
    input_positions: torch.Tensor
    query_start_loc: torch.Tensor
    block_table: torch.Tensor
    max_query_len: int
    max_seq_lens: int
    chunked_context: ChunkedContextMetadata | None = None
    sin: torch.Tensor = None
    cos: torch.Tensor = None
    actual_seq_lengths_q: list[int] | None = None
    pcp_local_num_input_tokens: int | None = None


class MLAPrefillQuery(NamedTuple):
    """Q is packed unless the kernel accepts a separate RoPE operand."""

    tensor: torch.Tensor
    rope: torch.Tensor | None = None


class MLAPrefillImpl(Protocol):
    """Run current and history attention on expanded heads, before the common LSE merge."""

    def prepare_query(self, q_nope: torch.Tensor, q_pe: torch.Tensor, head_padding: int) -> MLAPrefillQuery: ...

    def run(
        self,
        query: MLAPrefillQuery,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        value: torch.Tensor,
        metadata: AscendMLAPrefillMetadata,
        scale: float,
        chunk: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class FIAPrefillImpl:
    """FIA accepts split RoPE except when the query heads need padding."""

    def prepare_query(self, q_nope: torch.Tensor, q_pe: torch.Tensor, head_padding: int) -> MLAPrefillQuery:
        # TND FIA uses BF16. Keep the converted RoPE dtype for the history gather.
        q_pe = q_pe.to(torch.bfloat16)
        query = q_nope.to(torch.bfloat16)
        if head_padding:
            return MLAPrefillQuery(torch.cat((query, q_pe), dim=-1))
        # MLA-NoPE cannot pass zero-width RoPE operands to FIA.
        return MLAPrefillQuery(query, q_pe if q_pe.shape[-1] else None)

    def run(
        self,
        query: MLAPrefillQuery,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        value: torch.Tensor,
        metadata: AscendMLAPrefillMetadata,
        scale: float,
        chunk: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ends = metadata.actual_seq_lengths_q
        assert ends is not None
        kwargs: dict[str, Any] = {}
        if chunk is None:
            kv_ends = ends
            kwargs.update(block_table=None, block_size=0)
        else:
            assert metadata.chunked_context is not None
            kv_ends = metadata.chunked_context.chunk_actual_seq_lengths_kv_list[chunk]
        # Both the current projection and the history KV-B projection can
        # produce FP16 even when the TND query was converted to BF16.
        if k_nope.dtype != torch.bfloat16:
            k_nope = k_nope.to(torch.bfloat16)
            value = value.to(torch.bfloat16)
        if k_pe.dtype != torch.bfloat16:
            k_pe = k_pe.to(torch.bfloat16)
        key = k_nope
        if query.rope is not None:
            kwargs.update(query_rope=query.rope, key_rope=k_pe.contiguous())
        elif k_pe.shape[-1]:
            key = torch.cat((k_nope, k_pe), dim=-1)
        out, lse = torch_npu.npu_fused_infer_attention_score(
            query.tensor,
            key.contiguous(),
            value.contiguous(),
            num_heads=query.tensor.shape[1],
            num_key_value_heads=query.tensor.shape[1],
            input_layout="TND",
            atten_mask=metadata.attn_mask if chunk is None else None,
            sparse_mode=3 if chunk is None else 0,
            scale=scale,
            antiquant_mode=0,
            antiquant_scale=None,
            softmax_lse_flag=True,
            actual_seq_lengths=ends,
            actual_seq_lengths_kv=kv_ends,
            **kwargs,
        )
        if lse.dim() == 2:
            lse = lse.transpose(0, 1).unsqueeze(-1)
        if chunk is not None and query.rope is None:
            _mask_empty_context_lse(lse, ends, kv_ends)
        return out, lse


@dataclass
class AscendMLADecodeMetadata:
    """Decode-specific metadata for Ascend MLA attention."""

    # Input positions for rotary embeddings since for MLA the rotary
    # position embeddings are applied inside the attention backend
    input_positions: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    max_seq_lens: int
    seq_lens_list: list[int]
    actual_seq_lengths_q: list[int] | None = None
    attn_mask: torch.Tensor | None = None
    sin: torch.Tensor = None
    cos: torch.Tensor = None
    # mla_nope_zero_rope_cache: all-zero rope operands for MLA-NoPE models.
    # Owned by the metadata builder, so it is None for every model that does
    # not need it.
    nope_zero_rope_cache: dict[tuple, torch.Tensor] | None = None
    draft_index: int = 0


@dataclass
class AscendMLAMetadata:
    """Metadata for MLACommon.
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    slot_mapping: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor
    block_tables: torch.Tensor

    # New for MLA (compared to FlashAttention)
    # For handling prefill decode split
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int

    # For logging.
    num_input_tokens: int = 0  # Number of tokens including padding.

    query_lens: list[int] | None = None
    # The dimension of the attention heads
    head_dim: int | None = None
    attn_mask: torch.Tensor = None
    # chunked prefill by default if no attn_states passed
    attn_state: AscendAttentionState = AscendAttentionState.ChunkedPrefill
    causal: bool = True

    decode: AscendMLADecodeMetadata | None = None
    prefill: AscendMLAPrefillMetadata | None = None
    reshape_cache_event: torch.npu.Event = None
    # RoPE of every rank-local input token, including padding, for the
    # sharded-decode PCP KV gather.
    pcp_cos: torch.Tensor | None = None
    pcp_sin: torch.Tensor | None = None
    # Resolved by the builder; execution must not infer layout from tensor sizes.
    pcp_partitioned: bool = False
    # No local prefill queries, but peers require this rank's KV shards.
    pcp_idle_prefill: bool = False
    # None means native processing. Zero means this rank still publishes local KV.
    pcp_prolog_decode_rows: int | None = None
    external_flashmla: FlashMLADecode | None = None

    def __post_init__(self):
        pass
        # supported_head_sizes = AscendMLABackend.get_supported_head_sizes()
        # if self.head_dim is not None and self.head_dim \
        #         not in supported_head_sizes:
        #     raise ValueError(
        #         f"Only {supported_head_sizes} are supported for head_dim,",
        #         f"received {self.head_dim}.")


class ModelMLARotary:
    """The model supplies cos/sin in the shared MLA buffers."""

    def update(self, attn_metadata: AscendMLAMetadata) -> None:
        # By default, reuse the coefficients written by an earlier layer.
        pass


M = TypeVar("M", bound=AscendMLAMetadata)


class AscendMLACommonMetadataBuilder(MLACommonMetadataBuilder[AscendMLAMetadata]):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    decode_metadata_cls: type[AscendMLADecodeMetadata] = AscendMLADecodeMetadata
    model_rotary: ModelMLARotary | None = None

    def __init__(
        self,
        kv_cache_spec: AscendMLAAttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        metadata_cls: type[AscendMLAMetadata] | None = None,
        supports_dcp_with_varlen: bool = False,
    ):
        super().__init__(
            kv_cache_spec,
            layer_names,
            vllm_config,
            device,
            metadata_cls if metadata_cls is not None else AscendMLAMetadata,
            supports_dcp_with_varlen,
        )
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.is_pcp_decode_sharded = vllm_config.parallel_config.pcp_shard_decode_requests
        self.use_dcp = is_dcp_enabled()

        scheduler_config = vllm_config.scheduler_config

        self.block_size = vllm_config.cache_config.block_size
        self.max_blocks = (vllm_config.model_config.max_model_len + self.block_size - 1) // self.block_size
        self.chunked_prefill_enabled = scheduler_config.enable_chunked_prefill

        self.speculative_config = vllm_config.speculative_config
        self.decode_threshold = 1
        if self.speculative_config:
            spec_token_num = self.speculative_config.num_speculative_tokens
            self.decode_threshold += spec_token_num
            assert self.decode_threshold <= 16, (
                f"decode_threshold exceeded \
                npu_fused_infer_attention_score TND layout's limit of 16, \
                got {self.decode_threshold}"
            )

        self.reorder_batch_threshold = self.decode_threshold
        self.rope_dim = self.model_config.hf_text_config.qk_rope_head_dim
        # mla_nope_zero_rope_cache: MLA-NoPE models (qk_rope_head_dim == 0) feed
        # FIA an all-zero rope operand shaped like the paged KV cache. Hold the
        # buffers here rather than at module scope: they are then allocated only
        # for the models that need them, shared by every MLA layer in this group,
        # and freed with the model instead of living for the whole process.
        self.nope_zero_rope_cache: dict[tuple, torch.Tensor] | None = {} if self.rope_dim == 0 else None
        static_forward_context = vllm_config.compilation_config.static_forward_context
        impl = static_forward_context[layer_names[0]].impl if layer_names else None
        # Check the final layer values before sharing one adapter, including
        # when a caller bypasses normal vLLM grouping or changes a scale late.
        if layer_names and (params := _mla_decode_params(impl)) is not None:
            for name in layer_names[1:]:
                if _mla_decode_params(static_forward_context[name].impl) != params:
                    raise ValueError(f"Cannot share MLA decode metadata between {layer_names[0]} and {name}")
        self.use_mla_rope = impl.use_mla_rope if impl is not None else True
        self.model_rotary = getattr(impl, "model_rotary", None)
        self.rope_metadata_source = getattr(impl, "rope_metadata_source", None)
        self.rope_buffer_capacity = scheduler_config.max_num_batched_tokens
        self.rope_buffers: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        self.chunk_seq_lens: torch.Tensor = None
        self.cu_seq_lens_cpu: torch.Tensor = None
        self.num_chunks: torch.Tensor = None
        self.max_context_chunk = 0
        self.num_decodes = 0
        self.num_prefills = 0
        self.num_decode_tokens = 0
        self.num_prefill_tokens = 0
        self.context_lens_cpu: torch.Tensor = None
        self.num_actual_tokens: int | None = None
        self.block_table: torch.Tensor = None
        self.slot_mapping: torch.Tensor = None
        self.graph_pad_size = 0
        self.query_lens: torch.Tensor = None
        self.seq_lens: torch.Tensor = None
        self.attn_mask_builder = AttentionMaskBuilder(self.device)
        self.flashmla_state: MLADeviceMetadataBuilder | None = None
        if layer_names:
            self.flashmla_state = self._make_decode_state(impl, device, scheduler_config.max_num_seqs)
            name = type(self.flashmla_state.current_adapter).__name__ if self.flashmla_state is not None else "FIA"
            logger.info("MLA decode backend for group starting at %s: %s", layer_names[0], name)

    use_a3_mla_sink = False

    def _make_decode_state(self, impl, device, max_num_seqs) -> MLADeviceMetadataBuilder | None:
        return None

    def _build_external_flashmla(self, common_prefix_len, common, *, retain_for_graph: bool = False):
        """Build shared prefill metadata and device-resident decode inputs."""
        state = self.flashmla_state
        assert state is not None
        self.num_decodes, self.num_prefills, self.num_decode_tokens, self.num_prefill_tokens = split_flashmla_requests(
            common
        )
        pcp_idle_prefill = self._is_pcp_idle_prefill(common)
        has_prefill = bool(self.num_prefills) or pcp_idle_prefill
        if retain_for_graph and has_prefill:
            raise ValueError("FlashMLA full graph capture requires a decode-only batch")
        self.set_num_actual_tokens(common)
        self.block_table = common.block_table_tensor[: common.num_reqs]
        self.slot_mapping = common.slot_mapping[: self.num_actual_tokens]
        prefill = None
        if has_prefill:
            # A graph for the target can pad requests even when FlashMLA is
            # only used by draft layers. FIA gathers history for real rows.
            num_real_reqs = self.num_decodes + self.num_prefills
            prefill_common = common.replace(
                num_reqs=num_real_reqs,
                query_start_loc=common.query_start_loc[: num_real_reqs + 1],
                query_start_loc_cpu=common.query_start_loc_cpu[: num_real_reqs + 1],
            )
            self.block_table = self.block_table[:num_real_reqs]
            # The history gather needs exact host prefill lengths.
            # Do not discard these mirrors as the reference's all-Flash path does.
            prefill_offsets = prefill_common.query_start_loc_cpu
            self.query_lens = prefill_offsets[1:] - prefill_offsets[:-1]
            self.seq_lens = common._seq_lens_cpu if common._seq_lens_cpu is not None else common.seq_lens_cpu
            if self.seq_lens is None:
                raise RuntimeError("MLA prefill requires the runner's CPU sequence lengths")
            self.seq_lens = self.seq_lens[:num_real_reqs]
            prefill = self.build_prefill_metadata(common_prefix_len, prefill_common)

        flash = None
        decode = None
        decode_tokens = self.num_decode_tokens
        if self.num_decodes:
            flash = state.build(
                common,
                self.num_decodes,
                decode_tokens,
                has_prefill,
                retain_for_graph=retain_for_graph,
            )
            decode_tokens = flash.slots.shape[0]
            decode = self.decode_metadata_cls(
                input_positions=flash.positions,
                block_table=flash.block_table,
                seq_lens=flash.cache_lens,
                max_seq_lens=common.max_seq_len,
                seq_lens_list=[],
                actual_seq_lengths_q=None,
                cos=flash.cos,
                sin=flash.sin,
            )
            # Mixed eager batches retain the original prefill slot slice.
            if not has_prefill:
                self.slot_mapping = flash.slots
        metadata = self.metadata_cls(
            num_actual_tokens=self.num_actual_tokens,
            num_input_tokens=common.num_input_tokens,
            num_decodes=self.num_decodes,
            num_decode_tokens=decode_tokens,
            num_prefills=self.num_prefills,
            slot_mapping=self.slot_mapping,
            query_start_loc=common.query_start_loc,
            seq_lens=common.seq_lens,
            seq_lens_cpu=common._seq_lens_cpu,
            block_tables=common.block_table_tensor,
            prefill=prefill,
            decode=decode,
            attn_state=common.attn_state,
            causal=common.causal,
            external_flashmla=flash,
            pcp_idle_prefill=pcp_idle_prefill,
        )
        return self._finish_mla_metadata(metadata, common)

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
        return ascend_chunked_prefill_workspace_size(vllm_config)

    @classmethod
    def get_cudagraph_support(
        cls: type["AscendMLACommonMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        # Explicit override in case the underlying builder specialized this getter.
        # @override omitted only because of mypy limitation due to type variable.
        return AttentionCGSupport.UNIFORM_BATCH

    def pad_actual_seq_len_q_mtp_enable_pad(
        self, num_reqs_pad_size, num_reqs, actual_seq_lengths_q, common_attn_metadata
    ):
        """
        Pads actual_seq_lengths_q evenly to not exceed 16 tokens per request
        in order to meet the requirement of npu_fused_infer_attention_score.

        In Torchair scenario, the lengths of the queries must be padded to the same length.
        And npu_fused_infer_attention_score constraint requires the last element must equal to batch_size(num_tokens).

        For example:
        batch_size=36, num_reqs_pad_size=2, num_reqs=16
        By default, each request should have inference 2 token, which means actual_seq_lengths_q should be
        [2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36].

        However, mtp torchair + PD scenario, the actual_seq_lengths_q may be
        [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16] before padding, since the first decode request only has 1 token.
        In order to meet the requirement of npu_fused_infer_attention_score, we need to pad actual_seq_lengths_q
        evenly to not exceed 16 tokens per request.
        after padding actual_seq_lengths_q should be similar to [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,36]
        """
        FIA_SEQ_LEN_LIMIT = 16
        need_padding = (
            num_reqs_pad_size != 0
            and len(common_attn_metadata.actual_seq_lengths_q) > num_reqs
            and common_attn_metadata.actual_seq_lengths_q[num_reqs] - actual_seq_lengths_q[-1] > FIA_SEQ_LEN_LIMIT
        )
        if need_padding:
            padding_seq_len_q = common_attn_metadata.actual_seq_lengths_q[num_reqs : num_reqs + num_reqs_pad_size]
            start_val = actual_seq_lengths_q[-1]
            end_val = padding_seq_len_q[-1]

            num_step = len(padding_seq_len_q)
            interpolated = np.round(np.linspace(start_val, end_val, num_step + 1)[1:]).astype(int).tolist()
            assert interpolated[-1] == end_val
            assert len(interpolated) == len(padding_seq_len_q)
            actual_seq_lengths_q = actual_seq_lengths_q + interpolated
        else:
            actual_seq_lengths_q = (
                actual_seq_lengths_q
                + common_attn_metadata.actual_seq_lengths_q[num_reqs : num_reqs + num_reqs_pad_size]
            )

        return actual_seq_lengths_q

    def pad_actual_seq_len_q_mtp_disable_pad(self, num_reqs_pad_size, num_reqs, actual_seq_lengths_q):
        """
        Only use for acl full graph mode.
        Pad the last element of the actual_seq_lengths_q equal to the TND(T) and
        the num of dimensions equal to the batch_size of main model.

        For example:
        batch_size = 8, num_reqs = 4, num_speculative_tokens = 1
        input actual_seq_lengths_q = [1, 2, 4, 5]  (the 3rd req was accept a token)
        After padding the actual_seq_lengths_q will be similar to [1, 2, 4, 5, 6, 6, 7, 8]
        """
        need_padding = num_reqs_pad_size > 0
        if need_padding:
            start_val = actual_seq_lengths_q[-1]
            end_val = num_reqs + num_reqs_pad_size
            num_step = num_reqs_pad_size
            interpolated = np.round(np.linspace(start_val, end_val, num_step + 1)[1:]).astype(int).tolist()
            assert interpolated[-1] == end_val
            assert len(interpolated) == num_reqs_pad_size
            actual_seq_lengths_q = actual_seq_lengths_q + interpolated
        return actual_seq_lengths_q

    def set_num_actual_tokens(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
    ):
        self.num_actual_tokens = common_attn_metadata.num_actual_tokens

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendMLAMetadata:
        if self.flashmla_state is not None:
            return self._build_external_flashmla(common_prefix_len, common_attn_metadata)
        pcp_partitioned = common_attn_metadata.pcp_partitioned
        num_reqs = common_attn_metadata.num_reqs
        query_start_loc = common_attn_metadata.query_start_loc
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu

        self.num_decodes, self.num_prefills, self.num_decode_tokens, self.num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.decode_threshold,
                treat_short_extends_as_decodes=(
                    # Only DCP needs the PD last-token recompute override.
                    is_pd_decode_recompute_scheduler_enabled(self.vllm_config) if self.use_dcp else not pcp_partitioned
                ),
            )
        )
        self.set_num_actual_tokens(common_attn_metadata)
        assert self.num_decodes + self.num_prefills == num_reqs
        assert self.num_decode_tokens + self.num_prefill_tokens == common_attn_metadata.num_actual_tokens

        # NOTE: MTP full graph is incompatible with context parallelism.
        self.slot_mapping = common_attn_metadata.slot_mapping[: self.num_actual_tokens]

        query_seq_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        self.query_lens = query_seq_lens_cpu[:num_reqs]
        # Prefer _seq_lens_cpu, which remains populated in async speculative
        # decode, over seq_lens_cpu, which is intentionally None in that mode.
        if common_attn_metadata._seq_lens_cpu is not None:
            self.seq_lens = common_attn_metadata._seq_lens_cpu[:num_reqs]
        elif common_attn_metadata.seq_lens_cpu is not None:
            self.seq_lens = common_attn_metadata.seq_lens_cpu[:num_reqs]
        else:
            self.seq_lens = common_attn_metadata.seq_lens[:num_reqs].to("cpu")

        self.graph_pad_size = common_attn_metadata.graph_pad_size
        block_table_size = self.get_block_table_size(common_attn_metadata, BUILD_METADATA_STEP_PREFILL)
        self.block_table = common_attn_metadata.block_table_tensor[:block_table_size]

        prefill_metadata = None
        pcp_idle_prefill = self._is_pcp_idle_prefill(common_attn_metadata)
        if self.num_prefills > 0 or pcp_idle_prefill:
            prefill_metadata = self.build_prefill_metadata(common_prefix_len, common_attn_metadata)

        decode_metadata = None
        if self.num_decodes > 0:
            decode_metadata = self.build_decode_metadata(common_prefix_len, common_attn_metadata)
        metadata = self.metadata_cls(  # type: ignore
            num_input_tokens=common_attn_metadata.num_input_tokens,
            num_actual_tokens=self.num_actual_tokens,
            query_lens=self.query_lens.tolist(),
            slot_mapping=self.slot_mapping,
            head_dim=self.model_config.get_head_size(),
            num_decodes=self.num_decodes,
            num_decode_tokens=self.num_decode_tokens,
            num_prefills=self.num_prefills,
            attn_mask=self.attn_mask_builder.get_splitfuse_attn_mask(),
            attn_state=common_attn_metadata.attn_state,
            causal=common_attn_metadata.causal,
            prefill=prefill_metadata,
            pcp_idle_prefill=pcp_idle_prefill,
            decode=decode_metadata,
            query_start_loc=query_start_loc,
            block_tables=self.block_table,
            seq_lens=self.seq_lens,
            seq_lens_cpu=self.seq_lens,
        )
        return self._finish_mla_metadata(metadata, common_attn_metadata)

    def _is_pcp_idle_prefill(self, common_attn_metadata: AscendCommonAttentionMetadata) -> bool:
        # A rank may own only replicated decodes while peers have prefill
        # queries. It still needs padded RoPE inputs and the global DCP plan.
        return (
            common_attn_metadata.pcp_partitioned
            and self.num_prefill_tokens == 0
            and self.use_dcp
            and common_attn_metadata.pcp_context is not None
            and has_requests_to_run_as_prefill(common_attn_metadata.pcp_context.global_batch)
        )

    def _finish_mla_metadata(
        self, metadata: AscendMLAMetadata, common_attn_metadata: AscendCommonAttentionMetadata
    ) -> AscendMLAMetadata:
        if common_attn_metadata.pcp_partitioned:
            self._finalize_pcp_metadata(metadata, common_attn_metadata.slot_mapping)
            if self.is_pcp_decode_sharded:
                assert common_attn_metadata.pcp_context is not None
                batch = common_attn_metadata.pcp_context.global_batch
                prefilling = apply_prefill_as_decode_mask(
                    batch.is_prefilling_np, getattr(batch, "prefill_runs_as_decode_np", None)
                )[: batch.num_reqs]
                if not prefilling.all():
                    # Use the global phase so an idle rank participates in the
                    # same gather as the owner. Decode graphs include padding.
                    metadata.pcp_prolog_decode_rows = (
                        metadata.num_decode_tokens
                        if prefilling.any() or metadata.num_prefills
                        else common_attn_metadata.slot_mapping.numel() // self.pcp_size
                    )
                # Decode rows lead the local positions, so a decode-only batch
                # can refresh the graph-stable RoPE buffer that decode uses.
                decode_only = self.num_prefills == 0
                metadata.pcp_cos, metadata.pcp_sin = self._get_metadata_rope(
                    common_attn_metadata.positions.long(),
                    kind="decode" if decode_only else "pcp",
                    use_cache=decode_only,
                )
        return metadata

    def _get_metadata_rope(
        self, positions: torch.Tensor, *, kind: str, use_cache: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.model_rotary is not None:
            # The model fills these views before MLA consumes them.
            cos, sin = get_mla_rotary_buffers()
            start = self.num_decode_tokens if kind == "prefill" else 0
            end = start + positions.size(0)
            return cos[start:end], sin[start:end]

        if self.rope_metadata_source is None:
            return get_cos_and_sin_mla(positions, use_cache=use_cache)

        cos, sin = gather_mla_rope(self.rope_metadata_source.cos_sin_cache, positions)
        num_tokens = positions.numel()
        if num_tokens > self.rope_buffer_capacity:
            raise ValueError("Draft RoPE positions exceed the metadata buffer capacity.")
        buffers = self.rope_buffers.get(kind)
        if buffers is None:
            shape = (self.rope_buffer_capacity, *cos.shape[1:])
            buffers = self.rope_buffers[kind] = (cos.new_empty(shape), sin.new_empty(shape))
        # Draft prefill can also be captured. Keep stable addresses separate
        # from the target and from the other metadata parts.
        cos_out, sin_out = (buffer[:num_tokens] for buffer in buffers)
        cos_out.copy_(cos)
        sin_out.copy_(sin)
        return cos_out, sin_out

    def _finalize_pcp_metadata(
        self,
        metadata: AscendMLAMetadata,
        expanded_slot_mapping: torch.Tensor,
    ) -> None:
        if expanded_slot_mapping.numel() % self.pcp_size != 0:
            raise RuntimeError(
                "PCP slot mapping size must be divisible by the PCP world size: "
                f"{expanded_slot_mapping.numel()} % {self.pcp_size} != 0."
            )

        local_num_input_tokens = expanded_slot_mapping.numel() // self.pcp_size
        if metadata.num_actual_tokens > local_num_input_tokens:
            raise RuntimeError(
                "PCP actual token count exceeds the rank-local padded token count: "
                f"{metadata.num_actual_tokens} > {local_num_input_tokens}."
            )

        metadata.pcp_partitioned = True
        metadata.slot_mapping = expanded_slot_mapping
        if metadata.prefill is not None:
            metadata.prefill.pcp_local_num_input_tokens = local_num_input_tokens
            # Batches with genuine prefill work use chunked prefill.
            metadata.attn_state = AscendAttentionState.ChunkedPrefill

    def build_chunked_metadata(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        *,
        chunk_plan_lens_cpu: torch.Tensor | None = None,
        chunk_workspace_size: int | None = None,
        chunk_request_indices: list[int] | None = None,
        chunk_alignment: int | None = None,
    ):
        if not self.chunked_prefill_enabled:
            return None
        num_reqs = common_attn_metadata.num_reqs

        num_computed_tokens_cpu = self.seq_lens - self.query_lens
        reqs_start = self.num_decodes  # prefill_start

        self.context_lens_cpu = num_computed_tokens_cpu[reqs_start:num_reqs]
        # PCP plans use global requests; map them back to local attention rows.
        chunk_plan_lens = self.context_lens_cpu if chunk_plan_lens_cpu is None else chunk_plan_lens_cpu
        if not torch.any(chunk_plan_lens > 0):
            return None
        workspace_size = self.chunked_prefill_workspace_size if chunk_workspace_size is None else chunk_workspace_size
        alignment = self.block_size if chunk_alignment is None else chunk_alignment
        self.max_context_chunk = round_down(workspace_size, alignment)
        if self.max_context_chunk <= 0:
            raise ValueError(
                f"MLA chunked prefill workspace ({workspace_size}) must fit one aligned chunk ({alignment})."
            )
        # Charge each request's padded tail to the budget, including DCP padding.
        plans = plan_mla_context_chunks(
            chunk_plan_lens.tolist(),
            workspace_size,
            self.max_context_chunk,
            alignment,
            lambda rows: rows if chunk_alignment is None else cdiv(rows, alignment) * alignment,
        )
        self.num_chunks = len(plans)
        self.context_plan_starts = torch.zeros((self.num_chunks, len(chunk_plan_lens)), dtype=torch.int32)
        self.context_plan_lens = torch.zeros_like(self.context_plan_starts)
        for index, plan in enumerate(plans):
            rows = slice(plan.request_start, plan.request_end)
            self.context_plan_starts[index, rows] = torch.tensor(plan.starts, dtype=torch.int32)
            self.context_plan_lens[index, rows] = torch.tensor(plan.seq_lens, dtype=torch.int32)
        indices = slice(None) if chunk_request_indices is None else chunk_request_indices
        chunk_starts = self.context_plan_starts[:, indices]
        chunk_lens = self.context_plan_lens[:, indices]
        self.chunk_seq_lens = torch.minimum(
            (self.context_lens_cpu.unsqueeze(0) - chunk_starts).clamp(min=0), chunk_lens
        )
        self.cu_seq_lens_cpu = torch.zeros(self.num_chunks, self.num_prefills + 1, dtype=torch.int32, pin_memory=True)
        torch.cumsum(self.chunk_seq_lens, dim=1, out=self.cu_seq_lens_cpu[:, 1:], dtype=torch.int32)
        chunk_actual_seq_lengths_kv_list = [
            torch.cumsum(self.chunk_seq_lens[i], dim=0).tolist() for i in range(self.num_chunks)
        ]
        return ChunkedContextMetadata(
            cu_seq_lens=self.cu_seq_lens_cpu.pin_memory().to(self.device, non_blocking=True),
            starts=chunk_starts.pin_memory().to(self.device, non_blocking=True),
            seq_tot=self.chunk_seq_lens.sum(dim=1).tolist(),
            max_seq_lens=self.chunk_seq_lens.max(dim=1).values.tolist() if self.num_prefills else [0] * len(plans),
            chunk_seq_lens=self.chunk_seq_lens,
            chunk_seq_lens_npu=self.chunk_seq_lens.npu(),
            workspace=self.chunked_prefill_workspace,
            chunk_actual_seq_lengths_kv_list=chunk_actual_seq_lengths_kv_list,
        )

    def get_block_table_size(self, common_attn_metadata: AscendCommonAttentionMetadata, build_metadata_step: int):
        if build_metadata_step == BUILD_METADATA_STEP_PREFILL:
            # If graph_pad_size > -1, mean is running in fullgraph mode.
            # NOTE: Maybe this block_table change can be removed when graph_pad_size > 1.
            return common_attn_metadata.num_reqs
        return self.num_decodes

    def build_prefill_metadata(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
    ) -> AscendMLAPrefillMetadata:
        query_start_loc = common_attn_metadata.query_start_loc

        # Keep padded positions in metadata. Attention implementations select
        # the actual range they consume, while PCP keeps the padded range for
        # equal-sized KV all-gathers.
        input_positions = common_attn_metadata.positions.long()

        chunked_context_metadata = self.build_chunked_metadata(common_prefix_len, common_attn_metadata)
        reqs_start = self.num_decodes  # prefill_start
        tokens_start = self.num_decode_tokens
        max_query_len = self.query_lens[reqs_start:].max().item() if self.num_prefills else 0
        max_seq_lens = self.seq_lens[reqs_start:].max().item() if self.num_prefills else 0
        prefill_query_start_loc = query_start_loc[reqs_start:] - query_start_loc[reqs_start]

        prefill_input_positions = input_positions[tokens_start:]
        if self.use_mla_rope:
            cos, sin = self._get_metadata_rope(prefill_input_positions, kind="prefill")
        else:
            cos = sin = None
        prefill_query_lens = self.query_lens[reqs_start:].to(torch.int32)
        actual_seq_lengths_q = torch.cumsum(prefill_query_lens, dim=0).tolist()
        return AscendMLAPrefillMetadata(
            attn_mask=self.attn_mask_builder.get_splitfuse_attn_mask(),
            query_lens=prefill_query_lens,
            seq_lens=self.seq_lens,
            context_lens=self.seq_lens[reqs_start:],
            input_positions=prefill_input_positions,
            block_table=self.block_table[reqs_start:, ...],
            max_query_len=max_query_len,
            max_seq_lens=max_seq_lens,
            query_start_loc=prefill_query_start_loc,
            chunked_context=chunked_context_metadata,
            sin=sin,
            cos=cos,
            actual_seq_lengths_q=actual_seq_lengths_q,
        )

    def build_decode_metadata(
        self, common_prefix_len: int, common_attn_metadata: AscendCommonAttentionMetadata
    ) -> AscendMLADecodeMetadata:
        raise NotImplementedError("Device-scheduled MLA decode requires a per-group schedule")

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        **kwargs: Any,
    ):
        # Preserve upstream decode-only validation while forwarding PCP inputs.
        assert common_attn_metadata.num_reqs <= (
            common_attn_metadata.num_actual_tokens * self.reorder_batch_threshold
        ), "MLA only supports decode-only full CUDAGraph capture."
        assert common_attn_metadata.max_query_len <= self.reorder_batch_threshold
        capture_metadata = copy(common_attn_metadata)
        if capture_metadata.attn_state is None:
            capture_metadata.attn_state = AscendAttentionState.ChunkedPrefill
        if (self.use_dcp or self.flashmla_state is not None) and capture_metadata.is_prefilling is None:
            capture_metadata.is_prefilling = torch.zeros(capture_metadata.num_reqs, dtype=torch.bool)
        if self.flashmla_state is not None:
            assert capture_metadata.num_reqs <= capture_metadata.num_actual_tokens * self.reorder_batch_threshold
            assert capture_metadata.max_query_len <= self.reorder_batch_threshold
            return self._build_external_flashmla(0, capture_metadata, retain_for_graph=True)
        # Keep backend-specific PCP context on the same build path as replay.
        return self.build(0, capture_metadata, **kwargs)

    def build_for_graph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        attn_state: AscendAttentionState = AscendAttentionState.DecodeOnly,
    ):
        # TODO: Drop SpecDecoding after legacy V1/310P graph capture callers migrate.
        if attn_state in {AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding}:
            attn_metadata = self.build(
                common_prefix_len=0,
                common_attn_metadata=common_attn_metadata,
            )
        else:
            raise NotImplementedError(
                "Currently we only support building dummy metadata for DecodeOnly and SpecDecoding state"
            )

        attn_metadata.attn_state = attn_state
        return attn_metadata


class FIAMetadataBuilder(AscendMLACommonMetadataBuilder):
    """Build host sequence lengths, graph padding and masks for FIA decode."""

    def build_decode_metadata(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
    ) -> AscendMLADecodeMetadata:
        num_reqs = common_attn_metadata.num_reqs
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu

        input_positions = common_attn_metadata.positions[: self.num_actual_tokens].long()

        # Notice that num_decodes != num_decode_tokens in SpecDecoding Scenario
        actual_seq_lengths_q = query_start_loc_cpu[1 : self.num_decodes + 1].tolist()
        max_seq_lens = self.seq_lens[: self.num_decodes].max().item()
        self.seq_lens = self.seq_lens[: self.num_decodes]
        input_positions = input_positions[: self.num_decode_tokens]

        block_table_size = self.get_block_table_size(common_attn_metadata, BUILD_METADATA_STEP_DECODE)
        self.block_table = self.block_table[:block_table_size]

        # NOTE: MTP full graph is incompatible with context parallelism.
        # NOTE: Maybe this block_table change can be removed when graph_pad_size > 1.
        seq_lens_list = self.seq_lens.tolist()

        if self.graph_pad_size > num_reqs:
            num_token_pad_size = self.graph_pad_size - self.num_decode_tokens
            num_reqs_pad_size = self.graph_pad_size // common_attn_metadata.decode_token_per_req - num_reqs
            num_block_table_pad_size = (
                self.graph_pad_size // common_attn_metadata.decode_token_per_req - self.num_decodes
            )
            seq_lens_list = self.seq_lens.tolist() + [0] * num_reqs_pad_size
            slot_padding = torch.full(
                (num_token_pad_size,), PAD_SLOT_ID, dtype=self.slot_mapping.dtype, device=self.slot_mapping.device
            )
            self.slot_mapping = torch.cat([self.slot_mapping, slot_padding])
            block_table_padding = torch.zeros(
                (num_block_table_pad_size,) + self.block_table.shape[1:],
                dtype=self.block_table.dtype,
                device=self.block_table.device,
            )
            self.block_table = torch.cat([self.block_table, block_table_padding], dim=0)
            position_padding = torch.zeros(
                num_token_pad_size, dtype=input_positions.dtype, device=input_positions.device
            )
            input_positions = torch.cat([input_positions, position_padding])
            actual_seq_lengths_q = self.pad_actual_seq_len_q_mtp_enable_pad(
                num_reqs_pad_size, num_reqs, actual_seq_lengths_q, common_attn_metadata
            )

        if self.use_mla_rope:
            cos, sin = self._get_metadata_rope(input_positions, kind="decode", use_cache=True)
            cos = cos[: self.num_decode_tokens, ...]
            sin = sin[: self.num_decode_tokens, ...]
        else:
            cos = sin = None
        decode_metadata = self.decode_metadata_cls(
            input_positions=input_positions,
            draft_index=common_attn_metadata.draft_index,
            block_table=self.block_table,
            seq_lens=self.seq_lens,
            seq_lens_list=seq_lens_list,
            max_seq_lens=max_seq_lens,
            attn_mask=self.attn_mask_builder.get_splitfuse_attn_mask(),
            actual_seq_lengths_q=actual_seq_lengths_q,
            sin=sin,
            cos=cos,
            nope_zero_rope_cache=self.nope_zero_rope_cache,
        )
        return decode_metadata


AscendMLAMetadataBuilder = FIAMetadataBuilder


class DecodeMLAPreprocessResult(NamedTuple):
    ql_nope: torch.Tensor | None = None
    q_pe: torch.Tensor | None = None
    k_nope: torch.Tensor | None = None
    k_pe: torch.Tensor | None = None
    decode_q_wo_k_up: torch.Tensor | None = None
    dequant_scale_q_nope: torch.Tensor | None = None
    current_k_nope: torch.Tensor | None = None
    current_k_pe: torch.Tensor | None = None
    packed_query: torch.Tensor | None = None


class PrefillMLAPreprocessResult(NamedTuple):
    q_nope: torch.Tensor | None = None
    q_pe: torch.Tensor | None = None
    k_nope: torch.Tensor | None = None
    k_pe: torch.Tensor | None = None
    value: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class MLAParamProvider:
    layer_name: str
    is_draft_model: bool = False
    num_tokens: int | None = None
    eagle_spec_multiple: int | None = None
    draft_window: MLADraftWindow | None = None

    def resolve(self, attn_metadata) -> dict[str, Any]:
        decode = attn_metadata[self.layer_name].decode
        assert decode is not None
        if self.is_draft_model:
            actual_seq_qlen = decode.actual_seq_lengths_q
            block_table = decode.block_table
            seq_lens = decode.seq_lens_list + [0] * (len(actual_seq_qlen) - len(decode.seq_lens_list))
            if self.draft_window is not None:
                block_table, attn_mask, seq_lens = self.draft_window.prepare(
                    block_table, seq_lens, len(actual_seq_qlen), replay=True
                )
                return {
                    "actual_seq_qlen": actual_seq_qlen,
                    "actual_seq_kvlen": seq_lens,
                    "block_table": block_table,
                    "atten_mask": attn_mask,
                }
            return {
                "actual_seq_qlen": actual_seq_qlen,
                "actual_seq_kvlen": seq_lens,
                "block_table": block_table,
            }

        assert self.num_tokens is not None
        num_sequences = self.num_tokens
        if self.eagle_spec_multiple is not None:
            num_sequences //= self.eagle_spec_multiple
        params: dict[str, Any] = {
            "actual_seq_kvlen": decode.seq_lens_list + [0] * (num_sequences - len(decode.seq_lens_list)),
        }
        if self.eagle_spec_multiple is not None:
            params["actual_seq_qlen"] = [
                self.eagle_spec_multiple * (i + 1) for i in range(self.num_tokens // self.eagle_spec_multiple)
            ]
        return params


class AscendMLACommonImpl(MLAAttentionImpl):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    # ``W_UV``/``W_UK_T`` are injected during ``process_weights_after_loading``
    # through ``replace_parameter``, which is ``setattr``-based and therefore
    # invisible to static analysis. These declarations are what let mypy resolve
    # the attributes at every use site; without them ``pre-commit`` fails with
    # `Cannot determine type of "W_UK_T"  [has-type]`.
    W_UV: torch.Tensor
    W_UK_T: torch.Tensor
    prefill_impl: MLAPrefillImpl = FIAPrefillImpl()
    use_a3_mla_sink = False
    fa_quant_layer: bool
    dtype: torch.dtype
    use_flashmla = False
    use_quant_flashmla = False
    _dcp_current_kv_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    model_rotary: ModelMLARotary | None = None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        **kwargs,
    ):
        self.vllm_config = get_current_vllm_config()
        self.layerwise_kv_cache_hook: Any = None
        self._strided_kv_workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.support_fp8_attention = get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.sliding_window = sliding_window
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype

        # MLA Args
        self.q_lora_rank = kwargs["q_lora_rank"]
        self.kv_lora_rank = kwargs["kv_lora_rank"]
        self.qk_nope_head_dim = kwargs["qk_nope_head_dim"]
        self.qk_rope_head_dim = kwargs["qk_rope_head_dim"]
        self.qk_head_dim = kwargs["qk_head_dim"]
        self.v_head_dim = kwargs["v_head_dim"]
        self.rotary_emb = kwargs["rotary_emb"]
        self.fused_qkv_a_proj = kwargs.get("fused_qkv_a_proj")
        self.q_proj = kwargs["q_proj"] if self.q_lora_rank is None else kwargs["q_b_proj"]
        self.dcp_q_replicate_enabled = getattr(self.q_proj, "qrep_active", False) is True
        self.q_projection_heads = num_heads * (self.q_proj.group_size if self.dcp_q_replicate_enabled else 1)
        self.kv_b_proj = kwargs["kv_b_proj"]
        self.o_proj = kwargs["o_proj"]
        self.g_proj = kwargs.get("g_proj")
        # Both supported Kimi AMD implementations can append an output-gate shard.
        # The plain MLA projection also only has the two latent shards, so
        # the shard count identifies the fused layout without importing the
        # Kimi-specific linear class.
        fused_output_sizes = getattr(self.fused_qkv_a_proj, "output_sizes", None)
        self.qkv_a_gate_fused = fused_output_sizes is not None and len(fused_output_sizes) == 3
        self.use_output_gate = self.g_proj is not None or self.qkv_a_gate_fused
        if self.g_proj is not None:
            register_flash_attention_gate_warmup(self.vllm_config.model_config.dtype, self.num_heads * self.v_head_dim)
        if self.qkv_a_gate_fused:
            register_flash_attention_gate_warmup(
                self.vllm_config.model_config.dtype,
                self.num_heads * self.v_head_dim,
                gate_prefix=self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim,
            )
        self.use_mla_rope = kwargs.get("use_mla_rope", True)
        self.vllm_config = get_current_vllm_config()
        self.use_pcp = is_pcp_enabled(self.vllm_config)
        self.use_dcp = is_dcp_enabled(self.vllm_config)
        self.is_pcp_decode_sharded = self.use_pcp and self.vllm_config.parallel_config.pcp_shard_decode_requests
        # NoPE/RoPE staging pages and local slot indices for sharded PCP decode.
        # Layers reuse this scratch in execution order and keep separate history KV caches.
        self._pcp_decode_workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.kv_a_proj_with_mqa = kwargs.get("kv_a_proj_with_mqa")
        self.kv_a_layernorm = kwargs.get("kv_a_layernorm")
        self.q_a_layernorm = kwargs.get("q_a_layernorm")
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.ring_mla_mask_size = 512

        self.speculative_config = self.vllm_config.speculative_config
        self.is_draft_model = self.vllm_config.model_config.runner_type == "draft" or backends.model_tag == "eagle_head"
        self._is_k3_dspark_draft = is_k3_dspark_draft(self.vllm_config)
        # Replicated MLA layers use ordinary, non-interleaved KV.
        if not self.use_pcp and not self.use_dcp:
            self.supports_mtp_with_cp_non_trivial_interleave_size = True
        self.enable_mlapo = not self.is_draft_model and enabling_mlapo(self.vllm_config)
        if self.qkv_a_gate_fused and self.enable_mlapo:
            # MLAPO consumes the fused QKV-A projection as the latent q/kv pair
            # and has no slot for the extra output-gate shard.
            self.enable_mlapo = False
            logger.warning_once(
                "Kimi-K3 output gate is fused into the QKV-A projection; MLAPO is disabled for these layers."
            )

        self.layer_name = kwargs.get("layer_name")
        # For models whose num_heads is not a power of 2 (e.g., GLM-4.7-Flash
        # with 20 heads), ascend attention ops require padding heads to the
        # next power of 2.
        self.num_heads_padded = 1 << (self.num_heads - 1).bit_length()
        self.head_padding = self.num_heads_padded - self.num_heads
        self.mlapo_num_heads = self.num_heads
        self.mlapo_weight_quant_mode = 3
        self._mlapo_uses_native_weights = False
        self._init_decode_backend(**kwargs)
        self._flashmla_writer_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._flashmla_strided_kv_writer = self._enable_flashmla_strided_kv_writer()
        self._quant_flashmla_writer_scales: tuple[torch.Tensor, torch.Tensor] | None = None
        self._quant_flashmla_prolog_workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def _init_decode_backend(self, **kwargs) -> None:
        self.fa_quant_layer = enable_fa_quant(
            self.vllm_config,
            self.layer_name,
            draft_quant_config=kwargs.get("layer_quant_config") if self._is_k3_dspark_draft else None,
            kv_cache_dtype=self.kv_cache_dtype,
        )
        if self.fa_quant_layer:
            raise ValueError("Quantized MLA layers require QuantFlashMLA. Quantized FIA fallback is unsupported.")
        self.dtype = self.vllm_config.model_config.dtype

    def _enable_flashmla_strided_kv_writer(self) -> bool:
        return (
            self.use_flashmla
            # DSpARK can keep the target model config while building its draft.
            and (self.is_draft_model or backends.model_tag == "dspark_head")
            and getattr(self.speculative_config, "method", None) == "dspark"
            and self.vllm_config.model_config.architecture in ("MistralLarge4ForCausalLM", "MistralLarge4DSparkModel")
            and self.dtype == torch.bfloat16
            and not (self.use_pcp or self.use_dcp)
            and self.kv_a_layernorm is not None
        )

    def _v_up_proj(self, x):
        # Convert from (N, B, L)/(N, B, 1, L) to (N, B, L)
        x = x.view(self.num_heads, -1, self.kv_lora_rank)
        # Multiply (N, B, L) x (N, L, V) -> (B, N, V)
        x = torch_npu.npu_transpose_batchmatmul(x, self.W_UV, perm_y=(1, 0, 2))
        # Convert from (B, N, V) to (B, N * V)
        x = x.reshape(-1, self.num_heads * self.v_head_dim)
        return x

    def _supports_fused_v_up_proj_size(self) -> bool:
        return 1 <= self.num_heads * self.kv_lora_rank < TRANSPOSE_BMM_MAX_SUPPORTED_DIM

    def _v_up_proj_batch_major(self, x: torch.Tensor) -> torch.Tensor:
        """Keep the DCP result batch-major and fuse both BMM permutations."""
        x = x.view(-1, self.num_heads, self.kv_lora_rank)
        x = x.to(dtype=self.W_UV.dtype)
        # The operator's batch dimension is num_heads, not the token count.
        if self._supports_fused_v_up_proj_size():
            x = torch_npu.npu_transpose_batchmatmul(x, self.W_UV, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
        else:
            x = torch.bmm(x.transpose(0, 1), self.W_UV).transpose(0, 1)
        return x.reshape(-1, self.num_heads * self.v_head_dim)

    def _v_up_proj_fp8_batch_major(self, x: torch.Tensor) -> torch.Tensor:
        """Project native FP8 output with the existing fusion and fallback gates."""
        if x.shape[0] > 1 and self.head_padding == 0 and self._supports_fused_v_up_proj_size():
            return self._v_up_proj_batch_major(x)
        x = x.transpose(0, 1).contiguous()
        if self.head_padding > 0:
            x = x[: self.num_heads]
        return self._v_up_proj(x)

    # Return `ql_nope`, `q_pe`
    def _q_proj_and_k_up_proj(self, x, *, projected_q=None):
        query = self.q_proj(x)[0] if projected_q is None else projected_q
        q_nope, q_pe = query.view(-1, self.q_projection_heads, self.qk_head_dim).split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        # Convert from (B, N, P) to (N, B, P)
        q_nope = q_nope.transpose(0, 1)
        # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
        ql_nope = torch.bmm(q_nope, self.W_UK_T)
        # Convert from (N, B, L) to (B, N, L)
        return ql_nope.transpose(0, 1), q_pe

    def _fused_preprocess_type(self) -> PreprocessType | None:
        """Defer MXFP8 projection NZ conversion to the enabled FP8 prolog."""
        if not self.support_fp8_attention or not (self.enable_mlapo or self.fa_quant_layer):
            return None
        if self.fused_qkv_a_proj is None or self.q_proj is None:
            return None
        quant_method = getattr(self.fused_qkv_a_proj.quant_method, "quant_method", None)
        if isinstance(quant_method, AscendW8A8MXFP8DynamicLinearMethod):
            return PreprocessType.PROLOG_V3
        return None

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        mark_fused_preprocess_lora_unsupported(self, None)
        # NOTE: We currently do not support quant kv_b_proj.
        assert isinstance(self.kv_b_proj.quant_method, UnquantizedLinearMethod)
        # NOTE: Weight will be reshaped next, we need to revert and transpose it.
        kv_b_proj_weight = torch_npu.npu_format_cast(self.kv_b_proj.weight.data, ACL_FORMAT_FRACTAL_ND).T
        assert kv_b_proj_weight.shape == (
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        ), (
            f"{kv_b_proj_weight.shape=}, "
            f"{self.kv_lora_rank=}, "
            f"{self.num_heads=}, "
            f"{self.qk_nope_head_dim=}, "
            f"{self.v_head_dim=}"
        )
        kv_b_proj_weight = kv_b_proj_weight.view(
            self.kv_lora_rank,
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )

        W_UK, W_UV = kv_b_proj_weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        # NOTE: `W_UK`/`W_UV` must live at a stable address: in graph + RL
        # scenario the graph is captured once, so every later weight update
        # reload has to refresh the stored tensors in place instead of
        # rebinding the attributes to freshly allocated tensors.
        # replace_parameter preserves the parameter object and compatible storage.
        w_uv = W_UV.transpose(0, 1).contiguous()  # (L, N, V) -> (N, L, V)
        w_uk_t = W_UK.permute(1, 2, 0).contiguous()  # (L, N, P) -> (N, P, L)
        if self.dcp_q_replicate_enabled:
            w_uk_t = get_dcp_group().all_gather(w_uk_t, dim=0)
        replace_parameter(self, "W_UV", w_uv)
        replace_parameter(self, "W_UK_T", w_uk_t)
        self.mlapo_W_UK_T = self.W_UK_T

        if self.enable_mlapo:
            layer_quant_method = None if self.fused_qkv_a_proj is None else self.fused_qkv_a_proj.quant_method
            if layer_quant_method is None or isinstance(layer_quant_method, UnquantizedLinearMethod):
                quant_method = None
            else:
                # Quantized Ascend linears always expose their concrete scheme
                # through AscendLinearMethod.quant_method. Let an unsupported
                # wrapper fail here instead of silently disabling MLAPO.
                quant_method = layer_quant_method.quant_method
            self._mlapo_uses_native_weights = quant_method is None
            supports_quantized_weights = isinstance(
                quant_method,
                (AscendW8A8LinearMethod, AscendW8A8MXFP8DynamicLinearMethod),
            ) or (
                # Exclude the FP8 subclass; A2/A3 use CANN's INT8 mode 2.
                not self.support_fp8_attention and type(quant_method) is AscendW8A8DynamicLinearMethod
            )
            supports_native_weights = get_current_hardware_profile().supports(
                HardwareCapability.MLAPO_NATIVE_WEIGHTS
            ) and isinstance(layer_quant_method, UnquantizedLinearMethod)
            if self.fused_qkv_a_proj is None or not (supports_quantized_weights or supports_native_weights):
                self.enable_mlapo = False
                logger.warning_once(
                    "MLAPO supports W8A8/W8A8-MXFP8 weights, INT8 W8A8_DYNAMIC "
                    "weights on A2/A3, plus native "
                    "floating-point weights on A5. Some layers use an "
                    "unsupported weight type, so MLAPO is disabled for these layers."
                )
        if self.enable_mlapo or self.fa_quant_layer:
            self._process_weights_for_fused(act_dtype)
        else:
            # if mlapo, W_UK_T can't trans nz
            self.W_UK_T = maybe_trans_nz(self.W_UK_T)
        if getattr(self, "_prolog_v3_weights", None) is not None:
            # RL weight updates can call this method after ACL graph capture.
            # Refresh the private PROLOG_V3 projection cache in place so the
            # captured tensor addresses remain valid while the values follow
            # the reloaded source weights and scales.
            self._refresh_prolog_v3_weights()
        elif not getattr(self, "use_dcp", False):
            self._prepare_prolog_v3_weights_after_loading()
        self._prepare_strided_kv_workspace()
        if self.use_flashmla and (self.supports_prolog_v3_writer() or (self.use_quant_flashmla and self.use_mla_rope)):
            self._prepare_flashmla_writer_buffers()
            if self.use_quant_flashmla and self._quant_flashmla_prolog_workspace is None:
                self._prepare_quant_flashmla_prolog_workspace()
        self._check_fused_preprocess_lora_compatibility()

    def _check_fused_preprocess_lora_compatibility(self) -> None:
        # The final MLAPO flag includes the post-load weight-method fallback.
        if (
            (self.enable_mlapo or self.fa_quant_layer)
            and not getattr(self, "is_pcp_decode_sharded", False)
            and not getattr(self, "qkv_a_gate_fused", False)
        ):
            mark_fused_preprocess_lora_unsupported(self, "MLA fused preprocessing")
            return
        if getattr(self, "_prolog_v3_weights", None) is not None:
            mark_fused_preprocess_lora_unsupported(self, "MLA PROLOG_V3")
            return
        # Offloaded and DCP writers can prepare their packed weights lazily.
        # Admit them using the same cache contract before LoRA manager setup.
        if not getattr(self, "use_mla_rope", False) or not self.supports_prolog_v3_writer():
            return
        config = self.vllm_config
        if enable_sfa(config) and not self.use_flashmla:
            return
        layer = config.compilation_config.static_forward_context.get(self.layer_name)
        if isinstance(layer, MLAAttention) and supports_strided_mla_cache(
            config, layer, layer.get_kv_cache_config(config).spec, require_workspace=False
        ):
            mark_fused_preprocess_lora_unsupported(self, "MLA PROLOG_V3")

    def _prepare_flashmla_writer_buffers(self) -> None:
        """Keep a bounded dense PROLOG workspace alive across graph replay."""
        if self.use_quant_flashmla:
            if self.fak_descale_reciprocal.numel() != 1:
                raise ValueError("QuantFlashMLA requires a single per-tensor latent KV scale")
            if self._quant_flashmla_writer_scales is None:
                self._quant_flashmla_writer_scales = (
                    torch.ones(self.qk_rope_head_dim, dtype=torch.float32, device=self.W_UV.device),
                    torch.empty(self.kv_lora_rank, dtype=torch.float32, device=self.W_UV.device),
                )
            # Refresh in place on weight reload, before the workspace early return.
            # The writer ABI requires dense per-channel scale vectors, while
            # QuantFlashMLA uses one calibrated per-tensor latent KV scale.
            self._quant_flashmla_writer_scales[1].copy_(
                self.fak_descale_reciprocal.reshape(1).expand(self.kv_lora_rank)
            )
        if self._flashmla_writer_buffers is not None:
            return
        capacity = self.vllm_config.scheduler_config.max_num_batched_tokens
        # PROLOG_V3 limits blockSize to 1024. FlashMLA history pages can be
        # larger (e.g. 1536), but this private writer is scattered by slot.
        # Quantized staging follows the backend kernel geometry. Keep the
        # existing PROLOG limit for the unquantized writer.
        block_size = (
            min(AscendMLABackend.get_supported_kernel_block_sizes())
            if self.use_quant_flashmla
            else min(self.vllm_config.cache_config.block_size, PROLOG_V3_MAX_BLOCK_SIZE)
        )
        shape = (cdiv(capacity, block_size), block_size, self.num_kv_heads)
        self._flashmla_writer_buffers = (
            torch.empty((*shape, self.kv_lora_rank), dtype=self.dtype, device=self.W_UV.device),
            torch.empty((*shape, self.qk_rope_head_dim), dtype=self.dtype, device=self.W_UV.device),
            torch.arange(capacity, dtype=torch.int64, device=self.W_UV.device),
        )

    def _prolog_v3_writer_workspace(self, num_tokens, kv_cache, slots):
        """Stage interleaved components without copying the history cache."""
        needs_dense_writer = any(cache.stride(1) != cache.shape[2] * cache.shape[3] for cache in kv_cache)
        if not getattr(self, "use_flashmla", False) or not needs_dense_writer:
            return kv_cache, slots, False
        buffers = self._flashmla_writer_buffers
        if buffers is None or num_tokens > buffers[2].numel():
            raise RuntimeError("FlashMLA PROLOG writer workspace does not cover the scheduled token rows")
        nope, rope, indices = buffers
        num_blocks = cdiv(num_tokens, nope.shape[1])
        return (nope[:num_blocks], rope[:num_blocks]), indices[:num_tokens], True

    def _prepare_quant_flashmla_prolog_workspace(self) -> None:
        """Prepare dense BF16 staging for native-weight C8 decode."""
        if (
            self.dcp_q_replicate_enabled
            or self.is_pcp_decode_sharded
            or not self._mlapo_uses_native_weights
            or not self._supports_prolog_v3_ops()
            or not self._supports_prolog_v3_input_size()
            or not isinstance(get_offloader(), NoopOffloader)
            or not hasattr(torch_npu, "npu_quantize")
        ):
            return
        assert self.fused_qkv_a_proj is not None
        if self.fused_qkv_a_proj.weight.dtype != torch.bfloat16 or self.q_proj.weight.dtype != torch.bfloat16:
            return

        assert self.speculative_config is not None
        assert self._flashmla_writer_buffers is not None
        nope, rope, indices = self._flashmla_writer_buffers
        capacity = min(
            indices.numel(),
            self.vllm_config.scheduler_config.max_num_seqs * (1 + self.speculative_config.num_speculative_tokens),
        )
        blocks = cdiv(capacity, nope.shape[1])
        self._prepare_prolog_v3_weights()
        self._quant_flashmla_prolog_workspace = (
            torch.empty_like(nope[:blocks], dtype=torch.bfloat16),
            torch.empty_like(rope[:blocks], dtype=torch.bfloat16),
            indices[:capacity],
        )

    def _prepare_prolog_v3_weights_after_loading(self) -> None:
        """Create persistent writer projections inside the loader memory profile."""
        # Offloaded projections may alias staging buffers outside their onload
        # context. Preserve their existing lazy preparation contract.
        if not isinstance(get_offloader(), NoopOffloader) or not self.supports_prolog_v3_writer():
            return
        config = self.vllm_config
        # Avoid preparing unused PROLOG weights for FIA drafts under SFA targets.
        if enable_sfa(config) and not self.use_flashmla:
            return
        attn_module = config.compilation_config.static_forward_context.get(self.layer_name)
        if not isinstance(attn_module, MLAAttention):
            return
        cache_spec = attn_module.get_kv_cache_config(config).spec
        if (
            self.is_pcp_decode_sharded
            and not self.is_draft_model
            and config.kv_transfer_config is None
            and getattr(attn_module, "indexer", None) is None
            and isinstance(cache_spec, MLAAttentionSpec)
            and cache_spec.dtype == torch.bfloat16
            and cache_spec.head_size == self.kv_lora_rank + self.qk_rope_head_dim
        ):
            self._prepare_prolog_v3_weights()
            self._pcp_decode_workspace = self._get_pcp_decode_workspace()
            return
        if supports_strided_mla_cache(config, attn_module, cache_spec):
            self._prepare_prolog_v3_weights()

    def _get_pcp_decode_workspace(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        config = self.vllm_config
        capacity = max(
            config.scheduler_config.max_num_batched_tokens,
            max(config.compilation_config.cudagraph_capture_sizes or [0]),
        )
        page = AscendMLABackend.get_supported_kernel_block_sizes()[0]
        device = self.W_UV.device
        key = ("ascend_mla_pcp_decode", device, self.dtype, capacity, page, self.kv_lora_rank, self.qk_rope_head_dim)

        def allocate() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            shape = (cdiv(capacity, page), page, 1)
            return (
                torch.empty((*shape, self.kv_lora_rank), dtype=self.dtype, device=device),
                torch.empty((*shape, self.qk_rope_head_dim), dtype=self.dtype, device=device),
                torch.arange(capacity, dtype=torch.int64, device=device),
            )

        return current_workspace_manager().get_persistent_resource(key, allocate)

    def _load_fa_quant_scales(self):
        layer = self.vllm_config.compilation_config.static_forward_context[self.layer_name]
        self.quant_kscale = layer.quant_kscale
        self.fak_descale_float = layer.fak_descale_float
        self.fak_descale_reciprocal = layer.fak_descale_reciprocal

    def _process_weights_for_fused(self, act_dtype: torch.dtype):
        if self.fa_quant_layer:
            self._load_fa_quant_scales()

        assert self.q_proj is not None
        assert self.fused_qkv_a_proj is not None

        is_native = self._mlapo_uses_native_weights
        if self.fa_quant_layer and self._is_k3_dspark_draft:
            # The K3 DSpark draft can combine quantized KV with BF16 weights
            # while MLAPO is disabled. Classify its two projections together.
            fused_method = self.fused_qkv_a_proj.quant_method
            q_method = self.q_proj.quant_method
            is_native = isinstance(fused_method, UnquantizedLinearMethod)
            q_native = isinstance(q_method, UnquantizedLinearMethod)
            if is_native != q_native:
                raise RuntimeError(
                    "Fused MLA projections require compatible weight methods: "
                    f"fused_qkv_a_proj={type(fused_method).__name__}, "
                    f"q_proj={type(q_method).__name__}"
                )
            if is_native:
                if not self.fused_qkv_a_proj.weight.is_floating_point() or not self.q_proj.weight.is_floating_point():
                    raise RuntimeError("Native fused MLA projections require floating-point weights")
            else:
                fused_scheme = getattr(fused_method, "quant_method", None)
                q_scheme = getattr(q_method, "quant_method", None)
                supported = isinstance(
                    fused_scheme,
                    (AscendW8A8LinearMethod, AscendW8A8MXFP8DynamicLinearMethod),
                ) or (not self.support_fp8_attention and type(fused_scheme) is AscendW8A8DynamicLinearMethod)
                if not supported or type(fused_scheme) is not type(q_scheme):
                    raise RuntimeError(
                        "Fused MLA projections require the same supported quantization scheme: "
                        f"fused_qkv_a_proj={type(fused_scheme).__name__}, "
                        f"q_proj={type(q_scheme).__name__}"
                    )
            self._mlapo_uses_native_weights = is_native
        fused_weight = self.fused_qkv_a_proj.weight.data
        weight_uq_qr = self.q_proj.weight.data
        if is_native:
            # Native Linear stores [out_features, in_features], while the
            # prolog consumes [in_features, out_features].
            fused_weight = fused_weight.T
            weight_uq_qr = weight_uq_qr.T.contiguous()
            if self.head_padding > 0:
                weight_uq_qr = weight_uq_qr.view(
                    self.q_lora_rank,
                    self.num_heads,
                    self.qk_head_dim,
                )
                weight_uq_qr = F.pad(weight_uq_qr, (0, 0, 0, self.head_padding))
                weight_uq_qr = weight_uq_qr.view(
                    self.q_lora_rank,
                    self.num_heads_padded * self.qk_head_dim,
                )

        # A Kimi-K3 output gate appended to the fused projection is not part of
        # the latent q/kv weights consumed by MLAPO, so bound the KV-A slice.
        kv_end = self._fused_qkv_a_kv_end
        self.weight_dq = fused_weight[..., : self.q_lora_rank].contiguous()
        self.weight_dkv_kr = fused_weight[..., self.q_lora_rank : kv_end].contiguous()
        self.weight_uq_qr = weight_uq_qr.contiguous()
        self.weight_dq = torch_npu.npu_format_cast(self.weight_dq, ACL_FORMAT_FRACTAL_NZ)
        self.weight_uq_qr = torch_npu.npu_format_cast(self.weight_uq_qr, ACL_FORMAT_FRACTAL_NZ)
        self.weight_dkv_kr = torch_npu.npu_format_cast(self.weight_dkv_kr, ACL_FORMAT_FRACTAL_NZ)

        self.mlapo_weight_quant_mode = 0 if is_native else 3
        if is_native:
            self.mlapo_num_heads = self.num_heads_padded
            if self.head_padding > 0:
                self.mlapo_W_UK_T = F.pad(self.W_UK_T, (0, 0, 0, 0, 0, self.head_padding))
        elif get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
            self.dequant_scale_w_uq_qr = self.q_proj.weight_scale.data.transpose(0, 1).flatten(1)
            weight_scale = self.fused_qkv_a_proj.weight_scale.transpose(0, 1).flatten(1)
            self.dequant_scale_w_dq = weight_scale[: self.q_lora_rank, ...]
            self.dequant_scale_w_dkv_kr = weight_scale[self.q_lora_rank : kv_end, ...]
        else:
            self.dequant_scale_w_uq_qr = self.q_proj.weight_scale.data.to(torch.float).unsqueeze(0)
            weight_scale = self.fused_qkv_a_proj.weight_scale  # type: ignore[union-attr]
            self.dequant_scale_w_dq = weight_scale[: self.q_lora_rank].to(torch.float).unsqueeze(0)
            self.dequant_scale_w_dkv_kr = weight_scale[self.q_lora_rank : kv_end].to(torch.float).unsqueeze(0)

        # On KV consumers (decode-only) MLAPO uses the transformed weights built above;
        # the original fused_qkv_a_proj/q_proj weights and quant params are no longer
        # referenced by the MLAPO decode fast path, so drop them to save NPU memory.
        # However, D nodes have normal local-prefill paths (recompute / fallback /
        # preempt) that dereference these weights, and freeing them crashes the
        # worker with UndefinedTensorImpl (issue #11882). When
        # mlapo_keep_prefill_weights is enabled, skip the free to trade NPU
        # memory for stability.
        ascend_config = get_ascend_config()
        if (
            not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
            and self.enable_mlapo
            # DCP causal decode needs the unfused projections for current KV.
            and not self.use_dcp
            # Sharded PCP uses the unfused projections to gather current KV.
            and not self.is_pcp_decode_sharded
            and self.vllm_config.kv_transfer_config is not None
            and self.vllm_config.kv_transfer_config.is_kv_consumer
            and self.vllm_config.scheduler_config.max_num_batched_tokens <= MLAPO_MAX_SUPPORTED_TOKENS
            and not ascend_config.mlapo_keep_prefill_weights
        ):
            self.fused_qkv_a_proj.weight = None  # type: ignore[union-attr]
            self.fused_qkv_a_proj.deq_scale = None  # type: ignore[union-attr]
            self.fused_qkv_a_proj.quant_bias = None  # type: ignore[union-attr]
            self.q_proj.weight = None
            self.q_proj.deq_scale = None
            self.q_proj.quant_bias = None
            torch.npu.empty_cache()

    def get_context_block_table(self, attn_metadata: AscendMLAMetadata) -> torch.Tensor:
        """Return the local request table for prefill KV loading."""
        assert attn_metadata.prefill is not None
        return attn_metadata.prefill.block_table

    def get_context_seq_len_npu(self, index: int, attn_metadata: AscendMLAMetadata):
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata is not None
        assert prefill_metadata.chunked_context is not None
        assert prefill_metadata.chunked_context.chunk_seq_lens_npu is not None
        iters = len(prefill_metadata.chunked_context.seq_tot)
        assert 0 <= index < iters
        return prefill_metadata.chunked_context.chunk_seq_lens_npu[index]

    def _reorg_kvcache(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        chunked_context: ChunkedContextMetadata,
        chunk_idx: int,
        toks: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return kv_c_normed, k_pe

    def _load_context_chunk(
        self,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMLAMetadata,
        i: int,
        rope_dim: int,
        rope_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load a KV shard and join its gather even without local queries."""
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata is not None and prefill_metadata.chunked_context is not None
        context_table = self.get_context_block_table(attn_metadata)
        cache_kv_c, cache_k_pe = kv_cache[:2]
        num_heads = cache_k_pe.size(2)
        latent_kv_dim = cache_kv_c.size(-1)
        use_quant_flashmla = self.use_quant_flashmla
        if use_quant_flashmla and not (cache_kv_c.dtype == cache_k_pe.dtype == torch.float8_e4m3fn):
            raise ValueError("QuantFlashMLA prefill history requires FP8 latent and positional cache.")

        toks = prefill_metadata.chunked_context.seq_tot[i]
        context_seq_len_npu = self.get_context_seq_len_npu(i, attn_metadata)
        context_start = prefill_metadata.chunked_context.starts[i]
        if use_quant_flashmla:
            # Gather the stored FP8 bits with the original token/page strides.
            packed = load_mla_cache_context_rows(
                cache_kv_c.view(torch.int8),
                cache_k_pe.view(torch.int8),
                context_table,
                context_seq_len_npu,
                context_start,
                toks,
            )
            # CP reorganization concatenates the two components before gathering.
            # BF16 represents the stored FP8 values exactly; latent descale follows below.
            rows = packed.view(cache_kv_c.dtype).to(rope_dtype).unsqueeze(1)
            kv_c_normed, k_pe = rows.split((latent_kv_dim, rope_dim), dim=-1)
        else:
            kv_c_normed = torch.empty(toks, num_heads, latent_kv_dim, dtype=cache_kv_c.dtype, device=cache_kv_c.device)
            # mla_nope_chunked_load: with qk_rope_head_dim == 0 the rope cache
            # and its output buffer are both zero-width, and the fused paged
            # gather silently leaves the latent output unfilled. Hand it the
            # latent cache twice and drop the duplicate.
            if rope_dim == 0:
                pe_cache = cache_kv_c
                k_pe = torch.empty_like(kv_c_normed)
            else:
                pe_cache = cache_k_pe
                k_pe = torch.empty(toks, num_heads, rope_dim, dtype=rope_dtype, device=cache_k_pe.device)

            DeviceOperator.kv_cache_load(
                cache_kv_c,
                pe_cache,
                context_table,
                context_seq_len_npu,
                context_start,
                key=kv_c_normed,
                value=k_pe,
            )
            if rope_dim == 0:
                k_pe = kv_c_normed.new_empty(toks, num_heads, 0)
        return self._reorg_kvcache(
            kv_c_normed,
            k_pe,
            chunked_context=prefill_metadata.chunked_context,
            chunk_idx=i,
            toks=toks,
        )

    def _compute_prefill_context(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_and_k_pe_cache: tuple[torch.Tensor],
        rope_dim: int,
        attn_metadata: AscendMLAMetadata,
        prefix_output: torch.Tensor,
        prefix_lse: torch.Tensor,
        *,
        prepared_query: MLAPrefillQuery | None = None,
    ):
        assert len(kv_c_and_k_pe_cache) > 1
        prefill_metadata = attn_metadata.prefill
        if prefill_metadata is None or prefill_metadata.chunked_context is None:
            return prefix_output, prefix_lse

        current_attn_result = prefix_output, prefix_lse
        iters = len(prefill_metadata.chunked_context.seq_tot)

        if iters == 0:
            return prefix_output, prefix_lse

        num_tokens = q_nope.size(0)
        D = self.v_head_dim
        H = self.num_heads

        if prefix_lse.dim() == 2:
            prefix_lse = prefix_lse.transpose(0, 1).unsqueeze(-1)
        prefix_output = prefix_output.to(torch.float32)
        prefix_lse = prefix_lse.to(torch.float32)
        out_list = [prefix_output.reshape(num_tokens * H, D)]
        lse_list = [prefix_lse.reshape(num_tokens * H)]
        lse_anchor = None
        has_context = False

        if prepared_query is None:
            prepared_query = self.prefill_impl.prepare_query(q_nope, q_pe, self.head_padding)

        for i in range(iters):
            kv_c_normed, k_pe = self._load_context_chunk(
                kv_c_and_k_pe_cache, attn_metadata, i, rope_dim, prepared_query.tensor.dtype
            )
            if kv_c_normed.numel() == 0:
                continue
            kv_c_normed = kv_c_normed.reshape(-1, kv_c_normed.shape[-1])
            if self.fa_quant_layer and self.support_fp8_attention:
                kv_c_normed = torch.mul(kv_c_normed.to(self.fak_descale_float.dtype), self.fak_descale_float).to(
                    torch.bfloat16
                )
            kv_nope = self.kv_b_proj(kv_c_normed)[0].view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            k_pe = k_pe.expand((*k_nope.shape[:-1], -1))

            chunk_out, chunk_lse = self.prefill_impl.run(
                prepared_query, k_nope, k_pe, v, prefill_metadata, self.scale, i
            )
            chunk_out = chunk_out.to(torch.float32)
            chunk_lse = chunk_lse.to(torch.float32)
            out_list.append(chunk_out.reshape(num_tokens * H, D))
            lse_list.append(chunk_lse.reshape(num_tokens * H))
            has_context = True
            if len(out_list) == ATTENTION_UPDATE_MAX_INPUTS:
                # CANN npu_attention_update accepts at most 16 output/LSE pairs
                # per call. Merge at this limit and retain the aggregate as one
                # pair so subsequent chunks cannot exceed the operator limit.
                merged_out, merged_lse, lse_anchor = merge_prefill_chunks(
                    out_list, lse_list, lse_anchor, return_lse=True
                )
                out_list = [merged_out]
                lse_list = [merged_lse]

        if not has_context:
            return current_attn_result
        if len(out_list) == 1:
            # Exact flush boundaries (16, 31, 46, ...) already hold the result.
            output_final = out_list[0]
        else:
            output_final, _, _ = merge_prefill_chunks(out_list, lse_list, lse_anchor, return_lse=False)
        return output_final.view(num_tokens, H, D), None

    def _forward_prefill(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        value: torch.Tensor,
        kv_c_and_k_pe_cache: tuple[torch.Tensor],
        attn_metadata: AscendMLAMetadata,
    ) -> torch.Tensor:
        assert attn_metadata.prefill is not None
        assert len(kv_c_and_k_pe_cache) > 1
        num_tokens = q_nope.size(0)
        prefill_meta = attn_metadata.prefill

        query = self.prefill_impl.prepare_query(q_nope, q_pe, self.head_padding)
        attn_output, attn_lse = self.prefill_impl.run(query, k_nope, k_pe, value, prefill_meta, self.scale, None)
        attn_output, _ = self._compute_prefill_context(
            q_nope,
            q_pe,
            kv_c_and_k_pe_cache,
            self.qk_rope_head_dim,
            attn_metadata,
            attn_output,
            attn_lse,
            prepared_query=query,
        )
        return attn_output.reshape(num_tokens, self.num_heads * self.v_head_dim).to(q_nope.dtype)

    def _exec_kv_no_rope(
        self,
        kv_no_split: torch.Tensor,
        kv_cache: tuple,
        slots: torch.Tensor,
        *,
        return_quantized_current: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize and cache K3 MLA KV without rotating its raw slice."""
        assert self.kv_a_layernorm is not None
        assert len(kv_cache) > 1
        num_tokens = kv_no_split.shape[0]
        kv_no_split = kv_no_split.view(
            num_tokens,
            self.num_kv_heads,
            self.kv_lora_rank + self.qk_rope_head_dim,
        )
        kv_c, k_pe = kv_no_split.split(
            [self.kv_lora_rank, self.qk_rope_head_dim],
            dim=-1,
        )
        kv_c_normed = self.kv_a_layernorm(kv_c.contiguous())
        kv_c_normed = kv_c_normed.view(num_tokens, self.num_kv_heads, self.kv_lora_rank)
        k_pe = k_pe.view(num_tokens, self.num_kv_heads, self.qk_rope_head_dim)
        cache_k_nope = kv_c_normed
        cache_k_pe = k_pe
        if self.use_quant_flashmla:
            # QuantFlashMLA applies k_descale to the complete 576-wide dot.
            # Quantize the latent slice with the checkpoint's static scale,
            # while keeping the positional slice as a raw FP8 cast; decode Q
            # compensates that positional slice for k_descale explicitly.
            cache_k_nope = torch.mul(kv_c_normed.to(self.fak_descale_reciprocal.dtype), self.fak_descale_reciprocal).to(
                kv_cache[0].dtype
            )
            cache_k_pe = k_pe.to(kv_cache[1].dtype)
        DeviceOperator.reshape_and_cache(
            key=cache_k_nope,
            value=cache_k_pe,
            key_cache=kv_cache[0],
            value_cache=kv_cache[1],
            slot_mapping=slots,
        )
        if return_quantized_current:
            return cache_k_pe, cache_k_nope
        return k_pe, kv_c_normed

    def _exec_kv_mla_nope(self, kv_no_split, kv_cache, slots, is_prefill: bool, skip_padding_slots: bool = False):
        # GLM MLA-NoPE: qk_rope_head_dim==0. KvRmsNormRopeCache rejects empty cos.
        B, N, S, _ = kv_no_split.shape
        assert self.kv_a_layernorm is not None
        k_nope = self.kv_a_layernorm(kv_no_split.reshape(-1, self.kv_lora_rank))
        k_nope = k_nope.view(B, N, S, self.kv_lora_rank)
        k_pe = k_nope.new_empty(B, N, S, 0)
        # mla_nope_kv_write: reshape() on a non-contiguous cache returns a copy,
        # so the flat scatter would silently write nowhere. A padded page size
        # can leave the cache non-contiguous, so fall back to indexed
        # assignment there instead of taking the flat path blindly.
        cache = kv_cache[0]
        idx = slots.to(torch.int64)
        token = k_nope.reshape(-1, cache.shape[-1]).to(cache.dtype)
        if skip_padding_slots:
            # Unlike reshape_and_cache, these writes do not skip slot -1; it
            # addresses the last cache entry. Boolean masking is eager-only.
            valid = idx >= 0
            idx, token = idx[valid], token[valid]
        if cache.is_contiguous():
            cache.view(-1, cache.shape[-1]).index_copy_(0, idx, token)
        else:
            block_size = cache.shape[1]
            cache[idx // block_size, idx % block_size] = token.view(-1, *cache.shape[2:])
        if is_prefill:
            return k_pe, k_nope
        return kv_cache[1], kv_cache[0]

    def _decode_requires_current_kv(self, attn_metadata: AscendMLAMetadata) -> bool:
        return False

    def _prefill_requires_current_kv(self, attn_metadata: AscendMLAMetadata) -> bool:
        return False

    def exec_kv_decode(
        self,
        kv_no_split: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple,
        slots: torch.Tensor,
        return_current_kv: bool = False,
    ):
        if self._should_use_strided_kv_writer(kv_cache, slots, kv_no_split.shape[0]):
            current_k_pe, current_k_nope = self._exec_strided_kv_writer(kv_no_split, cos, sin, kv_cache, slots)
            if return_current_kv:
                return kv_cache[1], kv_cache[0], current_k_pe, current_k_nope
            return kv_cache[1], kv_cache[0]
        if not self.use_mla_rope:
            current_k_pe, current_k_nope = self._exec_kv_no_rope(
                kv_no_split,
                kv_cache,
                slots,
                return_quantized_current=return_current_kv and self.use_quant_flashmla,
            )
            if return_current_kv:
                return kv_cache[1], kv_cache[0], current_k_pe, current_k_nope
            return kv_cache[1], kv_cache[0]
        if self.use_quant_flashmla and any(not cache.is_contiguous() for cache in kv_cache):
            current_k_pe, current_k_nope = self._exec_quant_flashmla_kv_writer(
                kv_no_split, cos, sin, kv_cache, slots, return_quantized_current=return_current_kv
            )
            if return_current_kv:
                return kv_cache[1], kv_cache[0], current_k_pe, current_k_nope
            return kv_cache[1], kv_cache[0]

        assert self.kv_a_layernorm is not None
        B = kv_no_split.shape[0]
        N = self.num_kv_heads
        S = 1
        # npu_kv_rmsnorm_rope_cache needs [B, N, S, D]
        kv_no_split = kv_no_split.view(B, N, S, self.kv_lora_rank + self.qk_rope_head_dim)
        if self.qk_rope_head_dim == 0:
            result = self._exec_kv_mla_nope(kv_no_split, kv_cache, slots, is_prefill=return_current_kv)
            if return_current_kv:
                return kv_cache[1], kv_cache[0], *result
            return result
        cache_mode = "PA"
        c_kv_scale = None
        if self.support_fp8_attention and self.fa_quant_layer:
            c_kv_scale = self.fak_descale_reciprocal
        k_pe, k_nope, current_k_pe, current_k_nope = torch_npu.npu_kv_rmsnorm_rope_cache(
            kv_no_split,
            self.kv_a_layernorm.weight,  # type: ignore[union-attr]
            cos,
            sin,
            slots.to(torch.int64),
            kv_cache[1],
            kv_cache[0],
            c_kv_scale=c_kv_scale,
            epsilon=self.kv_a_layernorm.variance_epsilon,  # type: ignore[union-attr]
            cache_mode=cache_mode,
            is_output_kv=return_current_kv,
        )
        if return_current_kv:
            return k_pe, k_nope, current_k_pe, current_k_nope
        return k_pe, k_nope

    @staticmethod
    def _get_context_prolog_quant_method(layer: torch.nn.Module | None):
        return getattr(getattr(layer, "quant_method", None), "quant_method", None)

    def supports_prolog_v3_quantization(self) -> bool:
        """Whether both PROLOG_V3 projections use a supported quantization scheme.

        PROLOG_V3's weight-quantization modes describe the complete projection
        set. Mixed native/quantized projections and FP8 W8A8 must therefore
        keep the legacy cache layout and preprocessing path.
        """
        fused_quant_type = type(self._get_context_prolog_quant_method(self.fused_qkv_a_proj))
        q_quant_type = type(self._get_context_prolog_quant_method(self.q_proj))
        if fused_quant_type != q_quant_type:
            return False
        return fused_quant_type in (
            type(None),
            AscendW8A8LinearMethod,
            AscendW8A8DynamicLinearMethod,
            AscendW8A8MXFP8DynamicLinearMethod,
        )

    def supports_prolog_v3_projection(self) -> bool:
        """Whether this MLA layer has the compressed-query ProLog contract."""
        return (
            self.fused_qkv_a_proj is not None
            and self.q_proj is not None
            and self.q_lora_rank is not None
            and self.q_a_layernorm is not None
            and self.kv_a_layernorm is not None
        )

    def supports_prolog_v3_dtype(self) -> bool:
        """Whether the layer dtype matches PROLOG_V3's BF16 contract.

        The integration does not cast FP16 activations, native weights,
        normalization parameters, RoPE tables, or the unquantized cache.
        Quantized projections still require BF16 normalization/RoPE/cache
        tensors, so unsupported FP16 layers stay on the legacy dense layout.
        """
        return self.dtype == torch.bfloat16

    def _supports_prolog_v3_ops(self) -> bool:
        return (
            hasattr(torch_npu, "npu_mla_prolog_v3")
            and self.supports_prolog_v3_projection()
            and not getattr(self, "qkv_a_gate_fused", False)
            and not getattr(self.q_proj, "_chunk_size", 0)
        )

    def _supports_prolog_v3_input_size(self) -> bool:
        return getattr(self.fused_qkv_a_proj, "input_size", None) in PROLOG_V3_SUPPORTED_INPUT_SIZES

    def _supports_strided_mla_projection(self) -> bool:
        """Shared projection, dtype and quantization requirements for MLA writers."""
        return (
            self.use_mla_rope
            and self.qk_rope_head_dim > 0
            and self.supports_prolog_v3_dtype()
            and not self.fa_quant_layer
            and self._supports_prolog_v3_ops()
            and self.supports_prolog_v3_quantization()
        )

    def supports_prolog_v3_writer(self) -> bool:
        """Check the actual A-projection width, including Eagle3's concatenation."""
        return self._supports_strided_mla_projection() and self._supports_prolog_v3_input_size()

    def _uses_strided_kv_adapter(self) -> bool:
        """A5 drafts with unsupported He retain their strided cache via scatter.

        Keep CP and non-A5 admission unchanged. A5 scatter supports the
        token-fused views as well as caches with only a padded block stride.
        """
        input_size = getattr(getattr(self, "fused_qkv_a_proj", None), "input_size", None)
        return (
            isinstance(input_size, int)
            and input_size not in PROLOG_V3_SUPPORTED_INPUT_SIZES
            and self.support_fp8_attention
            and self.is_draft_model
            and not self.use_pcp
            and not self.use_dcp
            and self.num_kv_heads == 1
            and self._supports_strided_mla_projection()
        )

    def _needs_hybrid_kv_workspace(self) -> bool:
        """Stage hybrid MLA writes without PCP or DCP when PROLOG_V3 is unavailable."""
        config = getattr(self, "vllm_config", None)
        return (
            config is not None
            and getattr(config.model_config, "is_hybrid", False)
            and not self.use_pcp
            and not self.use_dcp
            and self.use_mla_rope
            and self.qk_rope_head_dim > 0
            and self.dtype == torch.bfloat16
            and not self.supports_prolog_v3_writer()
        )

    def _has_regular_kv_workspace(self) -> bool:
        # DSpARK's FlashMLA workspace is valid only for specific cache views and calls.
        return getattr(self, "_strided_kv_workspace", None) is not None and not getattr(
            self, "_flashmla_strided_kv_writer", False
        )

    def supports_strided_mla_writer(self) -> bool:
        """Allocation requires either PROLOG_V3 or a prepared writer adapter."""
        return self.supports_prolog_v3_writer() or self._has_regular_kv_workspace()

    def _should_use_strided_kv_writer(
        self, kv_cache, slots: torch.Tensor, num_tokens: int, *, allow_flashmla: bool = True
    ) -> bool:
        if self._has_regular_kv_workspace() or self._uses_strided_kv_adapter():
            return any(not cache.is_contiguous() for cache in kv_cache)
        if not allow_flashmla or not getattr(self, "_flashmla_strided_kv_writer", False):
            return False
        workspace = self._strided_kv_workspace
        if (
            workspace is None
            or num_tokens > workspace[2].numel()
            or slots.dtype not in (torch.int32, torch.int64)
            or len(kv_cache) != 2
        ):
            return False
        nope, rope = kv_cache
        return (
            nope.ndim == rope.ndim == 4
            and nope.shape[:3] == rope.shape[:3]
            and nope.shape[2:] == (1, self.kv_lora_rank)
            and rope.shape[-1] == self.qk_rope_head_dim
            and nope.dtype == rope.dtype == self.dtype
            and nope.stride(0) == rope.stride(0)
            and self._is_token_fused_mla_cache(nope, rope)
        )

    def _prepare_strided_kv_workspace(self) -> None:
        """Allocate during weight loading, before KV sizing, and retain graph addresses."""
        if getattr(self, "_strided_kv_workspace", None) is not None:
            return
        if self._uses_strided_kv_adapter():
            assert self.fused_qkv_a_proj is not None
            device = self.fused_qkv_a_proj.weight.device
        elif getattr(self, "_flashmla_strided_kv_writer", False) and self.use_mla_rope:
            # Mistral enables draft RoPE after constructing the inner MLA layer.
            # Mistral uses a separate KV-A projection. W_UV is on the layer's
            # execution device by the time the weight-loading hook runs.
            device = self.W_UV.device
        elif self._needs_hybrid_kv_workspace():
            assert self.kv_a_layernorm is not None
            device = self.kv_a_layernorm.weight.device
        else:
            return
        capacity = max(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            max(self.vllm_config.compilation_config.cudagraph_capture_sizes or [0]),
        )
        block_size = self.vllm_config.cache_config.block_size
        shape = (cdiv(capacity, block_size), block_size, self.num_kv_heads)
        self._strided_kv_workspace = (
            torch.empty((*shape, self.kv_lora_rank), dtype=self.dtype, device=device),
            torch.empty((*shape, self.qk_rope_head_dim), dtype=self.dtype, device=device),
            torch.arange(capacity, dtype=torch.int64, device=device),
        )

    def _exec_strided_kv_writer(self, kv_no_split, cos, sin, kv_cache, slots):
        """Normalize/rotate only current rows, then scatter into the original views."""
        workspace = self._strided_kv_workspace
        if workspace is None:
            raise RuntimeError("Strided MLA KV workspace must be prepared before KV cache sizing.")
        nope, rope, indices = workspace
        num_tokens = kv_no_split.shape[0]
        if num_tokens > indices.numel():
            raise RuntimeError("Strided MLA KV input exceeds the profiled workspace capacity.")
        if num_tokens == 0:
            return rope.flatten(0, 1)[:0], nope.flatten(0, 1)[:0]
        self._validate_mla_cache_layout(kv_cache)
        assert self.kv_a_layernorm is not None
        blocks = cdiv(num_tokens, nope.shape[1])
        torch_npu.npu_kv_rmsnorm_rope_cache(
            kv_no_split.view(num_tokens, self.num_kv_heads, 1, self.kv_lora_rank + self.qk_rope_head_dim),
            self.kv_a_layernorm.weight,
            cos,
            sin,
            indices[:num_tokens],
            rope[:blocks],
            nope[:blocks],
            epsilon=self.kv_a_layernorm.variance_epsilon,
            cache_mode="PA",
            is_output_kv=False,
        )
        current_nope = nope.flatten(0, 1)[:num_tokens]
        current_rope = rope.flatten(0, 1)[:num_tokens]
        DeviceOperator.reshape_and_cache(
            key=current_nope,
            value=current_rope,
            key_cache=kv_cache[0],
            value_cache=kv_cache[1],
            slot_mapping=slots,
        )
        return current_rope, current_nope

    def _exec_quant_flashmla_kv_writer(
        self, kv_no_split, cos, sin, kv_cache, slots, *, return_bf16_kv=False, return_quantized_current=False
    ):
        """Quantize into dense staging pages, then scatter into fused FP8 pages.

        ``npu_kv_rmsnorm_rope_cache`` may materialize its non-contiguous cache
        outputs. QuantFlashMLA exposes NoPE/RoPE as slices of one 576-wide page,
        so write dense temporary pages first and use the cache scatter operator
        for the persistent token-interleaved layout.
        """
        buffers = self._flashmla_writer_buffers
        if buffers is None:
            raise RuntimeError("QuantFlashMLA KV writer workspace was not prepared during weight loading")
        nope, rope, indices = buffers
        num_tokens = kv_no_split.shape[0]
        if num_tokens > indices.numel():
            raise RuntimeError("QuantFlashMLA KV input exceeds the profiled writer capacity")
        if num_tokens == 0:
            current_rope, current_nope = rope.flatten(0, 1)[:0], nope.flatten(0, 1)[:0]
            if return_bf16_kv:
                return current_rope.to(kv_no_split.dtype), current_nope.to(kv_no_split.dtype)
            return current_rope, current_nope
        self._validate_mla_cache_layout(kv_cache)
        scales = self._quant_flashmla_writer_scales
        if scales is None:
            raise RuntimeError("QuantFlashMLA writer scales were not prepared during weight loading")
        rope_scale, latent_scale = scales
        assert self.kv_a_layernorm is not None
        blocks = cdiv(num_tokens, nope.shape[1])
        _, _, current_rope, current_nope = torch_npu.npu_kv_rmsnorm_rope_cache(
            kv_no_split.view(num_tokens, self.num_kv_heads, 1, self.kv_lora_rank + self.qk_rope_head_dim),
            self.kv_a_layernorm.weight,
            cos,
            sin,
            indices[:num_tokens],
            rope[:blocks],
            nope[:blocks],
            k_rope_scale=rope_scale,
            c_kv_scale=latent_scale,
            epsilon=self.kv_a_layernorm.variance_epsilon,
            cache_mode="PA",
            is_output_kv=return_bf16_kv,
        )
        # is_output_kv returns unquantized BF16 tensors for prefill. Only
        # the dense staging caches contain the scaled FP8 values to persist.
        DeviceOperator.reshape_and_cache(
            key=nope.flatten(0, 1)[:num_tokens],
            value=rope.flatten(0, 1)[:num_tokens],
            key_cache=kv_cache[0],
            value_cache=kv_cache[1],
            slot_mapping=slots,
        )
        if return_quantized_current:
            # DCP's replicated current cache must consume the same FP8 rows
            # as the persistent history cache, including rank-unowned slots.
            return rope.flatten(0, 1)[:num_tokens], nope.flatten(0, 1)[:num_tokens]
        return current_rope, current_nope

    def _prepare_prolog_v3_weights(self) -> dict[str, Any]:
        """Return the cached private PROLOG_V3 projection weights.

        The cache is intentionally stable after the first call: ACL graphs may
        capture these tensor addresses.  Weight reloads refresh it in place
        through ``_refresh_prolog_v3_weights``.
        """
        prepared = getattr(self, "_prolog_v3_weights", None)
        if prepared is not None:
            return prepared
        prepared = self._build_prolog_v3_weights()
        self._prolog_v3_weights = prepared
        return prepared

    def _build_prolog_v3_weights(self) -> dict[str, Any]:
        """Build private PROLOG_V3 weights without changing native projections.

        Both DSpark context writes and the strided-cache MLA path need the
        operator's projection layout while the original linear modules remain
        available for their regular forward paths.
        """
        assert self.fused_qkv_a_proj is not None, "PROLOG_V3 requires fused_qkv_a_proj"
        assert self.q_proj is not None, "PROLOG_V3 requires q_proj"
        assert self.q_lora_rank is not None, "PROLOG_V3 requires q_lora_rank"
        assert self.q_a_layernorm is not None, "PROLOG_V3 requires q_a_layernorm"
        assert self.kv_a_layernorm is not None, "PROLOG_V3 requires kv_a_layernorm"
        # Bound the KV-A slice when Kimi-K3 fused its output gate into the
        # projection; the gate shard must not leak into the PROLOG_V3 weights.
        kv_end = self._fused_qkv_a_kv_end
        if getattr(self.q_proj, "_chunk_size", 0):
            raise RuntimeError("PROLOG_V3 does not support chunked q_proj weights.")

        quant_method = self._get_context_prolog_quant_method(self.fused_qkv_a_proj)
        quant_type = type(quant_method) if quant_method is not None else None
        if quant_type is not None and quant_type not in (
            AscendW8A8LinearMethod,
            AscendW8A8DynamicLinearMethod,
            AscendW8A8MXFP8DynamicLinearMethod,
        ):
            raise RuntimeError(
                "PROLOG_V3 supports native, W8A8, W8A8Dynamic, and "
                f"W8A8MXFP8Dynamic projections, got {quant_type.__name__}."
            )

        # MLAPO and FA-quant already prepare the exact PROLOG_V3 weight layout.
        # Reuse it when present: some PD decode configurations free the source
        # linear weights after this preparation to save NPU memory.
        existing_weights = (
            getattr(self, "weight_dq", None),
            getattr(self, "weight_dkv_kr", None),
            getattr(self, "weight_uq_qr", None),
        )
        if all(weight is not None for weight in existing_weights):
            prepared = {
                "quant_type": quant_type,
                "weight_dq": self.weight_dq,
                "weight_dkv_kr": self.weight_dkv_kr,
                "weight_uq_qr": self.weight_uq_qr,
                "weight_uk": self.mlapo_W_UK_T,
                "num_heads": self.mlapo_num_heads,
            }
            if quant_type is not None:
                prepared.update(
                    dequant_scale_w_dq=self.dequant_scale_w_dq,
                    dequant_scale_w_dkv_kr=self.dequant_scale_w_dkv_kr,
                    dequant_scale_w_uq_qr=self.dequant_scale_w_uq_qr,
                )
            return prepared

        fused_weight = self.fused_qkv_a_proj.weight.data
        weight_uq_qr = self.q_proj.weight.data
        weight_uk = self.mlapo_W_UK_T
        if getattr(self, "use_pcp", False) and quant_type is AscendW8A8LinearMethod:
            # The A5 cannot clone an INT8 view in an internal format. Split
            # the logical ND matrix first and pack each component independently.
            if is_internal_npu_format(fused_weight):
                fused_weight = torch_npu.npu_format_cast(fused_weight, ACL_FORMAT_FRACTAL_ND)
            if is_internal_npu_format(weight_uq_qr):
                weight_uq_qr = torch_npu.npu_format_cast(weight_uq_qr, ACL_FORMAT_FRACTAL_ND)
        prolog_num_heads = getattr(self, "num_heads", weight_uk.shape[0])
        if quant_type is None:
            # Native Linear stores [out, in], while PROLOG_V3 consumes [in, out].
            fused_weight = fused_weight.T
            weight_uq_qr = weight_uq_qr.T
            if getattr(self, "head_padding", 0) > 0:
                weight_uq_qr = weight_uq_qr.view(
                    self.q_lora_rank,
                    self.num_heads,
                    self.qk_head_dim,
                )
                weight_uq_qr = F.pad(weight_uq_qr, (0, 0, 0, self.head_padding))
                # NZ conversion needs a materialized 2-D matrix rather than
                # a view retaining the padded 3-D base storage layout.
                weight_uq_qr = weight_uq_qr.view(
                    self.q_lora_rank,
                    self.num_heads_padded * self.qk_head_dim,
                ).clone()
                if weight_uk.shape[0] == self.num_heads:
                    weight_uk = F.pad(weight_uk, (0, 0, 0, 0, 0, self.head_padding))
                prolog_num_heads = self.num_heads_padded

        prepared = {
            "quant_type": quant_type,
            "weight_dq": torch_npu.npu_format_cast(
                fused_weight[..., : self.q_lora_rank].contiguous(), ACL_FORMAT_FRACTAL_NZ
            ),
            "weight_dkv_kr": torch_npu.npu_format_cast(
                fused_weight[..., self.q_lora_rank : kv_end].contiguous(), ACL_FORMAT_FRACTAL_NZ
            ),
            "weight_uq_qr": torch_npu.npu_format_cast(weight_uq_qr.contiguous(), ACL_FORMAT_FRACTAL_NZ),
            "weight_uk": weight_uk.contiguous(),
            "num_heads": prolog_num_heads,
        }

        if quant_type in (AscendW8A8LinearMethod, AscendW8A8DynamicLinearMethod):
            # W8A8 and W8A8_DYNAMIC both keep per-channel scales as 1-D
            # tensors after weight processing. A5's FP8-attention capability
            # does not change this INT8 scheme's scale layout.
            fused_scale = self.fused_qkv_a_proj.weight_scale.to(torch.float).unsqueeze(0)  # type: ignore[union-attr]
            uq_scale = self.q_proj.weight_scale.data.to(torch.float).unsqueeze(0)
            prepared.update(
                dequant_scale_w_dq=fused_scale[..., : self.q_lora_rank],
                dequant_scale_w_dkv_kr=fused_scale[..., self.q_lora_rank : kv_end],
                dequant_scale_w_uq_qr=uq_scale,
            )
        elif quant_type is AscendW8A8MXFP8DynamicLinearMethod:
            fused_scale = self.fused_qkv_a_proj.weight_scale.transpose(0, 1)  # type: ignore[union-attr]
            fused_scale = fused_scale.reshape(-1, fused_scale.shape[1] * fused_scale.shape[2])
            uq_scale = self.q_proj.weight_scale.data.transpose(0, 1)  # type: ignore[union-attr]
            uq_scale = uq_scale.reshape(-1, uq_scale.shape[1] * uq_scale.shape[2])
            prepared.update(
                dequant_scale_w_dq=fused_scale[: self.q_lora_rank, ...],
                dequant_scale_w_dkv_kr=fused_scale[self.q_lora_rank : kv_end, ...],
                dequant_scale_w_uq_qr=uq_scale,
            )

        return prepared

    def _refresh_prolog_v3_weights(self) -> None:
        """Refresh cached PROLOG_V3 projections after a weight reload.

        The existing dictionary and tensors are retained so ACL graphs capture
        stable addresses.  The rebuilt values are copied into those tensors;
        incompatible geometry is rejected instead of silently rebinding a
        graph-visible buffer.
        """
        current = getattr(self, "_prolog_v3_weights", None)
        if current is None:
            return

        try:
            refreshed = self._build_prolog_v3_weights()
            self._copy_prolog_v3_weights(current, refreshed)
        finally:
            # Keep the graph-visible dictionary even if rebuilding or copying
            # fails.  A failed reload must not leave the runtime without its
            # previously captured projection buffers.
            self._prolog_v3_weights = current

    @staticmethod
    def _copy_prolog_v3_weights(current: dict[str, Any], refreshed: dict[str, Any]) -> None:
        """Copy rebuilt PROLOG_V3 values into graph-visible buffers."""
        if current.keys() != refreshed.keys():
            raise RuntimeError(
                "PROLOG_V3 weight fields changed after graph capture; "
                f"captured={sorted(current)} refreshed={sorted(refreshed)}."
            )
        for key in ("quant_type", "num_heads"):
            if current[key] != refreshed[key]:
                raise RuntimeError(
                    f"PROLOG_V3 {key} changed after graph capture: "
                    f"{current[key]!r} -> {refreshed[key]!r}. Recapture the graph."
                )

        for key, old_value in current.items():
            new_value = refreshed[key]
            if not isinstance(old_value, torch.Tensor):
                current[key] = new_value
                continue
            if (
                not isinstance(new_value, torch.Tensor)
                or old_value.shape != new_value.shape
                or old_value.dtype != new_value.dtype
                or old_value.device != new_value.device
            ):
                raise RuntimeError(
                    f"PROLOG_V3 tensor {key!r} changed after graph capture: "
                    f"captured={old_value.shape}/{old_value.dtype}/{old_value.device}, "
                    f"refreshed={getattr(new_value, 'shape', None)}/"
                    f"{getattr(new_value, 'dtype', None)}/{getattr(new_value, 'device', None)}."
                )
            if old_value.data_ptr() != new_value.data_ptr():
                old_value.copy_(new_value)

    def _validate_mla_cache_layout(self, kv_cache: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Validate component-major MLA views or slices of a token-interleaved MLA page."""
        nope_cache, rope_cache = kv_cache
        if nope_cache.dim() != 4 or rope_cache.dim() != 4:
            raise RuntimeError(
                f"MLA KV caches must be 4-D, got nope={tuple(nope_cache.shape)} and rope={tuple(rope_cache.shape)}."
            )
        if self.num_kv_heads != 1 or nope_cache.shape[2] != 1 or rope_cache.shape[2] != 1:
            raise RuntimeError("MLA KV cache layout requires one KV head.")
        if nope_cache.shape[-1] != self.kv_lora_rank or rope_cache.shape[-1] != self.qk_rope_head_dim:
            raise RuntimeError(
                "MLA KV cache dimensions do not match MLA geometry: "
                f"nope={tuple(nope_cache.shape)}, rope={tuple(rope_cache.shape)}, "
                f"kv_lora_rank={self.kv_lora_rank}, rope_dim={self.qk_rope_head_dim}."
            )
        if nope_cache.shape[:2] != rope_cache.shape[:2] or nope_cache.stride(0) != rope_cache.stride(0):
            raise RuntimeError(
                "MLA KV caches must share block geometry: "
                f"nope shape={tuple(nope_cache.shape)} stride={tuple(nope_cache.stride())}, "
                f"rope shape={tuple(rope_cache.shape)} stride={tuple(rope_cache.stride())}."
            )

        if self._is_token_fused_mla_cache(nope_cache, rope_cache):
            return

        # Component-major pages can have a padded block stride.
        for name, cache in (("NoPE", nope_cache), ("RoPE", rope_cache)):
            if cache.stride(3) != 1:
                raise RuntimeError(f"Component-major MLA {name} cache must have a contiguous last axis.")
            if cache.stride(2) != cache.shape[3]:
                raise RuntimeError(f"Component-major MLA {name} cache must have a contiguous head axis.")
            if cache.stride(1) != cache.shape[2] * cache.stride(2):
                raise RuntimeError(f"Component-major MLA {name} cache must have a contiguous token axis.")

    def _is_token_fused_mla_cache(self, nope_cache: torch.Tensor, rope_cache: torch.Tensor) -> bool:
        fused_dim = self.kv_lora_rank + self.qk_rope_head_dim
        return (
            nope_cache.untyped_storage().data_ptr() == rope_cache.untyped_storage().data_ptr()
            and rope_cache.storage_offset() - nope_cache.storage_offset() == self.kv_lora_rank
            and nope_cache.stride(3) == rope_cache.stride(3) == 1
            and nope_cache.stride(2) == rope_cache.stride(2) == fused_dim
            and nope_cache.stride(1) == rope_cache.stride(1) == fused_dim
        )

    def _cache_requires_prolog_v3_writer(self, kv_cache: tuple[torch.Tensor, ...] | torch.Tensor) -> bool:
        """Whether the legacy RMSNorm/RoPE cache writer is unsafe for this cache.

        ``aclnnKvRmsNormRopeCache`` marks its cache references ``AutoContiguous``.
        Component-major and token-fused MLA pages are intentionally strided, so
        routing them through that operator materializes a large contiguous copy.
        PROLOG_V3 marks the same references ``IgnoreContiguous`` and is the
        supported writer on A2/A3/A5.
        """
        if not self.supports_prolog_v3_writer():
            return False
        if not isinstance(kv_cache, tuple) or len(kv_cache) != 2:
            return False
        nope_cache, rope_cache = kv_cache
        if nope_cache.is_contiguous() and rope_cache.is_contiguous():
            return False
        try:
            self._validate_mla_cache_layout(kv_cache)
        except RuntimeError:
            return False
        return True

    @staticmethod
    def _flatten_prolog_rope_table(table: torch.Tensor, num_tokens: int) -> torch.Tensor:
        if table.dim() < 2:
            raise RuntimeError(f"PROLOG_V3 rope table must be at least 2-D, got shape={tuple(table.shape)}.")
        table = table.reshape(-1, table.shape[-1])
        if table.shape[0] != num_tokens:
            raise RuntimeError(f"PROLOG_V3 rope table length mismatch: table={table.shape[0]}, tokens={num_tokens}.")
        return table.contiguous()

    def _prepare_prolog_v3_token(self, token_x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any]]:
        weights = self._prepare_prolog_v3_weights()
        quant_type = weights["quant_type"]
        token_x = token_x.contiguous()
        branch: dict[str, Any] = {
            "dequant_scale_x": None,
            "dequant_scale_w_dq": None,
            "dequant_scale_w_uq_qr": None,
            "dequant_scale_w_dkv_kr": None,
            "weight_quant_mode": 0,
        }
        if quant_type in (AscendW8A8LinearMethod, AscendW8A8DynamicLinearMethod):
            token_x, dequant_scale_x = torch_npu.npu_dynamic_quant(token_x)
            branch.update(
                dequant_scale_x=dequant_scale_x.view(-1, 1),
                dequant_scale_w_dq=weights["dequant_scale_w_dq"],
                dequant_scale_w_uq_qr=weights["dequant_scale_w_uq_qr"],
                dequant_scale_w_dkv_kr=weights["dequant_scale_w_dkv_kr"],
                weight_quant_mode=2,
            )
        elif quant_type is AscendW8A8MXFP8DynamicLinearMethod:
            token_x, dynamic_scale = torch_npu.npu_dynamic_mx_quant(token_x, dst_type=torch.float8_e4m3fn)
            branch.update(
                dequant_scale_x=dynamic_scale.reshape(token_x.shape[0], -1).view(torch.float8_e8m0fnu),
                dequant_scale_w_dq=weights["dequant_scale_w_dq"].view(torch.float8_e8m0fnu),
                dequant_scale_w_uq_qr=weights["dequant_scale_w_uq_qr"].view(torch.float8_e8m0fnu),
                dequant_scale_w_dkv_kr=weights["dequant_scale_w_dkv_kr"].view(torch.float8_e8m0fnu),
                weight_quant_mode=3,
            )
        return token_x, branch, weights

    def _run_prolog_v3(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        slots: torch.Tensor,
        *,
        quantize_query: bool,
        quantize_kv: bool | None = None,
    ):
        if cos is None or sin is None:
            raise RuntimeError("PROLOG_V3 MLA preprocessing requires cos/sin tables.")
        assert self.q_a_layernorm is not None
        assert self.kv_a_layernorm is not None
        num_tokens = hidden_states.shape[0]
        token_x, branch, weights = self._prepare_prolog_v3_token(hidden_states)
        rope_sin = self._flatten_prolog_rope_table(sin, num_tokens)
        rope_cos = self._flatten_prolog_rope_table(cos, num_tokens)
        writer_cache, writer_slots, scatter_history = self._prolog_v3_writer_workspace(num_tokens, kv_cache, slots)
        if quantize_kv is None:
            quantize_kv = self.fa_quant_layer
        outputs = torch_npu.npu_mla_prolog_v3(
            token_x=token_x,
            weight_dq=weights["weight_dq"],
            weight_uq_qr=weights["weight_uq_qr"],
            weight_uk=weights["weight_uk"],
            weight_dkv_kr=weights["weight_dkv_kr"],
            rmsnorm_gamma_cq=self.q_a_layernorm.weight.data,
            rmsnorm_gamma_ckv=self.kv_a_layernorm.weight.data,
            rope_sin=rope_sin,
            rope_cos=rope_cos,
            kv_cache=writer_cache[0],
            kr_cache=writer_cache[1],
            cache_index=writer_slots.view(-1).to(torch.int64).contiguous(),
            rmsnorm_epsilon_cq=self.q_a_layernorm.variance_epsilon,
            rmsnorm_epsilon_ckv=self.kv_a_layernorm.variance_epsilon,
            cache_mode="PA_BSND",
            query_norm_flag=False,
            query_quant_mode=1 if (quantize_query and self.fa_quant_layer) else 0,
            kv_cache_quant_mode=int(quantize_kv),
            ckvkr_repo_mode=0,
            quant_scale_repo_mode=0,
            # PROLOG quantization tiles are independent of KV cache page size.
            tile_size=128,
            quant_scale_ckv=(
                (self.fak_descale_reciprocal if self.support_fp8_attention else self.quant_kscale[:, :1])
                if quantize_kv
                else None
            ),
            **branch,
        )
        if scatter_history:
            # Keep this integration's dense writer workspace until token-fused
            # component view strides are verified with the deployed PROLOG version.
            # Scatter with the original slots into rank-owned history; this
            # workspace is not the complete current KV.
            DeviceOperator.reshape_and_cache(
                key=writer_cache[0].flatten(0, 1)[:num_tokens],
                value=writer_cache[1].flatten(0, 1)[:num_tokens],
                key_cache=kv_cache[0],
                value_cache=kv_cache[1],
                slot_mapping=slots,
            )
        return outputs

    def _unpack_prolog_decode_q(self, q_nope, q_rope, num_tokens):
        heads = self._prolog_v3_weights["num_heads"]
        q_nope = q_nope.view(num_tokens, heads, self.kv_lora_rank)
        q_rope = q_rope.view(num_tokens, heads, self.qk_rope_head_dim)
        if heads > self.num_heads:
            q_nope = q_nope[:, : self.num_heads]
            q_rope = q_rope[:, : self.num_heads]
        return q_nope, q_rope

    def _preprocess_quant_flashmla_with_prolog(self, hidden_states, kv_cache, attn_metadata, workspace):
        """Fuse the BF16 projection and RoPE, then encode the Q and KV for C8."""
        scales = self._quant_flashmla_writer_scales
        assert scales is not None
        assert self.layer_name is not None
        self._validate_mla_cache_layout(kv_cache)
        wait_for_kv_layer_from_connector(self.layer_name)
        if self.layerwise_kv_cache_hook is not None:
            self.layerwise_kv_cache_hook.wait_for_layer(self.layer_name)

        num_tokens = attn_metadata.num_decode_tokens
        nope, rope, slots = workspace
        pages = cdiv(num_tokens, nope.shape[1])
        q_nope, q_rope, *_ = self._run_prolog_v3(
            hidden_states[:num_tokens],
            attn_metadata.decode.cos,
            attn_metadata.decode.sin,
            (nope[:pages], rope[:pages]),
            slots[:num_tokens],
            quantize_query=False,
            quantize_kv=False,
        )
        q_nope, q_rope = self._unpack_prolog_decode_q(q_nope, q_rope, num_tokens)
        if self.use_dcp:
            # Gather the rotated heads before quantization so each history head
            # and its descale follow the same ordering as the split DCP attention.
            q_nope, q_rope = self.reorg_decode_q(q_nope, q_rope)
        packed_query, q_descale = _quantize_flashmla_query(q_nope, q_rope, self.fak_descale_float)

        # PROLOG already normalized and rotated the BF16 KV in staging.
        rope_scale, latent_scale = scales
        current_nope = _quantize_flashmla_kv_rows(nope, num_tokens, latent_scale)
        current_rope = _quantize_flashmla_kv_rows(rope, num_tokens, rope_scale)
        DeviceOperator.reshape_and_cache(
            key=current_nope,
            value=current_rope,
            key_cache=kv_cache[0],
            value_cache=kv_cache[1],
            slot_mapping=attn_metadata.external_flashmla.slots,
        )
        notify_kv_cache_written(self.layer_name)
        if self.use_dcp:
            # The history cache only owns this rank's slots. Causal current
            # attention consumes the entire quantized chunk, including non-owned rows.
            q_nope, q_rope = packed_query.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
            return DecodeMLAPreprocessResult(
                ql_nope=q_nope,
                q_pe=q_rope,
                dequant_scale_q_nope=q_descale,
                current_k_nope=current_nope,
                current_k_pe=current_rope,
            )
        return DecodeMLAPreprocessResult(packed_query=packed_query, dequant_scale_q_nope=q_descale)

    @staticmethod
    def _gather_current_kv_from_cache(
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the current token KV rows back from a strided paged cache."""
        packed = load_mla_cache_rows_by_slots(kv_cache[0], kv_cache[1], slots)
        # Only materialize current rows in the dense TND layout consumers need.
        nope_dim = kv_cache[0].shape[-1]
        nope = packed[:, :nope_dim].contiguous().unsqueeze(1)
        rope = packed[:, nope_dim:].contiguous().unsqueeze(1)
        return nope, rope

    def _get_dcp_current_kv_workspace(
        self,
        num_tokens: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        *,
        prefill: bool = False,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a private full current-KV workspace for one DCP graph phase."""
        attribute = "_dcp_prefill_current_kv_buffers" if prefill else "_dcp_current_kv_buffers"
        dcp_current_kv_buffers = getattr(self, attribute, None)
        assert dcp_current_kv_buffers is not None
        current_nope_cache, current_pe_cache, current_indices = dcp_current_kv_buffers
        assert num_tokens <= current_indices.numel()
        block_size = kv_cache[0].shape[1]
        num_current_blocks = cdiv(num_tokens, block_size)
        current_nope_cache = current_nope_cache[:num_current_blocks]
        current_pe_cache = current_pe_cache[:num_current_blocks]
        return (
            (current_nope_cache, current_pe_cache),
            current_indices[:num_tokens],
            current_nope_cache.flatten(0, 1)[:num_tokens],
            current_pe_cache.flatten(0, 1)[:num_tokens],
        )

    def mla_preprocess_prolog_v3(self, hidden_states, kv_cache, attn_metadata):
        """Use PROLOG_V3 for both decode and prefill MLA preprocessing.

        This path is selected only for strided MLA caches.  It lets PROLOG_V3
        own Q projection, KV RMSNorm, RoPE, and the cache write, avoiding the
        ``AutoContiguous`` copy in ``aclnnKvRmsNormRopeCache``.  DCP keeps the
        complete current chunk in a private workspace and scatters only its
        rank-owned rows into the strided history cache.
        """
        num_decode_tokens = attn_metadata.num_decode_tokens
        num_actual_tokens = attn_metadata.num_actual_tokens
        decode_requires_current_kv = self._decode_requires_current_kv(attn_metadata)
        prefill_requires_current_kv = self._prefill_requires_current_kv(attn_metadata)
        decode_result = None
        prefill_result = None
        assert self.layer_name is not None

        # PROLOG_V3 writes decode KV before its prefill sub-branch. Consume the
        # connector load once before either sub-branch can access the cache.
        wait_for_kv_layer_from_connector(self.layer_name)
        if self.layerwise_kv_cache_hook is not None:
            self.layerwise_kv_cache_hook.wait_for_layer(self.layer_name)

        if num_decode_tokens > 0:
            flash = attn_metadata.external_flashmla
            history_slots = flash.slots if flash is not None else attn_metadata.slot_mapping[:num_decode_tokens]
            current_k_nope = current_k_pe = None
            if decode_requires_current_kv:
                # DCP split attention needs the complete current chunk while the
                # paged cache keeps only this rank's history rows. Write the
                # current chunk to stable private buffers first, then scatter the
                # rank-owned rows into the strided history cache.
                prolog_cache, prolog_slots, current_k_nope, current_k_pe = self._get_dcp_current_kv_workspace(
                    num_decode_tokens, kv_cache
                )
            else:
                prolog_cache = kv_cache
                prolog_slots = history_slots

            prolog_outputs = self._run_prolog_v3(
                hidden_states[:num_decode_tokens],
                attn_metadata.decode.cos,
                attn_metadata.decode.sin,
                prolog_cache,
                prolog_slots,
                quantize_query=True,
            )
            decode_q_nope, decode_q_pe, decode_dequant_scale = prolog_outputs[:3]
            decode_q_nope, decode_q_pe = self._unpack_prolog_decode_q(decode_q_nope, decode_q_pe, num_decode_tokens)
            decode_q_nope, decode_q_pe = self.reorg_decode_q(decode_q_nope, decode_q_pe)
            if decode_requires_current_kv:
                DeviceOperator.reshape_and_cache(
                    key=current_k_nope,
                    value=current_k_pe,
                    key_cache=kv_cache[0],
                    value_cache=kv_cache[1],
                    slot_mapping=history_slots,
                )
            decode_result = DecodeMLAPreprocessResult(
                decode_q_nope,
                decode_q_pe,
                kv_cache[0],
                kv_cache[1],
                dequant_scale_q_nope=decode_dequant_scale,
                current_k_nope=current_k_nope,
                current_k_pe=current_k_pe,
            )

        if num_actual_tokens > num_decode_tokens:
            if attn_metadata.prefill is None or attn_metadata.prefill.cos is None or attn_metadata.prefill.sin is None:
                raise RuntimeError("PROLOG_V3 prefill requires prefill cos/sin tables.")
            prefill_slots = attn_metadata.slot_mapping[num_decode_tokens:num_actual_tokens]
            num_prefill_tokens = num_actual_tokens - num_decode_tokens
            # Metadata can include graph padding beyond the actual prefill rows.
            prefill_cos = attn_metadata.prefill.cos[:num_prefill_tokens]
            prefill_sin = attn_metadata.prefill.sin[:num_prefill_tokens]

            # PROLOG_V3 returns the MLAPO-absorbed query (latent dimension).
            # The prefill attention kernel below consumes the unabsorbed query
            # (qk_nope_head_dim), so keep the original query projection here.
            assert self.fused_qkv_a_proj is not None
            assert self.q_a_layernorm is not None
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            q_c, _ = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            q_c = self.q_a_layernorm(q_c)
            prefill_q_c = q_c[num_decode_tokens:num_actual_tokens]
            prefill_q = self.q_proj(prefill_q_c)[0].view(-1, self.num_heads, self.qk_head_dim)
            prefill_q_nope = prefill_q[..., : self.qk_nope_head_dim]
            prefill_q_pe = prefill_q[..., self.qk_nope_head_dim :]
            prefill_q_pe = self.rope_single(
                prefill_q_pe,
                prefill_cos,
                prefill_sin,
            )

            if prefill_requires_current_kv:
                # DCP slot mappings use -1 for real current rows owned by
                # another rank. Keep the complete chunk in the private
                # workspace, then scatter only this rank's owned rows.
                (
                    prolog_cache,
                    prolog_slots,
                    prefill_current_k_nope,
                    prefill_current_k_pe,
                ) = self._get_dcp_current_kv_workspace(num_prefill_tokens, kv_cache, prefill=True)
            else:
                prolog_cache = kv_cache
                prolog_slots = prefill_slots

            prolog_outputs = self._run_prolog_v3(
                hidden_states[num_decode_tokens:num_actual_tokens],
                prefill_cos,
                prefill_sin,
                prolog_cache,
                prolog_slots,
                quantize_query=False,
            )

            if prefill_requires_current_kv:
                DeviceOperator.reshape_and_cache(
                    key=prefill_current_k_nope,
                    value=prefill_current_k_pe,
                    key_cache=kv_cache[0],
                    value_cache=kv_cache[1],
                    slot_mapping=prefill_slots,
                )
            else:
                prefill_current_k_nope, prefill_current_k_pe = self._gather_current_kv_from_cache(
                    kv_cache, prefill_slots
                )
            if self.fa_quant_layer and self.support_fp8_attention:
                prefill_current_k_nope = torch.mul(
                    prefill_current_k_nope.to(self.fak_descale_float.dtype), self.fak_descale_float
                ).to(prefill_current_k_nope.dtype)
            projected = self.kv_b_proj(prefill_current_k_nope.reshape(-1, self.kv_lora_rank))[0]
            projected = projected.view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            prefill_k_nope, prefill_value = projected.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            prefill_k_pe = prefill_current_k_pe.view(-1, self.num_kv_heads, self.qk_rope_head_dim).expand(
                (*prefill_k_nope.shape[:-1], -1)
            )
            prefill_result = PrefillMLAPreprocessResult(
                prefill_q_nope,
                prefill_q_pe,
                prefill_k_nope,
                prefill_k_pe,
                prefill_value,
            )

        if num_decode_tokens > 0 or num_actual_tokens > num_decode_tokens:
            notify_kv_cache_written(self.layer_name)
        return decode_result, prefill_result

    def exec_context_kv_prolog_v3(
        self,
        context_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        slots: torch.Tensor,
    ) -> None:
        """Write DSpark context KV through the stride-aware PROLOG_V3 operator.

        ``aclnnKvRmsNormRopeCache`` marks both cache references
        ``AutoContiguous``.  PROLOG_V3 instead marks them
        ``IgnoreContiguous``. External token-interleaved caches are written
        through the bounded dense workspace and scattered back in place.
        """
        if not hasattr(torch_npu, "npu_mla_prolog_v3"):
            raise RuntimeError("CANN does not expose npu_mla_prolog_v3 for DSpark context KV writes.")
        if not self.use_mla_rope:
            raise RuntimeError("DSpark PROLOG_V3 context writes require an MLA RoPE draft.")
        if self.fa_quant_layer:
            raise RuntimeError("DSpark PROLOG_V3 context writes do not support FA-quant caches yet.")
        if context_states.shape[0] != slots.numel():
            raise RuntimeError(
                "PROLOG_V3 DSpark context requires one cache index per token, "
                f"got context={context_states.shape[0]} and slots={slots.numel()}."
            )
        if cos is None or sin is None:
            raise RuntimeError("PROLOG_V3 DSpark context writes require cos/sin.")

        self._validate_mla_cache_layout(kv_cache)
        # Query outputs are intentionally ignored: DSpark only needs the
        # context KV side effect from the stride-aware writer.
        self._run_prolog_v3(
            context_states,
            cos,
            sin,
            kv_cache,
            slots,
            quantize_query=False,
        )

    def exec_kv_prefill(
        self,
        kv_no_split: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple,
        slots: torch.Tensor,
        *,
        attn_metadata: AscendMLAMetadata | None = None,
        is_draft_context: bool = False,
        return_bf16_kv: bool = True,
    ):
        pcp_local_range = None
        if attn_metadata is not None and attn_metadata.pcp_partitioned:
            # Gather before any RoPE-specific writer. use_mla_rope=False used
            # to return first and store rank-local KV with the expanded slots.
            # Inputs cover this rank's padded tokens after its replicated rows
            # (none when decode is sharded); every rank writes the same
            # gathered KV to its cache.
            pcp_group = get_pcp_group()
            local_num_input_tokens = attn_metadata.slot_mapping.numel() // pcp_group.world_size
            num_replicated_tokens = get_pcp_num_replicated_tokens(
                attn_metadata.num_decode_tokens, self.is_pcp_decode_sharded
            )
            local_capacity = local_num_input_tokens - num_replicated_tokens
            # Layers without RoPE have no prefill cos/sin buffers, including
            # on ranks that only contribute padding to this gather.
            inputs = (kv_no_split, cos, sin) if self.use_mla_rope else (kv_no_split,)
            if any(t is None or t.shape[0] != local_capacity for t in inputs):
                raise RuntimeError(
                    "PCP MLA KV input length mismatch: "
                    f"kv={kv_no_split.shape[0]}, "
                    f"cos={None if cos is None else cos.shape[0]}, "
                    f"sin={None if sin is None else sin.shape[0]}, "
                    f"expected={local_capacity}."
                )

            rank_slot_mappings = attn_metadata.slot_mapping.view(pcp_group.world_size, local_num_input_tokens)
            gathered, slots = _gather_prefill_cache_inputs(
                inputs,
                rank_slot_mappings[:, num_replicated_tokens:].flatten(),
                num_decode_tokens=0,
            )
            kv_no_split = gathered[0]
            if self.use_mla_rope:
                cos, sin = gathered[1:]
            local_start = pcp_group.rank_in_group * local_capacity
            pcp_local_range = (local_start, local_start + attn_metadata.num_actual_tokens - num_replicated_tokens)

        if not self.use_mla_rope:
            k_pe, k_nope = self._exec_kv_no_rope(kv_no_split, kv_cache, slots)
        elif self.use_quant_flashmla and any(not cache.is_contiguous() for cache in kv_cache):
            k_pe, k_nope = self._exec_quant_flashmla_kv_writer(
                kv_no_split, cos, sin, kv_cache, slots, return_bf16_kv=return_bf16_kv
            )
        elif self._should_use_strided_kv_writer(kv_cache, slots, kv_no_split.shape[0], allow_flashmla=is_draft_context):
            k_pe, k_nope = self._exec_strided_kv_writer(kv_no_split, cos, sin, kv_cache, slots)
        else:
            assert self.kv_a_layernorm is not None
            B = kv_no_split.shape[0]
            N = self.num_kv_heads
            S = 1
            # npu_kv_rmsnorm_rope_cache needs [B, N, S, D]
            kv_no_split = kv_no_split.view(B, N, S, self.kv_lora_rank + self.qk_rope_head_dim)
            if self.qk_rope_head_dim == 0:
                # The PCP gather carries rank padding with slot -1.
                k_pe, k_nope = self._exec_kv_mla_nope(
                    kv_no_split, kv_cache, slots, is_prefill=True, skip_padding_slots=pcp_local_range is not None
                )
            else:
                cache_mode = "PA"
                c_kv_scale = None
                if self.support_fp8_attention and self.fa_quant_layer:
                    c_kv_scale = self.fak_descale_reciprocal
                _, _, k_pe, k_nope = torch_npu.npu_kv_rmsnorm_rope_cache(
                    kv_no_split,
                    self.kv_a_layernorm.weight,  # type: ignore[union-attr]
                    cos,
                    sin,
                    slots.to(torch.int64),
                    kv_cache[1],
                    kv_cache[0],
                    c_kv_scale=c_kv_scale,
                    epsilon=self.kv_a_layernorm.variance_epsilon,  # type: ignore[union-attr]
                    cache_mode=cache_mode,
                    is_output_kv=True,
                )
        if pcp_local_range is not None:
            # Due to the fused RMSNorm/RoPE/cache operator, KV normalization is
            # repeated after gather; trim outputs back to this rank's real range.
            local_start, local_end = pcp_local_range
            k_pe = k_pe[local_start:local_end]
            k_nope = k_nope[local_start:local_end]
        return k_pe, k_nope

    def rope_single(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_mla_rope:
            return x
        B, N, D = x.shape
        S = 1
        if D == 0:
            return x
        x = x.view(B, N, S, D)
        x = torch_npu.npu_interleave_rope(x, cos, sin)
        return x.view(B, N, D)

    def _forward_decode(
        self,
        decode_preprocess_res: DecodeMLAPreprocessResult,
        block_size: int,
        attn_metadata: AscendMLAMetadata,
    ) -> torch.Tensor:
        raise NotImplementedError("Device-scheduled MLA decode requires a per-group schedule")

    def reorg_decode_q(self, decode_q_nope, decode_q_pe):
        if self.mlapo_num_heads > self.num_heads:
            decode_q_nope = decode_q_nope[:, : self.num_heads]
            decode_q_pe = decode_q_pe[:, : self.num_heads]
        return decode_q_nope, decode_q_pe

    def _forward_external_flashmla(self, preprocessed, fused_cache, metadata):
        raise RuntimeError("FIA received external FlashMLA metadata")

    def mla_preprocess_only_decode(self, hidden_states, kv_cache, attn_metadata):
        from cann_ops_transformer import mla_prolog  # type: ignore[import-not-found,import-untyped]  # noqa: PLC0415

        bsz = attn_metadata.num_decode_tokens
        history_slots = attn_metadata.slot_mapping[:bsz]
        return_current_kv = self._decode_requires_current_kv(attn_metadata)
        if return_current_kv:
            # DCP attention needs every current row, while the paged cache keeps
            # only this rank's history. Use the existing prolog cache outputs for
            # the current chunk, then scatter its rank-owned rows to history.
            assert self._dcp_current_kv_buffers is not None
            current_nope_cache, current_pe_cache, current_indices = self._dcp_current_kv_buffers
            assert bsz <= current_indices.numel()
            block_size = kv_cache[0].shape[1]
            num_blocks = cdiv(bsz, block_size)
            current_nope_cache = current_nope_cache[:num_blocks]
            current_pe_cache = current_pe_cache[:num_blocks]
            decode_k_nope, decode_k_pe = current_nope_cache, current_pe_cache
            cache_index = current_indices[:bsz]
        else:
            # Only the direct prolog needs int64; DCP scatters the original slots.
            cache_index = history_slots.to(torch.int64)
            decode_k_nope, decode_k_pe = kv_cache[0], kv_cache[1]
        hidden_states = hidden_states[:bsz]

        if self.support_fp8_attention:
            if self.mlapo_weight_quant_mode == 0:
                quantized_x = hidden_states
                dequant_scale_x = None
                dequant_scale_w_dq = None
                dequant_scale_w_uq_qr = None
                dequant_scale_w_dkv_kr = None
            else:
                hidden_states = hidden_states.unsqueeze(1)
                quantized_x, dynamic_scale = torch_npu.npu_dynamic_mx_quant(hidden_states, dst_type=torch.float8_e4m3fn)
                dequant_scale_x = dynamic_scale.reshape(quantized_x.shape[0] * quantized_x.shape[1], -1).view(
                    torch.float8_e8m0fnu
                )
                dequant_scale_w_dq = self.dequant_scale_w_dq.view(torch.float8_e8m0fnu)
                dequant_scale_w_uq_qr = self.dequant_scale_w_uq_qr.view(torch.float8_e8m0fnu)
                dequant_scale_w_dkv_kr = self.dequant_scale_w_dkv_kr.view(torch.float8_e8m0fnu)
            if self.use_mla_rope:
                cos_shape = attn_metadata.decode.cos.shape
                rope_shape = (
                    (cos_shape[0], 1, cos_shape[-1]) if quantized_x.dim() == 3 else (cos_shape[0], cos_shape[-1])
                )
                cos = attn_metadata.decode.cos.view(rope_shape)
                sin = attn_metadata.decode.sin.view(rope_shape)
            else:
                cos = None
                sin = None
            cache_index = cache_index.view(bsz, -1) if quantized_x.dim() == 3 else cache_index.view(-1)
            cache_mode = "PA_BSND"
            weight_quant_mode = self.mlapo_weight_quant_mode
            quant_scale_ckv = self.fak_descale_reciprocal if self.fa_quant_layer else None
        else:
            quantized_x, dynamic_scale = torch_npu.npu_dynamic_quant(hidden_states)
            dequant_scale_x = dynamic_scale.view(-1, 1)
            dequant_scale_w_dq = self.dequant_scale_w_dq
            dequant_scale_w_uq_qr = self.dequant_scale_w_uq_qr
            dequant_scale_w_dkv_kr = self.dequant_scale_w_dkv_kr
            if self.use_mla_rope:
                cos_shape = attn_metadata.decode.cos.shape
                cos = attn_metadata.decode.cos.view(cos_shape[0], cos_shape[-1])
                sin = attn_metadata.decode.sin.view(cos_shape[0], cos_shape[-1])
            else:
                cos = None
                sin = None
            cache_mode = "PA_NZ" if self.fa_quant_layer else "PA_BSND"
            weight_quant_mode = 2
            # v3 full-quant uses a per-tensor kv scale; quant_kscale is one scalar
            # broadcast to (1, Hckv), so slice out the single per-tensor value.
            quant_scale_ckv = self.quant_kscale[:, :1] if self.fa_quant_layer else None

        decode_q_nope, decode_q_pe, dequant_scale_q_nope, _, _ = mla_prolog(
            kv_cache=decode_k_nope,
            kr_cache=decode_k_pe,
            token_x=quantized_x,
            weight_dq=self.weight_dq,
            weight_uq_qr=self.weight_uq_qr,
            weight_uk=self.mlapo_W_UK_T,
            weight_dkv_kr=self.weight_dkv_kr,
            rmsnorm_gamma_cq=self.q_a_layernorm.weight.data,  # type: ignore[union-attr]
            rmsnorm_gamma_ckv=self.kv_a_layernorm.weight.data,  # type: ignore[union-attr]
            rope_sin=sin,
            rope_cos=cos,
            cache_index=cache_index,
            dequant_scale_x=dequant_scale_x,
            dequant_scale_w_dq=dequant_scale_w_dq,
            dequant_scale_w_uq_qr=dequant_scale_w_uq_qr,
            dequant_scale_w_dkv_kr=dequant_scale_w_dkv_kr,
            cache_mode=cache_mode,
            query_quant_mode=1 if self.fa_quant_layer else 0,
            weight_quant_mode=weight_quant_mode,
            kv_cache_quant_mode=1 if self.fa_quant_layer else 0,
            quant_scale_ckv=quant_scale_ckv,
        )

        decode_q_nope = decode_q_nope.view(bsz, self.mlapo_num_heads, self.kv_lora_rank)
        decode_q_pe = decode_q_pe.view(bsz, self.mlapo_num_heads, -1)

        decode_q_nope, decode_q_pe = self.reorg_decode_q(decode_q_nope, decode_q_pe)
        current_k_nope = current_k_pe = None
        if return_current_kv:
            current_k_nope = current_nope_cache.flatten(0, 1)[:bsz]
            current_k_pe = current_pe_cache.flatten(0, 1)[:bsz]
            DeviceOperator.reshape_and_cache(
                key=current_k_nope,
                value=current_k_pe,
                key_cache=kv_cache[0],
                value_cache=kv_cache[1],
                slot_mapping=history_slots,
            )
            decode_k_nope, decode_k_pe = kv_cache[0], kv_cache[1]
        decode_preprocess_res = DecodeMLAPreprocessResult(
            decode_q_nope,
            decode_q_pe,
            decode_k_nope,
            decode_k_pe,
            dequant_scale_q_nope=dequant_scale_q_nope,
            current_k_nope=current_k_nope,
            current_k_pe=current_k_pe,
        )
        return decode_preprocess_res, None

    def _get_num_prefill_kv_tokens(
        self,
        attn_metadata: AscendMLAMetadata,
    ) -> int:
        if attn_metadata.pcp_partitioned:
            prefill_metadata = attn_metadata.prefill
            assert prefill_metadata is not None
            local_num_input_tokens = prefill_metadata.pcp_local_num_input_tokens
            assert local_num_input_tokens is not None, "PCP MLA metadata must be finalized before execution."
            # Keep the PCP-padded prefill length so every rank processes the
            # same number of KV tokens; exec_kv_prefill trims gathered outputs.
            return local_num_input_tokens - attn_metadata.num_decode_tokens
        return attn_metadata.num_actual_tokens - attn_metadata.num_decode_tokens

    def mla_preprocess_prefill(
        self, q_c, kv_no_split, kv_cache, attn_metadata, written_kv=None, *, row_offset=0, projected_q=None
    ):
        """``written_kv`` holds normalized (k_pe, k_nope) of every local token
        when the caller has already written this step's KV cache."""
        num_decode_tokens = attn_metadata.num_decode_tokens
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_actual_prefill_tokens = num_actual_tokens - num_decode_tokens
        num_prefill_kv_tokens = self._get_num_prefill_kv_tokens(attn_metadata)
        start = num_decode_tokens - row_offset
        prefill_kv_no_split = kv_no_split[start : start + num_prefill_kv_tokens]
        prefill_q_c = q_c[start : start + num_actual_prefill_tokens]
        prefill_q = (
            self.q_proj(prefill_q_c)[0]
            if projected_q is None
            else projected_q[start : start + num_actual_prefill_tokens]
        ).view(-1, self.q_projection_heads, self.qk_head_dim)
        if self.dcp_q_replicate_enabled:
            prefill_q = self.q_proj._local_view(prefill_q)
        prefill_q_pe = prefill_q[..., self.qk_nope_head_dim :]
        prefill_q_nope = prefill_q[..., : self.qk_nope_head_dim]
        cos = attn_metadata.prefill.cos
        sin = attn_metadata.prefill.sin
        prefill_slots = attn_metadata.slot_mapping[num_decode_tokens:num_actual_tokens]
        prefill_q_pe = self.rope_single(
            prefill_q_pe,
            cos[:num_actual_prefill_tokens] if cos is not None else None,
            sin[:num_actual_prefill_tokens] if sin is not None else None,
        )
        if written_kv is None:
            prefill_k_pe, prefill_k_c_normed = self.exec_kv_prefill(
                prefill_kv_no_split,
                cos[:num_prefill_kv_tokens] if cos is not None else None,
                sin[:num_prefill_kv_tokens] if sin is not None else None,
                kv_cache,
                prefill_slots,
                attn_metadata=attn_metadata,
            )
        else:
            prefill_k_pe, prefill_k_c_normed = (kv[num_decode_tokens:num_actual_tokens] for kv in written_kv)
        prefill_k_nope, prefill_value = (
            self.kv_b_proj(prefill_k_c_normed)[0]
            .view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        )
        prefill_k_pe = prefill_k_pe.view(prefill_q_c.shape[0], self.num_kv_heads, self.qk_rope_head_dim)
        prefill_k_pe = prefill_k_pe.expand((*prefill_k_nope.shape[:-1], -1))
        return PrefillMLAPreprocessResult(prefill_q_nope, prefill_q_pe, prefill_k_nope, prefill_k_pe, prefill_value)

    def mla_preprocess_decode(self, q_c, kv_no_split, kv_cache, attn_metadata, written_kv=None, *, projected_q=None):
        """``written_kv`` holds normalized (k_pe, k_nope) of every local token
        when the caller has already written this step's KV cache."""
        num_decode_tokens = attn_metadata.num_decode_tokens
        decode_q_c = q_c[:num_decode_tokens]
        cos = attn_metadata.decode.cos
        sin = attn_metadata.decode.sin
        if projected_q is None:
            decode_ql_nope, decode_q_pe = self._q_proj_and_k_up_proj(decode_q_c)
        else:
            decode_ql_nope, decode_q_pe = self._q_proj_and_k_up_proj(
                decode_q_c, projected_q=projected_q[:num_decode_tokens]
            )
        decode_ql_nope, decode_q_pe = self.reorg_decode_q(
            decode_ql_nope,
            decode_q_pe,
        )
        decode_q_pe = self.rope_single(decode_q_pe, cos, sin)
        dequant_scale_q_nope = None
        if self.fa_quant_layer and self.support_fp8_attention:
            if self.use_quant_flashmla:
                joint_query, dequant_scale_q_nope = _quantize_flashmla_query(
                    decode_ql_nope, decode_q_pe, self.fak_descale_float
                )
                decode_ql_nope, decode_q_pe = joint_query.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
            else:
                decode_ql_nope, dequant_scale_q_nope = torch_npu.npu_dynamic_quant(
                    decode_ql_nope, dst_type=torch.float8_e4m3fn
                )
                decode_q_pe = (decode_q_pe / dequant_scale_q_nope.unsqueeze(-1) / self.fak_descale_float).to(
                    torch.bfloat16
                )
        decode_slots = attn_metadata.slot_mapping[:num_decode_tokens:1]
        if attn_metadata.external_flashmla is not None:
            decode_slots = attn_metadata.external_flashmla.slots
        decode_kv_no_split = kv_no_split[:num_decode_tokens]
        return_current_kv = self._decode_requires_current_kv(attn_metadata)
        if written_kv is None:
            kv_result = self.exec_kv_decode(
                decode_kv_no_split,
                cos,
                sin,
                kv_cache,
                decode_slots,
                return_current_kv=return_current_kv,
            )
        else:
            kv_result = (kv_cache[1], kv_cache[0], *(kv[:num_decode_tokens] for kv in written_kv))
        decode_k_pe, decode_k_nope = kv_result[:2]
        current_k_pe, current_k_nope = kv_result[2:] if return_current_kv else (None, None)
        return DecodeMLAPreprocessResult(
            decode_ql_nope,
            decode_q_pe,
            decode_k_nope,
            decode_k_pe,
            dequant_scale_q_nope=dequant_scale_q_nope,
            current_k_nope=current_k_nope,
            current_k_pe=current_k_pe,
        )

    @property
    def _fused_qkv_a_kv_end(self) -> int | None:
        """End offset of the KV-A shard inside the fused QKV-A projection.

        Kimi-K3 appends its output gate after ``[q_a | kv_a]``. ``None`` means
        the plain two-shard layout, where the KV-A shard runs to the end.
        """
        if not getattr(self, "qkv_a_gate_fused", False):
            return None
        return self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim

    def _split_fused_qkv_lora(self, qkv_lora: torch.Tensor):
        """Split the fused QKV-A projection into ``q_c`` and ``kv_no_split``.

        Kimi-K3 appends its output gate as a trailing shard; when that layout is
        detected the gate is peeled off first and returned so the caller can
        apply it after attention. ``None`` is returned for the plain layout.
        """
        gate = None
        kv_end = self._fused_qkv_a_kv_end
        if kv_end is not None:
            qkv_lora, gate = qkv_lora.split([kv_end, qkv_lora.shape[-1] - kv_end], dim=-1)
        q_c, kv_no_split = qkv_lora.split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            dim=-1,
        )
        return q_c, kv_no_split, gate

    def _mla_preprocess(self, layer_name, hidden_states, kv_cache, attn_metadata):
        # MLA Preprocess:
        # 1. Perform fused_qkv_a_proj and q_a_layernorm to obtain q_c and kv_no_split
        # or
        #    Perform kv_a_proj_with_mqa to obtain kv_no_split
        # 2. Preprocess decode tokens, write kv cache and get:
        # decode_ql_nope, decode_q_pe, decode_k_pe, decode_k_nope
        # 3. Preprocess prefill tokens, write kv cache and get:
        # prefill_q_nope, prefill_q_pe, prefill_k_nope, prefill_k_pe, prefill_value
        # A sharded-decode PCP rank can own no request; its placeholder request
        # has no query tokens.
        has_local_query = attn_metadata.num_actual_tokens > 0
        has_decode = has_local_query and attn_metadata.num_decodes > 0
        has_prefill = has_local_query and attn_metadata.num_prefills > 0
        gate = None
        if self.fused_qkv_a_proj is not None:
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            q_c, kv_no_split, gate = self._split_fused_qkv_lora(qkv_lora)
            q_c = self.q_a_layernorm(q_c)  # type: ignore[misc]
            kv_no_split = kv_no_split.contiguous()
        else:
            q_c = hidden_states
            kv_no_split = self.kv_a_proj_with_mqa(hidden_states)[0]  # type: ignore[misc]

        # Punica routing describes the complete batch. Project before splitting
        # mixed batches so prefill rows cannot inherit a decode request's adapter.
        projected_q = None
        if has_decode and has_prefill and isinstance(self.q_proj, BaseLayerWithLoRA):
            projected_q = self.q_proj(q_c)[0]

        decode_preprocess_res = None
        prefill_preprocess_res = None
        # Sharded decode writes other ranks' KV even without local queries; a
        # replicated draft decode keeps its local slots and per-path writes.
        writes_sharded_pcp_kv = self.is_pcp_decode_sharded and attn_metadata.pcp_partitioned
        idle_prefill = self.use_pcp and attn_metadata.pcp_idle_prefill
        should_write_kv_cache = has_decode or has_prefill or writes_sharded_pcp_kv or idle_prefill
        # Keep Q/KV projections above overlapped with connector loads. Short
        # prefills can be classified as decode and still need this layer's KV.
        wait_for_kv_layer_from_connector(layer_name)
        if self.layerwise_kv_cache_hook is not None and should_write_kv_cache:
            # Q/KV projections above overlap the full-layer KV cache broadcast.
            # Wait for the broadcast before reading or updating the cache.
            self.layerwise_kv_cache_hook.wait_for_layer(layer_name)
        written_kv = None
        if writes_sharded_pcp_kv:
            # No local token is replicated, so decode and prefill rows share
            # one PCP gather and cache write.
            written_kv = self.exec_kv_prefill(
                kv_no_split,
                attn_metadata.pcp_cos,
                attn_metadata.pcp_sin,
                kv_cache,
                attn_metadata.slot_mapping,
                attn_metadata=attn_metadata,
            )
        # Preprocess for decode tokens
        if has_decode:
            decode_preprocess_res = self.mla_preprocess_decode(
                q_c, kv_no_split, kv_cache, attn_metadata, written_kv, projected_q=projected_q
            )
        # Preprocess for prefill tokens
        if has_prefill:
            prefill_preprocess_res = self.mla_preprocess_prefill(
                q_c, kv_no_split, kv_cache, attn_metadata, written_kv, projected_q=projected_q
            )
        elif idle_prefill:
            # The replicated decode prefix was written above. Only the padded
            # prefill suffix participates in the current KV all-gather.
            start = attn_metadata.num_decode_tokens
            end = start + self._get_num_prefill_kv_tokens(attn_metadata)
            self.exec_kv_prefill(
                kv_no_split[start:end],
                attn_metadata.prefill.cos,
                attn_metadata.prefill.sin,
                kv_cache,
                attn_metadata.slot_mapping,
                attn_metadata=attn_metadata,
            )
        # Let the connector record any sync primitive it needs once the paged KV
        # cache for this layer has been written. No-op for connectors that don't
        # implement on_kv_cache_written; the decision to actually transfer is made
        # by the connector/scheduler, not here.
        notify_kv_cache_written(layer_name)
        return decode_preprocess_res, prefill_preprocess_res, gate

    def _pcp_preprocess_decode_prolog(
        self, layer_name, hidden_states, kv_cache, metadata, workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Only decode rows use Prolog. All ranks publish current KV exactly once."""
        nope, rope, indices = workspace
        group = get_pcp_group()
        rows = metadata.slot_mapping.numel() // group.world_size
        decode_rows = metadata.pcp_prolog_decode_rows
        actual = metadata.num_actual_tokens
        decode = metadata.num_decode_tokens
        assert decode_rows is not None and 0 <= decode <= decode_rows <= rows <= indices.numel()
        assert actual <= rows <= hidden_states.shape[0]
        cos, sin = metadata.pcp_cos, metadata.pcp_sin
        pages = cdiv(rows, nope.shape[1])
        scratch = nope[:pages], rope[:pages]
        q_c = kv = None
        decode_result = prefill_result = None

        if decode_rows:
            query, query_rope, *_ = self._run_prolog_v3(
                hidden_states[:decode_rows],
                cos[:decode_rows],
                sin[:decode_rows],
                scratch,
                indices[:decode_rows],
                quantize_query=False,
            )
            if decode:
                q, q_rope = self._unpack_prolog_decode_q(query, query_rope, decode_rows)
                decode_result = DecodeMLAPreprocessResult(q[:decode], q_rope[:decode], kv_cache[0], kv_cache[1])

        if decode_rows < rows:
            # Native projections operate on the prefill suffix and its padding.
            # Keep the two writers' slots disjoint, including on empty ranks.
            # Workspace preparation requires both fused_qkv_a_proj and q_a_layernorm.
            qkv = self.fused_qkv_a_proj(hidden_states[decode_rows:rows])[0]  # type: ignore[misc]
            q_c, kv, _ = self._split_fused_qkv_lora(qkv)
            kv = kv.contiguous()
            self.exec_kv_decode(kv, cos[decode_rows:rows], sin[decode_rows:rows], scratch, indices[decode_rows:rows])

        wait_for_kv_layer_from_connector(layer_name)
        if self.layerwise_kv_cache_hook is not None:
            self.layerwise_kv_cache_hook.wait_for_layer(layer_name)
        current_nope, current_rope = (t.flatten(0, 1)[:rows] for t in scratch)
        if rows:
            # Keep both writer caches dense. Only whole NoPE pages beyond scratch
            # are available for packing the all-gather input.
            spare = nope[pages:].view(-1)
            width = self.kv_lora_rank + self.qk_rope_head_dim
            packed_out = None
            if rows * width <= spare.numel():
                packed_out = spare[: rows * width].view(rows, 1, width)
            packed = torch.cat((current_nope, current_rope), dim=-1, out=packed_out)
            all_kv = group.all_gather(packed, dim=0)
            all_nope, all_rope = all_kv.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
            DeviceOperator.reshape_and_cache(
                key=all_nope.contiguous(),
                value=all_rope.contiguous(),
                key_cache=kv_cache[0],
                value_cache=kv_cache[1],
                slot_mapping=metadata.slot_mapping,
            )
        if actual > decode:
            assert decode_rows == decode and q_c is not None and kv is not None
            prefill_result = self.mla_preprocess_prefill(
                self.q_a_layernorm(q_c),  # type: ignore[misc]
                kv,
                kv_cache,
                metadata,
                (current_rope, current_nope),
                row_offset=decode,
            )
        notify_kv_cache_written(layer_name)
        return decode_result, prefill_result

    def get_num_actual_tokens(self, attn_metadata: M):
        return attn_metadata.num_actual_tokens

    def forward_mha(
        self,
        layer_name: str,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: M,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("forward_mha is not supported for MLA attention. Use forward() instead.")

    def forward_mqa(
        self,
        layer_name: str,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: M,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("forward_mqa is not supported for MLA attention. Use forward() instead.")

    def forward(
        self,
        layer_name,
        hidden_states: torch.Tensor,  # query in unified attn
        kv_cache: torch.Tensor | tuple[torch.Tensor, ...],
        attn_metadata: M,
        output: torch.Tensor | None = None,
        *,
        skip_o_proj: bool = False,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        model_rotary = getattr(self, "model_rotary", None)
        if model_rotary is not None:
            model_rotary.update(attn_metadata)

        num_actual_tokens = self.get_num_actual_tokens(attn_metadata)
        assert (
            attn_metadata.num_decodes is not None
            and attn_metadata.num_prefills is not None
            and attn_metadata.num_decode_tokens is not None
        )

        num_decode_tokens = attn_metadata.num_decode_tokens
        # Keep the backend's original cache for decode. Common preprocessing
        # and prefill consume separate NoPE/RoPE views.
        external_flash_cache = kv_cache
        fused_mla_cache = isinstance(kv_cache, torch.Tensor)
        if fused_mla_cache:
            kv_cache = (
                kv_cache[..., : self.kv_lora_rank],
                kv_cache[..., self.kv_lora_rank :],
            )

        # Inputs and outputs may be padded for CUDA graphs
        output_padded = output
        if skip_o_proj:
            # Write directly into the caller's buffer and leave graph padding zeroed.
            o_proj_input = output.zero_()
        else:
            o_proj_input_shape = (_EXTRA_CTX.num_tokens, self.num_heads * self.v_head_dim)
            o_proj_input = torch.zeros(o_proj_input_shape, dtype=hidden_states.dtype, device=hidden_states.device)

        gate = None
        # ``use_output_gate`` is True whenever a standalone ``g_proj`` exists on
        # either lane. On vLLM main a Kimi-K3 gate fused into the QKV-A
        # projection also sets it, but ``g_proj`` stays None there and the gate
        # is instead produced by ``_mla_preprocess``.
        if getattr(self, "use_output_gate", False) and self.g_proj is not None:
            gate = self.g_proj(hidden_states.contiguous())[0]

        # MLA Preprocess
        preprocess_gate = None
        decode_requires_current_kv = self._decode_requires_current_kv(attn_metadata)
        prefill_requires_current_kv = self._prefill_requires_current_kv(attn_metadata)
        dcp_current_kv_buffers = getattr(self, "_dcp_current_kv_buffers", None)
        dcp_prefill_current_kv_buffers = getattr(self, "_dcp_prefill_current_kv_buffers", None)
        num_prefill_tokens = max(num_actual_tokens - num_decode_tokens, 0)
        # Decode-only prologs omit the prefill cache gather.
        idle_prefill = self.use_pcp and self.use_dcp and attn_metadata.pcp_idle_prefill
        use_prolog_v3_strided_cache = (
            self._cache_requires_prolog_v3_writer(kv_cache)
            and not self.use_pcp
            and not self.is_pcp_decode_sharded
            and (not decode_requires_current_kv or self.use_dcp)
            and (not prefill_requires_current_kv or self.use_dcp)
            and (
                not self.use_dcp
                or (
                    dcp_current_kv_buffers is not None
                    and num_decode_tokens <= dcp_current_kv_buffers[2].numel()
                    and (
                        not prefill_requires_current_kv
                        or (
                            dcp_prefill_current_kv_buffers is not None
                            and num_prefill_tokens <= dcp_prefill_current_kv_buffers[2].numel()
                        )
                    )
                )
            )
        )
        can_use_dcp_prolog = (
            self.enable_mlapo
            and not self.fa_quant_layer
            and not self.use_mla_rope
            and attn_metadata.num_decode_tokens > 0
        )
        quant_prolog_workspace = getattr(self, "_quant_flashmla_prolog_workspace", None)
        if (
            quant_prolog_workspace is not None
            and fused_mla_cache
            and attn_metadata.external_flashmla is not None
            and (not decode_requires_current_kv or self.use_dcp)
            and attn_metadata.num_prefills == 0
            and not idle_prefill
            and 0 < num_decode_tokens <= quant_prolog_workspace[2].numel()
            and hidden_states.dtype == torch.bfloat16
        ):
            decode_preprocess_res = self._preprocess_quant_flashmla_with_prolog(
                hidden_states, kv_cache, attn_metadata, quant_prolog_workspace
            )
            prefill_preprocess_res = None
        elif (pcp_workspace := getattr(self, "_pcp_decode_workspace", None)) is not None and getattr(
            attn_metadata, "pcp_prolog_decode_rows", None
        ) is not None:
            decode_preprocess_res, prefill_preprocess_res = self._pcp_preprocess_decode_prolog(
                layer_name, hidden_states, kv_cache, attn_metadata, pcp_workspace
            )
        elif use_prolog_v3_strided_cache:
            decode_preprocess_res, prefill_preprocess_res = self.mla_preprocess_prolog_v3(
                hidden_states, kv_cache, attn_metadata
            )
        elif self._uses_strided_kv_adapter() and any(not cache.is_contiguous() for cache in kv_cache):
            decode_preprocess_res, prefill_preprocess_res, preprocess_gate = self._mla_preprocess(
                layer_name, hidden_states, kv_cache, attn_metadata
            )
        elif (
            (self.fa_quant_layer or self.enable_mlapo)
            and not fused_mla_cache
            and (not decode_requires_current_kv or can_use_dcp_prolog)
            # The fused prolog writes only local KV, while sharded decode must gather it.
            and not self.is_pcp_decode_sharded
            # The fused prolog cannot carry a QKV-A-fused output gate.
            and not getattr(self, "qkv_a_gate_fused", False)
            and attn_metadata.num_decode_tokens <= MLAPO_MAX_SUPPORTED_TOKENS
            and attn_metadata.num_prefills == 0
            and not idle_prefill
        ):
            wait_for_kv_layer_from_connector(layer_name)
            if self.layerwise_kv_cache_hook is not None:
                self.layerwise_kv_cache_hook.wait_for_layer(layer_name)
            decode_preprocess_res, prefill_preprocess_res = self.mla_preprocess_only_decode(
                hidden_states, kv_cache, attn_metadata
            )
        else:
            decode_preprocess_res, prefill_preprocess_res, preprocess_gate = self._mla_preprocess(
                layer_name, hidden_states, kv_cache, attn_metadata
            )
        # The plain QKV-A layout returns no gate. Keep the standalone g_proj
        # result unless preprocessing produced a fused output gate.
        if preprocess_gate is not None:
            gate = preprocess_gate
        if decode_preprocess_res is not None:
            # MLA Preprocess for decoding
            if attn_metadata.external_flashmla is not None:
                output_decode = self._forward_external_flashmla(
                    decode_preprocess_res, external_flash_cache, attn_metadata
                )
            elif self.use_a3_mla_sink or self.use_flashmla:
                raise RuntimeError("FlashMLA decode requires device metadata")
            else:
                output_decode = self._forward_decode(decode_preprocess_res, kv_cache[0].shape[1], attn_metadata)

            o_proj_input[:num_decode_tokens] = output_decode

        if prefill_preprocess_res is not None:
            # FIX: aicore move should be also placed on the comm stream in dbo,
            # otherwise it may affect the accuracy
            # TODO: use an elegant way to overlap
            output_prefill = self._forward_prefill(
                prefill_preprocess_res.q_nope,
                prefill_preprocess_res.q_pe,
                prefill_preprocess_res.k_nope,
                prefill_preprocess_res.k_pe,
                prefill_preprocess_res.value,
                kv_cache,
                attn_metadata,
            )

            o_proj_input[num_decode_tokens:num_actual_tokens] = output_prefill
        elif idle_prefill:
            # Match the query owners' history gathers after decode, without
            # projecting queries or running attention on padding.
            assert attn_metadata.prefill is not None
            chunks = attn_metadata.prefill.chunked_context
            if chunks is not None:
                for i in range(len(chunks.seq_tot)):
                    self._load_context_chunk(kv_cache, attn_metadata, i, self.qk_rope_head_dim, torch.bfloat16)
        if gate is not None:
            flash_attention_gate(o_proj_input, gate)
        if not skip_o_proj:
            output[...] = self.o_proj(o_proj_input)[0]

        del o_proj_input
        maybe_save_kv_layer_to_connector(layer_name, list(kv_cache))
        return output_padded


class FIADecodeImpl(AscendMLACommonImpl):
    """Run FIA decode with component-major KV and capture its graph updates."""

    def _forward_decode(
        self,
        decode_preprocess_res: DecodeMLAPreprocessResult,
        block_size: int,
        attn_metadata: AscendMLAMetadata,
    ) -> torch.Tensor:
        q_nope = decode_preprocess_res.ql_nope
        q_pe = decode_preprocess_res.q_pe
        k_nope = decode_preprocess_res.k_nope
        k_pe = decode_preprocess_res.k_pe
        assert q_nope is not None and q_pe is not None
        assert k_nope is not None and k_pe is not None
        dequant_scale_q_nope = decode_preprocess_res.dequant_scale_q_nope
        decode_meta = attn_metadata.decode
        assert decode_meta is not None
        # TODO: The CANN package is expected to support num_heads that are not
        # powers of 2 in 2026 Q2. Once supported, all padding operations under
        # `if self.head_padding > 0` in this function can be removed.
        num_tokens = q_nope.size(0)
        # shape of knope/k_pe for npu graph mode should be:
        # [num_blocks, num_kv_heads, block_size, self.kv_lora_rank/self.qk_rope_head_dim]
        actual_seq_lengths = None
        if self.fa_quant_layer and not self.support_fp8_attention:
            nz_fmt_last_dim = 16
            k_nope = k_nope.view(
                -1, self.num_kv_heads, self.kv_lora_rank // (nz_fmt_last_dim * 2), block_size, nz_fmt_last_dim * 2
            )
            if self.qk_rope_head_dim == 0:
                k_pe = k_nope.new_empty(k_nope.shape[0], self.num_kv_heads, 0, block_size, nz_fmt_last_dim)
            else:
                k_pe = k_pe.view(
                    -1, self.num_kv_heads, self.qk_rope_head_dim // nz_fmt_last_dim, block_size, nz_fmt_last_dim
                )
        else:
            k_nope = k_nope.view(-1, self.num_kv_heads, block_size, self.kv_lora_rank)
            # mla_nope_skip_kpe_view: empty rope cache cannot view(-1, ..., 0)
            if self.qk_rope_head_dim == 0:
                k_pe = k_nope.new_empty(k_nope.shape[0], self.num_kv_heads, block_size, 0)
            else:
                k_pe = k_pe.view(-1, self.num_kv_heads, block_size, self.qk_rope_head_dim)

        attn_output_shape: tuple | None = None
        draft_window = None
        # TODO: Drop SpecDecoding after V1/310P MTP paths use DecodeOnly and
        # verify that their FIA query layout still matches graph capture.
        if (
            attn_metadata.attn_state
            in [
                AscendAttentionState.SpecDecoding,
                AscendAttentionState.ChunkedPrefill,
                AscendAttentionState.DecodeOnly,
                AscendAttentionState.PrefillNoCache,  # for extremely short prefills
            ]
            and self.speculative_config is not None
        ):
            # The right part layout indicates the layout of the attention
            # output. It is set to NTD to avoid the need for a transpose
            # operation after attention.
            input_layout = "TND_NTD"
            # TODO: If the driver is upgraded later, the contiguous function can be deleted.
            # Input shape: [num_tokens, num_heads, dim]
            q_nope = q_nope.view(num_tokens, self.num_heads, -1).contiguous()
            q_pe = q_pe.view(num_tokens, self.num_heads, -1)
            if self.head_padding > 0:
                q_pe = F.pad(q_pe, (0, 0, 0, self.head_padding), "constant", 0)
                q_nope = F.pad(q_nope, (0, 0, 0, self.head_padding), "constant", 0)
            # Output shape: [num_heads, num_tokens, dim]
            attn_output_shape = (self.num_heads_padded, num_tokens, self.kv_lora_rank)
            if not attn_metadata.causal:
                # K3's DSpark draft block is bidirectional. With FIA this is
                # sparse_mode=0 and no mask; a default mask here would hide the
                # upper triangle and silently make the draft causal.
                sparse_mode = 0
                attn_mask = None
            else:
                sparse_mode = 3
                attn_mask = decode_meta.attn_mask
                if self.sliding_window is not None:
                    # Sliding-window drafts attend through a fixed
                    # band; CANN expresses it with sparse_mode=4 and
                    # pre/next token counts, which stay valid for
                    # every full-graph replay shape.
                    sparse_mode = 4
            actual_seq_lengths = decode_meta.actual_seq_lengths_q
            if (
                self.sliding_window is not None
                and not attn_metadata.causal
                and _EXTRA_CTX.is_draft_model
                and self.speculative_config.use_dspark()
                and not self.use_dcp
                and not self.is_pcp_decode_sharded
            ):
                assert actual_seq_lengths is not None
                query_width = max(end - start for start, end in zip([0, *actual_seq_lengths], actual_seq_lengths))
                draft_window = MLADraftWindow(self.sliding_window, block_size, query_width)
            if self.fa_quant_layer:
                assert dequant_scale_q_nope is not None
                dequant_scale_q_nope = dequant_scale_q_nope.view(num_tokens, self.num_heads)
        elif self.fa_quant_layer:
            attn_mask = None
            sparse_mode = 0
            actual_seq_lengths = None
            if self.support_fp8_attention:
                input_layout = "BNSD"
                q_nope = q_nope.view(num_tokens, self.num_heads, 1, -1).contiguous()
                q_pe = q_pe.view(num_tokens, self.num_heads, 1, -1)
                if self.head_padding > 0:
                    q_pe = F.pad(q_pe, (0, 0, 0, 0, 0, self.head_padding), "constant", 0)
                    q_nope = F.pad(q_nope, (0, 0, 0, 0, 0, self.head_padding), "constant", 0)
                assert dequant_scale_q_nope is not None
                dequant_scale_q_nope = dequant_scale_q_nope.view(num_tokens, self.num_heads, 1)
                attn_output_shape = (num_tokens, self.num_heads_padded, 1, self.kv_lora_rank)
            else:
                input_layout = "BSND_NBSD"
                q_nope = q_nope.view(num_tokens, 1, self.num_heads, -1).contiguous()
                q_pe = q_pe.view(num_tokens, 1, self.num_heads, -1).contiguous()
                if self.head_padding > 0:
                    q_pe = F.pad(q_pe, (0, 0, 0, self.head_padding), "constant", 0)
                    q_nope = F.pad(q_nope, (0, 0, 0, self.head_padding), "constant", 0)
                assert dequant_scale_q_nope is not None
                dequant_scale_q_nope = dequant_scale_q_nope.view(num_tokens, 1, self.num_heads)
                attn_output_shape = (self.num_heads_padded, num_tokens, 1, self.kv_lora_rank)
        else:
            # The output layout is set to NBSD to eliminate the need for a
            # transpose operation after attention.
            # Input shape: [num_tokens, num_heads, seq_len, dim]
            input_layout = "BNSD_NBSD"
            q_nope = q_nope.view(num_tokens, self.num_heads, 1, -1).contiguous()
            q_pe = q_pe.view(num_tokens, self.num_heads, 1, -1)
            if self.head_padding > 0:
                q_pe = F.pad(q_pe, (0, 0, 0, 0, 0, self.head_padding), "constant", 0)
                q_nope = F.pad(q_nope, (0, 0, 0, 0, 0, self.head_padding), "constant", 0)
            # Output shape: [num_heads, num_tokens, seq_len, dim]
            attn_output_shape = (self.num_heads_padded, num_tokens, 1, self.kv_lora_rank)
            sparse_mode = 0
            attn_mask = None

        fp8_token_major_output = self.fa_quant_layer and self.support_fp8_attention
        if fp8_token_major_output and input_layout == "TND_NTD":
            # CANN 9.2 FP8 TND_NTD can retain token-major data order.
            # Request native TND and normalize the output in the V projection.
            input_layout = "TND"
            attn_output_shape = (num_tokens, self.num_heads_padded, self.kv_lora_rank)

        # mla_nope_zero_rope64: FIA MLA requires rope D=64. All-zero rope
        # keeps NoPE scores and stays on the kv_lora_rank=512 MLA kernel.
        if self.qk_rope_head_dim == 0:
            rope_dim = 64
            zero_rope_cache = decode_meta.nope_zero_rope_cache
            assert zero_rope_cache is not None, (
                "MLA-NoPE decode needs the zero rope buffers owned by the metadata "
                "builder, but none were created: hf_text_config.qk_rope_head_dim "
                "disagrees with this layer's qk_rope_head_dim."
            )
            q_pe = _mla_nope_zero_rope(q_nope, rope_dim, zero_rope_cache)
            k_pe = _mla_nope_zero_rope(k_nope, rope_dim, zero_rope_cache)

        block_table = decode_meta.block_table
        seq_lens_list = decode_meta.seq_lens_list
        if draft_window is not None:
            assert actual_seq_lengths is not None
            block_table, attn_mask, seq_lens_list = draft_window.prepare(
                block_table, seq_lens_list, len(actual_seq_lengths), capture=_EXTRA_CTX.capturing
            )

        common_kwargs = {
            "num_query_heads": self.num_heads_padded,
            "num_key_value_heads": self.num_kv_heads,
            "input_layout": input_layout,
            "atten_mask": attn_mask,
            "sparse_mode": sparse_mode,
            "softmax_scale": self.scale,
            "block_table": block_table,
            "block_size": block_size,
            "actual_seq_qlen": actual_seq_lengths,
            "actual_seq_kvlen": seq_lens_list,
        }
        if sparse_mode == 4 and self.sliding_window is not None:
            # The window includes the current token. FIA counts only preceding tokens here.
            common_kwargs["pre_tokens"] = self.sliding_window - 1
            common_kwargs["next_tokens"] = 0
        common_kwargs["query_rope"] = q_pe
        common_kwargs["key_rope"] = k_pe
        if self.fa_quant_layer:
            extra_fa_args = {
                "query_quant_mode": 3,
                "key_quant_mode": 0,
                "value_quant_mode": 0,
                "dequant_scale_query": dequant_scale_q_nope,
                "dequant_scale_key": self.fak_descale_float,
                "dequant_scale_value": self.fak_descale_float,
            }
            common_kwargs.update(extra_fa_args)
        if _EXTRA_CTX.capturing:
            workspace = get_capture_resource(
                ("mla_fia_v2_workspace", num_tokens),
                lambda: torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                    q_nope, k_nope, k_nope, **common_kwargs
                ),
                use_max_workspace=True,
            )
            attn_output = torch.empty(attn_output_shape, dtype=q_pe.dtype, device=q_pe.device)
            softmax_lse = torch.empty(num_tokens, dtype=q_pe.dtype, device=q_pe.device)
            operation_kwargs = {
                "query": q_nope,
                "key": k_nope,
                "value": k_nope,
                **common_kwargs,
                "workspace": workspace,
                "out": [attn_output, softmax_lse],
            }
            assert isinstance(self.layer_name, str)
            is_draft_model = _EXTRA_CTX.is_draft_model
            eagle_spec_multiple = None
            if (
                not is_draft_model
                and self.speculative_config is not None
                and speculator_uses_target_hidden_states(self.speculative_config)
            ):
                eagle_spec_multiple = self.speculative_config.num_speculative_tokens + 1
            provider = MLAParamProvider(
                layer_name=self.layer_name,
                num_tokens=num_tokens,
                is_draft_model=is_draft_model,
                eagle_spec_multiple=eagle_spec_multiple,
                draft_window=draft_window,
            )
            register_task(torch_npu.npu_fused_infer_attention_score_v2.out, operation_kwargs, provider)
        else:
            attn_output, _ = torch_npu.npu_fused_infer_attention_score_v2(q_nope, k_nope, k_nope, **common_kwargs)

        if fp8_token_major_output:
            return self._v_up_proj_fp8_batch_major(attn_output)
        if self.head_padding > 0:
            attn_output = attn_output[: self.num_heads]
        return self._v_up_proj(attn_output)


AscendMLAImpl = FIADecodeImpl


# mla_nope_zero_rope_cache: the paged key_rope operand is cache-sized
# (num_blocks x block_size x 64), so rebuilding it on every MLA layer of every
# step would allocate hundreds of MB per call. It is read-only zeros, so one
# buffer per shape is shared by every MLA layer. `cache` belongs to the metadata
# builder, which keeps the buffers alive exactly as long as the model.
def _mla_nope_zero_rope(ref: torch.Tensor, rope_dim: int, cache: dict[tuple, torch.Tensor]) -> torch.Tensor:
    shape = (*ref.shape[:-1], rope_dim)
    key = (shape, ref.dtype, ref.device)
    buf = cache.get(key)
    if buf is None:
        buf = torch.zeros(shape, dtype=ref.dtype, device=ref.device)
        cache[key] = buf
    return buf
