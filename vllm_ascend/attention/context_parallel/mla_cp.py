from dataclasses import dataclass
from math import lcm

import numpy as np
import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

# isort: off
from vllm_ascend.attention.mla_v1 import (
    ChunkedContextMetadata,
    DecodeMLAPreprocessResult,
    AscendMLADecodeMetadata,
    AscendMLABackend,
    AscendMLAImpl,
    AscendMLAMetadata,
    AscendMLAMetadataBuilder,
)
# isort: on

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.context_parallel.common_cp import (
    CPKVScope,
    DCPImplMixin,
    DCPMetadataBuilderMixin,
    use_history_current_split_decode,
)
from vllm_ascend.attention.utils import (
    MLAPO_MAX_SUPPORTED_TOKENS,
    AscendCommonAttentionMetadata,
    has_requests_to_run_as_prefill,
)
from vllm_ascend.compilation.updatable_graph import get_capture_resource, register_task
from vllm_ascend.ops.triton.dcp.dcp_a2a import fused_dcp_lse_combine
from vllm_ascend.utils import cp_decode_comm_stream


@dataclass(frozen=True, slots=True)
class MLADCPParamProvider:
    metadata_layer_name: str
    attention_kind: CPKVScope
    num_tokens: int

    @property
    def layer_name(self) -> tuple[str, CPKVScope]:
        return self.metadata_layer_name, self.attention_kind

    def resolve(self, attn_metadata) -> dict[str, object]:
        decode = attn_metadata[self.metadata_layer_name].decode
        assert decode is not None
        if self.attention_kind == CPKVScope.FULL:
            lengths = decode.cp_seq_len
            assert lengths is not None
            if isinstance(lengths, torch.Tensor):
                lengths = lengths.tolist()
            return {"actual_seq_kvlen": lengths + [0] * max(0, self.num_tokens - len(lengths))}
        query_lens = decode.actual_seq_lengths_q
        assert query_lens is not None
        if self.attention_kind == CPKVScope.HISTORY:
            kv_lens = getattr(decode, "cp_window_history_seq_len", None)
            block_table = getattr(decode, "cp_window_block_table", None)
            if kv_lens is None:
                kv_lens, block_table = decode.cp_history_seq_len, decode.block_table
        else:
            kv_lens, block_table = query_lens, None
        assert kv_lens is not None
        if isinstance(kv_lens, torch.Tensor):
            kv_lens = kv_lens.tolist()
        return {"actual_seq_qlen": query_lens, "actual_seq_kvlen": kv_lens, "block_table": block_table}


@dataclass
class DCPChunkedContextMetadata(ChunkedContextMetadata):
    """MLA chunk metadata for DCP-local context shards."""

    padded_chunk_seq_lens_npu: torch.Tensor = None
    padded_local_chunk_seq_lens: list[list[int]] | None = None
    local_context_lens_allranks: list[list[int]] | None = None
    padded_local_cu_seq_lens: torch.Tensor = None
    cu_seq_lens_lst: list[list[int]] | None = None
    local_chunk_starts: list[list[int]] | None = None
    padded_local_cu_seq_lens_lst: list[list[int]] | None = None
    pcp_global_req_indices: list[int] | None = None
    pcp_global_block_table: torch.Tensor | None = None


@dataclass
class AscendMLADCPDecodeMetadata(AscendMLADecodeMetadata):
    """MLA decode metadata fields used only by DCP."""

    cp_seq_len: list[int] | None = None
    dcp_mtp_attn_mask: torch.Tensor = None
    cp_history_seq_len: list[int] | None = None
    cp_window_history_seq_len: list[int] | None = None
    cp_window_block_table: torch.Tensor | None = None

    def update_dcp_window(
        self,
        history_lens_cpu: torch.Tensor,
        *,
        sliding_window: int,
        block_size: int,
        max_window_blocks: int,
        dcp_size: int,
        dcp_rank: int,
        cp_kv_cache_interleave_size: int,
    ) -> None:
        """Crop local pages to the first query's window and retain exact lengths."""
        num_rows = self.block_table.shape[0]
        history_lens = history_lens_cpu[:num_rows].to(torch.int32)
        if history_lens.numel() < num_rows:
            history_lens = torch.cat([history_lens, torch.zeros(num_rows - history_lens.numel(), dtype=torch.int32)])
        window_starts = (history_lens - sliding_window + 1).clamp(min=0)
        local_starts = get_dcp_local_seq_lens(
            window_starts,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
        )
        base_blocks = local_starts // block_size
        local_ends = get_dcp_local_seq_lens(
            history_lens,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
        )
        local_lens = (local_ends - base_blocks * block_size).clamp(min=0)
        table_width = self.block_table.shape[1]
        num_blocks = min(max_window_blocks, table_width)
        column_offsets = torch.arange(num_blocks, dtype=torch.int32)
        gather_indices = (base_blocks.unsqueeze(1) + column_offsets).clamp(max=table_width - 1)
        self.cp_window_history_seq_len = local_lens.tolist()
        self.cp_window_block_table = torch.gather(
            self.block_table,
            1,
            gather_indices.to(device=self.block_table.device, dtype=torch.int64),
        )

    def update_dcp_seq_lens_cpu(
        self,
        seq_lens_cpu: torch.Tensor,
        dcp_local_seq_lens_cpu: torch.Tensor,
        query_lens_cpu: torch.Tensor,
        *,
        dcp_size: int,
        dcp_rank: int,
        cp_kv_cache_interleave_size: int,
    ) -> None:
        """Consume producer-local lengths and derive MLA's cached history."""
        self.cp_seq_len = dcp_local_seq_lens_cpu.tolist()
        # Queries must be subtracted globally before partitioning history.
        history_lens = (seq_lens_cpu - query_lens_cpu).clamp(min=0)
        cp_history_seq_len = get_dcp_local_seq_lens(
            history_lens,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
        ).tolist()
        assert self.actual_seq_lengths_q is not None
        num_padded = len(self.actual_seq_lengths_q) - len(cp_history_seq_len)
        self.cp_history_seq_len = cp_history_seq_len + [0] * num_padded


class AscendMlaDCPMetadataBuilder(
    DCPMetadataBuilderMixin,
    AscendMLAMetadataBuilder,
):
    """Build MLA metadata for decode context parallelism."""

    decode_metadata_cls = AscendMLADCPDecodeMetadata
    # Non-causal block drafters (e.g. DSpark) attend to all DCP-local KV.
    # Causal multi-token queries still need history/current split attention.
    supports_non_causal_multi_token_dcp = True

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
        workspace_size = AscendMLAMetadataBuilder.determine_chunked_prefill_workspace_size(vllm_config)
        parallel_config = vllm_config.parallel_config
        chunk_alignment = lcm(
            vllm_config.cache_config.block_size,
            parallel_config.cp_kv_cache_interleave_size * parallel_config.decode_context_parallel_size,
        )
        fragment_factor = (
            2
            if parallel_config.prefill_context_parallel_size > 1 and parallel_config.decode_context_parallel_size > 1
            else 1
        )
        # Each collective must fit one aligned request, including local fragments.
        alignment = fragment_factor * chunk_alignment
        workspace_size = cdiv(workspace_size, alignment) * alignment
        return workspace_size

    @staticmethod
    def _get_dcp_window_max_blocks(
        sliding_window: int,
        decode_threshold: int,
        block_size: int,
        dcp_size: int,
        cp_kv_cache_interleave_size: int,
    ) -> int:
        window_bound = sliding_window + decode_threshold - 1
        virtual_block_size = dcp_size * cp_kv_cache_interleave_size
        full_cycles, remainder = divmod(window_bound, virtual_block_size)
        # A window can start at any rank offset. Bound the largest local shard
        # over every alignment rather than only a zero-based shard.
        local_bound = full_cycles * cp_kv_cache_interleave_size + min(remainder, cp_kv_cache_interleave_size)
        return cdiv(local_bound + block_size - 1, block_size)

    def __init__(
        self,
        kv_cache_spec: AscendMLAAttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        metadata_cls: type[AscendMLAMetadata] | None = None,
        supports_dcp_with_varlen: bool = True,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, metadata_cls, supports_dcp_with_varlen)
        self.cp_local_block_size = vllm_config.parallel_config.cp_kv_cache_interleave_size
        self.cp_virtual_block_size = self.cp_local_block_size * self.dcp_size
        sliding_window = getattr(kv_cache_spec, "sliding_window", None)
        self.dcp_sliding_window = (
            sliding_window if kv_cache_spec.is_draft and sliding_window is not None and sliding_window > 0 else None
        )
        self.dcp_window_block_size = kv_cache_spec.block_table_block_size or kv_cache_spec.block_size
        self.dcp_window_max_blocks = 0
        if self.dcp_sliding_window is not None:
            self.dcp_window_max_blocks = self._get_dcp_window_max_blocks(
                self.dcp_sliding_window,
                self.decode_threshold,
                self.dcp_window_block_size,
                self.dcp_size,
                self.cp_local_block_size,
            )
        self.block_size = (self.block_size * self.cp_virtual_block_size) // np.gcd(
            self.block_size,
            self.cp_virtual_block_size,
        )

    def _get_pcp_prefill_kv_inputs(
        self,
    ) -> tuple[torch.Tensor | None, list[int] | None, torch.Tensor | None]:
        """Build the shared KV send inputs for PCP+DCP chunked prefill.

        Return global sequence-length bounds, local prefill-to-global request
        indices, and the global block table. The bounds give all DCP senders
        the same padded KV ranges per chunk. After all-gather, each local
        fragment selects its source request and consumes only its own history.
        Return three None values when no global PCP prefill view is needed.

        Example:
            With PCP=2 on rank 0 and no decode requests:
            - A: computed=100, query=12, global seq_len=112.
              Its two local fragments have history lengths [100, 109].
            - B: computed=200, query=20, global seq_len=220.
              Its two local fragments have history lengths [200, 215].

            Local rows are [A_first, A_last, B_first, B_last]. The result is:
            - gather_lens: [112, 220], one bound per global request.
            - local_rows: [0, 0, 1, 1], one index per local prefill fragment.
            - gather_block_table: shape (2, num_block_cols), in [A, B] order.

            The bounds include the current query; local attention still uses
            each fragment's actual history length. Short replicated prefills
            may have only one local fragment, so row counts need not be 2:1.
        """
        context = getattr(self, "_pcp_context", None)
        if not self.use_pcp or context is None or not has_requests_to_run_as_prefill(context.global_batch):
            return None, None, None
        if self._pcp_cache_group_idx is None or context.local_to_global_req_indices is None:
            raise ValueError("PCP+DCP chunks require global tables and the upstream request mapping.")

        batch = context.global_batch
        # The global sequence end bounds every fragment's history. Local
        # attention still consumes only its own seq_lens - query_lens.
        gather_lens = torch.from_numpy(
            np.where(batch.is_prefilling_np[: batch.num_reqs], batch.seq_lens_np[: batch.num_reqs], 0)
        ).to(torch.int32)
        local_rows = list(context.local_to_global_req_indices[self.num_decodes : self.num_decodes + self.num_prefills])
        gather_block_table = context.global_block_tables[self._pcp_cache_group_idx][: batch.num_reqs]
        return gather_lens, local_rows, gather_block_table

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
        context_lens_cpu = (self.seq_lens - self.query_lens)[self.num_decodes : common_attn_metadata.num_reqs]
        gather_lens = context_lens_cpu if chunk_plan_lens_cpu is None else chunk_plan_lens_cpu
        use_default_chunk_workspace = chunk_workspace_size is None
        if chunk_workspace_size is None:
            chunk_workspace_size = self.chunked_prefill_workspace_size
        local_rows = chunk_request_indices
        block_table = None
        if self.use_pcp and self.use_dcp:
            pcp_gather_lens, pcp_local_rows, block_table = self._get_pcp_prefill_kv_inputs()
            if chunk_request_indices is None:
                local_rows = pcp_local_rows
            if pcp_gather_lens is not None:
                if chunk_plan_lens_cpu is None:
                    gather_lens = pcp_gather_lens
                # A global PCP request may expand into two local attention rows.
                if use_default_chunk_workspace:
                    chunk_workspace_size //= 2
        chunked_context_metadata = super().build_chunked_metadata(
            common_prefix_len,
            common_attn_metadata,
            chunk_plan_lens_cpu=gather_lens,
            chunk_workspace_size=chunk_workspace_size,
            chunk_request_indices=local_rows,
            chunk_alignment=(
                lcm(self.block_size, self.cp_virtual_block_size) if chunk_alignment is None else chunk_alignment
            ),
        )
        if chunked_context_metadata is None:
            return None

        # PCP sends use global request rows; attention retains local histories.
        num_context_rows = gather_lens.numel()
        local_context_lens_allranks = get_dcp_local_seq_lens(
            self.context_lens_cpu,
            dcp_size=self.dcp_size,
            cp_kv_cache_interleave_size=self.cp_local_block_size,
        )
        local_chunk_starts = self.context_plan_starts // self.cp_virtual_block_size * self.cp_local_block_size
        padded_local_chunk_seq_lens = (
            cdiv(self.context_plan_lens, self.cp_virtual_block_size) * self.cp_local_block_size
        )
        padded_local_cu_chunk_seq_lens_cpu = torch.zeros(
            self.num_chunks,
            num_context_rows + 1,
            dtype=torch.int32,
            pin_memory=True,
        )
        torch.cumsum(
            padded_local_chunk_seq_lens,
            dim=1,
            out=padded_local_cu_chunk_seq_lens_cpu[:, 1:],
            dtype=torch.int32,
        )
        seq_tot = padded_local_chunk_seq_lens.sum(dim=1).tolist()
        return DCPChunkedContextMetadata(
            cu_seq_lens=chunked_context_metadata.cu_seq_lens,
            starts=local_chunk_starts.pin_memory().to(self.device, non_blocking=True),
            seq_tot=seq_tot,
            max_seq_lens=chunked_context_metadata.max_seq_lens,
            chunk_seq_lens=self.chunk_seq_lens,
            chunk_seq_lens_npu=chunked_context_metadata.chunk_seq_lens_npu,
            chunk_actual_seq_lengths_kv_list=chunked_context_metadata.chunk_actual_seq_lengths_kv_list,
            workspace=chunked_context_metadata.workspace,
            padded_chunk_seq_lens_npu=padded_local_chunk_seq_lens.to(self.device, non_blocking=True),
            padded_local_chunk_seq_lens=padded_local_chunk_seq_lens.tolist(),
            local_context_lens_allranks=local_context_lens_allranks.tolist(),
            padded_local_cu_seq_lens=padded_local_cu_chunk_seq_lens_cpu.pin_memory().to(
                self.device,
                non_blocking=True,
            ),
            cu_seq_lens_lst=self.cu_seq_lens_cpu.tolist(),
            local_chunk_starts=local_chunk_starts.tolist(),
            padded_local_cu_seq_lens_lst=padded_local_cu_chunk_seq_lens_cpu.tolist(),
            pcp_global_req_indices=local_rows,
            pcp_global_block_table=block_table,
        )

    def build_decode_metadata(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
    ) -> AscendMLADecodeMetadata:
        decode_metadata = super().build_decode_metadata(common_prefix_len, common_attn_metadata)
        assert isinstance(decode_metadata, AscendMLADCPDecodeMetadata)
        dcp_local_seq_lens_cpu = common_attn_metadata.dcp_local_seq_lens_cpu
        assert dcp_local_seq_lens_cpu is not None
        seq_lens_cpu = self.seq_lens[: self.num_decodes]
        decode_metadata.update_dcp_seq_lens_cpu(
            seq_lens_cpu,
            dcp_local_seq_lens_cpu[: self.num_decodes],
            self.query_lens[: seq_lens_cpu.shape[0]],
            dcp_size=self.dcp_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=self.cp_local_block_size,
        )
        if getattr(self, "dcp_sliding_window", None) is not None:
            history_lens_cpu = common_attn_metadata.num_computed_tokens_cpu
            if history_lens_cpu is None:
                history_lens_cpu = seq_lens_cpu - self.query_lens[: seq_lens_cpu.shape[0]]
            decode_metadata.update_dcp_window(
                history_lens_cpu,
                sliding_window=self.dcp_sliding_window,
                block_size=self.dcp_window_block_size,
                max_window_blocks=self.dcp_window_max_blocks,
                dcp_size=self.dcp_size,
                dcp_rank=self.dcp_rank,
                cp_kv_cache_interleave_size=self.cp_local_block_size,
            )
        decode_metadata.dcp_mtp_attn_mask = None
        return decode_metadata


def build_dcp_window_attention_mask(
    input_positions: torch.Tensor,
    num_tokens: int,
    window_block_table: torch.Tensor,
    *,
    sliding_window: int,
    block_size: int,
    dcp_size: int,
    dcp_rank: int,
    cp_kv_cache_interleave_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map local paged columns back to global positions for each draft query."""
    num_reqs = window_block_table.shape[0]
    assert num_tokens == num_reqs * (num_tokens // num_reqs)
    query_positions = input_positions[:num_tokens].view(num_reqs, -1)
    history_ends = query_positions[:, 0]
    window_starts = (history_ends - sliding_window + 1).clamp(min=0)
    local_starts = get_dcp_local_seq_lens(
        window_starts,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
    )
    base_blocks = local_starts // block_size
    local_ends = get_dcp_local_seq_lens(
        history_ends,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
    )
    local_lens = (local_ends - base_blocks * block_size).clamp(min=0)
    local_columns = torch.arange(
        window_block_table.shape[1] * block_size,
        dtype=torch.int32,
        device=input_positions.device,
    )
    local_indices = base_blocks.unsqueeze(1) * block_size + local_columns
    global_positions = (
        local_indices // cp_kv_cache_interleave_size * (dcp_size * cp_kv_cache_interleave_size)
        + dcp_rank * cp_kv_cache_interleave_size
        + local_indices % cp_kv_cache_interleave_size
    )
    visible = (
        (global_positions.unsqueeze(1) >= query_positions.unsqueeze(-1) - sliding_window + 1)
        & (global_positions.unsqueeze(1) < history_ends.view(-1, 1, 1))
        & (local_columns.view(1, 1, -1) < local_lens.view(-1, 1, 1))
    )
    return (~visible).unsqueeze(1), visible.any(dim=-1).reshape(-1)


class AscendMlaDCPImpl(DCPImplMixin, AscendMLAImpl):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    supports_split_query_dcp = True
    can_return_lse_for_decode: bool = True
    supports_mtp_with_cp_non_trivial_interleave_size: bool = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._dcp_current_kv_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._dcp_prefill_current_kv_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        super().process_weights_after_loading(act_dtype)
        # PCP cannot consume the RoPE PROLOG_V3 workspaces. The legacy no-rope
        # MLAPO decode buffer still has a consumer with PCP enabled.
        if self.use_dcp and (
            (self.supports_prolog_v3_writer() and not self.use_pcp and not self.is_pcp_decode_sharded)
            or (self.enable_mlapo and not self.fa_quant_layer and not self.use_mla_rope and not self.enable_kv_nz)
        ):
            self._prepare_dcp_current_kv_buffers()
        if self.use_dcp:
            # The shared writer contract checks these workspaces. Prepare the
            # projections after them, still inside the loader memory profile.
            self._prepare_prolog_v3_weights_after_loading()

    def _required_dcp_current_kv_capacity(self) -> int:
        """Upper bound on query rows in a DCP decode graph."""
        decode_query_len = 1
        if self.speculative_config is not None:
            decode_query_len += self.speculative_config.num_speculative_tokens or 0
        scheduler_config = self.vllm_config.scheduler_config
        return min(
            scheduler_config.max_num_batched_tokens,
            scheduler_config.max_num_seqs * decode_query_len,
        )

    def _required_dcp_prefill_current_kv_capacity(self) -> int:
        """Upper bound on current rows in a DCP prefill graph."""
        return self.vllm_config.scheduler_config.max_num_batched_tokens

    def _allocate_dcp_current_kv_buffers(
        self,
        max_tokens: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Current-KV workspaces are consumed by MLA kernels, independently of
        # the scheduler's logical block size and DCP interleave size.
        block_size = AscendMLABackend.get_supported_kernel_block_sizes()[0]
        cache_shape = (cdiv(max_tokens, block_size), block_size, self.num_kv_heads)
        return (
            torch.empty((*cache_shape, self.kv_lora_rank), dtype=self.dtype, device=device),
            torch.empty((*cache_shape, self.qk_rope_head_dim), dtype=self.dtype, device=device),
            torch.arange(max_tokens, dtype=torch.int64, device=device),
        )

    def _prepare_dcp_current_kv_buffers(self) -> None:
        uses_prolog_v3_writer = self.supports_prolog_v3_writer()
        if self._dcp_current_kv_buffers is not None and (
            not uses_prolog_v3_writer or self._dcp_prefill_current_kv_buffers is not None
        ):
            # Graph capture stores these buffer addresses. A weight reload must
            # not replace the allocation out from under a captured graph.
            return
        assert self.fused_qkv_a_proj is not None
        device = self.fused_qkv_a_proj.weight.device
        if self._dcp_current_kv_buffers is None:
            decode_capacity = self._required_dcp_current_kv_capacity()
            if not uses_prolog_v3_writer:
                # The legacy MLAPO DCP contract retains its operator token cap.
                decode_capacity = min(decode_capacity, MLAPO_MAX_SUPPORTED_TOKENS)
            self._dcp_current_kv_buffers = self._allocate_dcp_current_kv_buffers(decode_capacity, device)
        if uses_prolog_v3_writer and self._dcp_prefill_current_kv_buffers is None:
            # Mixed batches keep decode and prefill current chunks alive until
            # their attention kernels run, so the two workspaces are disjoint.
            prefill_capacity = self._required_dcp_prefill_current_kv_capacity()
            self._dcp_prefill_current_kv_buffers = self._allocate_dcp_current_kv_buffers(prefill_capacity, device)

    def _dcp_current_kv_buffers_are_sufficient(self) -> bool:
        """Whether allocation-time buffers cover every admitted DCP graph."""
        decode_buffers = self._dcp_current_kv_buffers
        if decode_buffers is None or self._required_dcp_current_kv_capacity() > decode_buffers[2].numel():
            return False
        if not self.supports_prolog_v3_writer():
            return True
        prefill_buffers = self._dcp_prefill_current_kv_buffers
        return (
            prefill_buffers is not None
            and self._required_dcp_prefill_current_kv_capacity() <= prefill_buffers[2].numel()
        )

    def _prefill_requires_current_kv(self, attn_metadata: AscendMLAMetadata) -> bool:
        """Whether DCP prefill attention needs the complete current chunk."""
        return (
            self.use_dcp
            and attn_metadata.prefill is not None
            and attn_metadata.num_actual_tokens > attn_metadata.num_decode_tokens
        )

    @staticmethod
    def update_graph_params(
        update_stream,
        forward_context,
        num_tokens,
        vllm_config=None,
        speculative_config=None,
        draft_attn_metadatas=None,
    ):
        raise NotImplementedError("FIA and PA should be use UpdatableGraph.")

    def get_context_block_table(self, attn_metadata: AscendMLAMetadata) -> torch.Tensor:
        """Use the global PCP request table for DCP prefill KV loading."""
        if not self.use_pcp:
            return super().get_context_block_table(attn_metadata)
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata is not None
        assert prefill_metadata.chunked_context is not None
        assert isinstance(prefill_metadata.chunked_context, DCPChunkedContextMetadata)
        assert prefill_metadata.chunked_context.pcp_global_block_table is not None
        return prefill_metadata.chunked_context.pcp_global_block_table

    def get_context_seq_len_npu(self, index: int, attn_metadata: AscendMLAMetadata):
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata is not None
        assert prefill_metadata.chunked_context is not None
        assert isinstance(prefill_metadata.chunked_context, DCPChunkedContextMetadata)
        assert prefill_metadata.chunked_context.padded_chunk_seq_lens_npu is not None
        iters = len(prefill_metadata.chunked_context.seq_tot)
        assert 0 <= index < iters
        return prefill_metadata.chunked_context.padded_chunk_seq_lens_npu[index]

    def reorg_decode_q(self, decode_q_nope, decode_q_pe):
        if getattr(self, "dcp_q_replicate_enabled", False):
            expected_heads = self.num_heads * self.dcp_size
            if decode_q_nope.shape[1] != expected_heads or decode_q_pe.shape[1] != expected_heads:
                raise ValueError("DCP replicated Q must contain the complete group head set")
            return decode_q_nope, decode_q_pe
        return self._dcp_all_gather_fragments(
            decode_q_nope,
            decode_q_pe,
            dim=1,
        )

    def _decode_requires_current_kv(self, attn_metadata: AscendMLAMetadata) -> bool:
        if attn_metadata.external_flashmla is not None:
            return attn_metadata.external_flashmla.current is not None
        return use_history_current_split_decode(
            attn_metadata,
            is_draft_model=_EXTRA_CTX.is_draft_model,
            is_draft_model_prefill=_EXTRA_CTX.is_draft_model_prefill,
            use_spec_decode=self.speculative_config is not None,
        )

    def _forward_external_flashmla(self, preprocessed, fused_cache, metadata):
        assert metadata.external_flashmla is not None
        if not isinstance(fused_cache, torch.Tensor) and not getattr(self, "use_a3_mla_sink", False):
            raise RuntimeError("DCP FlashMLA requires the original fused BBND cache")
        # The framework owns stream ordering, exchange, reduction and V-up.
        return self._forward_decode_split_attention(
            preprocessed.ql_nope,
            preprocessed.q_pe,
            fused_cache,
            None,
            preprocessed.current_k_nope,
            preprocessed.current_k_pe,
            fused_cache[0].shape[1] if isinstance(fused_cache, tuple) else fused_cache.shape[1],
            metadata,
            q_descale=preprocessed.dequant_scale_q_nope,
        )

    def _prepare_dcp_flashmla_window(self, flash, q_nope, q_pe, k_nope, k_pe, history_cache):
        """Pack only the partial boundary page and visible current prefix."""
        current = flash.current
        assert current is not None
        assert current.current_sources is not None
        assert current.boundary_slots is not None and current.boundary_sources is not None
        if current.query is not None:
            current.query[..., : self.kv_lora_rank].copy_(q_nope)
            current.query[..., self.kv_lora_rank :].copy_(q_pe)
        source_cache = history_cache[0] if isinstance(history_cache, tuple) else history_cache
        block_size = source_cache.shape[1]
        boundary_pages = torch.div(current.boundary_sources.flatten(), block_size, rounding_mode="floor")
        boundary_offsets = current.boundary_sources.flatten() % block_size
        source_tokens = current.current_sources.flatten()
        if isinstance(current.cache, tuple):
            assert isinstance(history_cache, tuple)
            components = (
                (current.cache[0], history_cache[0], k_nope[:, 0]),
                (current.cache[1], history_cache[1], k_pe[:, 0]),
            )
            for scratch_cache, persistent_cache, current_kv in components:
                scratch = scratch_cache.view(-1, scratch_cache.shape[-1])
                boundary_kv = persistent_cache[boundary_pages, boundary_offsets, 0]
                scratch.index_copy_(0, current.boundary_slots.flatten(), boundary_kv)
                scratch.index_copy_(0, current.slots.flatten(), current_kv.index_select(0, source_tokens))
            return
        assert isinstance(current.cache, torch.Tensor) and isinstance(history_cache, torch.Tensor)
        scratch = current.cache.view(-1, self.kv_lora_rank + self.qk_rope_head_dim)
        boundary_kv = history_cache[boundary_pages, boundary_offsets, 0]
        scratch.index_copy_(0, current.boundary_slots.flatten(), boundary_kv)
        current_kv = torch.cat((k_nope, k_pe), dim=-1)[:, 0]
        scratch.index_copy_(0, current.slots.flatten(), current_kv.index_select(0, source_tokens))

    def _prepare_dcp_flashmla_current(self, flash, q_nope, q_pe, k_nope, k_pe, history_cache=None):
        """Stage current KV and Q on the main stream before history packing."""
        current = flash.current
        assert current is not None
        assert k_nope is not None and k_pe is not None
        if getattr(current, "boundary_sources", None) is not None:
            assert history_cache is not None
            self._prepare_dcp_flashmla_window(flash, q_nope, q_pe, k_nope, k_pe, history_cache)
            return
        if self.use_quant_flashmla and (k_nope.dtype != current.cache.dtype or k_pe.dtype != current.cache.dtype):
            raise RuntimeError("QuantFlashMLA DCP current KV must use the writer's quantized FP8 rows")
        if isinstance(current.cache, tuple):
            content_cache, rope_cache = current.cache
        else:
            content_cache = current.cache[..., : self.kv_lora_rank]
            rope_cache = current.cache[..., self.kv_lora_rank :]
        torch_npu.npu_scatter_pa_kv_cache(
            key=k_nope.reshape(-1, 1, self.kv_lora_rank).contiguous(),
            value=k_pe.reshape(-1, 1, self.qk_rope_head_dim).contiguous(),
            key_cache=content_cache,
            value_cache=rope_cache,
            slot_mapping=current.slots,
            cache_mode="Norm",
        )
        if current.query is not None:
            current.query[..., : self.kv_lora_rank].copy_(q_nope)
            current.query[..., self.kv_lora_rank :].copy_(q_pe)

    def _run_dcp_flashmla_attention(self, flash, q_nope, q_pe, k_nope, k_pe, *, attention_kind, q_descale=None):
        """Adapt FlashMLA to TND/TN1; current KV/Q must already be staged."""
        if attention_kind is CPKVScope.CURRENT:
            current = flash.current
            assert current is not None
            query, cache = current.query, current.cache
            adapter, schedule = current.adapter, current.schedule
            block_table, attn_mask = current.block_table, current.attn_mask
            cache_lens = getattr(current, "cache_lens", None)
            if cache_lens is None:
                cache_lens = flash.used_q
            output_mask = getattr(current, "output_mask", None)
        else:
            query, cache = flash.query, k_nope
            adapter, schedule = flash.adapter, flash.schedule
            block_table, cache_lens, attn_mask = flash.block_table, flash.cache_lens, None
            output_mask = getattr(flash, "output_mask", None)
            if query is not None:
                query[..., : self.kv_lora_rank].copy_(q_nope)
                query[..., self.kv_lora_rank :].copy_(q_pe)
        if query is None:
            query = (q_nope, q_pe)
        scale_kwargs = {}
        if self.use_quant_flashmla:
            if q_descale is None:
                raise RuntimeError("QuantFlashMLA DCP requires the query descale for the selected heads")
            scale_kwargs = {
                "q_descale": q_descale.reshape(query.shape[0], query.shape[1]).contiguous(),
                "k_descale": self.fak_descale_float.view(1),
            }
        if attention_kind is CPKVScope.CURRENT and getattr(current, "cu", None) is not None:
            cu, used_q = current.cu, current.used_q
        else:
            cu, used_q = flash.cu, flash.used_q
        output, lse = adapter.attention(
            query,
            cache,
            block_table=block_table,
            cache_seqlens=cache_lens,
            cu_seqlens_q=cu,
            seqused_q=used_q,
            metadata=schedule,
            attn_mask=attn_mask,
            **({"output_mask": output_mask, "normalize_output": False} if output_mask is not None else {}),
            **scale_kwargs,
        )
        return output.transpose(0, 1), lse.transpose(0, 1).unsqueeze(-1)

    def _run_dcp_mtp_split_attention_op(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        attn_mask: torch.Tensor | None,
        sparse_mode: int,
        block_table: torch.Tensor | None,
        block_size: int,
        actual_seq_lengths: list[int],
        actual_seq_lengths_kv: list[int],
        attention_kind: CPKVScope,
        pre_tokens: int | None = None,
        next_tokens: int | None = None,
        inner_precise: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = q_nope.size(0)
        num_heads = q_nope.size(1)
        common_kwargs = {
            "query_rope": q_pe,
            "key_rope": k_pe,
            "num_query_heads": num_heads,
            "num_key_value_heads": self.num_kv_heads,
            "input_layout": "TND",
            "atten_mask": attn_mask,
            "sparse_mode": sparse_mode,
            "softmax_scale": self.scale,
            "actual_seq_qlen": actual_seq_lengths,
            "actual_seq_kvlen": actual_seq_lengths_kv,
            "return_softmax_lse": True,
        }
        if block_table is not None:
            common_kwargs["block_table"] = block_table
            common_kwargs["block_size"] = block_size
        if pre_tokens is not None:
            common_kwargs["pre_tokens"] = pre_tokens
        if next_tokens is not None:
            common_kwargs["next_tokens"] = next_tokens
        if inner_precise is not None:
            common_kwargs["inner_precise"] = inner_precise

        if not _EXTRA_CTX.capturing:
            return torch_npu.npu_fused_infer_attention_score_v2(
                q_nope,
                k_nope,
                k_nope,
                **common_kwargs,
            )

        assert self.layer_name is not None
        workspace = get_capture_resource(
            (MLADCPParamProvider, attention_kind, q_nope.shape, k_nope.shape, q_pe.shape, k_pe.shape),
            lambda: torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                q_nope, k_nope, k_nope, **common_kwargs
            ),
        )
        attn_output = torch.empty_like(q_nope)
        softmax_lse = torch.empty((num_tokens, num_heads, 1), dtype=torch.float, device=q_nope.device)
        register_task(
            torch_npu.npu_fused_infer_attention_score_v2.out,
            {
                "query": q_nope,
                "key": k_nope,
                "value": k_nope,
                **common_kwargs,
                "workspace": workspace,
                "out": [attn_output, softmax_lse],
            },
            MLADCPParamProvider(self.layer_name, attention_kind, num_tokens),
        )
        return attn_output, softmax_lse

    def _forward_decode_split_attention(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        cache_k_nope: torch.Tensor,
        cache_k_pe: torch.Tensor | None,
        current_k_nope: torch.Tensor | None,
        current_k_pe: torch.Tensor | None,
        block_size: int,
        attn_metadata: AscendMLAMetadata,
        *,
        q_descale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        flash = getattr(attn_metadata, "external_flashmla", None)
        decode_meta = attn_metadata.decode
        if flash is None:
            assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
            assert decode_meta.cp_history_seq_len is not None
            assert decode_meta.actual_seq_lengths_q is not None

        num_tokens = q_nope.size(0)
        num_heads = q_nope.size(1)
        q_nope = q_nope.view(num_tokens, num_heads, -1).contiguous()
        q_pe = q_pe.view(num_tokens, num_heads, -1)
        if self.use_quant_flashmla:
            if q_descale is None or q_descale.shape != q_nope.shape[:2]:
                raise ValueError("QuantFlashMLA DCP query descale must match the gathered token/head axes")
        if flash is None:
            assert cache_k_pe is not None
            history_k_nope = cache_k_nope.view(-1, self.num_kv_heads, block_size, self.kv_lora_rank)
            history_k_pe = cache_k_pe.view(-1, self.num_kv_heads, block_size, self.qk_rope_head_dim)
        else:
            # FlashMLA consumes the original paged cache, including its strides.
            history_k_nope, history_k_pe = cache_k_nope, None

        has_current = flash is None or flash.current is not None
        windowed_flashmla = (
            has_current and flash is not None and getattr(flash.current, "boundary_sources", None) is not None
        )
        if has_current:
            assert current_k_nope is not None and current_k_pe is not None
            if windowed_flashmla:
                # The scratch cache holds this rank's window boundary, not a
                # replicated current chunk. Its gathered heads must be exchanged.
                current_q_nope, current_q_pe = q_nope, q_pe
                current_q_descale = q_descale
            else:
                current_q_nope, current_q_pe = self._local_decode_query(q_nope, q_pe, num_heads=self.num_heads)
                current_q_descale = (
                    self._local_decode_query(q_descale, num_heads=self.num_heads)[0]
                    if self.use_quant_flashmla
                    else None
                )
            current_k_nope = current_k_nope.view(num_tokens, self.num_kv_heads, self.kv_lora_rank).contiguous()
            current_k_pe = current_k_pe.view(num_tokens, self.num_kv_heads, self.qk_rope_head_dim).contiguous()

        if flash is None:
            assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
            assert decode_meta.actual_seq_lengths_q is not None
            assert decode_meta.cp_history_seq_len is not None
            assert history_k_pe is not None
            history_mask = None
            history_valid = None
            history_block_table = decode_meta.block_table
            history_seq_len = decode_meta.cp_history_seq_len
            if decode_meta.cp_window_block_table is not None:
                assert self.sliding_window is not None
                assert decode_meta.cp_window_history_seq_len is not None
                history_block_table = decode_meta.cp_window_block_table
                history_seq_len = decode_meta.cp_window_history_seq_len
                history_mask, history_valid = build_dcp_window_attention_mask(
                    decode_meta.input_positions,
                    num_tokens,
                    history_block_table,
                    sliding_window=self.sliding_window,
                    block_size=block_size,
                    dcp_size=self.dcp_size,
                    dcp_rank=self.dcp_rank,
                    cp_kv_cache_interleave_size=self.vllm_config.parallel_config.cp_kv_cache_interleave_size,
                )
            history_output, history_lse = self._run_dcp_mtp_split_attention_op(
                q_nope,
                q_pe,
                history_k_nope,
                history_k_pe,
                attn_mask=history_mask,
                sparse_mode=0,
                block_table=history_block_table,
                block_size=block_size,
                actual_seq_lengths=decode_meta.actual_seq_lengths_q,
                actual_seq_lengths_kv=history_seq_len,
                attention_kind=CPKVScope.HISTORY,
                inner_precise=2 if history_mask is not None else None,
            )
            if history_valid is not None:
                history_valid = history_valid.view(num_tokens, 1, 1)
                history_output = torch.where(history_valid, history_output, 0)
                history_lse = torch.where(history_valid, history_lse, -torch.inf)
        else:
            history_output, history_lse = self._run_dcp_flashmla_attention(
                flash,
                q_nope,
                q_pe,
                history_k_nope,
                history_k_pe,
                attention_kind=CPKVScope.HISTORY,
                q_descale=q_descale,
            )

        # Stage FlashMLA's current KV and Q on the main stream so its AIV
        # scatter/copies cannot contend with history output packing. Only
        # current attention overlaps packing and exchange on the side stream.
        main_stream = torch.npu.current_stream()
        current_output = current_lse = None
        if has_current:
            if flash is not None:
                self._prepare_dcp_flashmla_current(
                    flash,
                    current_q_nope,
                    current_q_pe,
                    current_k_nope,
                    current_k_pe,
                    history_cache=history_k_nope,
                )
            attn_stream = cp_decode_comm_stream()
            current_inputs_ready = main_stream.record_event()
            current_tensors: tuple[torch.Tensor | None, ...] = (
                current_q_nope,
                current_q_pe,
                current_k_nope,
                current_k_pe,
                current_q_descale,
            )
            if flash is None:
                assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
                current_tensors += (decode_meta.attn_mask,)
            else:
                current = flash.current
                assert current is not None
                current_caches = current.cache if isinstance(current.cache, tuple) else (current.cache,)
                current_tensors += current_caches
                current_tensors += (
                    current.query,
                    current.schedule,
                    current.block_table,
                    current.slots,
                    current.attn_mask,
                    getattr(current, "output_mask", None),
                    getattr(current, "cache_lens", None),
                    getattr(current, "cu", None),
                    getattr(current, "used_q", None),
                    getattr(current, "current_sources", None),
                    getattr(current, "boundary_slots", None),
                    getattr(current, "boundary_sources", None),
                    flash.cu,
                    flash.used_q,
                    flash.token_live,
                )
            for tensor in current_tensors:
                if tensor is not None:
                    tensor.record_stream(attn_stream)
            with torch.npu.stream(attn_stream):
                attn_stream.wait_event(current_inputs_ready)
                if flash is None:
                    assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
                    assert decode_meta.actual_seq_lengths_q is not None
                    windowed_current = decode_meta.cp_window_block_table is not None
                    current_output, current_lse = self._run_dcp_mtp_split_attention_op(
                        current_q_nope,
                        current_q_pe,
                        current_k_nope,
                        current_k_pe,
                        attn_mask=decode_meta.attn_mask,
                        sparse_mode=4 if windowed_current else 3,
                        block_table=None,
                        block_size=0,
                        actual_seq_lengths=decode_meta.actual_seq_lengths_q,
                        actual_seq_lengths_kv=decode_meta.actual_seq_lengths_q,
                        attention_kind=CPKVScope.CURRENT,
                        pre_tokens=self.sliding_window - 1 if windowed_current else None,
                        next_tokens=0 if windowed_current else None,
                    )
                else:
                    current_output, current_lse = self._run_dcp_flashmla_attention(
                        flash,
                        current_q_nope,
                        current_q_pe,
                        current_k_nope,
                        current_k_pe,
                        attention_kind=CPKVScope.CURRENT,
                        q_descale=current_q_descale,
                    )
                current_attn_done = attn_stream.record_event()
            current_output.record_stream(main_stream)
            current_lse.record_stream(main_stream)

        if windowed_flashmla:
            main_stream.wait_event(current_attn_done)
            # Fold full pages and the local boundary before the sole DCP
            # exchange. FP32 packing preserves the LSE needed by that exchange.
            history_dtype = history_output.dtype
            packed_history = torch.cat((history_output.float(), history_lse), dim=-1).unsqueeze(0).contiguous()
            combined = fused_dcp_lse_combine(
                packed_history,
                self.kv_lora_rank,
                scatter_dim=1,
                return_lse=True,
                local_output=current_output,
                local_lse=current_lse,
                local_output_mask=getattr(flash.current, "output_mask", None),
            )
            history_output = combined[..., : self.kv_lora_rank].to(history_dtype)
            history_lse = combined[..., self.kv_lora_rank :]
            current_output = current_lse = None

        history_recv = self._merge_dcp_attention_output(
            history_output,
            history_lse,
            defer_combine=True,
            output_mask=getattr(flash, "output_mask", None),
        )
        if has_current and not windowed_flashmla:
            main_stream.wait_event(current_attn_done)
        # Ordinary DSpark current KV is replicated and contributes only to its
        # local heads. Windowed FlashMLA was folded into history above instead.
        attn_output = fused_dcp_lse_combine(
            history_recv,
            self.kv_lora_rank,
            scatter_dim=1,
            local_output=current_output,
            local_lse=current_lse,
            **(
                {"local_output_mask": flash.current.output_mask}
                if current_output is not None
                and flash is not None
                and getattr(flash.current, "output_mask", None) is not None
                else {}
            ),
        )
        return self._v_up_proj_batch_major(attn_output)

    def _forward_decode(
        self,
        decode_preprocess_res: DecodeMLAPreprocessResult,
        block_size: int,
        attn_metadata: AscendMLAMetadata,
    ) -> torch.Tensor:
        if self._decode_requires_current_kv(attn_metadata):
            return self._forward_decode_split_attention(
                decode_preprocess_res.ql_nope,
                decode_preprocess_res.q_pe,
                decode_preprocess_res.k_nope,
                decode_preprocess_res.k_pe,
                decode_preprocess_res.current_k_nope,
                decode_preprocess_res.current_k_pe,
                block_size,
                attn_metadata,
            )
        q_nope = decode_preprocess_res.ql_nope
        q_pe = decode_preprocess_res.q_pe
        k_nope = decode_preprocess_res.k_nope
        k_pe = decode_preprocess_res.k_pe
        assert q_nope is not None and q_pe is not None
        assert k_nope is not None and k_pe is not None
        decode_meta = attn_metadata.decode
        assert decode_meta is not None
        assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
        num_tokens = q_nope.size(0)
        # shape of knope/k_pe for npu graph mode should be:
        # [num_blocks, num_kv_heads, block_size, self.kv_lora_rank/self.qk_rope_head_dim]
        num_heads = q_nope.size(1)
        # Use DCP-local computed token counts to build sequence lengths and masks.
        k_nope = k_nope.view(-1, self.num_kv_heads, block_size, self.kv_lora_rank)
        k_pe = k_pe.view(-1, self.num_kv_heads, block_size, self.qk_rope_head_dim)

        actual_seq_lengths = None
        input_layout = "BNSD"

        if (
            attn_metadata.attn_state
            in [
                AscendAttentionState.SpecDecoding,
                AscendAttentionState.ChunkedPrefill,
                AscendAttentionState.DecodeOnly,
                AscendAttentionState.PrefillCacheHit,
            ]
            and self.speculative_config is not None
        ):
            input_layout = "BSND"
            num_decodes = attn_metadata.num_decodes
            # TODO: If the driver is upgraded later, the contiguous function can be deleted.
            q_nope = q_nope.view(num_decodes, -1, q_nope.shape[1], q_nope.shape[-1]).contiguous()
            q_pe = q_pe.view(num_decodes, -1, q_pe.shape[1], q_pe.shape[-1])
            sparse_mode = 0
            spec_attn_mask = decode_meta.dcp_mtp_attn_mask if attn_metadata.causal else None
            query_lens = attn_metadata.query_lens
            assert query_lens is not None
            decode_query_lens = query_lens[:num_decodes]
            assert sum(decode_query_lens) == num_tokens
            # This function only runs the decode sub-batch. A mixed
            # decode/prefill batch still carries query lengths for every
            # request in the common metadata, but FIA requires the query-length
            # list to match the decode batch dimension and block table.
            actual_seq_lengths = decode_query_lens
        else:
            q_nope = q_nope.view(num_tokens, num_heads, 1, -1).contiguous()
            q_pe = q_pe.view(num_tokens, num_heads, 1, -1)
            sparse_mode = 0
            spec_attn_mask = None

        common_kwargs = {
            "query_rope": q_pe,
            "key_rope": k_pe,
            "num_query_heads": num_heads,
            "num_key_value_heads": self.num_kv_heads,
            "input_layout": input_layout,
            "atten_mask": spec_attn_mask,
            "sparse_mode": sparse_mode,
            "softmax_scale": self.scale,
            "block_table": decode_meta.block_table,
            "block_size": block_size,
            "actual_seq_qlen": actual_seq_lengths,
            "actual_seq_kvlen": decode_meta.cp_seq_len,
            "return_softmax_lse": True,
        }

        if _EXTRA_CTX.capturing:
            assert self.layer_name is not None
            workspace = get_capture_resource(
                (
                    MLADCPParamProvider,
                    CPKVScope.FULL,
                    input_layout,
                    q_nope.shape,
                    k_nope.shape,
                    q_pe.shape,
                    k_pe.shape,
                ),
                lambda: torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                    q_nope, k_nope, k_nope, **common_kwargs
                ),
            )
            attn_output = torch.empty_like(q_nope)
            if input_layout == "BSND":
                num_decodes = attn_metadata.num_decodes
                softmax_lse = torch.empty(
                    (num_decodes, num_heads, q_nope.shape[1], 1), dtype=torch.float, device=q_nope.device
                )
            elif input_layout == "BNSD":
                softmax_lse = torch.empty((num_tokens, num_heads, 1, 1), dtype=torch.float, device=q_nope.device)
            else:
                softmax_lse = torch.empty((num_tokens, num_heads, 1), dtype=torch.float, device=q_nope.device)

            register_task(
                torch_npu.npu_fused_infer_attention_score_v2.out,
                {
                    "query": q_nope,
                    "key": k_nope,
                    "value": k_nope,
                    **common_kwargs,
                    "workspace": workspace,
                    "out": [attn_output, softmax_lse],
                },
                MLADCPParamProvider(self.layer_name, CPKVScope.FULL, num_tokens),
            )
        else:
            attn_output, softmax_lse = torch_npu.npu_fused_infer_attention_score_v2(
                q_nope,
                k_nope,
                k_nope,
                **common_kwargs,
            )
        if input_layout == "BSND":
            attn_output = attn_output.view(-1, attn_output.shape[2], attn_output.shape[3])
            softmax_lse = softmax_lse.transpose(1, 2).reshape(-1, softmax_lse.shape[1], 1)

        if input_layout == "BNSD":
            B_attn, N_attn, S, D = attn_output.shape
            B_lse, N_lse, Q_S, _ = softmax_lse.shape

            attn_output = attn_output.permute(0, 2, 1, 3).reshape(B_attn * S, N_attn, D)
            softmax_lse = softmax_lse.permute(0, 2, 1, 3).reshape(B_lse * Q_S, N_lse, 1)

        # Update out&lse
        attn_output = self._merge_dcp_attention_output(attn_output, softmax_lse)
        return self._v_up_proj_batch_major(attn_output)

    def _reorg_kvcache(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        chunked_context: ChunkedContextMetadata,
        chunk_idx: int,
        toks: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        reorg and unpad kvcache after cp local gather to tp layout for attn kernel.
        e.g.
        kv_c_normed in rank0 = [T0_0, T0_1, T0_2, T0_3, T1_0, T1_1, ...]
        kv_c_normed in rank1 = [T0_4, T0_5, pad, pad, T1_2, pad, ...]
        allgatered_kv_c_normed = [T0_0, T0_1, T0_2, T0_3, T1_0, T1_1, ...,
                                T0_4, T0_5, pad, pad, T1_2, pad, ...]
        -> reorganized_kv_c_normed = [T0_0, T0_1, T0_2, T0_3, T0_4, T0_5,
                                    T1_0, T1_1, T1_2, ...]
        Args:
            padded_local_chunk_seq_lens_lst: local chunk context lengths
                under current CP rank.
            local_context_lens_allranks: local context lengths on each CP rank.
            sum_seq_len: the sum of cp_chunk_seq_lens_lst.
            max_seq_len: the max value of cp_chunk_seq_lens_lst.
            local_chunk_starts: per-request offsets in each rank's local cache.
            chunk_idx: chunk idx of chunked_prefill.
            toks: the number of tokens for local gather cache.
        """
        assert isinstance(chunked_context, DCPChunkedContextMetadata)
        assert chunked_context.padded_local_chunk_seq_lens is not None
        assert chunked_context.local_context_lens_allranks is not None
        assert chunked_context.cu_seq_lens_lst is not None
        assert chunked_context.max_seq_lens is not None
        assert chunked_context.local_chunk_starts is not None

        padded_local_chunk_seq_lens_lst = chunked_context.padded_local_chunk_seq_lens[chunk_idx]
        local_context_lens_allranks = chunked_context.local_context_lens_allranks
        sum_seq_len = chunked_context.cu_seq_lens_lst[chunk_idx][-1]
        max_seq_len = chunked_context.max_seq_lens[chunk_idx]
        local_chunk_starts = chunked_context.local_chunk_starts[chunk_idx]
        cache_kv_c_k_pe = torch.cat([kv_c_normed, k_pe], dim=-1)
        cache_kv_c_k_pe = self._dcp_all_gather(cache_kv_c_k_pe, 0)

        allgatered_kv_c_normed, allgatered_k_pe = cache_kv_c_k_pe.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )

        kv_c_segments = []
        k_pe_segments = []
        src_token_idx = 0
        max_seq_len_check = 0
        for row, local_context_lens in enumerate(local_context_lens_allranks):
            source_row = (
                chunked_context.pcp_global_req_indices[row]
                if chunked_context.pcp_global_req_indices is not None
                else row
            )
            padded_local_chunk_seq_len = padded_local_chunk_seq_lens_lst[source_row]
            if chunked_context.pcp_global_req_indices is not None:
                assert chunked_context.padded_local_cu_seq_lens_lst is not None
                src_token_idx = chunked_context.padded_local_cu_seq_lens_lst[chunk_idx][source_row]
            cur_seq_len = 0
            for rank, local_context_len in enumerate(local_context_lens):
                local_chunk_len = min(
                    max(0, local_context_len - local_chunk_starts[source_row]),
                    padded_local_chunk_seq_len,
                )
                if local_chunk_len != 0:
                    src_start = rank * toks + src_token_idx
                    kv_c_segment = allgatered_kv_c_normed[src_start : src_start + local_chunk_len]
                    k_pe_segment = allgatered_k_pe[src_start : src_start + local_chunk_len]
                    kv_c_segments.append(kv_c_segment)
                    k_pe_segments.append(k_pe_segment)
                    cur_seq_len += local_chunk_len
            max_seq_len_check = max(max_seq_len_check, cur_seq_len)
            src_token_idx += padded_local_chunk_seq_len
        if not kv_c_segments:
            return kv_c_normed[:0], k_pe[:0]
        reorganized_kv_c_normed = torch.cat(kv_c_segments, dim=0)
        reorganized_k_pe = torch.cat(k_pe_segments, dim=0)
        assert reorganized_kv_c_normed.shape[0] == sum_seq_len, (
            "DCP MLA KV reorg length mismatch: "
            f"actual={reorganized_kv_c_normed.shape[0]}, "
            f"expected={sum_seq_len}, chunk_idx={chunk_idx}, "
            f"toks={toks}, local_chunk_starts={local_chunk_starts}, "
            f"padded_local_chunk_seq_lens="
            f"{padded_local_chunk_seq_lens_lst}, "
            f"local_context_lens_allranks="
            f"{local_context_lens_allranks}, "
            f"cu_seq_lens={chunked_context.cu_seq_lens_lst[chunk_idx]}, "
            f"max_seq_len={max_seq_len}, "
            f"max_seq_len_check={max_seq_len_check}"
        )
        assert reorganized_k_pe.shape[0] == sum_seq_len
        assert max_seq_len_check == max_seq_len
        return reorganized_kv_c_normed, reorganized_k_pe
