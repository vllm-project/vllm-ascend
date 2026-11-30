from dataclasses import dataclass
from math import lcm
from typing import NamedTuple

import numpy as np
import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.distributed import get_dcp_group
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

# isort: off
from vllm_ascend.attention.mla_v1 import (
    MLA_KERNEL_BLOCK_SIZE,
    ChunkedContextMetadata,
    DecodeMLAPreprocessResult,
    AscendMLADecodeMetadata,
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
from vllm_ascend.attention.utils import MLAPO_MAX_SUPPORTED_TOKENS, AscendCommonAttentionMetadata
from vllm_ascend.compilation.acl_graph import (
    get_draft_graph_params,
    get_draft_graph_prefill_params,
    get_graph_params,
    update_draft_graph_params_workspaces,
    update_draft_graph_prefill_params_workspaces,
    update_graph_params_workspaces,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start
from vllm_ascend.ops.triton.dcp.dcp_a2a import fused_dcp_lse_combine
from vllm_ascend.utils import cp_decode_comm_stream, weak_ref_tensors


class MLASplitAttentionGraphParams(NamedTuple):
    """One split attention task and its layer metadata identity."""

    attention_params: tuple
    attention_kind: CPKVScope
    layer_name: str


@dataclass
class DCPChunkedContextMetadata(ChunkedContextMetadata):
    """MLA chunk metadata for DCP-local context shards."""

    padded_chunk_seq_lens_npu: torch.Tensor = None
    padded_local_chunk_seq_lens: list[list[int]] | None = None
    local_context_lens_allranks: list[list[int]] | None = None
    padded_local_cu_seq_lens: torch.Tensor = None
    cu_seq_lens_lst: list[list[int]] | None = None
    chunk_size: int | None = None
    padded_local_cu_seq_lens_lst: list[list[int]] | None = None
    pcp_global_req_indices: list[int] | None = None
    pcp_global_block_table: torch.Tensor | None = None
    # Per-chunk offsets in the gathered buffer, indexed by logical DCP rank.
    kv_rank_offsets: list[list[int]] | None = None


@dataclass
class AscendMLADCPDecodeMetadata(AscendMLADecodeMetadata):
    """MLA decode metadata fields used only by DCP."""

    cp_seq_len: list[int] | None = None
    dcp_mtp_attn_mask: torch.Tensor = None
    cp_history_seq_len: list[int] | None = None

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
    consumes_pcp_context = True
    # Non-causal block drafters (e.g. DSpark) attend to all DCP-local KV.
    # Causal multi-token queries still need history/current split attention.
    supports_non_causal_multi_token_dcp = True

    @staticmethod
    def determine_chunk_alignment(vllm_config: VllmConfig) -> int:
        parallel_config = vllm_config.parallel_config
        dcp_size = parallel_config.decode_context_parallel_size
        # A global chunk is compressed by DCP before GatherPa reads it. Align
        # the resulting local offset, not only the global interleave cycle.
        return lcm(
            vllm_config.cache_config.block_size,
            parallel_config.cp_kv_cache_interleave_size * dcp_size,
            MLA_KERNEL_BLOCK_SIZE * dcp_size,
        )

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
        workspace_size = AscendMLAMetadataBuilder.determine_chunked_prefill_workspace_size(vllm_config)
        parallel_config = vllm_config.parallel_config
        dcp_size = parallel_config.decode_context_parallel_size
        chunk_alignment = AscendMlaDCPMetadataBuilder.determine_chunk_alignment(vllm_config)
        # PCP's shared plan halves the default budget for two local fragments
        # per global request. Pure DCP also needs one aligned chunk per request.
        fragment_factor = 2 if parallel_config.prefill_context_parallel_size > 1 and dcp_size > 1 else 1
        min_workspace_size = fragment_factor * vllm_config.scheduler_config.max_num_seqs * chunk_alignment
        return cdiv(max(workspace_size, min_workspace_size), dcp_size) * dcp_size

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
        # ProcessGroup payloads follow sorted global ranks. Keep logical DCP
        # rank order for attention and translate it into source offsets below.
        dcp_ranks = get_dcp_group().ranks
        collective_ranks = sorted(dcp_ranks)
        self.dcp_collective_rank_order = [collective_ranks.index(rank) for rank in dcp_ranks]
        self.cp_local_block_size = vllm_config.parallel_config.cp_kv_cache_interleave_size
        self.cp_virtual_block_size = self.cp_local_block_size * self.dcp_size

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
        if not self.pcp_enabled or context is None or not context.global_batch.is_prefilling_np.any():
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
    ):
        context_lens_cpu = (self.seq_lens - self.query_lens)[self.num_decodes : common_attn_metadata.num_reqs]
        gather_lens = context_lens_cpu if chunk_plan_lens_cpu is None else chunk_plan_lens_cpu
        use_default_chunk_workspace = chunk_workspace_size is None
        if chunk_workspace_size is None:
            chunk_workspace_size = self.chunked_prefill_workspace_size
        local_rows = None
        block_table = None
        if self.pcp_enabled and self.dcp_enabled:
            pcp_gather_lens, local_rows, block_table = self._get_pcp_prefill_kv_inputs()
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
        padded_local_context_lens_cpu = cdiv(gather_lens, self.cp_virtual_block_size) * self.cp_local_block_size
        padded_local_max_context_chunk_across_ranks = (
            cdiv(self.max_context_chunk, self.cp_virtual_block_size) * self.cp_local_block_size
        )
        local_chunk_starts = (
            torch.arange(self.num_chunks, dtype=torch.int32).unsqueeze(1).expand(-1, num_context_rows)
            * padded_local_max_context_chunk_across_ranks
        )
        local_chunk_ends = torch.min(
            padded_local_context_lens_cpu.unsqueeze(0),
            local_chunk_starts + padded_local_max_context_chunk_across_ranks,
        )
        padded_local_chunk_seq_lens = (local_chunk_ends - local_chunk_starts).clamp(min=0)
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
            starts_cpu=local_chunk_starts,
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
            chunk_size=padded_local_max_context_chunk_across_ranks,
            padded_local_cu_seq_lens_lst=padded_local_cu_chunk_seq_lens_cpu.tolist(),
            pcp_global_req_indices=local_rows,
            pcp_global_block_table=block_table,
            kv_rank_offsets=[[rank * toks for rank in self.dcp_collective_rank_order] for toks in seq_tot],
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
        decode_metadata.dcp_mtp_attn_mask = None
        return decode_metadata


class AscendMlaDCPImpl(DCPImplMixin, AscendMLAImpl):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    can_return_lse_for_decode: bool = True
    supports_mtp_with_cp_non_trivial_interleave_size: bool = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._dcp_current_kv_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._dcp_prefill_current_kv_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        super().process_weights_after_loading(act_dtype)
        if getattr(self, "kimi_c8_static_fp8", False):
            return
        # PCP cannot consume the RoPE PROLOG_V3 workspaces. The legacy no-rope
        # MLAPO decode buffer still has a consumer with PCP enabled.
        if self.dcp_enabled and (
            (self.supports_prolog_v3_writer() and not self.pcp_enabled and not self.is_pcp_decode_sharded)
            or (self.enable_mlapo and not self.fa_quant_layer and not self.use_mla_rope and not self.enable_kv_nz)
        ):
            self._prepare_dcp_current_kv_buffers()
        if self.dcp_enabled:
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
        native_pages = getattr(self, "use_flashmla", False) or getattr(self, "_kimi_c8_enabled", False)
        block_size = (
            MLA_KERNEL_BLOCK_SIZE
            if getattr(self, "is_draft_cache", False) or not native_pages
            else self.vllm_config.cache_config.block_size
        )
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
            self.dcp_enabled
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
        if _EXTRA_CTX.is_draft_model:
            if _EXTRA_CTX.is_draft_model_prefill:
                graph_params = get_draft_graph_prefill_params()
            else:
                graph_params = get_draft_graph_params()
            attn_metadata = draft_attn_metadatas
            attn_keys = [
                key
                for key, metadata in attn_metadata[0].items()
                if getattr(metadata, "decode", None) is not None
                and getattr(metadata, "external_flashmla", None) is None
                and getattr(metadata, "c8_static_fp8", False) is not True
            ]
        else:
            graph_params = get_graph_params()
            attn_metadata = forward_context.attn_metadata
            attn_keys = [
                key
                for key, metadata in attn_metadata.items()
                if getattr(metadata, "decode", None) is not None
                and getattr(metadata, "external_flashmla", None) is None
                and getattr(metadata, "c8_static_fp8", False) is not True
            ]
        # FIXME: Behold! We are using a temporary hack here to update the args
        # for each layer's attention op in the graph.
        num_layers = len(attn_keys)
        if num_layers == 0:
            return
        attn_count = 0
        with torch.npu.stream(update_stream):
            for param, handle, event in zip(
                graph_params.attn_params[num_tokens],
                graph_params.handles[num_tokens],
                graph_params.events[num_tokens],
            ):
                if isinstance(param, MLASplitAttentionGraphParams):
                    split_kind = param.attention_kind
                    key = param.layer_name
                    attention_params = param.attention_params
                else:
                    split_kind = None
                    key = attn_keys[attn_count % num_layers]
                    attention_params = param
                (
                    q_nope,
                    k_nope,
                    q_pe,
                    k_pe,
                    num_heads,
                    num_kv_heads,
                    input_layout,
                    spec_attn_mask,
                    sparse_mode,
                    scale,
                    block_table,
                    block_size,
                    actual_seq_lengths,
                    actual_seq_lengths_kv,
                    attn_output,
                    softmax_lse,
                ) = attention_params

                if _EXTRA_CTX.is_draft_model:
                    draft_step = attn_count // num_layers
                    decode_meta = attn_metadata[draft_step][key].decode
                else:
                    decode_meta = attn_metadata[key].decode

                # History/current share one layer invocation. Advance after
                # selecting its metadata, once current or an unsplit task is reached.
                if split_kind is not CPKVScope.HISTORY:
                    attn_count += 1

                if split_kind is not None:
                    actual_seq_lengths = decode_meta.actual_seq_lengths_q
                    seq_len = decode_meta.cp_history_seq_len if split_kind is CPKVScope.HISTORY else actual_seq_lengths
                    block_table = decode_meta.block_table if split_kind is CPKVScope.HISTORY else None
                else:
                    seq_len = decode_meta.cp_seq_len
                if isinstance(seq_len, torch.Tensor):
                    seq_len = seq_len.tolist()
                actual_seq_lengths_kv = seq_len

                pad_length = num_tokens - len(actual_seq_lengths_kv)
                if split_kind is None and pad_length > 0:
                    actual_seq_lengths_kv = actual_seq_lengths_kv + [0] * (num_tokens - len(actual_seq_lengths_kv))

                torch.npu.graph_task_update_begin(update_stream, handle)

                torch_npu.npu_fused_infer_attention_score_v2.out(
                    q_nope,
                    k_nope,
                    k_nope,
                    query_rope=q_pe,
                    key_rope=k_pe,
                    num_query_heads=num_heads,
                    num_key_value_heads=num_kv_heads,
                    input_layout=input_layout,
                    atten_mask=spec_attn_mask,
                    sparse_mode=sparse_mode,
                    softmax_scale=scale,
                    return_softmax_lse=True,
                    block_table=block_table,
                    block_size=block_size,
                    actual_seq_kvlen=actual_seq_lengths_kv,
                    actual_seq_qlen=actual_seq_lengths,
                    workspace=graph_params.workspaces.get(num_tokens),
                    out=[attn_output, softmax_lse],
                )
                torch.npu.graph_task_update_end(update_stream)

                event.record(update_stream)

    def get_context_block_table(self, attn_metadata: AscendMLAMetadata) -> torch.Tensor:
        """Use the global PCP request table for DCP prefill KV loading."""
        if not self.pcp_enabled:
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
        return self._dcp_all_gather_fragments(
            decode_q_nope,
            decode_q_pe,
            dim=1,
        )

    def _decode_requires_current_kv(self, attn_metadata: AscendMLAMetadata) -> bool:
        flash = attn_metadata.get_external_flashmla(self.flash_mla_layout)
        if flash is not None:
            return flash.current is not None
        return use_history_current_split_decode(
            attn_metadata,
            is_draft_model=_EXTRA_CTX.is_draft_model,
            is_draft_model_prefill=_EXTRA_CTX.is_draft_model_prefill,
            use_spec_decode=self.speculative_config is not None,
        )

    def _forward_external_flashmla(self, preprocessed, fused_cache, metadata):
        flash = metadata.get_external_flashmla(self.flash_mla_layout)
        assert flash is not None
        if not isinstance(fused_cache, torch.Tensor):
            raise RuntimeError("DCP FlashMLA requires the original fused BBND cache")
        if flash.metadata_async and not flash.metadata_started:
            self.start_flash_mla_metadata(metadata)
        self.wait_flash_mla_metadata(metadata)
        record_attention_compute_start()
        # The framework owns stream ordering, exchange, reduction and V-up.
        return self._forward_decode_split_attention(
            preprocessed.ql_nope,
            preprocessed.q_pe,
            fused_cache,
            None,
            preprocessed.current_k_nope,
            preprocessed.current_k_pe,
            fused_cache.shape[1],
            metadata,
        )

    def _prepare_dcp_flashmla_current(self, flash, q_nope, q_pe, k_nope, k_pe):
        """Stage current KV and Q on the main stream before history packing."""
        current = flash.current
        assert current is not None
        assert k_nope is not None and k_pe is not None
        torch_npu.npu_scatter_pa_kv_cache(
            key=k_nope.reshape(-1, 1, self.kv_lora_rank).contiguous(),
            value=k_pe.reshape(-1, 1, self.qk_rope_head_dim).contiguous(),
            key_cache=current.cache[..., : self.kv_lora_rank],
            value_cache=current.cache[..., self.kv_lora_rank :],
            slot_mapping=current.slots,
            cache_mode="Norm",
        )
        current.query[..., : self.kv_lora_rank].copy_(q_nope)
        current.query[..., self.kv_lora_rank :].copy_(q_pe)

    def _run_dcp_flashmla_attention(self, flash, q_nope, q_pe, k_nope, k_pe=None, *, attention_kind=CPKVScope.HISTORY):
        """Adapt FlashMLA to TND/TN1; current KV/Q must already be staged."""
        if attention_kind is CPKVScope.CURRENT:
            current = flash.current
            assert current is not None
            query, cache = current.query, current.cache
            adapter, schedule = current.adapter, current.schedule
            block_table, cache_lens, attn_mask = current.block_table, flash.used_q, current.attn_mask
        else:
            query, cache = flash.query, k_nope
            adapter, schedule = flash.adapter, flash.schedule
            block_table, cache_lens = flash.block_table, flash.cache_lens
            attn_mask = None if flash.current is not None else flash.attn_mask
            query[..., : self.kv_lora_rank].copy_(q_nope)
            query[..., self.kv_lora_rank :].copy_(q_pe)
        output, lse = adapter.attention(
            query,
            cache,
            block_table=block_table,
            cache_seqlens=cache_lens,
            cu_seqlens_q=flash.cu,
            seqused_q=flash.used_q,
            metadata=schedule,
            attn_mask=attn_mask,
            q_len=flash.q_len,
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

        if not _EXTRA_CTX.capturing:
            return torch_npu.npu_fused_infer_attention_score_v2(
                q_nope,
                k_nope,
                k_nope,
                **common_kwargs,
            )

        if _EXTRA_CTX.is_draft_model:
            if _EXTRA_CTX.is_draft_model_prefill:
                graph_params = get_draft_graph_prefill_params()
            else:
                graph_params = get_draft_graph_params()
        else:
            graph_params = get_graph_params()
        assert graph_params is not None
        assert self.layer_name is not None

        stream = torch_npu.npu.current_stream()
        event = torch.npu.ExternalEvent()
        event.wait(stream)
        event.reset(stream)
        graph_params.events[num_tokens].append(event)

        workspace = graph_params.workspaces.get(num_tokens)
        assert workspace is not None

        attn_output = torch.empty_like(q_nope)
        softmax_lse = torch.empty((num_tokens, num_heads, 1), dtype=torch.float, device=q_nope.device)
        graph_params.attn_params[num_tokens].append(
            MLASplitAttentionGraphParams(
                attention_params=(
                    weak_ref_tensors(q_nope),
                    weak_ref_tensors(k_nope),
                    weak_ref_tensors(q_pe),
                    weak_ref_tensors(k_pe),
                    num_heads,
                    self.num_kv_heads,
                    "TND",
                    weak_ref_tensors(attn_mask) if attn_mask is not None else None,
                    sparse_mode,
                    self.scale,
                    weak_ref_tensors(block_table) if block_table is not None else None,
                    block_size,
                    actual_seq_lengths,
                    actual_seq_lengths_kv,
                    weak_ref_tensors(attn_output),
                    weak_ref_tensors(softmax_lse),
                ),
                attention_kind=attention_kind,
                layer_name=self.layer_name,
            )
        )
        torch.npu.graph_task_group_begin(stream)
        torch_npu.npu_fused_infer_attention_score_v2.out(
            q_nope,
            k_nope,
            k_nope,
            **common_kwargs,
            workspace=workspace,
            out=[attn_output, softmax_lse],
        )
        handle = torch.npu.graph_task_group_end(stream)
        graph_params.handles[num_tokens].append(handle)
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
        current_kv_staged: bool = False,
    ) -> torch.Tensor:
        flash = attn_metadata.get_external_flashmla(self.flash_mla_layout)
        decode_meta = attn_metadata.decode
        if flash is None:
            assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
            assert decode_meta.cp_history_seq_len is not None
            assert decode_meta.actual_seq_lengths_q is not None

        num_tokens = q_nope.size(0)
        num_heads = q_nope.size(1)
        q_nope = q_nope.view(num_tokens, num_heads, -1).contiguous()
        q_pe = q_pe.view(num_tokens, num_heads, -1)
        if flash is None:
            assert cache_k_pe is not None
            history_k_nope = cache_k_nope.view(-1, self.num_kv_heads, block_size, self.kv_lora_rank)
            history_k_pe = cache_k_pe.view(-1, self.num_kv_heads, block_size, self.qk_rope_head_dim)
        else:
            # FlashMLA consumes the original paged cache, including its strides.
            history_k_nope, history_k_pe = cache_k_nope, None

        # Native FlashMLA covers history and current in one causal call.
        # PA_NZ speculative decode keeps its replicated current chunk separate.
        has_current = flash is None or flash.current is not None
        if has_current:
            current_q_nope, current_q_pe = self._local_decode_query(q_nope, q_pe, num_heads=self.num_heads)
            if not current_kv_staged:
                assert current_k_nope is not None and current_k_pe is not None
                current_k_nope = current_k_nope.view(num_tokens, self.num_kv_heads, self.kv_lora_rank).contiguous()
                current_k_pe = current_k_pe.view(num_tokens, self.num_kv_heads, self.qk_rope_head_dim).contiguous()

        if _EXTRA_CTX.capturing and flash is None:
            assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
            assert decode_meta.actual_seq_lengths_q is not None
            assert decode_meta.cp_history_seq_len is not None
            if _EXTRA_CTX.is_draft_model:
                graph_params = (
                    get_draft_graph_prefill_params() if _EXTRA_CTX.is_draft_model_prefill else get_draft_graph_params()
                )
            else:
                graph_params = get_graph_params()
            assert graph_params is not None
            if graph_params.workspaces.get(num_tokens) is None:
                # The current FIA waits for the history FIA across streams. Size
                # their shared workspace before capture so its address stays
                # fixed; history packing only reads the FIA outputs.
                workspace_kwargs = {
                    "num_key_value_heads": self.num_kv_heads,
                    "input_layout": "TND",
                    "softmax_scale": self.scale,
                    "actual_seq_qlen": decode_meta.actual_seq_lengths_q,
                    "return_softmax_lse": True,
                }
                workspaces = [
                    torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                        q_nope,
                        history_k_nope,
                        history_k_nope,
                        query_rope=q_pe,
                        key_rope=history_k_pe,
                        num_query_heads=num_heads,
                        atten_mask=None,
                        sparse_mode=0,
                        block_table=decode_meta.block_table,
                        block_size=block_size,
                        actual_seq_kvlen=decode_meta.cp_history_seq_len,
                        **workspace_kwargs,
                    ),
                    torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                        current_q_nope,
                        current_k_nope,
                        current_k_nope,
                        query_rope=current_q_pe,
                        key_rope=current_k_pe,
                        num_query_heads=self.num_heads,
                        atten_mask=decode_meta.attn_mask,
                        sparse_mode=3,
                        actual_seq_kvlen=decode_meta.actual_seq_lengths_q,
                        **workspace_kwargs,
                    ),
                ]
                graph_params.workspaces[num_tokens] = max(
                    workspaces, key=lambda workspace: workspace.numel() * workspace.element_size()
                )
                del workspaces

        if flash is None:
            assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
            assert decode_meta.actual_seq_lengths_q is not None
            assert decode_meta.cp_history_seq_len is not None
            assert history_k_pe is not None
            history_output, history_lse = self._run_dcp_mtp_split_attention_op(
                q_nope,
                q_pe,
                history_k_nope,
                history_k_pe,
                attn_mask=None,
                sparse_mode=0,
                block_table=decode_meta.block_table,
                block_size=block_size,
                actual_seq_lengths=decode_meta.actual_seq_lengths_q,
                actual_seq_lengths_kv=decode_meta.cp_history_seq_len,
                attention_kind=CPKVScope.HISTORY,
            )
        else:
            history_output, history_lse = self._run_dcp_flashmla_attention(
                flash, q_nope, q_pe, history_k_nope, history_k_pe, attention_kind=CPKVScope.HISTORY
            )

        # Stage FlashMLA's current KV and Q on the main stream so its AIV
        # scatter/copies cannot contend with history output packing. Only
        # current attention overlaps packing and exchange on the side stream.
        # The ready event also protects the history FIA's shared workspace.
        main_stream = torch.npu.current_stream()
        current_output = current_lse = None
        if has_current:
            if flash is not None:
                if current_kv_staged:
                    current = flash.current
                    assert current is not None
                    current.query[..., : self.kv_lora_rank].copy_(current_q_nope)
                    current.query[..., self.kv_lora_rank :].copy_(current_q_pe)
                else:
                    self._prepare_dcp_flashmla_current(
                        flash, current_q_nope, current_q_pe, current_k_nope, current_k_pe
                    )
            attn_stream = cp_decode_comm_stream()
            current_inputs_ready = main_stream.record_event()
            current_tensors: tuple[torch.Tensor | None, ...] = (
                current_q_nope,
                current_q_pe,
                current_k_nope,
                current_k_pe,
            )
            if flash is None:
                assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
                current_tensors += (decode_meta.attn_mask,)
            else:
                current = flash.current
                assert current is not None
                current_tensors += (
                    current.query,
                    current.cache,
                    current.schedule,
                    current.block_table,
                    current.slots,
                    current.attn_mask,
                    flash.cu,
                    flash.used_q,
                    flash.token_live,
                )
            for tensor in current_tensors:
                if tensor is not None:
                    tensor.record_stream(attn_stream)
            with torch.npu.stream(attn_stream):
                attn_stream.wait_event(current_inputs_ready)
                # Replicated current KV contributes once for this rank's heads.
                if flash is None:
                    assert isinstance(decode_meta, AscendMLADCPDecodeMetadata)
                    assert decode_meta.actual_seq_lengths_q is not None
                    current_output, current_lse = self._run_dcp_mtp_split_attention_op(
                        current_q_nope,
                        current_q_pe,
                        current_k_nope,
                        current_k_pe,
                        attn_mask=decode_meta.attn_mask,
                        sparse_mode=3,
                        block_table=None,
                        block_size=0,
                        actual_seq_lengths=decode_meta.actual_seq_lengths_q,
                        actual_seq_lengths_kv=decode_meta.actual_seq_lengths_q,
                        attention_kind=CPKVScope.CURRENT,
                    )
                else:
                    current_output, current_lse = self._run_dcp_flashmla_attention(
                        flash,
                        current_q_nope,
                        current_q_pe,
                        current_k_nope,
                        current_k_pe,
                        attention_kind=CPKVScope.CURRENT,
                    )
                current_attn_done = attn_stream.record_event()
            current_output.record_stream(main_stream)
            current_lse.record_stream(main_stream)

        # FlashMLA history attention is complete on the main stream: fork the
        # deferred output gate here so it overlaps pack/AllToAll/combine
        # instead of competing with the prolog and attention for cube cores.
        self._late_fork_gate()
        history_recv = self._merge_dcp_attention_output(
            history_output,
            history_lse,
            defer_combine=True,
        )
        if has_current:
            main_stream.wait_event(current_attn_done)
        # Reduce all history shards and the replicated current chunk exactly
        # once, reading current tensors directly without packing them.
        attn_output = fused_dcp_lse_combine(
            history_recv,
            self.kv_lora_rank,
            scatter_dim=1,
            local_output=current_output,
            local_lse=current_lse,
        )
        return self._v_up_proj_batch_major(attn_output)

    def _forward_decode(
        self,
        decode_preprocess_res: DecodeMLAPreprocessResult,
        block_size: int,
        attn_metadata: AscendMLAMetadata,
    ) -> torch.Tensor:
        # FlashMLA keeps its own entry: one operator call covers the whole decode
        # range and never falls into the framework attention.
        if attn_metadata.get_external_flashmla(self.flash_mla_layout) is not None or self._decode_requires_current_kv(
            attn_metadata
        ):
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

        if _EXTRA_CTX.is_draft_model:
            if _EXTRA_CTX.is_draft_model_prefill:
                graph_params = get_draft_graph_prefill_params()
            else:
                graph_params = get_draft_graph_params()
        else:
            graph_params = get_graph_params()
        if _EXTRA_CTX.capturing:
            stream = torch_npu.npu.current_stream()
            event = torch.npu.ExternalEvent()
            event.wait(stream)
            event.reset(stream)
            graph_params.events[num_tokens].append(event)
            workspace = graph_params.workspaces.get(num_tokens)
            if workspace is None:
                workspace = torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                    q_nope,
                    k_nope,
                    k_nope,
                    **common_kwargs,
                )
                # Keep target, draft decode, and draft prefill workspaces in their own registries.
                if _EXTRA_CTX.is_draft_model:
                    if _EXTRA_CTX.is_draft_model_prefill:
                        update_draft_graph_prefill_params_workspaces(num_tokens, workspace)
                    else:
                        update_draft_graph_params_workspaces(num_tokens, workspace)
                else:
                    update_graph_params_workspaces(num_tokens, workspace)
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

            graph_params.attn_params[num_tokens].append(
                (
                    weak_ref_tensors(q_nope),
                    weak_ref_tensors(k_nope),
                    weak_ref_tensors(q_pe),
                    weak_ref_tensors(k_pe),
                    num_heads,
                    self.num_kv_heads,
                    input_layout,
                    weak_ref_tensors(spec_attn_mask) if spec_attn_mask is not None else None,
                    sparse_mode,
                    self.scale,
                    weak_ref_tensors(decode_meta.block_table),
                    block_size,
                    actual_seq_lengths,
                    decode_meta.cp_seq_len,
                    weak_ref_tensors(attn_output),
                    weak_ref_tensors(softmax_lse),
                )
            )
            torch.npu.graph_task_group_begin(stream)
            torch_npu.npu_fused_infer_attention_score_v2.out(
                q_nope, k_nope, k_nope, **common_kwargs, workspace=workspace, out=[attn_output, softmax_lse]
            )
            handle = torch.npu.graph_task_group_end(stream)
            graph_params.handles[num_tokens].append(handle)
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

        # Update out&lse. Fork the deferred output gate at the same boundary:
        # attention is done, so only the pack/AllToAll/combine chain overlaps.
        self._late_fork_gate()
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
            chunk_size: the local padded max context chunk from
                chunked_context_metadata building.
            chunk_idx: chunk idx of chunked_prefill.
            toks: the number of tokens for local gather cache.
        """
        assert isinstance(chunked_context, DCPChunkedContextMetadata)
        assert chunked_context.padded_local_chunk_seq_lens is not None
        assert chunked_context.local_context_lens_allranks is not None
        assert chunked_context.cu_seq_lens_lst is not None
        assert chunked_context.max_seq_lens is not None
        assert chunked_context.chunk_size is not None
        assert chunked_context.kv_rank_offsets is not None

        padded_local_chunk_seq_lens_lst = chunked_context.padded_local_chunk_seq_lens[chunk_idx]
        local_context_lens_allranks = chunked_context.local_context_lens_allranks
        sum_seq_len = chunked_context.cu_seq_lens_lst[chunk_idx][-1]
        max_seq_len = chunked_context.max_seq_lens[chunk_idx]
        chunk_size: int = chunked_context.chunk_size
        kv_rank_offsets = chunked_context.kv_rank_offsets[chunk_idx]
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
                # Note(qcs): We split the context into multiple chunks,
                # depending on the size of the workspace.
                # local_context in dcp0:   |-----------------|
                # local_context in dcp1:   |--------------|
                # n*padded_local_chunk:    |-----|-----|-----|
                # local_chunk_len in dcp1: |-----|-----|--|
                # so we need update the last chunk length in dcp1.
                local_chunk_len = min(
                    max(0, local_context_len - chunk_idx * chunk_size),
                    padded_local_chunk_seq_len,
                )
                if local_chunk_len != 0:
                    src_start = kv_rank_offsets[rank] + src_token_idx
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
            f"toks={toks}, chunk_size={chunk_size}, "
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
