#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import torch
import torch_npu
import vllm.envs as envs_vllm
from vllm.config import VllmConfig, get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import (  # type: ignore
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
)
from vllm.v1.attention.backends.registry import (  # type: ignore
    AttentionBackendEnum,
    register_backend,
)
from vllm.v1.attention.ops.pcp import _gather_prefill_cache_inputs  # type: ignore[import-not-found]
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.context_parallel.common_cp import (
    get_pcp_num_replicated_tokens,
)
from vllm_ascend.attention.tree_spec import (
    align_up,
    tree_decode_threshold,
    tree_spec_enabled,
    tree_verify_shape,
)
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    KVCacheRuntimeShapes,
    _select_seq_lens,
    needs_layer_aware_fia_graph_replay,
    notify_kv_cache_written,
    split_decodes_and_prefills,
    uses_pcp_sharded_layout,
    using_paged_attention,
)
from vllm_ascend.compilation.updatable_graph import (
    get_capture_resource,
    register_task,
)
from vllm_ascend.core.kv_cache_compat import (
    CrossAttentionSpec,
    EncoderOnlyAttentionSpec,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window

# default max value of sliding window size
SWA_INT_MAX = 2147483647
_FIA_WORKSPACE_KEY = "npu_fused_infer_attention_score.workspace"
_FIA_V2_WORKSPACE_KEY = "npu_fused_infer_attention_score_v2.workspace"
_PA_WORKSPACE_KEY = "npu_paged_attention.workspace"


def _uses_hnd_kv_cache(vllm_config: VllmConfig | None) -> bool:
    """Resolve whether dense GQA/MHA KV cache uses HND/BNSD ([B, H, N, D]) layout."""
    config_layout = vllm_config.cache_config.kv_cache_layout if vllm_config is not None else None
    layout = config_layout or envs_vllm.VLLM_KV_CACHE_LAYOUT
    return layout in ("LBHNC", "HND", "BLHNC")


@register_backend(AttentionBackendEnum.CUSTOM, "ASCEND")
class AscendAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True

    # Keep AttentionBackend.supported_kv_cache_layouts() as None so GQA (and its
    # fa_v1.AscendFlashAttentionBackend subclass) stays compatible with
    # heterogeneous DCP/DSpark drafts, Kimi K3.1 BLHNC caches, and Qwen4 QSA /
    # HiSparse block-outermost layouts.
    @classmethod
    def get_runtime_shapes_and_dtypes(
        cls,
        spec: AttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        """Describe standard GQA/MHA K/V components in physical [B, N, H, C] or [B, H, N, C] order."""
        if cls is not AscendAttentionBackend:
            raise NotImplementedError(f"{cls.__name__} does not implement unified runtime shapes.")
        if (
            spec.tokens_per_state != 1
            or spec.num_head_slots is not None
            or spec.state_content_bytes is not None
            or spec.kv_quant_mode not in (KVQuantMode.NONE, KVQuantMode.FP8_PER_TENSOR, KVQuantMode.CUSTOM)
        ):
            raise ValueError("Dense attention runtime views require one unpacked K/V row per token.")
        block_size = spec.block_size if kernel_block_size is None else kernel_block_size
        if block_size <= 0 or spec.block_size % block_size:
            raise ValueError("Attention kernel block size must divide the manager block size.")
        runtime_blocks = num_blocks * (spec.block_size // block_size)
        if layout is KVCacheLayout.LBHNC:
            prefix = (runtime_blocks, spec.num_kv_heads, block_size)
        elif layout is KVCacheLayout.LBNHC:
            prefix = (runtime_blocks, block_size, spec.num_kv_heads)
        else:
            raise ValueError(f"{cls.get_name()} does not support KV cache layout {layout.name}.")
        return ((*prefix, spec.head_size), (*prefix, spec.head_size_v)), (spec.dtype, spec.dtype)

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @staticmethod
    def get_impl_cls() -> type["AscendAttentionBackendImpl"]:
        from vllm_ascend.utils import is_qfa_int8_kv_quant

        # get_impl_cls can run without a config context (unit tests call it
        # bare); no config means the QFA INT8 scheme is not enabled, so fall back to
        # the default impl.
        if is_qfa_int8_kv_quant(get_current_vllm_config_or_none()):
            from vllm_ascend.attention.attention_int8_gqa import AscendQFA3Int8Impl

            return AscendQFA3Int8Impl
        return AscendAttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type["AscendAttentionMetadataBuilder"]:
        return AscendAttentionMetadataBuilder

    @classmethod
    def supports_pcp(cls) -> bool:
        # vLLM checks this capability before instance-level PCP dispatch.
        # Enable PCP for this concrete GQA backend only. Subclasses must
        # explicitly declare their own PCP support.
        return cls is AscendAttentionBackend

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "",
    ) -> tuple[int, ...]:
        if _uses_hnd_kv_cache(get_current_vllm_config_or_none()):
            return (2, num_blocks, num_kv_heads, block_size, head_size)
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def swap_blocks(
        src_kv_cache: list[torch.Tensor],
        dst_kv_cache: list[torch.Tensor],
        src_to_dst: torch.Tensor,
    ) -> None:
        src_indices = src_to_dst[:, 0]
        dst_indices = src_to_dst[:, 1]

        # C8-MXFP layers carry (k, v, k_scale, v_scale) tuples; generalize to
        # any cache tuple length so scale caches are swapped alongside K/V.
        for src_cache, dst_cache in zip(src_kv_cache, dst_kv_cache):
            dst_cache[dst_indices] = src_cache[src_indices].to(dst_cache.device)

    @staticmethod
    def copy_blocks(
        kv_caches: list[torch.Tensor],
        src_to_dists: torch.Tensor,
    ) -> None:
        src_indices = src_to_dists[:, 0]
        dst_indices = src_to_dists[:, 1]

        for kv_cache in kv_caches:
            for cache in kv_cache:
                cache[dst_indices] = cache[src_indices]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [128]


class AscendAttentionState(Enum):
    PrefillNoCache = 0
    PrefillCacheHit = 1
    DecodeOnly = 2
    ChunkedPrefill = 3
    SpecDecoding = 4


@dataclass
class AscendMetadata:
    """
    Per-layer attention metadata for Ascend FlashAttention backend.

    Contains attention masks, token counts, sequence lengths and KV cache
    related properties for attention computation.
    """

    # **************************** Basic Properties ************************** #
    attn_mask: torch.Tensor | None = None
    # Current state of this attention run.
    attn_state: AscendAttentionState = AscendAttentionState.ChunkedPrefill

    # Number of tokens excluding padding.
    num_actual_tokens: int = 0
    num_decode_tokens: int = 0
    num_prefills: int = 0
    num_decodes: int = 0

    # The sequence length per sequence. Sequence length means the computed
    # tokens + new tokens (is None if it is a decoding).
    # (batch_size,)
    # TODO(Angazenn): The following parameters are quite redundant and
    # contains similar information (such as seq_lens seq_lens_list). We
    # should simplified these parameters once attention schema in vLLM-Ascend
    # is unified.
    seq_lens: torch.Tensor = None
    seq_lens_cpu: torch.Tensor = None
    seq_lens_list: list[int] = None  # type: ignore
    actual_seq_lengths_q: list[int] = None  # type: ignore

    query_start_loc: torch.Tensor = None
    # Maximum query length in the batch (None for decoding).
    max_query_len: int | None = None

    # Persistent GPU-side length sources, refreshed in place by the model
    # runner every step: query_start_loc_gpu is the 0-prefixed cumulative
    # query boundaries (int32) and seq_lens_gpu the per-request KV lengths
    # (int32). Graph-capturing backends must source cu_seqlens/seqused from
    # these instead of the CPU lists above -- ACL-graph replay re-executes
    # only device work, so Python-side refreshes of hand-managed buffers
    # never run again after capture.
    query_start_loc_gpu: torch.Tensor = None
    seq_lens_gpu: torch.Tensor = None

    # ********************** KV Cache Related Properties ********************* #
    # Block addresses per sequence (Seq id -> list of physical block).
    # (batch_size, max_blocks_per_seq)
    block_tables: torch.Tensor = None

    # The indices of the token slots that input tokens will be stored into.
    # E.g., if `slot_mapping` is [35, 2, 17] and the block size is 16, the
    # three tokens are stored in the 3rd slot in block 2, 2nd slot in block 0,
    # and 1st slot in block 1, respectively.
    # (num_tokens,)
    slot_mapping: torch.Tensor = None
    causal: bool = True
    diffusion_causal: torch.Tensor | None = None
    # runner_type in model_config.
    model_runner_type: str = ""
    # prefill reshape_and_cache event
    reshape_cache_event: torch.npu.Event = None

    # Per-step scratch for C8-MXFP (QFA) layers. The builder creates one
    # AscendMetadata per step shared by all attention layers, so the QFA
    # metadata operator output is computed once per step instead of once
    # per layer. Key: layout_q_descale -> QFA metadata tensor, because that
    # layout is what selects the prefill or decode kernel the plan is computed
    # for. Only used on the eager path -- graph capture bypasses the cache so
    # the metadata op executes inside the captured region.
    qfa_metadata_cache: dict = field(default_factory=dict)
    # Per-step scratch for the QFA INT8 backend, the same
    # step-cache pattern as qfa_metadata_cache.
    qfa_int8_step_cache: dict = field(default_factory=dict)
    pcp_local_num_input_tokens: int | None = None
    # Resolved by the builder; execution must not infer layout from tensor sizes.
    uses_pcp_sharded_layout: bool = False


class AscendAttentionMetadataBuilder(AttentionMetadataBuilder[AscendMetadata]):
    """
    Builder for constructing AscendMetadata from CommonAttentionMetadata.

    Handles attention mask generation and metadata preparation for
    Ascend FlashAttention backend.
    """

    # Does this backend/builder reorder the batch?
    # If not, set this to None. Otherwise set it to the query
    # length that will be pulled into the front of the batch.
    reorder_batch_threshold: int = 1
    metadata_cls: type[AscendMetadata] = AscendMetadata

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.vllm_config = vllm_config
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.use_pcp = self.pcp_size > 1
        self.model_config = vllm_config.model_config
        self.compilation_config = vllm_config.compilation_config
        self.device = device
        self.max_num_blocks_per_req = cdiv(
            self.model_config.max_model_len, AscendAttentionBackend.get_supported_kernel_block_sizes()[0]
        )

        self.speculative_config = vllm_config.speculative_config
        self.decode_threshold = 1
        self.tree_spec_enabled = tree_spec_enabled(vllm_config)
        if self.speculative_config:
            spec_token_num = self.speculative_config.num_speculative_tokens
            if self.tree_spec_enabled:
                self.decode_threshold = tree_decode_threshold(vllm_config)
            else:
                self.decode_threshold = 1 + spec_token_num
                assert self.decode_threshold <= 16, (
                    f"decode_threshold exceeded \
                    npu_fused_infer_attention_score TND layout's limit of 16, \
                    got {self.decode_threshold}"
                )

        self.reorder_batch_threshold = self.decode_threshold

        scheduler_config = vllm_config.scheduler_config
        self.chunked_prefill_enabled = scheduler_config.enable_chunked_prefill
        self.attn_mask_builder = AttentionMaskBuilder(self.device)
        if self.tree_spec_enabled:
            self.attn_mask_builder.configure_tree_mask(
                max_num_decode=int(scheduler_config.max_num_seqs),
                query_len=self.decode_threshold,
                kv_len=align_up(int(self.model_config.max_model_len)),
            )

    @classmethod
    def get_cudagraph_support(
        cls: type["AscendAttentionMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        # Explicit override in case the underlying builder specialized this getter.
        # @override omitted only because of mypy limitation due to type variable.
        return AttentionCGSupport.ALWAYS

    def _split_decodes_and_prefills(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
    ) -> tuple[int, int, int, int]:
        # Tree decode_threshold is 1+budget. A first prefill shorter than that
        # (e.g. "what is your name" with budget=4) must stay a prefill, or FIA
        # tree-decode BSND runs without page attention.
        # Draft propose does not populate is_prefilling; keep the default
        # short-extend-as-decode path there so split does not assert.
        return split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=self.decode_threshold,
            treat_short_extends_as_decodes=(
                not self.use_pcp and (not self.tree_spec_enabled or common_attn_metadata.is_prefilling is None)
            ),
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendMetadata:
        pcp_shard_slot_mapping = (
            common_attn_metadata.slot_mapping if uses_pcp_sharded_layout(common_attn_metadata, self.use_pcp) else None
        )
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]

        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = self._split_decodes_and_prefills(
            common_attn_metadata
        )

        block_table = common_attn_metadata.block_table_tensor

        # TODO: This will be moved to propose and deleted after fia ops fixed.
        seq_lens = _select_seq_lens(
            common_attn_metadata,
            kv_cache_spec=self.kv_cache_spec,
            speculative_config=self.speculative_config,
            vllm_config=self.vllm_config,
        )
        slot_mapping = common_attn_metadata.slot_mapping[:num_actual_tokens]
        # this slot_mapping override doesn't work since vllm will override it again. We should fix it vllm.
        # see: https://github.com/vllm-project/vllm/blob/ce88756b967c2c5006746a424c15dd59a284ed8c/vllm/model_executor/layers/attention/cross_attention.py#L117
        if isinstance(self.kv_cache_spec, CrossAttentionSpec):
            slot_mapping = common_attn_metadata.slot_mapping.to(torch.int32)

        attn_state = common_attn_metadata.attn_state

        # Common metadata is built as causal, including hybrid models that mix
        # recurrent layers with encoder-only (bidirectional) full-attention
        # groups. Those groups must attend to the complete request.
        causal = common_attn_metadata.causal and not isinstance(self.kv_cache_spec, EncoderOnlyAttentionSpec)
        if self.tree_spec_enabled:
            attn_mask = self.attn_mask_builder.get_attention_mask(
                causal,
                self.model_config,
                tree_visibility=common_attn_metadata.tree_visibility,
                seq_lens=seq_lens,
                num_decode=num_decodes,
                num_tokens=num_actual_tokens,
                for_capture=common_attn_metadata.for_cudagraph_capture,
                common_attn_metadata=common_attn_metadata,
            )
        else:
            attn_mask = self.attn_mask_builder.get_attention_mask(causal, self.model_config)

        # Reuse the runner-maintained device boundaries without another H2D.
        query_start_loc = common_attn_metadata.query_start_loc[: num_reqs + 1]

        actual_seq_lengths_q = query_start_loc_cpu[1:].tolist()
        if self.tree_spec_enabled:
            # TND: last actual_seq_q must equal the padded hidden length (queryT).
            # A short prefill can miss the dummy qsl entry; append the graph size.
            num_input_tokens = common_attn_metadata.num_input_tokens
            if actual_seq_lengths_q and num_input_tokens > actual_seq_lengths_q[-1]:
                actual_seq_lengths_q = actual_seq_lengths_q + [num_input_tokens]
        else:
            # vLLM main keeps speculative-decode request metadata at the real
            # request extent, so a padded FULL-graph decode query tensor can exceed
            # the last cumulative query length. FIA's TND layout requires that last
            # entry to equal the model input token count, so append the padded tail
            # as a final synthetic request. This only applies to multi-token
            # (speculative) decode where one request spans several query tokens:
            # single-token decode never pads requests beyond the query start loc,
            # and prefill (including the EAGLE drafter's merged prefill) reuses the
            # target's num_input_tokens while its own query is shorter. The V2
            # runner applies the metadata to the FULL graph at every replay, so the
            # padded tail must be reflected there. It reports speculative decode as
            # ChunkedPrefill, so decide from the per-request is_prefilling flags
            # (falling back to the state when they are unavailable).
            is_prefilling = common_attn_metadata.is_prefilling
            if is_prefilling is None:
                decode_like = common_attn_metadata.attn_state in (
                    AscendAttentionState.DecodeOnly,
                    AscendAttentionState.SpecDecoding,
                )
            else:
                decode_like = not bool(is_prefilling.any())
            if (
                decode_like
                and (common_attn_metadata.max_query_len or 0) > 1
                and actual_seq_lengths_q
                and common_attn_metadata.num_input_tokens > actual_seq_lengths_q[-1]
            ):
                actual_seq_lengths_q = actual_seq_lengths_q + [common_attn_metadata.num_input_tokens]
        if not self.tree_spec_enabled:
            seq_lens_list = seq_lens.tolist()
        elif common_attn_metadata.seq_lens_host_exact:
            seq_lens_list = common_attn_metadata.seq_lens_cpu[:num_reqs].tolist()
        else:
            _qsl_for_cache = common_attn_metadata.query_start_loc
            _seq_lens_list_cache = getattr(self.attn_mask_builder, "_seq_lens_list_cache", None)
            if (
                _seq_lens_list_cache is not None
                and _seq_lens_list_cache[0] is _qsl_for_cache
                and _seq_lens_list_cache[1] == seq_lens.data_ptr()
                and _seq_lens_list_cache[2] == tuple(seq_lens.shape)
            ):
                seq_lens_list = _seq_lens_list_cache[3]
            else:
                seq_lens_list = seq_lens.tolist()
                self.attn_mask_builder._seq_lens_list_cache = (
                    _qsl_for_cache,
                    seq_lens.data_ptr(),
                    tuple(seq_lens.shape),
                    seq_lens_list,
                )
        # Sequence-parallel (or cudagraph) padding makes the model runner insert a
        # dummy padding request into query_start_loc to satisfy the FIA TND-layout
        # constraint (sum of q lengths == hidden_states.shape[0]), bumping the
        # q-derived batchSize by one. The query_start_loc buffer is sized
        # `max_num_reqs + 2` to hold it, but the seq_lens and block_table buffers
        # are only `max_num_reqs`, so when the batch is full the padded request
        # overflows and `[:num_reqs_padded]` silently truncates them. FIA then
        # fails (error 561002) checking, in order, the `actualSeqLengthsKv` length
        # and then the block_table row count against batchSize. Pad them to match:
        # the dummy request points at block 0, and its output is harmless because:
        #   (1) read side: the attention output for padding tokens is trimmed by
        #       `hidden_states = hidden_states[:-pad_size, :]` downstream;
        #   (2) write side: reshape_and_cache slices key/value/slot_mapping to
        #       `[:num_actual_tokens]` (unpadded count), so the dummy request
        #       never writes to KV cache.
        # So any valid positive KV length / zero block row is fine. Pad both
        # seq_lens_list and the seq_lens tensor: full_graph_fia_v2 passes the
        # seq_lens tensor (not seq_lens_list) as actual_seq_kvlen during graph
        # capture, and _get_fia_params derives the PrefillCacheHit batch size from
        # seq_lens.shape[0], so the tensor has to carry the dummy request too.
        num_reqs_fia = len(actual_seq_lengths_q)
        if len(seq_lens_list) < num_reqs_fia:
            padding_len = num_reqs_fia - len(seq_lens_list)
            seq_lens_list = seq_lens_list + [1] * padding_len
            seq_lens = torch.cat([seq_lens, seq_lens.new_ones(padding_len)])
        if block_table is not None and block_table.shape[0] < num_reqs_fia:
            block_table = torch.cat(
                [
                    block_table,
                    block_table.new_zeros((num_reqs_fia - block_table.shape[0], block_table.shape[1])),
                ],
                dim=0,
            )

        attn_metadata = self.metadata_cls(
            num_actual_tokens=num_actual_tokens,
            num_decode_tokens=num_decode_tokens,
            block_tables=block_table,
            query_start_loc=query_start_loc,
            query_start_loc_gpu=common_attn_metadata.query_start_loc,
            seq_lens_gpu=common_attn_metadata.seq_lens,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            seq_lens_list=seq_lens_list,
            max_query_len=common_attn_metadata.max_query_len,
            actual_seq_lengths_q=actual_seq_lengths_q,
            slot_mapping=slot_mapping,
            attn_mask=attn_mask,
            attn_state=attn_state,
            num_prefills=num_prefills,
            num_decodes=num_decodes,
            causal=causal,
            model_runner_type=self.model_config.runner_type,
        )
        if pcp_shard_slot_mapping is not None:
            self._finalize_pcp_metadata(attn_metadata, pcp_shard_slot_mapping)
        return attn_metadata

    def _finalize_pcp_metadata(
        self,
        metadata: AscendMetadata,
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

        metadata.uses_pcp_sharded_layout = True
        metadata.slot_mapping = expanded_slot_mapping
        metadata.pcp_local_num_input_tokens = local_num_input_tokens
        if metadata.num_prefills > 0:
            metadata.attn_state = AscendAttentionState.ChunkedPrefill

    def build_for_graph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        attn_state: AscendAttentionState = AscendAttentionState.DecodeOnly,
    ):
        if attn_state in (
            AscendAttentionState.DecodeOnly,
            AscendAttentionState.ChunkedPrefill,
            AscendAttentionState.SpecDecoding,
        ):
            attn_metadata = self.build(
                common_prefix_len=0,
                common_attn_metadata=common_attn_metadata,
            )
        else:
            raise NotImplementedError(
                "Currently we only support building dummy metadata for DecodeOnly and ChunkedPrefill state"
            )

        attn_metadata.attn_state = attn_state
        return attn_metadata


@dataclass(frozen=True, slots=True)
class FIAParamProvider:
    layer_name: str | None
    sliding_window: int | None
    is_draft_model: bool = False
    is_non_pa: bool = False
    diffusion_causal: bool | None = None

    def resolve(self, attn_metadata) -> dict[str, Any]:
        metadata = attn_metadata[self.layer_name]

        # Padding can add a request, so bind the current block table with the sequence lengths.
        params = {
            "actual_seq_lengths": metadata.actual_seq_lengths_q,
            "actual_seq_lengths_kv": metadata.seq_lens_list,
            "block_table": None if self.is_non_pa else metadata.block_tables,
        }
        # Replay-time mask choice (cf. PR #17682 review, issue #16889):
        # FULL graphs are captured with the right-aligned causal mask +
        # sparse_mode=3, which must stay valid for every replay shape.
        # For genuine single-token decode batches causal masking is
        # implicit, so the maskless parameterization (atten_mask=None,
        # sparse_mode=0) is valid and avoids redundant mask construction.
        # Sliding-window decode and multi-token replays (speculative-decode
        # verification, draft expansion, chunked prefill) keep the mask.
        if self.sliding_window is None and getattr(metadata, "max_query_len", 0) == 1:
            params["atten_mask"] = None
            params["sparse_mode"] = 0
        return params


def _tree_fia_paged_cache_out(*, key, value, block_table, dense_key, dense_value, dense_block_table, **kwargs):
    """Keep live-page gathering and FIA in one updatable graph task.

    Runtime metadata updates provide the original block table. Both gathering
    and attention are re-recorded together, so replacing that table's storage
    cannot leave the captured gather reading stale page IDs.
    """
    from vllm_ascend.ops.triton.spec_decode.tree.kv_transport import gather_tree_cache_rows

    page_indices = block_table.reshape(-1, 1)
    gather_tree_cache_rows(key, page_indices, dense_key)
    gather_tree_cache_rows(value, page_indices, dense_value)
    torch_npu.npu_fused_infer_attention_score.out(
        key=dense_key, value=dense_value, block_table=dense_block_table, **kwargs
    )


@dataclass(frozen=True, slots=True)
class TreeFIAParamProvider:
    layer_name: str | None
    num_decodes: int
    query_len: int

    def resolve(self, attn_metadata) -> dict[str, Any]:
        metadata = attn_metadata[self.layer_name]
        lengths = list(metadata.seq_lens_list[: self.num_decodes])
        lengths += [1] * (self.num_decodes - len(lengths))
        params = {
            "actual_seq_lengths": [self.query_len] * self.num_decodes,
            "actual_seq_lengths_kv": lengths,
        }
        if metadata.attn_mask is not None:
            params["atten_mask"] = AscendAttentionBackendImpl._bsnd_tree_attn_mask(
                metadata.attn_mask, self.num_decodes, self.query_len
            )
        if metadata.block_tables is not None:
            tables = metadata.block_tables
            if tables.shape[0] < self.num_decodes:
                tables = torch.cat(
                    (tables, tables.new_zeros((self.num_decodes - tables.shape[0], tables.shape[1]))), dim=0
                )
            params["block_table"] = tables[: self.num_decodes]
        return params


@dataclass(frozen=True, slots=True)
class FIAV2ParamProvider:
    layer_name: str | None

    def resolve(self, attn_metadata) -> dict[str, Any]:
        metadata = attn_metadata[self.layer_name]
        return {
            "actual_seq_qlen": metadata.actual_seq_lengths_q,
            "actual_seq_kvlen": metadata.seq_lens_list,
        }


@dataclass(frozen=True, slots=True)
class PAParamProvider:
    layer_name: str | None

    def resolve(self, attn_metadata) -> dict[str, Any]:
        metadata = attn_metadata[self.layer_name]
        return {
            "context_lens": metadata.seq_lens,
            "block_table": metadata.block_tables,
        }


class AscendAttentionBackendImpl(AttentionImpl):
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
        sinks: torch.Tensor = None,
        **kwargs,
    ) -> None:
        self.vllm_config = get_current_vllm_config()
        if (
            attn_type == AttentionType.ENCODER_ONLY
            and self.vllm_config.parallel_config.prefill_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Bidirectional (ENCODER_ONLY) attention does not support prefill context parallelism (PCP): each "
                "PCP rank only holds its slice of the prompt and the encoder attention path does not gather the "
                "other ranks' K/V, so the result would silently be wrong. Set --prefill-context-parallel-size to 1."
            )
        self.use_pcp = (
            type(self) is AscendAttentionBackendImpl
            and self.vllm_config.parallel_config.prefill_context_parallel_size > 1
        )
        self.is_pcp_decode_sharded = self.vllm_config.parallel_config.pcp_shard_decode_requests
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.hidden_size = self.num_heads * self.head_size
        self.sliding_window = sliding_window
        self._non_causal_swa_attn_mask: torch.Tensor | None = None
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32, device="npu")
        self.alibi_slopes = alibi_slopes
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        assert self.num_heads % self.num_kv_heads == 0
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.key_cache = None
        self.value_cache = None
        self.is_kv_producer = (
            self.vllm_config.kv_transfer_config is not None and self.vllm_config.kv_transfer_config.is_kv_producer
        )
        self.kv_cache_dtype = kv_cache_dtype_str_to_dtype(kv_cache_dtype, self.vllm_config.model_config)
        self.enable_c8_quant = self.vllm_config.quant_config is not None and getattr(
            self.vllm_config.quant_config, "enable_c8_quant", False
        )
        # Note: Some embedding model weights are in float32 format.
        if self.kv_cache_dtype in [torch.float16, torch.bfloat16, torch.float32]:
            self.enable_c8_quant = False
        else:
            from vllm_ascend.utils import is_c8_mxfp_kv_quant, is_qfa_int8_kv_quant

            # MXFP8 / QFA-INT8 are switched on by --kv-cache-dtype itself, so
            # they must not be gated by the recipe-derived C8 flag.
            if (
                not self.enable_c8_quant
                and not is_c8_mxfp_kv_quant(self.vllm_config)
                and not is_qfa_int8_kv_quant(self.vllm_config)
            ):
                raise ValueError(
                    "The current GQA‑related models adopt static quantization. "
                    "KV quantization is configured via `--kv‑cache‑dtype` upon service startup, "
                    "and the corresponding quantized weights are required. Expected one of: "
                    "QK_INT8_DYNAMIC_V_INT8 (per-layer quant_type, QFA INT8) or C8 "
                    "(kv_cache_type), or run with --kv-cache-dtype mxfp8."
                )
        self._use_layer_aware_fia_graph_replay = needs_layer_aware_fia_graph_replay()
        self._use_max_workspace_for_fia_graph = self._use_layer_aware_fia_graph_replay
        self.sinks = sinks
        self.layerIndex = 0
        # Some mixed-attention models cannot rely on the iteration order of
        # attn_metadata during graph replay. Record the captured layer name only
        # for that path.
        self._layer_name: str | None = None

    @property
    def use_bnsd_kv_cache(self) -> bool:
        return _uses_hnd_kv_cache(self.vllm_config)

    def _graph_metadata_layer_name(self, layer: AttentionLayer | None = None) -> str | None:
        layer_name = layer.layer_name if layer is not None else self._layer_name
        # KV-sharing layers replay with the target layer's metadata instead of
        # their own module name, matching vLLM's shared KV-cache ownership.
        return self.kv_sharing_target_layer_name or layer_name

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        super().process_weights_after_loading(act_dtype)

    def _get_fia_mask_params(
        self, attn_metadata: AscendMetadata, device: torch.device
    ) -> tuple[torch.Tensor | None, int, int, int]:
        if not attn_metadata.causal:
            if self.sliding_window is None:
                return None, 0, SWA_INT_MAX, SWA_INT_MAX
            # Match upstream FlashAttention's non-causal window (W-1, W-1).
            # FIA band mode uses a compressed triangular template; its pre/next
            # offsets, rather than the template alone, define visibility. Build
            # the mask once and share it between eager and graph execution.
            if self._non_causal_swa_attn_mask is None:
                self._non_causal_swa_attn_mask = AttentionMaskBuilder(device).get_splitfuse_attn_mask()
            radius = self.sliding_window - 1
            return self._non_causal_swa_attn_mask, 4, radius, radius
        # Graph capture must keep the mask + sparse_mode=3 (right-aligned
        # causal): FULL-graph capture dummies are always DecodeOnly with one
        # query token per request (AscendInputBatch.make_dummy), but the
        # captured graphs also replay multi-token batches (speculative-decode
        # verification, adaptive verification, chunked prefill). FIA graph
        # replay cannot rebind atten_mask/sparse_mode (FIAParamProvider only
        # updates lengths/block tables), so capture-time parameters must stay
        # valid for every replay shape. The mask is only skipped on the eager
        # path, where the metadata describes the real batch.
        pre_tokens = self.sliding_window or SWA_INT_MAX
        is_diffusion = isinstance(getattr(attn_metadata, "diffusion_causal", None), torch.Tensor)
        if self.sliding_window is not None and is_diffusion:
            pre_tokens = self.sliding_window - 1
        return (
            attn_metadata.attn_mask,
            4 if self.sliding_window else 3,
            pre_tokens,
            0 if self.sliding_window else SWA_INT_MAX,
        )

    def full_graph_fia(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        layer=None,
    ) -> torch.Tensor:
        key, value, block_size, block_table, actual_seq_lengths_kv = self._get_fia_params(key, value, attn_metadata)

        num_tokens = attn_metadata.actual_seq_lengths_q[-1]
        actual_seq_lengths_q = attn_metadata.actual_seq_lengths_q
        softmax_lse = torch.empty(1, dtype=query.dtype, device=query.device)
        input_layout = "TND"
        attn_mask, sparse_mode, pre_tokens, next_tokens = self._get_fia_mask_params(attn_metadata, query.device)
        output_view = output[: attn_metadata.num_actual_tokens]
        if tree_spec_enabled() and sparse_mode in (3, 4):
            attn_mask = self._tnd_sparse34_mask(attn_mask, query.device)
            # Tree FULL capture follows the Qwen3 GQA splitfuse mask contract.
            # Some hybrid GDN/GQA capture gears arrive without the metadata
            # mask, but CANN requires an explicit mask whenever sparse_mode is
            # 3/4. Keep the fallback tree-scoped so ordinary GQA is unchanged.
            if attn_mask is None and tree_spec_enabled():
                attn_mask = AttentionMaskBuilder(query.device).get_splitfuse_attn_mask()

        extra_args = {}
        if self.enable_c8_quant and layer is not None:
            extra_args = {
                "key_antiquant_scale": layer._c8_k_aq_scale_nz_bnsd,
                "value_antiquant_scale": layer._c8_v_aq_scale_nz_bnsd,
                "key_antiquant_mode": 0,
                "value_antiquant_mode": 0,
                "inner_precise": 1,
            }

            block_size = self._get_kv_cache_block_size(self.key_cache)
            key = self._nz_5d_view(self.key_cache, block_size)
            value = self._nz_5d_view(self.value_cache, block_size)

            # TODO: change layerout from BNSD to TND.
            input_layout = "BNSD"
            query = query.unsqueeze(2)
            output_view = output_view.unsqueeze(2)
            attn_mask = None
            sparse_mode = 0

        if block_table is None:
            key = key.contiguous()
            value = value.contiguous()

        use_max_workspace = self._use_max_workspace_for_fia_graph
        workspace_key: str | tuple = _FIA_WORKSPACE_KEY
        is_diffusion = isinstance(getattr(attn_metadata, "diffusion_causal", None), torch.Tensor)
        if is_diffusion:
            # The graph contains both mask modes and Gemma layers with
            # different head shapes. FIA's workspace tiling depends on both.
            workspace_key = (
                _FIA_WORKSPACE_KEY,
                attn_metadata.causal,
                self.sliding_window,
                tuple(query.shape),
                tuple(key.shape),
                tuple(value.shape),
            )
        workspace = get_capture_resource(
            workspace_key,
            lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                query=query,
                key=key,
                value=value,
                atten_mask=attn_mask,
                block_table=block_table,
                input_layout=input_layout,
                block_size=block_size,
                actual_seq_lengths=actual_seq_lengths_q,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                num_key_value_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                pre_tokens=pre_tokens,
                next_tokens=next_tokens,
                scale=self.scale,
                sparse_mode=sparse_mode,
                **extra_args,
            ),
            use_max_workspace,
        )
        register_task(
            torch_npu.npu_fused_infer_attention_score.out,
            {
                "query": query,
                "key": key,
                "value": value,
                "atten_mask": attn_mask,
                "block_table": block_table,
                "input_layout": input_layout,
                "block_size": block_size,
                "actual_seq_lengths": actual_seq_lengths_q,
                "actual_seq_lengths_kv": actual_seq_lengths_kv,
                "num_key_value_heads": self.num_kv_heads,
                "num_heads": self.num_heads,
                "pre_tokens": pre_tokens,
                "next_tokens": next_tokens,
                "scale": self.scale,
                "sparse_mode": sparse_mode,
                "workspace": workspace,
                "out": [output_view, softmax_lse],
                **extra_args,
            },
            FIAParamProvider(
                self._layer_name,
                self.sliding_window,
                _EXTRA_CTX.is_draft_model,
                is_non_pa=block_table is None,
                diffusion_causal=attn_metadata.causal if is_diffusion else None,
            ),
        )
        return output, num_tokens

    @staticmethod
    def _tnd_sparse34_mask(attn_mask: torch.Tensor | None, device: torch.device):
        """TND sparse 3/4 is splitfuse; 4D tree mask (Q!=2048) is invalid there."""
        if tree_spec_enabled() and attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[-2] != 2048:
            return AttentionMaskBuilder(device).get_splitfuse_attn_mask()
        return attn_mask

    @staticmethod
    def _bsnd_tree_attn_mask(attn_mask: torch.Tensor | None, batch_size: int, q_len: int) -> torch.Tensor | None:
        """Use the capture-stable 3D view updated during attention preparation."""
        device = attn_mask.device if attn_mask is not None else torch.device("cpu")
        return AttentionMaskBuilder(device).as_bsnd_fia_mask(batch_size, q_len)

    @staticmethod
    def _tree_fia_bsnd_shape(num_tokens: int, num_decodes: int) -> tuple[int, int] | None:
        """BSND only when tokens are ``k * (1+budget)`` matching ``num_decodes``.

        Other capture gears keep TND + 2D splitfuse; a 4D tree mask with
        sparse 3 is invalid.
        """
        bsnd = tree_verify_shape(num_tokens)
        if bsnd is None:
            return None
        n_dec, _q_len = bsnd
        if num_decodes > 0 and n_dec != num_decodes:
            return None
        return bsnd

    def _tree_decode_fia_eligible(self, attn_metadata: AscendMetadata) -> bool:
        if not tree_spec_enabled():
            return False
        mask = attn_metadata.attn_mask
        num_tokens = attn_metadata.actual_seq_lengths_q[-1]
        return (
            not _EXTRA_CTX.is_draft_model
            and mask is not None
            and mask.ndim == 4
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes > 0
            and attn_metadata.block_tables is not None
            and attn_metadata.attn_state != AscendAttentionState.PrefillNoCache
            and self._tree_fia_bsnd_shape(num_tokens, attn_metadata.num_decodes) is not None
        )

    def full_graph_tree_fia(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Capture tree decode FIA (BSND + custom mask), same topology as eager."""
        key, value, block_size, block_table, actual_seq_lengths_kv = self._get_fia_params(key, value, attn_metadata)
        num_tokens = attn_metadata.actual_seq_lengths_q[-1]
        bsnd = self._tree_fia_bsnd_shape(num_tokens, attn_metadata.num_decodes)
        assert bsnd is not None
        num_decodes, q_len = bsnd
        fia_query = query[: num_decodes * q_len].view(num_decodes, q_len, self.num_heads, self.head_size)
        fia_output = output[: num_decodes * q_len].view(num_decodes, q_len, self.num_heads, self.head_size)
        actual_seq_lengths_q = [q_len] * num_decodes
        if isinstance(actual_seq_lengths_kv, torch.Tensor):
            actual_seq_lengths_kv = actual_seq_lengths_kv[:num_decodes]
        else:
            actual_seq_lengths_kv = list(actual_seq_lengths_kv[:num_decodes])
        bt = block_table[:num_decodes] if block_table is not None else None
        paged_kwargs = None
        if bt is not None and key.ndim == value.ndim == 3 and (not key.is_contiguous() or not value.is_contiguous()):
            # Hybrid Attention/Mamba groups share physical block ownership.
            # Keep that pool intact and gather only this descriptor's pages.
            dense_key = key.new_empty((bt.numel(), *key.shape[1:]))
            dense_value = value.new_empty((bt.numel(), *value.shape[1:]))
            dense_bt = torch.arange(bt.numel(), dtype=bt.dtype, device=bt.device).view_as(bt)
            paged_kwargs = dict(
                key=key,
                value=value,
                block_table=bt,
                dense_key=dense_key,
                dense_value=dense_value,
                dense_block_table=dense_bt,
            )
            key, value, bt = dense_key, dense_value, dense_bt
        else:
            key = key.contiguous()
            value = value.contiguous()
        attn_mask = self._bsnd_tree_attn_mask(attn_metadata.attn_mask, num_decodes, q_len)
        softmax_lse = torch.empty(1, dtype=query.dtype, device=query.device)
        kwargs = {
            "query": fia_query,
            "key": key,
            "value": value,
            "atten_mask": attn_mask,
            "block_table": bt,
            "input_layout": "BSND",
            "block_size": block_size,
            "actual_seq_lengths": actual_seq_lengths_q,
            "actual_seq_lengths_kv": actual_seq_lengths_kv,
            "num_key_value_heads": self.num_kv_heads,
            "num_heads": self.num_heads,
            "scale": self.scale,
            "sparse_mode": 0,
            "pre_tokens": SWA_INT_MAX,
            "next_tokens": SWA_INT_MAX,
        }
        workspace = get_capture_resource(
            (_FIA_WORKSPACE_KEY, "tree"),
            lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(**kwargs),
            self._use_max_workspace_for_fia_graph,
        )
        op_kwargs = {**kwargs, "workspace": workspace, "out": [fia_output, softmax_lse]}
        operation = torch_npu.npu_fused_infer_attention_score.out
        if paged_kwargs is not None:
            operation = _tree_fia_paged_cache_out
            op_kwargs.update(paged_kwargs)
        register_task(operation, op_kwargs, TreeFIAParamProvider(self._layer_name, num_decodes, q_len))
        return output.view(num_tokens, self.num_heads, self.head_size), num_tokens

    def full_graph_fia_v2(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        key, value, block_size, block_table, actual_seq_lengths_kv = self._get_fia_params(key, value, attn_metadata)
        actual_seq_lengths_kv = attn_metadata.seq_lens
        num_tokens = attn_metadata.actual_seq_lengths_q[-1]
        actual_seq_lengths_q = attn_metadata.actual_seq_lengths_q
        softmax_lse = torch.empty(1, dtype=query.dtype, device=query.device)
        attn_mask = self._tnd_sparse34_mask(attn_metadata.attn_mask, query.device)
        output_view = output[: attn_metadata.num_actual_tokens]
        if block_table is None:
            key = key.contiguous()
            value = value.contiguous()

        use_max_workspace = self._use_max_workspace_for_fia_graph
        workspace = get_capture_resource(
            _FIA_V2_WORKSPACE_KEY,
            lambda: torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                query=query,
                key=key,
                value=value,
                atten_mask=attn_mask,
                block_table=block_table,
                input_layout="TND",
                block_size=block_size,
                actual_seq_qlen=actual_seq_lengths_q,
                actual_seq_kvlen=actual_seq_lengths_kv,
                num_key_value_heads=self.num_kv_heads,
                softmax_scale=self.scale,
                num_query_heads=self.num_heads,
                sparse_mode=4 if self.sliding_window is not None else 3,
                pre_tokens=self.sliding_window if self.sliding_window is not None else SWA_INT_MAX,
                next_tokens=0,
                learnable_sink=self.sinks,
            ),
            use_max_workspace,
        )
        register_task(
            torch_npu.npu_fused_infer_attention_score_v2.out,
            {
                "query": query,
                "key": key,
                "value": value,
                "atten_mask": attn_mask,
                "block_table": block_table,
                "input_layout": "TND",
                "block_size": block_size,
                "actual_seq_qlen": actual_seq_lengths_q,
                "actual_seq_kvlen": actual_seq_lengths_kv,
                "num_key_value_heads": self.num_kv_heads,
                "num_query_heads": self.num_heads,
                "sparse_mode": 4 if self.sliding_window is not None else 3,
                "pre_tokens": self.sliding_window if self.sliding_window is not None else SWA_INT_MAX,
                "next_tokens": 0,
                "softmax_scale": self.scale,
                "learnable_sink": self.sinks,
                "workspace": workspace,
                "out": [output_view, softmax_lse],
            },
            FIAV2ParamProvider(self._layer_name),
        )
        return output, num_tokens

    def full_graph_pa(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
    ):
        workspace = get_capture_resource(
            _PA_WORKSPACE_KEY,
            lambda: torch_npu._npu_paged_attention_get_workspace(
                query=query,
                key_cache=self.key_cache,
                value_cache=self.value_cache,
                num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                scale_value=self.scale,
                block_table=attn_metadata.block_tables,
                context_lens=attn_metadata.seq_lens,
                out=output,
            ),
        )
        register_task(
            torch_npu._npu_paged_attention,
            {
                "query": query,
                "key_cache": self.key_cache,
                "value_cache": self.value_cache,
                "num_kv_heads": self.num_kv_heads,
                "num_heads": self.num_heads,
                "scale_value": self.scale,
                "block_table": attn_metadata.block_tables,
                "context_lens": attn_metadata.seq_lens,
                "out": output,
                "workspace": workspace,
            },
            PAParamProvider(self._layer_name),
        )
        return output

    def _get_kv_cache_block_size(self, cache: torch.Tensor) -> int:
        """Read tokens per page from an NZ, head-major or token-major cache view."""
        if cache.ndim == 5:
            # C8 dequantization also accepts prepacked [blocks, heads, D/32, tokens, 32].
            return cache.shape[3]
        return cache.shape[2 if self.use_bnsd_kv_cache else 1]

    def _get_kv_cache_view(self, key: torch.Tensor, value: torch.Tensor):
        block_size = self._get_kv_cache_block_size(key)
        if not self.use_bnsd_kv_cache:
            num_block = key.shape[0]
            key = key.view(num_block, block_size, -1)
            value = value.view(num_block, block_size, -1)
        return key, value, block_size

    def _get_fia_params(self, key: torch.Tensor, value: torch.Tensor, attn_metadata: AscendMetadata, kv_cache=None):
        # PrefillNoCache doesn't need key_cache, but other modes do.
        # A KV-sharing consumer layer has no K/V of its own (key is None) and can
        # only read the producer layer's cache, so it always needs it.
        needs_cache = attn_metadata.attn_state != AscendAttentionState.PrefillNoCache or key is None
        if needs_cache:
            # Initialize cache from kv_cache if not already set (for DecodeOnly mode)
            if self.key_cache is None and kv_cache is not None:
                if (
                    isinstance(kv_cache, torch.Tensor)
                    and kv_cache.dim() > 0
                    and kv_cache.shape[0] == 2
                    or isinstance(kv_cache, (list, tuple))
                    and len(kv_cache) >= 2
                ):
                    self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]

            if self.key_cache is None or self.value_cache is None:
                raise RuntimeError(
                    "key_cache or value_cache is None in _get_fia_params for "
                    f"mode {attn_metadata.attn_state}. kv_cache={kv_cache}"
                )

        if attn_metadata.attn_state == AscendAttentionState.PrefillNoCache and key is not None:
            block_size = 128
            block_table = None
            actual_seq_lengths_kv = attn_metadata.actual_seq_lengths_q
            if self.attn_type == AttentionType.ENCODER_DECODER:
                actual_seq_lengths_kv = torch.cumsum(attn_metadata.seq_lens, dim=0).tolist()
        elif attn_metadata.attn_state == AscendAttentionState.PrefillCacheHit:
            batch_size = attn_metadata.seq_lens.shape[0]
            block_table = attn_metadata.block_tables[:batch_size, :]
            key, value, block_size = self._get_kv_cache_view(self.key_cache, self.value_cache)
            actual_seq_lengths_kv = attn_metadata.seq_lens_list
        elif attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
            key, value, block_size = self._get_kv_cache_view(self.key_cache, self.value_cache)
            block_table = attn_metadata.block_tables
            actual_seq_lengths_kv = attn_metadata.seq_lens_list
        # chunked prefill.
        else:
            key, value, block_size = self._get_kv_cache_view(self.key_cache, self.value_cache)
            block_table = attn_metadata.block_tables
            actual_seq_lengths_kv = attn_metadata.seq_lens_list
        return key, value, block_size, block_table, actual_seq_lengths_kv

    def forward_fused_infer_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        kv_cache=None,
    ):
        # we inherit ForwardContext in model runner v2, when enable model
        # runner v2, there is not capturing attribute in forward_context,
        # just use getattr to avoid attribute error.
        if _EXTRA_CTX.capturing:
            if self.sinks is not None:
                attn_output, num_tokens = self.full_graph_fia_v2(query, key, value, attn_metadata, output)
                output[:num_tokens] = attn_output[:num_tokens]
                return output
            if self._tree_decode_fia_eligible(attn_metadata):
                attn_output, num_tokens = self.full_graph_tree_fia(query, key, value, attn_metadata, output)
                output[:num_tokens] = attn_output[:num_tokens]
                return output
            attn_output, num_tokens = self.full_graph_fia(query, key, value, attn_metadata, output)
            output[:num_tokens] = attn_output[:num_tokens]
            return output
        passed_value = value
        prefill_no_cache = attn_metadata.attn_state == AscendAttentionState.PrefillNoCache
        # `key is None` also holds for every layer in decode; a layer without its
        # own K/V only reads the shared cache when it runs prefill.
        reads_shared_kv = prefill_no_cache and key is None
        key, value, block_size, block_table, actual_seq_lengths_kv = self._get_fia_params(
            key, value, attn_metadata, kv_cache
        )
        num_tokens = attn_metadata.actual_seq_lengths_q[-1]
        query = query[:num_tokens]
        if prefill_no_cache and self.attn_type != AttentionType.ENCODER_DECODER and not reads_shared_kv:
            key = key[:num_tokens]
            value = value[:num_tokens]
        if block_table is None:
            key = key.contiguous()
            value = value.contiguous()

        # Get workspace from cache or calculate it if not present.
        if self.sinks is not None:
            actual_seq_qlen = attn_metadata.actual_seq_lengths_q
            if attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
                actual_seq_qlen = torch.tensor([1] * len(attn_metadata.seq_lens_list), dtype=torch.int32).cumsum(dim=0)
            if self.sliding_window is not None:
                sparse_mode = 4
            else:
                sparse_mode = 3
            attn_output, _ = torch_npu.npu_fused_infer_attention_score_v2(
                query,
                key.contiguous(),
                value.contiguous(),
                num_query_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                input_layout="TND",
                pre_tokens=self.sliding_window if self.sliding_window is not None else SWA_INT_MAX,
                next_tokens=0,
                atten_mask=self._tnd_sparse34_mask(attn_metadata.attn_mask, query.device),
                sparse_mode=sparse_mode,
                softmax_scale=self.scale,
                block_table=block_table,
                block_size=block_size,
                actual_seq_qlen=actual_seq_qlen,
                actual_seq_kvlen=actual_seq_lengths_kv,
                learnable_sink=self.sinks,
            )
        else:
            if not attn_metadata.causal and self.sliding_window is not None:
                attn_mask, sparse_mode, pre_tokens, next_tokens = self._get_fia_mask_params(attn_metadata, query.device)
                attn_output, _ = torch_npu.npu_fused_infer_attention_score(
                    query=query,
                    key=key,
                    value=value,
                    atten_mask=attn_mask,
                    block_table=block_table,
                    input_layout="TND",
                    block_size=block_size,
                    actual_seq_lengths=attn_metadata.actual_seq_lengths_q,
                    actual_seq_lengths_kv=actual_seq_lengths_kv,
                    num_key_value_heads=self.num_kv_heads,
                    num_heads=self.num_heads,
                    scale=self.scale,
                    sparse_mode=sparse_mode,
                    pre_tokens=pre_tokens,
                    next_tokens=next_tokens,
                )
            elif not attn_metadata.causal:
                attn_output, _ = torch_npu.npu_fused_infer_attention_score(
                    query=query,
                    key=key,
                    value=value,
                    block_table=block_table,
                    input_layout="TND",
                    block_size=block_size,
                    actual_seq_lengths=attn_metadata.actual_seq_lengths_q,
                    actual_seq_lengths_kv=actual_seq_lengths_kv,
                    num_key_value_heads=self.num_kv_heads,
                    num_heads=self.num_heads,
                    scale=self.scale,
                    sparse_mode=0,
                )
            elif self.sliding_window is not None:
                attn_mask, sparse_mode, pre_tokens, next_tokens = self._get_fia_mask_params(attn_metadata, query.device)
                attn_output, _ = torch_npu.npu_fused_infer_attention_score(
                    query=query,
                    key=key,
                    value=value,
                    atten_mask=attn_mask,
                    block_table=block_table,
                    input_layout="TND",
                    block_size=block_size,
                    actual_seq_lengths=attn_metadata.actual_seq_lengths_q,
                    actual_seq_lengths_kv=actual_seq_lengths_kv,
                    num_key_value_heads=self.num_kv_heads,
                    num_heads=self.num_heads,
                    scale=self.scale,
                    pre_tokens=pre_tokens,
                    next_tokens=next_tokens,
                    sparse_mode=sparse_mode,
                )
            else:
                has_tree_mask = (
                    attn_metadata.attn_mask is not None
                    and attn_metadata.attn_mask.ndim == 4
                    and tree_spec_enabled()
                    and not _EXTRA_CTX.is_draft_model
                )
                # ChunkedPrefill mixing prefill+decode: split into a per-phase
                # FIA call each (A5 only).
                # NOTE: Batch-invariant execution also requires prefill and
                # decode to be processed separately, regardless of the device
                # generation or attention state. Outside batch-invariant mode,
                # preserve the existing A5 behavior for performance optimization.
                if (
                    (
                        envs_vllm.VLLM_BATCH_INVARIANT
                        or (
                            get_current_hardware_profile().supports(HardwareCapability.CHUNKED_PREFILL_PHASE_SPLIT)
                            and attn_metadata.attn_state == AscendAttentionState.ChunkedPrefill
                        )
                        or has_tree_mask
                    )
                    and attn_metadata.num_decodes > 0
                    and attn_metadata.num_prefills > 0
                ):
                    return self._forward_fia_chunked_prefill_split(
                        query, key, value, key, passed_value, block_size, block_table, attn_metadata, output
                    )

                # FIA enables page attention only when block_table is set.
                # PrefillNoCache keeps 3D dense K/V; BSND 4D query then hits
                # "value'dim should equal to query's dim".
                if has_tree_mask and block_table is not None:
                    attn_output = self._forward_tree_decode_fia(
                        query,
                        key,
                        value,
                        block_size,
                        block_table,
                        attn_metadata,
                        actual_seq_lengths_kv,
                        num_tokens,
                        attn_metadata.num_decodes,
                    )
                else:
                    # Decode-only eager batches: every query token attends to all
                    # its cached keys, so causal masking is implicit. Skip the
                    # explicit mask and use sparse_mode=0 to avoid redundant mask
                    # construction in FIA (issue #16889, same pattern as #10302).
                    # max_query_len == 1 guarantees every request has a single
                    # query token; multi-token batches labeled DecodeOnly
                    # (spec-decode draft/verify) keep the mask, cf. #17948.
                    is_decode = (
                        attn_metadata.attn_state == AscendAttentionState.DecodeOnly and attn_metadata.max_query_len == 1
                    )
                    attn_output, _ = DeviceOperator.npu_fused_infer_attention_score(
                        query=query,
                        key=key,
                        value=value,
                        atten_mask=None if is_decode else self._tnd_sparse34_mask(attn_metadata.attn_mask, query.device)
                        if has_tree_mask else attn_metadata.attn_mask,
                        block_table=block_table,
                        input_layout="TND",
                        block_size=block_size,
                        actual_seq_lengths=attn_metadata.actual_seq_lengths_q,
                        actual_seq_lengths_kv=actual_seq_lengths_kv,
                        num_key_value_heads=self.num_kv_heads,
                        num_heads=self.num_heads,
                        head_size=self.head_size,
                        scale=self.scale,
                        key_cache=self.key_cache,
                        value_cache=self.value_cache,
                        current_key=key,
                        current_value=passed_value,
                        attn_metadata=attn_metadata,
                        is_prefill_no_cache=prefill_no_cache and not reads_shared_kv,
                        sparse_mode=0 if is_decode else 3,
                    )

            attn_output = attn_output.view(num_tokens, self.num_heads, self.head_size)
        output[:num_tokens] = attn_output[:num_tokens]
        return output

    def _forward_tree_decode_fia(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_size: int,
        block_table: torch.Tensor,
        attn_metadata: AscendMetadata,
        actual_seq_lengths_kv,
        num_tokens: int,
        num_decodes: int,
    ) -> torch.Tensor:
        """Verify every decode row with its ancestor mask in BSND layout."""
        attn_mask = attn_metadata.attn_mask
        assert attn_mask is not None and attn_mask.ndim == 4
        kv_lens = (
            actual_seq_lengths_kv[:num_decodes].tolist()
            if isinstance(actual_seq_lengths_kv, torch.Tensor)
            else list(actual_seq_lengths_kv[:num_decodes])
        )
        bt = block_table[:num_decodes]
        if key.ndim == value.ndim == 3 and (not key.is_contiguous() or not value.is_contiguous()):
            # Gather only the live pages when attention and Mamba share a pool.
            from vllm_ascend.ops.triton.spec_decode.tree.kv_transport import gather_tree_cache_rows

            dense_key = key.new_empty((bt.numel(), *key.shape[1:]))
            dense_value = value.new_empty((bt.numel(), *value.shape[1:]))
            page_indices = bt.reshape(-1, 1)
            gather_tree_cache_rows(key, page_indices, dense_key)
            gather_tree_cache_rows(value, page_indices, dense_value)
            key, value = dense_key, dense_value
            bt = torch.arange(bt.numel(), dtype=bt.dtype, device=bt.device).view_as(bt)

        def run(q, table, mask, seq_lens):
            result, _ = torch_npu.npu_fused_infer_attention_score(
                query=q,
                key=key,
                value=value,
                atten_mask=mask,
                block_table=table,
                input_layout="BSND",
                block_size=block_size,
                actual_seq_lengths=[q.shape[1]] * q.shape[0],
                actual_seq_lengths_kv=seq_lens,
                num_key_value_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                scale=self.scale,
                sparse_mode=0,
            )
            return result

        shape = self._tree_fia_bsnd_shape(num_tokens, num_decodes)
        if shape is not None:
            num_decodes, q_len = shape
            mask = self._bsnd_tree_attn_mask(attn_mask, num_decodes, q_len)
            return run(query.view(num_decodes, q_len, self.num_heads, self.head_size), bt, mask, kv_lens).flatten(0, 1)

        # TND's compressed causal mask cannot represent a truncated tree.
        # Each request gets an independent BSND call at its actual width.
        rows = []
        q_start = 0
        for row, q_end in enumerate(attn_metadata.actual_seq_lengths_q[:num_decodes]):
            if q_end > q_start:
                row_mask = attn_mask[row : row + 1, 0, : q_end - q_start]
                rows.append(run(query[None, q_start:q_end], bt[row : row + 1], row_mask, kv_lens[row : row + 1])[0])
            q_start = q_end
        return torch.cat(rows, dim=0)

    def _forward_fia_chunked_prefill_split(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        current_key: torch.Tensor,
        current_value: torch.Tensor,
        block_size: int,
        block_table: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """ChunkedPrefill with mixed prefill/decode: run decode and prefill in
        separate FIA calls. split_decodes_and_prefills has reordered the batch
        so decodes occupy [0, num_decode_tokens) and prefills the rest
        """
        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens
        actual_seq_qlen = attn_metadata.actual_seq_lengths_q
        seq_lens_list = attn_metadata.seq_lens_list
        num_tokens = int(actual_seq_qlen[-1])
        tree_spec = tree_spec_enabled()

        # decode part
        if num_decode_tokens > 0:
            if tree_spec and attn_metadata.attn_mask is not None and attn_metadata.attn_mask.ndim == 4:
                decode_out = self._forward_tree_decode_fia(
                    query[:num_decode_tokens],
                    key,
                    value,
                    block_size,
                    block_table[:num_decodes],
                    attn_metadata,
                    seq_lens_list[:num_decodes],
                    num_decode_tokens,
                    num_decodes,
                )
                output[:num_decode_tokens] = decode_out
            else:
                # Only skip the explicit mask when every decode request carries
                # exactly one query token: split_decodes_and_prefills classifies
                # short extends (query_len <= decode_threshold) and speculative
                # verification blocks as decodes too, and those multi-token
                # queries still need the causal mask (issue #16889, cf. #17948).
                decode_skips_mask = num_decode_tokens == num_decodes
                decode_out, _ = DeviceOperator.npu_fused_infer_attention_score(
                    query=query[:num_decode_tokens],
                    key=key,
                    value=value,
                    atten_mask=None if decode_skips_mask else attn_metadata.attn_mask,
                    block_table=block_table[:num_decodes],
                    input_layout="TND",
                    block_size=block_size,
                    # cumulative offset from 0; leading num_decodes entries used as-is
                    actual_seq_lengths=actual_seq_qlen[:num_decodes],
                    actual_seq_lengths_kv=seq_lens_list[:num_decodes],
                    num_key_value_heads=self.num_kv_heads,
                    num_heads=self.num_heads,
                    head_size=self.head_size,
                    scale=self.scale,
                    key_cache=self.key_cache,
                    value_cache=self.value_cache,
                    current_key=key,
                    current_value=value,
                    attn_metadata=attn_metadata,
                    is_prefill_no_cache=False,
                    sparse_mode=0 if decode_skips_mask else 3,
                )
                output[:num_decode_tokens] = decode_out.view(num_decode_tokens, self.num_heads, self.head_size)

        # prefill part
        if attn_metadata.num_prefills > 0:
            # rebase cumulative q offsets to start at 0 for the prefill slice
            prefill_seq_qlen = [
                actual_seq_qlen[i] - num_decode_tokens for i in range(num_decodes, len(actual_seq_qlen))
            ]
            if tree_spec:
                prefill_mask = AttentionMaskBuilder(attn_metadata.attn_mask.device).get_splitfuse_attn_mask()
            else:
                prefill_mask = attn_metadata.attn_mask
            prefill_out, _ = DeviceOperator.npu_fused_infer_attention_score(
                query=query[num_decode_tokens:num_tokens],
                key=key,
                value=value,
                atten_mask=prefill_mask,
                block_table=block_table[num_decodes:],
                input_layout="TND",
                block_size=block_size,
                actual_seq_lengths=prefill_seq_qlen,
                actual_seq_lengths_kv=seq_lens_list[num_decodes:],
                num_key_value_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                head_size=self.head_size,
                scale=self.scale,
                key_cache=self.key_cache,
                value_cache=self.value_cache,
                current_key=key,
                current_value=value,
                attn_metadata=attn_metadata,
                is_prefill_no_cache=False,
                sparse_mode=3,
            )
            n_prefill = num_tokens - num_decode_tokens
            output[num_decode_tokens:num_tokens] = prefill_out.view(n_prefill, self.num_heads, self.head_size)
        return output

    def forward_paged_attention(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if _EXTRA_CTX.capturing:
            return self.full_graph_pa(query, attn_metadata, output)
        torch_npu._npu_paged_attention(
            query=query,
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            num_kv_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            scale_value=self.scale,
            block_table=attn_metadata.block_tables,
            context_lens=attn_metadata.seq_lens,
            out=output,
        )
        return output

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        _: torch.Tensor,
    ) -> torch.Tensor:
        # use default sparse_mode 0 in normal scenario, which means no mask works on it
        # Pad actual_seq_len with 0 when num_tokens > actual_seq_len in TND layout
        actual_seq_qlen = attn_metadata.actual_seq_lengths_q
        if query.shape[0] > actual_seq_qlen[-1]:
            actual_seq_qlen = actual_seq_qlen + [0]
        return torch_npu.npu_fusion_attention(
            query=query,
            key=key,
            value=value,
            head_num=self.num_heads,
            input_layout="TND",
            scale=self.scale,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_kvlen=actual_seq_qlen,
        )[0]

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: list[torch.Tensor],
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type in (AttentionType.ENCODER_ONLY):
            return

        if self.key_cache is None:
            self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]

        DeviceOperator.reshape_and_cache(
            key=key,
            value=value,
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            slot_mapping=slot_mapping,
            use_bnsd=self.use_bnsd_kv_cache,
        )

    def reshape_and_cache(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ):
        if len(kv_cache) > 1:
            if self.key_cache is None:
                self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
            if self.kv_sharing_target_layer_name is not None:
                # KV-sharing target layers consume another layer's cache.
                # Writing their dummy/current K/V would overwrite shared slots.
                if self.is_kv_producer:
                    attn_metadata.reshape_cache_event.record()
                return query, key, value, output
            slots = attn_metadata.slot_mapping
            encoder_decoder = self.attn_type == AttentionType.ENCODER_DECODER
            key_to_cache = key[: attn_metadata.num_actual_tokens] if not encoder_decoder else key
            value_to_cache = value[: attn_metadata.num_actual_tokens] if not encoder_decoder else value
            # quick fix to make sure slots is int32 for cross attention case.
            # see: https://github.com/vllm-project/vllm/blob/ce88756b967c2c5006746a424c15dd59a284ed8c/vllm/model_executor/layers/attention/cross_attention.py#L117
            slots_to_cache = slots[: attn_metadata.num_actual_tokens] if not encoder_decoder else slots.to(torch.int32)
            DeviceOperator.reshape_and_cache(
                key=key_to_cache,
                value=value_to_cache,
                key_cache=self.key_cache,
                value_cache=self.value_cache,
                slot_mapping=slots_to_cache,
                use_bnsd=self.use_bnsd_kv_cache,
            )
            notify_kv_cache_written()
        return query, key, value, output

    # Keep PCP gathering outside reshape_and_cache: derived implementations
    # such as C8 reuse that method but are outside this PCP feature matrix.
    # Gathered inputs still flow through the canonical cache writer below.
    def _reshape_and_cache_pcp(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ):
        if len(kv_cache) <= 1:
            return query, key, value, output

        expanded_slot_mapping = attn_metadata.slot_mapping
        local_num_input_tokens = attn_metadata.pcp_local_num_input_tokens
        assert local_num_input_tokens is not None, "PCP GQA metadata must be finalized before execution."
        if key.shape[0] < local_num_input_tokens:
            raise RuntimeError(
                f"PCP GQA input is shorter than the rank-local padded batch: {key.shape[0]} < {local_num_input_tokens}."
            )

        (cache_key, cache_value), cache_slot_mapping = _gather_prefill_cache_inputs(
            (
                key[:local_num_input_tokens],
                value[:local_num_input_tokens],
            ),
            expanded_slot_mapping,
            get_pcp_num_replicated_tokens(attn_metadata.num_decode_tokens, self.is_pcp_decode_sharded),
        )
        local_num_actual_tokens = attn_metadata.num_actual_tokens
        try:
            attn_metadata.slot_mapping = cache_slot_mapping
            attn_metadata.num_actual_tokens = cache_key.shape[0]
            self.reshape_and_cache(query, cache_key, cache_value, kv_cache, attn_metadata, output)
        finally:
            attn_metadata.slot_mapping = expanded_slot_mapping
            attn_metadata.num_actual_tokens = local_num_actual_tokens

        return query, cache_key, cache_value, output

    def forward_impl(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ):
        with attention_transfer_window():
            if attn_metadata.num_actual_tokens == 0:
                return output.zero_()

            diffusion_causal = getattr(attn_metadata, "diffusion_causal", None)
            if isinstance(diffusion_causal, torch.Tensor):
                # KV has already been written once by forward(). Both calls
                # read the same cache; each has a fixed FIA mask mode even
                # when request phases change between graph replays.
                causal = replace(attn_metadata, num_decodes=0)
                bidirectional = replace(causal, causal=False)
                alternate = torch.empty_like(output)
                self.forward_fused_infer_attention(query, key, value, causal, output, kv_cache)
                self.forward_fused_infer_attention(query, key, value, bidirectional, alternate, kv_cache)
                num_tokens = attn_metadata.actual_seq_lengths_q[-1]
                mask = diffusion_causal[:num_tokens].view(-1, 1, 1)
                output[:num_tokens].copy_(torch.where(mask, output[:num_tokens], alternate[:num_tokens]))
                return output

            num_tokens = query.shape[0]

            if (
                attn_metadata.attn_state == AscendAttentionState.DecodeOnly
                and self.sliding_window is None
                and using_paged_attention(num_tokens, self.vllm_config, self.head_size)
            ):
                output = self.forward_paged_attention(query, attn_metadata, output)
            else:
                output = self.forward_fused_infer_attention(query, key, value, attn_metadata, output, kv_cache)

            return output

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with Ascend attention.
        Args:
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [2, num_blocks, block_size, num_kv_heads, head_size]
            attn_metadata: Metadata for attention.
        Returns:
            shape = [num_tokens, num_heads * head_size]
        """
        assert output is not None, "Output tensor must be provided."
        self._layer_name = layer.layer_name

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not yet supported for AscendAttentionBackendImpl")

        assert layer._k_scale_float == 1.0 and layer._v_scale_float == 1.0
        num_tokens = query.shape[0]
        if attn_metadata is None:
            return output.fill_(0)

        # Initialize key_cache and value_cache from kv_cache if not already set.
        # This is needed for DecodeOnly mode where key/value are None but we still
        # need access to the cache for attention computation.
        if self.key_cache is None and kv_cache is not None:
            if (
                isinstance(kv_cache, torch.Tensor)
                and kv_cache.dim() > 0
                and kv_cache.shape[0] == 2
                or isinstance(kv_cache, (list, tuple))
                and len(kv_cache) >= 2
            ):
                self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]

        output_padded = None
        if key is not None and value is not None:
            output_padded = output
            # Only PCP-context metadata expands the slot mapping to every
            # rank's tokens; a replicated draft decode writes its local slots.
            if attn_metadata.uses_pcp_sharded_layout:
                assert attn_metadata.pcp_local_num_input_tokens is not None, "PCP metadata must be finalized."
                query, key, value, output_padded = self._reshape_and_cache_pcp(
                    query, key, value, kv_cache, attn_metadata, output
                )
            else:
                query, key, value, output_padded = self.reshape_and_cache(
                    query, key, value, kv_cache, attn_metadata, output
                )
        # pooling model branch. ENCODER_ONLY layers are bidirectional even when the metadata of a
        # hybrid model still says causal (they never go through the EncoderOnlyAttention wrapper).
        if attn_metadata.model_runner_type == "pooling" and (
            not attn_metadata.causal or self.attn_type == AttentionType.ENCODER_ONLY
        ):
            attn_output = self._forward_encoder_attention(query, key, value, attn_metadata, output)
            output[:num_tokens] = attn_output[:num_tokens]
            return output
        if output_padded is not None:
            attn_output = self.forward_impl(query, key, value, kv_cache, attn_metadata, output_padded)
        else:
            attn_output = self.forward_impl(query, key, value, kv_cache, attn_metadata, output)
        output[:num_tokens] = attn_output[:num_tokens]
        return output


class AscendC8AttentionBackendImpl(AscendAttentionBackendImpl):
    """Attention backend implementation for INT8 KV cache (C8/QuaRot) models.

    This subclass handles static per-channel INT8 KV cache quantization.
    It is activated via class surgery in AscendC8KVCacheAttentionMethod.create_weights
    (vllm_ascend/quantization/methods/kv_c8.py)
    so that C8 attention layers automatically use this forward path.
    """

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        self._layer_name = layer.layer_name

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not yet supported for AscendC8AttentionBackendImpl")

        num_tokens = query.shape[0]
        if attn_metadata is None:
            return output.fill_(0)

        self._prepare_c8_scales(layer, query.device)
        # A KV-sharing consumer layer skips _reshape_and_cache, so initialize the
        # producer's cache here before reading it.
        if key is None and self.key_cache is None and kv_cache is not None and len(kv_cache) > 1:
            self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
        float_key, float_value = None, None
        if self.vllm_config.kv_transfer_config is None:
            if key is not None and value is not None:
                if attn_metadata.attn_state != AscendAttentionState.DecodeOnly:
                    float_key, float_value = key, value
                key, value = self._quantize_kv_to_int8(key, value, layer, attn_metadata.num_actual_tokens)
                query, key, value, _ = self._reshape_and_cache(query, key, value, kv_cache, attn_metadata, output)
            # pooling model branch
            if attn_metadata.model_runner_type == "pooling":
                attn_output = self._forward_encoder_attention(query, key, value, attn_metadata, output)
                output[:num_tokens] = attn_output[:num_tokens]
                return output

            # When `modelrunnerv2` compiles the graph, the value of `attn_metadata.attn_state` is `None`;
            # therefore, the graph-mode condition needs to be evaluated earlier.
            if _EXTRA_CTX.capturing:
                attn_output, num_tokens = self.full_graph_fia(query, key, value, attn_metadata, output, layer)
                output[:num_tokens] = attn_output[:num_tokens]
                return output
            if attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
                return self._forward_c8_decode(query, attn_metadata, output, layer)
            elif attn_metadata.attn_state == AscendAttentionState.ChunkedPrefill:
                return self._forward_c8_chunked_prefill(query, float_key, float_value, attn_metadata, output, layer)
            else:
                return self._forward_c8_fused_infer_attention(
                    query,
                    float_key if float_key is not None else key,
                    float_value if float_value is not None else value,
                    attn_metadata,
                    output,
                    layer,
                )
        else:
            if attn_metadata.attn_state != AscendAttentionState.DecodeOnly and self.is_kv_producer:
                output_padded = None
                if key is not None and value is not None:
                    output_padded = output
                    query, key, value, output_padded = self.reshape_and_cache(
                        query, key, value, kv_cache, attn_metadata, output
                    )
                # pooling model branch
                if attn_metadata.model_runner_type == "pooling":
                    attn_output = self._forward_encoder_attention(query, key, value, attn_metadata, output)
                    output[:num_tokens] = attn_output[:num_tokens]
                    return output
                if output_padded is not None:
                    attn_output = self.forward_impl(query, key, value, kv_cache, attn_metadata, output_padded)
                else:
                    attn_output = self.forward_impl(query, key, value, kv_cache, attn_metadata, output)
                output[:num_tokens] = attn_output[:num_tokens]
                return output
            elif not self.is_kv_producer:
                if key is not None and value is not None:
                    key, value = self._quantize_kv_to_int8(key, value, layer, attn_metadata.num_actual_tokens)
                    query, key, value, _ = self._reshape_and_cache(query, key, value, kv_cache, attn_metadata, output)
                # pooling model branch
                if attn_metadata.model_runner_type == "pooling":
                    attn_output = self._forward_encoder_attention(query, key, value, attn_metadata, output)
                    output[:num_tokens] = attn_output[:num_tokens]
                    return output
                if _EXTRA_CTX.capturing:
                    attn_output, num_tokens = self.full_graph_fia(query, key, value, attn_metadata, output, layer)
                    output[:num_tokens] = attn_output[:num_tokens]
                    return output
                elif attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
                    return self._forward_c8_decode(query, attn_metadata, output, layer)

    def _nz_5d_view(self, cache: torch.Tensor, block_size: int) -> torch.Tensor:
        """View a KV cache tensor in NZ 5D layout: (num_blocks, num_kv_heads, head_size//nz, block_size, nz)."""
        NZ_FMT_LAST_DIM = 32
        return cache.view(-1, self.num_kv_heads, self.head_size // NZ_FMT_LAST_DIM, block_size, NZ_FMT_LAST_DIM)

    def _prepare_c8_scales(self, layer: AttentionLayer, device: torch.device) -> None:
        """Shard per-channel C8 scales/offsets to this TP rank and pre-compute
        BF16 BNSD antiquant tensors for FIA V1 decode fast path.
        """
        if hasattr(layer, "_c8_scales_prepared"):
            return

        def _shard_and_reshape(raw: torch.Tensor) -> torch.Tensor:
            if raw.numel() == 1:
                return raw.to(device=device)
            expected = self.num_kv_heads * self.head_size
            if raw.numel() != expected:
                total_kv_heads = raw.numel() // self.head_size
                tp_rank = get_tensor_model_parallel_rank()
                tp_size = get_tensor_model_parallel_world_size()
                kv_head_start = tp_rank * total_kv_heads // tp_size
                raw = raw.view(total_kv_heads, self.head_size)[
                    kv_head_start : kv_head_start + self.num_kv_heads
                ].contiguous()
            return raw.view(1, self.num_kv_heads, self.head_size).to(device=device)

        layer._c8_k_scale = _shard_and_reshape(layer.k_cache_scale.data)
        layer._c8_k_offset = _shard_and_reshape(layer.k_cache_offset.data)
        layer._c8_v_scale = _shard_and_reshape(layer.v_cache_scale.data)
        layer._c8_v_offset = _shard_and_reshape(layer.v_cache_offset.data)

        layer._c8_k_inv_scale = 1.0 / layer._c8_k_scale
        layer._c8_v_inv_scale = 1.0 / layer._c8_v_scale

        nz_bnsd = (self.num_kv_heads, 1, self.head_size)
        layer._c8_k_aq_scale_nz_bnsd = layer._c8_k_scale.view(nz_bnsd).contiguous()
        layer._c8_v_aq_scale_nz_bnsd = layer._c8_v_scale.view(nz_bnsd).contiguous()

        layer._c8_scales_prepared = True

    def _dequant_paged_kv_to_dense(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: list,
        target_dtype: torch.dtype,
        layer,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather paged INT8 KV blocks and dequantize."""
        batch_size = block_table.shape[0]
        max_blocks_per_seq = block_table.shape[1]

        # NZ 5D view: (num_blocks, num_kv_heads, head_size//nz, block_size, nz)
        block_size = self._get_kv_cache_block_size(key)
        max_tokens_padded = max_blocks_per_seq * block_size

        flat_ids = block_table.reshape(-1)
        key_nz = self._nz_5d_view(key, block_size)
        value_nz = self._nz_5d_view(value, block_size)

        # Gather: (batch*max_blocks, H, D//nz, S, nz)
        gathered_k = key_nz[flat_ids]
        gathered_v = value_nz[flat_ids]
        # NZ→ND conversion: permute (S, H, D//nz, nz) → reshape (S, H, D)
        gathered_k = (
            gathered_k.permute(0, 3, 1, 2, 4)
            .contiguous()
            .view(batch_size, max_tokens_padded, self.num_kv_heads, self.head_size)
        )
        gathered_v = (
            gathered_v.permute(0, 3, 1, 2, 4)
            .contiguous()
            .view(batch_size, max_tokens_padded, self.num_kv_heads, self.head_size)
        )

        seq_lens_t = torch.tensor(seq_lens, dtype=torch.long, device=key.device)
        positions = torch.arange(max_tokens_padded, dtype=torch.long, device=key.device)
        valid_mask = (positions.unsqueeze(0) < seq_lens_t.unsqueeze(1)).view(-1)

        dense_k = gathered_k.view(-1, self.num_kv_heads, self.head_size)[valid_mask]
        dense_v = gathered_v.view(-1, self.num_kv_heads, self.head_size)[valid_mask]

        # Scale-only dequant for NZ (symmetric)
        dense_k = dense_k.to(target_dtype) * layer._c8_k_scale
        dense_v = dense_v.to(target_dtype) * layer._c8_v_scale
        return dense_k, dense_v

    def _quantize_kv_to_int8(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        layer: AttentionLayer,
        num_actual_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize K/V from float to INT8 using static per-channel C8 scales."""
        actual_key = key[:num_actual_tokens]
        actual_value = value[:num_actual_tokens]

        k_int8 = torch.clamp(
            torch.round(actual_key * layer._c8_k_inv_scale + layer._c8_k_offset),
            -128,
            127,
        ).to(torch.int8)
        v_int8 = torch.clamp(
            torch.round(actual_value * layer._c8_v_inv_scale + layer._c8_v_offset),
            -128,
            127,
        ).to(torch.int8)
        return k_int8, v_int8

    def _forward_c8_decode(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        layer: AttentionLayer,
    ) -> torch.Tensor:
        """C8 decode via FIA V1 BNSD with native paged INT8 KV + perchannel antiquant."""
        block_size = self._get_kv_cache_block_size(self.key_cache)
        assert block_size % 32 == 0, f"C8 INT8 KV cache requires block_size to be a multiple of 32, got {block_size}"
        batch_size = len(attn_metadata.seq_lens_list)

        key = self._nz_5d_view(self.key_cache, block_size)
        value = self._nz_5d_view(self.value_cache, block_size)

        attn_output, _ = torch_npu.npu_fused_infer_attention_score(
            query[:batch_size].unsqueeze(2),
            key,
            value,
            key_antiquant_scale=layer._c8_k_aq_scale_nz_bnsd,
            value_antiquant_scale=layer._c8_v_aq_scale_nz_bnsd,
            block_table=attn_metadata.block_tables,
            actual_seq_lengths_kv=attn_metadata.seq_lens_list,
            num_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            input_layout="BNSD",
            scale=self.scale,
            block_size=block_size,
            antiquant_mode=0,
            key_antiquant_mode=0,
            value_antiquant_mode=0,
            inner_precise=1,
            sparse_mode=0,
        )
        attn_output = attn_output.squeeze(2)
        output[:batch_size] = attn_output
        return output

    def _forward_c8_chunked_prefill(
        self,
        query: torch.Tensor,
        float_key: torch.Tensor | None,
        float_value: torch.Tensor | None,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        layer: AttentionLayer,
    ) -> torch.Tensor:
        """C8 ChunkedPrefill: decode via FIA V1 BNSD paged INT8 (zero gather),
        prefill via FIA V1 TND with float KV (new) or gather+dequant (continuing).
        """
        num_decode_tokens = attn_metadata.num_decode_tokens
        num_decodes = attn_metadata.num_decodes
        actual_seq_qlen = attn_metadata.actual_seq_lengths_q
        num_tokens = int(actual_seq_qlen[-1])  # type: ignore[index]

        block_size = self._get_kv_cache_block_size(self.key_cache)
        if num_decode_tokens > 0:
            assert block_size % 32 == 0, (
                f"C8 INT8 KV cache requires block_size to be a multiple of 32, got {block_size}"
            )
            kv_k = self._nz_5d_view(self.key_cache, block_size)
            kv_v = self._nz_5d_view(self.value_cache, block_size)

            attn_out, _ = torch_npu.npu_fused_infer_attention_score(
                query[:num_decode_tokens].unsqueeze(2),
                kv_k,
                kv_v,
                key_antiquant_scale=layer._c8_k_aq_scale_nz_bnsd,
                value_antiquant_scale=layer._c8_v_aq_scale_nz_bnsd,
                block_table=attn_metadata.block_tables[:num_decodes],
                actual_seq_lengths_kv=attn_metadata.seq_lens_list[:num_decodes],
                num_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                input_layout="BNSD",
                scale=self.scale,
                block_size=block_size,
                antiquant_mode=0,
                key_antiquant_mode=0,
                value_antiquant_mode=0,
                inner_precise=1,
                sparse_mode=0,
            )
            output[:num_decode_tokens] = attn_out.squeeze(2)

        if attn_metadata.num_prefills > 0:
            prefill_q = query[num_decode_tokens:num_tokens]

            prefill_seq_qlen = [
                actual_seq_qlen[i] - num_decode_tokens for i in range(num_decodes, len(actual_seq_qlen))
            ]

            all_new_prefill = True
            for i in range(num_decodes, len(attn_metadata.seq_lens_list)):
                q_start = actual_seq_qlen[i - 1] if i > 0 else 0
                qlen_i = actual_seq_qlen[i] - q_start
                if attn_metadata.seq_lens_list[i] > qlen_i:
                    all_new_prefill = False
                    break

            if all_new_prefill and float_key is not None and float_value is not None:
                prefill_k = float_key[num_decode_tokens:num_tokens]
                prefill_v = float_value[num_decode_tokens:num_tokens]
                prefill_seq_kvlen = prefill_seq_qlen
            else:
                prefill_bt = attn_metadata.block_tables[num_decodes:]
                prefill_sl = attn_metadata.seq_lens_list[num_decodes:]
                prefill_k, prefill_v = self._dequant_paged_kv_to_dense(
                    self.key_cache, self.value_cache, prefill_bt, prefill_sl, query.dtype, layer
                )
                prefill_seq_kvlen = torch.tensor(prefill_sl, dtype=torch.int32).cumsum(dim=0)

            attn_out, _ = torch_npu.npu_fused_infer_attention_score(
                query=prefill_q,
                key=prefill_k.contiguous(),
                value=prefill_v.contiguous(),
                atten_mask=attn_metadata.attn_mask,
                block_table=None,
                input_layout="TND",
                block_size=block_size,
                actual_seq_lengths=prefill_seq_qlen,
                actual_seq_lengths_kv=prefill_seq_kvlen,
                num_key_value_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                scale=self.scale,
                sparse_mode=3,
            )
            n_prefill = num_tokens - num_decode_tokens
            attn_out = attn_out.view(n_prefill, self.num_heads, self.head_size)
            output[num_decode_tokens:num_tokens] = attn_out[:n_prefill]

        return output

    def _forward_c8_fused_infer_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        layer: AttentionLayer,
    ):
        """C8 FIA V1 TND for prefill states (PrefillNoCache uses float KV directly,
        PrefillCacheHit gathers + dequants paged INT8 KV).
        """
        prefill_no_cache = attn_metadata.attn_state == AscendAttentionState.PrefillNoCache
        reads_shared_kv = prefill_no_cache and key is None
        key, value, block_size, block_table, actual_seq_lengths_kv = self._get_fia_params(key, value, attn_metadata)

        actual_seq_qlen = attn_metadata.actual_seq_lengths_q
        num_tokens = int(actual_seq_qlen[-1])  # type: ignore[index]
        query = query[:num_tokens]

        if prefill_no_cache and self.attn_type != AttentionType.ENCODER_DECODER and not reads_shared_kv:
            key = key[:num_tokens]
            value = value[:num_tokens]

        if key.dtype == torch.int8:
            if block_table is not None:
                seq_lens = (
                    actual_seq_lengths_kv if isinstance(actual_seq_lengths_kv, list) else actual_seq_lengths_kv.tolist()
                )
                key, value = self._dequant_paged_kv_to_dense(key, value, block_table, seq_lens, query.dtype, layer)
                block_table = None
                actual_seq_lengths_kv = torch.tensor(seq_lens, dtype=torch.int32).cumsum(dim=0)
            else:
                key = (key.to(query.dtype) - layer._c8_k_offset) * layer._c8_k_scale
                value = (value.to(query.dtype) - layer._c8_v_offset) * layer._c8_v_scale

        if block_table is None:
            key = key.contiguous()
            value = value.contiguous()

        attn_output, _ = torch_npu.npu_fused_infer_attention_score(
            query=query,
            key=key,
            value=value,
            atten_mask=attn_metadata.attn_mask,
            block_table=block_table,
            input_layout="TND",
            block_size=block_size,
            actual_seq_lengths=actual_seq_qlen,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            num_key_value_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            scale=self.scale,
            sparse_mode=3,
        )
        attn_output = attn_output.view(num_tokens, self.num_heads, self.head_size)
        output[:num_tokens] = attn_output
        return output

    def _reshape_and_cache(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ):
        if len(kv_cache) > 1:
            if self.key_cache is None:
                self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
            if self.kv_sharing_target_layer_name is not None:
                # C8/NZ cache writes follow the same KV-sharing rule.
                if self.is_kv_producer:
                    attn_metadata.reshape_cache_event.record()
                return query, key, value, output
            slots = attn_metadata.slot_mapping

            encoder_decoder = self.attn_type == AttentionType.ENCODER_DECODER

            # NZ write path: 5D view + npu_scatter_pa_kv_cache
            block_size = self._get_kv_cache_block_size(self.key_cache)
            k_cache_layer = self._nz_5d_view(self.key_cache, block_size)
            v_cache_layer = self._nz_5d_view(self.value_cache, block_size)

            torch_npu.npu_scatter_pa_kv_cache(
                key=key[: attn_metadata.num_actual_tokens] if not encoder_decoder else key,
                value=value[: attn_metadata.num_actual_tokens] if not encoder_decoder else value,
                key_cache=k_cache_layer,
                value_cache=v_cache_layer,
                slot_mapping=slots[: attn_metadata.num_actual_tokens] if not encoder_decoder else slots,
            )

            notify_kv_cache_written()
        return query, key, value, output
