from copy import copy
from dataclasses import dataclass, field
from math import lcm
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, TypeVar

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dcp_group
from vllm.distributed.parallel_state import get_pcp_group
from vllm.logger import logger
from vllm.model_executor.layers.attention.mla_attention import (
    MLAAttention,
    MLACommonMetadataBuilder,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.offloader.base import NoopOffloader, get_offloader
from vllm.model_executor.utils import replace_parameter
from vllm.utils.math_utils import cdiv, round_down
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import (
    AttentionBackend,  # type: ignore
    AttentionCGSupport,
    MLAAttentionImpl,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID  # type: ignore
from vllm.v1.attention.ops.pcp import _gather_prefill_cache_inputs  # type: ignore[import-not-found]
from vllm.v1.kv_cache_interface import AttentionSpec

import vllm_ascend.envs as envs_ascend
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.common_cp import (
    get_pcp_num_replicated_tokens,
    is_pcp_decode_sharding_enabled,
)
from vllm_ascend.attention.flashmla import (
    FLASHMLA_BLOCK_SIZE,
    FLASHMLA_MASK_SIZE,
    FLASHMLA_QK_DIM,
    FLASHMLA_SUPPORTED_BLOCK_SIZES,
    FLASHMLA_V_DIM,
    PA_NZ_TILE_COUNT,
    PA_NZ_TILE_WIDTH,
    FlashMLADecode,
    FlashMLAMetadataBuilder,
    get_flashmla_ops,
    split_flashmla_requests,
)
from vllm_ascend.attention.utils import (
    ATTENTION_UPDATE_MAX_INPUTS,
    MLA_FLASH_SUPPORTED_Q_HEADS,
    MLAPO_MAX_SUPPORTED_TOKENS,
    AscendCommonAttentionMetadata,
    PreprocessType,
    ascend_chunked_prefill_workspace_size,
    enable_dcp,
    enabling_mlapo,
    maybe_save_kv_layer_to_connector,
    merge_prefill_chunks,
    notify_kv_cache_written,
    split_decodes_and_prefills,
    supports_strided_mla_cache,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.compilation.acl_graph import (
    get_draft_graph_params,
    get_draft_graph_prefill_params,
    get_graph_params,
    update_draft_graph_params_workspaces,
    update_graph_params_workspaces,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, supports_component_major_mla_pd
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.device.paged_mla_cache_read import load_mla_cache_rows_by_slots
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start
from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla
from vllm_ascend.ops.triton.dcp.dcp_a2a import exchange_and_combine_dcp_output, pack_dcp_output_lse
from vllm_ascend.ops.triton.flash_attention_output import flash_attention_gate, register_flash_attention_gate_warmup
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num
from vllm_ascend.quantization.methods import (
    AscendW8A8DynamicLinearMethod,
    AscendW8A8LinearMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
    is_mx_quant_type,
)
from vllm_ascend.quantization.utils import enable_fa_quant
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    enable_sfa,
    is_pd_decode_recompute_scheduler_enabled,
    maybe_trans_nz,
    mla_gate_stream,
    npu_stream_switch,
    vllm_version_is,
    weak_ref_tensors,
)
from vllm_ascend.worker.npu_input_batch import NPUInputBatch

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_ascend.attention.kimi_c8_static import C8PrefillHistory


BUILD_METADATA_STEP_PREFILL = 0
BUILD_METADATA_STEP_DECODE = 1
MLA_KERNEL_BLOCK_SIZE = 128

# Exclusive batch * K limit of the fused op with perm_x1=(1, 0, 2).
TRANSPOSE_BMM_MAX_SUPPORTED_DIM = 65536

PROLOG_V3_SUPPORTED_INPUT_SIZES = (1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192)
MLAPO_CACHE_BLOCK_ALIGNMENT = 16
MLAPO_MAX_CACHE_BLOCK_SIZE = 1024

# The MLA output gate is a MIX_AIC GEMM: its quant/epilogue phase occupies
# vector cores. Use a fixed quota from launch through completion; an in-flight
# GEMM cannot be throttled when AllToAll finishes. MXFP input quantization
# needs more vector cores than the floating-point BF16 gate.
MLA_GATE_CORE_LIMIT_BF16 = (32, 1)
MLA_GATE_CORE_LIMIT_MXFP = (16, 8)


class AscendMLABackend(AttentionBackend):
    accept_output_buffer: bool = True

    @staticmethod
    def get_name() -> str:
        return "ASCEND_MLA"

    @staticmethod
    def get_builder_cls():
        dcp_enabled = enable_dcp()
        if dcp_enabled:
            from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPMetadataBuilder

            return AscendMlaDCPMetadataBuilder
        return AscendMLAMetadataBuilder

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
    def get_impl_cls() -> type["MLAAttentionImpl"]:
        dcp_enabled = enable_dcp()
        if dcp_enabled:
            from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl

            return AscendMlaDCPImpl
        return AscendMLAImpl

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [MLA_KERNEL_BLOCK_SIZE]


class AscendMLAAttention(MLAAttention):
    """Ascend ``MLAAttention`` layer.

    Upstream gates PCP+DCP on the layer ``supports_pcp_dcp`` ClassVar (default
    False) inside ``__init__``, so the Ascend opt-in must live on the class
    (mirroring upstream ``DeepseekV32Attention``) rather than being assigned
    onto the shared upstream ``MLAAttention``. PCP+DCP is implemented by the
    Ascend attention impls (AscendMlaDCPImpl / AscendSFAPCPDCPImpl) selected
    by the Ascend backends.
    """

    supports_pcp_dcp: ClassVar[bool] = True

    def get_attn_backend(self) -> type[AttentionBackend]:
        # BF16 PA_NZ retains a 128-token physical reader even when scheduler
        # pages are larger. Only native FlashMLA advertises full reader pages.
        if (
            getattr(self.impl, "use_flashmla", False)
            and not getattr(self.impl, "use_flashmla_pa_nz", False)
            and not getattr(self.impl, "is_draft_cache", False)
        ):
            return AscendFlashMLABackend
        return super().get_attn_backend()


class AscendFlashMLABackend(AscendMLABackend):
    """Expose native FlashMLA pages to allocation, block tables and writers.

    FIA and sparse backends retain their existing 128-token page contract.
    A mixed KV group must support this layer's full page instead of silently
    splitting it into pages that disagree with the DCP metadata interleave.
    """

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: AttentionSpec | None = None) -> list[int]:
        if kv_cache_spec is not None:
            if kv_cache_spec.block_size not in FLASHMLA_SUPPORTED_BLOCK_SIZES:
                raise ValueError(f"Unsupported FlashMLA cache block size: {kv_cache_spec.block_size}")
            return [kv_cache_spec.block_size]
        return list(FLASHMLA_SUPPORTED_BLOCK_SIZES)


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
    starts_cpu: torch.Tensor | None = None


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
    c8_history_plans: dict[tuple, "C8PrefillHistory"] = field(default_factory=dict)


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
    external_flashmla: FlashMLADecode | None = None
    # Preserve V2's persistent device inputs for C8 capture/replay. The
    # existing seq_lens fields intentionally remain host metadata for FIA.
    c8_global_seq_lens: torch.Tensor | None = None
    c8_input_positions: torch.Tensor | None = None
    c8_step_cache: dict = field(default_factory=dict)
    c8_static_fp8: bool = False
    c8_query_start_loc_cpu: torch.Tensor | None = None
    external_flashmla_by_layout: dict[str, FlashMLADecode] | None = None

    def get_external_flashmla(self, layout: str | None = None) -> FlashMLADecode | None:
        if self.external_flashmla_by_layout is not None:
            return self.external_flashmla_by_layout.get(layout or "")
        return self.external_flashmla

    def __post_init__(self):
        pass
        # supported_head_sizes = AscendMLABackend.get_supported_head_sizes()
        # if self.head_dim is not None and self.head_dim \
        #         not in supported_head_sizes:
        #     raise ValueError(
        #         f"Only {supported_head_sizes} are supported for head_dim,",
        #         f"received {self.head_dim}.")


M = TypeVar("M", bound=AscendMLAMetadata)


class AscendMLAMetadataBuilder(MLACommonMetadataBuilder[AscendMLAMetadata]):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    decode_metadata_cls: type[AscendMLADecodeMetadata] = AscendMLADecodeMetadata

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
        self.kimi_c8_static_fp8 = getattr(kv_cache_spec, "static_fp8_pa_nz", False) is True
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.pcp_enabled = self.pcp_size > 1
        self.use_pcp = self.pcp_enabled
        self.is_pcp_decode_sharded = is_pcp_decode_sharding_enabled(vllm_config)
        self.dcp_enabled = enable_dcp()
        self.use_dcp = self.dcp_enabled

        scheduler_config = vllm_config.scheduler_config

        self.block_size = vllm_config.cache_config.block_size
        self.max_blocks = (vllm_config.model_config.max_model_len + self.block_size - 1) // self.block_size
        self.chunk_alignment = self.determine_chunk_alignment(vllm_config)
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
        # MLA layers are grouped by RoPE mode before metadata builders are created.
        self.use_mla_rope = static_forward_context[layer_names[0]].impl.use_mla_rope if layer_names else True
        self.cos_cache = None
        self.sin_cache = None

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
        self.flashmla_state = None
        flashmla_choices = (
            {False}
            if self.kimi_c8_static_fp8
            else {static_forward_context[name].impl.use_flashmla for name in layer_names}
        )
        if len(flashmla_choices) > 1:
            raise ValueError("MLA layers in one attention group must use the same decode backend")
        if layer_names:
            logger.info(
                "MLA decode backend for group starting at %s: %s",
                layer_names[0],
                "QuantFlashMLA" if self.kimi_c8_static_fp8 else "FlashMLA" if True in flashmla_choices else "FIA",
            )
        self.flashmla_states: dict[str, FlashMLAMetadataBuilder] = {}
        for name in layer_names:
            impl = static_forward_context[name].impl
            if self.kimi_c8_static_fp8 or not getattr(impl, "use_flashmla", False):
                continue
            layout = getattr(impl, "flash_mla_layout", "pa_bbnd")
            state = self.flashmla_states.get(layout)
            if state is None:
                custom_params = getattr(vllm_config.model_config, "custom_params", {}) or {}
                enable_metadata_stream = bool(
                    get_ascend_config().enable_multi_streams or custom_params.get("enable_multi_streams", False)
                )
                state = FlashMLAMetadataBuilder(
                    impl,
                    device,
                    scheduler_config.max_num_seqs,
                    self.attn_mask_builder.get_splitfuse_attn_mask(),
                    # FlashMLA owns a private stream. Do not reuse the
                    # router/shared-expert streams used by Kimi MoE overlap.
                    enable_async=enable_metadata_stream,
                    cache_block_size=MLA_KERNEL_BLOCK_SIZE
                    if getattr(impl, "is_draft_cache", False)
                    else kv_cache_spec.block_size,
                )
                self.flashmla_states[layout] = state
                if self.flashmla_state is None:
                    self.flashmla_state = state
            impl.flash_mla_state = state
            impl.flash_mla_metadata_builder = state

    def _build_external_flashmla(self, common_prefix_len, common, *, retain_for_graph: bool = False):
        """Keep FIA prefill metadata, but build decode inputs from device state."""
        assert self.flashmla_states
        self.num_decodes, self.num_prefills, self.num_decode_tokens, self.num_prefill_tokens = split_flashmla_requests(
            common
        )
        if retain_for_graph and self.num_prefills:
            raise ValueError("FlashMLA full graph capture requires a decode-only batch")
        self.set_num_actual_tokens(common)
        self.block_table = common.block_table_tensor[: common.num_reqs]
        self.slot_mapping = common.slot_mapping[: self.num_actual_tokens]
        prefill = None
        if self.num_prefills:
            # FIA's existing history gather needs exact host prefill lengths.
            # Do not discard these mirrors as the reference's all-Flash path does.
            self.query_lens = (common.query_start_loc_cpu[1:] - common.query_start_loc_cpu[:-1])[: common.num_reqs]
            self.seq_lens = common._seq_lens_cpu if common._seq_lens_cpu is not None else common.seq_lens_cpu
            if self.seq_lens is None:
                raise RuntimeError("FIA prefill requires the runner's CPU sequence lengths")
            self.seq_lens = self.seq_lens[: common.num_reqs]
            prefill = self.build_prefill_metadata(common_prefix_len, common)

        flash_by_layout: dict[str, FlashMLADecode] = {}
        decode = None
        decode_tokens = self.num_decode_tokens
        if self.num_decodes:
            for layout, layout_state in self.flashmla_states.items():
                layout_flash = layout_state.build(
                    common,
                    self.num_decodes,
                    decode_tokens,
                    self.num_prefills > 0,
                    retain_for_graph=retain_for_graph,
                )
                flash_by_layout[layout] = layout_flash
                if decode is None:
                    decode_tokens = layout_flash.query.shape[0]
                    decode = self.decode_metadata_cls(
                        input_positions=layout_flash.positions,
                        block_table=layout_flash.block_table,
                        seq_lens=layout_flash.cache_lens,
                        max_seq_lens=common.max_seq_len,
                        seq_lens_list=[],
                        actual_seq_lengths_q=None,
                        cos=layout_flash.cos,
                        sin=layout_flash.sin,
                    )
                    if not self.num_prefills:
                        self.slot_mapping = layout_flash.slots
        flash = flash_by_layout.get("pa_nz") or next(iter(flash_by_layout.values()), None)
        return self.metadata_cls(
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
            external_flashmla_by_layout=flash_by_layout,
        )

    @staticmethod
    def determine_chunk_alignment(vllm_config: VllmConfig) -> int:
        # GatherPa starts reads at kernel-block boundaries even when the
        # scheduler's configured block size differs from the kernel block size.
        return lcm(vllm_config.cache_config.block_size, MLA_KERNEL_BLOCK_SIZE)

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
        chunk_alignment = AscendMLAMetadataBuilder.determine_chunk_alignment(vllm_config)
        return max(
            ascend_chunked_prefill_workspace_size(vllm_config),
            vllm_config.scheduler_config.max_num_seqs * chunk_alignment,
        )

    @classmethod
    def get_cudagraph_support(
        cls: type["AscendMLAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        # Explicit override in case the underlying builder specialized this getter.
        # @override omitted only because of mypy limitation due to type variable.
        return AttentionCGSupport.UNIFORM_BATCH

    def reorder_batch(self, input_batch: "NPUInputBatch", scheduler_output: "SchedulerOutput") -> bool:
        # We now want to reorder the batch so that the "decode" requests are at
        # the front and the "prefill" requests are at the using the least amount
        # swaps possible. (NOTE for now we loosely use "decode" to mean requests
        # where attention is likely memory-bound and "prefill" to mean requests
        # where attention is likely compute-bound, TODO(lucas): figure out a
        # better naming here)
        decodes = []
        prefills = []

        for i, req_id in enumerate(input_batch.req_ids):
            num_tokens = scheduler_output.num_scheduled_tokens[req_id]
            if num_tokens <= self.decode_threshold:
                decodes.append(i)
            else:
                prefills.append(i)

        # We hope that this is fairly minimal since decodes
        # should be around for a number of iterations so hopefully they are
        # relatively stationary (and new request are generally appended to the
        # persistent batch so already should be at the back)
        # To achieve this we loop over the decodes in descending order and
        # the prefills in ascending order. We swap decodes from the  "back"
        # i.e. past where the last decode should be in the reodorered with
        # prefills from the front of the batch.
        # `decodes` and `prefills` are already in ascending order just based on
        # the above loop
        num_decodes = len(decodes)
        num_prefills = len(prefills)
        first_prefill = 0
        modified_batch = False

        for i in range(1, min(num_decodes, num_prefills) + 1):
            # If the decode is at the "back" of the batch, i, we can swap it
            # with the prefill closest to the front of the batch
            if decodes[num_decodes - i] >= num_decodes:
                input_batch.swap_states(prefills[first_prefill], decodes[num_decodes - i])
                first_prefill += 1
                modified_batch = True
            else:
                break

        # Save for next `build` call
        # TODO(lucas): this is a bit of a hack, we should probably have a
        # better way of doing this
        return modified_batch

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
        *,
        pcp_context=None,
        pcp_cache_group_idx: int | None = None,
    ) -> AscendMLAMetadata:
        self._pcp_context = pcp_context
        self._pcp_cache_group_idx = pcp_cache_group_idx
        if self.flashmla_state is not None:
            return self._build_external_flashmla(common_prefix_len, common_attn_metadata)
        expanded_slot_mapping = common_attn_metadata.slot_mapping if self.pcp_enabled else None
        num_reqs = common_attn_metadata.num_reqs
        query_start_loc = common_attn_metadata.query_start_loc
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu

        self.num_decodes, self.num_prefills, self.num_decode_tokens, self.num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.decode_threshold,
                treat_short_extends_as_decodes=(
                    not (self.pcp_enabled or self.dcp_enabled)
                    # Only DCP needs the PD last-token recompute override.
                    # Use the builder's config outside the current-config context.
                    or (self.dcp_enabled and is_pd_decode_recompute_scheduler_enabled(self.vllm_config))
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
        if self.num_prefills > 0:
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
            decode=decode_metadata,
            query_start_loc=query_start_loc,
            block_tables=self.block_table,
            seq_lens=self.seq_lens,
            seq_lens_cpu=self.seq_lens,
            c8_global_seq_lens=(
                None
                if not self.kimi_c8_static_fp8 or common_attn_metadata.seq_lens is None
                else common_attn_metadata.seq_lens[: self.num_decodes]
            ),
            c8_input_positions=(
                common_attn_metadata.positions[: common_attn_metadata.num_input_tokens]
                if self.kimi_c8_static_fp8
                else None
            ),
            c8_static_fp8=getattr(self, "kimi_c8_static_fp8", False),
            c8_query_start_loc_cpu=query_start_loc_cpu if self.kimi_c8_static_fp8 else None,
        )
        if self.pcp_enabled:
            assert expanded_slot_mapping is not None
            self._finalize_pcp_metadata(metadata, expanded_slot_mapping)
            if self.is_pcp_decode_sharded:
                # Decode rows lead the local positions, so a decode-only batch
                # can refresh the graph-stable RoPE buffer that decode uses.
                metadata.pcp_cos, metadata.pcp_sin = get_cos_and_sin_mla(
                    common_attn_metadata.positions.long(), use_cache=self.num_prefills == 0
                )
        return metadata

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

        metadata.slot_mapping = expanded_slot_mapping
        if metadata.num_prefills > 0:
            prefill_metadata = metadata.prefill
            assert prefill_metadata is not None
            prefill_metadata.pcp_local_num_input_tokens = local_num_input_tokens
            # PCP partitions prefill tokens into rank-local chunks, including
            # continued prefills whose uncached suffix contains only one token.
            # Keep decode-only batches on their graph path, but route every batch
            # containing prefill work through the chunked-prefill implementation.
            metadata.attn_state = AscendAttentionState.ChunkedPrefill

    def build_chunked_metadata(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        *,
        chunk_plan_lens_cpu: torch.Tensor | None = None,
        chunk_workspace_size: int | None = None,
    ):
        if not self.chunked_prefill_enabled:
            return None
        num_reqs = common_attn_metadata.num_reqs

        num_computed_tokens_cpu = self.seq_lens - self.query_lens
        reqs_start = self.num_decodes  # prefill_start

        self.context_lens_cpu = num_computed_tokens_cpu[reqs_start:num_reqs]
        # PCP-local fragments already carry their own computed lengths. A shared
        # plan changes only the workspace budget and the number of iterations.
        chunk_plan_lens = self.context_lens_cpu if chunk_plan_lens_cpu is None else chunk_plan_lens_cpu
        max_context_len_cpu = chunk_plan_lens.max().item()
        if not max_context_len_cpu > 0:
            return None
        num_prefills_with_context_cpu = (chunk_plan_lens > 0).sum().item()
        workspace_size = self.chunked_prefill_workspace_size if chunk_workspace_size is None else chunk_workspace_size
        self.max_context_chunk = workspace_size // num_prefills_with_context_cpu
        self.max_context_chunk = round_down(self.max_context_chunk, self.chunk_alignment)

        if self.max_context_chunk <= 0:
            raise ValueError(
                "MLA chunked prefill workspace is too small for one aligned chunk per request: "
                f"workspace_size={workspace_size}, "
                f"num_prefills_with_context={num_prefills_with_context_cpu}, "
                f"chunk_alignment={self.chunk_alignment}, "
                f"minimum_workspace_size={num_prefills_with_context_cpu * self.chunk_alignment}."
            )
        self.num_chunks = cdiv(max_context_len_cpu, self.max_context_chunk)
        chunk_starts = (
            torch.arange(self.num_chunks, dtype=torch.int32).unsqueeze(1).expand(-1, self.num_prefills)
            * self.max_context_chunk
        )
        chunk_ends = torch.min(self.context_lens_cpu.unsqueeze(0), chunk_starts + self.max_context_chunk)
        self.chunk_seq_lens = (chunk_ends - chunk_starts).clamp(min=0)
        self.cu_seq_lens_cpu = torch.zeros(self.num_chunks, self.num_prefills + 1, dtype=torch.int32, pin_memory=True)
        torch.cumsum(self.chunk_seq_lens, dim=1, out=self.cu_seq_lens_cpu[:, 1:], dtype=torch.int32)
        chunk_actual_seq_lengths_kv_list = self.cu_seq_lens_cpu[:, 1:].tolist()
        return ChunkedContextMetadata(
            cu_seq_lens=self.cu_seq_lens_cpu.to(self.device, non_blocking=True),
            starts=chunk_starts.pin_memory().to(self.device, non_blocking=True),
            starts_cpu=chunk_starts,
            seq_tot=[lengths[-1] for lengths in chunk_actual_seq_lengths_kv_list],
            max_seq_lens=self.chunk_seq_lens.max(dim=1).values.tolist(),
            chunk_seq_lens=self.chunk_seq_lens,
            chunk_seq_lens_npu=self.chunk_seq_lens.pin_memory().to(self.device, non_blocking=True),
            workspace=self.chunked_prefill_workspace,
            chunk_actual_seq_lengths_kv_list=chunk_actual_seq_lengths_kv_list,
        )

    def get_block_table_size(self, common_attn_metadata: AscendCommonAttentionMetadata, build_metadata_step: int):
        if build_metadata_step == BUILD_METADATA_STEP_PREFILL:
            # If graph_pad_size > -1, mean is running in fullgraph mode.
            # NOTE: Maybe this block_table change can be removed when graph_pad_size > 1.
            if (
                self.graph_pad_size > common_attn_metadata.num_reqs
                and self.speculative_config.disable_padded_drafter_batch
            ):
                return self.graph_pad_size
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
        max_query_len = self.query_lens[reqs_start:].max().item()
        max_seq_lens = self.seq_lens[reqs_start:].max().item()
        prefill_query_start_loc = query_start_loc[reqs_start:] - query_start_loc[reqs_start]

        prefill_input_positions = input_positions[tokens_start:]
        if self.use_mla_rope:
            cos, sin = get_cos_and_sin_mla(prefill_input_positions)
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
        if self.graph_pad_size > self.num_decodes and self.speculative_config.disable_padded_drafter_batch:
            self.block_table = self.block_table[: self.graph_pad_size, ...]
        seq_lens_list = self.seq_lens.tolist()

        if self.graph_pad_size > num_reqs:
            if self.speculative_config.disable_padded_drafter_batch:
                num_reqs_pad_size = self.graph_pad_size - num_reqs
                actual_seq_lengths_q = self.pad_actual_seq_len_q_mtp_disable_pad(
                    num_reqs_pad_size, num_reqs, actual_seq_lengths_q
                )
                seq_lens_list = seq_lens_list + [0] * (self.graph_pad_size - self.num_decodes)
                num_block_pad_size = self.graph_pad_size - self.block_table.shape[0]
                if num_block_pad_size > 0:
                    block_table_padding = torch.zeros(
                        (num_block_pad_size,) + self.block_table.shape[1:],
                        dtype=self.block_table.dtype,
                        device=self.block_table.device,
                    )
                    self.block_table = torch.cat([self.block_table, block_table_padding], dim=0)
            else:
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
            cos, sin = get_cos_and_sin_mla(input_positions, use_cache=True)
            cos = cos[: self.num_decode_tokens, ...]
            sin = sin[: self.num_decode_tokens, ...]
        else:
            cos = sin = None
        decode_metadata = self.decode_metadata_cls(
            input_positions=input_positions,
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
        if (self.dcp_enabled or self.flashmla_state is not None) and capture_metadata.is_prefilling is None:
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


def _get_c8_prefill_chunk_lengths_and_starts(chunked_context: "ChunkedContextMetadata", index: int):
    """Return matching length/start vectors for the C8 history reader.

    DCP stores global planning lengths separately from the rank-local padded
    rows gathered into the local cache. The reader must consume the latter.
    """
    local_lengths = getattr(chunked_context, "padded_local_chunk_seq_lens", None)
    if local_lengths is not None:
        lengths = torch.as_tensor(local_lengths[index], dtype=torch.int64)
    else:
        lengths = torch.as_tensor(chunked_context.chunk_seq_lens[index], dtype=torch.int64)
    starts_cpu = getattr(chunked_context, "starts_cpu", None)
    starts = starts_cpu[index] if starts_cpu is not None else chunked_context.starts[index]
    return lengths, starts


class DecodeMLAPreprocessResult(NamedTuple):
    ql_nope: torch.Tensor | None = None
    q_pe: torch.Tensor | None = None
    k_nope: torch.Tensor | None = None
    k_pe: torch.Tensor | None = None
    decode_q_wo_k_up: torch.Tensor | None = None
    dequant_scale_q_nope: torch.Tensor | None = None
    current_k_nope: torch.Tensor | None = None
    current_k_pe: torch.Tensor | None = None


class PrefillMLAPreprocessResult(NamedTuple):
    q_nope: torch.Tensor | None = None
    q_pe: torch.Tensor | None = None
    k_nope: torch.Tensor | None = None
    k_pe: torch.Tensor | None = None
    value: torch.Tensor | None = None


class AscendMLAImpl(MLAAttentionImpl):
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
    mlapo_W_UK_T: torch.Tensor
    weight_dq: torch.Tensor
    weight_dkv_kr: torch.Tensor
    weight_uq_qr: torch.Tensor
    dequant_scale_w_dq: torch.Tensor
    dequant_scale_w_dkv_kr: torch.Tensor
    dequant_scale_w_uq_qr: torch.Tensor
    _dcp_current_kv_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None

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
        self.kv_b_proj = kwargs["kv_b_proj"]
        self.o_proj = kwargs["o_proj"]
        self.g_proj = kwargs.get("g_proj")
        # vLLM main fuses Kimi-K3's output gate into the QKV-A projection as a
        # trailing shard, making its per-rank layout ``[q_a | kv_a | gate]`` and
        # dropping the standalone ``g_proj``. Release v0.32.0 keeps the separate
        # ``g_proj`` and a two-shard projection.
        if vllm_version_is("0.30.0") or vllm_version_is("0.32.0"):
            self.qkv_a_gate_fused = False
            self.use_output_gate = self.g_proj is not None
        else:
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
        self._gate_stream: torch.npu.Stream | None = None
        self._gate_in_event: torch.npu.Event | None = None
        self._gate_done_event: torch.npu.Event | None = None
        self._gate_pending = False
        # DCP defers the fork to the attention output boundary: the frozen
        # hidden input waits here until ``_late_fork_gate`` launches it, and
        # the launched tensor lands in ``_gate`` for the final multiply.
        self._gate_hidden: torch.Tensor | None = None
        self._gate: torch.Tensor | None = None
        # Resolved on the first fork: quantized layers only grow ``weight_scale``
        # during ``process_weights_after_loading``, after this constructor.
        self._gate_core_limit: tuple[int, int] | None = None
        self.use_mla_rope = kwargs.get("use_mla_rope", True)
        self.vllm_config = get_current_vllm_config()
        self.pcp_enabled = self.vllm_config.parallel_config.prefill_context_parallel_size > 1
        # DCP group size and this rank's 0-based index. FlashMLA metadata takes
        # them directly instead of deriving the local boundary in Python.
        self.dcp_size = self.vllm_config.parallel_config.decode_context_parallel_size
        self.dcp_rank = get_dcp_group().rank_in_group if self.dcp_size > 1 else 0
        self.dcp_enabled = self.dcp_size > 1
        self.use_pcp = self.pcp_enabled
        self.use_dcp = self.dcp_enabled
        self.is_pcp_decode_sharded = is_pcp_decode_sharding_enabled(self.vllm_config)
        self.kv_a_proj_with_mqa = kwargs.get("kv_a_proj_with_mqa")
        self.kv_a_layernorm = kwargs.get("kv_a_layernorm")
        self.q_a_layernorm = kwargs.get("q_a_layernorm")
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        ascend_config = get_ascend_config()
        self.enable_kv_nz = ascend_config.enable_kv_nz

        self.ring_mla_mask_size = 512

        self.speculative_config = self.vllm_config.speculative_config
        self.is_draft_model = self.vllm_config.model_config.runner_type == "draft"
        # Replicated MLA layers use ordinary, non-interleaved KV.
        if not self.use_pcp and not self.use_dcp:
            self.supports_mtp_with_cp_non_trivial_interleave_size = True
        self.enable_mlapo = not self.is_draft_model and enabling_mlapo(self.vllm_config)

        self._kimi_c8_enabled = getattr(ascend_config, "mla_cache_mode", "C16") == "C8"
        self.layer_name = kwargs.get("layer_name")
        draft_prefixes = getattr(self.vllm_config, "_kimi_c8_draft_layer_prefixes", ())
        is_draft_cache = any(
            self.layer_name == prefix or (self.layer_name or "").startswith(prefix + ".") for prefix in draft_prefixes
        )
        is_draft_cache = self._kimi_c8_enabled and is_draft_cache
        self.is_draft_cache = is_draft_cache
        self.kimi_c8_mode = self._kimi_c8_enabled and not is_draft_cache
        self.kimi_c8_static_fp8 = self.kimi_c8_mode
        if self.kimi_c8_mode:
            # Recipe C8 uses W8A8_MXFP8 projection weights plus a separate
            # runtime MLA KV descale. It does not require the legacy FAKQuant
            # fa_q/fa_k/fa_v checkpoint scheme.
            self.fa_quant_layer = False
        else:
            self.fa_quant_layer = enable_fa_quant(self.vllm_config, self.layer_name)
        self.dtype = kv_cache_dtype_str_to_dtype(
            self.vllm_config.cache_config.cache_dtype, self.vllm_config.model_config
        )
        # may be a quantization rollback layer.
        if not self.fa_quant_layer:
            self.dtype = self.vllm_config.model_config.dtype
        self._validate_kimi_c8_layer()
        # For models whose num_heads is not a power of 2 (e.g., GLM-4.7-Flash
        # with 20 heads), ascend attention ops require padding heads to the
        # next power of 2.
        self.num_heads_padded = 1 << (self.num_heads - 1).bit_length()
        self.head_padding = self.num_heads_padded - self.num_heads
        self.mlapo_num_heads = self.num_heads
        self.mlapo_weight_quant_mode = 3
        self._mlapo_uses_native_weights = False
        self.flash_mla_pa_nz_requested = bool(envs_ascend.VLLM_ASCEND_ENABLE_PA_NZ)
        self.flash_mla_feature_mode = self.pcp_enabled
        self.flash_mla_layout = (
            "pa_nz"
            if self.flash_mla_pa_nz_requested
            and self.vllm_config.model_config.hf_config.model_type != "kimi_k31"
            and not self.is_draft_model
            and not self._kimi_c8_enabled
            and not self.flash_mla_feature_mode
            else "pa_bbnd"
        )
        if self.flash_mla_layout == "pa_nz":
            self._validate_flash_mla_pa_nz_layer()
        self.use_flashmla: bool = self._can_use_flashmla()
        self.use_flashmla_pa_nz = self.flash_mla_layout == "pa_nz"
        self.flash_mla_metadata_builder: FlashMLAMetadataBuilder | None = None
        self._flashmla_writer_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.flash_weight_uq_qr: torch.Tensor | None = None
        self.flash_weight_uk: torch.Tensor | None = None
        self.flash_gamma_qa: torch.Tensor | None = None
        self.flash_gamma_kva: torch.Tensor | None = None

    def _validate_flash_mla_pa_nz_layer(self) -> None:
        """Fail fast when VLLM_ASCEND_ENABLE_PA_NZ cannot be honoured."""
        config = self.vllm_config
        if not getattr(config, "use_v2_model_runner", False):
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 requires Model Runner V2.")
        if not get_current_hardware_profile().supports(HardwareCapability.MLA_FLASH):
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 requires Ascend 950 (A5).")
        if self.is_draft_model:
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 is not supported for draft models.")
        if self.use_mla_rope:
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 requires a no-RoPE MLA layer.")
        if self.fa_quant_layer or self.enable_kv_nz:
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 does not support FA-quant or KV NZ caches.")
        if self.q_lora_rank is None or self.fused_qkv_a_proj is None or self.q_proj is None:
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 requires q_lora_rank, fused_qkv_a_proj and q_proj.")
        if self.q_a_layernorm is None or self.kv_a_layernorm is None:
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 requires Q/KV RMSNorm layers.")
        if self.q_a_layernorm.variance_epsilon != self.kv_a_layernorm.variance_epsilon:
            raise ValueError("DSL Prolog requires identical Q/KV RMSNorm epsilon")
        if self.kv_lora_rank != FLASHMLA_V_DIM or self.qk_rope_head_dim != FLASHMLA_QK_DIM - FLASHMLA_V_DIM:
            raise RuntimeError(
                f"VLLM_ASCEND_ENABLE_PA_NZ=1 requires kv_lora_rank={FLASHMLA_V_DIM} and "
                f"qk_rope_head_dim={FLASHMLA_QK_DIM - FLASHMLA_V_DIM}."
            )
        if self.num_kv_heads != 1:
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 requires one KV head.")
        if self.dtype != torch.bfloat16:
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 supports BF16 only.")
        if self.pcp_enabled:
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 does not support PCP yet.")
        speculative_config = getattr(config, "speculative_config", None)
        if speculative_config is not None and speculative_config.method != "dspark":
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 supports only DSpark speculative decoding.")
        if self.is_draft_model:
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 is not supported for draft models.")
        if enable_sfa(config):
            raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 does not support SFA.")
        for projection in (self.fused_qkv_a_proj, self.q_proj):
            quant_method = getattr(projection, "quant_method", None)
            inner = getattr(quant_method, "quant_method", quant_method)
            if inner is not None and not isinstance(inner, UnquantizedLinearMethod):
                raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 requires native BF16 MLA projections.")
        from vllm_ascend.ops.flash_mla_pa_nz import (  # noqa: PLC0415
            _get_bf16_mla_prolog_op,
            _get_pa_nz_flash_mla_ops,
        )

        _get_pa_nz_flash_mla_ops()
        _get_bf16_mla_prolog_op()

    def _validate_kimi_c8_layer(self):
        if not getattr(self, "kimi_c8_mode", False):
            return
        if (self.kv_lora_rank, self.qk_rope_head_dim, self.num_kv_heads) != (512, 64, 1) or self.use_mla_rope:
            raise ValueError("Kimi static C8 requires no-RoPE MLA geometry 512/64 with one KV head")
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

        if self.fused_qkv_a_proj is None or self.q_proj is None:
            raise ValueError("Kimi static C8 requires q/kv projection modules")
        for name, projection in (("fused_qkv_a_proj", self.fused_qkv_a_proj), ("q_proj", self.q_proj)):
            scheme = getattr(getattr(projection, "quant_method", None), "quant_method", None)
            if type(scheme) is not AscendW8A8MXFP8DynamicLinearMethod:
                raise ValueError(
                    "Kimi static C8 requires W8A8_MXFP8 projection weights; "
                    f"{name} has {type(scheme).__name__ if scheme is not None else None}"
                )

    def _can_use_flashmla(self) -> bool:
        if self.flash_mla_layout == "pa_nz":
            # All conditions and optional operator imports were checked in
            # _validate_flash_mla_pa_nz_layer().
            return True
        config = self.vllm_config
        # K3.1 drafts and static C8 have separate cache/operator contracts.
        if config.model_config.hf_config.model_type == "kimi_k31" or getattr(self, "kimi_c8_mode", False):
            return False
        if not getattr(config, "use_v2_model_runner", False):
            return False
        if config.speculative_config is not None and config.speculative_config.method != "dspark":
            return False
        # The unquantized FlashMLA contract: a supported Q head-group width,
        # one KV head, a 576-dim fused QK head (512 nope + 64 rope), a 512-dim
        # latent Value, unquantized BF16/FP16 KV and no external NZ conversion.
        if not get_current_hardware_profile().supports(HardwareCapability.MLA_FLASH):
            return False
        if self.num_heads not in MLA_FLASH_SUPPORTED_Q_HEADS or self.num_kv_heads != 1:
            return False
        if self.kv_lora_rank != FLASHMLA_V_DIM or self.qk_rope_head_dim != FLASHMLA_QK_DIM - FLASHMLA_V_DIM:
            return False
        if self.fa_quant_layer or self.dtype not in (torch.bfloat16, torch.float16) or self.enable_kv_nz:
            return False
        dcp_size = config.parallel_config.decode_context_parallel_size
        # Each rank attends its KV shard with all of its own Q heads, so the
        # group width is what the operator must support under DCP.
        if self.pcp_enabled or self.num_heads * dcp_size not in MLA_FLASH_SUPPORTED_Q_HEADS:
            return False
        # C8 draft keeps its 128-token reader under the shared manager table.
        # Causal DCP metadata still requires a matching native page/interleave.
        cache_block_size = (
            MLA_KERNEL_BLOCK_SIZE if getattr(self, "is_draft_cache", False) else config.cache_config.block_size
        )
        if cache_block_size not in FLASHMLA_SUPPORTED_BLOCK_SIZES:
            return False
        noncausal_draft = getattr(self, "is_draft_cache", False) and getattr(
            self, "non_causal_multi_token_decode", False
        )
        if (
            dcp_size > 1
            and config.parallel_config.cp_kv_cache_interleave_size != cache_block_size
            and not noncausal_draft
        ):
            return False
        # Only connectors implementing the shared-page contract are eligible;
        # producer and consumer must still select matching cache layouts.
        if not supports_component_major_mla_pd(config) or enable_sfa(config):
            return False
        # Without the external pair, keep the existing FIA backend.
        return get_flashmla_ops() is not None

    def start_flash_mla_metadata(self, attn_metadata: M) -> None:
        """Launch the shared FlashMLA schedule build before the layer loop."""
        flash = attn_metadata.get_external_flashmla(self.flash_mla_layout)
        if flash is None or self.flash_mla_metadata_builder is None:
            return
        capture_start = _EXTRA_CTX.capturing and not flash.metadata_capture_started
        if capture_start:
            # The warmup forward may have recorded an earlier fork/join; the
            # captured graph needs its own pair inside the capture region.
            flash.metadata_started = False
            flash.metadata_capture_started = True
        self.flash_mla_metadata_builder.start_metadata(flash)
        if capture_start and flash.metadata_async:
            flash.metadata_capture_events.append((flash.metadata_start, flash.metadata_ready))

    def wait_flash_mla_metadata(self, attn_metadata: M) -> None:
        """Order this stream after the side-stream FlashMLA schedule build."""
        flash = attn_metadata.get_external_flashmla(self.flash_mla_layout)
        if flash is None or self.flash_mla_metadata_builder is None:
            return
        self.flash_mla_metadata_builder.wait_metadata(flash)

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
            # mla_graph_keys_filter: hybrid models such as GLM-5.3-Flash put KDA
            # layers in the same metadata dict, but only MLA layers contribute a
            # captured FIA op, so zipping unfiltered keys against attn_params
            # pairs MLA params with KDA layer names.
            attn_keys = [
                k
                for k in attn_metadata[0]
                if getattr(attn_metadata[0][k], "decode", None) is not None
                and getattr(attn_metadata[0][k], "external_flashmla", None) is None
                and getattr(attn_metadata[0][k], "c8_static_fp8", False) is not True
            ]
        else:
            graph_params = get_graph_params()
            attn_metadata = forward_context.attn_metadata
            attn_keys = [
                k
                for k in attn_metadata
                if getattr(attn_metadata[k], "decode", None) is not None
                and getattr(attn_metadata[k], "external_flashmla", None) is None
                and getattr(attn_metadata[k], "c8_static_fp8", False) is not True
            ]
        # FIXME: Behold! We are using a temporary hack here to update the args
        # for each layer's attention op in the graph.
        num_layers = len(attn_keys)
        if num_layers == 0:
            return
        if _EXTRA_CTX.is_draft_model:
            attn_keys = attn_keys * (len(graph_params.attn_params[num_tokens]) // num_layers)
        attn_count = 0
        with torch.npu.stream(update_stream):
            for key, param, handle, event in zip(
                attn_keys,
                graph_params.attn_params[num_tokens],
                graph_params.handles[num_tokens],
                graph_params.events[num_tokens],
            ):
                (
                    q_nope,
                    k_nope,
                    q_pe,
                    k_pe,
                    num_heads,
                    num_kv_heads,
                    input_layout,
                    attn_mask,
                    sparse_mode,
                    scale,
                    block_table,
                    block_size,
                    seq_lens_list,
                    actual_seq_lengths,
                    attn_output,
                    softmax_lse,
                    dequant_scale_q_nope,
                    fak_descale_float,
                ) = param
                if _EXTRA_CTX.is_draft_model:
                    draft_step = attn_count // num_layers
                    attn_metadata_current = attn_metadata[draft_step]
                    attn_count = attn_count + 1
                else:
                    attn_metadata_current = attn_metadata

                layer_metadata = attn_metadata_current[key]
                seq_lens_list = layer_metadata.decode.seq_lens_list
                if speculative_config and speculative_config.use_eagle() and not _EXTRA_CTX.is_draft_model:
                    actual_seq_lengths = layer_metadata.decode.actual_seq_lengths_q
                    spec_multiple = speculative_config.num_speculative_tokens + 1
                    seq_lens_list = seq_lens_list + [0] * (num_tokens // spec_multiple - len(seq_lens_list))
                    actual_seq_lengths = [spec_multiple * (i + 1) for i in range(num_tokens // spec_multiple)]
                elif _EXTRA_CTX.is_draft_model:
                    actual_seq_lengths = layer_metadata.decode.actual_seq_lengths_q
                    block_table = layer_metadata.decode.block_table
                    # TODO: This is a hack and should be fixed in the future.
                    if speculative_config.disable_padded_drafter_batch:
                        block_table = block_table[: len(actual_seq_lengths)]
                    seq_lens_list = seq_lens_list + [0] * (len(actual_seq_lengths) - len(seq_lens_list))
                else:
                    seq_lens_list = seq_lens_list + [0] * (num_tokens - len(seq_lens_list))

                extra_args = {}
                if dequant_scale_q_nope is not None:
                    extra_args = {
                        "query_quant_mode": 3,
                        "key_quant_mode": 0,
                        "value_quant_mode": 0,
                        "dequant_scale_query": dequant_scale_q_nope,
                        "dequant_scale_key": fak_descale_float,
                        "dequant_scale_value": fak_descale_float,
                    }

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
                    atten_mask=attn_mask,
                    sparse_mode=sparse_mode,
                    softmax_scale=scale,
                    block_table=block_table,
                    block_size=block_size,
                    actual_seq_kvlen=seq_lens_list,
                    actual_seq_qlen=actual_seq_lengths,
                    workspace=graph_params.workspaces.get(num_tokens),
                    out=[attn_output, softmax_lse],
                    **extra_args,
                )
                torch.npu.graph_task_update_end(update_stream)

                event.record(update_stream)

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
    def _q_proj_and_k_up_proj(self, x):
        q_nope, q_pe = (
            self.q_proj(x)[0]
            .view(-1, self.num_heads, self.qk_head_dim)
            .split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        )

        # Convert from (B, N, P) to (N, B, P)
        q_nope = q_nope.transpose(0, 1)
        # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
        ql_nope = torch.bmm(q_nope, self.W_UK_T)
        # Convert from (N, B, L) to (B, N, L)
        return ql_nope.transpose(0, 1), q_pe

    def _fused_preprocess_type(self) -> PreprocessType | None:
        """Defer MXFP8 projection NZ conversion to the enabled FP8 prolog."""
        if getattr(self, "kimi_c8_mode", False):
            # TP-local C8 projections use native Linear kernels. Their normal
            # NZ preparation must remain active, rather than being deferred.
            return None
        if not self.support_fp8_attention or not (self.enable_mlapo or self.fa_quant_layer):
            return None
        if self.fused_qkv_a_proj is None or self.q_proj is None:
            return None
        quant_method = getattr(self.fused_qkv_a_proj.quant_method, "quant_method", None)
        if isinstance(quant_method, AscendW8A8MXFP8DynamicLinearMethod):
            return PreprocessType.PROLOG_V3
        return None

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        # Create the gate stream/events once, before any ACL graph capture, and
        # resolve the core limit from the loaded linear method. Re-entering for
        # an RL weight reload must keep the captured event objects.
        if getattr(self, "use_output_gate", False):
            if getattr(self, "_gate_stream", None) is None and torch.npu.is_available():
                self._gate_stream = mla_gate_stream()
                self._gate_in_event = torch.npu.Event()
                self._gate_done_event = torch.npu.Event()
            self._gate_core_limit = self._resolve_gate_core_limit()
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
        # `replace_parameter(..., prefer_copy=True)` does exactly that: it
        # copies into the existing storage while the new value stays
        # compatible, and rebinds only when shape/dtype/device actually
        # changes. This mirrors how upstream vLLM refreshes
        # `MLAAttention.W_UV`/`W_UK_T`, and unlike a plain `copy_` it cannot
        # raise on a shape mismatch.
        replace_parameter(
            self,
            "W_UV",
            W_UV.transpose(0, 1).contiguous(),  # (L, N, V) -> (N, L, V)
            prefer_copy=True,
        )
        replace_parameter(
            self,
            "W_UK_T",
            W_UK.permute(1, 2, 0).contiguous(),  # (L, N, P) -> (N, P, L)
            prefer_copy=True,
        )
        if self.fa_quant_layer and hasattr(self, "vllm_config"):
            self._load_fa_quant_scales()
        if getattr(self, "kimi_c8_mode", False):
            self.use_flashmla = False
            graph_mode = getattr(self.vllm_config.compilation_config, "cudagraph_mode", None)
            if graph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
                raise ValueError("Kimi C8 supports eager or FULL_DECODE_ONLY Graph mode")
            if self.pcp_enabled:
                raise ValueError("Kimi C8 requires PCP=1")
            self.kimi_c8_graph = graph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            # The Kimi recipe uses a fixed per-tensor KV descale of one.
            scale = torch.ones(1, dtype=torch.float32, device=self.W_UV.device)
            # Preserve the captured scale address across weight reloads.
            current_scale = getattr(self, "fak_descale_float", None)
            if current_scale is not None:
                current_scale.copy_(scale)
                scale = current_scale
            self.fak_descale_float = scale
            self.fak_descale_reciprocal = scale.reciprocal()
            self.quant_kscale = scale.reciprocal().expand(1, self.kv_lora_rank)
            self.kimi_c8_static_fp8 = True
        if getattr(self, "kimi_c8_static_fp8", False):
            from vllm_ascend.attention.kimi_c8_graph import C8MetadataEvents

            self.mlapo_W_UK_T = self.W_UK_T
            self.enable_mlapo = False
            # Refresh native inputs; TP-local Prolog repacks into persistent
            # captured buffers during same-geometry weight reloads.
            self._prolog_v3_weights = None
            from vllm_ascend.attention.kimi_c8_decode import prepare_kimi_c8_prolog_runtime

            prepare_kimi_c8_prolog_runtime(self)
            if getattr(self, "_kimi_c8_metadata_events", None) is None:
                self._kimi_c8_metadata_events = C8MetadataEvents.for_model(self.vllm_config, self.W_UV.device)
            return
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
        if self.use_flashmla_pa_nz:
            self._mlapo_uses_native_weights = True
            self._process_weights_for_fused(act_dtype)
            assert self.q_a_layernorm is not None
            assert self.kv_a_layernorm is not None
            self.flash_gamma_qa = self.q_a_layernorm.weight.data.float().contiguous()
            self.flash_gamma_kva = self.kv_a_layernorm.weight.data.float().contiguous()
            self._prepare_flash_mla_bf16_weights()
        elif self.enable_mlapo or self.fa_quant_layer:
            # Keep a padded UK tensor alive until it is refreshed in place.
            if not self.enable_mlapo or not self._mlapo_uses_native_weights or self.head_padding == 0:
                self.mlapo_W_UK_T = self.W_UK_T
            self._process_weights_for_fused(act_dtype)
        else:
            self.mlapo_W_UK_T = self.W_UK_T
            # if mlapo, W_UK_T can't trans nz
            self.W_UK_T = maybe_trans_nz(self.W_UK_T)
        if getattr(self, "_prolog_v3_weights", None) is not None:
            # RL weight updates can call this method after ACL graph capture.
            # Refresh the private PROLOG_V3 projection cache in place so the
            # captured tensor addresses remain valid while the values follow
            # the reloaded source weights and scales.
            self._refresh_prolog_v3_weights()
        elif not getattr(self, "dcp_enabled", False):
            self._prepare_prolog_v3_weights_after_loading()
        self._prepare_strided_kv_workspace()

        if (
            self.use_flashmla
            and not self.use_flashmla_pa_nz
            and (
                # DSpark context-KV writes use the PROLOG_V3 writer eagerly before
                # the captured draft decode. Allocate its dense workspace during
                # weight loading so graph capture never sees a late allocation.
                self.is_draft_model
                or self.supports_prolog_v3_writer()
                or (self._supports_flashmla_mlapo() and not self.dcp_enabled)
            )
        ):
            self._prepare_flashmla_writer_buffers()

    def _prepare_flashmla_writer_buffers(self) -> None:
        """Keep a bounded dense PROLOG workspace alive across graph replay."""
        if self._flashmla_writer_buffers is not None:
            return
        capacity = self.vllm_config.scheduler_config.max_num_batched_tokens
        # PROLOG's dense current-row workspace is independent of the reader
        # page. Scatter uses the persistent cache's actual page size and slots.
        block_size = FLASHMLA_BLOCK_SIZE
        if not self.use_mla_rope:
            capacity = min(capacity, MLAPO_MAX_SUPPORTED_TOKENS)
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
        if buffers is None:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("FlashMLA PROLOG writer workspace was not prepared before capture")
            self._prepare_flashmla_writer_buffers()
            buffers = self._flashmla_writer_buffers
        if buffers is None or num_tokens > buffers[2].numel():
            raise RuntimeError("FlashMLA PROLOG writer workspace does not cover the scheduled token rows")
        nope, rope, indices = buffers
        num_blocks = cdiv(num_tokens, nope.shape[1])
        return (nope[:num_blocks], rope[:num_blocks]), indices[:num_tokens], True

    def _prepare_prolog_v3_weights_after_loading(self) -> None:
        """Create persistent writer projections inside the loader memory profile."""
        if not self.supports_prolog_v3_writer():
            # Wide Eagle3 inputs use the scatter adapter and its own workspace.
            return
        # Offloaded projections may alias staging buffers outside their onload
        # context. Preserve their existing lazy preparation contract.
        if not isinstance(get_offloader(), NoopOffloader):
            return
        config = self.vllm_config
        if enable_sfa(config):
            return
        if not config.use_v2_model_runner and (
            hasattr(config.model_config.hf_config, "compress_ratios")
            or get_ascend_config().sparse_kv_offload_config.enabled
        ):
            # V1 keeps these global cache modes on their legacy writer layout,
            # including draft layers constructed from the target model config.
            return
        attn_module = config.compilation_config.static_forward_context.get(self.layer_name)
        if not isinstance(attn_module, MLAAttention):
            return
        cache_spec = attn_module.get_kv_cache_spec(config)
        if supports_strided_mla_cache(config, attn_module, cache_spec):
            self._prepare_prolog_v3_weights()

    def _prepare_flash_mla_bf16_weights(self) -> None:
        """Prepare unpadded TP-local weights for the BF16 PA_NZ prolog."""
        assert self.q_proj is not None
        qb_local = self.q_proj.weight.data
        if qb_local.shape != (self.num_heads * self.qk_head_dim, self.q_lora_rank):
            raise ValueError("PA_NZ Prolog requires the TP-local Q-B projection weight")
        if self.W_UK_T.shape != (self.num_heads, self.qk_nope_head_dim, self.kv_lora_rank):
            raise ValueError("PA_NZ Prolog requires the TP-local W_UK weight")
        # V4 infers its head count from these weights. Gathering them across TP
        # would make every rank compute all heads before discarding most of Q.
        # Use the unpadded source weight: the legacy MLAPO weight is padded to a
        # power of two, which would also introduce unnecessary head computation.
        replace_parameter(
            self,
            "flash_weight_uq_qr",
            torch_npu.npu_format_cast(qb_local.T.contiguous(), ACL_FORMAT_FRACTAL_NZ),
            prefer_copy=True,
        )
        replace_parameter(self, "flash_weight_uk", self.W_UK_T.contiguous(), prefer_copy=True)

    def _load_fa_quant_scales(self):
        layer = self.vllm_config.compilation_config.static_forward_context[self.layer_name]
        self.quant_kscale = layer.quant_kscale
        self.fak_descale_float = layer.fak_descale_float
        self.fak_descale_reciprocal = layer.fak_descale_reciprocal
        self.kimi_c8_static_fp8 = getattr(layer, "kimi_c8_static_fp8", False) is True
        self.kimi_c8_graph = self.kimi_c8_static_fp8 and (
            getattr(self.vllm_config.compilation_config, "cudagraph_mode", None) == CUDAGraphMode.FULL_DECODE_ONLY
        )

    def _kimi_c8_physical_slots(self, slots):
        from vllm_ascend.attention.kimi_c8_static import map_pa_nz_slots

        manager_size = getattr(self, "kimi_c8_manager_block_size", None)
        if manager_size is None:
            return slots
        return map_pa_nz_slots(slots, manager_size, self.kimi_c8_page_stride_bytes)

    def _kimi_c8_physical_table(self, table):
        from vllm_ascend.attention.kimi_c8_static import map_pa_nz_kernel_block_table

        manager_size = getattr(self, "kimi_c8_manager_block_size", None)
        if manager_size is None:
            return table
        return map_pa_nz_kernel_block_table(table, manager_size, self.kimi_c8_page_stride_bytes)

    def _prelaunch_kimi_c8_metadata(self, per_layer_metadata):
        metadata = per_layer_metadata.get(self.layer_name)
        if metadata is None or metadata.num_prefills or not 0 < metadata.num_decode_tokens <= 16 * metadata.num_decodes:
            return
        if getattr(metadata, "_c8_metadata_prelaunched", None) == self.layer_name:
            return
        self._prepare_kimi_c8_step(metadata, start_step=True)
        metadata._c8_metadata_prelaunched = self.layer_name

    def _prepare_kimi_c8_step(self, attn_metadata, *, start_step=False):
        """Launch one schedule per matching MLA geometry in a model step."""
        from cann_ops_transformer.ops import quant_flash_mla_metadata

        from vllm_ascend.attention.kimi_c8_dcp import build_c8_dcp_query_plan
        from vllm_ascend.attention.kimi_c8_graph import build_c8_graph_query_plan, prepare_c8_graph_metadata

        if start_step:
            layer_name = self.layer_name
            if getattr(attn_metadata, "_c8_first_layer", None) == layer_name:
                attn_metadata.c8_step_cache.clear()
            elif not hasattr(attn_metadata, "_c8_first_layer"):
                attn_metadata._c8_first_layer = layer_name
        decode = attn_metadata.decode
        is_graph = getattr(self, "kimi_c8_graph", False) and getattr(attn_metadata, "num_prefills", 0) == 0
        world, rank = (self.dcp_size, self.dcp_rank) if self.dcp_enabled else (1, 0)
        interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size if self.dcp_enabled else 128
        heads = self.num_heads * world
        tokens = attn_metadata.num_decode_tokens
        requests = attn_metadata.num_decodes
        table = decode.block_table
        if is_graph:
            host_identity = ()
        else:
            seq_lens_list = decode.seq_lens_list
            if seq_lens_list is None or len(seq_lens_list) < requests:
                seq_lens_list = getattr(attn_metadata, "seq_lens_cpu", None)
                if seq_lens_list is None:
                    seq_lens_list = getattr(attn_metadata, "seq_lens", None)
            if seq_lens_list is None or len(seq_lens_list) < requests:
                raise ValueError("C8 sequence lengths must cover every decode request")
            if isinstance(seq_lens_list, torch.Tensor):
                seq_lens_list = seq_lens_list[:requests].detach().cpu().tolist()
            starts_cpu = getattr(attn_metadata, "c8_query_start_loc_cpu", None)
            if starts_cpu is not None:
                query_ends = starts_cpu[1 : requests + 1].tolist()
            else:
                query_ends = decode.actual_seq_lengths_q
                if query_ends is None or len(query_ends) < requests:
                    starts = attn_metadata.query_start_loc
                    query_ends = starts[1 : requests + 1].detach().cpu().tolist()
                else:
                    query_ends = query_ends[:requests]
            if len(query_ends) != requests:
                raise ValueError("C8 query offsets must cover every decode request")
            host_identity = (tuple(seq_lens_list[:requests]), tuple(query_ends[:requests]))
        cache = getattr(attn_metadata, "c8_step_cache", None)
        if cache is None:
            cache = attn_metadata.c8_step_cache = {}
        identity = (is_graph, host_identity)
        if getattr(attn_metadata, "_c8_step_identity", None) != identity:
            cache.clear()
            attn_metadata._c8_step_identity = identity
        key = (
            tokens,
            requests,
            heads,
            world,
            rank,
            interleave,
            table.data_ptr(),
            tuple(table.shape),
            getattr(self, "kimi_c8_manager_block_size", None),
            getattr(self, "kimi_c8_page_stride_bytes", None),
        )
        if key in cache:
            return cache[key]
        physical_table = self._kimi_c8_physical_table(table)
        if is_graph:
            positions = attn_metadata.c8_input_positions
            seq_lens = attn_metadata.c8_global_seq_lens
            if positions is None:
                positions = getattr(decode, "input_positions", None)
            if positions is None or positions.numel() < tokens:
                raise RuntimeError("C8 decode Graph requires runner device positions for every token")
            # Buffer capacity and padded table rows are not the request count.
            # All inputs must describe exactly the same B decode requests.
            query_starts = attn_metadata.query_start_loc[: requests + 1]
            if query_starts.numel() != requests + 1:
                raise ValueError("C8 Graph runner query offsets do not cover the decode requests")
            if seq_lens is None or seq_lens.numel() < requests:
                # Derive exact lengths from runner-owned device inputs. These
                # operations execute on every replay, including padding rows.
                ends = query_starts[1:].long()
                begins = query_starts[:-1]
                last = (ends - 1).clamp(0, positions.numel() - 1)
                seq_lens = torch.where(ends > begins, positions[last] + 1, 0).to(torch.int32)
            plan = build_c8_graph_query_plan(
                query_starts,
                seq_lens[:requests],
                physical_table[:requests],
                world_size=world,
                rank=rank,
                interleave_size=interleave,
            )
        else:
            plan = build_c8_dcp_query_plan(
                host_identity[0],
                [0, *host_identity[1]],
                physical_table,
                world_size=world,
                rank=rank,
                interleave_size=interleave,
            )
        producer = getattr(self, "_kimi_c8_metadata_events", None)
        metadata = (
            producer.start(plan, quant_flash_mla_metadata, num_heads_q=heads)
            if producer is not None
            else prepare_c8_graph_metadata(plan, quant_flash_mla_metadata, num_heads_q=heads)
        )
        result = (plan, metadata, producer)
        cache[key] = result
        return result

    def _run_kimi_c8_decode(self, hidden_states, kv_cache, attn_metadata, *, projection):
        """Quantized rank-local attention; merge DCP contributions before V up-projection."""
        from vllm_ascend.attention.kimi_c8_quant import run_quant_mla
        from vllm_ascend.attention.kimi_c8_static import pa_nz_prolog_view

        if not getattr(self, "kimi_c8_static_fp8", False):
            raise RuntimeError("Kimi C8 decode requested without static C8 marker")
        if not isinstance(kv_cache, tuple) or len(kv_cache) != 1:
            raise RuntimeError("Kimi C8 decode requires one raw PA_NZ cache tensor")
        raw = kv_cache[0]
        pa_nz_prolog_view(raw)  # Validate the shared physical geometry without copying.
        decode = attn_metadata.decode
        if decode is None:
            raise RuntimeError("Kimi C8 decode requires query offsets and sequence lengths")
        plan, metadata, producer = self._prepare_kimi_c8_step(attn_metadata)
        if projection is None:
            raise RuntimeError("C8 decode requires a prepared projection")
        q, q_descale = projection if isinstance(projection, tuple) else (projection.q, projection.q_descale)
        if q is None or q_descale is None:
            raise RuntimeError("C8 decode projections must contain Q and its descale")
        if self.dcp_enabled:
            # HCCL exchanges bytes rather than relying on float8 collective support.
            q = self._dcp_all_gather_fragments(q.view(torch.uint8), dim=1)[0].view(torch.float8_e4m3fn)
            q_descale = self._dcp_all_gather_fragments(q_descale.unsqueeze(-1), dim=1)[0].squeeze(-1)

        if producer is not None:
            metadata = producer.wait(metadata)
        record_attention_compute_start()
        out, lse = run_quant_mla(
            q,
            raw.view(torch.float8_e4m3fn),
            q_descale,
            self.fak_descale_float,
            plan.block_table,
            plan.cache_seqlens,
            plan.cu_seqlens_q,
            plan.seqused_q,
            metadata,
            max_seqlen_q=-1,
            max_seqlen_kv=plan.max_seqlen_kv,
            softmax_scale=self.scale,
            mask_mode=0 if self.dcp_enabled else 3,
            attn_mask=None if self.dcp_enabled else decode.attn_mask,
        )
        if self.dcp_enabled:
            merge_lse = lse.transpose(0, 1).unsqueeze(-1).contiguous()
            if getattr(self, "use_output_gate", False):
                out = self._merge_kimi_c8_dcp_output(out, merge_lse)
            else:
                out = self._merge_dcp_attention_output(out, merge_lse)
        else:
            self._late_fork_gate()
        return self._v_up_proj_batch_major(out), lse

    def _merge_kimi_c8_dcp_output(self, out: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
        """Release the staged gate after Pack, without delaying DCP Combine."""
        send = pack_dcp_output_lse(out, lse, self.dcp_size, scatter_dim=1)
        # _fork_gate records its input event on the main stream here. The gate
        # stream therefore waits for Pack to finish before starting MIX_AIC work.
        self._late_fork_gate()
        vector_core_budget = None
        if getattr(self, "_gate_pending", False):
            # Pack initialized the device properties. Bound both scalar and
            # batched Combine grids while the fixed gate quota may be active.
            # This is a launch budget, not a physical core affinity guarantee.
            vector_core_budget = max(1, get_vectorcore_num() - self._gate_core_limit[1])
        return exchange_and_combine_dcp_output(
            send,
            out.shape[-1],
            scatter_dim=1,
            scatter_group=self.dcp_device_group,
            vector_core_budget=vector_core_budget,
        )

    def _stage_gate(self, hidden_states: torch.Tensor, *, defer: bool) -> None:
        """Start the output gate now, or hold it for a DCP-boundary fork.

        C8 DCP releases the gate after packing output/LSE. Other DCP paths
        retain their existing output boundary. The final sigmoid multiply
        joins the gate; communication and Combine never join it.
        """
        self._gate = None
        self._gate_hidden = None
        if not getattr(self, "use_output_gate", False):
            return
        if defer:
            self._gate_hidden = hidden_states
            return
        self._gate = self._fork_gate(hidden_states)

    def _late_fork_gate(self) -> None:
        """Fork a staged gate at the DCP output boundary; no-op otherwise."""
        hidden = getattr(self, "_gate_hidden", None)
        if hidden is None:
            return
        self._gate_hidden = None
        self._gate = self._fork_gate(hidden)

    def _resolve_gate_core_limit(self) -> tuple[int, int]:
        method = getattr(self.g_proj, "quant_method", None)
        scheme = getattr(method, "quant_method", method)
        return MLA_GATE_CORE_LIMIT_MXFP if is_mx_quant_type(scheme) else MLA_GATE_CORE_LIMIT_BF16

    def _fork_gate(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Launch the output gate on its auxiliary stream, unjoined.

        The MIX_AIC gate uses a fixed cube/vector quota while the main stream
        proceeds through communication, Combine and V up-projection. HCCL
        resource use depends on its algorithm. Only the final sigmoid multiply
        joins the gate through ``_join_gate``.
        """
        self._gate_pending = False
        if not getattr(self, "use_output_gate", False):
            return None
        if torch.compiler.is_compiling() and not get_ascend_config().ascend_compilation_config.enable_npugraph_ex:
            return self.g_proj(hidden_states.contiguous())[0]
        if getattr(self, "_gate_stream", None) is None:
            if not torch.npu.is_available():
                # CPU-only unit tests and tooling keep the serial main-stream path.
                return self.g_proj(hidden_states.contiguous())[0]
            self._gate_stream = mla_gate_stream()
            self._gate_in_event = torch.npu.Event()
            self._gate_done_event = torch.npu.Event()
        assert self._gate_in_event is not None and self._gate_done_event is not None
        if getattr(self, "_gate_core_limit", None) is None:
            self._gate_core_limit = self._resolve_gate_core_limit()
        main_stream = torch.npu.current_stream()
        gate_stream = self._gate_stream
        hidden_states.record_stream(gate_stream)
        self._gate_in_event.record(main_stream)
        with npu_stream_switch(gate_stream):
            gate_stream.wait_event(self._gate_in_event)
            with torch_npu.npu.npugraph_ex.scope.limit_core_num(*self._gate_core_limit):
                # Bound any input copy as well as the projection's AIV work.
                hidden = hidden_states.contiguous()
                gate = self.g_proj(hidden)[0]
            self._gate_done_event.record(gate_stream)
        gate.record_stream(main_stream)
        self._gate_pending = True
        return gate

    def _join_gate(self) -> None:
        """Wait for the auxiliary-stream gate tail before applying it."""
        if not getattr(self, "_gate_pending", False):
            return
        assert self._gate_done_event is not None
        torch.npu.current_stream().wait_event(self._gate_done_event)
        self._gate_pending = False

    def _forward_kimi_c8(self, layer_name, hidden_states, kv_cache, attn_metadata, output):
        from vllm_ascend.attention.kimi_c8_decode import project_and_write_kimi_c8
        from vllm_ascend.attention.kimi_c8_static import pa_nz_prolog_view

        if not isinstance(kv_cache, tuple) or len(kv_cache) != 1:
            raise RuntimeError("Kimi C8 requires one raw PA_NZ cache tensor")
        if self.pcp_enabled:
            raise RuntimeError("Kimi C8 currently supports PCP=1; use DCP for decode KV sharding")
        raw = kv_cache[0]
        pa_nz_prolog_view(raw)
        actual, num_decode = attn_metadata.num_actual_tokens, attn_metadata.num_decode_tokens
        if actual == 0:
            return output.zero_()
        self._stage_gate(hidden_states, defer=self.dcp_enabled and num_decode > 0)
        cos = sin = None
        if self.use_mla_rope:
            rows = []
            if num_decode:
                rows.append((attn_metadata.decode, num_decode))
            if actual > num_decode:
                rows.append((attn_metadata.prefill, actual - num_decode))
            cos = torch.cat([metadata.cos[:length] for metadata, length in rows])
            sin = torch.cat([metadata.sin[:length] for metadata, length in rows])
        wait_for_kv_layer_from_connector(layer_name)
        hook = getattr(self, "layerwise_kv_cache_hook", None)
        if hook is not None:
            hook.wait_for_layer(layer_name)
        if num_decode:
            prelaunched = getattr(attn_metadata, "_c8_metadata_prelaunched", None) == layer_name
            self._prepare_kimi_c8_step(attn_metadata, start_step=not prelaunched)
            if prelaunched:
                attn_metadata._c8_metadata_prelaunched = None
        is_graph = getattr(self, "kimi_c8_graph", False) and actual == num_decode
        from vllm_ascend.attention.kimi_c8_decode import project_and_write_kimi_c8_prolog

        slots = self._kimi_c8_physical_slots(attn_metadata.slot_mapping[:actual])
        projection = project_and_write_kimi_c8_prolog(
            self,
            hidden_states[:actual],
            raw,
            slots,
            num_decode_tokens=num_decode,
            is_graph=is_graph,
        )
        if projection is None:
            writer = None
            if is_graph:
                from vllm_ascend.device.kimi_c8_cache_write import write_static_fp8_cache_graph

                writer = write_static_fp8_cache_graph
            projection = project_and_write_kimi_c8(
                self,
                hidden_states[:actual],
                raw,
                slots,
                self.fak_descale_float,
                num_decode_tokens=num_decode,
                cos=cos,
                sin=sin,
                cache_writer=writer,
            )
        # Match the native writer's event: advertise writes before attention,
        # so transfers may overlap BF16 prefill computation.
        notify_kv_cache_written(layer_name)
        decode_output = None
        if num_decode:
            decode_output, _ = self._run_kimi_c8_decode(
                hidden_states[:num_decode],
                kv_cache,
                attn_metadata,
                projection=projection,
            )
        self._late_fork_gate()
        if (
            decode_output is not None
            and num_decode == hidden_states.shape[0]
            and decode_output.dtype == hidden_states.dtype
        ):
            projected = decode_output
        else:
            projected = hidden_states.new_zeros(hidden_states.shape[0], self.num_heads * self.v_head_dim)
            if decode_output is not None:
                projected[:num_decode] = decode_output
        has_prefill = actual > num_decode
        if has_prefill:
            prefill = self.mla_preprocess_prefill(
                projection.q_c,
                projection.kv_no_split,
                kv_cache,
                attn_metadata,
                written_kv=projection.written_kv,
            )
            projected[num_decode:actual] = self._forward_prefill(
                prefill.q_nope,
                prefill.q_pe,
                prefill.k_nope,
                prefill.k_pe,
                prefill.value,
                kv_cache,
                attn_metadata,
            )
        if self._gate is not None:
            self._join_gate()
            projected.mul_(torch.sigmoid(self._gate))
            # Drop the reference: a padded prefill gate can be large and the
            # next step's fork replaces it anyway.
            self._gate = None
        output[...] = self.o_proj(projected, is_prefill=has_prefill)[0]
        maybe_save_kv_layer_to_connector(layer_name, list(kv_cache))
        return output

    def _process_weights_for_fused(self, act_dtype: torch.dtype):
        if self.fa_quant_layer:
            self._load_fa_quant_scales()

        assert self.q_proj is not None
        assert self.fused_qkv_a_proj is not None

        is_native = self._mlapo_uses_native_weights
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

        # Captured graphs retain these transformed tensors, not the source
        # linear weights. Refresh compatible NZ tensors in place on reload.
        for name, weight in (
            ("weight_dq", fused_weight[..., : self.q_lora_rank]),
            ("weight_dkv_kr", fused_weight[..., self.q_lora_rank :]),
            ("weight_uq_qr", weight_uq_qr),
        ):
            replace_parameter(
                self,
                name,
                torch_npu.npu_format_cast(weight.contiguous(), ACL_FORMAT_FRACTAL_NZ),
                prefer_copy=True,
            )

        if is_native and self.head_padding > 0:
            replace_parameter(
                self,
                "mlapo_W_UK_T",
                F.pad(self.W_UK_T, (0, 0, 0, 0, 0, self.head_padding)),
                prefer_copy=True,
            )
        self.mlapo_weight_quant_mode = 0 if is_native else 3
        if is_native:
            self.mlapo_num_heads = self.num_heads_padded
        elif get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
            uq_scale = self.q_proj.weight_scale.data.transpose(0, 1).flatten(1)
            weight_scale = self.fused_qkv_a_proj.weight_scale.transpose(0, 1).flatten(1)
            dq_scale = weight_scale[: self.q_lora_rank, ...]
            dkv_kr_scale = weight_scale[self.q_lora_rank :, ...]
        else:
            uq_scale = self.q_proj.weight_scale.data.to(torch.float).unsqueeze(0)
            weight_scale = self.fused_qkv_a_proj.weight_scale  # type: ignore[union-attr]
            dq_scale = weight_scale[: self.q_lora_rank].to(torch.float).unsqueeze(0)
            dkv_kr_scale = weight_scale[self.q_lora_rank :].to(torch.float).unsqueeze(0)
        if not is_native:
            for name, scale in (
                ("dequant_scale_w_uq_qr", uq_scale),
                ("dequant_scale_w_dq", dq_scale),
                ("dequant_scale_w_dkv_kr", dkv_kr_scale),
            ):
                replace_parameter(self, name, scale, prefer_copy=True)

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
            and not enable_dcp()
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

    def _compute_prefill_context(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_and_k_pe_cache: tuple[torch.Tensor],
        rope_dim: int,
        attn_metadata: AscendMLAMetadata,
        prefix_output: torch.Tensor,
        prefix_lse: torch.Tensor,
    ):
        assert len(kv_c_and_k_pe_cache) > 1 or getattr(self, "kimi_c8_static_fp8", False)
        prefill_metadata = attn_metadata.prefill
        if prefill_metadata is None or prefill_metadata.chunked_context is None:
            return prefix_output, prefix_lse

        context_table = self.get_context_block_table(attn_metadata)
        current_attn_result = prefix_output, prefix_lse
        iters = len(prefill_metadata.chunked_context.seq_tot)
        is_c8 = getattr(self, "kimi_c8_static_fp8", False)
        cache_kv_c = kv_c_and_k_pe_cache[0]
        cache_k_pe = cache_kv_c if is_c8 else kv_c_and_k_pe_cache[1]
        num_heads = 1 if is_c8 else cache_k_pe.size(2)
        latent_kv_dim = self.kv_lora_rank if is_c8 else cache_kv_c.size(-1)

        actual_seq_lengths_q = prefill_metadata.actual_seq_lengths_q

        if iters == 0:
            return prefix_output, prefix_lse

        history_plan = None
        if is_c8:
            from vllm_ascend.attention.kimi_c8_static import C8PrefillHistory

            # The runner shares prefill metadata across layers in this attention group.
            key = (
                context_table,
                self.kimi_c8_manager_block_size,
                self.kimi_c8_page_stride_bytes,
                cache_kv_c.shape,
                cache_kv_c.device,
            )
            history_plan = prefill_metadata.c8_history_plans.get(key)
            if history_plan is None:
                physical_table = self._kimi_c8_physical_table(context_table)
                lengths, starts = zip(
                    *(
                        _get_c8_prefill_chunk_lengths_and_starts(prefill_metadata.chunked_context, i)
                        for i in range(iters)
                    )
                )
                history_plan = C8PrefillHistory.prepare(
                    cache_kv_c, physical_table, torch.stack(lengths), torch.stack(starts)
                )
                prefill_metadata.c8_history_plans[key] = history_plan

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

        if self.head_padding > 0:
            query = torch.cat((q_nope, q_pe), dim=-1)

        common_kwargs = {
            "num_heads": self.num_heads,
            "num_key_value_heads": self.num_heads,
            "input_layout": "TND",
            "atten_mask": None,
            "sparse_mode": 0,
            "scale": self.scale,
            "antiquant_mode": 0,
            "antiquant_scale": None,
            "softmax_lse_flag": True,
            "actual_seq_lengths": actual_seq_lengths_q,
        }

        for i in range(iters):
            toks = prefill_metadata.chunked_context.seq_tot[i]
            if history_plan is not None:
                # C8 load and reload both set the recipe's fixed FP32 descale.
                history = history_plan.read(cache_kv_c, i, self.fak_descale_float, dtype=q_nope.dtype)
                kv_c_normed, k_pe = history.split([self.kv_lora_rank, rope_dim], dim=-1)
            else:
                context_seq_len_npu = self.get_context_seq_len_npu(i, attn_metadata)
                kv_c_normed = torch.empty(
                    toks, num_heads, latent_kv_dim, dtype=cache_kv_c.dtype, device=cache_kv_c.device
                )
                # mla_nope_chunked_load: with qk_rope_head_dim == 0 the rope cache
                # and its output buffer are both zero-width, and the fused paged
                # gather silently leaves the latent output unfilled. Hand it the
                # latent cache twice and drop the duplicate.
                if rope_dim == 0:
                    pe_cache = cache_kv_c
                    k_pe = torch.empty_like(kv_c_normed)
                else:
                    pe_cache = cache_k_pe
                    k_pe = torch.empty(toks, num_heads, rope_dim, dtype=q_pe.dtype, device=q_pe.device)

                DeviceOperator.kv_cache_load(
                    cache_kv_c,
                    pe_cache,
                    context_table,
                    context_seq_len_npu,
                    prefill_metadata.chunked_context.starts[i],
                    key=kv_c_normed,
                    value=k_pe,
                )
                if rope_dim == 0:
                    k_pe = kv_c_normed.new_empty(toks, num_heads, 0)
            kv_c_normed, k_pe = self._reorg_kvcache(
                kv_c_normed,
                k_pe,
                chunked_context=prefill_metadata.chunked_context,
                chunk_idx=i,
                toks=toks,
            )
            if kv_c_normed.numel() == 0:
                continue
            kv_c_normed = kv_c_normed.reshape(-1, latent_kv_dim) if is_c8 else kv_c_normed.squeeze()
            if self.fa_quant_layer and self.support_fp8_attention and not is_c8:
                kv_c_normed = torch.mul(kv_c_normed.to(self.fak_descale_float.dtype), self.fak_descale_float).to(
                    torch.bfloat16
                )
            kv_nope = self.kv_b_proj(kv_c_normed)[0].view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            k_pe = k_pe.expand((*k_nope.shape[:-1], -1))

            actual_seq_lengths_kv = prefill_metadata.chunked_context.chunk_actual_seq_lengths_kv_list[i]
            common_kwargs["actual_seq_lengths_kv"] = actual_seq_lengths_kv

            if self.head_padding > 0:
                key = torch.cat((k_nope, k_pe), dim=-1)
            else:
                # mla_nope_chunked_ctx: with qk_rope_head_dim == 0 the rope
                # operands are empty and FIA rejects them, same as the decode
                # and non-chunked prefill paths.
                if self.qk_rope_head_dim > 0:
                    common_kwargs["query_rope"] = q_pe
                    common_kwargs["key_rope"] = k_pe.contiguous()
                query = q_nope
                key = k_nope

            chunk_out, chunk_lse = torch_npu.npu_fused_infer_attention_score(
                query, key.contiguous(), v.contiguous(), **common_kwargs
            )

            if chunk_lse.dim() == 2:
                chunk_lse = chunk_lse.transpose(0, 1).unsqueeze(-1)
            chunk_out = chunk_out.to(torch.float32)
            chunk_lse = chunk_lse.to(torch.float32)
            out_list.append(chunk_out.reshape(num_tokens * H, D))
            lse_list.append(chunk_lse.reshape(num_tokens * H))
            has_context = True
            if len(out_list) == ATTENTION_UPDATE_MAX_INPUTS:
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

    def _forward_prefill_flash(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_cache: torch.Tensor | tuple[torch.Tensor],
        attn_metadata: AscendMLAMetadata,
    ) -> torch.Tensor:
        """Prefill a PA_NZ BF16 layer with one full-context paged FIA v2 call."""
        from vllm_ascend.ops.flash_mla_pa_nz import merged_pa_nz_gather  # noqa: PLC0415

        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata is not None
        original_dtype = q_nope.dtype
        num_tokens = q_nope.size(0)
        merged_cache = kv_cache if isinstance(kv_cache, torch.Tensor) else kv_cache[0]
        block_size = merged_cache.shape[1]
        if q_nope.dtype != torch.bfloat16:
            q_nope = q_nope.to(torch.bfloat16)
            q_pe = q_pe.to(torch.bfloat16)
        max_table_cols = (prefill_metadata.max_seq_lens + block_size - 1) // block_size
        context_lens = prefill_metadata.context_lens
        nope_view, rope_view, remapped_block_table = merged_pa_nz_gather(
            merged_cache,
            self.kv_lora_rank,
            prefill_metadata.block_table[:, :max_table_cols],
            context_lens.to(merged_cache.device) if context_lens.device != merged_cache.device else context_lens,
        )
        q_latent = torch_npu.npu_transpose_batchmatmul(
            q_nope,
            self.W_UK_T,
            bias=None,
            scale=None,
            perm_x1=(1, 0, 2),
            perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2),
        ).view(num_tokens, self.num_heads, self.kv_lora_rank)
        if self.head_padding > 0:
            q_latent = F.pad(q_latent, (0, 0, 0, self.head_padding))
            q_pe = F.pad(q_pe, (0, 0, 0, self.head_padding))
        record_attention_compute_start()
        causal_mask = ~torch.tril(
            torch.ones(
                FLASHMLA_MASK_SIZE,
                FLASHMLA_MASK_SIZE,
                dtype=torch.bool,
                device=q_nope.device,
            )
        )
        attn_output, _ = torch_npu.npu_fused_infer_attention_score_v2(
            q_latent,
            nope_view,
            nope_view,
            query_rope=q_pe,
            key_rope=rope_view,
            num_query_heads=self.num_heads_padded,
            num_key_value_heads=1,
            softmax_scale=self.scale,
            input_layout="TND_NTD",
            sparse_mode=3,
            atten_mask=causal_mask,
            actual_seq_qlen=prefill_metadata.actual_seq_lengths_q,
            actual_seq_kvlen=prefill_metadata.context_lens.tolist(),
            block_table=remapped_block_table,
            block_size=block_size,
        )
        attn_output = torch_npu.npu_transpose_batchmatmul(
            attn_output[: self.num_heads],
            self.W_UV,
            bias=None,
            scale=None,
            perm_x1=(0, 1, 2),
            perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2),
        )
        attn_output = attn_output.reshape(num_tokens, self.num_heads * self.v_head_dim)
        if original_dtype != torch.bfloat16:
            attn_output = attn_output.to(original_dtype)
        return attn_output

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
        if self.use_flashmla_pa_nz:
            return self._forward_prefill_flash(q_nope, q_pe, kv_c_and_k_pe_cache, attn_metadata)
        assert attn_metadata.prefill is not None
        assert len(kv_c_and_k_pe_cache) > 1 or getattr(self, "kimi_c8_static_fp8", False)
        num_tokens = q_nope.size(0)
        prefill_meta = attn_metadata.prefill

        actual_seq_lengths_q = prefill_meta.actual_seq_lengths_q
        actual_seq_lengths_kv = actual_seq_lengths_q.copy()

        # FIA with TND layout only supports bfloat16, convert if needed
        original_dtype = q_nope.dtype
        need_dtype_convert = original_dtype != torch.bfloat16
        if need_dtype_convert:
            q_nope = q_nope.to(torch.bfloat16)
            q_pe = q_pe.to(torch.bfloat16)
            k_nope = k_nope.to(torch.bfloat16)
            k_pe = k_pe.to(torch.bfloat16)
            value = value.to(torch.bfloat16)

        attn_output = torch.empty(num_tokens, self.num_heads, self.v_head_dim, dtype=q_nope.dtype, device=q_nope.device)
        attn_lse = torch.empty(self.num_heads, num_tokens, dtype=torch.float32, device=q_nope.device)

        common_kwargs = {
            "num_heads": self.num_heads,
            "num_key_value_heads": self.num_heads,
            "input_layout": "TND",
            "atten_mask": prefill_meta.attn_mask,
            "sparse_mode": 3,
            "scale": self.scale,
            "antiquant_mode": 0,
            "antiquant_scale": None,
            "block_table": None,
            "block_size": 0,
            "softmax_lse_flag": True,
            "actual_seq_lengths": actual_seq_lengths_q,
            "actual_seq_lengths_kv": actual_seq_lengths_kv,
        }
        record_attention_compute_start()

        if self.head_padding > 0:
            query = torch.cat((q_nope, q_pe), dim=-1)
            key = torch.cat((k_nope, k_pe), dim=-1)
        else:
            if self.qk_rope_head_dim > 0:
                common_kwargs["query_rope"] = q_pe
                common_kwargs["key_rope"] = k_pe.contiguous()
            query, key = q_nope, k_nope

        attn_output, attn_lse = torch_npu.npu_fused_infer_attention_score(
            query, key.contiguous(), value.contiguous(), **common_kwargs
        )

        attn_output, attn_lse = self._compute_prefill_context(
            q_nope, q_pe, kv_c_and_k_pe_cache, self.qk_rope_head_dim, attn_metadata, attn_output, attn_lse
        )

        attn_output = attn_output.reshape([num_tokens, self.num_heads * self.v_head_dim])

        # Convert back to original dtype if needed
        if need_dtype_convert:
            attn_output = attn_output.to(original_dtype)

        return attn_output

    def _exec_kv_no_rope_merged(
        self,
        kv_no_split: torch.Tensor,
        kv_cache: torch.Tensor | tuple,
        slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize and write K3 MLA KV into the merged PA_NZ cache."""
        from vllm_ascend.ops.flash_mla_pa_nz import pa_nz_tile_indices  # noqa: PLC0415

        assert self.kv_a_layernorm is not None
        merged_cache = kv_cache if isinstance(kv_cache, torch.Tensor) else kv_cache[0]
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
        if num_tokens > 0 and slots.numel() > 0:
            merged = torch.cat((kv_c_normed, k_pe), dim=-1).contiguous()
            tile_count = merged.shape[-1] // 16
            tile_indices = pa_nz_tile_indices(slots, merged_cache.shape[1], tile_count)
            torch_npu.npu_scatter_nd_update_(
                merged_cache.view(-1, 16),
                tile_indices.view(-1, 1),
                merged.view(-1, 16),
            )
        kv_c_normed = kv_c_normed.view(num_tokens, self.num_kv_heads, self.kv_lora_rank)
        k_pe = k_pe.reshape(num_tokens, self.num_kv_heads, self.qk_rope_head_dim)
        return k_pe, kv_c_normed

    def _exec_kv_no_rope(
        self,
        kv_no_split: torch.Tensor,
        kv_cache: tuple,
        slots: torch.Tensor,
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
        DeviceOperator.reshape_and_cache(
            key=kv_c_normed,
            value=k_pe,
            key_cache=kv_cache[0],
            value_cache=kv_cache[1],
            slot_mapping=slots,
        )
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
        if self._uses_strided_kv_adapter() and any(not cache.is_contiguous() for cache in kv_cache):
            current_k_pe, current_k_nope = self._exec_strided_kv_writer(kv_no_split, cos, sin, kv_cache, slots)
            if return_current_kv:
                return kv_cache[1], kv_cache[0], current_k_pe, current_k_nope
            return kv_cache[1], kv_cache[0]
        if not self.use_mla_rope:
            current_k_pe, current_k_nope = self._exec_kv_no_rope(kv_no_split, kv_cache, slots)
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
        cache_mode = "PA_NZ" if self.enable_kv_nz else "PA"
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

    def _supports_strided_mla_projection(self) -> bool:
        """Shared projection, dtype and quantization requirements for MLA writers."""
        return (
            self.use_mla_rope
            and self.qk_rope_head_dim > 0
            and self.supports_prolog_v3_dtype()
            and not self.fa_quant_layer
            and not self.enable_kv_nz
            and hasattr(torch_npu, "npu_mla_prolog_v3")
            and self.supports_prolog_v3_projection()
            and self.supports_prolog_v3_quantization()
            and not getattr(self.q_proj, "_chunk_size", 0)
        )

    def supports_prolog_v3_writer(self) -> bool:
        """Check the actual A-projection width, including Eagle3's concatenation."""
        return self._supports_strided_mla_projection() and (
            getattr(self.fused_qkv_a_proj, "input_size", None) in PROLOG_V3_SUPPORTED_INPUT_SIZES
        )

    def _supports_flashmla_mlapo(self) -> bool:
        """Admit the main model's no-RoPE FlashMLA decode without changing V3 writers."""
        if not (
            self.use_flashmla
            and self.enable_mlapo
            and not self.is_draft_model
            and not self.use_mla_rope
            and self.support_fp8_attention
            and self.supports_prolog_v3_dtype()
            and not self.fa_quant_layer
            and not self.enable_kv_nz
            and not self.pcp_enabled
            and not self.is_pcp_decode_sharded
            and self.supports_prolog_v3_projection()
            and getattr(self.fused_qkv_a_proj, "input_size", None) in PROLOG_V3_SUPPORTED_INPUT_SIZES
            and not getattr(self.q_proj, "_chunk_size", 0)
        ):
            return False
        projections = (self.fused_qkv_a_proj, self.q_proj)
        if self._mlapo_uses_native_weights:
            return self.mlapo_weight_quant_mode == 0 and all(
                layer is not None and isinstance(layer.quant_method, UnquantizedLinearMethod) for layer in projections
            )
        return self.mlapo_weight_quant_mode == 3 and all(
            type(self._get_context_prolog_quant_method(layer)) is AscendW8A8MXFP8DynamicLinearMethod
            for layer in projections
        )

    def _can_use_flashmla_mlapo(self, kv_cache, attn_metadata) -> bool:
        """Check padded decode rows and preallocated buffers before entering MLAPO."""
        num_tokens = attn_metadata.num_decode_tokens
        if not (
            self._supports_flashmla_mlapo()
            and attn_metadata.get_external_flashmla(self.flash_mla_layout) is not None
            and attn_metadata.num_prefills == 0
            and 0 < num_tokens <= MLAPO_MAX_SUPPORTED_TOKENS
        ):
            return False
        cache_block_size = kv_cache[0].shape[1]
        if cache_block_size not in FLASHMLA_SUPPORTED_BLOCK_SIZES:
            return False
        for cache, width in zip(kv_cache, (self.kv_lora_rank, self.qk_rope_head_dim)):
            if cache.dtype != torch.bfloat16 or cache.shape[1:] != (cache_block_size, self.num_kv_heads, width):
                return False
        buffers = getattr(self, "_dcp_current_kv_buffers", None) if self.dcp_enabled else self._flashmla_writer_buffers
        if buffers is None or num_tokens > buffers[2].numel():
            return False
        block_size = buffers[0].shape[1]
        return 0 < block_size <= MLAPO_MAX_CACHE_BLOCK_SIZE and block_size % MLAPO_CACHE_BLOCK_ALIGNMENT == 0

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
            and not self.pcp_enabled
            and not self.dcp_enabled
            and self.num_kv_heads == 1
            and self._supports_strided_mla_projection()
        )

    def supports_strided_mla_writer(self) -> bool:
        """Allocation requires either PROLOG_V3 or a prepared writer adapter."""
        return self.supports_prolog_v3_writer() or (
            self._uses_strided_kv_adapter() and getattr(self, "_strided_kv_workspace", None) is not None
        )

    def _prepare_strided_kv_workspace(self) -> None:
        """Allocate during weight loading, before KV sizing, and retain graph addresses."""
        if not self._uses_strided_kv_adapter() or getattr(self, "_strided_kv_workspace", None) is not None:
            return
        assert self.fused_qkv_a_proj is not None
        capacity = max(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            max(self.vllm_config.compilation_config.cudagraph_capture_sizes or [0]),
        )
        block_size = self.vllm_config.cache_config.block_size
        shape = (cdiv(capacity, block_size), block_size, self.num_kv_heads)
        device = self.fused_qkv_a_proj.weight.device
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
        self._validate_prolog_v3_cache(kv_cache)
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
        # MXFP8 Linear may already own an NZ allocation. A5 cannot clone an
        # internal-format slice; split a private ND view/copy before repacking.
        # Keep the source Linear's NZ buffer unchanged for native projections.
        if (
            getattr(self, "_kimi_c8_enabled", False)
            and quant_type is AscendW8A8MXFP8DynamicLinearMethod
            and fused_weight.device.type in ("npu", "privateuseone")
            and torch_npu.get_npu_format(fused_weight) == ACL_FORMAT_FRACTAL_NZ
        ):
            fused_weight = torch_npu.npu_format_cast(
                fused_weight, ACL_FORMAT_FRACTAL_ND, customize_dtype=torch_npu.float8_e4m3fn
            )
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
                weight_uq_qr = weight_uq_qr.view(
                    self.q_lora_rank,
                    self.num_heads_padded * self.qk_head_dim,
                )
                if weight_uk.shape[0] == self.num_heads:
                    weight_uk = F.pad(weight_uk, (0, 0, 0, 0, 0, self.head_padding))
                prolog_num_heads = self.num_heads_padded

        prepared = {
            "quant_type": quant_type,
            "weight_dq": torch_npu.npu_format_cast(
                fused_weight[..., : self.q_lora_rank].contiguous(), ACL_FORMAT_FRACTAL_NZ
            ),
            "weight_dkv_kr": torch_npu.npu_format_cast(
                fused_weight[..., self.q_lora_rank :].contiguous(), ACL_FORMAT_FRACTAL_NZ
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
                dequant_scale_w_dkv_kr=fused_scale[..., self.q_lora_rank :],
                dequant_scale_w_uq_qr=uq_scale,
            )
        elif quant_type is AscendW8A8MXFP8DynamicLinearMethod:
            fused_scale = self.fused_qkv_a_proj.weight_scale.transpose(0, 1)  # type: ignore[union-attr]
            fused_scale = fused_scale.reshape(-1, fused_scale.shape[1] * fused_scale.shape[2])
            uq_scale = self.q_proj.weight_scale.data.transpose(0, 1)  # type: ignore[union-attr]
            uq_scale = uq_scale.reshape(-1, uq_scale.shape[1] * uq_scale.shape[2])
            prepared.update(
                dequant_scale_w_dq=fused_scale[: self.q_lora_rank, ...],
                dequant_scale_w_dkv_kr=fused_scale[self.q_lora_rank :, ...],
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

    def _validate_context_prolog_v3_cache(self, kv_cache: tuple[torch.Tensor, torch.Tensor]) -> None:
        nope_cache, rope_cache = kv_cache
        if nope_cache.dim() != 4 or rope_cache.dim() != 4:
            raise RuntimeError(
                "PROLOG_V3 DSpark caches must be 4-D, got "
                f"nope={tuple(nope_cache.shape)} and rope={tuple(rope_cache.shape)}."
            )
        if self.num_kv_heads != 1 or nope_cache.shape[2] != 1 or rope_cache.shape[2] != 1:
            raise RuntimeError("PROLOG_V3 DSpark context writes require one KV head.")
        if nope_cache.shape[-1] != self.kv_lora_rank or rope_cache.shape[-1] != self.qk_rope_head_dim:
            raise RuntimeError(
                "PROLOG_V3 DSpark cache dimensions do not match MLA geometry: "
                f"nope={tuple(nope_cache.shape)}, rope={tuple(rope_cache.shape)}, "
                f"kv_lora_rank={self.kv_lora_rank}, rope_dim={self.qk_rope_head_dim}."
            )

        fused_dim = self.kv_lora_rank + self.qk_rope_head_dim
        same_storage = nope_cache.untyped_storage().data_ptr() == rope_cache.untyped_storage().data_ptr()
        token_interleaved = (
            same_storage
            and rope_cache.storage_offset() - nope_cache.storage_offset() == self.kv_lora_rank
            and nope_cache.stride(3) == rope_cache.stride(3) == 1
            and nope_cache.stride(2) == rope_cache.stride(2) == fused_dim
            and nope_cache.stride(1) == rope_cache.stride(1) == fused_dim
        )
        if token_interleaved:
            return

        # Component-major PROLOG_V3 caches accept a non-contiguous first axis,
        # but all trailing axes must remain dense.
        for name, cache in (("kv_cache", nope_cache), ("kr_cache", rope_cache)):
            if cache.stride(3) != 1:
                raise RuntimeError(f"PROLOG_V3 {name} must have a contiguous last axis.")
            if cache.stride(2) != cache.shape[3]:
                raise RuntimeError(f"PROLOG_V3 {name} must have a contiguous head axis.")
            if cache.stride(1) != cache.shape[2] * cache.stride(2):
                raise RuntimeError(f"PROLOG_V3 {name} must have a contiguous token axis.")

    def _validate_prolog_v3_cache(self, kv_cache: tuple[torch.Tensor, torch.Tensor]) -> bool:
        """Validate the two cache forms accepted by the PROLOG_V3 writer.

        A2/A3 use component-major views whose trailing axes are dense.  A5 may
        instead expose NoPE and RoPE as trailing slices of one token-fused
        FlashMLA page; the external reader's writer stages those interleaved
        slices through its dense workspace before scattering into history.
        """
        nope_cache, rope_cache = kv_cache
        if nope_cache.dim() != 4 or rope_cache.dim() != 4:
            raise RuntimeError(
                "PROLOG_V3 MLA caches must be 4-D, got "
                f"nope={tuple(nope_cache.shape)} and rope={tuple(rope_cache.shape)}."
            )
        if self.num_kv_heads != 1 or nope_cache.shape[2] != 1 or rope_cache.shape[2] != 1:
            raise RuntimeError("PROLOG_V3 MLA preprocessing requires one KV head.")
        if nope_cache.shape[-1] != self.kv_lora_rank or rope_cache.shape[-1] != self.qk_rope_head_dim:
            raise RuntimeError(
                "PROLOG_V3 MLA cache dimensions do not match MLA geometry: "
                f"nope={tuple(nope_cache.shape)}, rope={tuple(rope_cache.shape)}, "
                f"kv_lora_rank={self.kv_lora_rank}, rope_dim={self.qk_rope_head_dim}."
            )
        if nope_cache.shape[:2] != rope_cache.shape[:2] or nope_cache.stride(0) != rope_cache.stride(0):
            raise RuntimeError(
                "PROLOG_V3 MLA caches must share block geometry: "
                f"nope shape={tuple(nope_cache.shape)} stride={tuple(nope_cache.stride())}, "
                f"rope shape={tuple(rope_cache.shape)} stride={tuple(rope_cache.stride())}."
            )

        fused_dim = self.kv_lora_rank + self.qk_rope_head_dim
        same_storage = nope_cache.untyped_storage().data_ptr() == rope_cache.untyped_storage().data_ptr()
        fused_offset_gap = rope_cache.storage_offset() - nope_cache.storage_offset()
        token_interleaved = (
            same_storage
            and fused_offset_gap == self.kv_lora_rank
            and nope_cache.stride(3) == rope_cache.stride(3) == 1
            and nope_cache.stride(2) == rope_cache.stride(2) == fused_dim
            and nope_cache.stride(1) == rope_cache.stride(1) == fused_dim
        )
        if token_interleaved:
            return True

        self._validate_context_prolog_v3_cache(kv_cache)
        return True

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
            if not self._validate_prolog_v3_cache(kv_cache):
                return False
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
            kv_cache_quant_mode=1 if self.fa_quant_layer else 0,
            ckvkr_repo_mode=0,
            quant_scale_repo_mode=0,
            # PROLOG quantization tiles are independent of KV cache page size.
            tile_size=128,
            quant_scale_ckv=(
                (self.fak_descale_reciprocal if self.support_fp8_attention else self.quant_kscale[:, :1])
                if self.fa_quant_layer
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
            flash = attn_metadata.get_external_flashmla(self.flash_mla_layout)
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
            prolog_num_heads = self._prolog_v3_weights["num_heads"]
            decode_q_nope = decode_q_nope.view(num_decode_tokens, prolog_num_heads, self.kv_lora_rank)
            decode_q_pe = decode_q_pe.view(num_decode_tokens, prolog_num_heads, self.qk_rope_head_dim)
            if prolog_num_heads > self.num_heads:
                decode_q_nope = decode_q_nope[:, : self.num_heads]
                decode_q_pe = decode_q_pe[:, : self.num_heads]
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

        self._validate_prolog_v3_cache(kv_cache)
        buffers = self._flashmla_writer_buffers
        if buffers is None:
            self._prepare_flashmla_writer_buffers()
            buffers = self._flashmla_writer_buffers
        if buffers is None or buffers[2].numel() <= 0:
            raise RuntimeError("DSpark PROLOG_V3 context writer has no workspace.")
        capacity = buffers[2].numel()
        # Query outputs are intentionally ignored: DSpark only needs the
        # context KV side effect from the stride-aware writer. Context can be
        # longer than one scheduler batch, so write it in bounded chunks.
        for start in range(0, context_states.shape[0], capacity):
            end = min(start + capacity, context_states.shape[0])
            self._run_prolog_v3(
                context_states[start:end],
                cos[start:end],
                sin[start:end],
                kv_cache,
                slots[start:end],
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
    ):
        pcp_local_range = None
        if self.pcp_enabled:
            assert attn_metadata is not None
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
            if (
                cos is None
                or sin is None
                or not (kv_no_split.shape[0] == cos.shape[0] == sin.shape[0] == local_capacity)
            ):
                raise RuntimeError(
                    "PCP MLA KV input length mismatch: "
                    f"kv={kv_no_split.shape[0]}, "
                    f"cos={None if cos is None else cos.shape[0]}, "
                    f"sin={None if sin is None else sin.shape[0]}, "
                    f"expected={local_capacity}."
                )

            rank_slot_mappings = attn_metadata.slot_mapping.view(pcp_group.world_size, local_num_input_tokens)
            (kv_no_split, cos, sin), slots = _gather_prefill_cache_inputs(
                (kv_no_split, cos, sin),
                rank_slot_mappings[:, num_replicated_tokens:].flatten(),
                num_decode_tokens=0,
            )
            local_start = pcp_group.rank_in_group * local_capacity
            pcp_local_range = (local_start, local_start + attn_metadata.num_actual_tokens - num_replicated_tokens)

        if self.use_flashmla_pa_nz:
            if pcp_local_range is not None:
                raise RuntimeError("VLLM_ASCEND_ENABLE_PA_NZ=1 does not support PCP.")
            return self._exec_kv_no_rope_merged(kv_no_split, kv_cache, slots)
        if not self.use_mla_rope:
            k_pe, k_nope = self._exec_kv_no_rope(kv_no_split, kv_cache, slots)
        elif self._uses_strided_kv_adapter() and any(not cache.is_contiguous() for cache in kv_cache):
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
                    kv_no_split, kv_cache, slots, is_prefill=True, skip_padding_slots=self.pcp_enabled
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
        elif self.enable_kv_nz:
            nz_fmt_last_dim = 16
            k_nope = k_nope.view(
                -1, self.num_kv_heads, self.kv_lora_rank // nz_fmt_last_dim, block_size, nz_fmt_last_dim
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
            actual_seq_lengths = decode_meta.actual_seq_lengths_q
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
            if self.enable_kv_nz:
                # Input shape: [num_tokens, seq_len, num_heads, dim]
                input_layout = "BSND_NBSD"
                q_nope = q_nope.view(num_tokens, 1, self.num_heads, -1).contiguous()
                q_pe = q_pe.view(num_tokens, 1, self.num_heads, -1)
                if self.head_padding > 0:
                    q_pe = F.pad(q_pe, (0, 0, 0, self.head_padding), "constant", 0)
                    q_nope = F.pad(q_nope, (0, 0, 0, self.head_padding), "constant", 0)
            else:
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

        common_kwargs = {
            "num_query_heads": self.num_heads_padded,
            "num_key_value_heads": self.num_kv_heads,
            "input_layout": input_layout,
            "atten_mask": attn_mask,
            "sparse_mode": sparse_mode,
            "softmax_scale": self.scale,
            "block_table": decode_meta.block_table,
            "block_size": block_size,
            "actual_seq_qlen": actual_seq_lengths,
            "actual_seq_kvlen": decode_meta.seq_lens_list,
        }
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
        if _EXTRA_CTX.is_draft_model:
            if _EXTRA_CTX.is_draft_model_prefill:
                graph_params = get_draft_graph_prefill_params()
            else:
                graph_params = get_draft_graph_params()
        else:
            graph_params = get_graph_params()
        # Release subsequent layer prefetches at the decode attention boundary,
        # just as prefill and external FlashMLA do.
        record_attention_compute_start()
        if _EXTRA_CTX.capturing:
            stream = torch_npu.npu.current_stream()

            event = torch.npu.ExternalEvent()
            event.wait(stream)
            event.reset(stream)
            graph_params.events[num_tokens].append(event)

            workspace = graph_params.workspaces.get(num_tokens)
            attn_output = torch.empty(attn_output_shape, dtype=q_pe.dtype, device=q_pe.device)
            softmax_lse = torch.empty(num_tokens, dtype=q_pe.dtype, device=q_pe.device)
            attn_params = (
                weak_ref_tensors(q_nope),
                weak_ref_tensors(k_nope),
                weak_ref_tensors(q_pe),
                weak_ref_tensors(k_pe),
                self.num_heads_padded,
                self.num_kv_heads,
                input_layout,
                weak_ref_tensors(attn_mask) if attn_mask is not None else None,
                sparse_mode,
                self.scale,
                decode_meta.block_table,
                block_size,
                decode_meta.seq_lens_list,
                actual_seq_lengths,
                weak_ref_tensors(attn_output),
                weak_ref_tensors(softmax_lse),
            )
            if self.fa_quant_layer:
                attn_params = attn_params + (
                    weak_ref_tensors(dequant_scale_q_nope),
                    weak_ref_tensors(self.fak_descale_float),
                )  # type: ignore
            else:
                attn_params = attn_params + (None, None)  # type: ignore

            if workspace is None:
                workspace = torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(
                    q_nope, k_nope, k_nope, **common_kwargs
                )
                if _EXTRA_CTX.is_draft_model:
                    update_draft_graph_params_workspaces(num_tokens, workspace)
                else:
                    update_graph_params_workspaces(num_tokens, workspace)

            graph_params.attn_params[num_tokens].append(attn_params)

            torch.npu.graph_task_group_begin(stream)
            torch_npu.npu_fused_infer_attention_score_v2.out(
                q_nope, k_nope, k_nope, **common_kwargs, workspace=workspace, out=[attn_output, softmax_lse]
            )
            handle = torch.npu.graph_task_group_end(stream)
            graph_params.handles[num_tokens].append(handle)
        else:
            attn_output, _ = torch_npu.npu_fused_infer_attention_score_v2(q_nope, k_nope, k_nope, **common_kwargs)

        if fp8_token_major_output:
            return self._v_up_proj_fp8_batch_major(attn_output)
        if self.head_padding > 0:
            attn_output = attn_output[: self.num_heads]
        return self._v_up_proj(attn_output)

    def reorg_decode_q(self, decode_q_nope, decode_q_pe):
        if self.mlapo_num_heads > self.num_heads:
            decode_q_nope = decode_q_nope[:, : self.num_heads]
            decode_q_pe = decode_q_pe[:, : self.num_heads]
        return decode_q_nope, decode_q_pe

    @staticmethod
    def _copy_pa_nz_rows(
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_indices: torch.Tensor,
        dst_indices: torch.Tensor,
    ) -> None:
        """Copy PA_NZ rows using batch-precomputed tile indices."""
        rows = src_cache.view(-1, PA_NZ_TILE_WIDTH).index_select(0, src_indices)
        torch_npu.npu_scatter_nd_update_(
            dst_cache.view(-1, PA_NZ_TILE_WIDTH),
            dst_indices.view(-1, 1),
            rows,
        )

    def _forward_decode_flash_bf16(
        self,
        hidden_states: torch.Tensor,
        kv_cache: torch.Tensor | tuple[torch.Tensor],
        attn_metadata: M,
    ) -> torch.Tensor:
        """Decode through the current BF16 PA_NZ prolog and FlashMLA."""
        from vllm_ascend.ops.flash_mla_pa_nz import mla_prolog_no_rope  # noqa: PLC0415

        flash = attn_metadata.get_external_flashmla(self.flash_mla_layout)
        assert flash is not None
        assert self.q_a_layernorm is not None
        assert self.kv_a_layernorm is not None
        assert self.flash_weight_uq_qr is not None
        assert self.flash_weight_uk is not None
        assert self.flash_gamma_qa is not None
        assert self.flash_gamma_kva is not None
        num_decode_tokens = attn_metadata.num_decode_tokens
        merged_cache = kv_cache if isinstance(kv_cache, torch.Tensor) else kv_cache[0]
        block_size = merged_cache.shape[1]
        # The model hook normally starts this at step entry. Keep a local
        # fallback so a direct caller never consumes an uninitialized schedule.
        if flash.metadata_async and not flash.metadata_started:
            self.start_flash_mla_metadata(attn_metadata)
        if flash.block_columns is not None:
            valid_cols = (flash.cache_lens + block_size - 1) // block_size
            last_columns = (valid_cols - 1).clamp_min(0).to(torch.long)
            last_blocks = torch.gather(
                flash.block_table,
                1,
                last_columns[:, None],
            ).squeeze(1)
            stale = flash.block_columns[None, :] >= valid_cols[:, None]
            flash.block_table.copy_(torch.where(stale, last_blocks[:, None], flash.block_table))
        if flash.prolog_slots is not None:
            cache_indices = flash.prolog_slots[:num_decode_tokens].to(torch.int64)
        else:
            cache_indices = flash.slots[:num_decode_tokens].to(torch.int64).clamp_min(0)
        use_current_workspace = self.dcp_enabled and flash.current is not None
        if use_current_workspace:
            assert flash.current is not None
            if block_size != FLASHMLA_BLOCK_SIZE:
                raise ValueError(
                    f"PA_NZ DCP current-cache copy requires block size {FLASHMLA_BLOCK_SIZE}, got {block_size}"
                )
            # The DCP current chunk is replicated on every rank and is independent
            # of this rank's slot ownership. Write the prolog result directly to
            # the FlashMLA current cache at the same slots used by current
            # attention; invalid rows go to a scratch page outside block_table.
            current = flash.current
            assert flash.pa_nz_current_slots is not None
            current_slots = flash.pa_nz_current_slots[:num_decode_tokens]
            prolog_cache = current.cache
            prolog_slots = current_slots
        else:
            prolog_cache = merged_cache
            prolog_slots = cache_indices
        q, _, _ = mla_prolog_no_rope(
            hidden_states[:num_decode_tokens],
            self.weight_dq,
            self.flash_weight_uq_qr,
            self.flash_weight_uk,
            self.weight_dkv_kr,
            self.flash_gamma_qa,
            self.flash_gamma_kva,
            prolog_cache,
            prolog_slots,
            self.q_a_layernorm.variance_epsilon,
        )
        q = q.view(num_decode_tokens, self.num_heads, FLASHMLA_QK_DIM)
        self.wait_flash_mla_metadata(attn_metadata)
        if self.dcp_enabled:
            split_attention = getattr(self, "_forward_decode_split_attention", None)
            if split_attention is None:
                raise RuntimeError("PA_NZ DCP requires the DCP MLA implementation.")
            q_nope = q[..., : self.kv_lora_rank]
            q_pe = q[..., self.kv_lora_rank :]
            history_q_nope, history_q_pe = self.reorg_decode_q(q_nope, q_pe)
            current_k_nope = current_k_pe = None
            if use_current_workspace:
                assert flash.current is not None
                assert flash.pa_nz_history_slots is not None
                assert flash.pa_nz_copy_src_indices is not None
                assert flash.pa_nz_copy_dst_indices is not None
                # The prolog already populated the current cache. Copy its tile
                # rows directly into history for the next decode step.
                tile_rows = num_decode_tokens * PA_NZ_TILE_COUNT
                self._copy_pa_nz_rows(
                    flash.current.cache,
                    merged_cache,
                    flash.pa_nz_copy_src_indices[:tile_rows],
                    flash.pa_nz_copy_dst_indices[:tile_rows],
                )
            return split_attention(
                history_q_nope,
                history_q_pe,
                merged_cache,
                None,
                current_k_nope,
                current_k_pe,
                block_size,
                attn_metadata,
                current_kv_staged=use_current_workspace,
            )
        record_attention_compute_start()
        attn_output, _ = flash.adapter.attention(
            q,
            merged_cache,
            block_table=flash.block_table,
            cache_seqlens=flash.cache_lens,
            cu_seqlens_q=flash.cu,
            seqused_q=flash.used_q,
            metadata=flash.schedule,
            attn_mask=flash.attn_mask if flash.q_len > 1 else None,
            q_len=flash.q_len,
        )
        # PA_NZ FlashMLA returns NTD latent output. Keep the same V-up
        # projection contract as the PA_BBND adapter.
        return self._v_up_proj(attn_output)

    def _forward_external_flashmla(self, preprocessed, fused_cache, metadata):
        flash = metadata.get_external_flashmla(self.flash_mla_layout)
        assert flash is not None
        if not isinstance(fused_cache, torch.Tensor):
            raise RuntimeError(
                "External FlashMLA requires the original fused BBND cache; component-major tuples are invalid"
            )
        # Pack the separate NoPE (512) and RoPE (64) outputs into FlashMLA's
        # TND(576) query. The backend retains this buffer for captured capacities
        # so replay reuses its address.
        flash.query[..., : self.kv_lora_rank].copy_(preprocessed.ql_nope)
        flash.query[..., self.kv_lora_rank :].copy_(preprocessed.q_pe)
        if flash.metadata_async and not flash.metadata_started:
            self.start_flash_mla_metadata(metadata)
        self.wait_flash_mla_metadata(metadata)
        record_attention_compute_start()
        latent, _ = flash.adapter.attention(
            flash.query,
            fused_cache,
            block_table=flash.block_table,
            cache_seqlens=flash.cache_lens,
            cu_seqlens_q=flash.cu,
            seqused_q=flash.used_q,
            metadata=flash.schedule,
            attn_mask=flash.attn_mask,
        )
        return self._v_up_proj(latent)

    def mla_preprocess_only_decode(self, hidden_states, kv_cache, attn_metadata):
        from cann_ops_transformer import mla_prolog  # type: ignore[import-not-found,import-untyped]  # noqa: PLC0415

        bsz = attn_metadata.num_decode_tokens
        history_slots = attn_metadata.slot_mapping[:bsz]
        layout_flash = attn_metadata.get_external_flashmla(self.flash_mla_layout)
        if layout_flash is not None and layout_flash.metadata_async and not layout_flash.metadata_started:
            self.start_flash_mla_metadata(attn_metadata)
        flash_mlapo = layout_flash is not None
        if flash_mlapo:
            history_slots = layout_flash.slots[:bsz]
        return_current_kv = self._decode_requires_current_kv(attn_metadata)
        scatter_history = return_current_kv or flash_mlapo
        if return_current_kv or (flash_mlapo and self.dcp_enabled):
            # DCP current rows are staged outside the paged history cache, so take
            # them from the existing prolog cache outputs and scatters this rank's
            # own rows into the paged cache, which the single FlashMLA call then
            # reads at the end of its local range.
            assert self._dcp_current_kv_buffers is not None
            current_nope_cache, current_pe_cache, current_indices = self._dcp_current_kv_buffers
            assert bsz <= current_indices.numel()
            block_size = current_nope_cache.shape[1]
            num_blocks = cdiv(bsz, block_size)
            current_nope_cache = current_nope_cache[:num_blocks]
            current_pe_cache = current_pe_cache[:num_blocks]
            decode_k_nope, decode_k_pe = current_nope_cache, current_pe_cache
            cache_index = current_indices[:bsz]
        elif flash_mlapo:
            # Token-fused views have stride 576 along tokens, which MLAPO does
            # not accept. Only stage current rows; never materialize history.
            writer_cache, cache_index, staged = self._prolog_v3_writer_workspace(bsz, kv_cache, history_slots)
            assert staged
            decode_k_nope, decode_k_pe = writer_cache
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
            cache_mode = "PA_NZ" if (self.fa_quant_layer or self.enable_kv_nz) else "PA_BSND"
            weight_quant_mode = 2
            # v3 full-quant uses a per-tensor kv scale; quant_kscale is one scalar
            # broadcast to (1, Hckv), so slice out the single per-tensor value.
            quant_scale_ckv = self.quant_kscale[:, :1] if self.fa_quant_layer else None

        norm_kwargs = {}
        if flash_mlapo:
            assert self.q_a_layernorm is not None
            assert self.kv_a_layernorm is not None
            norm_kwargs = {
                "rmsnorm_epsilon_cq": self.q_a_layernorm.variance_epsilon,
                "rmsnorm_epsilon_ckv": self.kv_a_layernorm.variance_epsilon,
            }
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
            **norm_kwargs,
        )

        decode_q_nope = decode_q_nope.view(bsz, self.mlapo_num_heads, self.kv_lora_rank)
        decode_q_pe = decode_q_pe.view(bsz, self.mlapo_num_heads, -1)
        if flash_mlapo:
            # Native MLAPO pads weight heads; FlashMLA and DCP use real heads.
            decode_q_nope = decode_q_nope[:, : self.num_heads]
            decode_q_pe = decode_q_pe[:, : self.num_heads]

        decode_q_nope, decode_q_pe = self.reorg_decode_q(decode_q_nope, decode_q_pe)
        current_k_nope = current_k_pe = None
        if scatter_history:
            written_k_nope = decode_k_nope.flatten(0, 1)[:bsz]
            written_k_pe = decode_k_pe.flatten(0, 1)[:bsz]
            DeviceOperator.reshape_and_cache(
                key=written_k_nope,
                value=written_k_pe,
                key_cache=kv_cache[0],
                value_cache=kv_cache[1],
                slot_mapping=history_slots,
            )
            decode_k_nope, decode_k_pe = kv_cache[0], kv_cache[1]
            if return_current_kv:
                current_k_nope, current_k_pe = written_k_nope, written_k_pe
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
        if self.pcp_enabled:
            prefill_metadata = attn_metadata.prefill
            assert prefill_metadata is not None
            local_num_input_tokens = prefill_metadata.pcp_local_num_input_tokens
            assert local_num_input_tokens is not None, "PCP MLA metadata must be finalized before execution."
            # Keep the PCP-padded prefill length so every rank processes the
            # same number of KV tokens; exec_kv_prefill trims gathered outputs.
            return local_num_input_tokens - attn_metadata.num_decode_tokens
        return attn_metadata.num_actual_tokens - attn_metadata.num_decode_tokens

    def mla_preprocess_prefill(
        self,
        q_c,
        kv_no_split,
        kv_cache,
        attn_metadata,
        written_kv=None,
        skip_kv_b_proj: bool = False,
    ):
        """``written_kv`` holds normalized (k_pe, k_nope) of every local token
        when the caller has already written this step's KV cache."""
        num_decode_tokens = attn_metadata.num_decode_tokens
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_actual_prefill_tokens = num_actual_tokens - num_decode_tokens
        num_prefill_kv_tokens = self._get_num_prefill_kv_tokens(attn_metadata)
        prefill_kv_no_split = kv_no_split[num_decode_tokens : num_decode_tokens + num_prefill_kv_tokens]
        prefill_q_c = q_c[num_decode_tokens:num_actual_tokens]
        prefill_q = self.q_proj(prefill_q_c)[0].view(-1, self.num_heads, self.qk_head_dim)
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
        if skip_kv_b_proj:
            return PrefillMLAPreprocessResult(prefill_q_nope, prefill_q_pe)
        prefill_k_nope, prefill_value = (
            self.kv_b_proj(prefill_k_c_normed)[0]
            .view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        )
        prefill_k_pe = prefill_k_pe.view(prefill_q_c.shape[0], self.num_kv_heads, self.qk_rope_head_dim)
        prefill_k_pe = prefill_k_pe.expand((*prefill_k_nope.shape[:-1], -1))
        return PrefillMLAPreprocessResult(prefill_q_nope, prefill_q_pe, prefill_k_nope, prefill_k_pe, prefill_value)

    def mla_preprocess_decode(self, q_c, kv_no_split, kv_cache, attn_metadata, written_kv=None):
        """``written_kv`` holds normalized (k_pe, k_nope) of every local token
        when the caller has already written this step's KV cache."""
        num_decode_tokens = attn_metadata.num_decode_tokens
        decode_q_c = q_c[:num_decode_tokens]
        cos = attn_metadata.decode.cos
        sin = attn_metadata.decode.sin
        decode_ql_nope, decode_q_pe = self._q_proj_and_k_up_proj(decode_q_c)
        decode_ql_nope, decode_q_pe = self.reorg_decode_q(
            decode_ql_nope,
            decode_q_pe,
        )
        decode_q_pe = self.rope_single(decode_q_pe, cos, sin)
        dequant_scale_q_nope = None
        if self.fa_quant_layer and self.support_fp8_attention:
            decode_ql_nope, dequant_scale_q_nope = torch_npu.npu_dynamic_quant(
                decode_ql_nope, dst_type=torch.float8_e4m3fn
            )
            decode_q_pe = (decode_q_pe / dequant_scale_q_nope.unsqueeze(-1) / self.fak_descale_float).to(torch.bfloat16)
        decode_slots = attn_metadata.slot_mapping[:num_decode_tokens:1]
        layout_flash = attn_metadata.get_external_flashmla(self.flash_mla_layout)
        if layout_flash is not None:
            decode_slots = layout_flash.slots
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
        if self.fused_qkv_a_proj is not None:
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            q_c, kv_no_split = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            q_c = self.q_a_layernorm(q_c)  # type: ignore[misc]
            kv_no_split = kv_no_split.contiguous()
        else:
            q_c = hidden_states
            kv_no_split = self.kv_a_proj_with_mqa(hidden_states)[0]  # type: ignore[misc]

        decode_preprocess_res = None
        prefill_preprocess_res = None
        # Sharded decode writes other ranks' KV even without local queries.
        should_write_kv_cache = has_decode or has_prefill or self.is_pcp_decode_sharded
        # Keep Q/KV projections above overlapped with connector loads. Short
        # prefills can be classified as decode and still need this layer's KV.
        wait_for_kv_layer_from_connector(layer_name)
        if self.layerwise_kv_cache_hook is not None and should_write_kv_cache:
            # Q/KV projections above overlap the full-layer KV cache broadcast.
            # Wait for the broadcast before reading or updating the cache.
            self.layerwise_kv_cache_hook.wait_for_layer(layer_name)
        written_kv = None
        if self.is_pcp_decode_sharded:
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
            decode_preprocess_res = self.mla_preprocess_decode(q_c, kv_no_split, kv_cache, attn_metadata, written_kv)
        # Preprocess for prefill tokens
        if has_prefill:
            prefill_preprocess_res = self.mla_preprocess_prefill(q_c, kv_no_split, kv_cache, attn_metadata, written_kv)
        # Let the connector record any sync primitive it needs once the paged KV
        # cache for this layer has been written. No-op for connectors that don't
        # implement on_kv_cache_written; the decision to actually transfer is made
        # by the connector/scheduler, not here.
        notify_kv_cache_written(layer_name)
        return decode_preprocess_res, prefill_preprocess_res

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
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        num_actual_tokens = self.get_num_actual_tokens(attn_metadata)
        assert (
            attn_metadata.num_decodes is not None
            and attn_metadata.num_prefills is not None
            and attn_metadata.num_decode_tokens is not None
        )

        num_decode_tokens = attn_metadata.num_decode_tokens
        if getattr(self, "kimi_c8_static_fp8", False):
            return self._forward_kimi_c8(layer_name, hidden_states, kv_cache, attn_metadata, output)
        if isinstance(kv_cache, tuple) and len(kv_cache) == 1:
            kv_cache = kv_cache[0]
        # The runner stores a fused MLA cache as one tensor, while the legacy
        # MLA implementation still expects separate NoPE/RoPE logical tensors.
        # Split it here as zero-copy views. The PA_NZ path keeps the merged
        # tensor because the 0.27 prolog/FlashMLA operators own the tile order.
        fused_mla_cache = isinstance(kv_cache, torch.Tensor)
        external_flash_cache = kv_cache if fused_mla_cache else None
        if isinstance(kv_cache, torch.Tensor) and not self.use_flashmla_pa_nz:
            kv_cache = (
                kv_cache[..., : self.kv_lora_rank],
                kv_cache[..., self.kv_lora_rank :],
            )

        # Inputs and outputs may be padded for CUDA graphs
        output_padded = output
        o_proj_input_shape = (_EXTRA_CTX.num_tokens, self.num_heads * self.v_head_dim)
        o_proj_input = torch.zeros(o_proj_input_shape, dtype=hidden_states.dtype, device=hidden_states.device)

        # DCP decode defers the gate to the output boundary so the prolog and
        # FlashMLA never share cube cores with it; everything else forks here.
        self._stage_gate(hidden_states, defer=self.dcp_enabled and num_decode_tokens > 0)

        # MLA Preprocess
        decode_requires_current_kv = self._decode_requires_current_kv(attn_metadata)
        prefill_requires_current_kv = self._prefill_requires_current_kv(attn_metadata)
        dcp_current_kv_buffers = getattr(self, "_dcp_current_kv_buffers", None)
        dcp_prefill_current_kv_buffers = getattr(self, "_dcp_prefill_current_kv_buffers", None)
        num_prefill_tokens = max(num_actual_tokens - num_decode_tokens, 0)
        use_prolog_v3_strided_cache = (
            self._cache_requires_prolog_v3_writer(kv_cache)
            and not self.pcp_enabled
            and not self.is_pcp_decode_sharded
            and (not decode_requires_current_kv or self.dcp_enabled)
            and (not prefill_requires_current_kv or self.dcp_enabled)
            and (
                not self.dcp_enabled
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
            and not self.enable_kv_nz
            and attn_metadata.num_decode_tokens > 0
        )
        if self.use_flashmla_pa_nz:
            if num_decode_tokens > 0:
                o_proj_input[:num_decode_tokens] = self._forward_decode_flash_bf16(
                    hidden_states, kv_cache, attn_metadata
                )
            if attn_metadata.num_prefills > 0:
                assert self.fused_qkv_a_proj is not None
                assert self.q_a_layernorm is not None
                qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
                q_c, kv_no_split = qkv_lora.split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
                q_c = self.q_a_layernorm(q_c)
                kv_no_split = kv_no_split.contiguous()
                prefill_res = self.mla_preprocess_prefill(
                    q_c,
                    kv_no_split,
                    kv_cache,
                    attn_metadata,
                    skip_kv_b_proj=True,
                )
                o_proj_input[num_decode_tokens:num_actual_tokens] = self._forward_prefill(
                    prefill_res.q_nope,
                    prefill_res.q_pe,
                    prefill_res.k_nope,
                    prefill_res.k_pe,
                    prefill_res.value,
                    kv_cache,
                    attn_metadata,
                )
            decode_preprocess_res = None
            prefill_preprocess_res = None
        elif use_prolog_v3_strided_cache:
            decode_preprocess_res, prefill_preprocess_res = self.mla_preprocess_prolog_v3(
                hidden_states, kv_cache, attn_metadata
            )
        elif self._uses_strided_kv_adapter() and any(not cache.is_contiguous() for cache in kv_cache):
            decode_preprocess_res, prefill_preprocess_res = self._mla_preprocess(
                layer_name, hidden_states, kv_cache, attn_metadata
            )
        elif (
            (self.fa_quant_layer or self.enable_mlapo)
            and (not fused_mla_cache or self._can_use_flashmla_mlapo(kv_cache, attn_metadata))
            and (not decode_requires_current_kv or can_use_dcp_prolog)
            # The fused prolog writes only local KV, while sharded decode must gather it.
            and not self.is_pcp_decode_sharded
            and attn_metadata.num_decode_tokens <= MLAPO_MAX_SUPPORTED_TOKENS
            and attn_metadata.num_prefills == 0
        ):
            wait_for_kv_layer_from_connector(layer_name)
            if self.layerwise_kv_cache_hook is not None:
                self.layerwise_kv_cache_hook.wait_for_layer(layer_name)
            decode_preprocess_res, prefill_preprocess_res = self.mla_preprocess_only_decode(
                hidden_states, kv_cache, attn_metadata
            )
        else:
            decode_preprocess_res, prefill_preprocess_res = self._mla_preprocess(
                layer_name, hidden_states, kv_cache, attn_metadata
            )
        if decode_preprocess_res is not None:
            # MLA Preprocess for decoding
            if attn_metadata.get_external_flashmla(self.flash_mla_layout) is not None:
                output_decode = self._forward_external_flashmla(
                    decode_preprocess_res, external_flash_cache, attn_metadata
                )
            else:
                output_decode = self._forward_decode(decode_preprocess_res, kv_cache[0].shape[1], attn_metadata)

            o_proj_input[:num_decode_tokens] = output_decode

        # Fallback for decode paths that never reached the DCP output boundary.
        self._late_fork_gate()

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
        if self._gate is not None:
            self._join_gate()
            flash_attention_gate(o_proj_input, self._gate)
            # Drop the reference: a padded prefill gate can be large and the
            # next step's fork replaces it anyway.
            self._gate = None
        # O proj
        output[...] = self.o_proj(o_proj_input, is_prefill=prefill_preprocess_res is not None)[0]

        del o_proj_input
        connector_cache = [kv_cache] if isinstance(kv_cache, torch.Tensor) else list(kv_cache)
        maybe_save_kv_layer_to_connector(layer_name, connector_cache)
        return output_padded


def all_mla_use_flashmla(model: torch.nn.Module) -> bool:
    """Return whether a loaded model has MLA layers and all select FlashMLA."""
    mla_impls = [layer.impl for layer in model.modules() if isinstance(getattr(layer, "impl", None), AscendMLAImpl)]
    return bool(mla_impls) and all(getattr(impl, "use_flashmla", False) for impl in mla_impls)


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
