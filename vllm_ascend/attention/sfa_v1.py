from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, TypeVar

import torch
import torch_npu
from torch import nn
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pcp_group, get_tensor_model_parallel_world_size, get_tp_group
from vllm.distributed.parallel_state import get_dcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.attention.mla_attention import MLAAttention, MLACommonMetadataBuilder
from vllm.model_executor.utils import replace_parameter
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size, kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import (
    AttentionBackend,  # type: ignore
    AttentionCGSupport,
    AttentionMetadataBuilder,
    MLAAttentionImpl,
    max_decode_query_len,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.common_cp import (
    get_pcp_num_replicated_tokens,
)
from vllm_ascend.attention.dsa_attn_kv_plan import write_dsa_cache
from vllm_ascend.attention.indexer import (
    INDEXER_K_CACHE_SLOT,
    INDEXER_SCALE_CACHE_SLOT,
    AscendSFAIndexerCache,
)
from vllm_ascend.attention.mega_dsa import prepare_mega_dsa
from vllm_ascend.attention.sparse_flash_mla import (
    HIF8_QUANT_MODE,
    SMLA_QUANT_METADATA_SIZE,
    _get_sparse_flash_mla_ops,
    quant_sparse_flash_mla,
    quant_sparse_flash_mla_metadata,
    sparse_flash_mla_metadata,
)
from vllm_ascend.attention.utils import (
    MLAPO_MAX_SUPPORTED_TOKENS,
    SFA_QSFA_TILE_SIZE,
    AscendCommonAttentionMetadata,
    KVCacheRuntimeShapes,
    PreprocessType,
    ascend_chunked_prefill_workspace_size,
    get_sfa_qsfa_packed_head_dim,
    get_tq_fused_slot_bytes,
    get_tq_packed_bytes,
    has_requests_to_run_as_prefill,
    maybe_save_kv_layer_to_connector,
    notify_kv_cache_written,
    split_decodes_and_prefills,
    trans_rope_weight,
    transdata,
    uses_pcp_sharded_layout,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.device.device_config import is_950
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    attention_transfer_window,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    OFFLOAD_K_CACHE_NPU_INDEX,
    OFFLOAD_KV_CACHE_TUPLE_LEN,
    OFFLOAD_V_CACHE_NPU_INDEX,
)
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.ops.linear import AscendRowParallelLinear
from vllm_ascend.ops.linear_op import OProjRowParallelOp
from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla
from vllm_ascend.ops.triton.flash_attention_output import flash_attention_gate, register_flash_attention_gate_warmup
from vllm_ascend.ops.triton.pcp_kv_cache import copy_pcp_kv_cache
from vllm_ascend.quantization.methods import (
    AscendW8A8DynamicLinearMethod,
    AscendW8A8LinearMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import TURBOQUANT_CACHE_DTYPE
from vllm_ascend.quantization.methods.kv_cache.turboquant.latent import TurboQuantLatent
from vllm_ascend.quantization.nz import mxfp8_nz
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    dispose_layer,
    enable_pcp_o_proj_weight_sharding,
    enable_sfa_dcp_replicated_indexer,
    enable_sp,
    ensure_nd_weight,
    is_mtp_layer,
    is_rl_weight_update_enabled,
    maybe_trans_nz,
)
from vllm_ascend.weight_switch import ParallelOProjection, WeightSwitchConfig

# NoPE sparse MLA operator helpers.
SMLA_METADATA_SIZE = 2048
SMLA_LEGACY_METADATA_SIZE = 1024
_OPTC_PRE_DSA_STREAMS: dict[torch.device, torch.npu.Stream] = {}


def _extract_mxfp8_nk(layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract logical ND [N, K] FP8 weight and [N, K//64, 2] E8M0 scale regardless of NZ layout."""
    nz_kwargs = mxfp8_nz().cast_kwargs()
    if getattr(layer, "_mxfp8_nk_nz_t_layout", False):
        w_nk = torch_npu.npu_format_cast(layer._mxfp8_weight_buf, ACL_FORMAT_FRACTAL_ND, **nz_kwargs)
        sc_nk = layer._mxfp8_scale_buf
        if getattr(layer, "_mxfp8_gmm_nz_layout", False):
            w_nk = w_nk.squeeze(0)
            sc_nk = sc_nk.squeeze(0)
        return w_nk.contiguous(), sc_nk.contiguous()
    w_kn = torch_npu.npu_format_cast(layer.weight.data, ACL_FORMAT_FRACTAL_ND, **nz_kwargs)
    sc_kn = layer.weight_scale.data
    if w_kn.ndim == 3:
        w_kn = w_kn.squeeze(0)
        sc_kn = sc_kn.squeeze(0)
    return w_kn.transpose(0, 1).contiguous(), sc_kn.transpose(0, 1).contiguous()


# GLM5Next's SFA path carries no learnable attention sink, but SparseFlashMla
# still requires a per-head float32 sinks tensor. This is the placeholder value
# the path has always used; whether -inf is the correct "no sink" value is a
# separate question, tracked outside this change.
SMLA_DEFAULT_SINK_VALUE = 1.0
# TQ4 is a quantization type of the KV-quant sparse flash attention operator
# (key_quant_mode=value_quant_mode=3, 386-byte KV slot), not a separate operator.
TQ_QUANT_MODE = 3
TQ_TILE_SIZE = 128
SFA_NOPE_PROLOG_SUPPORTED_DIMS = ((256, 512, 1536), (256, 512, 2048))


def generate_smla_plan(metadata, num_heads, head_dim, topk, cu_seqlens_q, topk_length, *, hif8=False):
    """Derive the operator's core-split plan for one specific set of inputs.

    ``cu_seqlens_q`` and ``topk_length`` have to be the very tensors the
    operator call will receive: the plan tells the kernel how many query rows to
    walk and how far into each row's indices to go, so a plan built over
    different ones makes it index past what it was handed. The metadata
    interface enforces the second half of that itself - with ori_mask_mode 0 and
    a non-zero ori_topk it rejects an absent ori_topk_length.
    """
    kwargs = dict(
        num_heads_q=num_heads,
        num_heads_kv=1,
        head_dim=head_dim,
        cu_seqlens_q=cu_seqlens_q,
        seqused_ori_kv=metadata.seq_lens,
        ori_topk_length=topk_length,
        batch_size=metadata.seq_lens.numel(),
        # These are scheduler CPU scalars. Passing device max() results here
        # would force a host synchronization for each metadata build.
        max_seqlen_q=metadata.max_query_len,
        max_seqlen_ori_kv=metadata.max_seq_len,
        max_seqlen_cmp_kv=0,
        ori_topk=topk,
        cmp_topk=0,
        cmp_ratio=1,
        # No Mask, which is what the sparse ori_kv scenario asks for: the
        # selected indices are themselves the mask, since the indexer only ever
        # offers causally valid tokens. Anything other than 0 also makes the
        # kernel skip its softmax initialisation whenever no sequence has a
        # query longer than its KV - which is every ordinary decode step - and
        # a sparse gather does not write every accumulator slot, so the skipped
        # rows keep whatever the previous step left in them.
        ori_mask_mode=0,
        # Required to be 0 while cmp_kv is absent.
        cmp_mask_mode=0,
        # Only ori_mask_mode 4 may carry a bounded window on this product line.
        ori_win_left=-1,
        ori_win_right=-1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=False,
    )
    if hif8:
        return quant_sparse_flash_mla_metadata(quant_mode=HIF8_QUANT_MODE, **kwargs)
    return sparse_flash_mla_metadata(device=str(metadata.seq_lens.device), **kwargs)


def build_smla_metadata(metadata, buffer, num_heads, head_dim, topk, cu_seqlens_q, topk_length, *, hif8=False):
    generated = generate_smla_plan(metadata, num_heads, head_dim, topk, cu_seqlens_q, topk_length, hif8=hif8)
    size = generated.numel()
    if size not in (SMLA_LEGACY_METADATA_SIZE, SMLA_METADATA_SIZE):
        raise ValueError(f"Sparse MLA plan has an unsupported size of {size} int32 values.")
    # Match the native plan shape and keep its address stable across ACL Graph replays.
    plan = buffer if size == buffer.numel() else buffer[:size]
    plan.copy_(generated)
    return plan


def _view_cache_as_operator_pages(cache: torch.Tensor, block_size: int) -> torch.Tensor:
    """Expose oversized contiguous storage pages at operator block granularity."""
    storage_block_size = cache.shape[1]
    if storage_block_size == block_size:
        return cache
    if storage_block_size % block_size:
        raise ValueError(
            f"Sparse MLA storage block size {storage_block_size} is not divisible by operator block size {block_size}."
        )
    try:
        return cache.view(-1, block_size, *cache.shape[2:])
    except RuntimeError as err:
        raise ValueError("Sparse MLA oversized storage pages must support a zero-copy operator-page view.") from err


def sparse_mla(query, cache, indices, metadata, scale, *, hif8_scales=None):
    """Attend to original latent KV, using the platform's NoPE operator."""
    cache = _view_cache_as_operator_pages(cache, metadata.block_size)
    hif8 = hif8_scales is not None
    if hif8 and metadata.smla_metadata is None:
        raise RuntimeError("HIF8 sparse MLA requires a QuantSparseFlashMla metadata buffer.")
    if metadata.smla_metadata is not None:
        # The A5 DMA merges adjacent columns. Preserve the selected set while
        # sorting token positions and moving invalid padding to the end.
        sentinel = torch.iinfo(torch.int32).max
        sorted_indices = torch.where(indices >= 0, indices, sentinel).sort(dim=-1).values
        sorted_indices = torch.where(sorted_indices == sentinel, -1, sorted_indices)
        if metadata.smla_sinks is None:
            raise RuntimeError("Sparse MLA requires persistent sinks owned by SparseMLAMetadataState.")
        # MTP and shared indexers can reuse selections while positions advance.
        # Count the actual left-aligned prefix on every call, including target
        # FULL graphs whose query shape still matches the metadata capacity.
        topk_length = metadata.smla_topk_length[: query.shape[0]]
        metadata.smla_topk_length.zero_()
        # The builder refreshes this persistent mask outside graph capture.
        # A Python token count used here would freeze at the captured batch size.
        valid = metadata.smla_valid_mask[: query.shape[0]]
        topk_length.copy_((sorted_indices >= 0).sum(dim=-1, dtype=torch.int32).masked_fill(~valid, 0))
        cu_seqlens_q = metadata.query_start_loc
        if query.shape[0] != metadata.smla_topk_length.shape[0]:
            # Eager and piecewise execution trim graph-padding query rows.
            cu_seqlens_q = cu_seqlens_q.clamp(max=query.shape[0])
        plan = build_smla_metadata(
            metadata,
            metadata.smla_metadata,
            query.shape[1],
            query.shape[2],
            sorted_indices.shape[-1],
            cu_seqlens_q,
            topk_length,
            hif8=hif8,
        )
        # SFA supplies its own sparse mask. The DSA adapter strips decode indices.
        attention_op, _ = _get_sparse_flash_mla_ops()
        quant_kwargs = {}
        if hif8:
            q_scale_reciprocal, q_descale, kv_descale = hif8_scales
            query = _hif8_quantize(query, q_scale_reciprocal)
            attention_op = quant_sparse_flash_mla
            quant_kwargs = {"q_descale": q_descale, "ori_kv_descale": kv_descale}
        result = attention_op(
            query.contiguous(),
            ori_kv=cache,
            ori_sparse_indices=sorted_indices,
            ori_block_table=metadata.block_table,
            cu_seqlens_q=cu_seqlens_q,
            seqused_ori_kv=metadata.seq_lens,
            ori_topk_length=topk_length,
            sinks=metadata.smla_sinks,
            metadata=plan,
            softmax_scale=scale,
            cmp_ratio=1,
            # Must match the mode the plan above was generated with.
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="TND",
            layout_kv="PA_BBND",
            topk_value_mode=1,
            return_softmax_lse=False,
            **quant_kwargs,
        )
    else:
        result = torch.ops._C_ascend.npu_sparse_flash_attention(
            query=query.contiguous(),
            key=cache,
            value=cache,
            sparse_indices=indices,
            scale_value=scale,
            sparse_block_size=1,
            block_table=metadata.block_table,
            actual_seq_lengths_query=metadata.query_start_loc[1:].to(torch.int32),
            actual_seq_lengths_kv=metadata.seq_lens.to(torch.int32),
            query_rope=None,
            key_rope=None,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
        )
    return result[0]


def _hif8_quantize(x: torch.Tensor, scale_reciprocal: torch.Tensor) -> torch.Tensor:
    # Multiply by the reciprocal of the ModelSlim descale. TorchNPU returns
    # HIFLOAT8 as raw uint8 bytes, which are also the cache storage format.
    # aclnnAscendQuantV3 requires the scale dtype to match x for HIFLOAT8
    # output (bf16 x + fp32 scale is rejected with EZ0021), so cast here.
    return torch_npu.npu_quantize(x.contiguous(), scale_reciprocal.to(x.dtype), None, torch_npu.hifloat8, -1, False)


class SparseMLAMetadataState:
    """Persistent operator buffers for NoPE within the shared SFA builder.

    Sparse MLA fills lengths and the plan after receiving selected indices.
    Pool construction and scoring remain outside operator dispatch.
    """

    def __init__(self, kv_cache_spec, vllm_config, device, kernel_block_size: int, num_heads=None):
        block_size = kv_cache_spec.block_size
        if block_size <= 0 or block_size % kernel_block_size:
            raise ValueError("Sparse MLA block size must be a positive multiple of the SFA kernel block size.")
        self.split = block_size // kernel_block_size
        self.use_smla = get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED
        if self.use_smla:
            config = get_ascend_config()
            self.use_smla = not (config.enable_sparse_sfa_c8 or config.enable_sparse_sfa_turboquant)
        self.block_size = kernel_block_size
        self.table_stride = 1
        cache_block_size = vllm_config.cache_config.block_size
        expand_factor = max(cache_block_size // kernel_block_size, 1)
        table_width = cdiv(vllm_config.model_config.max_model_len, cache_block_size) * expand_factor
        capture_sizes = vllm_config.compilation_config.cudagraph_capture_sizes or []
        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            # PCP represents each prefill with two rank-local request chunks.
            max_num_reqs *= 2
        table_rows = max([max_num_reqs + 1, *capture_sizes])
        self.block_table_buffer = torch.empty(table_rows, table_width, dtype=torch.int32, device=device)
        if self.use_smla:
            config = vllm_config.model_config.hf_text_config
            self.num_heads = (
                config.num_attention_heads // vllm_config.parallel_config.tensor_parallel_size
                if num_heads is None
                else num_heads
            )
            hif8 = getattr(kv_cache_spec, "cache_sparse_sfa_hif8", False)
            self.metadata_buffer = torch.empty(
                SMLA_QUANT_METADATA_SIZE if hif8 else SMLA_METADATA_SIZE,
                dtype=torch.int32,
                device=device,
            )
            self.length_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                1,
                dtype=torch.int32,
                device=device,
            )
            self.valid_mask_buffer = torch.empty_like(self.length_buffer, dtype=torch.bool)
            # ACL Graph replay reads the addresses captured on the first run,
            # so every tensor the operator consumes has to outlive the capture.
            # Allocate the sinks once here, next to the other persistent
            # operator buffers, and keep it for this state's lifetime.
            self.sinks = torch.full(
                (self.num_heads,),
                SMLA_DEFAULT_SINK_VALUE,
                dtype=torch.float32,
                device=device,
            )

    def prepare(self, metadata):
        expanded = metadata.block_table
        if expanded.shape[1] % self.split:
            raise ValueError("Sparse MLA received a partially expanded SFA block table.")
        width = expanded.shape[1] // self.table_stride
        if width > self.block_table_buffer.shape[1]:
            raise ValueError("Sparse MLA block table exceeds its persistent buffer.")
        table = self.block_table_buffer[: expanded.shape[0], :width]
        if self.table_stride == 1:
            table.copy_(expanded)
        else:
            torch.div(expanded[:, :: self.table_stride], self.table_stride, rounding_mode="floor", out=table)
        metadata.block_table = table
        metadata.block_size = self.block_size
        if self.use_smla:
            positions = metadata.positions
            if positions.numel() > self.length_buffer.shape[0]:
                raise ValueError("Sparse MLA token count exceeds its persistent top-k buffer.")
            mask = self.valid_mask_buffer[: positions.numel()]
            mask.fill_(True)
            if metadata.num_actual_tokens < positions.numel():
                mask[metadata.num_actual_tokens :].zero_()
            metadata.smla_valid_mask = mask
            metadata.smla_topk_length = self.length_buffer[: positions.numel()]
            metadata.smla_metadata = self.metadata_buffer
            metadata.smla_sinks = self.sinks
        return metadata


# npu_transpose_batchmatmul rejects operand dimensions >= 65536
TRANSPOSE_BMM_MAX_SUPPORTED_DIM = 65536


def _get_indexer_types(configs: tuple[Any, ...]) -> Any | None:
    for config in configs:
        if config is None:
            continue
        indexer_types = getattr(config, "indexer_types", None)
        if indexer_types is not None:
            return indexer_types
    return None


def _has_shared_indexer_layers(configs: tuple[Any, ...]) -> bool:
    indexer_types = _get_indexer_types(configs)
    if indexer_types is None:
        return False
    return any(isinstance(indexer_type, str) and indexer_type.lower() == "shared" for indexer_type in indexer_types)


def _get_config_bool(configs: tuple[Any, ...], attr: str) -> bool:
    for config in configs:
        if config is not None and hasattr(config, attr):
            return bool(getattr(config, attr))
    return False


class AscendSFABackend(AttentionBackend):
    accept_output_buffer: bool = True
    # Current Ascend SFA preprocess and attention kernels require each main
    # cache component (NoPE / RoPE, or packed rows) to stay contiguous across
    # blocks within its layer slice.
    uses_contiguous_cache_components: ClassVar[bool] = True

    @staticmethod
    def wrap_kv_cache_views(components: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        return tuple(components)

    @staticmethod
    def get_runtime_shapes(
        spec: AscendMLAAttentionSpec,
        num_blocks: int,
        layout: Any,
        kernel_block_size: int | None = None,
    ) -> KVCacheRuntimeShapes:
        """Describe the main SFA cache as [kernel_blocks, heads, tokens, bytes]."""
        tokens = kernel_block_size or spec.num_states
        blocks = num_blocks * (spec.num_states // tokens)
        if spec.uses_packed_sfa_main_cache:
            widths: tuple[int, ...] = (spec.head_size,)
        else:
            if spec.qk_rope_head_dim is None:
                raise ValueError("Unpacked SFA runtime views require qk_rope_head_dim on AscendMLAAttentionSpec.")
            rope_dim = spec.qk_rope_head_dim
            nope_dim = spec.kv_lora_rank if spec.kv_lora_rank is not None else spec.head_size - rope_dim
            if nope_dim < 0 or nope_dim + rope_dim != spec.head_size:
                raise ValueError(
                    f"Invalid split SFA cache widths: nope={nope_dim}, rope={rope_dim}, head_size={spec.head_size}."
                )
            widths = (nope_dim, rope_dim)
        elem_size = get_dtype_size(spec.dtype)
        return tuple((blocks, spec.num_kv_heads, tokens, width * elem_size) for width in widths)

    @staticmethod
    def get_name() -> str:
        return "ASCEND_SFA"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @staticmethod
    def get_builder_cls():
        if get_current_vllm_config().attention_config.hisparse_config is not None:
            from vllm_ascend.attention.sfa_hisparse import AscendHiSparseMetadataBuilder

            return AscendHiSparseMetadataBuilder
        if get_ascend_config().sparse_kv_offload_config.enabled:
            from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadMetadataBuilder

            return AscendSFAKVOffloadMetadataBuilder
        vllm_config = get_current_vllm_config()
        if enable_sfa_dcp_replicated_indexer(vllm_config):
            from vllm_ascend.attention.context_parallel.sfa_cp import (
                AscendSFADCPMetadataBuilder,
                AscendSFAPCPDCPMetadataBuilder,
            )

            if vllm_config.parallel_config.prefill_context_parallel_size > 1:
                return AscendSFAPCPDCPMetadataBuilder
            return AscendSFADCPMetadataBuilder
        return AscendSFAMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return (num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def prepare_layerwise_cache_view(
        raw_cache: torch.Tensor,
        spec: KVCacheSpec,
        layer: MLAAttention,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Expose the native NoPE and RoPE layout from a shared offload slot.

        Without offload, allocation already provides separate NoPE and RoPE
        tensors. Before the first KV write, slice the shared slot into two
        contiguous views, each holding all N blocks of one component.

            | NoPE B0 ... NoPE B(N-1) | RoPE B0 ... RoPE B(N-1) |
            ^                         ^
            0                         nope_bytes

        Both views share the slot's storage. Packed and compressed MLA keep
        the raw slot as a single view.
        """
        if (
            not isinstance(spec, AscendMLAAttentionSpec)
            or spec.uses_packed_sfa_main_cache
            or spec.tokens_per_state != 1
        ):
            return raw_cache
        num_blocks = raw_cache.numel() // spec.page_size_bytes
        num_rows = num_blocks * spec.block_size * spec.num_kv_heads
        elem_size = get_dtype_size(spec.dtype)
        nope_bytes = num_rows * layer.kv_lora_rank * elem_size
        rope_bytes = num_rows * layer.qk_rope_head_dim * elem_size
        # Both parts use the same dtype, so RoPE starts at an aligned offset.
        nope, rope = raw_cache.split((nope_bytes, rope_bytes))
        return nope, rope

    @staticmethod
    def get_impl_cls() -> type["AscendSFAImpl"]:
        if get_current_vllm_config().attention_config.hisparse_config is not None:
            from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

            return AscendHiSparseImpl
        if get_ascend_config().sparse_kv_offload_config.enabled:
            from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl

            return AscendSFAKVOffloadImpl
        if enable_sfa_dcp_replicated_indexer(get_current_vllm_config()):
            from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl

            return AscendSFADCPImpl
        return AscendSFAImpl

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [128]


@dataclass
class AscendSFAMetadata:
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
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor | None
    cum_query_lens: torch.Tensor
    block_table: torch.Tensor
    sin: torch.Tensor | None
    cos: torch.Tensor | None

    # For logging.
    num_input_tokens: int = 0  # Number of tokens including padding.
    pcp_slot_mapping: torch.Tensor | None = None
    # Resolved by the builder; execution must not infer layout from tensor sizes.
    uses_pcp_sharded_layout: bool = False
    pcp_prolog_local_slots: torch.Tensor | None = None
    pcp_prolog_global_slots: torch.Tensor | None = None
    # All PCP ranks must join prefill KV gathers even when a rank has only padding.
    pcp_has_global_prefill: bool = False
    # The dimension of the attention heads
    head_dim: int | None = None
    attn_mask: torch.Tensor = None
    # chunked prefill by default if no attn_states passed
    attn_state: AscendAttentionState = AscendAttentionState.ChunkedPrefill
    reshape_cache_event: torch.npu.Event = None
    num_decodes: int = 0
    num_decode_tokens: int = 0
    num_prefills: int = 0
    block_size: int = 0
    # Request identity for the Sparse KV offload resident LRU; only populated
    # by AscendSFAKVOffloadMetadataBuilder.
    req_ids_tensor: torch.Tensor | None = None
    token_to_req: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    query_start_loc: torch.Tensor | None = None
    max_query_len: int = 0
    max_seq_len: int = 0
    smla_metadata: torch.Tensor | None = None
    smla_topk_length: torch.Tensor | None = None
    smla_valid_mask: torch.Tensor | None = None
    smla_sinks: torch.Tensor | None = None


M = TypeVar("M", bound=AscendSFAMetadata)


def needs_pcp_kv_gather(attn_metadata: AscendSFAMetadata, is_decode_sharded: bool) -> bool:
    """Whether PCP ranks must exchange this step's KV.

    Only replicated decode-only steps already hold identical KV on every
    rank, including graph padding. Ranks without local prefill still join the
    gather when another rank has one. A step built without a PCP context
    (e.g. a replicated draft decode) keeps an unexpanded slot mapping.
    """
    if not attn_metadata.uses_pcp_sharded_layout:
        return False
    return is_decode_sharded or attn_metadata.num_prefills > 0 or attn_metadata.pcp_has_global_prefill


def _int64_kv_slots(slots: torch.Tensor, attn_metadata: M) -> torch.Tensor:
    """Convert the KV slot mapping to int64 once per scheduling step.

    ``npu_kv_rmsnorm_rope_cache`` requires int64 cache indices while the SFA
    metadata carries int32 slots. Every layer of a step shares the same slot
    tensor, so cache the converted copy on the metadata object instead of
    re-casting it inside each layer's ``exec_kv`` (one Cast kernel per step
    instead of one per layer).
    """
    if slots.dtype == torch.int64:
        return slots
    cached = getattr(attn_metadata, "kv_slots_i64", None)
    if cached is None or (
        cached[0].data_ptr() != slots.data_ptr()
        or cached[0].shape != slots.shape
        or cached[0].stride() != slots.stride()
        or cached[0].device != slots.device
    ):
        cached = (slots, slots.to(torch.int64))
        attn_metadata.kv_slots_i64 = cached  # type: ignore[attr-defined]
    return cached[1]


def _int32_idx_slots(slots: torch.Tensor, indexer_metadata: Any) -> torch.Tensor:
    """Convert indexer slot mapping to int32 once per scheduling step."""
    flat = slots.view(-1)
    if flat.dtype == torch.int32:
        return flat
    cached = getattr(indexer_metadata, "idx_slots_i32", None)
    if cached is None or (
        cached[0].data_ptr() != flat.data_ptr()
        or cached[0].shape != flat.shape
        or cached[0].stride() != flat.stride()
        or cached[0].device != flat.device
    ):
        cached = (flat, flat.to(torch.int32))
        indexer_metadata.idx_slots_i32 = cached
    return cached[1]


class AscendSFAMetadataBuilder(MLACommonMetadataBuilder[AscendSFAMetadata]):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    def __init__(
        self,
        kv_cache_spec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        metadata_cls: type[AscendSFAMetadata] | None = None,
        supports_dcp_with_varlen: bool = False,
    ):
        # SFA builds its own sparse metadata and never uses the dense MLA
        # prefill workspace/backend. Native sparse attention has no dense
        # backend to clone in MLACommonMetadataBuilder.__init__.
        AttentionMetadataBuilder.__init__(self, kv_cache_spec, layer_names, vllm_config, device)
        self.metadata_cls = metadata_cls if metadata_cls is not None else AscendSFAMetadata
        self.model_config = vllm_config.model_config

        # AttentionGroup.create_metadata_builders() passes a copied spec whose
        # block_size is the final per-group kernel block size.
        self.kernel_block_size = kv_cache_spec.block_size

        layer = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        self.nope = layer.qk_rope_head_dim == 0
        self.use_rope = not getattr(vllm_config.model_config.hf_text_config, "mla_use_nope", False)
        self.nope_states: dict[int | None, SparseMLAMetadataState] = {}

        self.use_pcp = vllm_config.parallel_config.prefill_context_parallel_size > 1
        self.is_pcp_decode_sharded = vllm_config.parallel_config.pcp_shard_decode_requests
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
        self.attn_mask_builder = AttentionMaskBuilder(self.device)

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
        return ascend_chunked_prefill_workspace_size(vllm_config)

    @classmethod
    def get_cudagraph_support(
        cls: type["AscendSFAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        # Explicit override in case the underlying builder specialized this getter.
        # @override omitted only because of mypy limitation due to type variable.
        return AttentionCGSupport.UNIFORM_BATCH

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls: type["AscendSFAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> int | None:
        return max_decode_query_len(vllm_config)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs,
    ) -> AscendSFAMetadata:
        # common_prefix_len / fast_build are unused; kept for API compatibility.
        metadata = self._build_with_metadata_view(
            common_attn_metadata,
            lambda: self._build(common_attn_metadata, draft_index=None, pcp_context=common_attn_metadata.pcp_context),
        )
        if (
            self.use_pcp
            and common_attn_metadata.pcp_context is not None
            and needs_pcp_kv_gather(metadata, self.is_pcp_decode_sharded)
        ):
            assert metadata.pcp_slot_mapping is not None
            group = get_pcp_group()
            num_tokens = metadata.num_input_tokens
            rank_slots = metadata.pcp_slot_mapping[: group.world_size * num_tokens].view(group.world_size, num_tokens)
            num_replicated_tokens = get_pcp_num_replicated_tokens(
                metadata.num_decode_tokens, self.is_pcp_decode_sharded
            )
            local_slots = rank_slots[group.rank_in_group].contiguous()
            if num_replicated_tokens and group.rank_in_group != 0:
                # Replicated decode slots are masked outside rank 0, but each
                # rank still writes its locally computed decode KV.
                local_slots = torch.cat((rank_slots[0, :num_replicated_tokens], local_slots[num_replicated_tokens:]))
            metadata.pcp_prolog_local_slots = local_slots
            metadata.pcp_prolog_global_slots = rank_slots[:, num_replicated_tokens:].reshape(-1)
        return metadata

    def build_for_drafting(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        draft_index: int,
        **kwargs,
    ) -> AscendSFAMetadata:
        return self._build_with_metadata_view(
            common_attn_metadata,
            lambda: self._build(
                common_attn_metadata,
                draft_index=draft_index,
            ),
        )

    def _build_with_metadata_view(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        build_metadata: Callable[[], AscendSFAMetadata],
    ) -> AscendSFAMetadata:
        """Build against the default KV-cache view.

        Distributed layouts can override this hook to expose a temporary view
        while reusing the complete SFA metadata construction flow.
        """
        return build_metadata()

    def _build(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        draft_index: int | None = None,
        pcp_context: Any | None = None,
    ) -> AscendSFAMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        num_input_tokens = common_attn_metadata.num_input_tokens
        block_table = common_attn_metadata.block_table_tensor[:num_reqs]
        pcp_slot_mapping = common_attn_metadata.slot_mapping
        slot_mapping = pcp_slot_mapping[:num_input_tokens]
        input_positions = common_attn_metadata.positions[:num_input_tokens].long()

        block_size = self.kernel_block_size

        cum_query_lens = common_attn_metadata.query_start_loc[1 : num_reqs + 1]
        seq_lens = common_attn_metadata.seq_lens[:num_reqs]

        # Prefer _seq_lens_cpu (always available, updated during draft
        # iterations) over seq_lens_cpu (None in async spec decode mode).
        if common_attn_metadata._seq_lens_cpu is not None:
            seq_lens_cpu = common_attn_metadata._seq_lens_cpu[:num_reqs]
        elif common_attn_metadata.seq_lens_cpu is not None:
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu[:num_reqs]
        elif self.nope:
            # MTP accepted counts are device-resident. NoPE operators use
            # device lengths and scheduler upper bounds, so need no CPU copy.
            seq_lens_cpu = None
        else:
            seq_lens_cpu = common_attn_metadata.seq_lens[:num_reqs].to("cpu")

        if self.nope:
            cos, sin = None, None
        else:
            cos, sin = get_cos_and_sin_mla(input_positions, use_cache=(draft_index is None), use_rope=self.use_rope)

        metadata = self.metadata_cls(  # type: ignore
            num_input_tokens=num_input_tokens,
            num_actual_tokens=num_actual_tokens,
            cum_query_lens=cum_query_lens,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            slot_mapping=slot_mapping,
            pcp_slot_mapping=pcp_slot_mapping,
            uses_pcp_sharded_layout=(
                pcp_context is not None and uses_pcp_sharded_layout(common_attn_metadata, self.use_pcp)
            ),
            pcp_has_global_prefill=bool(
                pcp_context is not None and has_requests_to_run_as_prefill(pcp_context.global_batch)
            ),
            head_dim=self.model_config.get_head_size(),
            attn_mask=self.attn_mask_builder.get_attention_mask(common_attn_metadata.causal, self.model_config),
            attn_state=common_attn_metadata.attn_state,
            block_table=block_table,
            sin=None if sin is None else sin[:num_input_tokens],
            cos=None if cos is None else cos[:num_input_tokens],
            positions=input_positions,
            query_start_loc=common_attn_metadata.query_start_loc[: num_reqs + 1],
            max_query_len=common_attn_metadata.max_query_len,
            max_seq_len=common_attn_metadata.max_seq_len,
            block_size=block_size,
        )
        (
            metadata.num_decodes,
            metadata.num_prefills,
            metadata.num_decode_tokens,
            _,
        ) = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=self.decode_threshold,
            treat_short_extends_as_decodes=not self.use_pcp,
        )
        if self.nope:
            self._prepare_nope_metadata(metadata, draft_index)
        return metadata

    def _prepare_nope_metadata(self, metadata: AscendSFAMetadata, draft_index: int | None) -> None:
        if draft_index not in self.nope_states:
            self.nope_states[draft_index] = SparseMLAMetadataState(
                self.kv_cache_spec, self.vllm_config, self.device, self.kernel_block_size
            )
        self.nope_states[draft_index].prepare(metadata)

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        **kwargs: Any,
    ) -> AscendSFAMetadata:
        return self.build(
            common_prefix_len=0,
            common_attn_metadata=common_attn_metadata,
            **kwargs,
        )

    def build_for_graph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        attn_state: AscendAttentionState = AscendAttentionState.DecodeOnly,
    ):
        if attn_state in {AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding}:
            attn_metadata = self.build(
                common_prefix_len=0,
                common_attn_metadata=common_attn_metadata,
            )
        else:
            raise NotImplementedError("Currently we only support building dummy metadata for DecodeOnly state")

        attn_metadata.attn_state = attn_state
        return attn_metadata


class AscendSFAImpl(MLAAttentionImpl):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    # SFA consumes top-k indices itself and has no native dense-MHA entrypoint.
    is_sparse: ClassVar[bool] = True
    supports_dense_mha_prefill: bool = False

    # ``W_UV``/``W_UK_T`` are injected during ``process_weights_after_loading``
    # through ``replace_parameter``, which is ``setattr``-based and therefore
    # invisible to static analysis. These declarations are what let mypy resolve
    # the attributes at every use site; without them ``pre-commit`` fails with
    # `Cannot determine type of "W_UK_T"  [has-type]`.
    W_UV: torch.Tensor
    W_UK_T: torch.Tensor
    weight_dq: torch.Tensor

    # A replicated MTP draft may inherit a PCP target's non-trivial interleave
    # value. With DCP disabled it does not change the draft KV-cache layout.
    supports_mtp_with_cp_non_trivial_interleave_size: bool = True

    _decode_o_proj_out: bool = False

    # HIF8 C8 is per-layer (ModelSlim QK_HIF8_PER_TENSOR recipe): the flag is
    # flipped on in process_weights_after_loading once the weights are loaded.
    enable_sparse_sfa_hif8: bool = False

    supports_pcp: ClassVar[bool] = True
    o_proj_full_pools: ClassVar[dict[Any, torch.Tensor]] = {}
    o_proj_weight_switch_pool_key = "sfa_pcp_o_proj"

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
    ) -> None:
        self.num_heads = num_heads
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        # MLA Args
        self.q_lora_rank = kwargs["q_lora_rank"]
        self.kv_lora_rank = kwargs["kv_lora_rank"]
        self.qk_nope_head_dim = kwargs["qk_nope_head_dim"]
        self.qk_rope_head_dim = kwargs["qk_rope_head_dim"]
        self.qk_head_dim = kwargs["qk_head_dim"]
        self.v_head_dim = kwargs["v_head_dim"]
        self.q_proj = kwargs["q_proj"] if self.q_lora_rank is None else kwargs["q_b_proj"]
        self.fused_qkv_a_proj = kwargs.get("fused_qkv_a_proj")
        self.kv_b_proj = kwargs["kv_b_proj"]
        self.o_proj = kwargs["o_proj"]
        self.indexer = kwargs["indexer"]
        self.g_proj = kwargs.get("g_proj")
        # NoPE sparse layers use the same SFA template and native prefill;
        # they do not need an upstream dense-MHA prefill backend.
        if self.qk_rope_head_dim == 0:
            self.supports_dense_mha_prefill = False
        self.kv_a_proj_with_mqa = kwargs.get("kv_a_proj_with_mqa")
        self.kv_a_layernorm = kwargs.get("kv_a_layernorm")
        self.q_a_layernorm = kwargs.get("q_a_layernorm")
        self.tp_size = get_tensor_model_parallel_world_size()
        self._skip_topk = bool(kwargs.get("skip_topk", False))
        self.topk_indices_buffer = kwargs.get("topk_indices_buffer")
        # Optional platform service injected by the model runner. Attention
        # stays independent of KVPP scheduling and the concrete transport.
        self.layerwise_kv_cache_hook: Any = None

        ascend_config = get_ascend_config()
        self.vllm_config = get_current_vllm_config()
        self.pcp_enabled = self.vllm_config.parallel_config.prefill_context_parallel_size > 1
        self.is_pcp_decode_sharded = self.vllm_config.parallel_config.pcp_shard_decode_requests
        # SFA absorbs kv_b_proj (and, for KV consumers on PROLOG_V3, the fused
        # qkv/q projections) and disposes the source parameters. A disposed
        # parameter is no longer a valid destination for the in-place weight
        # updates that RL pushes through vLLM's layerwise reload, so those
        # sources must survive whenever such updates are possible.
        self.rl_weight_update_enabled = is_rl_weight_update_enabled(self.vllm_config)
        kv_transfer_config = self.vllm_config.kv_transfer_config
        self.is_kv_producer = kv_transfer_config is not None and kv_transfer_config.is_kv_producer
        self.is_kv_consumer = kv_transfer_config is not None and kv_transfer_config.is_kv_consumer

        self.sfa_qsfa_tile_size = SFA_QSFA_TILE_SIZE
        self.sfa_qsfa_packed_kv_head_dim = 0
        self.sfa_qsfa_k_nope_clip_alpha: torch.Tensor | None = None
        self.sfa_qsfa_kr_cache_dummy: torch.Tensor | None = None

        self.local_num_heads = self.num_heads
        if self.g_proj is not None:
            register_flash_attention_gate_warmup(
                self.vllm_config.model_config.dtype, self.local_num_heads * self.v_head_dim
            )
        self.layer_name = kwargs.get("layer_name")
        hf_config = self.vllm_config.model_config.hf_config
        hf_text_config = getattr(self.vllm_config.model_config, "hf_text_config", None)
        self.is_kimi_k31 = hf_config.model_type == "kimi_k31" or getattr(type(hf_config), "is_kimi_k31", False)
        self._decode_o_proj_out = (
            self.is_kimi_k31
            and not self.pcp_enabled
            and self.vllm_config.lora_config is None
            and get_current_hardware_profile().supports(HardwareCapability.NATIVE_INT8_SPARSE)
        )
        self.use_rope = not (self.is_kimi_k31 and getattr(hf_text_config, "mla_use_nope", False))
        config_candidates = (hf_config, hf_text_config)
        index_cache_enabled = _get_config_bool(
            config_candidates,
            "use_index_cache",
        ) or _has_shared_indexer_layers(config_candidates)
        self.use_index_cache = self.skip_topk or index_cache_enabled
        self._is_mtp_layer = is_mtp_layer(hf_config, self.layer_name)
        self.skip_indexer_pre_process = self.skip_topk and not self._is_mtp_layer
        self.has_indexer = self.indexer is not None
        if not self.has_indexer and not self.skip_topk:
            raise ValueError(
                "Indexer is required for DSA unless skip_topk is enabled. "
                f"Got indexer=None, skip_topk={self.skip_topk}, "
                f"layer_name={self.layer_name}."
            )
        if not self.has_indexer and self.topk_indices_buffer is None:
            raise ValueError(
                "topk_indices_buffer is required when indexer is None and "
                f"skip_topk is enabled. layer_name={self.layer_name}."
            )
        # The indexer module owns its compute rules; SFA only keeps the
        # indexer head_dim for cache-layout composition on CP paths.
        if self.has_indexer:
            self.head_dim: int = self.indexer.head_dim  # 128
        else:
            self.head_dim = getattr(hf_config, "index_head_dim", 0)

        # Sparse C8 has two independent meanings in SFA:
        # - SFA packed KV cache for npu_kv_quant_sparse_flash_attention_vllm.
        # - C8 indexer cache for lightning indexer.
        # The user-facing switches control these layouts independently. LI C8
        # applies only to layers that own an indexer cache.
        self._update_indexer_cache_enabled()
        self.store_kv_cache_on_host = ascend_config.sparse_kv_offload_config.enabled
        # The draft cache dtype can differ from the target config.
        self.kv_cache_dtype = self.vllm_config.cache_config.cache_dtype
        self.enable_sparse_sfa_turboquant = self.kv_cache_dtype == TURBOQUANT_CACHE_DTYPE
        self.enable_sparse_sfa_c8 = self.kv_cache_dtype in ("int8", "fp8")
        if self.enable_sparse_sfa_c8:
            self.c8_cache_dtype = kv_cache_dtype_str_to_dtype(
                self.vllm_config.cache_config.cache_dtype, self.vllm_config.model_config
            )

        if self.enable_sparse_sfa_turboquant:
            self.sfa_qsfa_packed_kv_head_dim = get_tq_fused_slot_bytes(self.kv_lora_rank, self.qk_rope_head_dim)
        elif self.enable_sparse_sfa_c8:
            self.sfa_qsfa_packed_kv_head_dim = get_sfa_qsfa_packed_head_dim(
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                self.sfa_qsfa_tile_size,
            )
        # Shared signed-Hadamard transform plus the ops-nn quantizer.
        self.turboquant = TurboQuantLatent() if self.enable_sparse_sfa_turboquant else None
        self.preprocess_type = PreprocessType.NATIVE

        # HIF8 C8 is per-layer (ModelSlim QK_HIF8_PER_TENSOR recipe): the
        # static per-tensor scales are picked up from the attention layer in
        # process_weights_after_loading, once the weights are loaded.
        self.hif8_q_descale: torch.Tensor | None = None
        self.hif8_kv_descale: torch.Tensor | None = None
        self.hif8_q_scale_reciprocal: torch.Tensor | None = None
        self.hif8_kv_scale_reciprocal: torch.Tensor | None = None

        self.enable_mlapo = bool(get_ascend_config().enable_mlapo)

        self.enable_sp = enable_sp()
        self._initialize_pcp_o_proj()

    def _initialize_pcp_o_proj(self) -> None:
        self._parallel_o_proj: ParallelOProjection | None = None
        self.enable_pcp_o_proj_weight_sharding = False
        if not self.pcp_enabled:
            return
        self.enable_pcp_o_proj_weight_sharding = enable_pcp_o_proj_weight_sharding()
        self._parallel_o_proj = ParallelOProjection(
            self.o_proj.input_size_per_partition,
            self.o_proj,
            config=WeightSwitchConfig.from_group(get_pcp_group(), shard_axis="input"),
            tp_group=get_tp_group(),
            pool=self.o_proj_full_pools,
            pool_key=self.o_proj_weight_switch_pool_key,
            project_full=self._project_o_proj_full,
            decode_sharded=self.is_pcp_decode_sharded,
        )
        if self.enable_pcp_o_proj_weight_sharding:
            try:
                self._parallel_o_proj.prepare_weight_load(self.vllm_config)
            except (RuntimeError, ValueError) as exc:
                logger.warning_once(
                    "SFA-PCP O-projection weight sharding is unavailable (%s); using unsharded O-projection weights.",
                    exc,
                )
                self.enable_pcp_o_proj_weight_sharding = False

    @property
    def uses_packed_sfa_main_cache(self) -> bool:
        return bool(self.enable_sparse_sfa_c8 or self.enable_sparse_sfa_turboquant)

    @property
    def skip_topk(self) -> bool:
        return self._skip_topk

    @skip_topk.setter
    def skip_topk(self, value: bool) -> None:
        self._skip_topk = bool(value)
        if hasattr(self, "_is_mtp_layer"):
            self.skip_indexer_pre_process = self._skip_topk and not self._is_mtp_layer
            self._update_indexer_cache_enabled()

    def _update_indexer_cache_enabled(self) -> None:
        if getattr(self, "has_indexer", False):
            cache = getattr(getattr(self, "indexer", None), "k_cache", None)
            if isinstance(cache, AscendSFAIndexerCache):
                cache.cache_enabled = self.runtime_has_indexer

    @property
    def runtime_has_indexer(self) -> bool:
        return self.has_indexer and not getattr(self, "skip_indexer_pre_process", False)

    @staticmethod
    def update_graph_params(
        update_stream,
        forward_context,
        num_tokens,
        vllm_config=None,
        speculative_config=None,
        draft_attn_metadatas=None,
    ):
        # sfa does not need to update graph params
        pass

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        # kv_b_proj is absorbed into W_UK/W_UV below and then disposed, so it never runs a
        # matmul. What matters is that whichever quant method owns it left a dense weight
        # behind; a quantized one would have replaced it with a layout we cannot split.
        assert self.kv_b_proj.weight.dtype == act_dtype, (
            f"SFA absorbs kv_b_proj and needs it dense in {act_dtype}, "
            f"got {self.kv_b_proj.weight.dtype} from {type(self.kv_b_proj.quant_method).__name__}"
        )
        # NOTE: Weight will be reshaped next, we need to revert and transpose it.
        kv_b_proj_weight = ensure_nd_weight(self.kv_b_proj.weight.data).T
        assert kv_b_proj_weight.shape == (
            self.kv_lora_rank,
            self.local_num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        ), (
            f"{kv_b_proj_weight.shape=}, "
            f"{self.kv_lora_rank=}, "
            f"{self.local_num_heads=}, "
            f"{self.qk_nope_head_dim=}, "
            f"{self.v_head_dim=}"
        )
        kv_b_proj_weight = kv_b_proj_weight.view(
            self.kv_lora_rank,
            self.local_num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )

        W_UK, W_UV = kv_b_proj_weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        # replace_parameter preserves the parameter object and compatible storage on both supported versions.
        w_uv = W_UV.transpose(0, 1).contiguous()  # (L, N, V) -> (N, L, V)
        w_uk_t = W_UK.permute(1, 2, 0).contiguous()  # (L, N, P) -> (N, P, L)
        replace_parameter(self, "W_UV", w_uv)
        replace_parameter(self, "W_UK_T", w_uk_t)

        # Dispose kv_b_proj since it is replaced by W_UV and W_UK_T to save memory.
        # RL keeps it: it is the only source of W_UV/W_UK_T, so every weight
        # update re-derives them from this parameter and the parameter must stay
        # loadable (#15463).
        if not self.rl_weight_update_enabled:
            dispose_layer(self.kv_b_proj)
        self.preprocess_type = self._resolve_preprocess_type(act_dtype)

        if self.preprocess_type == PreprocessType.NATIVE:
            self.W_UK_T = maybe_trans_nz(self.W_UK_T)

        if self.preprocess_type == PreprocessType.PROLOG_V3 and self.enable_sparse_sfa_c8:
            if self.sfa_qsfa_kr_cache_dummy is None:
                self.sfa_qsfa_kr_cache_dummy = torch.empty(
                    0,
                    dtype=torch.bfloat16,
                    device=self.weight_dq.device,
                )

        if self.has_indexer:
            self.indexer.process_weights_after_loading()
        self._prepare_g_proj_kn_nz()
        self._mega_dsa = prepare_mega_dsa(self) if type(self) is AscendSFAImpl else None

        if self._parallel_o_proj is not None:
            self._parallel_o_proj.enable()

        self._load_hif8_quant_scales()

    def _prepare_g_proj_kn_nz(self) -> None:
        """Prepare lossless BF16 KN->FRACTAL_NZ weight for DSA g_proj on Ascend 950DT."""
        if not is_950() or self.g_proj is None:
            return
        from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

        g_proj = self.g_proj
        if (
            type(getattr(g_proj, "quant_method", None)) is not AscendUnquantizedLinearMethod
            or getattr(g_proj, "bias", None) is not None
            or g_proj.weight.data.ndim != 2
            or g_proj.weight.data.dtype != torch.bfloat16
            or g_proj.weight.data.device.type != "npu"
        ):
            return
        kn_nz_buf = getattr(g_proj, "_bf16_kn_nz_buf", None)
        if kn_nz_buf is not None:
            # Reuse Commit 23's shared KN->FRACTAL_NZ buffer (updated in-place on RL reload) to avoid ~1.5 GB HBM dup.
            g_proj._kn_nz_weight = kn_nz_buf
            return
        w_nd = ensure_nd_weight(g_proj.weight.data)
        w_kn_nz = torch_npu.npu_format_cast(w_nd.t().contiguous(), ACL_FORMAT_FRACTAL_NZ)
        existing = getattr(g_proj, "_kn_nz_weight", None)
        if existing is not None and existing.shape == w_kn_nz.shape:
            existing.copy_(w_kn_nz)
        else:
            g_proj._kn_nz_weight = w_kn_nz

    def _prepare_mega_pre_dsa_optc(self) -> None:
        """Prepare Option C Split (Pure-AIC QKV_a + W_qpe_wqb + W_qnope + W_UK_T || Pure-AIV) weights.

        RL-reload safe: updates persistent buffers in-place if already allocated.
        """
        self._optc_pre_dsa_ready = False
        if (
            type(self) is not AscendSFAImpl
            or not is_950()
            or self.use_rope
            or not self.enable_sparse_sfa_c8
            or getattr(self, "c8_cache_dtype", None) != torch.float8_e4m3fn
            or getattr(self, "sfa_qsfa_tile_size", 128) != 128
            or getattr(self, "store_kv_cache_on_host", False)
        ):
            return
        c_ops = getattr(torch.ops, "_C_ascend", None)
        if (
            c_ops is None
            or not hasattr(c_ops, "mega_pre_qli_k_w")
            or not hasattr(c_ops, "mega_pre_dsa_norm_cache")
            or not hasattr(c_ops, "mega_pre_qli_q_fwht_quant")
            or not hasattr(c_ops, "mega_pre_dsa_copy_qpe")
            or not hasattr(c_ops, "mega_pre_dsa_pack_ql")
        ):
            return
        if (
            self._quant_type is not AscendW8A8MXFP8DynamicLinearMethod
            or self.local_num_heads != 96
            or self.q_lora_rank != 1536
            or self.kv_lora_rank != 512
            or self.qk_nope_head_dim != 128
            or self.qk_rope_head_dim != 64
            or self.pcp_enabled
            or get_dcp_group().world_size != 1
            or not self.has_indexer
            or self.fused_qkv_a_proj is None
            or self.q_proj is None
            or self.q_a_layernorm is None
            or self.kv_a_layernorm is None
        ):
            return
        indexer = getattr(self.indexer, "impl", self.indexer)
        wq_b = getattr(indexer, "wq_b", None)
        wk_proj = getattr(indexer, "wk_weights_proj", None)
        k_norm = getattr(indexer, "k_norm", None)
        if (
            type(indexer).__name__ != "AscendSFAIndexerBackend"
            or not getattr(indexer, "enable_sparse_li_c8", False)
            or getattr(indexer, "enable_sparse_li_c4", False)
            or getattr(indexer, "c8_k_cache_dtype", None) != torch.float8_e4m3fn
            or getattr(indexer, "c8_k_scale_cache_dtype", None) != torch.float32
            or getattr(indexer, "head_dim", 0) != 128
            or getattr(indexer, "n_head", 0) != 32
            or getattr(indexer, "qk_rope_head_dim", -1) != 0
            or wq_b is None
            or wk_proj is None
            or k_norm is None
            or type(self._get_layer_quant_method(wq_b)) is not AscendW8A8MXFP8DynamicLinearMethod
        ):
            return
        if wk_proj.weight.data.dtype != torch.bfloat16 or getattr(wk_proj, "bias", None) is not None:
            return

        w_qkv_nk, sc_qkv_nk = _extract_mxfp8_nk(self.fused_qkv_a_proj)
        w_uq_nk, sc_uq_nk = _extract_mxfp8_nk(self.q_proj)
        w_wqb_nk, sc_wqb_nk = _extract_mxfp8_nk(wq_b)
        if w_qkv_nk.shape != (2112, 7168) or w_uq_nk.shape != (18432, 1536) or w_wqb_nk.shape != (4096, 1536):
            return

        nz_kwargs = mxfp8_nz().cast_kwargs()
        w_qkv_nz = torch_npu.npu_format_cast(w_qkv_nk, ACL_FORMAT_FRACTAL_NZ, **nz_kwargs)
        sc_qkv_c = sc_qkv_nk.contiguous()

        # Offline row-split of W_uq_qr [96, 192, 1536] -> W_qnope [12288, 1536] & W_qpe [6144, 1536]
        w_uq_3d = w_uq_nk.view(96, 192, 1536)
        sc_uq_3d = sc_uq_nk.view(96, 192, -1, 2)
        w_qnope_nk = w_uq_3d[:, :128, :].reshape(12288, 1536).contiguous()
        sc_qnope_nk = sc_uq_3d[:, :128, :, :].reshape(12288, -1, 2).contiguous()
        w_qpe_nk = w_uq_3d[:, 128:, :].reshape(6144, 1536).contiguous()
        sc_qpe_nk = sc_uq_3d[:, 128:, :, :].reshape(6144, -1, 2).contiguous()
        w_qpe_wqb_nk = torch.cat([w_qpe_nk, w_wqb_nk], dim=0).contiguous()
        sc_qpe_wqb_nk = torch.cat([sc_qpe_nk, sc_wqb_nk], dim=0).contiguous()

        w_qnope_nz = torch_npu.npu_format_cast(w_qnope_nk, ACL_FORMAT_FRACTAL_NZ, **nz_kwargs)
        w_qpe_wqb_nz = torch_npu.npu_format_cast(w_qpe_wqb_nk, ACL_FORMAT_FRACTAL_NZ, **nz_kwargs)

        wk_kn_nz_buf = getattr(wk_proj, "_bf16_kn_nz_buf", None)
        if wk_kn_nz_buf is not None:
            w_wk_kn_nz = wk_kn_nz_buf
        else:
            wk_nd = ensure_nd_weight(wk_proj.weight.data)
            w_wk_kn_nz = torch_npu.npu_format_cast(wk_nd.t().contiguous(), ACL_FORMAT_FRACTAL_NZ)

        ln_gamma_f32 = k_norm.weight.detach().to(torch.float32).contiguous()
        ln_beta_f32 = k_norm.bias.detach().to(torch.float32).contiguous()

        # In-place buffer update on RL reload to keep ACLGraph addresses stable
        if hasattr(self, "_optc_w_qkv_buf"):
            self._optc_w_qkv_buf.copy_(w_qkv_nz)
            self._optc_sc_qkv_buf.copy_(sc_qkv_c)
            self._optc_w_qnope_buf.copy_(w_qnope_nz)
            self._optc_sc_qnope_buf.copy_(sc_qnope_nk)
            self._optc_w_qpe_wqb_buf.copy_(w_qpe_wqb_nz)
            self._optc_sc_qpe_wqb_buf.copy_(sc_qpe_wqb_nk)
            if self._optc_w_wk_kn_nz.data_ptr() != w_wk_kn_nz.data_ptr():
                self._optc_w_wk_kn_nz.copy_(w_wk_kn_nz)
            self._optc_ln_gamma_f32.copy_(ln_gamma_f32)
            self._optc_ln_beta_f32.copy_(ln_beta_f32)
        else:
            self._optc_w_qkv_buf = w_qkv_nz
            self._optc_sc_qkv_buf = sc_qkv_c
            self._optc_w_qnope_buf = w_qnope_nz
            self._optc_sc_qnope_buf = sc_qnope_nk
            self._optc_w_qpe_wqb_buf = w_qpe_wqb_nz
            self._optc_sc_qpe_wqb_buf = sc_qpe_wqb_nk
            self._optc_w_wk_kn_nz = w_wk_kn_nz
            self._optc_ln_gamma_f32 = ln_gamma_f32
            self._optc_ln_beta_f32 = ln_beta_f32

        self._optc_w_qkv_t = self._optc_w_qkv_buf.transpose(0, 1)
        self._optc_sc_qkv_t = self._optc_sc_qkv_buf.transpose(0, 1)
        self._optc_w_qnope_t = self._optc_w_qnope_buf.transpose(0, 1)
        self._optc_sc_qnope_t = self._optc_sc_qnope_buf.transpose(0, 1)
        self._optc_w_qpe_wqb_t = self._optc_w_qpe_wqb_buf.transpose(0, 1)
        self._optc_sc_qpe_wqb_t = self._optc_sc_qpe_wqb_buf.transpose(0, 1)
        self._optc_ln_eps = float(getattr(k_norm, "eps", 1e-6))
        self._optc_eps_cq = float(getattr(self.q_a_layernorm, "variance_epsilon", 1e-6))
        self._optc_eps_ckv = float(getattr(self.kv_a_layernorm, "variance_epsilon", 1e-6))
        self._optc_pre_dsa_ready = True

    def _run_mega_pre_dsa_optc_split(
        self,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        slots_sfa_i64: torch.Tensor,
        slots_idx_i32: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Option C Split 2-stream Pure-AIC / Pure-AIV Pre-DSA schedule (zero Pre-QLI AIV on critical path)."""
        c_ops = torch.ops._C_ascend
        device = hidden_states.device
        aux_stream = _OPTC_PRE_DSA_STREAMS.get(device)
        if aux_stream is None:
            aux_stream = torch.npu.Stream(device=device)
            _OPTC_PRE_DSA_STREAMS[device] = aux_stream
        cur_stream = torch.npu.current_stream()

        num_tokens = hidden_states.shape[0]
        k_cache_idx = self.indexer.k_cache.kv_cache[INDEXER_K_CACHE_SLOT]
        ks_cache_idx = self.indexer.k_cache.kv_cache[INDEXER_SCALE_CACHE_SLOT]

        x_fp8, x_sc = torch_npu.npu_dynamic_mx_quant(hidden_states, dst_type=torch.float8_e4m3fn)
        kw_out = torch.matmul(hidden_states, self._optc_w_wk_kn_nz)

        # Overlap Pure-AIV mega_pre_qli_k_w under Pure-AIC FP32 QKV_a
        aux_stream.wait_stream(cur_stream)
        kw_out.record_stream(aux_stream)
        slots_idx_i32.record_stream(aux_stream)
        with torch.npu.stream(aux_stream):
            weights_f32 = c_ops.mega_pre_qli_k_w(
                kw_out,
                self._optc_ln_gamma_f32,
                self._optc_ln_beta_f32,
                slots_idx_i32,
                k_cache_idx,
                ks_cache_idx,
                self._optc_ln_eps,
            )

        qkv_a_f32 = torch_npu.npu_quant_matmul(
            x_fp8,
            self._optc_w_qkv_t,
            self._optc_sc_qkv_t,
            pertoken_scale=x_sc,
            bias=None,
            output_dtype=torch.float32,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        )
        cur_stream.wait_stream(aux_stream)
        weights_f32.record_stream(cur_stream)

        qc_fp8, qc_sc = c_ops.mega_pre_dsa_norm_cache(
            qkv_a_f32,
            self.q_a_layernorm.weight,
            self.kv_a_layernorm.weight,
            slots_sfa_i64,
            kv_cache[0],
            self._optc_eps_cq,
            self._optc_eps_ckv,
        )

        # Pure-AIC W_qpe_wqb -> launch aux Pure-AIV (q_fwht_quant + copy_qpe) overlapped with W_qnope + TransBMM
        qpe_wqb = torch_npu.npu_quant_matmul(
            qc_fp8,
            self._optc_w_qpe_wqb_t,
            self._optc_sc_qpe_wqb_t,
            pertoken_scale=qc_sc,
            bias=None,
            output_dtype=torch.bfloat16,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        )
        q_sfa = torch.empty((num_tokens, 96, 576), dtype=torch.bfloat16, device=device)

        aux_stream.wait_stream(cur_stream)
        qpe_wqb.record_stream(aux_stream)
        q_sfa.record_stream(aux_stream)
        with torch.npu.stream(aux_stream):
            q_li_fp8, q_li_scale = c_ops.mega_pre_qli_q_fwht_quant(qpe_wqb, 10240, 6144)
            c_ops.mega_pre_dsa_copy_qpe(qpe_wqb, q_sfa)

        q_nope = torch_npu.npu_quant_matmul(
            qc_fp8,
            self._optc_w_qnope_t,
            self._optc_sc_qnope_t,
            pertoken_scale=qc_sc,
            bias=None,
            output_dtype=torch.bfloat16,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        ).view(num_tokens, 96, 128)
        ql_nope = torch_npu.npu_transpose_batchmatmul(
            q_nope,
            self.W_UK_T,
            perm_x1=(1, 0, 2),
            perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2),
        )
        cur_stream.wait_stream(aux_stream)
        q_li_fp8.record_stream(cur_stream)
        q_li_scale.record_stream(cur_stream)
        c_ops.mega_pre_dsa_pack_ql(ql_nope, q_sfa)
        return q_sfa, q_li_fp8, q_li_scale, weights_f32

    def _load_hif8_quant_scales(self) -> None:
        """Pick up the HIF8 C8 flag and the static per-tensor scales.

        The quantization scheme stores the processed scales on the attention
        layer (registered in the static forward context); the impl reads them
        once the weights are loaded. Layers without the recipe keep the
        disabled defaults from ``__init__``.
        """
        if self.layer_name is None:
            return
        layer = self.vllm_config.compilation_config.static_forward_context.get(self.layer_name)
        if layer is None or getattr(layer, "hif8_quant_layer", False) is not True:
            return
        if self.qk_rope_head_dim != 0 or self.kv_lora_rank != 512:
            raise ValueError(f"{self.layer_name}: HIF8 sparse MLA requires NoPE and a 512-wide latent cache.")
        self.enable_sparse_sfa_hif8 = True
        self.hif8_q_descale = layer.hif8_q_descale
        self.hif8_kv_descale = layer.hif8_kv_descale
        self.hif8_q_scale_reciprocal = layer.hif8_q_scale_reciprocal
        self.hif8_kv_scale_reciprocal = layer.hif8_kv_scale_reciprocal

    @staticmethod
    def _get_layer_quant_method(layer: torch.nn.Module | None):
        return getattr(getattr(layer, "quant_method", None), "quant_method", None)

    def _resolve_preprocess_type(self, act_dtype: torch.dtype) -> PreprocessType:
        quant_method = self._get_layer_quant_method(self.fused_qkv_a_proj)
        self._quant_type = type(quant_method) if quant_method is not None else None

        pp_type = self._fused_preprocess_type()
        if pp_type is not None and self._try_enable_type(pp_type, act_dtype):
            return pp_type
        return PreprocessType.NATIVE

    def _fused_preprocess_type(self) -> PreprocessType | None:
        """Return the enabled fused preprocess type, or None if it cannot run."""
        quant_method = self._get_layer_quant_method(self.fused_qkv_a_proj)
        qt = type(quant_method) if quant_method is not None else None

        # PROLOG_V3 takes precedence over MLAPO and is the default fused
        # preprocessing for quantized SFA layers in every deployment (plain
        # serving, PD KV producers and KV consumers). The C8 switches select the
        # KV cache layout and are orthogonal to this choice. Unquantized
        # layers keep the NATIVE chain outside KV consumers because the
        # unquantized weight preparation transposes fused_qkv_a_proj.weight
        # in place, which the NATIVE fallback still consumes.
        prolog_v3_eligible = qt is not None or self.is_kv_consumer
        if prolog_v3_eligible and (
            qt is AscendW8A8DynamicLinearMethod or qt is AscendW8A8MXFP8DynamicLinearMethod or qt is None
        ):
            if not self._get_fused_type_unsupported_reasons(PreprocessType.PROLOG_V3):
                return PreprocessType.PROLOG_V3

        eligible = qt is AscendW8A8LinearMethod and self.enable_mlapo
        if eligible and not self._get_fused_type_unsupported_reasons(PreprocessType.MLAPO):
            return PreprocessType.MLAPO

        return None

    def _try_enable_type(self, pp_type: PreprocessType, act_dtype: torch.dtype) -> bool:
        reasons = self._get_fused_type_unsupported_reasons(pp_type)
        if self.qk_rope_head_dim == 0 and act_dtype != torch.bfloat16:
            reasons.append("NoPE PROLOG_V3 requires bfloat16 activations.")
        if reasons:
            for msg in reasons:
                logger.warning_once(msg)
            return False
        if pp_type is PreprocessType.PROLOG_V3:
            self._nope_native_indexer_query = (
                self.qk_rope_head_dim == 0 and self.has_indexer and not hasattr(self.indexer.wq_b, "weight_scale")
            )
            self._process_weights_for_fused_prolog_v3()
        else:
            self._process_weights_for_fused_mlapo(act_dtype)
        return True

    def _get_fused_type_unsupported_reasons(self, pp_type: PreprocessType) -> list[str]:
        reasons = []
        if self.qk_rope_head_dim == 0:
            reasons.extend(self._get_nope_prolog_unsupported_reasons(pp_type))
        if self.kv_a_layernorm is None or self.q_a_layernorm is None:
            reasons.append("Fused preprocessing requires q_a_layernorm and kv_a_layernorm.")
        if self.fused_qkv_a_proj is None:
            reasons.append("fused_qkv_a_proj is None, mlapo is disabled.")

        quant_method = self._get_layer_quant_method(self.fused_qkv_a_proj)
        qt = type(quant_method) if quant_method is not None else None
        if pp_type is PreprocessType.PROLOG_V3:
            # Prolog's indexer query can carry quantization scales independently
            # of the MLA weight type. Preserve the native query for an
            # unquantized indexer, including layers that later toggle skip_topk.
            if self.has_indexer:
                wq_b = getattr(self.indexer, "wq_b", None)
                if not hasattr(wq_b, "weight_scale") and not (self.qk_rope_head_dim == 0 and wq_b is not None):
                    reasons.append("PROLOG_V3 requires a quantized indexer query projection.")
            if self.enable_sparse_sfa_turboquant:
                reasons.append("PROLOG_V3 does not support the TurboQuant 4-bit latent cache.")
            if qt is None and self.enable_sparse_sfa_c8:
                reasons.append("PROLOG_V3: C8 sparse requires quantized MLAPO.")
            if getattr(self.q_proj, "_chunk_size", 0):
                reasons.append("PROLOG_V3 does not support chunked q_proj weights yet.")
        elif pp_type is PreprocessType.MLAPO:
            if self.enable_sparse_sfa_turboquant:
                reasons.append("MLAPO does not support the TurboQuant 4-bit latent cache.")
            elif self.enable_sparse_sfa_c8:
                reasons.append("MLAPO does not support sparse C8; use PROLOG_V3 instead.")

        return reasons

    def _get_nope_prolog_unsupported_reasons(self, pp_type: PreprocessType) -> list[str]:
        if pp_type != PreprocessType.PROLOG_V3:
            return ["NoPE fused preprocessing requires PROLOG_V3."]
        reasons = []
        if not get_current_hardware_profile().supports(HardwareCapability.SFA_NOPE_PROLOG_V3):
            reasons.append("NoPE PROLOG_V3 requires A2/A3 hardware.")
        if type(self._get_layer_quant_method(self.fused_qkv_a_proj)) is not AscendW8A8DynamicLinearMethod:
            reasons.append("NoPE PROLOG_V3 requires dynamic W8A8 projections.")
        if not self.enable_sparse_sfa_c8 or self.c8_cache_dtype != torch.int8:
            reasons.append("NoPE PROLOG_V3 requires --kv-cache-dtype int8.")
        if (self.qk_nope_head_dim, self.kv_lora_rank, self.q_lora_rank) not in SFA_NOPE_PROLOG_SUPPORTED_DIMS:
            reasons.append("NoPE PROLOG_V3 requires D=256, Hckv=512 and Hcq=1536/2048.")
        parallel_config = self.vllm_config.parallel_config
        if parallel_config.prefill_context_parallel_size != 1 or parallel_config.decode_context_parallel_size != 1:
            reasons.append("NoPE PROLOG_V3 does not support PCP/DCP.")
        return reasons

    def _process_weights_for_fused_prolog_v3(self) -> None:
        assert self.fused_qkv_a_proj is not None
        assert self.q_proj is not None

        self._prolog_v3_op = torch_npu.npu_mla_prolog_v3
        if not self.use_rope:
            # Resolve in the model worker before graph capture. CANN's V4
            # entry disables RoPE while preserving the learned tail dimension.
            from cann_ops_transformer import mla_prolog

            self._prolog_v3_op = mla_prolog

        qt = self._quant_type

        if qt is None:
            self.fused_qkv_a_proj.weight.data = ensure_nd_weight(self.fused_qkv_a_proj.weight.data).T

        fused_weight = self.fused_qkv_a_proj.weight.data
        if qt is AscendW8A8DynamicLinearMethod and self.enable_sparse_sfa_c8 and self.c8_cache_dtype == torch.int8:
            # Slice logical ND weights to avoid unsupported INT8 NZ TransData.
            fused_weight = torch_npu.npu_format_cast(fused_weight, ACL_FORMAT_FRACTAL_ND)
        weight_dq = fused_weight[..., : self.q_lora_rank].contiguous()
        weight_dkv_kr = fused_weight[..., self.q_lora_rank :].contiguous()
        if qt is not None:
            weight_uq_qr = self.q_proj.weight.data.contiguous()
        else:
            weight_uq_qr = ensure_nd_weight(self.q_proj.weight.data).T.contiguous()

        self.weight_dq = torch_npu.npu_format_cast(weight_dq, ACL_FORMAT_FRACTAL_NZ)
        self.weight_dkv_kr = torch_npu.npu_format_cast(weight_dkv_kr, ACL_FORMAT_FRACTAL_NZ)
        self.weight_uq_qr = torch_npu.npu_format_cast(weight_uq_qr, ACL_FORMAT_FRACTAL_NZ)

        if qt is AscendW8A8DynamicLinearMethod:
            q_scl = self.fused_qkv_a_proj.weight_scale[: self.q_lora_rank].contiguous()
            kv_scl = self.fused_qkv_a_proj.weight_scale[self.q_lora_rank :].contiguous()
            self.dequant_scale_w_dq = q_scl.view(1, -1).to(torch.float)
            self.dequant_scale_w_dkv_kr = kv_scl.view(1, -1).to(torch.float)
            self.dequant_scale_w_uq_qr = self.q_proj.weight_scale.data.view(1, -1).to(torch.float)
            if self.enable_sparse_sfa_c8:
                self.sfa_qsfa_k_nope_clip_alpha = torch.ones(
                    1,
                    dtype=torch.float32,
                    device=self.weight_dq.device,
                )
        elif qt is AscendW8A8MXFP8DynamicLinearMethod:
            w_scale = self.fused_qkv_a_proj.weight_scale
            w_scale = w_scale.transpose(0, 1)
            w_scale = w_scale.reshape(-1, w_scale.shape[1] * w_scale.shape[2])
            self.weight_dq_scale = w_scale[: self.q_lora_rank, ...]
            self.weight_dkv_kr_scale = w_scale[self.q_lora_rank :, ...]

            uq_scale = self.q_proj.weight_scale.data.transpose(0, 1)
            self.weight_uq_qr_scale = uq_scale.reshape(-1, uq_scale.shape[1] * uq_scale.shape[2])

        # Prepare Option C Split Pre-DSA weights before source layers are disposed.
        self._prepare_mega_pre_dsa_optc()

        # Same reasoning as kv_b_proj: once the fused projections are consumed by
        # PROLOG_V3 they are pure load sources, but discarding their storage
        # breaks the next layerwise reload, so RL keeps them.
        if (
            self.is_kv_consumer
            and not self.rl_weight_update_enabled
            and not getattr(self, "_nope_native_indexer_query", False)
        ):
            dispose_layer(self.fused_qkv_a_proj)
            dispose_layer(self.q_proj)
            torch.npu.empty_cache()

    # Processing the input parameters for MLAPO by reordering and transposing
    # QKV(and part of Q) weight, applying RoPE-related dimension transformations,
    # and handling quantization parameters.
    def _process_weights_for_fused_mlapo(self, act_dtype: torch.dtype):
        assert self.kv_a_proj_with_mqa is None
        assert self.fused_qkv_a_proj is not None

        kv_a_proj_wt = self.fused_qkv_a_proj.weight.data[..., self.q_lora_rank :].contiguous()
        q_a_proj_wt = self.fused_qkv_a_proj.weight.data[..., : self.q_lora_rank].contiguous()

        kv_a_proj_wt = kv_a_proj_wt.t().contiguous()
        kv_a_proj_wt = trans_rope_weight(kv_a_proj_wt, self.qk_rope_head_dim)
        kv_a_proj_wt = kv_a_proj_wt.t().contiguous()
        wd_qkv = torch.cat((kv_a_proj_wt, q_a_proj_wt), dim=-1)
        wd_qkv = wd_qkv.t().contiguous()
        wd_qkv = transdata(wd_qkv, block_size=(16, 32)).unsqueeze(0).contiguous()
        self.wd_qkv = torch_npu.npu_format_cast(wd_qkv, ACL_FORMAT_FRACTAL_NZ)

        kv_a_proj_deq_scl = self.fused_qkv_a_proj.deq_scale[self.q_lora_rank :].contiguous()
        q_a_proj_deq_scl = self.fused_qkv_a_proj.deq_scale[: self.q_lora_rank].contiguous()
        kv_a_proj_deq_scl = kv_a_proj_deq_scl.reshape(self.kv_lora_rank + self.qk_rope_head_dim, -1).contiguous()
        kv_a_proj_deq_scl = trans_rope_weight(kv_a_proj_deq_scl, self.qk_rope_head_dim)
        kv_a_proj_deq_scl = kv_a_proj_deq_scl.view(self.kv_lora_rank + self.qk_rope_head_dim).contiguous()
        self.deq_scale_qkv = torch.cat((kv_a_proj_deq_scl, q_a_proj_deq_scl), dim=-1).contiguous()

        kv_a_proj_qt_bias = self.fused_qkv_a_proj.quant_bias[self.q_lora_rank :].contiguous()
        q_a_proj_qt_bias = self.fused_qkv_a_proj.quant_bias[: self.q_lora_rank].contiguous()

        kv_a_proj_qt_bias = kv_a_proj_qt_bias.reshape(self.kv_lora_rank + self.qk_rope_head_dim, -1).contiguous()
        kv_a_proj_qt_bias = trans_rope_weight(kv_a_proj_qt_bias, self.qk_rope_head_dim)
        kv_a_proj_qt_bias = kv_a_proj_qt_bias.view(self.kv_lora_rank + self.qk_rope_head_dim).contiguous()
        self.quant_bias_qkv = torch.cat((kv_a_proj_qt_bias, q_a_proj_qt_bias), dim=-1).contiguous()

        wu_q = self.q_proj.weight.data
        wu_q = wu_q.t().reshape(self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1)
        wu_q = trans_rope_weight(wu_q, self.qk_rope_head_dim)
        wu_q = wu_q.reshape(self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim), -1)
        wu_q = transdata(wu_q, block_size=(16, 32)).unsqueeze(0).contiguous()
        self.wu_q = torch_npu.npu_format_cast(wu_q, ACL_FORMAT_FRACTAL_NZ)

        qb_deq_scl = self.q_proj.deq_scale.data
        qb_deq_scl = qb_deq_scl.reshape(self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1)
        qb_deq_scl = trans_rope_weight(qb_deq_scl, self.qk_rope_head_dim)
        self.qb_deq_scl = qb_deq_scl.reshape(self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim))

        qb_qt_bias = self.q_proj.quant_bias.data
        qb_qt_bias = qb_qt_bias.reshape(self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1)
        qb_qt_bias = trans_rope_weight(qb_qt_bias, self.qk_rope_head_dim)
        self.qb_qt_bias = qb_qt_bias.reshape(self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim))

        device = self.q_proj.weight.device
        self.gamma1 = self.q_a_layernorm.weight.data  # type: ignore[union-attr]
        self.beta1 = self.q_a_layernorm.bias.data  # type: ignore[union-attr]
        self.gamma2 = self.kv_a_layernorm.weight.data  # type: ignore[union-attr]
        self.quant_scale0 = self.fused_qkv_a_proj.input_scale.data
        self.quant_offset0 = self.fused_qkv_a_proj.input_offset.data
        self.quant_scale1 = self.q_proj.input_scale.data
        self.quant_offset1 = self.q_proj.input_offset.data
        self.ctkv_scale = torch.tensor([1], dtype=act_dtype, device=device)
        self.q_nope_scale = torch.tensor([1], dtype=act_dtype, device=device)

        # On KV consumers (decode-only) MLAPO uses the transformed weights built above;
        # the original fused_qkv_a_proj/q_proj weights and quant params are no longer
        # referenced, so drop them to save memory.
        if (
            self.vllm_config.kv_transfer_config is not None
            and self.vllm_config.kv_transfer_config.is_kv_consumer
            and self.vllm_config.scheduler_config.max_num_batched_tokens <= MLAPO_MAX_SUPPORTED_TOKENS
        ):
            self.fused_qkv_a_proj.weight = None
            self.fused_qkv_a_proj.deq_scale = None
            self.fused_qkv_a_proj.quant_bias = None
            self.q_proj.weight = None
            self.q_proj.deq_scale = None
            self.q_proj.quant_bias = None
            torch.npu.empty_cache()

    def forward_mha(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: M,
        k_scale: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        raise NotImplementedError("forward_mha is not supported for SFA attention. Use forward() instead.")

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: M,
        layer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError("forward_mqa is not supported for SFA attention. Use forward() instead.")

    def rope_single(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_rope:
            return x
        B, N, D = x.shape
        S = 1
        x = x.view(B, N, S, D)
        x = torch_npu.npu_interleave_rope(x, cos, sin)
        return x.view(B, N, D)

    def exec_kv(
        self,
        kv_no_split: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        kv_cache: tuple,
        slots: torch.Tensor,
        attn_metadata: M,
        *,
        defer_wait: bool = False,
    ) -> tuple | Callable[[], tuple]:
        """Prepare KV once; optionally defer completion until after Q projection."""
        gather_kv = self.pcp_enabled and needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded)
        if gather_kv and self.qk_rope_head_dim == 0:
            # NoPE projects actual tokens, but slots retain the padded rank stride.
            pad = attn_metadata.num_input_tokens - kv_no_split.shape[0]
            if pad < 0:
                raise ValueError("SFA PCP KV exceeds the rank-local padded token count.")
            if pad:
                kv_no_split = nn.functional.pad(kv_no_split, (0, 0, 0, pad))
        local_rows = kv_no_split.shape[0]
        replicated = 0
        inputs: tuple[torch.Tensor, ...] = (kv_no_split,)
        pending: tuple[tuple[torch.Tensor, torch.distributed.Work | None], ...] = ()
        sends: tuple[torch.Tensor, ...] = ()
        if gather_kv:
            replicated = get_pcp_num_replicated_tokens(attn_metadata.num_decode_tokens or 0, self.is_pcp_decode_sharded)
            assert 0 <= replicated <= local_rows
            if self.qk_rope_head_dim:
                assert cos is not None and sin is not None
                inputs = (kv_no_split, cos, sin)
            assert all(value.shape[0] == local_rows for value in inputs)
            # Preserve replicated/draft decode writes without submitting a collective.
            if slots.shape[0] <= local_rows or replicated == local_rows:
                inputs = tuple(value[:replicated] for value in inputs)
                slots = slots[:replicated]
            else:
                group = get_pcp_group()
                sends = tuple(value[replicated:].contiguous() for value in inputs)
                pending = tuple(all_gather_async(send, group) for send in sends)
                slots = slots[: group.world_size * local_rows]
                if replicated:
                    rank_slots = slots.view(group.world_size, local_rows)
                    slots = torch.cat((rank_slots[0, :replicated], rank_slots[:, replicated:].flatten()))
                if defer_wait:
                    logger.info_once("SFA PCP main KV AllGather overlaps MLA Q projection.")
        elif self.pcp_enabled:
            slots = slots[:local_rows]

        def finish():
            # Retain the contiguous sends until HCCL has finished reading them.
            _ = sends
            for _, work in pending:
                if work is not None:
                    work.wait()
            values = (
                tuple(
                    torch.cat((value[:replicated], gathered), dim=0) if replicated else gathered
                    for value, (gathered, _) in zip(inputs, pending)
                )
                if pending
                else inputs
            )
            if gather_kv:
                assert values[0].shape[0] == slots.numel(), (
                    "SFA PCP cache write requires one slot per gathered token: "
                    f"tokens={values[0].shape[0]}, slots={slots.numel()}."
                )
            gathered_cos, gathered_sin = values[1:] if len(values) > 1 else (cos, sin)
            return self._exec_kv_local(values[0], gathered_cos, gathered_sin, kv_cache, slots, attn_metadata)

        return finish if defer_wait else finish()

    def _exec_kv_local(
        self,
        kv_no_split: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        kv_cache: tuple,
        slots: torch.Tensor,
        attn_metadata: M,
    ):
        """Process and write KV whose PCP exchange has already completed."""
        if self.qk_rope_head_dim == 0 and not self.enable_sparse_sfa_c8:
            assert self.kv_a_layernorm is not None
            values = self.kv_a_layernorm(kv_no_split.reshape(-1, self.kv_lora_rank))
            if self.enable_sparse_sfa_hif8:
                # Per-tensor-quantize the latent KV to HIF8 with the layer's
                # static scale; the cache holds the raw HIFLOAT8 bytes.
                values = _hif8_quantize(values, self.hif8_kv_scale_reciprocal)
            cache = kv_cache[0]
            write_slots = slots[: values.shape[0]]
            values = values.to(cache.dtype)
            if cache.is_contiguous() or not self.enable_sparse_sfa_hif8:
                # Upstream keeps NoPE main KV pages packed; anything that is
                # not the HIF8 layout must merge into one flat view, and
                # view() rejects unmergeable pages.
                torch_npu.npu_scatter_nd_update_(
                    cache.view(-1, self.kv_lora_rank),
                    write_slots.view(-1, 1),
                    values,
                )
            else:
                # HIF8 stores half the bytes of the bf16 latent inside the
                # same shared physical page, so the MLA block stride is
                # larger than the HIF8 payload.
                write_dsa_cache(cache, values, write_slots)
            return None, None
        B = kv_no_split.shape[0]
        N = self.num_kv_heads
        S = 1
        # npu_kv_rmsnorm_rope_cache needs [B, N, S, D]
        kv_no_split = kv_no_split.view(B, N, S, self.kv_lora_rank + self.qk_rope_head_dim)
        cache_mode = "PA"
        # TQ4 must be checked before C8 because both return packed byte components.
        if self.enable_sparse_sfa_turboquant:
            assert self.kv_a_layernorm is not None
            assert self.turboquant is not None
            return turboquant_kv_rmsnorm_rope(
                kv_no_split,
                self.kv_a_layernorm.weight,
                cos,
                sin,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                turboquant=self.turboquant,
                epsilon=self.kv_a_layernorm.variance_epsilon,
                use_rope=self.use_rope,
            )

        # npu_kv_rmsnorm_rope_cache doesn't support C8 fp8 block quant;
        # all sparse-C8-SFA layers use custom_kv_rmsnorm_rope instead.
        if self.enable_sparse_sfa_c8:
            assert self.kv_a_layernorm is not None
            return custom_kv_rmsnorm_rope(
                kv_no_split,
                self.kv_a_layernorm.weight,
                cos,
                sin,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                epsilon=self.kv_a_layernorm.variance_epsilon,
                dst_type=self.c8_cache_dtype,
                tile_size=self.sfa_qsfa_tile_size,
                use_rope=self.use_rope,
            )

        torch_npu.npu_kv_rmsnorm_rope_cache(
            kv_no_split,
            self.kv_a_layernorm.weight,  # type: ignore[union-attr]
            cos,
            sin,
            _int64_kv_slots(slots, attn_metadata),
            kv_cache[1],
            kv_cache[0],
            epsilon=self.kv_a_layernorm.variance_epsilon,  # type: ignore[union-attr]
            cache_mode=cache_mode,
        )
        return None, None

    # Return `ql_nope`, `q_pe`
    def _q_proj_and_k_up_proj(self, x):
        q_nope, q_pe = (
            self.q_proj(x)[0]
            .view(-1, self.local_num_heads, self.qk_head_dim)
            .split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        )

        if (
            q_nope.dtype in [torch.float16, torch.bfloat16]
            and hasattr(torch_npu, "npu_transpose_batchmatmul")
            and q_nope.shape[0] < TRANSPOSE_BMM_MAX_SUPPORTED_DIM
        ):
            # Convert from (B, N, P) to (N, B, P) and multiply
            # (N, B, P) x (N, P, L) -> (B, N, L)
            ql_nope = torch_npu.npu_transpose_batchmatmul(
                q_nope,
                self.W_UK_T,
                perm_x1=(1, 0, 2),
                perm_x2=(0, 1, 2),
                perm_y=(1, 0, 2),
            )
        else:
            # Fallback for torch_npu builds without the fused op, unsupported
            # dtypes, or a token dim beyond the operand limit.
            # Convert from (B, N, P) to (N, B, P)
            q_nope = q_nope.transpose(0, 1)
            # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
            ql_nope = torch.bmm(q_nope, self.W_UK_T)
            # Convert from (N, B, L) to (B, N, L)
            ql_nope = ql_nope.transpose(0, 1)
        return ql_nope, q_pe

    def _v_up_proj(self, x):
        if hasattr(torch_npu, "npu_transpose_batchmatmul"):
            # (B, N, L) -> operator transposes internally -> (B, N, V)
            x = x.view(-1, self.local_num_heads, self.kv_lora_rank)
            x = torch_npu.npu_transpose_batchmatmul(x, self.W_UV, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
            # (B, N, V) -> (B, N * V)
            x = x.reshape(-1, self.local_num_heads * self.v_head_dim)
        else:
            # (B, N, L) -> (N, B, L)
            x = x.view(-1, self.local_num_heads, self.kv_lora_rank).transpose(0, 1)
            # (N, B, L) x (N, L, V) -> (N, B, V)
            x = torch.bmm(x, self.W_UV)
            # (N, B, V) -> (B, N * V)
            x = x.transpose(0, 1).reshape(-1, self.local_num_heads * self.v_head_dim)
        return x

    def _sfa_preprocess_prolog_v3(
        self,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        slot_mapping: torch.Tensor,
        *,
        attn_metadata: M | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        if self.qk_rope_head_dim == 0:
            slot_mapping = slot_mapping[: hidden_states.shape[0]]
        assert slot_mapping.numel() == hidden_states.shape[0], (
            "SFA Prolog V3 requires one cache index per input token, "
            f"got token_x={hidden_states.shape[0]} and cache_index={slot_mapping.numel()}."
        )
        assert self.q_a_layernorm is not None, "q_a_layernorm must be initialized for PROLOG_V3"
        assert self.kv_a_layernorm is not None, "kv_a_layernorm must be initialized for PROLOG_V3"

        qt = self._quant_type
        use_c8 = self.enable_sparse_sfa_c8

        common: dict[str, Any] = dict(
            weight_dq=self.weight_dq,
            weight_uq_qr=self.weight_uq_qr,
            weight_uk=self.W_UK_T,
            weight_dkv_kr=self.weight_dkv_kr,
            rmsnorm_gamma_cq=self.q_a_layernorm.weight.data,
            rmsnorm_gamma_ckv=self.kv_a_layernorm.weight.data,
            rmsnorm_epsilon_cq=self.q_a_layernorm.variance_epsilon,
            rmsnorm_epsilon_ckv=self.kv_a_layernorm.variance_epsilon,
            query_norm_flag=self.has_indexer and not getattr(self, "_nope_native_indexer_query", False),
            qc_qr_scale=1.0,
            kc_scale=1.0,
            cache_mode="PA_BSND",
            query_quant_mode=0,
        )
        kv_cache_nope = kv_cache[0]
        extra_kwargs: dict[str, Any] = {}
        if use_c8:
            extra_kwargs.update(
                ckvkr_repo_mode=1,
                quant_scale_repo_mode=1,
                tile_size=self.sfa_qsfa_tile_size,
                k_nope_clip_alpha=self.sfa_qsfa_k_nope_clip_alpha,
            )
            kr_cache = self.sfa_qsfa_kr_cache_dummy
        else:
            kr_cache = kv_cache[1]
        if self.qk_rope_head_dim == 0:
            assert attn_metadata is not None
            kv_cache_nope = _view_cache_as_operator_pages(kv_cache_nope, attn_metadata.block_size)
            cos = sin = hidden_states[:, :0]
        elif self.use_rope:
            assert cos is not None and sin is not None
            cos = cos.view(cos.shape[0], cos.shape[-1])
            sin = sin.view(sin.shape[0], sin.shape[-1])
        else:
            cos = sin = None
        # Cache the cast once per step, including equivalent DCP slot views.
        cache_index = (
            _int64_kv_slots(slot_mapping, attn_metadata) if attn_metadata is not None else slot_mapping.to(torch.int64)
        ).view(-1)

        if qt is not None:
            if qt is AscendW8A8MXFP8DynamicLinearMethod:
                token_x, ds = torch_npu.npu_dynamic_mx_quant(hidden_states, dst_type=torch.float8_e4m3fn)
                branch = dict(
                    dequant_scale_x=ds.reshape(token_x.shape[0], -1).view(torch.float8_e8m0fnu),
                    dequant_scale_w_dq=self.weight_dq_scale.view(torch.float8_e8m0fnu),
                    dequant_scale_w_uq_qr=self.weight_uq_qr_scale.view(torch.float8_e8m0fnu),
                    dequant_scale_w_dkv_kr=self.weight_dkv_kr_scale.view(torch.float8_e8m0fnu),
                    weight_quant_mode=3,
                )
            else:
                assert qt is AscendW8A8DynamicLinearMethod, (
                    f"PROLOG_V3 only supports W8A8Dynamic or W8A8MXFP8 quant, "
                    f"got {qt}. Did _resolve_preprocess_type allow a new quant type?"
                )
                token_x, dequant_x = torch_npu.npu_dynamic_quant(hidden_states.contiguous())
                branch = dict(
                    dequant_scale_x=dequant_x.view(-1, 1),
                    dequant_scale_w_dq=self.dequant_scale_w_dq,
                    dequant_scale_w_uq_qr=self.dequant_scale_w_uq_qr,
                    dequant_scale_w_dkv_kr=self.dequant_scale_w_dkv_kr,
                    weight_quant_mode=2,
                )
        else:
            token_x = hidden_states
            branch = dict(
                dequant_scale_x=None,
                dequant_scale_w_dq=None,
                dequant_scale_w_uq_qr=None,
                dequant_scale_w_dkv_kr=None,
                weight_quant_mode=0,
            )

        ql_nope, q_pe, _, q_c, q_c_scale = self._prolog_v3_op(
            token_x=token_x,
            rope_sin=sin,
            rope_cos=cos,
            kv_cache=kv_cache_nope,
            kr_cache=kr_cache,
            cache_index=cache_index,
            kv_cache_quant_mode=3 if use_c8 else 0,
            **common,
            **branch,
            **extra_kwargs,
        )
        num_h = self.local_num_heads
        ql_nope = ql_nope.view(-1, num_h, self.kv_lora_rank)
        q_pe = q_pe.view(hidden_states.shape[0], num_h, self.qk_rope_head_dim)

        if getattr(self, "_nope_native_indexer_query", False):
            # KPool consumes the original BF16 query; Prolog's INT8 query would change its top-k inputs.
            assert self.fused_qkv_a_proj is not None
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            q_c = self.q_a_layernorm(qkv_lora[..., : self.q_lora_rank])
        elif self.has_indexer:
            if q_c is None:
                raise RuntimeError("MLA prolog did not return query_norm for SFA indexer.")
            q_c = q_c.view(-1, self.q_lora_rank)
            if q_c_scale is not None:
                if qt is AscendW8A8MXFP8DynamicLinearMethod:
                    q_c_scale = q_c_scale.view(-1, q_c_scale.shape[-1])
                    q_c = (q_c, q_c_scale)
                else:
                    q_c = (q_c, q_c_scale.view(-1))
        elif self._quant_type is None:
            q_c = None

        return hidden_states, ql_nope, q_pe, q_c

    def _sfa_preprocess_mlapo(
        self,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        num_input_tokens: int = 0,
        attn_metadata: M | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """A3 MLAPO via ``torch.ops._C_ascend.mla_preprocess`` (W8A8, ≤ 1024 tokens)."""
        k_nope, k_pe = kv_cache[0], kv_cache[1]
        ql_nope = torch.empty(
            (num_input_tokens, self.W_UK_T.shape[0], k_nope.shape[-1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        q_pe = torch.empty(
            (num_input_tokens, self.W_UK_T.shape[0], k_pe.shape[-1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        q_c = torch.empty(
            (num_input_tokens, self.q_lora_rank),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops._C_ascend.mla_preprocess(
            hidden_states,
            self.wd_qkv,
            self.deq_scale_qkv,
            self.gamma1,
            self.beta1,
            self.wu_q,
            self.qb_deq_scl,
            self.gamma2,
            cos,
            sin,
            self.W_UK_T,
            k_nope,
            k_pe,
            slot_mapping,
            quant_scale0=self.quant_scale0,
            quant_offset0=self.quant_offset0,
            bias0=self.quant_bias_qkv,
            quant_scale1=self.quant_scale1,
            quant_offset1=self.quant_offset1,
            bias1=self.qb_qt_bias,
            ctkv_scale=self.ctkv_scale,
            q_nope_scale=self.q_nope_scale,
            cache_mode="krope_ctkv",
            quant_mode="per_tensor_quant_asymm",
            enable_inner_out=True,
            q_out0=ql_nope,
            kv_cache_out0=k_nope,
            q_out1=q_pe,
            kv_cache_out1=k_pe,
            inner_out=q_c,
        )
        return hidden_states, ql_nope, q_pe, q_c

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata) -> None:
        """Allow an attention backend to supply indexer selection metadata."""
        return

    def _get_indexcache_topk_indices(self, num_tokens: int) -> torch.Tensor:
        if self.topk_indices_buffer is None:
            raise RuntimeError("IndexCache requires topk_indices_buffer when skip_topk is enabled.")
        topk_indices = self.topk_indices_buffer[:num_tokens]
        if topk_indices.dim() == 2:
            topk_indices = topk_indices.unsqueeze(1)
        return topk_indices

    def _update_indexcache_topk_indices(self, topk_indices: torch.Tensor) -> None:
        if self.topk_indices_buffer is None:
            return
        num_tokens = topk_indices.shape[0]
        topk_tokens = topk_indices.shape[-1]
        topk_indices_to_cache = topk_indices
        topk_indices_buffer = self.topk_indices_buffer[:num_tokens, :topk_tokens]
        if topk_indices_to_cache.dim() == 3 and topk_indices_buffer.dim() == 2:
            assert topk_indices_to_cache.shape[1] == 1
            topk_indices_to_cache = topk_indices_to_cache.squeeze(1)
        topk_indices_buffer.copy_(topk_indices_to_cache)

    def _tq_rotate_query(self, ql_nope: torch.Tensor, q_pe: torch.Tensor) -> torch.Tensor:
        assert self.turboquant is not None
        rotated = self.turboquant.forward(ql_nope)
        return torch.cat([rotated, q_pe], dim=-1).contiguous()

    def _turboquant_sfa(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
        sparse_mode: int,
        return_softmax_lse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        # TQ4 is a quantization type of this operator rather than a separate one.
        # Call it through torch_npu, i.e. the operator that ships with CANN,
        # instead of this repo's csrc binding of the same name.
        kwargs = {
            "key_dequant_scale": None,
            "value_dequant_scale": None,
            "block_table": block_table,
            "actual_seq_lengths_query": actual_seq_lengths_query,
            "actual_seq_lengths_kv": actual_seq_lengths_kv,
            "scale_value": self.scale,
            "key_quant_mode": TQ_QUANT_MODE,
            "value_quant_mode": TQ_QUANT_MODE,
            "sparse_block_size": 1,
            "layout_query": "TND",
            "layout_kv": "PA_BSND",
            "sparse_mode": sparse_mode,
            "attention_mode": 2,
            "quant_scale_repo_mode": 1,
            "tile_size": TQ_TILE_SIZE,
            "rope_head_dim": self.qk_rope_head_dim,
        }
        if return_softmax_lse:
            kwargs["return_softmax_lse"] = True
        result = torch_npu.npu_kv_quant_sparse_flash_attention(query, kv, kv, topk_indices, **kwargs)
        return result if isinstance(result, tuple) else (result, None, None)

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        if self.enable_sparse_sfa_turboquant:
            attn_out, _, _ = self._turboquant_sfa(
                self._tq_rotate_query(ql_nope, q_pe),
                kv_cache[0],
                topk_indices,
                attn_metadata.block_table if block_table is None else block_table,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                sparse_mode=3,
            )
            assert self.turboquant is not None
            return self.turboquant.inverse(attn_out)
        if self.qk_rope_head_dim == 0 and not self.enable_sparse_sfa_c8:
            hif8_scales = None
            if self.enable_sparse_sfa_hif8:
                hif8_scales = (self.hif8_q_scale_reciprocal, self.hif8_q_descale, self.hif8_kv_descale)
            return sparse_mla(ql_nope, kv_cache[0], topk_indices, attn_metadata, self.scale, hif8_scales=hif8_scales)
        if self.qk_rope_head_dim == 0:
            # Present packed NoPE cache with the logical page size used by its metadata.
            cache = kv_cache[0]
            kv_cache = (cache.view(-1, attn_metadata.block_size, *cache.shape[2:]), *kv_cache[1:])
        output = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            ql_nope,
            q_pe,
            kv_cache,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=block_table,
        )
        return output

    def _store_packed_kv_cache(
        self,
        k_pe: torch.Tensor | None,
        k_nope: torch.Tensor | None,
        knope_scale: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, ...],
        slot_mapping_sfa: torch.Tensor,
        attn_metadata: M,
    ) -> None:
        """Store the packed C8 or TurboQuant KV produced by native preprocessing."""
        assert k_pe is not None
        assert k_nope is not None
        assert knope_scale is not None
        if (
            self.pcp_enabled
            and slot_mapping_sfa.numel() != k_nope.shape[0]
            and needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded)
        ):
            replicated_tokens = get_pcp_num_replicated_tokens(
                attn_metadata.num_decode_tokens, self.is_pcp_decode_sharded
            )
            if replicated_tokens:
                pcp_size = get_pcp_group().world_size
                local_tokens = attn_metadata.num_input_tokens
                rank_slots = slot_mapping_sfa[: pcp_size * local_tokens].view(pcp_size, local_tokens)
                # Native preprocessing deduplicates decode KV before gathering
                # prefill rows. Deferred packed writes must use the same order.
                slot_mapping_sfa = torch.cat(
                    (rank_slots[0, :replicated_tokens], rank_slots[:, replicated_tokens:].reshape(-1))
                )
        packed_kv = torch.cat(
            [
                k_nope.view(-1, k_nope.shape[-1]),
                # Flatten leading dimensions even when the RoPE feature dimension is zero.
                k_pe.flatten(0, -2),
                knope_scale.view(-1, knope_scale.shape[-1]),
            ],
            dim=-1,
        )
        packed_head_dim = self.sfa_qsfa_packed_kv_head_dim
        assert packed_kv.shape[-1] == packed_head_dim
        packed_kv = packed_kv.view(-1, packed_head_dim)
        DeviceOperator.scatter_cache(
            kv_cache[0].view(-1, packed_head_dim),
            slot_mapping_sfa[: packed_kv.shape[0]].view(-1, 1),
            packed_kv,
        )

    def _sync_pcp_kv_cache(self, kv_cache: tuple[torch.Tensor, ...], attn_metadata: M) -> None:
        local_slots = attn_metadata.pcp_prolog_local_slots
        global_slots = attn_metadata.pcp_prolog_global_slots
        assert local_slots is not None and global_slots is not None
        if not global_slots.numel():
            return
        num_replicated_tokens = get_pcp_num_replicated_tokens(
            attn_metadata.num_decode_tokens or 0, self.is_pcp_decode_sharded
        )
        # Same stream orders the fused cache write, pack, collective and scatter.
        # C8 packs quantized K, BF16 RoPE and scales into the first cache.
        # The remaining tensors belong to the indexer and synchronize separately.
        main_cache = kv_cache[:1] if self.enable_sparse_sfa_c8 else kv_cache[:2]
        packed = copy_pcp_kv_cache(main_cache, local_slots[num_replicated_tokens:])
        group = get_pcp_group()
        gathered = group.all_gather(packed, dim=0)
        if self.enable_sparse_sfa_c8:
            # Preserve packed K, RoPE and scale bytes, including FP8 storage.
            # The paired scatter writes the same payload to the same cache.
            packed_kv = gathered.unsqueeze(1)
            cache_bytes = main_cache[0].view(torch.int8)
            key, value = packed_kv, packed_kv
            key_cache, value_cache = cache_bytes, cache_bytes
        else:
            k_nope, k_pe = gathered.split([kv_cache[0].shape[-1], kv_cache[1].shape[-1]], dim=-1)
            key, value = k_nope.unsqueeze(1), k_pe.unsqueeze(1)
            key_cache, value_cache = kv_cache[0], kv_cache[1]
        DeviceOperator.reshape_and_cache(
            key=key,
            value=value,
            key_cache=key_cache,
            value_cache=value_cache,
            slot_mapping=global_slots,
        )

    def _on_query_ready(self, ql_nope: torch.Tensor, q_pe: torch.Tensor | None, attn_metadata: M) -> None:
        """Allow parallel implementations to start communication before packed KV writes."""

    def _on_kv_cache_written(self, kv_cache: tuple[torch.Tensor, ...], attn_metadata: M) -> None:
        """Allow parallel implementations to overlap communication with the indexer."""

    def _before_indexer(self, attn_metadata: M) -> None:
        """Order parallel attention communication before indexer cache gathers."""

    def _start_o_proj_weight_gather(self) -> None:
        """Prefetch PCP output weights after the cache-input collectives."""
        if self._parallel_o_proj is not None:
            self._parallel_o_proj.all_gather_weights()

    def _finalize_o_proj(
        self,
        attn_output: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if self._parallel_o_proj is not None:
            return self._parallel_o_proj.forward(attn_output, output)
        return self._project_o_proj_full(attn_output, output)

    def _project_o_proj_full(self, attn_output: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        output[...] = self.o_proj(attn_output)[0]
        return output

    def _project_finegrained_o(self, attn_output: torch.Tensor, output: torch.Tensor, capacity: int) -> None:
        # Preserve the pre-trim graph capacity: idle and live owners may have
        # different actual rows, and the graph bucket can exceed DP live rows.
        if attn_output.shape[0] < capacity:
            attn_output = nn.functional.pad(attn_output, (0, 0, 0, capacity - attn_output.shape[0]))
        output.copy_(self.o_proj(attn_output)[0][: output.shape[0]])

    def _forward_dummy(
        self, hidden_states: torch.Tensor, output: torch.Tensor, project_gate, o_capacity: int | None
    ) -> torch.Tensor:
        if project_gate is not None:
            finish_gate = project_gate()
            finish_gate()
        if o_capacity is not None:
            attn_output = hidden_states.new_zeros((o_capacity, self.local_num_heads * self.v_head_dim))
            self.o_proj(attn_output)
        return output.zero_()

    def _get_sfa_kv_slot_mapping(
        self,
        attn_metadata: M,
    ) -> torch.Tensor:
        if self.pcp_enabled:
            assert attn_metadata.pcp_slot_mapping is not None
            return attn_metadata.pcp_slot_mapping
        return attn_metadata.slot_mapping

    def _compose_sfa_kv_cache(self, kv_cache) -> tuple[torch.Tensor, ...] | None:
        """Compose split cache handles into the tuple expected by SFA kernels.

        ``kv_cache`` contains only the main MLA cache owned by the attention
        layer, while ``self.indexer.k_cache.kv_cache`` contains the cache owned
        by the indexer layer. Their possible layouts are:

        - neither cache uses C8:
          main ``(k_cache, v_cache)`` + indexer ``(indexer_k_cache,)``
          -> ``(k_cache, v_cache, indexer_k_cache)``
        - packed main cache only (C8 or TQ4):
          main ``(packed_kv_cache,)`` + indexer ``(indexer_k_cache,)``
          -> ``(packed_kv_cache, indexer_k_cache)``
        - LI C8 only:
          main ``(k_cache, v_cache)`` +
          indexer ``(indexer_k_cache, indexer_scale_cache)``
          -> ``(k_cache, v_cache, indexer_k_cache, indexer_scale_cache)``
        - packed main cache and LI C8:
          main ``(packed_kv_cache,)`` +
          indexer ``(indexer_k_cache, indexer_scale_cache)``
          -> ``(packed_kv_cache, indexer_k_cache, indexer_scale_cache)``

        Static shared-index layers have no runtime indexer cache;
        for those layers, the main cache tuple is returned unchanged.
        """
        # TODO: Remove this recomposition once SFA kernels accept split
        # main/indexer cache handles directly. The allocator now owns them as
        # separate cache specs, while the current kernel path still expects the
        # legacy combined tuple layout.
        main_cache = kv_cache
        if main_cache is None:
            return None
        if self.qk_rope_head_dim == 0:
            # The page-strided allocator may retain an empty RoPE view for
            # the common MLA layout. It owns no storage and is not an input
            # to the NoPE operator.
            if len(main_cache) == 2 and main_cache[1].numel() == 0:
                return (main_cache[0],)
            if len(main_cache) != 1:
                raise RuntimeError("NoPE SFA requires one latent KV cache tensor.")
            # The indexer owns and consumes its own cache. No LightningIndexer
            # cache layout is imposed on this attention operator.
            return main_cache
        if not self.runtime_has_indexer:
            return main_cache

        # Sparse KV offload registers the main MLA cache as a 6-tuple
        # (k_npu, v_npu, k_cpu, v_cpu, topk_buffer_k, topk_buffer_v); the
        # attention kernels only consume the leading NPU pair.
        if len(main_cache) == OFFLOAD_KV_CACHE_TUPLE_LEN:
            main_cache = (main_cache[OFFLOAD_K_CACHE_NPU_INDEX], main_cache[OFFLOAD_V_CACHE_NPU_INDEX])

        indexer_cache = self.indexer.k_cache.kv_cache
        if indexer_cache is None:
            raise RuntimeError(f"SFA indexer cache is not initialized or bound. layer_name={self.layer_name}.")

        expected_main_tensors = 1 if self.uses_packed_sfa_main_cache else 2
        if len(main_cache) != expected_main_tensors:
            raise RuntimeError(
                f"SFA main cache expects {expected_main_tensors} tensor(s), "
                f"got {len(main_cache)} for layer_name={self.layer_name}."
            )

        expected_indexer_tensors = self.indexer.num_cache_tensors
        if len(indexer_cache) != expected_indexer_tensors:
            raise RuntimeError(
                f"SFA indexer cache expects {expected_indexer_tensors} tensor(s), "
                f"got {len(indexer_cache)} for layer_name={self.layer_name}."
            )
        return (*main_cache, *indexer_cache)

    def _get_indexer_attn_metadata(self) -> Any | None:
        """Fetch the indexer cache layer's own metadata, built by the indexer
        backend's builder; ``None`` when this layer has no runtime indexer."""
        if not self.runtime_has_indexer:
            return None
        own_prefix = self.indexer.k_cache.prefix
        prefixes = [own_prefix]
        kv_sharing_target = getattr(self, "kv_sharing_target_layer_name", None)
        if kv_sharing_target is not None:
            # Prefer the sharing target's cache view, but keep the draft
            # indexer's own independently built metadata as a valid fallback.
            # Some proposers register the draft indexer as its own metadata
            # dependency even when the physical cache is shared.
            target_base = kv_sharing_target.removesuffix(".attn")
            prefixes = [f"{target_base}.indexer.k_cache", own_prefix]
        forward_metadata = get_forward_context().attn_metadata
        indexer_metadata = None
        if isinstance(forward_metadata, dict):
            for prefix in prefixes:
                indexer_metadata = forward_metadata.get(prefix)
                if indexer_metadata is not None:
                    break
        if indexer_metadata is None:
            raise RuntimeError(
                f"No metadata was built for the indexer cache layer prefixes={prefixes}. layer_name={self.layer_name}."
            )
        return indexer_metadata

    def forward(
        self,
        layer_name,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: M,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if self._parallel_o_proj is None:
            return self._forward_impl(layer_name, hidden_states, kv_cache, attn_metadata, output)
        # A short prefill shard can look like decode locally. Preserve the
        # global prefill decision so every PCP rank selects the same mode.
        has_prefill = attn_metadata is not None and (
            attn_metadata.pcp_has_global_prefill
            or attn_metadata.attn_state
            not in {
                AscendAttentionState.DecodeOnly,
                AscendAttentionState.SpecDecoding,
            }
        )
        needs_global_metadata = attn_metadata is not None and (has_prefill or self.is_pcp_decode_sharded)
        with self._parallel_o_proj.batch(needs_global_metadata=needs_global_metadata, has_prefill=has_prefill):
            return self._forward_impl(layer_name, hidden_states, kv_cache, attn_metadata, output)

    def _forward_impl(
        self,
        layer_name,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: M,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if self.enable_sparse_sfa_turboquant:
            assert self.turboquant is not None
            # Build the transform tensors outside graph capture.
            self.turboquant._initialize(hidden_states.device)
        o_capacity = None
        if isinstance(getattr(self.o_proj, "custom_op", None), OProjRowParallelOp):
            o_capacity = hidden_states.shape[0]
            dp_tokens = _EXTRA_CTX.max_tokens_across_dp
            if dp_tokens is not None:
                o_capacity = max(o_capacity, dp_tokens)
        begin_gate = getattr(self, "begin_gate", None)
        # Gather before NoPE trims live rows so idle and active ranks send the same shape.
        # MegaDSA issues its own G all-gather. Keep the original padded input
        # for native ranks, including dummy and unsupported graph buckets.
        defer_gate = (
            begin_gate is not None
            and getattr(self, "_mega_dsa", None) is not None
            and attn_metadata is not None
            and self.qk_rope_head_dim != 0
        )
        project_gate = begin_gate(hidden_states) if begin_gate is not None and not defer_gate else None
        if attn_metadata is None:
            return self._forward_dummy(hidden_states, output, project_gate, o_capacity)

        if self.qk_rope_head_dim == 0:
            num_tokens = min(hidden_states.shape[0], attn_metadata.slot_mapping.shape[0])
            if get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL:
                if self.vllm_config.parallel_config.prefill_context_parallel_size > 1 and needs_pcp_kv_gather(
                    attn_metadata, self.is_pcp_decode_sharded
                ):
                    # Empty and uneven PCP ranks must keep the same padded
                    # rows for KV gathers and O-projection collectives.
                    num_tokens = min(num_tokens, attn_metadata.num_input_tokens)
                else:
                    num_tokens = min(num_tokens, attn_metadata.num_actual_tokens)
            if num_tokens == 0:
                return self._forward_dummy(hidden_states, output, project_gate, o_capacity)

            hidden_states = hidden_states[:num_tokens]
        gate_hidden_states = hidden_states if self.g_proj is not None else None

        composed_kv_cache = self._compose_sfa_kv_cache(kv_cache)
        assert composed_kv_cache is not None
        kv_cache = composed_kv_cache

        cos = attn_metadata.cos
        sin = attn_metadata.sin
        slot_mapping_sfa = self._get_sfa_kv_slot_mapping(attn_metadata)
        indexer_attn_metadata = self._get_indexer_attn_metadata()
        mega_dsa = getattr(self, "_mega_dsa", None)
        if (
            mega_dsa is not None
            and attn_metadata.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
            and mega_dsa.supports(hidden_states, output, kv_cache, attn_metadata, indexer_attn_metadata)
        ):
            wait_for_kv_layer_from_connector(layer_name)
            if self.layerwise_kv_cache_hook is not None:
                self.layerwise_kv_cache_hook.wait_for_layer(layer_name)
            with attention_transfer_window():
                mega_dsa(hidden_states, output, kv_cache, attn_metadata, indexer_attn_metadata)
            notify_kv_cache_written(self.layer_name or "")
            maybe_save_kv_layer_to_connector(layer_name, list(kv_cache))
            return output

        if defer_gate:
            project_gate = begin_gate(hidden_states)

        # Inputs and outputs may be padded for CUDA graphs
        num_input_tokens = hidden_states.shape[0] if self.qk_rope_head_dim == 0 else attn_metadata.num_input_tokens
        actual_seq_lengths_query = attn_metadata.cum_query_lens
        actual_seq_lengths_key = attn_metadata.seq_lens
        topk_num_tokens = num_input_tokens or hidden_states.shape[0]

        fused_type: PreprocessType = self.preprocess_type
        # PROLOG_V3 serves every attention state (decode, spec decoding and
        # prefill); only MLAPO carries a per-call token-count limit.
        if self.preprocess_type == PreprocessType.MLAPO and num_input_tokens > MLAPO_MAX_SUPPORTED_TOKENS:
            fused_type = PreprocessType.NATIVE

        # IMPORTANT!
        # NOTE: With PIECEWISE ACL graphs, this method is executed in
        # eager-mode PyTorch. Even view and slice operations can add CPU
        # overhead without launching NPU kernels. Minimize PyTorch operations
        # in this method and benchmark changes to avoid regressions.
        # Inputs and outputs may contain DP or graph padding. Keep the
        # preallocated output for the caller while running attention only on
        # the token rows described by metadata, matching upstream backends.
        hidden_states = hidden_states[:num_input_tokens]
        if gate_hidden_states is not None:
            gate_hidden_states = gate_hidden_states[:num_input_tokens]

        if fused_type == PreprocessType.NATIVE and gate_hidden_states is not None:
            gate_hidden_states = hidden_states

        indexer_impl = getattr(self.indexer, "impl", self.indexer)
        use_optc_pre_dsa = (
            getattr(self, "_optc_pre_dsa_ready", False)
            and fused_type == PreprocessType.PROLOG_V3
            and attn_metadata.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
            and not self.pcp_enabled
            and not self.skip_topk
            and self.runtime_has_indexer
            and indexer_attn_metadata is not None
            and indexer_attn_metadata.kv_gather_block_ids is None
            and not getattr(indexer_impl, "_sharded_dcp", False)
            and getattr(indexer_attn_metadata, "topk_selector", None) is None
            and attn_metadata.num_actual_tokens > 0
            and num_input_tokens > 0
        )

        if use_optc_pre_dsa:
            self._start_o_proj_weight_gather()
            wait_for_kv_layer_from_connector(layer_name)
            if self.layerwise_kv_cache_hook is not None:
                self.layerwise_kv_cache_hook.wait_for_layer(layer_name)
            assert indexer_attn_metadata is not None
            slots_sfa_i64 = _int64_kv_slots(slot_mapping_sfa, attn_metadata)[:num_input_tokens]
            slots_idx_i32 = _int32_idx_slots(indexer_attn_metadata.slot_mapping, indexer_attn_metadata)[
                :num_input_tokens
            ]
            q_sfa_packed, q_li_fp8, q_li_scale, weights_f32 = self._run_mega_pre_dsa_optc_split(
                hidden_states, kv_cache, slots_sfa_i64, slots_idx_i32
            )
            self._on_kv_cache_written(kv_cache, attn_metadata)
            finish_gate = project_gate() if project_gate is not None else None
            self._prepare_indexer_metadata(indexer_attn_metadata, attn_metadata)
            self._before_indexer(attn_metadata)
            topk_indices = DeviceOperator.indexer_select_post_process(
                q_li_fp8,
                q_li_scale,
                (num_input_tokens, 32, 128),
                weights_f32,
                self.indexer.k_cache.kv_cache,
                INDEXER_K_CACHE_SLOT,
                INDEXER_SCALE_CACHE_SLOT,
                indexer_attn_metadata,
                indexer_attn_metadata.actual_seq_lengths_query,
                indexer_attn_metadata.actual_seq_lengths_key,
                True,
                False,
                indexer_impl.use_torch_npu_lightning_indexer,
                topk=self.indexer.topk_tokens,
            )
            if self.use_index_cache:
                self._update_indexcache_topk_indices(topk_indices)
            notify_kv_cache_written(self.layer_name or "")
            with attention_transfer_window():
                attn_output = DeviceOperator._execute_kv_quant_sparse_flash_attention_vllm(
                    self,
                    ql_nope=q_sfa_packed[..., : self.kv_lora_rank],
                    q_pe=None,
                    kv=kv_cache[0],
                    block_table=attn_metadata.block_table,
                    topk_indices=topk_indices,
                    actual_seq_lengths_query=actual_seq_lengths_query,
                    actual_seq_lengths_key=actual_seq_lengths_key,
                    sparse_mode=3,
                    return_lse=False,
                    packed_query=q_sfa_packed,
                )
                if isinstance(attn_output, tuple):
                    attn_output = attn_output[0]
            attn_output = self._v_up_proj(attn_output)
        else:
            if fused_type != PreprocessType.NATIVE:
                self._start_o_proj_weight_gather()
                # Keep the raw hidden states for the indexer's k path: the fused
                # preprocess below returns new tensors and does not modify this
                # one in place.
                k_hidden_states = hidden_states if self.runtime_has_indexer else None
                wait_for_kv_layer_from_connector(layer_name)
                if self.layerwise_kv_cache_hook is not None:
                    # The fused preprocess is the first operation that may read or
                    # update the paged SFA and LI caches.
                    self.layerwise_kv_cache_hook.wait_for_layer(layer_name)

                gather_pcp_kv = self.pcp_enabled and needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded)
                fused_slots = slot_mapping_sfa
                if gather_pcp_kv:
                    fused_slots = attn_metadata.pcp_prolog_local_slots
                    assert fused_slots is not None and attn_metadata.pcp_prolog_global_slots is not None, (
                        "PCP fused preprocessing requires slots prepared by the metadata builder."
                    )
                if fused_type == PreprocessType.PROLOG_V3:
                    if self.pcp_enabled and not gather_pcp_kv:
                        # Reuse the builder's local view to cache the int64 conversion across layers.
                        fused_slots = attn_metadata.slot_mapping
                    hidden_states, ql_nope, q_pe, q_c = self._sfa_preprocess_prolog_v3(
                        hidden_states=hidden_states,
                        kv_cache=kv_cache,
                        cos=cos,
                        sin=sin,
                        # npu_mla_prolog_v3 requires int64 cache indices; reuse
                        # the per-step conversion so all layers of a step share
                        # one Cast kernel (the .to() inside is a no-op on int64).
                        slot_mapping=_int64_kv_slots(fused_slots, attn_metadata),
                        attn_metadata=attn_metadata,
                    )
                else:
                    hidden_states, ql_nope, q_pe, q_c = self._sfa_preprocess_mlapo(
                        hidden_states=hidden_states,
                        kv_cache=kv_cache,
                        cos=cos,
                        sin=sin,
                        slot_mapping=fused_slots,
                        num_input_tokens=num_input_tokens,
                        attn_metadata=attn_metadata,
                    )
                if gather_pcp_kv:
                    self._sync_pcp_kv_cache(kv_cache, attn_metadata)
                self._on_query_ready(ql_nope, q_pe, attn_metadata)
                self._on_kv_cache_written(kv_cache, attn_metadata)
            # native
            else:
                assert self.fused_qkv_a_proj is not None, "q lora is required for DSA."
                qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
                q_c, kv_no_split = qkv_lora.split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
                assert self.q_a_layernorm is not None, "q_a_layernorm must be initialized"
                q_c = self.q_a_layernorm(q_c)

                # The prepared hidden states feed the indexer's k path (same stage
                # as the weights path input).
                k_hidden_states = hidden_states if self.runtime_has_indexer else None

                wait_for_kv_layer_from_connector(layer_name)
                if self.layerwise_kv_cache_hook is not None:
                    # Q/KV projections above overlap the full-layer broadcast.
                    # Wait before the first main or indexer cache access.
                    self.layerwise_kv_cache_hook.wait_for_layer(layer_name)

                kv_outputs: Callable[[], tuple] | tuple
                kv_args = (kv_no_split, cos, sin, kv_cache, slot_mapping_sfa, attn_metadata)
                # Preserve immediate non-PCP writes, including offload subclass commits.
                kv_outputs = self.exec_kv(*kv_args, defer_wait=True) if self.pcp_enabled else self.exec_kv(*kv_args)
                # Prioritize cache inputs before weights consumed after attention.
                if self.runtime_has_indexer and hasattr(type(self.indexer), "prepare_pcp_hidden"):
                    assert k_hidden_states is not None and indexer_attn_metadata is not None
                    k_hidden_states = self.indexer.prepare_pcp_hidden(k_hidden_states, indexer_attn_metadata)
                self._start_o_proj_weight_gather()
                ql_nope, q_pe = self._q_proj_and_k_up_proj(q_c)
                if callable(kv_outputs):
                    kv_outputs = kv_outputs()
                k_pe, k_nope = kv_outputs[:2]
                knope_scale = kv_outputs[2] if len(kv_outputs) == 3 else None
                if self.qk_rope_head_dim:
                    q_pe = self.rope_single(q_pe, cos, sin)
                self._on_query_ready(ql_nope, q_pe, attn_metadata)

                if self.uses_packed_sfa_main_cache:
                    self._store_packed_kv_cache(k_pe, k_nope, knope_scale, kv_cache, slot_mapping_sfa, attn_metadata)
                self._on_kv_cache_written(kv_cache, attn_metadata)

            # Return G to its token owners while the indexer and attention run.
            finish_gate = project_gate() if project_gate is not None else None

            # A sharded-decode PCP rank can own no request but must still write
            # and gather KV with the other ranks.
            has_local_query = attn_metadata.num_actual_tokens > 0
            if self.runtime_has_indexer:
                # One unified indexer call: k path -> cache write -> top-k
                # selection (the selection kernel reads the freshly written
                # cache). MTP skip_topk layers still run the k path and the write
                # (compute_topk=False) so their cache stays up to date, then
                # reuse the shared top-k indices. Cache layout, RoPE, parallel
                # sequence lengths, and decode count all come from the indexer's
                # independently built metadata.
                assert k_hidden_states is not None
                assert indexer_attn_metadata is not None
                self._prepare_indexer_metadata(indexer_attn_metadata, attn_metadata)
                self._before_indexer(attn_metadata)
                topk_indices = self.indexer(
                    hidden_states,
                    q_c,
                    k_hidden_states,
                    indexer_attn_metadata,
                    compute_topk=not self.skip_topk
                    and (has_local_query or getattr(indexer_attn_metadata, "kv_gather_block_ids", None) is not None),
                )
                # Release pending indexer receive buffers after their consumer.
                k_hidden_states = None
                if self.skip_topk:
                    topk_indices = self._get_indexcache_topk_indices(topk_num_tokens)
                elif self.use_index_cache and has_local_query:
                    self._update_indexcache_topk_indices(topk_indices)
            elif self.skip_topk:
                # Static shared-index layers keep no runtime indexer cache and
                # only reuse the shared top-k indices.
                topk_indices = self._get_indexcache_topk_indices(topk_num_tokens)
            else:
                raise RuntimeError(f"skip_topk is False but indexer is None. layer_name={self.layer_name}.")

            # Notify for every layer that wrote the cache, not just indexer layers:
            # by this point all of the layer's KV (main + indexer) has been
            # scattered - indexer layers persisted it inside indexer.forward
            # above - so the connector can dispatch the PD pull.
            notify_kv_cache_written(self.layer_name or "")

            # Open the prefetch gate for every SFA layer. Some GLM-5.2 layers
            # reuse cached top-k indices and have no indexer, so recording this
            # inside the indexer's forward would leave their gate closed.
            with attention_transfer_window():
                if has_local_query:
                    attn_output = self._execute_sparse_flash_attention_process(
                        ql_nope,
                        q_pe,
                        kv_cache,
                        topk_indices,
                        attn_metadata,
                        actual_seq_lengths_query,
                        actual_seq_lengths_key,
                    )

            if has_local_query:
                attn_output = self._v_up_proj(attn_output)
            else:
                # The O-proj below still joins its PCP/TP collectives.
                attn_output = hidden_states.new_zeros((ql_nope.shape[0], self.local_num_heads * self.v_head_dim))
        dst = output[:num_input_tokens]
        mega_post_gate_op = getattr(getattr(torch.ops, "_C_ascend", None), "mega_post_sfa_gate", None)
        o_custom_op = getattr(self.o_proj, "custom_op", None)
        if (
            gate_hidden_states is not None
            and finish_gate is not None
            and hasattr(finish_gate, "raw")
            and o_capacity is not None
            and isinstance(o_custom_op, OProjRowParallelOp)
            and o_custom_op.input_is_parallel
            and mega_post_gate_op is not None
            and attn_output.dtype == torch.bfloat16
            and attn_output.device.type == "npu"
            and attn_output.shape[0] <= o_capacity
        ):
            gate_raw, gate_cap, gate_tp = finish_gate.raw()
            chunk_size = o_custom_op.input_size_per_partition
            if (
                gate_tp == o_custom_op.tp_size
                and gate_raw.dtype == torch.bfloat16
                and attn_output.shape[1] == gate_tp * chunk_size
                and gate_cap >= attn_output.shape[0]
            ):
                send_buf = mega_post_gate_op(
                    attn_output.contiguous(),
                    gate_raw.contiguous(),
                    attn_output.shape[0],
                    gate_tp,
                    chunk_size,
                    gate_cap,
                    o_capacity,
                )
                direct_out = dst if (o_capacity == dst.shape[0] and dst.is_contiguous()) else None
                o_out = o_custom_op.apply_from_send_buf(send_buf, o_capacity, out=direct_out)[0]
                if direct_out is None or o_out.data_ptr() != dst.data_ptr():
                    dst.copy_(o_out[: dst.shape[0]])
                maybe_save_kv_layer_to_connector(layer_name, list(kv_cache))
                return output
            # Fallback if shapes disagree: restore gate from raw_received without re-waiting
            gate_chunk = gate_raw.numel() // (gate_tp * gate_cap)
            gate = (
                gate_raw.view(gate_tp, gate_cap, gate_chunk)
                .transpose(0, 1)
                .reshape(gate_cap, -1)[: attn_output.shape[0]]
                .contiguous()
            )
            flash_attention_gate(attn_output, gate)
            self._project_finegrained_o(attn_output, dst, o_capacity)
            maybe_save_kv_layer_to_connector(layer_name, list(kv_cache))
            return output
        if gate_hidden_states is not None:
            assert self.g_proj is not None
            if finish_gate is not None:
                gate = finish_gate().flatten(1)[: attn_output.shape[0]]
            else:
                g_kn_nz = getattr(self.g_proj, "_kn_nz_weight", None)
                if g_kn_nz is not None and getattr(self.g_proj, "bias", None) is None:
                    gate = torch.matmul(gate_hidden_states.contiguous(), g_kn_nz)
                else:
                    gate = self.g_proj(gate_hidden_states.contiguous())[0]
            flash_attention_gate(attn_output, gate)
        if o_capacity is not None:
            self._project_finegrained_o(attn_output, dst, o_capacity)
        elif not (
            self._decode_o_proj_out
            and attn_metadata.attn_state == AscendAttentionState.DecodeOnly
            and isinstance(self.o_proj, AscendRowParallelLinear)
            and self.o_proj.try_forward_into(attn_output, dst)
        ):
            self._finalize_o_proj(attn_output, dst)

        # Save after O projection for every layer, including shared-index
        # layers. AscendStore records the compute-stream event in save_kv_layer.
        maybe_save_kv_layer_to_connector(layer_name, list(kv_cache))

        return output


def turboquant_kv_rmsnorm_rope(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    *,
    turboquant: TurboQuantLatent,
    epsilon: float = 1e-5,
    use_rope: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TurboQuant counterpart of custom_kv_rmsnorm_rope.

    Returns the same (k_rope, k_nope, scale) byte views, so the caller packs and
    stores a TQ4 slot exactly the way it packs and stores a C8 one.
    """
    rms_in, rope_in = kv.split([kv_lora_rank, qk_rope_head_dim], dim=-1)
    k_nope, _ = torch_npu.npu_rms_norm(rms_in.reshape(-1, kv_lora_rank), gamma, epsilon=epsilon)
    k_rope = torch_npu.npu_interleave_rope(rope_in, cos, sin) if use_rope else rope_in
    k_rope = k_rope.reshape(-1, qk_rope_head_dim)

    # compress() returns one row per token: the packed nibbles followed by the two
    # fp16 bytes of s_t = ||latent|| / ||dequantized unit vector||, the factor
    # attention applies to rescale the whole slot.
    packed_bytes = get_tq_packed_bytes(kv_lora_rank)
    row = turboquant.compress(k_nope).reshape(k_nope.shape[0], -1)
    nibbles = row[:, :packed_bytes].view(torch.int8)
    scale = row[:, packed_bytes:].contiguous().view(torch.float16).reshape(-1, 1)

    # Pre-divide the rope half by s_t so attention rescales the whole slot with one
    # per-column multiply instead of a separate rope pass.
    k_rope = (k_rope.float() / (scale.float() + 1e-20)).to(torch.bfloat16).contiguous()
    return (
        k_rope.view(torch.int8),
        nibbles,
        scale.contiguous().view(torch.int8),
    )


def custom_kv_rmsnorm_rope(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    *,
    epsilon: float = 1e-5,
    dst_type: torch.dtype | int = torch.float8_e4m3fn,
    tile_size: int = SFA_QSFA_TILE_SIZE,
    use_rope: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rms_in, rope_in = kv.split([kv_lora_rank, qk_rope_head_dim], dim=-1)
    k_nope, _ = torch_npu.npu_rms_norm(rms_in, gamma, epsilon=epsilon)
    k_rope = torch_npu.npu_interleave_rope(rope_in, cos, sin) if qk_rope_head_dim and use_rope else rope_in

    prefix_shape = k_nope.shape[:-1]
    # npu_rms_norm returns a contiguous tensor, so the explicit
    # .contiguous() copy before the view is redundant.
    k_nope, knope_scale = torch_npu.npu_dynamic_block_quant(
        k_nope.view(-1, 1, kv_lora_rank),
        dst_type=dst_type,
        row_block_size=1,
        col_block_size=tile_size,
    )
    if dst_type == torch.int8:
        # Return byte views so the caller can concatenate all three components.
        return (
            k_rope.contiguous().view(torch.int8) if qk_rope_head_dim else k_nope.new_empty((*prefix_shape, 0)),
            k_nope.view(*prefix_shape, kv_lora_rank),
            knope_scale.to(torch.float32).view(*prefix_shape, -1).contiguous().view(torch.int8),
        )

    # A5 transports the BF16 rope and scale bytes through FP8-typed tensors.
    return (
        k_rope.view(torch.float8_e4m3fn),
        k_nope,
        knope_scale.view(knope_scale.shape[0], -1).view(torch.float8_e4m3fn),
    )
