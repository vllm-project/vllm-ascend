# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA layer with a fused convolution and a bounded safe gate."""

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import nn
from transformers import Glm5NextTextConfig
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import ParallelConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import divide, get_pcp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_qkv_iproj_tp_group
from vllm_ascend.models.glm5next.kda_input_projection_tp import KDAInputProjectionTP
from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
from vllm_ascend.models.glm5next.ops.kda import (
    KDA_FUSED_CHUNK_SIZE,
    KDA_MAX_RECURRENT_TOKENS,
    chunk_kda,
    recurrent_kda,
)
from vllm_ascend.models.glm5next.recoverssm_config import use_glm_recoverssm
from vllm_ascend.ops.recurrent_pcp import prepare_recurrent_pcp_config
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.kda_prefill_policy import use_tilelang_kda_direct_state
from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace
from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata as GDNAttentionMetadata

    from vllm_ascend.attention.gdn_attn_builder import (
        AscendGDNHostMetadataBackend as AscendGDNHostMetadataBackend,
    )
    from vllm_ascend.attention.gdn_attn_builder import (
        AscendGDNHostMetadataBuilder as AscendGDNHostMetadataBuilder,
    )
    from vllm_ascend.models.glm5next.gdn_metadata import (
        Glm5NextGDNHostMetadataBackend as Glm5NextGDNHostMetadataBackend,
    )
    from vllm_ascend.models.glm5next.gdn_metadata import (
        Glm5NextGDNHostMetadataBuilder as Glm5NextGDNHostMetadataBuilder,
    )
    from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords


def prepare_glm_pcp_config(vllm_config):
    if (
        vllm_config.parallel_config.pcp_shard_decode_requests
        and vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
    ):
        return prepare_recurrent_pcp_config(vllm_config)
    return vllm_config


def _supports_tilelang_kda_prefill() -> bool:
    return HAS_TILELANG and get_current_hardware_profile().supports(HardwareCapability.TILELANG)


class Glm5NextPCPMetadataMixin:
    def _init_pcp_permutation(self, vllm_config, device, decode_cudagraph_max_bs: int) -> None:
        self._pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self._is_pcp_decode_sharded = vllm_config.parallel_config.pcp_shard_decode_requests
        self._pcp_gather_indices: torch.Tensor | None = None
        if self._pcp_size > 1:
            capacity = max(vllm_config.scheduler_config.max_num_batched_tokens, decode_cudagraph_max_bs)
            self._pcp_gather_indices = torch.empty(capacity * self._pcp_size, dtype=torch.int64, device=device)

    def _attach_pcp_permutation(self, metadata):
        context = getattr(metadata, "pcp_context", None)
        if context is None or self._pcp_size == 1:
            return metadata
        if not self._is_pcp_decode_sharded and not context.global_batch.has_prefill:
            # Replicated decode never gathers KDA tokens or consumes this permutation.
            return metadata
        local_tokens = context.local_num_tokens
        if local_tokens is None or local_tokens <= 0:
            raise ValueError("GLM KDA PCP metadata requires a positive padded local token count")
        count = self._pcp_size * local_tokens
        if self._pcp_gather_indices is None or count > self._pcp_gather_indices.numel():
            raise ValueError("GLM KDA PCP permutation exceeds the metadata buffer capacity")
        indices = self._pcp_gather_indices[:count]
        source = context.padded_gather_idx
        if source is not None:
            if source.numel() != count:
                raise ValueError("GLM KDA PCP permutation does not match the padded local token count")
            indices.copy_(source)
        elif context.global_batch.is_dummy:
            global_tokens = context.global_batch.num_tokens_after_padding
            if global_tokens <= 0:
                raise ValueError("GLM KDA PCP dummy metadata requires positive global tokens")
            torch.arange(count, device=indices.device, out=indices)
            if global_tokens == local_tokens:
                # Nonuniform profiling and replicated decode share one global view.
                indices.remainder_(global_tokens)
            else:
                # Sharded capture has disjoint rank segments, with capped global padding.
                indices.masked_fill_(indices >= global_tokens, 0)
        else:
            raise ValueError("GLM KDA PCP runtime metadata requires a partitioned token layout")
        # Only GLM KDA retains this address in a graph. Keep the common PCP
        # context and upstream partition indices unchanged for other consumers.
        metadata.pcp_context = replace(context, padded_gather_idx=indices)
        return metadata


def __getattr__(name: str):
    # vLLM's GDN backend imports FLA through the FlashInfer KDA checkpoint
    # module. Defer the existing metadata exports until the caller needs them.
    if name == "GDNAttentionMetadata":
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        return GDNAttentionMetadata
    if name in ("AscendGDNHostMetadataBackend", "AscendGDNHostMetadataBuilder"):
        from vllm_ascend.attention import gdn_attn_builder

        return getattr(gdn_attn_builder, name)
    if name in ("Glm5NextGDNHostMetadataBackend", "Glm5NextGDNHostMetadataBuilder"):
        from vllm_ascend.models.glm5next import gdn_metadata

        return getattr(gdn_metadata, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_kda_parallel_size(parallel_config: ParallelConfig) -> int:
    """Number of head shards shared by projections and KDA state."""
    return parallel_config.tensor_parallel_size * parallel_config.prefill_context_parallel_size


def _get_kda_parallel_rank(tp_group, pcp_group) -> int:
    # Match the TP-major ordering of Mooncake state transfer.
    return tp_group.rank_in_group * pcp_group.world_size + pcp_group.rank_in_group


class PCPColumnParallelLinear(ColumnParallelLinear):
    """Column-parallel projection using combined TP and PCP head shards."""

    def __init__(self, input_size: int, output_size: int, *, tp_group=None, **kwargs) -> None:
        # An explicit input-projection group already defines all its shards.
        self.pcp_group = get_pcp_group() if tp_group is None else None
        self.tp_group = get_tp_group() if tp_group is None else tp_group
        rank = self.tp_group.rank_in_group
        size = self.tp_group.world_size
        if self.pcp_group is not None:
            rank = _get_kda_parallel_rank(self.tp_group, self.pcp_group)
            size *= self.pcp_group.world_size
        super().__init__(
            input_size,
            output_size,
            tp_rank=rank,
            tp_size=size,
            **kwargs,
        )

    def forward(self, input_):
        bias = self.bias if not self.skip_bias_add else None
        output = self.quant_method.apply(self, input_, bias)
        if self.gather_output:
            if self.pcp_group is not None and self.pcp_group.world_size > 1:
                output = self.pcp_group.all_gather(output, dim=-1)
            if self.tp_group.world_size > 1:
                output = self.tp_group.all_gather(output, dim=-1)
        if not self.return_bias:
            return output
        return output, self.bias if self.skip_bias_add else None


class PCPRowParallelLinear(RowParallelLinear):
    """Row-parallel projection reducing PCP and TP head contributions separately."""

    def __init__(self, input_size: int, output_size: int, *, tp_group=None, **kwargs) -> None:
        self.pcp_group = get_pcp_group() if tp_group is None else None
        self.tp_group = get_tp_group() if tp_group is None else tp_group
        rank = self.tp_group.rank_in_group
        shard_count = self.tp_group.world_size
        if self.pcp_group is not None:
            rank = _get_kda_parallel_rank(self.tp_group, self.pcp_group)
            shard_count *= self.pcp_group.world_size
        # The pinned RowParallelLinear has no rank/size overrides. Allocate
        # the local input shard, then bind its inherited weight loaders to the combined rank.
        super().__init__(divide(input_size, shard_count), output_size, disable_tp=True, **kwargs)
        self.input_size = input_size
        self.disable_tp = False
        self.tp_size = shard_count
        self.tp_rank = rank
        self.update_param_tp_status()

    def forward(self, input_, pcp_output_indices=None):
        if self.input_is_parallel:
            input_parallel = input_
        else:
            input_parallel = input_.chunk(self.tp_size, dim=-1)[self.tp_rank].contiguous()
        bias = None if self.tp_rank > 0 or self.skip_bias_add else self.bias
        output = self.quant_method.apply(self, input_parallel, bias)
        # The decoder can defer TP reduction to sequence-parallel reduce-scatter.
        # It does not reduce over PCP, so always combine those shards here.
        if self.pcp_group is not None and self.pcp_group.world_size > 1:
            if pcp_output_indices is not None:
                output = self.pcp_group.reduce_scatter(output[pcp_output_indices], dim=0)
            else:
                output = self.pcp_group.all_reduce(output)
        if self.reduce_results and self.tp_group.world_size > 1:
            if self.pcp_group is None and pcp_output_indices is not None:
                output = self.tp_group.reduce_scatter(output[pcp_output_indices], dim=0)
            else:
                output = self.tp_group.all_reduce(output)
        if not self.return_bias:
            return output
        return output, self.bias if self.skip_bias_add else None


class _Glm5NextMergedColumnParallelLinear(MergedColumnParallelLinear):
    """Merged projection with multiple replicated output shards.

    Extends K3's ``_KimiGDNMergedColumnParallelLinear`` to support two
    replicated shards (f_a, g_a) instead of one. Pre-multiplies each
    replicated entry's output_size by tp_size so the per-rank shard
    divides back to the full size, and forces tp_rank=0 during weight
    loading for replicated shards.
    """

    # Owned by the base class; declared here so the temporary override in the
    # weight loaders below does not read the attribute before its type is known.
    tp_rank: int

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        replicated_shard_ids: tuple[int, ...],
        tp_size: int,
        **kwargs,
    ) -> None:
        self.replicated_shard_ids = set(replicated_shard_ids)
        output_sizes = output_sizes.copy()
        for sid in self.replicated_shard_ids:
            output_sizes[sid] *= tp_size
        super().__init__(input_size, output_sizes, **kwargs)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader_v2(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank


class PCPGlm5NextMergedColumnParallelLinear(_Glm5NextMergedColumnParallelLinear, PCPColumnParallelLinear):
    """PCP-sharded Q/K/V/b with replicated low-rank f_a/g_a shards."""

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        replicated_shard_ids: tuple[int, ...],
        tp_size: int,
        **kwargs,
    ) -> None:
        self.replicated_shard_ids = set(replicated_shard_ids)
        # #66784's inherited merged loaders read this even for unpadded PCP
        # projections, whose constructor bypasses the merged initializer.
        self.padding_size = 0
        self.output_sizes = output_sizes.copy()
        for sid in self.replicated_shard_ids:
            self.output_sizes[sid] *= tp_size
        # MergedColumnParallelLinear's constructor hardcodes the TP group.
        # Retain its shard loaders while allocating through the PCP column layer.
        PCPColumnParallelLinear.__init__(self, input_size, sum(self.output_sizes), **kwargs)
        # vLLM #63752: the PCP allocation bypasses the stacked initializer.
        self.shard_ids = tuple(range(len(self.output_sizes)))
        self.loaded_shard_ids: dict[str, set[str | int]] = {}


def _fused_qkv_conv1d(
    conv_size: int,
    projection_size: int,
    tp_size: int,
    tp_rank: int,
    prefix: str,
    column_linear: type[ColumnParallelLinear] = ColumnParallelLinear,
) -> ColumnParallelLinear:
    """Load checkpoint Q/K/V shards into one TP- or PCP-sharded parameter."""
    # The upstream module imports FLA, so defer it until worker device selection.
    from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import _make_fused_conv1d_weight_loader

    conv1d = column_linear(
        input_size=conv_size,
        output_size=3 * projection_size,
        bias=False,
        params_dtype=torch.float32,
        prefix=prefix,
    )
    conv1d.weight.data = conv1d.weight.data.unsqueeze(1)
    delattr(conv1d.weight, "weight_loader")
    set_weight_attrs(
        conv1d.weight,
        {"weight_loader": _make_fused_conv1d_weight_loader([projection_size] * 3, tp_size, tp_rank)},
    )
    return conv1d


class Glm5NextLinearAttention(GatedDeltaNetAttention):
    # The cache planner sizes the physical pages shared by KDA and MLA.
    defer_hybrid_cache_alignment = True
    use_contiguous_conv_indices = True
    use_shared_conv_output = True
    # Ascend RecoverSSM only implements the Triton commit path; the upstream
    # metadata builder reads this attribute when creating the commit context.
    recoverssm_backend = "triton"

    tp_size: int
    head_dim: int
    num_heads: int
    conv_size: int
    _merged_conv_weight: torch.Tensor | None

    def get_state_dtype(
        self,
    ) -> tuple[torch.dtype, torch.dtype]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # conv_state width must include num_spec so the spec-decode conv update
        # (AscendC causal-conv with num_accepted_tokens) can
        # slide the window across the draft-verify tokens without reading past
        # the allocated width. Matches qwen_gdn_linear_attn.get_state_shape.
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def _init_chunked_verify_workspace(self, max_num_seqs: int) -> KDAChunkedVerifyWorkspace | None:
        if self.pcp_size != 1:
            return None
        if not get_current_hardware_profile().supports(HardwareCapability.KDA_CHUNKED_VERIFY):
            return None
        if self.get_state_dtype()[1] != torch.bfloat16:
            return None

        workspace = KDAChunkedVerifyWorkspace.for_worker(
            max_num_seqs, self.local_num_heads, self.A_log.device, window=self.num_spec + 1
        )
        if workspace is not None:
            logger.info_once("Enabled KDA RecoverSSM chunked verification for MTP%d.", self.num_spec)
        return workspace

    def __init__(
        self,
        config: Glm5NextTextConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        # KDA projections remain BF16 because fp8 checkpoints omit their scales.
        self.use_recoverssm = use_glm_recoverssm(vllm_config)
        saved_quant_config = vllm_config.quant_config
        try:
            vllm_config.quant_config = None
            super().__init__(config, vllm_config, prefix)
        finally:
            vllm_config.quant_config = saved_quant_config

        if config.linear_head_dim != 128 or vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("GLM AscendC KDA requires BF16 activations and head_dim=128.")
        num_spec = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        if num_spec + 1 > KDA_MAX_RECURRENT_TOKENS:
            raise ValueError("GLM AscendC KDA supports at most seven speculative tokens.")
        if not 2 <= config.linear_conv_kernel_dim <= 4:
            raise ValueError("GLM AscendC causal-conv requires a kernel width in [2, 4].")
        if num_spec and config.linear_conv_kernel_dim != 4:
            raise ValueError("GLM AscendC causal-conv requires kernel width=4 for MTP.")
        if not -5 <= config.linear_lower_bound < 0:
            raise ValueError("GLM AscendC KDA requires linear_lower_bound in [-5, 0).")
        self.pcp_group = get_pcp_group()
        self.pcp_size = self.pcp_group.world_size
        self.pcp_rank = self.pcp_group.rank_in_group
        self.is_pcp_decode_sharded = vllm_config.parallel_config.pcp_shard_decode_requests
        self.use_pcp_head_sharding = self.pcp_size > 1
        column_linear = ColumnParallelLinear
        merged_linear = _Glm5NextMergedColumnParallelLinear
        row_linear = RowParallelLinear
        if self.use_pcp_head_sharding:
            self.tp_size = get_kda_parallel_size(vllm_config.parallel_config)
            self.tp_rank = _get_kda_parallel_rank(get_tp_group(), self.pcp_group)
            column_linear = PCPColumnParallelLinear
            merged_linear = PCPGlm5NextMergedColumnParallelLinear
            row_linear = PCPRowParallelLinear

        self.head_dim = config.linear_head_dim
        self.num_heads = config.linear_num_heads
        self.conv_size = config.linear_conv_kernel_dim
        if self.num_heads % self.tp_size:
            raise ValueError(
                f"GLM KDA head count ({self.num_heads}) must be divisible by the TP x PCP shard count ({self.tp_size})."
            )
        self.local_num_heads = divide(self.num_heads, self.tp_size)

        projection_size = self.head_dim * self.num_heads
        self.local_projection_size = divide(projection_size, self.tp_size)
        projection_tp_size = self.tp_size
        merged_linear_kwargs = {}
        self.projection_tp: KDAInputProjectionTP | None = None
        ascend_config = get_ascend_config()
        self.tilelang_kda_prefill: Callable | None = None
        self.tilelang_kda_conv: Callable | None = None
        qkv_iproj_tp_size = ascend_config.finegrained_tp_config.qkv_iproj_tensor_parallel_size
        if qkv_iproj_tp_size > 1:
            group = get_qkv_iproj_tp_group()
            projection_tp_size = group.world_size
            self.projection_tp = KDAInputProjectionTP(group, self.num_heads, self.head_dim)
            merged_linear = PCPGlm5NextMergedColumnParallelLinear
            merged_linear_kwargs["tp_group"] = group

        # Merge q, k, v, b, f_a, g_a projections into one GEMM (6→1 launches).
        # Order matches checkpoint's fused_qkvbfg_a_proj convention.
        # Shards 4 (f_a) and 5 (g_a) are replicated across head-sharding ranks.
        self.in_proj_qkvbfg_a = merged_linear(
            self.hidden_size,
            [
                projection_size,  # q (shard 0)
                projection_size,  # k (shard 1)
                projection_size,  # v (shard 2)
                self.num_heads,  # b (shard 3)
                self.head_dim,  # f_a (shard 4, replicated)
                self.head_dim,  # g_a (shard 5, replicated)
            ],
            replicated_shard_ids=(4, 5),
            tp_size=projection_tp_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_qkvbfg_a",
            **merged_linear_kwargs,
        )

        self.f_b_proj = column_linear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(torch.empty(divide(projection_size, self.tp_size), dtype=torch.float32))

        set_weight_attrs(self.dt_bias, {"weight_loader": self._dt_bias_weight_loader})

        self.conv1d = _fused_qkv_conv1d(
            self.conv_size,
            projection_size,
            self.tp_size,
            self.tp_rank,
            prefix=f"{prefix}.conv1d",
            column_linear=column_linear,
        )
        # Rebuilt by the deferred post-load hook while retaining the address
        # captured by ACL graphs across weight updates.
        self._merged_conv_weight = None

        self.A_log = nn.Parameter(torch.empty(1, 1, self.local_num_heads, 1, dtype=torch.float32))
        set_weight_attrs(self.A_log, {"weight_loader": self._a_log_weight_loader})
        self.recoverssm_records: AscendKDARecords | None = None
        if self.use_recoverssm:
            # Importing Kimi's package can load FLA and initialize an NPU.
            # Defer it until the worker has selected its device.
            from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords as KDARecords

            max_num_seqs = vllm_config.scheduler_config.max_num_seqs
            chunked_workspace = self._init_chunked_verify_workspace(max_num_seqs)
            # Preserve decay and normalized-key precision across both verify paths.
            self.recoverssm_records = KDARecords.allocate(
                max_num_seqs,
                self.local_num_heads,
                self.num_spec + 1,
                self.head_dim,
                vllm_config.model_config.dtype,
                self.A_log.device,
                verify_dtype=torch.float32,
                chunked_workspace=chunked_workspace,
            )

        self.g_b_proj = column_linear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.g_b_proj",
        )
        # FLA imports can initialize an NPU context through capability queries.
        # Resolve and register the Ascend subclass after worker device selection.
        # TODO: Restore eager import/registration once supported vLLM FLA or
        # Triton Ascend versions make these queries safe before device selection.
        from vllm_ascend.utils import register_ascend_fla_customop

        register_ascend_fla_customop()
        from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

        self.o_norm = FusedRMSNormGated(self.head_dim, activation="sigmoid")
        self.o_proj = row_linear(
            projection_size,
            self.hidden_size,
            bias=False,
            quant_config=saved_quant_config,
            prefix=f"{prefix}.o_proj",
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        # GLM-5.3-Flash uses a bounded sigmoid gate instead of the default
        # unbounded softplus gate.
        self.kda_lower_bound = config.linear_lower_bound
        self.gate_lower_bound = self.kda_lower_bound
        # Process-global conv-state layout, resolved once here instead of on
        # every _forward_core call (it reads an env-derived flag each time).
        self._conv_state_dim_first = is_conv_state_dim_first()
        # Piecewise graph capture needs a graph-owned output address for the
        # eager KDA op between captured segments. Other modes can return the
        # op's own output and skip a hidden_size-wide copy per layer.
        self._needs_output_buffer = compilation_config.cudagraph_mode.has_piecewise_cudagraphs()

    @property
    def kv_cache(self):
        return self._kv_cache

    @kv_cache.setter
    def kv_cache(self, kv_cache) -> None:
        self._kv_cache = kv_cache
        self.tilelang_kda_prefill = None
        self.tilelang_kda_conv = None
        if not isinstance(kv_cache, (tuple, list)) or len(kv_cache) != 2:
            return

        registry = JitWarmupRegistry._active.get()
        if registry is None or get_mrv2_in_profile_run():
            return
        dtype = self.model_config.dtype
        kernel_config = getattr(registry.vllm_config, "kernel_config", None)
        if (
            dtype != torch.bfloat16
            or not _supports_tilelang_kda_prefill()
            or not getattr(kernel_config, "enable_jit_warmup", True)
        ):
            return

        state = kv_cache[1]
        dim = self.head_dim
        if state.shape[1:] != (self.local_num_heads, dim, dim) or state.stride()[1:] != (dim * dim, dim, 1):
            return

        try:
            from vllm_ascend.ops.tilelang.kda_prefill import register_kda_prefill_warmup
        except (ImportError, OSError) as exc:
            logger.warning_once("Using CANN for GLM KDA prefill because TileLang could not load (%s).", str(exc))
            return

        self.tilelang_kda_prefill = register_kda_prefill_warmup(
            state.device, self.local_num_heads, dim, state.stride(0), dtype, state.dtype
        )
        if (
            self.tilelang_kda_prefill is not None
            and kv_cache[0] is not None
            and self.pcp_size == 1
            and self.projection_tp is None
        ):
            from vllm_ascend.ops.tilelang.kda_causal_conv1d import register_kda_conv_warmup

            self.tilelang_kda_conv = register_kda_conv_warmup(state.device, self.local_num_heads, self.conv_size)

    @torch.inference_mode()
    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None) -> None:
        """Refresh the q|k|v convolution after initial loading and weight refits.

        vLLM finalizes the projection children before calling this hook.
        Updating the derived tensor in place preserves decode graph arguments across
        every reload.
        """
        # Some upstream pins invoke this hook without the dtype argument.
        if act_dtype is None:
            act_dtype = self.model_config.dtype
        # AscendC consumes [kernel width, Q|K|V] in the activation dtype,
        # unlike the checkpoint-shaped FP32 fused parameter.
        merged = self.conv1d.weight.squeeze(1).transpose(0, 1).to(dtype=act_dtype, copy=True).contiguous()
        # TODO: Use upstream refill_derived once all vLLM versions supported
        # by vllm-ascend main provide it.
        if self._merged_conv_weight is None:
            self._merged_conv_weight = merged
        else:
            self._merged_conv_weight.copy_(merged)

    def _dt_bias_weight_loader(self, param, loaded_weight):
        shard_size = param.shape[0]
        default_weight_loader(param, loaded_weight.narrow(0, self.tp_rank * shard_size, shard_size))

    def _a_log_weight_loader(self, param, loaded_weight):
        # Checkpoints store A_log as 1-D; the model parameter is 4-D.
        if loaded_weight.dim() == 1:
            loaded_weight = loaded_weight.view(1, 1, -1, 1)
        shard_size = param.shape[2]
        default_weight_loader(param, loaded_weight.narrow(2, self.tp_rank * shard_size, shard_size))

    def get_attn_backend(self):
        from vllm_ascend.models.glm5next.gdn_metadata import Glm5NextGDNHostMetadataBackend

        return Glm5NextGDNHostMetadataBackend

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        if self._needs_output_buffer:
            # Allocate in the compiled graph so downstream captures retain the
            # same output address when this split op executes on each
            # invocation.
            output = torch.empty_like(hidden_states)
            torch.ops.vllm.glm5next_kda_forward_with_output(hidden_states, output, self.prefix)
            return output
        return torch.ops.vllm.glm5next_kda_forward(hidden_states, self.prefix)

    def _forward_from_projection(self, projected: torch.Tensor) -> torch.Tensor:
        rows = projected.shape[0]
        qkv, beta, f_a, g_a = projected.split(
            [3 * self.local_projection_size, self.local_num_heads, self.head_dim, self.head_dim], dim=-1
        )
        # The recurrent path applies beta's FP32 sigmoid on load. The chunk
        # path computes it when it constructs the variable-length prefill.
        g1 = self.f_b_proj(f_a)[0].reshape(1, rows, self.local_num_heads, self.head_dim)
        g2 = self.g_b_proj(g_a)[0].reshape(rows, self.local_num_heads, self.head_dim)
        attention = projected.new_empty((1, rows, self.local_num_heads, self.head_dim))
        attention = self._forward_core(
            qkv_proj_states=qkv, g1=g1, beta=beta.unsqueeze(0), core_attn_out=attention, allow_output_alias=True
        )
        return self.o_norm(attention, g2).reshape(rows, self.local_projection_size)

    def _forward(self, hidden_states: torch.Tensor, output_buffer: torch.Tensor | None) -> torch.Tensor | None:
        attn_metadata_raw = get_forward_context().attn_metadata
        attn_metadata = attn_metadata_raw.get(self.prefix) if isinstance(attn_metadata_raw, dict) else None
        pcp_context = getattr(attn_metadata, "pcp_context", None)
        gather_pcp_tokens = pcp_context is not None and (
            self.is_pcp_decode_sharded or pcp_context.global_batch.has_prefill
        )
        local_num_tokens = hidden_states.size(0)
        if gather_pcp_tokens:
            assert pcp_context is not None
            assert pcp_context.padded_gather_idx is not None
            # Restore both split prefills and single-owner decodes to global
            # request order. Every rank must advance its KDA state, including
            # ranks with no local requests and requests whose owner changes.
            # State heads are sharded across the combined TP and PCP ranks.
            hidden_states = self.pcp_group.all_gather(hidden_states, dim=0)[pcp_context.hidden_restore_idx]
        if self.projection_tp is not None:
            projections = self.projection_tp.project(self, hidden_states)
            if projections is None:
                # Only a zero common capacity skips the core and output collectives.
                if output_buffer is None:
                    return torch.empty_like(hidden_states)
                return None
            qkv, g1, beta, g2 = projections
            core_attn_out = hidden_states.new_zeros((1, qkv.shape[0], self.local_num_heads, self.head_dim))
            core_attn_out = self._forward_core(
                qkv_proj_states=qkv, g1=g1, beta=beta, core_attn_out=core_attn_out, allow_output_alias=True
            )
            core_attn_out = self.o_norm(core_attn_out, g2).flatten(2).squeeze(0)
        else:
            # One merged GEMM for q, k, v, b, f_a, g_a (replaces 6 separate GEMMs).
            projected = self.in_proj_qkvbfg_a(hidden_states)[0]
            core_attn_out = self._forward_from_projection(projected)
        use_pcp_reduce_scatter = False
        if gather_pcp_tokens:
            assert pcp_context is not None
            if pcp_context.padded_gather_idx.numel() != self.pcp_size * local_num_tokens:
                raise RuntimeError("KDA PCP token mapping does not match the rank-local model input.")
            # Sharded decodes have one owner, just like prefill chunks. Only
            # replicated mixed batches need the full AllReduce output.
            use_pcp_reduce_scatter = isinstance(self.o_proj, PCPRowParallelLinear) and (
                self.is_pcp_decode_sharded or bool(pcp_context.global_batch.is_prefilling_np.all())
            )
        if use_pcp_reduce_scatter:
            assert pcp_context is not None
            logger.info_once("KDA PCP sharded output uses packed ReduceScatter.")
            output = self.o_proj(core_attn_out, pcp_output_indices=pcp_context.padded_gather_idx)[0]
        else:
            output = self.o_proj(core_attn_out)[0]
            if gather_pcp_tokens:
                assert pcp_context is not None
                local_start = self.pcp_rank * local_num_tokens
                local_indices = pcp_context.padded_gather_idx[local_start : local_start + local_num_tokens]
                if output_buffer is None:
                    return torch.index_select(output, 0, local_indices)
                # Preserve the graph-owned output address on the fallback path.
                torch.index_select(output, 0, local_indices, out=output_buffer)
                return None
            if self.projection_tp is not None:
                output = output[:local_num_tokens]
        if output_buffer is None:
            return output
        output_buffer.copy_(output)
        return None

    def _forward_core(
        self,
        qkv_proj_states: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        *,
        allow_output_alias: bool = False,
    ) -> torch.Tensor:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        if attn_metadata_raw is None:
            core_attn_out.zero_()
            return core_attn_out

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata_narrowed = attn_metadata_raw.get(self.prefix)
        if attn_metadata_narrowed is None:
            # Profile/warmup dummy runs may omit mamba-family metadata.
            core_attn_out.zero_()
            return core_attn_out
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        assert isinstance(attn_metadata_narrowed, GDNAttentionMetadata)
        wait_for_kv_layer_from_connector(self.prefix)
        non_spec_query_start_loc = attn_metadata_narrowed.non_spec_query_start_loc
        non_spec_state_indices_tensor = attn_metadata_narrowed.non_spec_state_indices_tensor  # noqa: E501
        num_actual_tokens = attn_metadata_narrowed.num_actual_tokens
        # Spec-decode metadata (all None when speculative decoding is disabled).
        spec_query_start_loc = attn_metadata_narrowed.spec_query_start_loc
        spec_state_indices_tensor = attn_metadata_narrowed.spec_state_indices_tensor
        spec_token_indx = attn_metadata_narrowed.spec_token_indx
        non_spec_token_indx = attn_metadata_narrowed.non_spec_token_indx
        num_accepted_tokens = attn_metadata_narrowed.num_accepted_tokens
        num_spec_decodes = attn_metadata_narrowed.num_spec_decodes
        use_spec = num_spec_decodes > 0 and spec_state_indices_tensor is not None
        # Safe-gate checkpoints use the bounded sigmoid variant.
        lower_bound = self.kda_lower_bound

        qkv_proj_states = qkv_proj_states[:num_actual_tokens]
        g1 = g1[:, :num_actual_tokens]
        beta = beta[:, :num_actual_tokens]

        conv_state, recurrent_state = self.kv_cache
        # AscendC consumes [cache, state_len, dim]. Preserve the original storage.
        # Layout is process-global and resolved once at init (see __init__).
        if self._conv_state_dim_first:
            conv_state = conv_state.transpose(-1, -2)

        # One merged short-conv over q|k|v instead of three separate calls. The
        # 1D conv is independent per channel, so concatenating q/k/v along the
        # channel dim preserves the independent q/k/v convolutions.
        conv_weights = self._merged_conv_weight
        assert conv_weights is not None, "KDA convolution weights must be processed before forward"

        # Split projections / gating into spec (draft-verify) and non-spec token
        # groups when speculative decoding is active. Spec tokens carry
        # num_spec+1 recurrent-state columns each and are advanced with
        # num_accepted_tokens for rejection-sampling rollback; non-spec tokens
        # are one-per-request. Mirrors olmo_gdn_linear_attn.py. Projections are
        # [n, *] (token dim 0); g1/beta are [1, n, h, d] (token dim 1).
        if use_spec:
            # In a pure spec-verify step (no non-spec tokens) the metadata
            # builder sets spec_token_indx = arange(num_actual_tokens), making
            # the index_select calls below identity copies. Skip them on this
            # steady-state decode hot path. The outputs alias the inputs here;
            # the downstream conv/recurrent kernels read them without mutating
            # in place, so the aliasing is safe.
            if non_spec_token_indx is None or non_spec_token_indx.numel() == 0:
                qkv_spec = qkv_proj_states
                g1_spec = g1
                beta_spec = beta
            else:
                qkv_spec = qkv_proj_states.index_select(0, spec_token_indx)
                g1_spec = g1.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
            if non_spec_token_indx is not None and non_spec_token_indx.numel() > 0:
                qkv_ns = qkv_proj_states.index_select(0, non_spec_token_indx)
                g1_ns = g1.index_select(1, non_spec_token_indx)
                beta_ns = beta.index_select(1, non_spec_token_indx)
            else:
                qkv_ns = g1_ns = beta_ns = None
        else:
            qkv_spec = g1_spec = beta_spec = None
            qkv_ns, g1_ns, beta_ns = qkv_proj_states, g1, beta

        # --- causal conv1d: spec (draft-verify) path ---
        if use_spec:
            assert spec_state_indices_tensor is not None
            assert num_accepted_tokens is not None
            conv_meta = attn_metadata_narrowed.spec_decode_metadata.spec_causal_conv1d
            qkv_spec = causal_conv1d(
                qkv_spec,
                conv_weights,
                conv_state,
                conv_meta.query_start_loc,
                conv_meta.cache_indices,
                run_mode=1,
                num_accepted_tokens=conv_meta.num_accepted_tokens,
                output_buffer=conv_meta.output_buffer,
            )
            q_spec, k_spec, v_spec = qkv_spec.split(self.local_projection_size, dim=-1)

        # --- causal conv1d: non-spec path (prefill or plain decode) ---
        q_ns = k_ns = v_ns = None
        metadata = attn_metadata_narrowed
        if metadata.num_prefills > 0:
            assert qkv_ns is not None
            prefill_metadata = metadata.non_spec_prefill_metadata
            chunk_metadata = prefill_metadata.chunk
            tilelang_prefill = self.tilelang_kda_prefill
            if tilelang_prefill is not None and not use_tilelang_kda_direct_state(
                qkv_ns.shape[0] - metadata.num_decode_tokens,
                self.local_num_heads,
                self.head_dim,
                chunk_metadata.cu_seqlens_kern or chunk_metadata.cu_seqlens_host,
            ):
                tilelang_prefill = None
            chunk_size = metadata.kda_strided_prefill_chunk_size if tilelang_prefill is not None else None
            conv_output = None
            if chunk_size is not None and self.tilelang_kda_conv is not None:
                conv_output = self.tilelang_kda_conv(
                    qkv_ns,
                    conv_weights,
                    conv_state,
                    metadata.kda_prefill_has_initial_state,
                    metadata.kda_prefill_query_start_loc,
                    metadata.kda_prefill_state_indices,
                )
            if conv_output is None:
                chunk_size = None
                conv_meta = prefill_metadata.causal_conv1d
                conv_output = causal_conv1d(
                    qkv_ns,
                    conv_weights,
                    conv_state,
                    conv_meta.query_start_loc,
                    conv_meta.cache_indices,
                    run_mode=0,
                    initial_state_mode=conv_meta.initial_state_mode,
                    split_qkv=tilelang_prefill is not None,
                )
            if tilelang_prefill is not None:
                q_ns, k_ns, v_ns = conv_output.unbind(0)
                beta_ns = beta_ns.contiguous()
            else:
                q_ns, k_ns, v_ns = conv_output.split(self.local_projection_size, dim=-1)
        elif metadata.num_decodes > 0:
            assert non_spec_state_indices_tensor is not None
            conv_meta = attn_metadata_narrowed.non_spec_decode_metadata.causal_conv1d
            qkv_ns = causal_conv1d(
                qkv_ns,
                conv_weights,
                conv_state,
                conv_meta.query_start_loc,
                conv_meta.cache_indices,
                run_mode=1,
                output_buffer=conv_meta.output_buffer,
            )
            q_ns, k_ns, v_ns = qkv_ns.split(self.local_projection_size, dim=-1)

        def rearrange(x):
            return x.reshape(1, -1, self.local_num_heads, self.head_dim)

        # Pure decode writes the whole captured buffer, including padding.
        direct_output = (
            not use_spec and attn_metadata_narrowed.num_prefills == 0 and attn_metadata_narrowed.num_decodes > 0
        )
        if use_spec:
            if self.use_recoverssm:
                records = self.recoverssm_records
                assert records is not None
                # One paged checkpoint per request; verification only records
                # compact updates. MRV2 commits after rejection sampling.
                spec_output = kda_recoverssm_verify(
                    rearrange(q_spec),
                    rearrange(k_spec),
                    rearrange(v_spec),
                    g1_spec,
                    beta_spec,
                    self.A_log.reshape(-1),
                    self.dt_bias,
                    lower_bound,
                    recurrent_state,
                    records.correction,
                    records.key_gate,
                    spec_query_start_loc,
                    spec_state_indices_tensor[:, 0],
                    self.num_spec + 1,
                    decay_cache=records.decay_cache,
                    normalized_key_cache=records.normalized_key_cache,
                    chunked_workspace=records.chunked_workspace,
                )
            else:
                spec_output = recurrent_kda(
                    rearrange(q_spec),
                    rearrange(k_spec),
                    rearrange(v_spec),
                    g1_spec,
                    beta_spec,
                    recurrent_state,
                    spec_query_start_loc[: num_spec_decodes + 1],
                    spec_state_indices_tensor,
                    self.A_log,
                    self.dt_bias,
                    lower_bound,
                    num_accepted_tokens,
                )
            if spec_token_indx is None:
                core_attn_out[:, : spec_output.shape[1]].copy_(spec_output)
            else:
                core_attn_out[0].index_copy_(0, spec_token_indx, spec_output[0])

        if q_ns is None:
            maybe_save_kv_layer_to_connector(self.prefix, [])
            return core_attn_out
        q_ns, k_ns, v_ns = rearrange(q_ns), rearrange(k_ns), rearrange(v_ns)
        decode_tokens = metadata.num_decode_tokens if metadata.num_prefills > 0 else q_ns.shape[1]
        output = None
        if metadata.num_decodes > 0:
            output = recurrent_kda(
                q_ns[:, :decode_tokens],
                k_ns[:, :decode_tokens],
                v_ns[:, :decode_tokens],
                g1_ns[:, :decode_tokens],
                beta_ns[:, :decode_tokens],
                recurrent_state,
                non_spec_query_start_loc[: metadata.num_decodes + 1],
                non_spec_state_indices_tensor,
                self.A_log,
                self.dt_bias,
                lower_bound,
                output_buffer=core_attn_out if direct_output else None,
            )
        if metadata.num_prefills > 0:
            prefill_buffer = None
            if not use_spec and (metadata.num_decodes == 0 or tilelang_prefill is not None):
                prefill_buffer = core_attn_out
                if decode_tokens or prefill_buffer.shape[1] != q_ns.shape[1]:
                    prefill_buffer = prefill_buffer[:, decode_tokens : q_ns.shape[1]]
            prefill_output = chunk_kda(
                q_ns[:, decode_tokens:],
                k_ns[:, decode_tokens:],
                v_ns[:, decode_tokens:],
                g1_ns[:, decode_tokens:],
                beta_ns[:, decode_tokens:],
                recurrent_state,
                metadata.kda_prefill_state_indices,
                metadata.kda_prefill_has_initial_state,
                chunk_metadata,
                self.A_log,
                self.dt_bias,
                lower_bound,
                tilelang_prefill=tilelang_prefill,
                prefill_query_start_loc=metadata.kda_prefill_query_start_loc if tilelang_prefill is not None else None,
                output_buffer=prefill_buffer,
                allow_chunk32=allow_output_alias and chunk_size == KDA_FUSED_CHUNK_SIZE,
            )
            if prefill_output is prefill_buffer:
                if output is not None:
                    core_attn_out[:, :decode_tokens].copy_(output)
                direct_output = True
            elif output is None:
                output = prefill_output
                if (
                    allow_output_alias
                    and not use_spec
                    and prefill_output.shape == core_attn_out.shape
                    and prefill_output.dtype == core_attn_out.dtype
                    and prefill_output.is_contiguous()
                ):
                    core_attn_out = prefill_output
                    direct_output = True
            elif use_spec:
                output = torch.cat((output, prefill_output), dim=1)
            else:
                destination = core_attn_out[:, : decode_tokens + prefill_output.shape[1]]
                output = torch.cat((output, prefill_output), dim=1, out=destination)
                direct_output = True
        if direct_output:
            maybe_save_kv_layer_to_connector(self.prefix, [])
            return core_attn_out
        assert output is not None
        if use_spec:
            core_attn_out[0].index_copy_(0, non_spec_token_indx, output[0])
        else:
            core_attn_out[0, : output.shape[1]].copy_(output[0])
        maybe_save_kv_layer_to_connector(self.prefix, [])
        return core_attn_out


@eager_break_during_capture
def glm5next_kda_forward_with_output(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    layer._forward(hidden_states, output)


def glm5next_kda_forward_with_output_fake(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    return


direct_register_custom_op(
    op_name="glm5next_kda_forward_with_output",
    op_func=glm5next_kda_forward_with_output,
    mutates_args=["output"],
    fake_impl=glm5next_kda_forward_with_output_fake,
)


# Returning variant for an unsplit FX graph. No eager_break_during_capture:
# a freshly returned tensor would change address on each eager replay, which
# is exactly what the breakable-capture contract forbids. forward() selects
# this one only when the layer is not a splitting op.
def glm5next_kda_forward(hidden_states: torch.Tensor, layer_name: str) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[layer_name]
    output = layer._forward(hidden_states, None)
    assert output is not None
    return output


def glm5next_kda_forward_fake(hidden_states: torch.Tensor, layer_name: str) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="glm5next_kda_forward",
    op_func=glm5next_kda_forward,
    mutates_args=[],
    fake_impl=glm5next_kda_forward_fake,
)
