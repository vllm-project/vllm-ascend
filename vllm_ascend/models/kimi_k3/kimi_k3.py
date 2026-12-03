# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 model adapters for vLLM 0.27 on Ascend.

vLLM owns Kimi's configuration, multimodal processor, weight mappings, and
model-level forward contract.  This module composes those upstream pieces with
the generic MLA/MoE implementation and the Ascend KDA backend.
"""

import math
from bisect import bisect_left
from collections.abc import Callable, Iterable, Sequence
from copy import copy
from typing import Any, ClassVar, Literal, TypeVar, cast

import torch
import torch.distributed as dist
import vllm.envs as envs
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, CUDAGraphMode, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.parallel_state import GroupCoordinator, model_parallel_is_initialized
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLAAttention
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.model_executor.models.kimi_k25_vit import (
    KimiK25MultiModalProjector,
    MoonViT3dPretrainedModel,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    init_vllm_registered_model,
    make_layers,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.kimi_k3.amd.linear import (
    KimiDecoderLayer as UpstreamKimiDecoderLayer,
)
from vllm.models.kimi_k3.amd.linear import KimiLinearForCausalLM as UpstreamKimiLinearForCausalLM
from vllm.models.kimi_k3.amd.linear import KimiLinearModel as UpstreamKimiLinearModel
from vllm.models.kimi_k3.amd.linear import (
    KimiMLAAttention as UpstreamKimiMLAAttention,
)
from vllm.models.kimi_k3.amd.linear import (
    KimiMLP,
    KimiRoutedOutputTransform,
)
from vllm.models.kimi_k3.amd.model import (
    KimiK3ForConditionalGeneration as UpstreamKimiK3ForConditionalGeneration,
)
from vllm.models.kimi_k3.common.mm_preprocess import (
    KimiK3DummyInputsBuilder,
    KimiK3MultiModalProcessor,
    KimiK3ProcessingInfo,
)
from vllm.models.kimi_k3.nvidia.model import (
    KimiLinearModel as UpstreamPackedKimiLinearModel,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.utils import mark_fused_preprocess_weights
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_gproj_tp_group
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm_ascend.models.glm5next.kda_input_projection_tp import KDAInputProjectionTPLayout
from vllm_ascend.models.kimi_k3.shared_expert import _configure_shared_expert_mxfp8
from vllm_ascend.ops.head_parallel import HeadParallelColumnLinear, HeadParallelRowLinear, get_head_sharded_state_shape
from vllm_ascend.ops.kimi_kda import (
    AscendKimiK3DeltaAttention as AscendKimiK3DeltaAttentionBase,
)
from vllm_ascend.ops.kimi_pixel_norm import build_kimi_pixel_norm
from vllm_ascend.ops.linear_op import KimiOProjMMReduceScatterOp
from vllm_ascend.ops.triton.pad_rows import pad_rows
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.utils import get_rotation_path, is_950, npu_stream_switch, vllm_version_is
from vllm_ascend.worker.v2.pp_transport import (
    make_empty_intermediate_tensors as make_pp_empty_intermediate_tensors,
)


def _ascend_kimi_attn_res_fwd(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
    output_norm_weight: torch.Tensor | None,
    output_norm_eps: float,
    mix: bool,
    optimize_prefill: bool,
) -> torch.Tensor:
    """Alias-free read-only compiled wrapper for _C_ascend::attn_res_fwd (block_write_idx=-1)."""
    return torch.ops._C_ascend.attn_res_fwd(
        prefix_sum,
        None,
        block_residual,
        proj_weight,
        norm_weight,
        norm_eps,
        num_valid_blocks,
        output_norm_weight,
        output_norm_eps,
        -1,
        False,
        mix,
        optimize_prefill,
    )[0]


def _ascend_kimi_attn_res_fwd_fake(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
    output_norm_weight: torch.Tensor | None,
    output_norm_eps: float,
    mix: bool,
    optimize_prefill: bool,
) -> torch.Tensor:
    del (
        block_residual,
        proj_weight,
        norm_weight,
        norm_eps,
        num_valid_blocks,
        output_norm_weight,
        output_norm_eps,
        mix,
        optimize_prefill,
    )
    return torch.empty_like(prefix_sum)


# _C_ascend::attn_res_fwd declares output alias annotations `(Tensor(c), Tensor(b), Tensor(c))`
# because it returns `prefix_sum` when `addend is None` and `output` when
# `return_materialized=False`. AOTAutograd/FunctionalTensor rejects any custom op with
# output alias annotations during compiled subgraph lowering. Splitting the compiled
# entrypoints by return arity AND bank-writeback mutability returns only freshly allocated
# tensors with zero extra copies and avoids auto_functionalized_v2 whole-bank clones on
# the ~94% of calls where `block_write_idx == -1`.
direct_register_custom_op(
    op_name="ascend_kimi_attn_res_fwd",
    op_func=_ascend_kimi_attn_res_fwd,
    mutates_args=[],
    fake_impl=_ascend_kimi_attn_res_fwd_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _ascend_kimi_attn_res_fwd_write(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
    output_norm_weight: torch.Tensor | None,
    output_norm_eps: float,
    block_write_idx: int,
    mix: bool,
    optimize_prefill: bool,
) -> torch.Tensor:
    """Alias-free compiled wrapper for _C_ascend::attn_res_fwd with bank writeback (addend is None)."""
    if block_write_idx < 0:
        raise ValueError(f"ascend_kimi_attn_res_fwd_write requires block_write_idx >= 0, got {block_write_idx}")
    return torch.ops._C_ascend.attn_res_fwd(
        prefix_sum,
        None,
        block_residual,
        proj_weight,
        norm_weight,
        norm_eps,
        num_valid_blocks,
        output_norm_weight,
        output_norm_eps,
        block_write_idx,
        False,
        mix,
        optimize_prefill,
    )[0]


def _ascend_kimi_attn_res_fwd_write_fake(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
    output_norm_weight: torch.Tensor | None,
    output_norm_eps: float,
    block_write_idx: int,
    mix: bool,
    optimize_prefill: bool,
) -> torch.Tensor:
    del (
        block_residual,
        proj_weight,
        norm_weight,
        norm_eps,
        num_valid_blocks,
        output_norm_weight,
        output_norm_eps,
        block_write_idx,
        mix,
        optimize_prefill,
    )
    return torch.empty_like(prefix_sum)


direct_register_custom_op(
    op_name="ascend_kimi_attn_res_fwd_write",
    op_func=_ascend_kimi_attn_res_fwd_write,
    mutates_args=["block_residual"],
    fake_impl=_ascend_kimi_attn_res_fwd_write_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _ascend_kimi_attn_res_fwd_add(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
    output_norm_weight: torch.Tensor | None,
    output_norm_eps: float,
    mix: bool,
    optimize_prefill: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias-free read-only compiled wrapper for _C_ascend::attn_res_fwd with fused addend."""
    output, raw_prefix, _ = torch.ops._C_ascend.attn_res_fwd(
        prefix_sum,
        addend,
        block_residual,
        proj_weight,
        norm_weight,
        norm_eps,
        num_valid_blocks,
        output_norm_weight,
        output_norm_eps,
        -1,
        False,
        mix,
        optimize_prefill,
    )
    return output, raw_prefix


def _ascend_kimi_attn_res_fwd_add_fake(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
    output_norm_weight: torch.Tensor | None,
    output_norm_eps: float,
    mix: bool,
    optimize_prefill: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        addend,
        block_residual,
        proj_weight,
        norm_weight,
        norm_eps,
        num_valid_blocks,
        output_norm_weight,
        output_norm_eps,
        mix,
        optimize_prefill,
    )
    return torch.empty_like(prefix_sum), torch.empty_like(prefix_sum)


direct_register_custom_op(
    op_name="ascend_kimi_attn_res_fwd_add",
    op_func=_ascend_kimi_attn_res_fwd_add,
    mutates_args=[],
    fake_impl=_ascend_kimi_attn_res_fwd_add_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _ascend_kimi_attn_res_fwd_add_write(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
    output_norm_weight: torch.Tensor | None,
    output_norm_eps: float,
    block_write_idx: int,
    mix: bool,
    optimize_prefill: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias-free compiled wrapper for _C_ascend::attn_res_fwd with fused addend and bank writeback."""
    if block_write_idx < 0:
        raise ValueError(f"ascend_kimi_attn_res_fwd_add_write requires block_write_idx >= 0, got {block_write_idx}")
    output, raw_prefix, _ = torch.ops._C_ascend.attn_res_fwd(
        prefix_sum,
        addend,
        block_residual,
        proj_weight,
        norm_weight,
        norm_eps,
        num_valid_blocks,
        output_norm_weight,
        output_norm_eps,
        block_write_idx,
        False,
        mix,
        optimize_prefill,
    )
    return output, raw_prefix


def _ascend_kimi_attn_res_fwd_add_write_fake(
    prefix_sum: torch.Tensor,
    addend: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
    output_norm_weight: torch.Tensor | None,
    output_norm_eps: float,
    block_write_idx: int,
    mix: bool,
    optimize_prefill: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        addend,
        block_residual,
        proj_weight,
        norm_weight,
        norm_eps,
        num_valid_blocks,
        output_norm_weight,
        output_norm_eps,
        block_write_idx,
        mix,
        optimize_prefill,
    )
    return torch.empty_like(prefix_sum), torch.empty_like(prefix_sum)


direct_register_custom_op(
    op_name="ascend_kimi_attn_res_fwd_add_write",
    op_func=_ascend_kimi_attn_res_fwd_add_write,
    mutates_args=["block_residual"],
    fake_impl=_ascend_kimi_attn_res_fwd_add_write_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _ascend_kimi_attn_res_fwd_materialized(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
) -> torch.Tensor:
    """Alias-free compiled wrapper for materialized aux-state capture (no bank writeback)."""
    return torch.ops._C_ascend.attn_res_fwd(
        prefix_sum,
        None,
        block_residual,
        proj_weight,
        norm_weight,
        norm_eps,
        num_valid_blocks,
        None,
        1e-5,
        -1,
        True,
        True,
        False,
    )[2]


def _ascend_kimi_attn_res_fwd_materialized_fake(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_valid_blocks: int,
) -> torch.Tensor:
    del block_residual, proj_weight, norm_weight, norm_eps, num_valid_blocks
    return torch.empty_like(prefix_sum)


direct_register_custom_op(
    op_name="ascend_kimi_attn_res_fwd_materialized",
    op_func=_ascend_kimi_attn_res_fwd_materialized,
    mutates_args=[],
    fake_impl=_ascend_kimi_attn_res_fwd_materialized_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


class AscendKimiK3RoutedLinear(ReplicatedLinear):
    """Dispatch eager Kimi K3 MXFP8 projections through single-group GMM."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # MXFP8 NZ weights need a leading single-group dimension before the
        # format cast so GroupedMatmulWeightNz receives its 5-D contract.
        self._single_group_gmm_nz = True

    def prepare_moe_overlap_input(self, x: torch.Tensor) -> PreparedLinearInput | None:
        scheme = getattr(self.quant_method, "quant_method", self.quant_method)
        prepare_input = getattr(scheme, "prepare_input_for_overlap", None)
        return prepare_input(self, x) if prepare_input is not None else None

    @staticmethod
    def apply_projection(
        layer: nn.Module,
        x: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select GMM for eager Kimi K3 QKV and routed down/up projections.

        This normally covers prefill; graph-mode decode keeps the existing
        quantization apply path. Eager decode uses the same eligibility check.
        MRV2 captures FULL graphs with runtime mode NONE, so also check the
        device stream before selecting an eager-only operator.
        Compiled projections use QMM without tracing the NPU capture query.
        """
        quant_method = layer.quant_method
        inner_method = getattr(quant_method, "quant_method", quant_method)
        if isinstance(x, PreparedLinearInput):
            can_use_gmm = x.quantized.ndim == 2 and x.scale is not None
        elif isinstance(x, tuple):
            can_use_gmm = x[0].ndim == 2
        else:
            can_use_gmm = x.ndim == 2
        if (
            bias is None
            and isinstance(inner_method, AscendW8A8MXFP8DynamicLinearMethod)
            and is_forward_context_available()
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
            and not torch.compiler.is_compiling()
            and not torch.npu.is_current_stream_capturing()
            and can_use_gmm
        ):
            return inner_method.apply_single_group_gmm(layer, x)
        output = quant_method.apply(layer, x, bias=bias)
        if getattr(layer, "_mxfp8_gmm_nz_layout", False) and can_use_gmm and output.dim() == 3 and output.shape[0] == 1:
            output = output.squeeze(0)
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, nn.Parameter | None]:
        bias = self.bias if not self.skip_bias_add else None
        output = self.apply_projection(self, x, bias)
        if not self.return_bias:
            return output
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


class AscendKimiK3DeltaAttention(AscendKimiK3DeltaAttentionBase):
    """Select the Kimi K3 projection path around the Ascend KDA backend."""

    def __init__(self, config, vllm_config, prefix: str = "") -> None:
        super().__init__(config, vllm_config, prefix)
        if self.uses_mixed_projection:
            # Set before weight loading so fused QKV uses the same NZ GMM
            # layout as the routed projections.
            self.in_proj_qkvgfab._single_group_gmm_nz = True

    def _matmul_fused_qkv(
        self,
        qkv_input: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if self.in_proj_qkvgfab.quant_method is None:
            raise RuntimeError("KDA fused QKV quantization method is not initialized")
        return AscendKimiK3RoutedLinear.apply_projection(self.in_proj_qkvgfab, qkv_input)


def _use_attn_res_prefill_cache() -> bool:
    """Enable weight caching only for explicit pure-prefill A5 requests."""
    if not is_forward_context_available():
        return False
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict) or not metadata:
        return False
    for layer_metadata in metadata.values():
        prefills = getattr(layer_metadata, "num_prefills", None)
        decodes = getattr(layer_metadata, "num_decodes", None)
        if type(prefills) is not int or type(decodes) is not int or prefills <= 0 or decodes != 0:
            return False
        if getattr(layer_metadata, "spec_sequence_masks", None) is not None:
            return False
    return is_950()


class AscendKimiRoutedOutputTransform(KimiRoutedOutputTransform):
    """Fuse latent RMSNorm with A5 MXFP8 or A3 per-token INT8 quantization."""

    def __init__(self, norm: RMSNorm | None, up_proj: ReplicatedLinear) -> None:
        super().__init__(norm, up_proj)
        self._supports_mx_norm_fusion = get_current_hardware_profile().supports(
            HardwareCapability.DYNAMIC_MX_QUANT_FUSION
        ) and hasattr(torch.ops.npu, "npu_rms_norm_dynamic_mx_quant")
        self._supports_int8_norm_fusion = (
            get_current_hardware_profile().supports(HardwareCapability.RMS_NORM_DYNAMIC_QUANT)
            and hasattr(torch.ops._C_ascend, "npu_rms_norm_dynamic_quant")
            and get_current_vllm_config().lora_config is None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        scheme = getattr(getattr(self.up_proj, "quant_method", None), "quant_method", None)
        if (
            self.norm is not None
            and self._supports_mx_norm_fusion
            and isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod)
            and scheme.group_size == 32
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[-1] % 64 == 0
            # AscendRMSNorm reserves bias for every layer when any checkpoint
            # norm has one (e.g. the K3.1 indexer's LayerNorm). Its native
            # forward only adds that parameter after the bias loader ran.
            and (getattr(self.norm, "bias", None) is None or not getattr(self.norm, "bias_loaded", True))
        ):
            quantized, scale, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
                hidden_states,
                self.norm.weight,
                epsilon=self.norm.variance_epsilon,
                scale_alg=scheme.dynamic_mx_quant_scale_alg,
                dst_type=torch.float8_e4m3fn,
            )
            hidden_states, _ = self.up_proj((quantized, scale))
            return hidden_states
        if (
            self.norm is not None
            and self._supports_int8_norm_fusion
            and type(scheme) is AscendW8A8DynamicLinearMethod
            and scheme.act_quant_type == torch.int8
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and self.norm.weight.dtype == hidden_states.dtype
            and hidden_states.ndim == 2
            and hidden_states.numel() > 0
            and (getattr(self.norm, "bias", None) is None or not getattr(self.norm, "bias_loaded", True))
        ):
            # The existing INT8 kernel quantizes the FP32 norm result without
            # the split path's intermediate BF16/FP16 rounding.
            quantized, scale = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(
                hidden_states, self.norm.weight, epsilon=self.norm.variance_epsilon
            )
            hidden_states, _ = self.up_proj(PreparedLinearInput(quantized, scale, hidden_states.dtype))
            return hidden_states
        return super().forward(hidden_states)


class AscendKimiMLP(KimiMLP):
    """Keep TP-sharded dense weights compatible with sequence-sharded tokens."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        activation_situ_beta: float | None = None,
        activation_situ_linear_beta: float | None = None,
        use_sequence_parallel: bool = False,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act=hidden_act,
            quant_config=quant_config,
            reduce_results=False if use_sequence_parallel else reduce_results,
            prefix=prefix,
            activation_situ_beta=activation_situ_beta,
            activation_situ_linear_beta=activation_situ_linear_beta,
        )
        self.use_sequence_parallel = use_sequence_parallel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_sequence_parallel:
            # All weight shards must operate on the same tokens. Reducing
            # different sequence shards would mix live and padding rows.
            x = sp_all_gather(x)
        x = super().forward(x)
        if self.use_sequence_parallel:
            x = sp_reduce_scatter(x)
        return x


_WeightT = TypeVar("_WeightT", bound=tuple[str, torch.Tensor] | tuple[str, torch.Tensor, dict[str, Any]])


def load_eplb_expert_weights(
    model: nn.Module,
    weights: Iterable[_WeightT],
    num_redundant_experts: int,
    map_weight_name: Callable[[str], str | None] | None = None,
) -> Iterable[_WeightT]:
    """Stream expert weights according to the complete initial EPLB layout.

    Upstream Kimi loaders stop at the first matching expert mapping, so simply
    adding redundant entries to that mapping would leave replicas uninitialized.
    Remap the first logical-expert-count slots for the upstream loader and load
    the remaining slots directly. MRV2 can place replicas in either range.
    """
    if not num_redundant_experts or not model.config.is_moe:
        yield from weights
        return

    params_dict = dict(model.named_parameters())
    expert_mapping = fused_moe_make_expert_params_mapping(
        model,
        ckpt_gate_proj_name="w1",
        ckpt_down_proj_name="w2",
        ckpt_up_proj_name="w3",
        num_experts=model.config.num_experts,
        num_redundant_experts=num_redundant_experts,
    )
    experts_unpacked = not any(name.endswith("w13_weight_packed") for name in params_dict)
    for args in weights:
        checkpoint_name = cast(str, args[0])
        name = map_weight_name(checkpoint_name) if map_weight_name else checkpoint_name
        handled = False
        if name is not None:
            if experts_unpacked and name.endswith(".weight_packed"):
                name = name.replace(".weight_packed", ".weight")
            for param_name, weight_name, expert_id, shard_id in expert_mapping:
                if weight_name not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if mapped_name not in params_dict:
                    continue
                handled = True
                if expert_id < model.config.num_experts:
                    # The upstream mapping is identity and still owns loaded
                    # parameter tracking and MTP checkpoint validation.
                    logical_id = weight_name.split(".", 2)[1]
                    physical_name = checkpoint_name.replace(f"experts.{logical_id}.", f"experts.{expert_id}.")
                    yield cast(_WeightT, (physical_name, *args[1:]))
                else:
                    param = params_dict[mapped_name]
                    param.weight_loader(param, args[1], mapped_name, expert_id=expert_id, shard_id=shard_id)
        if not handled:
            yield args


def is_moe_layer_idx(config, layer_idx: int) -> bool:
    """Whether the Kimi layer at ``layer_idx`` hosts routed experts."""
    return bool(
        config.is_moe
        and config.num_experts is not None
        and layer_idx >= config.first_k_dense_replace
        and layer_idx % config.moe_layer_freq == 0
    )


class AscendKimiMoE(nn.Module):
    """Kimi K3 MoE assembled from the standard vLLM MoE interfaces."""

    def __init__(
        self,
        *,
        config,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        use_sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        moe_intermediate_size = config.moe_intermediate_size
        num_experts = config.num_experts
        num_experts_per_token = config.num_experts_per_token
        assert moe_intermediate_size is not None
        assert num_experts is not None
        assert num_experts_per_token is not None

        parallel_config = vllm_config.parallel_config
        num_redundant_experts = parallel_config.eplb_config.num_redundant_experts if parallel_config.enable_eplb else 0

        routed_expert_hidden_size = config.routed_expert_hidden_size
        self.use_latent_moe = routed_expert_hidden_size is not None
        self.moe_hidden_size = routed_expert_hidden_size or hidden_size
        self.latent_moe_use_norm = config.latent_moe_use_norm
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_shared_experts = config.num_shared_experts
        activation_situ_beta = config.activation_situ_beta if config.hidden_act == "situ" else None
        activation_situ_linear_beta = config.activation_situ_linear_beta if config.hidden_act == "situ" else None

        self.gate = GateLinear(
            input_size=hidden_size,
            output_size=num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = nn.Parameter(torch.empty(num_experts, dtype=torch.float32))

        if self.num_shared_experts is not None:
            self.shared_experts = KimiMLP(
                hidden_size=hidden_size,
                intermediate_size=moe_intermediate_size * self.num_shared_experts,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
                activation_situ_beta=activation_situ_beta,
                activation_situ_linear_beta=activation_situ_linear_beta,
            )
            _configure_shared_expert_mxfp8(self.shared_experts)
        else:
            self.shared_experts = None

        latent_quant_config = quant_config if quant_config is not None and quant_config.get_name() == "ascend" else None
        self.routed_expert_down_proj: ReplicatedLinear | None
        self.routed_expert_up_proj: ReplicatedLinear | None
        self.routed_output_transform: KimiRoutedOutputTransform | None
        if self.use_latent_moe:
            self.routed_expert_down_proj = AscendKimiK3RoutedLinear(
                hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=latent_quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps) if self.latent_moe_use_norm else None
            )
            self.routed_expert_up_proj = AscendKimiK3RoutedLinear(
                self.moe_hidden_size,
                hidden_size,
                bias=False,
                quant_config=latent_quant_config,
                prefix=f"{prefix}.routed_expert_up_proj",
            )
            self.routed_output_transform = AscendKimiRoutedOutputTransform(
                self.routed_expert_norm,
                self.routed_expert_up_proj,
            )
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_norm = None
            self.routed_expert_up_proj = None
            self.routed_output_transform = None

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=num_experts,
            top_k=num_experts_per_token,
            hidden_size=self.moe_hidden_size,
            intermediate_size=moe_intermediate_size,
            activation=config.hidden_act,
            activation_situ_beta=activation_situ_beta,
            activation_situ_linear_beta=activation_situ_linear_beta,
            renormalize=config.moe_renormalize,
            quant_config=quant_config,
            use_grouped_topk=config.use_grouped_topk,
            num_expert_group=config.num_expert_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.moe_router_activation_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_input_transform=self.routed_expert_down_proj,
            routed_output_transform=self.routed_output_transform,
            is_sequence_parallel=use_sequence_parallel,
            enable_eplb=parallel_config.enable_eplb,
            num_redundant_experts=num_redundant_experts,
        )

        # Use the factory's validated counts, including its effective EP size.
        moe_config = self.experts.moe_config
        self.n_routed_experts = num_experts
        self.n_logical_experts = moe_config.num_logical_experts
        self.n_physical_experts = moe_config.num_experts
        self.n_local_physical_experts = moe_config.num_local_experts
        self.n_redundant_experts = num_redundant_experts

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        router_logits, _ = self.gate(hidden_states)
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
        )
        return final_hidden_states.view(num_tokens, hidden_size)


def store_mla_draft_context_kv(
    layers: nn.ModuleList,
    context_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slot_mapping: torch.Tensor | list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None,
) -> None:
    """Project draft context during profiling and write the selected layers once KV cache is bound."""
    for layer_idx, layer in enumerate(layers):
        if isinstance(slot_mapping, (list, tuple)):
            slots = slot_mapping[layer_idx]
            if slots is None:
                continue
        else:
            slots = slot_mapping
        attn = layer.self_attn
        if slots is not None:
            cache = attn.kv_cache
            if isinstance(cache, torch.Tensor):
                rank = attn.impl.kv_lora_rank
                assert rank is not None
                cache = (cache[..., :rank], cache[..., rank:])
            if attn.impl._cache_requires_prolog_v3_writer(cache):
                attn.impl.exec_context_kv_prolog_v3(context_states, cos, sin, cache, slots)
                continue

        assert attn.fused_qkv_a_proj is not None and attn.q_lora_rank is not None
        qkv_lora = attn.fused_qkv_a_proj(context_states)[0]
        kv_no_split = qkv_lora[..., attn.q_lora_rank :].contiguous()
        if slots is not None:
            attn.impl.exec_kv_prefill(kv_no_split, cos, sin, cache, slots, return_bf16_kv=False)


class AscendKimiMLAAttention(UpstreamKimiMLAAttention):
    """Extend vLLM's generic Kimi MLA only for DSpark RoPE metadata."""

    def __init__(
        self,
        config,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        use_output_gate: bool,
        use_rope: bool,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        non_causal_multi_token_decode: bool = False,
        disable_mlapo: bool = False,
    ) -> None:
        upstream_config = copy(config)
        split_output_gate = (
            use_output_gate
            and q_lora_rank is not None
            and isinstance(quant_config, AscendModelSlimConfig)
            and quant_config.uses_kimi_k3_mixed_mla_projection(prefix)
        )
        # vLLM 0.33 fuses the gate into Q/KV. ModelSlim checkpoints can keep
        # this gate FLOAT while Q/KV are INT8; one packed quant method would
        # silently cast the gate and leave its quantization scales unloaded.
        upstream_config.mla_use_output_gate = use_output_gate and not split_output_gate
        super().__init__(
            config=upstream_config,
            hidden_size=hidden_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            use_nope=True,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        attention_layer = self._attention_layer
        if split_output_gate:
            self.g_proj = ColumnParallelLinear(
                hidden_size,
                num_heads * v_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )
            self.use_output_gate = True
            attention_layer.impl.g_proj = self.g_proj
            attention_layer.impl.use_output_gate = True
        if disable_mlapo:
            attention_layer.impl.enable_mlapo = False
            mark_fused_preprocess_weights(attention_layer.impl)
        if not use_rope and not non_causal_multi_token_decode:
            return

        rotary_emb = None
        if use_rope:
            rope_parameters = dict(config.rope_parameters)
            if rope_parameters["rope_type"] != "default":
                rope_parameters["rope_type"] = (
                    "deepseek_yarn" if rope_parameters.get("apply_yarn_scaling", True) else "deepseek_llama_scaling"
                )
            rotary_emb = get_rope(
                qk_rope_head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=rope_parameters,
                is_neox_style=False,
            )
            if rope_parameters["rope_type"] == "deepseek_yarn":
                scaling_factor = float(rope_parameters["factor"])
                mscale_all_dim = float(rope_parameters.get("mscale_all_dim", 0.0))
                if scaling_factor > 1 and mscale_all_dim:
                    mscale = 0.1 * mscale_all_dim * math.log(scaling_factor) + 1.0
                    self.scaling *= mscale * mscale

        # The upstream Kimi module has already constructed the platform-
        # registered MLA wrapper, including all projections and weight loaders.
        # Configure that existing Ascend attention layer for DSpark instead of
        # constructing and registering a second wrapper with the same prefix.
        attention_layer.scale = self.scaling
        attention_layer.non_causal_multi_token_decode = non_causal_multi_token_decode
        attention_layer.impl.scale = float(self.scaling)
        attention_layer.impl.rotary_emb = rotary_emb
        attention_layer.impl.use_mla_rope = use_rope

    @property
    def _attention_layer(self):
        return self.mla_attn.mla_attn

    @property
    def is_vl_first_layer(self) -> bool:
        return self.mla_attn.is_vl_first_layer

    @property
    def layer_name(self) -> str:
        return self._attention_layer.layer_name

    @property
    def impl(self):
        return self._attention_layer.impl

    @property
    def kv_cache(self):
        return self._attention_layer.kv_cache

    @kv_cache.setter
    def kv_cache(self, value):
        # Upstream clear_layer_kv_caches() assigns layer.kv_cache on teardown.
        self._attention_layer.kv_cache = value

    @property
    def kv_cache_dtype(self):
        return self._attention_layer.kv_cache_dtype

    @property
    def _k_scale(self):
        return self._attention_layer._k_scale

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.mla_attn(positions, hidden_states)


_DSA_GATE_COMM_STREAMS: dict[torch.device, torch.npu.Stream] = {}


def _make_dsa_gate_projection(g_proj: nn.Module, group: GroupCoordinator, num_heads: int, head_dim: int):
    layout = KDAInputProjectionTPLayout(group, num_heads, head_dim)

    def begin_gate(hidden: torch.Tensor) -> Callable[[], Callable[[], torch.Tensor]]:
        device = hidden.device
        comm_stream = _DSA_GATE_COMM_STREAMS.get(device)
        if comm_stream is None:
            # Each layer consumes its gate before the next layer starts.
            comm_stream = torch.npu.Stream(device=device)
            _DSA_GATE_COMM_STREAMS[device] = comm_stream
        owner, capacity = layout.prepare_input(hidden)
        owner = owner.contiguous()
        comm_stream.wait_stream(torch.npu.current_stream())
        owner.record_stream(comm_stream)
        with npu_stream_switch(comm_stream):
            gathered, gather_work = all_gather_async(owner, group)

        def project_gate() -> Callable[[], torch.Tensor]:
            gather_work.wait()
            consumer = torch.npu.current_stream()
            # Keep the contiguous send alive through the wait on the consuming stream.
            owner.record_stream(consumer)
            gathered.record_stream(consumer)
            gate = g_proj(gathered)[0].contiguous()
            comm_stream.wait_stream(consumer)
            gate.record_stream(comm_stream)
            with npu_stream_switch(comm_stream):
                received = torch.empty_like(gate)
                exchange = dist.all_to_all_single(received, gate, group=group.device_group, async_op=True)

            def finish_gate() -> torch.Tensor:
                exchange.wait()
                consumer = torch.npu.current_stream()
                gate.record_stream(consumer)
                received.record_stream(consumer)
                return layout.restore_gate(received, capacity)

            return finish_gate

        return project_gate

    return begin_gate


class AscendKimiDSAAttention(AscendKimiMLAAttention):
    """Kimi projections and output gate on the shared GLM/DeepSeek SFA stack."""

    def __init__(self, config, vllm_config: VllmConfig, prefix: str, topk_indices_buffer) -> None:
        # This constructor is patched by Ascend: it builds the same indexer,
        # cache layers, MLA wrapper, and sparse backend used by GLM DSA.
        DeepseekV2MLAAttention.__init__(
            self,
            vllm_config=vllm_config,
            config=copy(config),
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=prefix,
            topk_indices_buffer=topk_indices_buffer,
        )
        if config.mla_use_output_gate:
            gate_size = get_ascend_config().finegrained_tp_config.gproj_tensor_parallel_size
            if gate_size > 1:
                if config.num_attention_heads % gate_size:
                    raise ValueError(
                        f"gproj_tensor_parallel_size must divide the DSA head count ({config.num_attention_heads})."
                    )
                group = get_gproj_tp_group()
                self.g_proj = HeadParallelColumnLinear(
                    config.hidden_size,
                    config.num_attention_heads * config.v_head_dim,
                    tp_group=group,
                    bias=False,
                    gather_output=False,
                    quant_config=None,
                    prefix=f"{prefix}.g_proj",
                )
                self.impl.begin_gate = _make_dsa_gate_projection(
                    self.g_proj, group, config.num_attention_heads, config.v_head_dim
                )
            else:
                self.g_proj = ColumnParallelLinear(
                    config.hidden_size,
                    config.num_attention_heads * config.v_head_dim,
                    bias=False,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.g_proj",
                )
            self.impl.g_proj = self.g_proj


class AscendKimiDecoderLayer(UpstreamKimiDecoderLayer):
    """Upstream Kimi decoder structure with Ascend attention backends."""

    def __init__(
        self,
        config,
        vllm_config: VllmConfig,
        prefix: str = "",
        use_sequence_parallel: bool = False,
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        """Select KDA or no-RoPE MLA and configure the layer residual path."""
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.is_moe = config.is_moe
        self.use_sequence_parallel = use_sequence_parallel
        layer_idx = self.layer_idx
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        if config.is_kda_layer(layer_idx):
            self.self_attn = AscendKimiK3DeltaAttention(
                config,
                vllm_config,
                prefix=f"{prefix}.self_attn",
            )
        elif getattr(config, "dsa_config", None) is not None and config.is_dsa_layer(layer_idx):
            self.self_attn = AscendKimiDSAAttention(config, vllm_config, f"{prefix}.self_attn", topk_indices_buffer)
        else:
            qk_nope_head_dim = config.qk_nope_head_dim
            qk_rope_head_dim = config.qk_rope_head_dim
            v_head_dim = config.v_head_dim
            kv_lora_rank = config.kv_lora_rank
            assert qk_nope_head_dim is not None
            assert qk_rope_head_dim is not None
            assert v_head_dim is not None
            assert kv_lora_rank is not None
            assert config.mla_use_nope is True
            self.self_attn = AscendKimiMLAAttention(
                config=config,
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
                q_lora_rank=config.q_lora_rank,
                kv_lora_rank=kv_lora_rank,
                use_output_gate=bool(config.mla_use_output_gate),
                use_rope=False,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )

        self.is_moe_layer = is_moe_layer_idx(config, layer_idx)
        if self.is_moe_layer:
            self.block_sparse_moe = AscendKimiMoE(
                config=config,
                vllm_config=vllm_config,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                use_sequence_parallel=use_sequence_parallel,
            )
            self.mlp = self.block_sparse_moe
        else:
            self.mlp = AscendKimiMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=not use_sequence_parallel,
                prefix=f"{prefix}.mlp",
                use_sequence_parallel=use_sequence_parallel,
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
            )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

        attn_res_block_size = config.attn_res_block_size
        self.use_attn_residuals = attn_res_block_size is not None
        if attn_res_block_size is not None:
            self.attn_res_block_size = attn_res_block_size
            self.is_block_write_layer = layer_idx % attn_res_block_size == 0
            self.block_write_idx = layer_idx // attn_res_block_size
            self.prev_valid_blocks = cdiv(layer_idx, attn_res_block_size)
            self.self_attention_res_norm = RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
            self.mlp_res_norm = RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
            self.self_attention_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.self_attention_res_proj",
            )
            self.mlp_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.mlp_res_proj",
            )

        if self.use_sequence_parallel:
            self.self_attn.o_proj.reduce_results = False

        self.fuse_o_proj_mm_reduce_scatter = self._enable_o_proj_mm_reduce_scatter(vllm_config)

    def _enable_o_proj_mm_reduce_scatter(self, vllm_config: VllmConfig) -> bool:
        if not self.use_sequence_parallel or not self.use_attn_residuals:
            return False
        # Fusion uses each PP stage's existing TP group and returns the same
        # SP token shard as the separate projection and ReduceScatter.
        if not get_current_hardware_profile().supports(HardwareCapability.MM_REDUCE_SCATTER_AI_CPU_INFERENCE):
            return False
        if get_ascend_config().weight_nz_mode == 2:
            return False
        if vllm_config.lora_config is not None:
            return False
        o_proj = self.self_attn.o_proj
        # PCP KDA owns combined TP/PCP head shards and its own reductions.
        if isinstance(o_proj, HeadParallelRowLinear):
            return False
        if KimiOProjMMReduceScatterOp.unsupported_reason(o_proj) is not None:
            return False
        o_proj.custom_op = KimiOProjMMReduceScatterOp(o_proj)
        if isinstance(self.self_attn, AscendKimiMLAAttention):
            # The MLA custom op writes into a caller-owned output buffer. Its
            # token dimension must match the fused projection's TP shard.
            self.self_attn.mla_attn.output_token_shard_size = o_proj.tp_size
        elif isinstance(self.self_attn, AscendKimiK3DeltaAttentionBase):
            # The KDA custom op allocates a caller-owned output buffer in
            # piecewise mode; size its token dimension to the fused TP shard.
            self.self_attn.output_token_shard_size = o_proj.tp_size
        return True

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        prefix_delta: torch.Tensor | None = None,
        **kwargs,
    ):
        if self.use_attn_residuals:
            assert residual is not None
            return self.forward_attn_residual(positions, hidden_states, residual, prefix_delta)
        assert prefix_delta is None
        return super().forward(positions, hidden_states, residual, **kwargs)

    def _run_self_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # Ascend attention returns its output instead of filling an AMD buffer.
        return self.self_attn(positions=positions, hidden_states=hidden_states)

    def prepare_attn_residual(
        self,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor,
        addend: torch.Tensor | None = None,
        return_materialized: bool = False,
        optimize_prefill: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The previous MLP add is rounded to BF16 before it becomes either a
        # DSpark raw prefix or an AttnRes input. A block boundary stores that
        # same prefix, while the mixture reads only the older valid slots.
        return torch.ops._C_ascend.attn_res_fwd(
            prefix_sum,
            addend,
            block_residual,
            self.self_attention_res_proj.weight,
            self.self_attention_res_norm.weight,
            self.self_attention_res_norm.variance_epsilon,
            self.prev_valid_blocks,
            self.input_layernorm.weight,
            self.input_layernorm.variance_epsilon,
            self.block_write_idx if self.is_block_write_layer else -1,
            return_materialized,
            optimize_prefill=optimize_prefill,
        )

    def forward_attn_residual(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        prefix_delta: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Kimi attention residuals with Ascend attention and MoE.

        Mirrors upstream vLLM main (#50592/#50593): `prefix_delta` is folded
        into the prefix stream before each attn-res mixture, the input and
        post-attention norms are fused into the mixture, and the layer
        returns ``(prefix_sum, block_residual, hidden_states)``.
        """
        # The fused op returns the new prefix (`prefix + delta`) as its
        # second result, whereas upstream's `_apply_attn_res` mutates
        # `prefix_sum` in place; capture it explicitly to mirror upstream.
        if torch.compiler.is_compiling():
            if self.is_block_write_layer:
                if prefix_delta is None:
                    prefix_sum = hidden_states
                    hidden_states = torch.ops.vllm.ascend_kimi_attn_res_fwd_write(
                        prefix_sum,
                        block_residual,
                        self.self_attention_res_proj.weight,
                        self.self_attention_res_norm.weight,
                        self.self_attention_res_norm.variance_epsilon,
                        self.prev_valid_blocks,
                        self.input_layernorm.weight,
                        self.input_layernorm.variance_epsilon,
                        self.block_write_idx,
                        True,
                        False,
                    )
                else:
                    hidden_states, prefix_sum = torch.ops.vllm.ascend_kimi_attn_res_fwd_add_write(
                        hidden_states,
                        prefix_delta,
                        block_residual,
                        self.self_attention_res_proj.weight,
                        self.self_attention_res_norm.weight,
                        self.self_attention_res_norm.variance_epsilon,
                        self.prev_valid_blocks,
                        self.input_layernorm.weight,
                        self.input_layernorm.variance_epsilon,
                        self.block_write_idx,
                        True,
                        False,
                    )
            elif prefix_delta is None:
                prefix_sum = hidden_states
                hidden_states = torch.ops.vllm.ascend_kimi_attn_res_fwd(
                    prefix_sum,
                    block_residual,
                    self.self_attention_res_proj.weight,
                    self.self_attention_res_norm.weight,
                    self.self_attention_res_norm.variance_epsilon,
                    self.prev_valid_blocks,
                    self.input_layernorm.weight,
                    self.input_layernorm.variance_epsilon,
                    True,
                    False,
                )
            else:
                hidden_states, prefix_sum = torch.ops.vllm.ascend_kimi_attn_res_fwd_add(
                    hidden_states,
                    prefix_delta,
                    block_residual,
                    self.self_attention_res_proj.weight,
                    self.self_attention_res_norm.weight,
                    self.self_attention_res_norm.variance_epsilon,
                    self.prev_valid_blocks,
                    self.input_layernorm.weight,
                    self.input_layernorm.variance_epsilon,
                    True,
                    False,
                )
        else:
            block_write_idx = self.block_write_idx if self.is_block_write_layer else -1
            hidden_states, prefix_sum, _ = torch.ops._C_ascend.attn_res_fwd(
                hidden_states,
                prefix_delta,
                block_residual,
                self.self_attention_res_proj.weight,
                self.self_attention_res_norm.weight,
                self.self_attention_res_norm.variance_epsilon,
                self.prev_valid_blocks,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
                block_write_idx,
            )
        if self.is_block_write_layer:
            prefix_sum = None

        if self.use_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)
            hidden_states = hidden_states[: positions.shape[0]]
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
        )
        # The fused O-projection also returns a token shard on its fallback
        # path. Reducing it again would shrink the prefix relative to the bank.
        if self.use_sequence_parallel and not self.fuse_o_proj_mm_reduce_scatter:
            if isinstance(self.self_attn, AscendKimiK3DeltaAttention):
                tp_size = get_tensor_model_parallel_world_size()
                num_pad_rows = (-hidden_states.shape[0]) % tp_size
                if num_pad_rows > 0:
                    hidden_states = pad_rows(hidden_states, num_pad_rows)
            hidden_states = sp_reduce_scatter(hidden_states)

        if prefix_sum is None:
            prefix_sum = hidden_states
            prefix_delta = None
        else:
            prefix_delta = hidden_states

        mlp_valid_blocks = self.prev_valid_blocks + (1 if self.is_block_write_layer else 0)
        if torch.compiler.is_compiling():
            if prefix_delta is None:
                hidden_states = torch.ops.vllm.ascend_kimi_attn_res_fwd(
                    prefix_sum,
                    block_residual,
                    self.mlp_res_proj.weight,
                    self.mlp_res_norm.weight,
                    self.mlp_res_norm.variance_epsilon,
                    mlp_valid_blocks,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                    True,
                    False,
                )
            else:
                hidden_states, prefix_sum = torch.ops.vllm.ascend_kimi_attn_res_fwd_add(
                    prefix_sum,
                    prefix_delta,
                    block_residual,
                    self.mlp_res_proj.weight,
                    self.mlp_res_norm.weight,
                    self.mlp_res_norm.variance_epsilon,
                    mlp_valid_blocks,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                    True,
                    False,
                )
        else:
            hidden_states, prefix_sum, _ = torch.ops._C_ascend.attn_res_fwd(
                prefix_sum,
                prefix_delta,
                block_residual,
                self.mlp_res_proj.weight,
                self.mlp_res_norm.weight,
                self.mlp_res_norm.variance_epsilon,
                mlp_valid_blocks,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
            )
        hidden_states = self.mlp(hidden_states)
        return prefix_sum, block_residual, hidden_states


def _needs_target_embedding(vllm_config: VllmConfig) -> bool:
    """Whether this PP stage must own the target input embedding."""
    return get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class AscendKimiLinearModel(UpstreamKimiLinearModel):
    """Kimi text model assembled from the Ascend decoder layer."""

    # Default for __new__-constructed unit-test fixtures that bypass __init__.
    # Normal initialization sets this via @support_torch_compile.
    do_not_compile: bool = True

    # The Ascend forward path carries cumulative auxiliary states across PP
    # via IntermediateTensors (see pp_transport.PPTransportDataType).
    supports_aux_hidden_states_over_pp = True
    # Upstream's reserve_aux_intermediate_tensor_slots / relay_aux_hidden_states
    # read this via getattr to name and forward the receive-buffer aux slots;
    # it must equal pp_transport's transport key prefix so both sides agree.
    AUX_HIDDEN_STATE_KEY = "pp_transport_aux_hidden_states_"

    packed_modules_mapping = {
        name: list(shards) for name, shards in UpstreamPackedKimiLinearModel.packed_modules_mapping.items()
    }
    packed_modules_mapping["fused_bfg_proj"] = [
        "b_proj",
        "f_a_proj",
        "g_proj",
    ]
    packed_modules_mapping["wk_weights_proj"] = ["wk", "weights_proj"]
    # Legacy Qwen3 GQA DSpark checkpoints consume the materialized input
    # to each selected Kimi layer. MLA DSpark checkpoints consume the raw
    # prefix-sum stream used by upstream vLLM, so keep that as the default.
    dspark_aux_capture_materialized = False
    # Resolved once in __init__ because vllm_version_is() is decorated with
    # @torch._dynamo.disable and cannot execute inside fullgraph compilation.
    # None preserves live lookup for __new__-constructed unit-test fixtures.
    _is_vllm_0_34_0: bool | None = None

    def _maybe_add_hidden_state(
        self,
        aux_hidden_states: list[torch.Tensor],
        layer_idx: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        # v0.34.0's mixin appends the live tensor when the additive residual
        # is None; vLLM main clones it (#66177) because the first layer
        # updates that buffer in place. Mirror the snapshot on the release
        # lane, keeping upstream's attn-res bank reset so the capture stays
        # the raw prefix sum.
        is_vllm_0_34_0 = self._is_vllm_0_34_0
        if is_vllm_0_34_0 is None:
            is_vllm_0_34_0 = vllm_version_is("0.34.0")
        if is_vllm_0_34_0 and layer_idx in self.aux_hidden_state_layers:
            if self.config.attn_res_block_size is not None:
                residual = None
            if residual is None:
                aux_hidden_states.append(hidden_states.clone())
                return aux_hidden_states
        return super()._maybe_add_hidden_state(aux_hidden_states, layer_idx, hidden_states, residual)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.vocab_size = config.vocab_size
        self._is_vllm_0_34_0 = vllm_version_is("0.34.0")
        # Only the last PP stage loads the drafter. Select its aux contract
        # on every stage before upstream reserves receive buffers/relay slots.
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.method == "dspark":
            draft_config = spec_config.draft_model_config.hf_config
            self.dspark_aux_capture_materialized = draft_config.model_type == "qwen3" and any(
                arch in ("DSparkDraftModel", "Qwen3DSparkModel") for arch in (draft_config.architectures or ())
            )
        elif spec_config is not None and spec_config.method == "dflash":
            draft_hf_config = getattr(spec_config.draft_model_config, "hf_config", None)
            dflash_config = getattr(draft_hf_config, "dflash_config", None)
            # Checkpoints such as Kimi-K3.1-Dflash2-Preview set
            # aux_hidden_stream="attn_res": the draft was trained against
            # the AttnRes mixture, not the raw residual prefix sum.
            # Upstream gates the same stream behind
            # VLLM_KIMI_K3_AUX_ATTN_RES_STREAM; read the draft's own
            # declaration so prefix-sum capture stays the default for
            # DFlash checkpoints that do not set it.
            self.dspark_aux_capture_materialized = isinstance(dflash_config, dict) and (
                dflash_config.get("aux_hidden_stream") == "attn_res"
            )
        # vLLM's generic MoE SP switch currently requires DP > 1. K3 also
        # needs the same rank-local token layout for the TP/EP, DP=1 topology
        # that FlashComm used before the standard SP operators were available.
        parallel_config = vllm_config.parallel_config
        # Physical expert slots appended by EPLB; load_weights needs the count
        # so the duplicated initial expert placements receive weights.
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts if parallel_config.enable_eplb else 0
        )
        self.use_sequence_parallel = parallel_config.enable_expert_parallel and parallel_config.tensor_parallel_size > 1

        if _needs_target_embedding(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        topk_indices_buffer = (
            torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.index_topk,
                dtype=torch.int32,
                device=current_platform.device_type,
            )
            if getattr(config, "dsa_config", None) is not None
            else None
        )

        def get_layer(prefix: str):
            return AscendKimiDecoderLayer(
                config,
                vllm_config,
                prefix,
                use_sequence_parallel=self.use_sequence_parallel,
                topk_indices_buffer=topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = RMSNorm(
                    config.hidden_size,
                    eps=config.rms_norm_eps,
                )
                self.output_attn_res_proj = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.output_attn_res_proj",
                )
        else:
            self.norm = PPMissingLayer()
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = PPMissingLayer()
                self.output_attn_res_proj = PPMissingLayer()

        world_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % world_size == 0, "num_attention_heads must be divisible by world_size"

    def _cache_aux_pp_layout(self) -> None:
        super()._cache_aux_pp_layout()
        if (
            self.config.attn_res_block_size is None
            or not self.dspark_aux_capture_materialized
            or not model_parallel_is_initialized()
        ):
            return
        pp = get_pp_group()
        if not pp.is_first_rank:
            # A materialized state at start_layer belongs to this stage,
            # unlike the raw state emitted by the preceding stage.
            self._aux_slot_base_cached = bisect_left(self.aux_hidden_state_layers, self.start_layer)
            # v0.34.0 caches the receive count inside the mixin, before the
            # boundary above moves into this stage; sync it for collection.
            if vllm_version_is("0.34.0") and pp.is_last_rank:
                self._aux_upstream_total_cached = self._aux_slot_base_cached

    def aux_hidden_state_slot_keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if self.config.attn_res_block_size is None or not self.dspark_aux_capture_materialized:
            return super().aux_hidden_state_slot_keys()
        pp = get_pp_group()
        if pp.world_size < 2:
            return (), ()
        # Materialized DSpark captures before layer L. A cut at L belongs
        # to the receiving stage, unlike raw post-layer capture.
        base = self._aux_slot_base_cached
        end = base if pp.is_last_rank else bisect_left(self.aux_hidden_state_layers, self.end_layer)
        key = self.AUX_HIDDEN_STATE_KEY
        return tuple(f"{key}{i}" for i in range(base)), tuple(f"{key}{i}" for i in range(base, end))

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        if self.config.attn_res_block_size is None:
            return super().make_empty_intermediate_tensors(batch_size, dtype, device)
        # Materialized DSpark states are captured before a layer; raw states
        # are captured after the preceding layer. Handle a PP cut at either.
        return make_pp_empty_intermediate_tensors(
            self,
            super().make_empty_intermediate_tensors,
            include_start_layer=not self.dspark_aux_capture_materialized,
        )(batch_size, dtype, device)

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor] | tuple[str, torch.Tensor, dict[str, Any]]],
    ) -> set[str]:
        """Load standalone gates before upstream packed mappings and EPLB."""
        params_dict = dict(self.named_parameters())
        standalone_gate_params: set[str] = set()
        gate_mapping = (
            (".indexer.wk.", ".indexer.wk_weights_proj.", 0),
            (".indexer.weights_proj.", ".indexer.wk_weights_proj.", 1),
            (".b_proj.weight", ".fused_bfg_proj.weight", 0),
            (".f_a_proj.weight", ".fused_bfg_proj.f_a_weight", None),
            (".f_b_proj.weight", ".fused_bfg_proj.f_b_weight", None),
            (".g_proj.weight", ".fused_bfg_proj.weight", 2),
        )

        def remap_mixed_gate_weights():
            for args in weights:
                name, loaded_weight = args[:2]
                # Load standalone G, B and F_a before upstream can map them into packed projections.
                # Upstream loads standalone F_b by name. Only fused F_b needs the mapping below.
                if name in params_dict and any(token in name for token in (".g_proj.", ".b_proj.", ".f_a_proj.")):
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    kwargs = args[2] if len(args) > 2 else {}
                    weight_loader(param, loaded_weight, **kwargs)
                    standalone_gate_params.add(name)
                    continue
                for source, target, shard_id in gate_mapping:
                    if source not in name:
                        continue
                    mapped_name = name.replace(source, target)
                    if mapped_name in params_dict:
                        kwargs = dict(args[2]) if len(args) > 2 else {}
                        kwargs["loaded_shard_id"] = shard_id
                        if ".self_attn.indexer." in mapped_name:
                            # The Ascend DSA stack builds the GLM/DeepSeek
                            # indexer under self_attn.indexer.*, while the
                            # inherited upstream loader renames every
                            # .self_attn.indexer.* weight to its native
                            # .dsa_indexer.* layout. Consume the mapped
                            # weight here, like the standalone gates above.
                            weight_loader = getattr(params_dict[mapped_name], "weight_loader", default_weight_loader)
                            weight_loader(params_dict[mapped_name], loaded_weight, **kwargs)
                            standalone_gate_params.add(mapped_name)
                        else:
                            yield mapped_name, loaded_weight, kwargs
                        break
                else:
                    if ".self_attn.indexer." in name and name in params_dict:
                        # Un-fused indexer weights (wq_b, k_norm) already
                        # match the Ascend parameter names; load them here
                        # so the upstream DSA rename never sees them.
                        param = params_dict[name]
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        kwargs = args[2] if len(args) > 2 else {}
                        weight_loader(param, loaded_weight, **kwargs)
                        standalone_gate_params.add(name)
                    else:
                        yield args

        loaded_params = super().load_weights(
            load_eplb_expert_weights(self, remap_mixed_gate_weights(), self.n_redundant_experts)
        )
        return loaded_params | standalone_gate_params

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        # vLLM main's AMD specialized-decode plan. It is always None on NPU:
        # specialized_decode_config resolves None for the auto backend and
        # rejects latency_specialized, so the fused Ascend path ignores it.
        step=None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if self.config.attn_res_block_size is None:
            return super().forward(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                step=step,
                **kwargs,
            )

        full_num_tokens = positions.shape[0]
        if get_pp_group().is_first_rank:
            hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        materialized_aux = self.dspark_aux_capture_materialized
        # v0.34.0 relays earlier stages' aux slots through the PP tensors;
        # vLLM main merges them in the runner, so this yields [] there.
        # Only this stage's own captures are packed into the outgoing payload:
        # re-packing the relayed slots would duplicate them and shift the
        # local slot keys.
        remote_aux_hidden_states: list[torch.Tensor] = (
            [] if get_pp_group().is_first_rank else self.collect_remote_aux_hidden_states(intermediate_tensors)
        )
        aux_hidden_states: list[torch.Tensor] = []
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                # Every stage starts with a full-token padding mask, even
                # though only the first stage starts with full activations.
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding,
                    positions,
                )
            # Every stage starts from full-sequence tensors - the previous
            # stage closed its sequence-parallel region at the boundary -
            # and keeps its own shard afterwards, matching DeepSeek V4.
            hidden_states = sp_shard(hidden_states)
            if residual is not None:
                residual = sp_shard(residual)
            remote_aux_hidden_states = [sp_shard(aux) for aux in remote_aux_hidden_states]
        if not materialized_aux and get_pp_group().is_first_rank:
            aux_hidden_states = self._maybe_add_hidden_state(
                aux_hidden_states,
                self.start_layer,
                hidden_states,
                residual,
            )
        attn_res_block_num = cdiv(
            self.end_layer,
            self.config.attn_res_block_size,
        )
        block_residual = hidden_states.new_empty(
            hidden_states.size(0),
            attn_res_block_num,
            hidden_states.size(1),
        )
        if residual is not None:
            block_residual[:, : residual.size(1), :].copy_(residual)
        residual = block_residual

        prefix_delta: torch.Tensor | None = None
        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            if materialized_aux and layer_idx in self.aux_hidden_state_layers:
                # Capture the layer input before the layer consumes it. This
                # fused call has no bank writeback, so it has no side effects
                # on the residual state.
                prefix_input = hidden_states + prefix_delta if prefix_delta is not None else hidden_states
                if torch.compiler.is_compiling():
                    captured_aux = torch.ops.vllm.ascend_kimi_attn_res_fwd_materialized(
                        prefix_input,
                        residual,
                        layer.self_attention_res_proj.weight,
                        layer.self_attention_res_norm.weight,
                        layer.self_attention_res_norm.variance_epsilon,
                        layer.prev_valid_blocks,
                    )
                else:
                    captured_aux = torch.ops._C_ascend.attn_res_fwd(
                        prefix_input,
                        None,
                        residual,
                        layer.self_attention_res_proj.weight,
                        layer.self_attention_res_norm.weight,
                        layer.self_attention_res_norm.variance_epsilon,
                        layer.prev_valid_blocks,
                        return_materialized=True,
                    )[2]
                aux_hidden_states.append(captured_aux)
            hidden_states, residual, prefix_delta = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
                prefix_delta=prefix_delta,
            )
            if not materialized_aux and (layer_idx + 1) in self.aux_hidden_state_layers:
                self._maybe_add_hidden_state(
                    aux_hidden_states,
                    layer_idx + 1,
                    hidden_states + prefix_delta if prefix_delta is not None else hidden_states,
                    residual,
                )

        if not get_pp_group().is_last_rank and prefix_delta is not None:
            hidden_states = hidden_states + prefix_delta
        if not get_pp_group().is_last_rank:
            if self.use_sequence_parallel:
                # The next PP rank expects full-sequence tensors; close the
                # sequence-parallel region before crossing the boundary so the
                # upstream PP transport only sees replicated tensors.
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                residual = sp_all_gather(residual)[:full_num_tokens]
                aux_hidden_states = [sp_all_gather(aux)[:full_num_tokens] for aux in aux_hidden_states]
            output = IntermediateTensors({"hidden_states": hidden_states, "residual": residual})
            return IntermediateTensors({**output.tensors, **self.pack_local_aux_hidden_states(aux_hidden_states)})

        # The loop above already captured aux for every ``(layer_idx + 1)``
        # in ``aux_hidden_state_layers``, including ``end_layer``; upstream
        # vLLM main does not add a boundary/final aux slot on top of it.
        if torch.compiler.is_compiling():
            if prefix_delta is None:
                hidden_states = torch.ops.vllm.ascend_kimi_attn_res_fwd(
                    hidden_states,
                    residual,
                    self.output_attn_res_proj.weight,
                    self.output_attn_res_norm.weight,
                    self.output_attn_res_norm.variance_epsilon,
                    attn_res_block_num,
                    None,
                    1e-5,
                    True,
                    False,
                )
            else:
                hidden_states, _ = torch.ops.vllm.ascend_kimi_attn_res_fwd_add(
                    hidden_states,
                    prefix_delta,
                    residual,
                    self.output_attn_res_proj.weight,
                    self.output_attn_res_norm.weight,
                    self.output_attn_res_norm.variance_epsilon,
                    attn_res_block_num,
                    None,
                    1e-5,
                    True,
                    False,
                )
        else:
            hidden_states, _, _ = torch.ops._C_ascend.attn_res_fwd(
                hidden_states,
                prefix_delta,
                residual,
                self.output_attn_res_proj.weight,
                self.output_attn_res_norm.weight,
                self.output_attn_res_norm.variance_epsilon,
                attn_res_block_num,
            )
        if materialized_aux and self.end_layer in self.aux_hidden_state_layers:
            aux_hidden_states.append(hidden_states)
        # Order the states by global layer position: everything relayed by the
        # upstream stages comes before this stage's own captures.
        aux_hidden_states = remote_aux_hidden_states + aux_hidden_states
        if self.use_sequence_parallel:
            if aux_hidden_states:
                hidden_size = hidden_states.shape[-1]
                packed_hidden_states = torch.cat(
                    [hidden_states, *aux_hidden_states],
                    dim=-1,
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)
                packed_hidden_states = packed_hidden_states[:full_num_tokens]
                hidden_states, *aux_hidden_states = packed_hidden_states.split(
                    hidden_size,
                    dim=-1,
                )
            else:
                hidden_states = sp_all_gather(hidden_states)
                hidden_states = hidden_states[:full_num_tokens]
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class KimiMixtureOfExperts(MixtureOfExperts):
    """MoE bookkeeping shared by the Ascend Kimi K3 adapters."""

    moe_mlp_layers: list[AscendKimiMoE]

    def extract_moe_parameters(self) -> None:
        self.expert_weights: list[Sequence[torch.Tensor]] = []
        self.num_expert_groups = getattr(self.config, "num_expert_group", None) or 1
        self.moe_layers = [moe.experts for moe in self.moe_mlp_layers]
        # EPLB state and transfers operate within this PP stage.
        self.num_moe_layers = len(self.moe_layers)
        example_moe = self.moe_mlp_layers[-1] if self.moe_mlp_layers else None
        if example_moe is None:
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
        else:
            self.num_logical_experts = example_moe.n_logical_experts
            self.num_physical_experts = example_moe.n_physical_experts
            self.num_local_physical_experts = example_moe.n_local_physical_experts
            self.num_routed_experts = example_moe.n_routed_experts
            self.num_shared_experts = example_moe.num_shared_experts or 0
            self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        # Rebalancing and elastic EP reuse the allocated per-rank weight slots.
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


class AscendKimiLinearForCausalLM(UpstreamKimiLinearForCausalLM, KimiMixtureOfExperts):
    """Causal-LM wrapper retaining vLLM 0.27 state/cache interfaces."""

    supports_replayssm: ClassVar[Literal[True]] = True
    packed_modules_mapping = AscendKimiLinearModel.packed_modules_mapping

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return get_head_sharded_state_shape(vllm_config, super().get_mamba_state_shape_from_config)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
            specialized_decode_config,
        )

        self.init_specialized_decode(specialized_decode_config(vllm_config))
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.model = AscendKimiLinearModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size,
            scale=getattr(self.config, "logit_scale", 1.0),
        )
        # Set MoE hyperparameters for the EPLB registration.
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        self.moe_mlp_layers = []
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            assert isinstance(layer, AscendKimiDecoderLayer)
            if isinstance(layer.mlp, AscendKimiMoE):
                self.moe_mlp_layers.append(layer.mlp)
        self.extract_moe_parameters()

    def set_dspark_aux_capture_materialized(self, enabled: bool) -> None:
        self.model.dspark_aux_capture_materialized = enabled

    def get_model_state_cls(self):
        """Use the Ascend hybrid state instead of the inherited ROCm one.

        vLLM main lets the AMD Kimi class provide its own model state; that
        state builds upstream attention metadata, which is invalid on NPU.
        """
        from vllm_ascend.models.kimi_k3.model_state import AscendKimiModelState

        return AscendKimiModelState


class AscendKimiK3MultiModalProjector(KimiK25MultiModalProjector):
    """Kimi projector with the optional ModelSlim output rotation."""

    def __init__(
        self,
        config,
        *args,
        prefix: str = "",
        enable_rotation: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(config, *args, prefix=prefix, **kwargs)
        self.rot_proj: ReplicatedLinear | None = None
        if enable_rotation:
            output_size = config.text_hidden_size
            self.rot_proj = ReplicatedLinear(
                output_size,
                output_size,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.rot_proj",
            )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        hidden_states = super().forward(image_features)
        rot_proj = self.rot_proj
        if rot_proj is not None:
            hidden_states = rot_proj(hidden_states)[0]
        return hidden_states


@MULTIMODAL_REGISTRY.register_processor(
    KimiK3MultiModalProcessor,
    info=KimiK3ProcessingInfo,
    dummy_inputs=KimiK3DummyInputsBuilder,
)
class AscendKimiK3ForConditionalGeneration(UpstreamKimiK3ForConditionalGeneration):
    """Upstream Kimi K3 multimodal wrapper with Ascend text/projector layers."""

    supports_replayssm: ClassVar[Literal[True]] = True

    @classmethod
    def get_packed_hybrid_block_size(cls, vllm_config, attn_page_size_1_token, mamba_page_size, alignment) -> None:
        # #66037 lets the native Kimi hook size a whole BLHNC row, including
        # indexer and draft pages. Ascend overlays each recurrent checkpoint
        # on one MLA page and keeps the other components in separate regions.
        # Request native per-page alignment and padding for that layout.
        return None

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return get_head_sharded_state_shape(vllm_config, super().get_mamba_state_shape_from_config)

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        self.config = model_config.hf_config
        self.quant_config = vllm_config.quant_config
        multimodal_config = model_config.multimodal_config
        assert multimodal_config is not None

        self.use_data_parallel = is_vit_use_data_parallel(
            self.config.vision_config.num_attention_heads,
        )
        self.hidden_size = self.config.text_config.hidden_size
        self.device = current_platform.current_device()
        vision_quant_config = self._maybe_ignore_quant_config(self.quant_config)

        with self._mark_tower_model(vllm_config, "image"):
            self.vision_tower = MoonViT3dPretrainedModel(
                self.config.vision_config,
                quant_config=vision_quant_config,
                prefix=maybe_prefix(prefix, "vision_tower"),
            )
            if vision_quant_config is not None:
                self.vision_tower = self.vision_tower.to(device=self.device)
            else:
                self.vision_tower = self.vision_tower.to(
                    device=self.device,
                    dtype=model_config.dtype,
                )

            input_norm = build_kimi_pixel_norm(model_config, self.vision_tower)
            if input_norm is not None:
                self.vision_tower.patch_embed.input_norm = input_norm

            self.mm_projector = AscendKimiK3MultiModalProjector(
                self.config.vision_config,
                use_data_parallel=self.use_data_parallel,
                quant_config=vision_quant_config,
                prefix=maybe_prefix(prefix, "mm_projector"),
                enable_rotation=get_rotation_path(vllm_config) is not None,
                # Both supported vLLM lanes require an explicit output hidden size.
                **{"out_hidden_size": self.hidden_size},
            )
        if vision_quant_config is not None:
            self.mm_projector = self.mm_projector.to(device=self.device)
        else:
            self.mm_projector = self.mm_projector.to(
                device=self.device,
                dtype=model_config.dtype,
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=self.config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["KimiLinearForCausalLM"],
            )
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )
        self.media_placeholder = self.config.media_placeholder_token_id

    def get_language_model(self) -> AscendKimiLinearForCausalLM:
        return self.language_model

    def set_dspark_aux_capture_materialized(self, enabled: bool) -> None:
        self.language_model.set_dspark_aux_capture_materialized(enabled)
