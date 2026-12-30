#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#

from typing import Any

import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation, as_quantized_activation
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.utils import replace_parameter
from vllm.utils.math_utils import cdiv

from vllm_ascend.ascend_config import validate_additional_config_bool
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, use_cann_megamoe
from vllm_ascend.device.hardware_profile import WeightFormat
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights, build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmPackedWeights
from vllm_ascend.ops.fused_moe.moe_utils import cumsum_group_list, maybe_normalize_mxfp_scale_layout
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts, EplbExpertTensorList
from vllm_ascend.quantization.nz import mxfp8_nz
from vllm_ascend.quantization.utils import (
    DynamicMXQuantScaleAlg,
    can_use_gmm_swiglu_oai_mx_quant,
    get_dynamic_mx_quant_scale_alg,
)
from vllm_ascend.utils import (
    ASCEND_QUANTIZATION_METHOD,
    FP8_METHOD,
    _should_trans_nz,
    dispose_tensor,
    is_internal_npu_format,
    maybe_trans_nz,
    maybe_trans_nz_with_scale,
)
from vllm_ascend.weight_switch import WeightLoadPartition, WeightSwitchConfig, WeightSwitchLoadState

from ..base import (
    AscendLinearScheme,
    AscendMoEScheme,
    PreparedLinearInput,
    QuantType,
    WeightSwitchGatherSpec,
    require_mx_weight_format,
)
from ..registry import register_scheme

_MIN_AVG_ROWS_PER_EXPERT = 513
_MXFP8_NK_LAYOUT_N_DIM = 6144
_MXFP8_NK_LAYOUT_K_DIMS = frozenset((3072, 6144, 8192, 12288))
_MXFP8_NK_LAYOUT_GROUP_SIZE = 32
_MXFP8_NK_LAYOUT_CONFIG_KEY = "enable_mxfp8_qbmm_nk_layout"


def _is_mxfp8_qbmm_nk_shape(group_size: int, n_dim: int, scale_k_dim: int) -> bool:
    """Return whether an MXFP8 weight uses a target QBMM NK-layout shape."""
    return (
        group_size == _MXFP8_NK_LAYOUT_GROUP_SIZE
        and n_dim == _MXFP8_NK_LAYOUT_N_DIM
        and scale_k_dim * group_size in _MXFP8_NK_LAYOUT_K_DIMS
    )


def _per_expert_nz_weights(weight: torch.Tensor) -> list[torch.Tensor]:
    """Split a batched MoE weight into per-expert clones tiled as FRACTAL_NZ.

    The MegaMoe and batched paths disagree on whether they transpose (n, k) to
    (k, n) first, but both hand the kernel per-expert FRACTAL_NZ weights, so
    they share this clone-and-cast loop.
    """
    weight_list = []
    for expert in weight.unbind(dim=0):
        # unbind() returns views into the batched storage; npu_format_cast()
        # cannot consume a non-zero storage_offset out of place (it sizes the
        # destination from numel() and raises setStorage "out of bounds"), so
        # clone first and cast in place.
        expert = expert.clone()
        if expert.device.type == "npu":
            mxfp8_nz().cast_(expert)
        weight_list.append(expert)
    return weight_list


@register_scheme("W8A8_MXFP8", "linear")
class AscendW8A8MXFP8DynamicLinearMethod(AscendLinearScheme):
    """Linear method for Ascend W8A8_MXFP8 (Microscaling FP8) quantization.

    This scheme uses microscaling FP8 quantization with per-group scales.
    The activation is dynamically quantized to FP8 (E4M3FN format) with
    microscaling, and weights are stored in FP8 format with per-group scales.
    """

    quant_type: QuantType = QuantType.W8A8MXFP
    enable_mxfp8_qbmm_nk_layout: bool = False
    model_dtype = None
    weight_switch_gather_specs = (
        WeightSwitchGatherSpec("weight"),
        WeightSwitchGatherSpec("weight_scale"),
    )
    weight_switch_output_gather_specs = (
        WeightSwitchGatherSpec("weight", gather_dim=1),
        WeightSwitchGatherSpec("weight_scale", gather_dim=1),
    )
    supports_weight_switch = True
    supports_unaligned_tp_groups = True

    def __init__(self):
        require_mx_weight_format(WeightFormat.MXFP8)
        vllm_config = get_current_vllm_config()
        quant_description = getattr(vllm_config.quant_config, "quant_description", None) or {}
        self.group_size = quant_description.get("group_size", 32)
        self.dynamic_mx_quant_scale_alg = get_dynamic_mx_quant_scale_alg(vllm_config)
        additional_config = getattr(vllm_config, "additional_config", None)
        nk_layout_enabled = isinstance(additional_config, dict) and validate_additional_config_bool(
            additional_config.get(_MXFP8_NK_LAYOUT_CONFIG_KEY, False),
            f"additional_config.{_MXFP8_NK_LAYOUT_CONFIG_KEY}",
        )
        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        is_decode_bench = getattr(kv_transfer_config, "kv_connector", None) == "DecodeBenchConnector"
        is_decode_node = bool(
            kv_transfer_config is not None
            and (
                is_decode_bench
                or (
                    getattr(kv_transfer_config, "is_kv_consumer", False)
                    and not getattr(kv_transfer_config, "is_kv_producer", False)
                )
            )
        )
        self.enable_mxfp8_qbmm_nk_layout = is_decode_node and nk_layout_enabled

    def prepare_layer_for_parallel_weight_load(
        self,
        layer: torch.nn.Module,
        config: WeightSwitchConfig,
        load_partition: WeightLoadPartition,
    ) -> WeightSwitchLoadState:
        state = super().prepare_layer_for_parallel_weight_load(layer, config, load_partition)
        if config.world_size > 1:
            # PCP O-proj gathers along K after post-processing. Keep the local
            # compute weight in ND too, so HCCL can use the same storage without
            # an NZ-to-ND conversion or a separate communication copy.
            layer.skip_weight_nz_conversion = True
        return state

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        params_dict = {"weight": torch.empty(output_size, input_size, dtype=torch.float8_e4m3fn)}
        return params_dict

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        params_dict = {}
        params_dict["weight_scale"] = torch.empty(output_size, cdiv(input_size, self.group_size), dtype=torch.uint8)
        return params_dict

    def _quantize_input(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefix_padding, suffix_padding = vars(layer).get("mxfp8_tp_padding", (0, 0))
        if prefix_padding or suffix_padding:
            x = F.pad(x, (prefix_padding, suffix_padding), mode="constant", value=0)
        return torch_npu.npu_dynamic_mx_quant(
            x,
            dst_type=torch.float8_e4m3fn,
            scale_alg=self.dynamic_mx_quant_scale_alg,
        )

    def prepare_input_for_overlap(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
    ) -> PreparedLinearInput | None:
        """Move MX quant before the router wait while keeping QMM after it.

        Shared-expert inputs are two-dimensional. Higher-dimensional inputs
        keep the original wrapper so its output reshape remains unchanged.
        """
        if x.dim() != 2:
            return None
        quantized_x, pertoken_scale = self._quantize_input(layer, x)
        return PreparedLinearInput(quantized_x, pertoken_scale, x.dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor] | QuantizedActivation,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        qa = as_quantized_activation(x, self.input_quant_key())

        if isinstance(x, PreparedLinearInput):
            quantized_x = x.quantized
            assert x.scale is not None
            pertoken_scale = x.scale
            original_shape = quantized_x.shape
            output_dtype = x.output_dtype
        elif isinstance(x, tuple):
            quantized_x, pertoken_scale = x
            original_shape = quantized_x.shape
            output_dtype = torch.bfloat16
        elif qa is not None:
            quantized_x = qa.data
            pertoken_scale = qa.scale
            original_shape = qa.orig_shape
            output_dtype = qa.orig_dtype
        else:
            # reshape x for Qwen VL models
            original_shape = x.shape
            if x.dim() > 2:
                x = x.view(-1, x.shape[-1])
            quantized_x, pertoken_scale = self._quantize_input(layer, x)
            output_dtype = x.dtype

        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)

        output = torch_npu.npu_quant_matmul(
            quantized_x,
            layer.weight,
            layer.weight_scale,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=pertoken_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=output_dtype,
            group_sizes=[1, 1, self.group_size],
        )
        # reshape output for Qwen VL models
        if len(original_shape) > 2:
            output = output.view(*original_shape[:-1], -1)

        return output

    def apply_single_group_gmm(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Use single-group GMM for a bias-free, 2-D MXFP8 projection.

        This eager path targets QMM workspace/tiling submission overhead,
        for example in prefill QKV and routed down/up projections. The caller
        selects it only in eager execution; graph capture/replay, biased and
        higher-dimensional projections continue through ``apply``.

        ``x`` contains [tokens, K] activations, either unquantized or already
        quantized with MX scales (a tuple or PreparedLinearInput). All token
        rows form one group. Weights must have completed post-processing:
        ND uses [K, N]; single-group NZ uses [1, K, N] with the corresponding
        scale layout and ``_mxfp8_gmm_nz_layout`` set on the layer.
        """
        if isinstance(x, PreparedLinearInput):
            quantized_x = x.quantized
            if x.scale is None:
                raise ValueError("PreparedLinearInput scale must not be None for single-group GMM.")
            pertoken_scale = x.scale
            output_dtype = x.output_dtype
        elif isinstance(x, tuple):
            quantized_x, pertoken_scale = x
            output_dtype = torch.bfloat16
        else:
            quantized_x, pertoken_scale = self._quantize_input(layer, x)
            output_dtype = x.dtype

        weight = layer.weight
        weight_scale = layer.weight_scale
        if not getattr(layer, "_mxfp8_gmm_nz_layout", False):
            # Post-processing already adds the group dimension for NZ.
            # ND weights only need a view for this single-group call.
            weight = weight.unsqueeze(0)
            weight_scale = weight_scale.unsqueeze(0)
        group_list = torch.full((1,), quantized_x.shape[0], dtype=torch.int64, device=quantized_x.device)
        return torch_npu.npu_grouped_matmul(
            x=[quantized_x],
            weight=[weight],
            scale=[weight_scale],
            per_token_scale=[pertoken_scale],
            group_list=group_list,
            split_item=2,
            group_type=0,
            output_dtype=output_dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )[0]

    def input_quant_key(self):
        if self.quant_type is QuantType.W8A8MXFP:
            return kMxfp8Dynamic
        return None

    def _should_use_mxfp8_qbmm_nk_layout(
        self,
        layer: torch.nn.Module,
        padded_weight: torch.Tensor,
        n_dim: int,
        scale_k_dim: int,
        prefix_padding: int,
        suffix_padding: int,
    ) -> bool:
        """Whether a loaded MXFP8 weight benefits from an NK-NZ view.

        The N=6144 window makes the CANN QBMM tiling select 32 x 192 instead of
        24 x 256 once B is transposed. This layout is opt-in and limited to PD
        decode consumers because the same weights may serve large prefill
        batches in other deployments.
        """
        return (
            self.enable_mxfp8_qbmm_nk_layout
            and _is_mxfp8_qbmm_nk_shape(self.group_size, n_dim, scale_k_dim)
            and prefix_padding == 0
            and suffix_padding == 0
            and padded_weight.shape == (n_dim, scale_k_dim * self.group_size)
            and padded_weight.dtype == torch.float8_e4m3fn
            and not getattr(layer, "_single_group_gmm_nz", False)
            and not getattr(layer, "_fused_preprocess_managed", False)
            and not getattr(layer, "skip_weight_nz_conversion", False)
            and _should_trans_nz(padded_weight)
        )

    def process_weights_after_loading(self, layer):
        """Process weights after loading for MXFP8 inference.

        This method transforms weights for NPU MXFP8 computation:
        - weight: (output_size, input_size) -> (input_size, output_size)
        - weight_scale: (n_dim, k_dim) -> (k_dim//2, n_dim, 2)

        vLLM reload restores checkpoint-layout parameters and clears the
        post-loading guard before calling this method again. Callers managing
        loading themselves must call restore_weights_for_rl_loading() first.

        Address stability for ACL graph:
        The transformed buffer is what the ACL graph captures and replays. It is
        allocated once and cached on the layer; subsequent calls copy the
        (re)loaded original-shape data in place into the cached buffer so its
        data_ptr never changes across RL weight reloads.
        """

        # vLLM clears this guard before processing freshly reloaded weights.
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        # Store the unpadded shapes expected by the checkpoint loader.
        if not hasattr(layer, "_mxfp8_original_shapes"):
            layer._mxfp8_original_shapes = {
                "weight": tuple(layer.weight.data.shape),
                "weight_scale": tuple(layer.weight_scale.data.shape),
            }

        prefix_padding = suffix_padding = 0
        if isinstance(layer, RowParallelLinear):
            global_start = layer.tp_rank * layer.input_size_per_partition
            prefix_padding = global_start % self.group_size
            suffix_padding = -(prefix_padding + layer.input_size_per_partition) % self.group_size
        layer.mxfp8_tp_padding = (prefix_padding, suffix_padding)

        padded_weight = layer.weight.data
        if prefix_padding or suffix_padding:
            padded_weight = F.pad(
                padded_weight,
                (prefix_padding, suffix_padding),
                mode="constant",
                value=0,
            )

        n_dim, scale_k_dim = layer.weight_scale.data.shape
        # Shape should be padded if it cannot be divided by 2
        if scale_k_dim % 2 != 0:
            reshaped_scale = F.pad(layer.weight_scale.data, (0, 1), mode="constant", value=0)
            reshaped_scale = reshaped_scale.reshape(n_dim, scale_k_dim // 2 + 1, 2)
        else:
            reshaped_scale = layer.weight_scale.data.reshape(n_dim, scale_k_dim // 2, 2)
        use_nk_layout = self._should_use_mxfp8_qbmm_nk_layout(
            layer,
            padded_weight,
            n_dim,
            scale_k_dim,
            prefix_padding,
            suffix_padding,
        )
        layer._mxfp8_qbmm_nk_layout = use_nk_layout
        skip_weight_nz_conversion = getattr(layer, "skip_weight_nz_conversion", False)
        layer._mxfp8_gmm_nz_layout = (
            not use_nk_layout
            and getattr(layer, "_single_group_gmm_nz", False)
            and not getattr(layer, "_fused_preprocess_managed", False)
            and not skip_weight_nz_conversion
            and _should_trans_nz(padded_weight.transpose(0, 1).contiguous())
        )

        if use_nk_layout:
            # TODO: Remove this opt-in NK-NZ layout once CANN QBMM can use all
            # 32 A5 Cube cores for the existing KN-NZ N=6144 layout.
            # Keep physical [N, K] NZ storage and expose the transposed [K, N]
            # and scale views expected by the inherited QMM path. CANN uses the
            # strides to select transB and a 16-element N tiling alignment.
            nk_scale = reshaped_scale.contiguous()
            nk_weight = padded_weight.contiguous()
            if not hasattr(layer, "_mxfp8_weight_buf"):
                layer._mxfp8_weight_buf = maybe_trans_nz(nk_weight, **mxfp8_nz().cast_kwargs())
                layer._mxfp8_scale_buf = nk_scale
            else:
                weight_buffer = layer._mxfp8_weight_buf
                if weight_buffer.device.type == "npu":
                    destination_format = torch_npu.get_npu_format(weight_buffer)
                    if torch_npu.get_npu_format(nk_weight) != destination_format:
                        nk_weight = torch_npu.npu_format_cast(nk_weight, destination_format, **mxfp8_nz().cast_kwargs())
                weight_buffer.copy_(nk_weight)
                layer._mxfp8_scale_buf.copy_(nk_scale)
            layer.weight.data = layer._mxfp8_weight_buf.transpose(0, 1)
            layer.weight_scale.data = layer._mxfp8_scale_buf.transpose(0, 1)
        else:
            target_scale = reshaped_scale.transpose(0, 1)
            transposed_weight = padded_weight.transpose(0, 1).contiguous()
            if layer._mxfp8_gmm_nz_layout:
                # Add the group dimension before casting: WeightNz GMM needs
                # physical rank-5 NZ storage, not a view of rank-4 NZ storage.
                transposed_weight = transposed_weight.unsqueeze(0)
                target_scale = target_scale.unsqueeze(0)

            if not hasattr(layer, "_mxfp8_weight_buf"):
                # First call: allocate the persistent transformed buffers.
                layer._mxfp8_weight_buf = transposed_weight
                fused_preprocess_managed = getattr(layer, "_fused_preprocess_managed", False)
                if not fused_preprocess_managed and not skip_weight_nz_conversion:
                    layer._mxfp8_weight_buf = maybe_trans_nz(layer._mxfp8_weight_buf, **mxfp8_nz().cast_kwargs())
                layer._mxfp8_scale_buf = target_scale.contiguous()
            else:
                # Ordinary Linear can also own an NZ buffer. Match its physical format
                # before copying in place to preserve the address captured by ACL graphs.
                weight_buffer = layer._mxfp8_weight_buf
                if weight_buffer.device.type == "npu":
                    destination_format = torch_npu.get_npu_format(weight_buffer)
                    if torch_npu.get_npu_format(transposed_weight) != destination_format:
                        transposed_weight = torch_npu.npu_format_cast(
                            transposed_weight, destination_format, **mxfp8_nz().cast_kwargs()
                        )
                elif layer._mxfp8_gmm_nz_layout:
                    transposed_weight = maybe_trans_nz(transposed_weight, **mxfp8_nz().cast_kwargs())
                weight_buffer.copy_(transposed_weight)
                layer._mxfp8_scale_buf.copy_(target_scale.contiguous())

            layer.weight.data = layer._mxfp8_weight_buf
            layer.weight_scale.data = layer._mxfp8_scale_buf

        # V3 keeps views of the original ND storage. Ordinary QMM still uses NZ.
        if hasattr(layer, "agmm_v3_weight"):
            layer.agmm_v3_weight = padded_weight.t()
            layer.agmm_v3_scale = reshaped_scale

        # Mark post-load processing complete
        layer._already_called_process_weights_after_loading = True

    def restore_weights_for_rl_loading(self, layer):
        """Restore weights to original shapes for RL weight reloading.

        Call this before model.load_weights() when managing reloads manually.
        vLLM's reload lifecycle restores the checkpoint layout itself and does
        not need this method.

        After weight loading, call process_weights_after_loading() again to
        re-apply the MXFP8 transformations.

        Shape transformations reversed:
        - weight: (input_size, output_size) -> (output_size, input_size)
        - weight_scale: (k_dim//2, n_dim, 2) -> (n_dim, k_dim)
        """

        if not getattr(layer, "_already_called_process_weights_after_loading", False):
            # Not transformed, nothing to restore
            return

        if not hasattr(layer, "_mxfp8_original_shapes"):
            err_msg = (
                "[vllm-ascend/W8A8_MXFP8] Cannot restore weights: original "
                "shapes not recorded. "
                "This should not happen if process_weights_after_loading was called first."
            )
            logger.error(err_msg)
            raise RuntimeError(err_msg)

        scale = layer.weight_scale.data
        if getattr(layer, "_mxfp8_gmm_nz_layout", False):
            restored_weight = torch_npu.npu_format_cast(layer.weight.data, 2, customize_dtype=torch.float8_e4m3fn)
            target_weight = restored_weight.squeeze(0).transpose(0, 1).contiguous()
            layer.weight.data = target_weight
            scale = scale.squeeze(0)
            # Retain the transformed buffers captured by ACL graphs.
            # process_weights_after_loading copies reloaded data into them.
            layer._mxfp8_gmm_nz_layout = False
        else:
            target_weight = layer.weight.data.transpose(0, 1).contiguous()
            layer.weight.data = layer.weight.data.transpose(0, 1)
            layer.weight.data.copy_(target_weight)

        # MXFP8 packs pairs of scales, padding the last pair for odd group counts.
        groups = layer._mxfp8_original_shapes["weight_scale"][1]
        layer.weight_scale.data = scale.transpose(0, 1).flatten(1)[:, :groups].contiguous()
        layer._mxfp8_qbmm_nk_layout = False

        # Allow post-load processing after the next weight load
        layer._already_called_process_weights_after_loading = False


@register_scheme("W8A8_MXFP8", "moe")
class AscendW8A8MXFP8DynamicFusedMoEMethod(AscendMoEScheme):
    """FusedMoe method for Ascend W8A8_MXFP8."""

    model_dtype = None
    quant_type: QuantType = QuantType.W8A8MXFP
    act_quant_type: torch.dtype = torch.float8_e4m3fn
    fused_activations = frozenset({"silu", "swiglustep"})
    supports_eplb = True

    def __init__(self, *, w13_num_shards: int = 2):
        require_mx_weight_format(WeightFormat.MXFP8)
        vllm_config = get_current_vllm_config()
        quant_description = getattr(vllm_config.quant_config, "quant_description", None) or {}
        self.group_size = quant_description.get("group_size", 32)
        self.w13_num_shards = w13_num_shards
        if w13_num_shards == 1:
            self.supported_non_gated_activations = frozenset({MoEActivation.RELU2_NO_MUL.value})
        self.use_expert_weight_list = vllm_config.parallel_config.enable_eplb is True
        self._dynamic_mx_quant_scale_alg = get_dynamic_mx_quant_scale_alg(vllm_config)
        self._act_quant_scale_alg = self._dynamic_mx_quant_scale_alg
        self._swiglu_oai_weight_ready = False
        text = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
        num_shared = getattr(text, "n_shared_experts", None)
        if num_shared is None:
            num_shared = getattr(text, "num_shared_experts", None)
        self.deepgemm_packed_weights = (
            DeepGemmPackedWeights(num_shared_experts=int(num_shared or 0), mma_type="fp8xfp8")
            if (
                self.group_size == 32
                and self.w13_num_shards == 2
                and self._dynamic_mx_quant_scale_alg == DynamicMXQuantScaleAlg.MAX_EXPONENT
            )
            else None
        )

    def supports_fused_activation(self, activation: MoEActivation) -> bool:
        # Only MiniMax's A5 CEIL-scale MXFP8 path has been validated with the
        # fused clipped activation. Keep the scale and activation requirements
        # together without changing the supported activations of other models.
        return super().supports_fused_activation(activation) or (
            self._dynamic_mx_quant_scale_alg == DynamicMXQuantScaleAlg.CEIL
            and activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE
        )

    def get_weight(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight"] = torch.empty(
            num_experts, self.w13_num_shards * intermediate_size_per_partition, hidden_sizes, dtype=torch.float8_e4m3fn
        )
        param_dict["w2_weight"] = torch.empty(
            num_experts, hidden_sizes, intermediate_size_per_partition, dtype=torch.float8_e4m3fn
        )
        return param_dict

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        param_dict = {}
        param_dict["w13_weight_scale"] = torch.empty(
            num_experts,
            self.w13_num_shards * intermediate_size_per_partition,
            hidden_sizes // self.group_size,
            dtype=torch.uint8,
        )

        param_dict["w2_weight_scale"] = torch.empty(
            num_experts, hidden_sizes, intermediate_size_per_partition // self.group_size, dtype=torch.uint8
        )
        return param_dict

    def apply(
        self,
        layer: "AscendRoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if topk_weights is None or topk_ids is None:
            raise RuntimeError("topk_weights and topk_ids must be set before fused MoE execution.")

        moe_comm_method = _EXTRA_CTX.moe_comm_method
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=self.quant_type,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=layer.activation,
                mxfp_act_quant_type=torch.float8_e4m3fn,
                mxfp_weight_quant_type=torch.float8_e4m3fn,
                mxfp_scale_dtype=torch_npu.float8_e8m0fnu,
                mxfp_per_token_scale_dtype=torch_npu.float8_e8m0fnu,
                mxfp_use_bf16=(x.dtype in [torch.bfloat16, torch.float8_e4m3fn]),
            ),
            quant_method=self,
        )

    def get_fused_mc2_weights(self, layer: torch.nn.Module) -> MoEWeights:
        if hasattr(layer, "cann_mega_moe_w13_weight_list"):
            # MegaMoe consumes the non-transposed per-expert weight/scale lists
            # built in process_weights_after_loading (the non-mega path uses the
            # transposed single tensors below).
            shared_fusion = getattr(layer, "ascend_megamoe_shared_fusion", None)
            shared = shared_fusion.weights if shared_fusion is not None else None
            return MoEWeights(
                w1=layer.cann_mega_moe_w13_weight_list,
                w2=layer.cann_mega_moe_w2_weight_list,
                w1_scale=layer.cann_mega_moe_w13_weight_scale_list,
                w2_scale=layer.cann_mega_moe_w2_weight_scale_list,
                w1_scale_bias=None,
                w2_scale_bias=None,
                shared_w1=shared.w1 if shared else None,
                shared_w2=shared.w2 if shared else None,
                shared_w1_scale=shared.w1_scale if shared else None,
                shared_w2_scale=shared.w2_scale if shared else None,
            )
        return MoEWeights(
            w1=layer.w13_weight_list if self.use_expert_weight_list else layer.w13_weight,
            w2=layer.w2_weight_list if self.use_expert_weight_list else layer.w2_weight,
            w1_scale=layer.w13_weight_scale_list if self.use_expert_weight_list else layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale_list if self.use_expert_weight_list else layer.w2_weight_scale,
            w1_scale_bias=None,
            w2_scale_bias=None,
        )

    @staticmethod
    def get_eplb_weight_views(layer: torch.nn.Module) -> list:
        if getattr(layer, "_deepgemm_mega_moe", None) is not None:
            return [layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale]
        if hasattr(layer, "cann_mega_moe_w13_weight_list"):
            w13, w2 = layer.cann_mega_moe_w13_weight_list, layer.cann_mega_moe_w2_weight_list
            w13_scale, w2_scale = layer.cann_mega_moe_w13_weight_scale_list, layer.cann_mega_moe_w2_weight_scale_list
        elif hasattr(layer, "w13_weight_list"):
            w13, w2 = layer.w13_weight_list, layer.w2_weight_list
            w13_scale, w2_scale = layer.w13_weight_scale_list, layer.w2_weight_scale_list
        else:
            return [
                layer.w13_weight.transpose(1, 2),
                layer.w2_weight.transpose(1, 2),
                layer.w13_weight_scale.transpose(1, 2),
                layer.w2_weight_scale.transpose(1, 2),
            ]

        # Gloo must reproduce the NZ cast used by _per_expert_nz_weights for both MegaMoE and GMM. Scales stay ND.
        spec = mxfp8_nz()
        return [EplbExpertTensorList(w13, spec), EplbExpertTensorList(w2, spec), w13_scale, w2_scale]

    def process_weights_after_loading(self, layer):
        """Process weights after loading for MXFP8 inference.

        This method transforms weights for NPU MXFP8 computation:
        - w13_weight: (g_num, n_size, k_size) -> (g_num, k_size, n_size) in FRACTAL_NZ
        - w2_weight: (g_num, n_size, k_size) -> (g_num, k_size, n_size) in FRACTAL_NZ
        - w13_weight_scale: (g_num, n_size, k_size) -> (g_num, k_size//2, n_size, 2)
        - w2_weight_scale: (g_num, n_size, k_size) -> (g_num, k_size//2, n_size, 2)

        For RL training scenarios where weights need to be reloaded multiple times,
        this method stores original shapes and can be called multiple times safely.
        Use restore_weights_for_rl_loading() before weight reload, then call this
        method again after loading.
        """

        # Check if already transformed to avoid double transformation
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        moe_config = getattr(layer, "moe_config", None)
        if getattr(moe_config, "deepgemm_mega_moe", False) is True:
            from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts

            # The native packer consumes the original checkpoint weights and scales.
            layer._deepgemm_mega_moe = DeepGemmExperts(layer)
            layer._already_called_process_weights_after_loading = True
            return

        # Store original shapes for RL weight reloading
        # Only store on first call (when shapes are in original format)
        if not hasattr(layer, "_mxfp8_original_shapes"):
            layer._mxfp8_original_shapes = {
                "w13_weight": tuple(layer.w13_weight.data.shape),
                "w13_weight_scale": tuple(layer.w13_weight_scale.data.shape),
                "w2_weight": tuple(layer.w2_weight.data.shape),
                "w2_weight_scale": tuple(layer.w2_weight_scale.data.shape),
            }

        vllm_config = get_current_vllm_config()
        use_mega_moe = use_cann_megamoe(vllm_config)
        if use_mega_moe or self.use_expert_weight_list:
            self._process_expert_weights(layer, use_mega_moe)
            torch.npu.empty_cache()
        else:
            self._process_batched_weights(layer)

        self._swiglu_oai_weight_ready = False
        if not use_mega_moe:
            weights = self._get_weights(layer, "w13_weight")
            k, n = weights[0].shape[-2:]
            is_nz = all(is_internal_npu_format(w) for w in weights)
            self._swiglu_oai_weight_ready = is_nz and can_use_gmm_swiglu_oai_mx_quant(vllm_config, n=n, k=k)
        layer._already_called_process_weights_after_loading = True

    def _process_expert_weights(self, layer: torch.nn.Module, use_mega_moe: bool) -> None:
        for weight_name in ("w13_weight", "w2_weight"):
            scale_name = f"{weight_name}_scale"
            weight = getattr(layer, weight_name)
            scale = getattr(layer, scale_name)
            g_num, n_size, k_size = scale.shape
            scale_nd = scale.data.reshape(g_num, n_size, k_size // 2, 2)
            if use_mega_moe:
                weight_list = _per_expert_nz_weights(weight.data)
                list_prefix = "cann_mega_moe_"
            else:
                weight_nd = weight.data.transpose(1, 2).contiguous()
                scale_nd = scale_nd.transpose(1, 2).contiguous()
                weight_list = _per_expert_nz_weights(weight_nd)
                list_prefix = ""
            # Checkpoint E8M0 scales are stored as bytes; CANN requires their semantic dtype.
            scale_list = [expert.clone().view(torch.float8_e8m0fnu) for expert in scale_nd.unbind(dim=0)]

            self._update_expert_list(layer, f"{list_prefix}{weight_name}_list", weight_list)
            self._update_expert_list(layer, f"{list_prefix}{scale_name}_list", scale_list)

        for tensor_name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            replace_parameter(layer, tensor_name, getattr(layer, tensor_name).new_empty(0))

    @staticmethod
    def _process_batched_weights(layer: torch.nn.Module) -> None:
        """Keep the non-EPLB GMM path on graph-stable batched tensors."""
        if not hasattr(layer, "_mxfp8_moe_buffers"):
            layer._mxfp8_moe_buffers = {}
        for weight_name in ("w13_weight", "w2_weight"):
            weight = getattr(layer, weight_name)
            scale = getattr(layer, f"{weight_name}_scale")
            groups, channels, scale_size = scale.shape
            target_scale = scale.data.reshape(groups, channels, scale_size // 2, 2)
            if weight_name not in layer._mxfp8_moe_buffers:
                layer._mxfp8_moe_buffers[weight_name] = maybe_trans_nz_with_scale(
                    weight.data,
                    target_scale,
                    transpose_dims=(1, 2),
                    **mxfp8_nz().cast_kwargs(),
                )
            else:
                weight_buffer, scale_buffer = layer._mxfp8_moe_buffers[weight_name]
                source = weight.data.transpose(1, 2).contiguous()
                if weight_buffer.device.type == "npu":
                    destination_format = int(torch_npu.get_npu_format(weight_buffer))
                    if int(torch_npu.get_npu_format(source)) != destination_format:
                        source = torch_npu.npu_format_cast(
                            source, destination_format, customize_dtype=weight_buffer.dtype
                        )
                weight_buffer.copy_(source)
                scale_buffer.copy_(target_scale.transpose(1, 2).contiguous())
            weight.data, scale.data = layer._mxfp8_moe_buffers[weight_name]

    @staticmethod
    def _update_expert_list(layer: torch.nn.Module, name: str, values: list[torch.Tensor]) -> None:
        """Install expert tensors or refresh the existing graph-stable buffers."""
        current = getattr(layer, name, None)
        if current is None:
            setattr(layer, name, values)
            return
        if len(current) != len(values):
            raise ValueError(f"{name} changed expert count across weight reloads")
        for destination, source in zip(current, values):
            if destination.shape != source.shape or destination.dtype != source.dtype:
                raise ValueError(f"{name} changed tensor schema across weight reloads")
            if destination.device.type == "npu":
                destination_format = int(torch_npu.get_npu_format(destination))
                source_format = int(torch_npu.get_npu_format(source))
                if destination_format != source_format:
                    source = torch_npu.npu_format_cast(
                        source,
                        destination_format,
                        customize_dtype=destination.dtype,
                    )
            destination.copy_(source)

    def restore_weights_for_rl_loading(self, layer):
        """Restore weights to original shapes for RL weight reloading.

        This method must be called BEFORE model.load_weights() in RL training
        loops to restore the tensors to their original shapes that the weight
        loader expects.

        After weight loading, call process_weights_after_loading() again to
        re-apply the MXFP8 transformations.

        Shape transformations reversed:
        - w13_weight: (g_num, k_size, n_size) -> (g_num, n_size, k_size)
        - w2_weight: (g_num, k_size, n_size) -> (g_num, n_size, k_size)
        - w13_weight_scale: (g_num, k_size//2, n_size, 2) -> (g_num, n_size, k_size)
        - w2_weight_scale: (g_num, k_size//2, n_size, 2) -> (g_num, n_size, k_size)
        """

        if not getattr(layer, "_already_called_process_weights_after_loading", False):
            # Not transformed, nothing to restore
            return

        if hasattr(layer, "_deepgemm_mega_moe"):
            raise RuntimeError("RL weight reload cannot restore packed DeepGEMM MXFP8 weights.")

        if not hasattr(layer, "_mxfp8_original_shapes"):
            err_msg = (
                "[vllm-ascend/W8A8_MXFP8] Cannot restore weights: original "
                "shapes not recorded. "
                "This should not happen if process_weights_after_loading was called first."
            )
            logger.error(err_msg)
            raise RuntimeError(err_msg)

        orig_shapes = layer._mxfp8_original_shapes
        self._swiglu_oai_weight_ready = False
        if hasattr(layer, "_mxfp8_moe_buffers"):
            for weight_name in ("w13_weight", "w2_weight"):
                scale_name = f"{weight_name}_scale"
                weight = getattr(layer, weight_name)
                scale = getattr(layer, scale_name)
                weight_nd = (
                    torch_npu.npu_format_cast(weight.data, torch_npu.Format.ND)
                    if weight.device.type == "npu"
                    else weight.data
                )
                weight.data = weight_nd.transpose(1, 2).contiguous()
                scale.data = scale.data.transpose(1, 2).reshape(orig_shapes[scale_name]).contiguous()
            layer._already_called_process_weights_after_loading = False
            return

        use_mega_moe = hasattr(layer, "cann_mega_moe_w13_weight_list")
        list_prefix = "cann_mega_moe_" if use_mega_moe else ""
        for weight_name in ("w13_weight", "w2_weight"):
            scale_name = f"{weight_name}_scale"
            weight_list = getattr(layer, f"{list_prefix}{weight_name}_list")
            scale_list = getattr(layer, f"{list_prefix}{scale_name}_list")

            weight_nd = [
                torch_npu.npu_format_cast(weight, torch_npu.Format.ND) if weight.device.type == "npu" else weight
                for weight in weight_list
            ]
            # Ascend950 stack does not accept FP8 tensors; preserve their bytes.
            restored_weight = torch.stack([weight.view(torch.uint8) for weight in weight_nd])
            restored_scale = torch.stack([scale.view(torch.uint8) for scale in scale_list])
            if not use_mega_moe:
                restored_weight = restored_weight.transpose(1, 2)
                restored_scale = restored_scale.transpose(1, 2)
            weight_parameter = getattr(layer, weight_name)
            scale_parameter = getattr(layer, scale_name)
            restored_weight = restored_weight.contiguous().view(weight_parameter.dtype)
            restored_scale = restored_scale.reshape(orig_shapes[scale_name]).contiguous().view(scale_parameter.dtype)
            weight_parameter.data = restored_weight
            scale_parameter.data = restored_scale

        # Mark as not transformed (ready for weight loading)
        layer._already_called_process_weights_after_loading = False

    def _get_weights(self, layer, name):
        """Use per-expert lists only for EPLB; otherwise wrap the batched tensor."""
        if self.use_expert_weight_list:
            return getattr(layer, f"{name}_list")
        return [getattr(layer, name)]

    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput):
        layer = getattr(mlp_compute_input, "layer", None)
        if (
            layer is not None
            and self._swiglu_oai_weight_ready
            and mlp_compute_input.activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE
            and mlp_compute_input.swiglu_limit > 0
            # PR 16147 selects TensorAPI only when floor(M/E) exceeds 512.
            and mlp_compute_input.hidden_states.shape[0]
            >= _MIN_AVG_ROWS_PER_EXPERT * mlp_compute_input.group_list.shape[0]
        ):
            hidden_states, pertoken_scale = self._quant_hidden_states(
                mlp_compute_input.hidden_states, mlp_compute_input.dynamic_scale
            )
            out, out_scale = torch.ops._C_ascend.gmm_swiglu_oai_mx_quant(
                hidden_states,
                self._get_weights(layer, "w13_weight"),
                self._get_weights(layer, "w13_weight_scale"),
                pertoken_scale,
                mlp_compute_input.group_list,
                mlp_compute_input.group_list_type,
                mlp_compute_input.swiglu_limit,
                mlp_compute_input.swiglu_alpha,
                mlp_compute_input.swiglu_beta,
            )
            dispose_tensor(mlp_compute_input.hidden_states)
            return out, maybe_normalize_mxfp_scale_layout(out_scale)

        if mlp_compute_input.activation in (MoEActivation.SWIGLUOAI_UNINTERLEAVE, MoEActivation.SWIGLUSTEP):
            # Both modes consume GMM's contiguous [gate | up] BF16 output;
            # mode 1 would instead interpret alternating gate/up elements.
            hidden_states = self.apply_gmm1(mlp_compute_input)
            activation_kwargs: dict[str, Any]
            if mlp_compute_input.activation == MoEActivation.SWIGLUSTEP:
                # Mode 3 clamps gate after SiLU, matching SwigluStepAndMul
                # without alpha/bias or interleaving.
                activation_kwargs = dict(
                    swiglu_mode=3,
                    # Same post-SiLU limit as moe_mlp.py's unfused SWIGLUSTEP path.
                    clamp_limit=mlp_compute_input.swiglustep_limit,
                )
            else:
                # Mode 2 applies the non-interleaved SwiGLU-OAI activation:
                # clamp before activation, using the configured alpha/bias.
                activation_kwargs = dict(
                    swiglu_mode=2,
                    clamp_limit=mlp_compute_input.swiglu_limit,
                    glu_alpha=mlp_compute_input.swiglu_alpha,
                    glu_bias=mlp_compute_input.swiglu_beta,
                )
            hidden_states, out_scale = torch_npu.npu_swiglu_mx_quant(
                hidden_states,
                # vLLM list type 1 and operator group_mode 0 both mean token counts.
                group_index=cumsum_group_list(mlp_compute_input.group_list, mlp_compute_input.group_list_type, 1),
                group_mode=0,
                activate_left=True,
                dst_type=self.act_quant_type,
                scale_alg=self._dynamic_mx_quant_scale_alg,
                **activation_kwargs,
            )
            return hidden_states, maybe_normalize_mxfp_scale_layout(out_scale)

        hidden_states = mlp_compute_input.hidden_states
        hidden_states, pertoken_scale = self._quant_hidden_states(hidden_states, mlp_compute_input.dynamic_scale)
        assert layer is not None

        hidden_states, out_scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            x=hidden_states,
            weight=self._get_weights(layer, "w13_weight"),
            group_list=cumsum_group_list(mlp_compute_input.group_list, mlp_compute_input.group_list_type, 0),
            weight_scale=self._get_weights(layer, "w13_weight_scale"),
            x_scale=pertoken_scale,
            dequant_mode=2,
            quant_mode=2,
            dequant_dtype=torch.float32,
            quant_dtype=torch.float8_e4m3fn,
            x_dtype=None,
            weight_dtype=None,
            weight_scale_dtype=torch_npu.float8_e8m0fnu,
            x_scale_dtype=torch_npu.float8_e8m0fnu,
        )
        dispose_tensor(mlp_compute_input.hidden_states)
        return hidden_states, maybe_normalize_mxfp_scale_layout(out_scale)

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        hidden_states = mlp_compute_input.hidden_states
        hidden_states, pertoken_scale = self._quant_hidden_states(hidden_states, mlp_compute_input.dynamic_scale)
        layer = mlp_compute_input.layer
        assert layer is not None
        hidden_states = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=self._get_weights(layer, "w13_weight"),
            scale=self._get_weights(layer, "w13_weight_scale"),
            per_token_scale=[pertoken_scale],
            bias=None,
            split_item=2,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            group_list_type=mlp_compute_input.group_list_type,
            output_dtype=torch.bfloat16,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )[0]
        dispose_tensor(mlp_compute_input.hidden_states)
        return hidden_states

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        hidden_states, dynamic_scale = torch_npu.npu_dynamic_mx_quant(
            hidden_states, dst_type=self.act_quant_type, scale_alg=self._dynamic_mx_quant_scale_alg
        )
        return hidden_states, maybe_normalize_mxfp_scale_layout(dynamic_scale)

    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        assert layer is not None
        input_dtype = mlp_compute_input.hidden_states.dtype
        use_bf16 = input_dtype in [torch.bfloat16, torch.float8_e4m3fn]
        output_dtype = (
            input_dtype
            if input_dtype in [torch.bfloat16, torch.float16]
            else (torch.bfloat16 if use_bf16 else torch.float16)
        )
        return torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=self._get_weights(layer, "w2_weight"),
            scale=self._get_weights(layer, "w2_weight_scale"),
            bias=None,
            per_token_scale=[act_out_scale],
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            output_dtype=output_dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            x_dtype=None,
            weight_dtype=None,
        )[0]


@register_scheme("W8A8_MXFP8", "ds_linear")
@register_scheme(FP8_METHOD, "ds_linear")
class AscendW8A8MXFP8DSDynamicLinearMethod(AscendW8A8MXFP8DynamicLinearMethod):
    """DeepSeek V4 MXFP8 linear method for official FP8 and ModelSlim checkpoints.

    Official FP8 checkpoints store one float block scale per ``weight_block_size``
    tile. Those scales are expanded to the per-output, per-32 layout consumed by
    ``npu_quant_matmul``. ModelSlim ``W8A8_MXFP8`` checkpoints already store uint8
    per-group scales, so they keep the shared MXFP8 parameter layout. ``wo_a`` is
    additionally stored as grouped ND for DSA.
    """

    model_dtype = None
    weight_switch_gather_specs = (
        WeightSwitchGatherSpec("weight"),
        WeightSwitchGatherSpec("weight_scale"),
    )
    weight_switch_output_gather_specs = (
        WeightSwitchGatherSpec("weight"),
        WeightSwitchGatherSpec("weight_scale"),
    )
    supports_weight_switch = True

    def __init__(self, weight_block_size: list[int] | None = None):
        super().__init__()
        vllm_config = get_current_vllm_config()
        quant_config = getattr(vllm_config, "quant_config", None)
        self.quant_method = quant_config.get_name() if quant_config is not None else None
        self.block_size = self.group_size if weight_block_size is None else weight_block_size[0]
        self.o_lora_rank = vllm_config.model_config.hf_config.o_lora_rank

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        if self.quant_method == ASCEND_QUANTIZATION_METHOD:
            return super().get_pergroup_param(input_size, output_size, params_dtype, layer_type)
        params_dict = {}
        params_dict["weight_scale"] = torch.empty(
            output_size // self.block_size, input_size // self.block_size, dtype=torch.float32
        )
        params_dict["_packed_dim"] = 0
        params_dict["_packed_factor"] = self.block_size
        return params_dict

    def process_weights_after_loading(self, layer):
        if self.block_size % self.group_size != 0:
            raise ValueError(
                "MXFP8 weight block size must be divisible by the "
                f"runtime group size, got block_size={self.block_size}, "
                f"group_size={self.group_size}"
            )
        if self.quant_method != ASCEND_QUANTIZATION_METHOD:
            if layer.weight_scale.data.dtype == torch.float8_e8m0fnu:
                layer.weight_scale.data = layer.weight_scale.data.view(torch.uint8)
            else:
                layer.weight_scale.data = layer.weight_scale.data.view(torch.int32) >> 23 & 0xFF
                layer.weight_scale.data = layer.weight_scale.data.to(torch.uint8)

            input_repeat = self.block_size // self.group_size
            layer.weight_scale.data = layer.weight_scale.data.repeat_interleave(input_repeat, dim=1)
            layer.weight_scale.data = layer.weight_scale.data.repeat_interleave(self.block_size, dim=0)

        n_dim, k_dim = layer.weight_scale.data.shape
        layer.weight_scale.data = layer.weight_scale.data.reshape(n_dim, k_dim // 2, 2)
        layer.weight.data = layer.weight.data.transpose(0, 1)
        layer.weight_scale.data = layer.weight_scale.data.transpose(0, 1)

        if layer.prefix.endswith("wo_a"):
            # The layer may use OTP instead of the model's ordinary TP group.
            # Derive the group count from the loaded output shard.
            n_local_groups = layer.weight.shape[1] // self.o_lora_rank
            layer.weight.data = (
                layer.weight.data.T.reshape(n_local_groups, self.o_lora_rank, -1).transpose(1, 2).contiguous()
            )
            layer.weight_scale.data = (
                layer.weight_scale.data.transpose(0, 1)
                .reshape(n_local_groups, self.o_lora_rank, -1, 2)
                .transpose(1, 2)
                .contiguous()
            )
        elif layer.prefix.endswith("wo_b"):
            # DSA PCP gathers these tensors directly along the leading
            # dimension, which requires contiguous HCCL inputs.
            layer.weight.data = layer.weight.data.contiguous()
            layer.weight_scale.data = layer.weight_scale.data.contiguous()
