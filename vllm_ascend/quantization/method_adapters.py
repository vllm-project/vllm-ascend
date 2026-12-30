#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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

from collections.abc import Mapping
from functools import wraps
from types import MethodType

import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, FusedMoeWeightScaleSupported
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.linear import LinearMethodBase, RowParallelLinear, StackedColumnParallelLinear
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.parameter import BlockQuantScaleParameter, PerTensorScaleParameter
from vllm.model_executor.utils import copy_weight_, is_weights_pre_processed, set_weight_attrs

from vllm_ascend.distributed.parallel_state import get_mlp_tp_group, get_otp_group
from vllm_ascend.utils import mlp_tp_enable, oproj_tp_enable

from .methods import AscendAttentionScheme, AscendLinearScheme, AscendMoEScheme, is_mx_quant_type
from .methods.base import PreparedLinearInput

# vLLM's typed parameter classes take these through their constructor and expose
# them as read-only properties, so replaying them via set_weight_attrs raises.
_VLLM_PARAMETER_CTOR_ATTRS = frozenset({"weight_loader", "output_dim", "input_dim"})


def _forwardable_weight_attrs(extra_weight_attrs: dict) -> dict:
    return {key: value for key, value in extra_weight_attrs.items() if key not in _VLLM_PARAMETER_CTOR_ATTRS}


def _make_mx_scale_weight_loader(
    weight_loader,
    tp_rank: int,
    input_size_per_partition: int,
    group_size: int,
):
    """Load scales without losing the global MX group phase at TP boundaries."""

    def mx_scale_weight_loader(param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        # Some checkpoint loaders provide an already sharded tensor. Accept an
        # exact local shape before applying any global TP offset to avoid
        # slicing the same shard twice.
        if loaded_weight.shape == param.shape:
            copy_weight_(param.data, loaded_weight)
            return None

        input_dim = getattr(param, "input_dim", None)
        if input_dim is not None and input_size_per_partition % group_size != 0:
            global_start = tp_rank * input_size_per_partition
            # A TP boundary can split an MX group. Start from the scale of
            # that shared boundary group instead of evenly chunking scales.
            scale_start = global_start // group_size
            scale_count = param.shape[input_dim]
            loaded_weight = loaded_weight.narrow(input_dim, scale_start, scale_count)
            copy_weight_(param.data, loaded_weight)
            return None
        return weight_loader(param, loaded_weight)

    return mx_scale_weight_loader


class AscendLinearMethod(LinearMethodBase):
    """Linear method for Ascend quantization.

    This wrapper class delegates to the actual quantization scheme implementation.
    The scheme is determined by the Config class and passed directly to this wrapper.

    Args:
        scheme: The quantization scheme instance (e.g., AscendW8A8DynamicLinearMethod).
    """

    def __init__(self, scheme: AscendLinearScheme) -> None:
        self.quant_method = scheme

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        self.quant_method.validate_weight_shapes(
            layer, input_size, output_size, input_size_per_partition, output_partition_sizes
        )

        weight_dict = self.quant_method.get_weight(input_size_per_partition, output_size_per_partition, params_dtype)

        # Extract packing information (if present)
        packed_dim = weight_dict.pop("_packed_dim", None)
        packed_factor = weight_dict.pop("_packed_factor", None)

        for weight_name, weight_param in weight_dict.items():
            param = torch.nn.Parameter(weight_param, requires_grad=False)
            set_weight_attrs(param, {"input_dim": 1, "output_dim": 0})

            # Set packing attributes if the weight is packed
            if packed_dim is not None and packed_factor is not None:
                set_weight_attrs(param, {"packed_dim": packed_dim, "packed_factor": packed_factor})

            layer.register_parameter(weight_name, param)
            set_weight_attrs(param, extra_weight_attrs)

        # NOTE: In flatquant quantization implementation,
        # the shape of pertensor_param requires introducing layer_type
        layer_type = "row" if isinstance(layer, RowParallelLinear) else "others"

        pertensor_dict = self.quant_method.get_pertensor_param(params_dtype, layer_type=layer_type)
        for pertensor_name, pertensor_param in pertensor_dict.items():
            param = PerTensorScaleParameter(data=pertensor_param, weight_loader=weight_loader)
            # disable warning
            param.ignore_warning = True
            layer.register_parameter(pertensor_name, param)
            param.weight_loader = extra_weight_attrs.get("weight_loader")

        perchannel_dict = self.quant_method.get_perchannel_param(output_size_per_partition, params_dtype)
        for perchannel_name, perchannel_param in perchannel_dict.items():
            param = torch.nn.Parameter(perchannel_param, requires_grad=False)
            set_weight_attrs(param, {"output_dim": 0})
            layer.register_parameter(perchannel_name, param)
            set_weight_attrs(param, extra_weight_attrs)

        wrap_loader = getattr(type(self.quant_method), "wrap_deq_scale_loader", None)
        if wrap_loader and weight_loader:
            layer.deq_scale.weight_loader = wrap_loader(weight_loader)

        # NOTE: In w4a8 quantization implementation,
        # for down_proj and o_proj scale_bias shape is [output_size, 16],
        # others are [output_size, 1]
        layer_type = "row" if isinstance(layer, RowParallelLinear) else "others"

        pergroup_dict = self.quant_method.get_pergroup_param(
            input_size_per_partition, output_size_per_partition, params_dtype, layer_type=layer_type
        )
        scale_packed_dim = pergroup_dict.pop("_packed_dim", None)
        scale_packed_factor = pergroup_dict.pop("_packed_factor", None)
        # Schemes whose scales are sharded along the reduction dim can say so
        # directly instead of relying on the name/type heuristics below.
        scale_input_dim = pergroup_dict.pop("_input_dim", None)
        # Block-wise scales must not reuse packed_dim/packed_factor below: that
        # mechanism exists for bit packing, where a shard is always a whole
        # number of packs, so it converts shard bounds with a plain division.
        # Block sizes divide no such guarantee, and truncating there drops the
        # tile covering a shard's tail. vLLM rounds up for this parameter type.
        block_quant_scale = pergroup_dict.pop("_block_quant_scale", None)
        if block_quant_scale is not None:
            # Only the v2 loaders round a block-scale shard up to whole tiles;
            # the plain ones narrow the scale by the weight shard size and read
            # past the end of the scale for a shard smaller than one tile.
            weight_loader = getattr(layer, "weight_loader_v2", weight_loader)
            layer.weight_block_size = block_quant_scale
        for pergroup_name, pergroup_param in pergroup_dict.items():
            if block_quant_scale is not None:
                param = BlockQuantScaleParameter(
                    data=pergroup_param,
                    output_dim=0,
                    input_dim=1,
                    weight_loader=weight_loader,
                )
                param.tp_rank = layer.tp_rank
                param.tp_size = layer.tp_size
                layer.register_parameter(pergroup_name, param)
                set_weight_attrs(param, _forwardable_weight_attrs(extra_weight_attrs))
                continue
            param = torch.nn.Parameter(pergroup_param, requires_grad=False)
            set_weight_attrs(param, {"output_dim": 0})
            layer.register_parameter(pergroup_name, param)
            set_weight_attrs(param, extra_weight_attrs)
            if scale_packed_dim is not None and scale_packed_factor is not None:
                set_weight_attrs(param, {"packed_dim": scale_packed_dim, "packed_factor": scale_packed_factor})
            if scale_input_dim is not None:
                param.input_dim = scale_input_dim
            elif (
                "weight_scale_second" in pergroup_name
                or "weight_offset_second" in pergroup_name
                or is_mx_quant_type(self.quant_method)
            ):
                param.input_dim = 1
            if isinstance(layer, RowParallelLinear) and getattr(
                self.quant_method, "supports_unaligned_tp_groups", False
            ):
                assert hasattr(self.quant_method, "group_size")
                param.weight_loader = _make_mx_scale_weight_loader(
                    weight_loader,
                    layer.tp_rank,
                    input_size_per_partition,
                    self.quant_method.group_size,
                )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if hasattr(self.quant_method, "process_weights_after_loading"):
            self.quant_method.process_weights_after_loading(layer)

    def get_computed_params(self) -> set[str]:
        """Return parameter name patterns that are computed, not loaded.

        These parameters are computed during process_weights_after_loading
        rather than loaded from checkpoint:
        - weight_offset: Zero for symmetric quantization
        - quant_bias: Computed from weight statistics
        - deq_scale: Computed as input_scale * weight_scale
        - weight_scale: May be computed or have default values for some models
        """
        return {"weight_offset", "quant_bias", "deq_scale", "weight_scale"}

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(layer, RowParallelLinear):
            if layer.prefix.find("o_proj") != -1 and oproj_tp_enable():
                tp_rank = get_otp_group().rank_in_group
            elif layer.prefix.find("down_proj") != -1 and mlp_tp_enable():
                tp_rank = get_mlp_tp_group().rank_in_group
            else:
                tp_rank = get_tensor_model_parallel_rank()
        else:
            tp_rank = 0
        return self.quant_method.apply(layer, x, bias, tp_rank)


class AscendKVCacheMethod(BaseKVCacheMethod):
    """KVCache method for Ascend quantization.

    This wrapper class delegates to the actual attention quantization scheme.

    Args:
        scheme: The attention quantization scheme instance.
    """

    def __init__(self, scheme: AscendAttentionScheme) -> None:
        self.quant_method = scheme

    def create_weights(self, layer: torch.nn.Module) -> None:
        # Different from linear method, there are no weight processing/slicing
        # steps for attention in vllm. So the whole process of create weights
        # is hidden into the specific quant method.
        self.quant_method.create_weights(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.quant_method.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache,
        attn_metadata,
        attn_type,
        scale,
        output,
    ) -> torch.Tensor:
        return self.quant_method.apply(layer, query, key, value, kv_cache, attn_metadata, attn_type, scale, output)


class _AscendMoEMethodMixin:
    """Ascend's FusedMoE execution contract, shared by every Ascend MoE method.

    Ascend runs MoE through `moe_comm_method`, so vLLM's modular-kernel
    machinery must stay disabled, and the actual execution is delegated to the
    quantization scheme held in `self.quant_method`.
    """

    quant_method: AscendMoEScheme

    @property
    def is_monolithic(self) -> bool:
        return False

    def maybe_make_prepare_finalize(self, routing_tables=None):
        # Ascend uses its own MoE communication and forward_impl path.
        # Do not let upstream modular-kernel initialization replace it.
        return None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.quant_method.apply(
            layer=layer,
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )

    def get_eplb_weight_views(self, layer: torch.nn.Module) -> list[torch.Tensor]:
        return self.quant_method.get_eplb_weight_views(layer)

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        return None

    @property
    def supports_eplb(self):
        return getattr(self.quant_method, "supports_eplb", False)


class AscendFusedMoEMethod(_AscendMoEMethodMixin, FusedMoEMethodBase):
    """FusedMoE method for Ascend quantization.

    This wrapper class delegates to the actual MoE quantization scheme.

    Args:
        scheme: The MoE quantization scheme instance.
        moe_config: The FusedMoE configuration.
    """

    def __init__(self, scheme: AscendMoEScheme, moe_config: FusedMoEConfig) -> None:
        super().__init__(moe_config)
        self.quant_method = scheme

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        self.quant_method.validate_weight_shapes(layer, intermediate_size_per_partition)

        weight_param = self.quant_method.get_weight(
            num_experts, intermediate_size_per_partition, hidden_size, params_dtype
        )
        for param_key, param_value in weight_param.items():
            param = torch.nn.Parameter(param_value, requires_grad=False)
            layer.register_parameter(param_key, param)
            get_weight_attrs = getattr(self.quant_method, "get_weight_attrs", None)
            custom_attrs = get_weight_attrs(param_key) if callable(get_weight_attrs) else None
            weight_attrs = extra_weight_attrs
            if isinstance(custom_attrs, Mapping) and custom_attrs:
                weight_attrs = {**extra_weight_attrs, **custom_attrs}
            set_weight_attrs(param, weight_attrs)

        extra_weight_attrs.update({"quant_method": FusedMoeWeightScaleSupported.CHANNEL.value})
        per_group_param = ["weight_scale_second", "weight_offset_second", "scale_bias"] + (
            ["weight_scale", "weight_offset"]
            if hasattr(self.quant_method, "group_size") and self.quant_method.group_size > 0
            else []
        )
        dynamic_quant_param = self.quant_method.get_dynamic_quant_param(
            num_experts, intermediate_size_per_partition, hidden_size, params_dtype
        )
        for param_key, param_value in dynamic_quant_param.items():
            param = torch.nn.Parameter(param_value, requires_grad=False)
            layer.register_parameter(param_key, param)
            set_weight_attrs(param, extra_weight_attrs)
            if any(fields in param_key for fields in per_group_param):
                param.quant_method = FusedMoeWeightScaleSupported.GROUP.value

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if hasattr(self.quant_method, "process_weights_after_loading"):
            self.quant_method.process_weights_after_loading(layer)


class AscendEmbeddingMethod(AscendLinearMethod):
    """Embedding method for Ascend quantization.

    This is essentially the same as AscendLinearMethod, just with a different name
    for clarity when used with VocabParallelEmbedding layers.

    Args:
        scheme: The quantization scheme instance.
    """

    def __init__(self, scheme: AscendLinearScheme) -> None:
        self.quant_method = scheme


def _load_expert_projection(layer, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
    """Count successful writes to a materialized parameter, ignoring the meta dry run."""
    loaded = param.online_weight_loader(
        param, loaded_weight, weight_name=weight_name, shard_id=shard_id, expert_id=expert_id, return_success=True
    )
    if loaded and not param.is_meta:
        slot = layer._map_global_expert_id_to_local_expert_id(expert_id)
        vars(param).setdefault("online_projections", []).append((shard_id, slot, loaded_weight.shape))
    return loaded if return_success else None


vars(_load_expert_projection)["supports_moe_loading"] = True


def _load_expert_tensor(layer, param, loaded_weight, *args, **kwargs):
    # Custom loaders can accept expert shards without advertising supports_moe_loading.
    if args or kwargs:
        return _load_expert_projection(layer, param, loaded_weight, *args, **kwargs)
    result = param.online_weight_loader(param, loaded_weight)
    if result is not False and not param.is_meta:
        vars(param).setdefault("online_projections", []).append((None, None, loaded_weight.shape))
    return result


class _AscendOnlineMethodMixin:
    """Each Ascend scheme has a fixed activation format and accepts floating-point sources."""

    activation_quant_key: QuantKey | None
    quant_method: AscendLinearScheme | AscendMoEScheme

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        raise NotImplementedError

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # vLLM may call this again after the layerwise loader has finished.
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if is_weights_pre_processed():
            raise RuntimeError("Ascend online quantization requires original floating-point weights.")
        self._quantize_weights(layer)
        self.quant_method.process_weights_after_loading(layer)
        layer._already_called_process_weights_after_loading = True

    @classmethod
    def resolve_activation_quant_key(cls, activation_quant_key: QuantKey | None, explicit: bool) -> QuantKey | None:
        if explicit and activation_quant_key != cls.activation_quant_key:
            raise NotImplementedError(f"{cls.__name__} does not support activation={activation_quant_key}.")
        return cls.activation_quant_key

    def set_requantization_source(self, source_method: QuantizeMethodBase) -> None:
        raise NotImplementedError("Quantized inputs are not supported. Use a BF16 checkpoint.")


class AscendOnlineLinearMethod(_AscendOnlineMethodMixin, OnlineLinearBase):
    """Stage linear weights with vLLM and use the Ascend scheme at inference."""

    scheme_cls: type[AscendLinearScheme]
    quant_method: AscendLinearScheme

    def __init__(self) -> None:
        super().__init__()
        # Ascend's linear wrappers all expose their scheme as `quant_method`;
        # vllm_ascend duck-types it as `layer.quant_method.quant_method`.
        self.quant_method = self.scheme_cls()

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        if params_dtype != torch.bfloat16:
            raise ValueError("Online Ascend Linear requires BF16 weights.")
        # A missing weight still materializes as a correctly shaped zero tensor.
        # Preserve the loader signature for vLLM's layerwise argument binding.
        loader = extra_weight_attrs.get("weight_loader") or default_weight_loader

        @wraps(loader)
        def load_weight(param, *args, **kwargs):
            result = loader(param, *args, **kwargs)
            if not param.is_meta and result is not False:
                param.online_weight_loaded = True
            return result

        extra_weight_attrs["weight_loader"] = load_weight
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        layer.weight.online_weight_loaded = False
        # Ascend constructs its own parallel layers. V2 slices the meta parameter
        # before vLLM's post-load reconciliation, so use the layer's TP group now.
        if hasattr(layer, "update_param_tp_status") and getattr(layer, "tp_size", None) is not None:
            layer.update_param_tp_status()

    @staticmethod
    def get_linear_load_error(layer: torch.nn.Module) -> str | None:
        if not getattr(layer.weight, "online_weight_loaded", True):
            return "missing linear weight"
        if isinstance(layer, StackedColumnParallelLinear):
            # Repeated copies can meet the element count while leaving a shard empty.
            # vLLM accounts for pre-packed weights, padding and zero-width shards.
            missing = layer.pop_missing_shards()
            if missing:
                return f"missing linear shards: {missing}"
        return None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.quant_method.apply(layer, x, bias)


class AscendOnlineFusedMoEMethod(_AscendOnlineMethodMixin, _AscendMoEMethodMixin, OnlineMoEMethodBase):
    """Stage gated experts with vLLM and reuse Ascend MoE execution."""

    scheme_cls: type[AscendMoEScheme]
    quant_method: AscendMoEScheme

    @staticmethod
    def get_expert_load_error(layer: torch.nn.Module) -> str | None:
        """Check actual local writes before the TP ranks start reducing scales."""
        local = range(layer.num_experts)
        cfg = layer.moe_config
        # The loader narrows the destination for padding. A successful copy can
        # still leave part of the logical projection unwritten. Shapes here are
        # checkpoint sizes, before TP slicing (including an optional expert axis).
        intermediate = (
            cfg.intermediate_size
            if cfg.tp_shard_with_padding
            else cfg.intermediate_size_per_partition_unpadded * cfg.tp_size
        )
        for param, keys in ((layer.w13_weight, ("w1", "w3")), (layer.w2_weight, ("w2",))):
            missing = {key: set(local) for key in keys}
            for shard, slot, shape in vars(param).pop("online_projections", ()):
                if shard is None and shape != param.shape:
                    return "incomplete expert tensor"
                if shard is not None:
                    if shard not in keys or len(shape) not in (2, 3):
                        return f"invalid {shard} projection shape {tuple(shape)}"
                    rows, cols = shape[-2:]
                    hidden, width = (rows, cols) if shard == "w2" else (cols, rows)
                    if hidden < cfg.hidden_dim_unpadded or width < intermediate:
                        return f"incomplete {shard} projection {tuple(shape)}"
                if len(shape) == 3 and shape[0] != len(local):
                    return f"incomplete expert stack for {shard}"
                for key in keys if shard is None else (shard,):
                    for idx in local if len(shape) == 3 else (slot,):
                        if idx not in missing[key]:
                            return f"duplicate or invalid {key} for local expert {idx}"
                        missing[key].remove(idx)
            for key, slots_left in missing.items():
                if slots_left:
                    return f"missing {key} for local expert {min(slots_left)}"
        return None

    def __init__(self, moe: FusedMoEConfig) -> None:
        if moe.has_bias or moe.w13_num_shards != 2:
            raise NotImplementedError("Online Ascend MoE requires gated experts without bias.")
        super().__init__(moe)
        self.quant_method = self.scheme_cls()

    def create_weights(
        self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
    ):
        if params_dtype != torch.bfloat16 or min(num_experts, hidden_size, intermediate_size_per_partition) <= 0:
            raise ValueError("Online Ascend MoE requires non-empty BF16 weights.")
        self.quant_method.validate_weight_shapes(layer, intermediate_size_per_partition)
        # Keep the delegate on the parameter. A closure over the bound loader would
        # keep the layer alive in vLLM's saved reload metadata.
        loader = extra_weight_attrs.get("weight_loader", default_weight_loader)
        extra_weight_attrs["online_weight_loader"] = loader
        if getattr(loader, "supports_moe_loading", False):
            extra_weight_attrs["weight_loader"] = MethodType(_load_expert_projection, layer)
        else:
            extra_weight_attrs["weight_loader"] = MethodType(_load_expert_tensor, layer)
        super().create_weights(
            layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
        )
