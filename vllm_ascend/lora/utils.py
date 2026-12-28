from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import vllm.config
import vllm.lora.utils
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.logger import logger
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    ColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    MergedQKVParallelLinearWithLoRA,
    ReplicatedLinearWithLoRA,
    RowParallelLinearWithLoRA,
)
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.lora.layers.column_parallel_linear import MergedColumnParallelLinearVariableSliceWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _not_fully_sharded_can_replace
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.platforms import current_platform

from vllm_ascend.lora.deepseek_v41 import configure_deepseek_v41_lora_model
from vllm_ascend.lora.dsa import (
    rebind_dsa_projection_module,
    tag_dsa_lora_constraints,
)
from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    get_moe_lora_unsupported_reason,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import oproj_tp_enable

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.lora.model_manager import LoRAModelManager


def _safe_oproj_tp_enable() -> bool:
    try:
        return bool(oproj_tp_enable())
    except RuntimeError:
        return False


def _oot_types(base_cls: type[nn.Module]) -> tuple[type[nn.Module], ...]:
    oot = maybe_get_oot_by_class(base_cls)
    return (base_cls,) if oot is base_cls else (base_cls, oot)


def _get_unsupported_lora_module_reason(source_layer: nn.Module, lora_config: LoRAConfig | None) -> str | None:
    """Return an explicit error reason when a projection or MoE layer must stay unwrapped."""
    explicit_reason = getattr(source_layer, "_ascend_lora_unsupported_reason", None)
    if explicit_reason:
        return str(explicit_reason)

    n_local_groups = getattr(source_layer, "_ascend_dsa_n_local_groups", None)
    if n_local_groups is not None:
        if lora_config is not None and getattr(lora_config, "fully_sharded_loras", False):
            return "LoRA on wo_a does not support --fully-sharded-loras. Disable it or drop wo_a from the adapter."
        otp_enabled = _safe_oproj_tp_enable()
        if otp_enabled or n_local_groups != 1:
            return (
                f"LoRA on wo_a requires a single local o_proj group per rank (got n_local_groups={n_local_groups}, "
                f"fine-grained o_proj TP={otp_enabled}). Use TP equal to o_groups, or drop wo_a."
            )
    wo_b_groups = getattr(source_layer, "_ascend_dsa_wo_b_n_local_groups", None)
    if getattr(source_layer, "_ascend_dsa_wo_b", False) or wo_b_groups is not None:
        otp_enabled = _safe_oproj_tp_enable()
        if wo_b_groups is not None and (otp_enabled or wo_b_groups != 1):
            return (
                f"LoRA on wo_b requires a single local o_proj group per rank (got n_local_groups={wo_b_groups}, "
                f"fine-grained o_proj TP={otp_enabled}). Use TP equal to o_groups, or drop wo_b."
            )
        if otp_enabled:
            return "LoRA on wo_b does not support fine-grained o_proj TP. Disable fine-grained o_proj TP or drop wo_b."
    if isinstance(source_layer, _oot_types(MoERunner)):
        return get_moe_lora_unsupported_reason(
            getattr(source_layer, "moe_config", None),
            lora_config,
            quant_type=getattr(source_layer, "quant_type", QuantType.NONE),
        )
    return None


def prepare_model_for_lora(model: nn.Module) -> None:
    """Attach Ascend model-specific LoRA metadata and topology tags before wrapping."""
    configure_deepseek_v41_lora_model(model)
    tag_dsa_lora_constraints(model)


def finalize_mla_lora(
    model: nn.Module,
    *,
    pp_group: "GroupCoordinator | None",
    lora_manager: Any = None,
) -> None:
    """Bind MLA/DSA projections, record KV-B exclusions, and install LoRA load guards in one pass."""
    from vllm_ascend.attention.projection_binding import rebind_mla_projections
    from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention

    manager = cast("LoRAModelManager", getattr(lora_manager, "_adapter_manager", None) or model.lora_manager)
    wrapped_modules = getattr(manager, "modules", None) or {}
    lora_config = getattr(manager, "lora_config", None)
    # Adapter switches update the existing wrappers' weight slots in place.
    wrappers: dict[int, BaseLayerWithLoRA] = {
        id(layer.base_layer): layer for layer in wrapped_modules.values() if hasattr(layer, "base_layer")
    }
    # Include absorbed KV-B layers excluded by the deployment target filter.
    # Wrapped projections carry the marker on their original base layer.
    absorbed_kv_b: set[str] = set()
    skipped_unsupported: dict[str, str] = {}
    logged_reasons: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, AscendMultiHeadLatentAttention):
            rebind_mla_projections(module.mla_attn.impl, wrappers)
        if wrappers:
            rebind_dsa_projection_module(module, wrappers)
        if name and name not in wrapped_modules:
            reason = _get_unsupported_lora_module_reason(module, lora_config)
            if reason is not None:
                if reason not in logged_reasons:
                    logged_reasons.add(reason)
                    logger.warning_once(
                        "Ascend LoRA skipping wrapping unsupported module '%s' and equivalent layers: %s",
                        name,
                        reason,
                    )
                for candidate in _expand_skipped_module_names(model, manager, name):
                    skipped_unsupported.setdefault(candidate, reason)
        if getattr(module, "_ascend_mla_absorbed_kv_b", False) is not True:
            continue
        canonical_name = name.removesuffix(".base_layer")
        absorbed_kv_b.add(canonical_name)
        # Match the pooling fallback in LoRAModelManager._get_lora_layer_weights.
        if manager.is_pooling_model:
            absorbed_kv_b.add(canonical_name.removeprefix("model."))
        absorbed_kv_b.update(manager._get_text_lora_names(canonical_name))

    allowed_keys: set[str] | None = None
    if getattr(model, "_ascend_strict_lora_load_guard", False):
        allowed_keys = set()
        packed = getattr(manager, "packed_modules", None) or {}
        mixed_moe_fmt = bool(getattr(lora_config, "enable_mixed_moe_lora_format", False))
        for mod_name, mod_obj in wrapped_modules.items():
            allowed_keys.update(_expand_skipped_module_names(model, manager, mod_name))
            if isinstance(mod_obj, FusedMoE3DWithLoRA) or (mixed_moe_fmt and isinstance(mod_obj, FusedMoEWithLoRA)):
                allowed_keys.update(_expand_skipped_module_names(model, manager, f"{mod_name}.base_layer"))
            for child_name in packed.get(mod_name, ()):
                allowed_keys.update(_expand_skipped_module_names(model, manager, child_name))

    if pp_group is not None:
        # Even stages without local KV-B layers must reject the same payload
        # before any stage replaces an existing adapter in place.
        per_stage: list[set[str]] = [set() for _ in range(pp_group.world_size)]
        torch.distributed.all_gather_object(per_stage, absorbed_kv_b, group=pp_group.cpu_group)
        absorbed_kv_b.update(*per_stage)
        if allowed_keys is not None:
            per_stage_allowed: list[set[str]] = [set() for _ in range(pp_group.world_size)]
            torch.distributed.all_gather_object(per_stage_allowed, allowed_keys, group=pp_group.cpu_group)
            allowed_keys.update(*per_stage_allowed)
            supported = getattr(manager, "supported_lora_modules", None)
            if isinstance(supported, (list, set)):
                per_stage_sup: list[list[str]] = [[] for _ in range(pp_group.world_size)]
                torch.distributed.all_gather_object(per_stage_sup, list(supported), group=pp_group.cpu_group)
                merged_sup = list(dict.fromkeys(m for stage in per_stage_sup for m in stage))
                if isinstance(supported, list):
                    manager.supported_lora_modules = merged_sup
                else:
                    supported.update(merged_sup)
    manager.unsupported_lora_modules.update(absorbed_kv_b)
    if lora_manager is not None:
        orig_load = getattr(lora_manager, "_load_adapter", None)
        if callable(orig_load) and not isinstance(orig_load, _AscendLoRALoadGuard):
            if skipped_unsupported or allowed_keys is not None:
                lora_manager._load_adapter = _AscendLoRALoadGuard(
                    orig_load,
                    skipped_unsupported,
                    allowed_lora_keys=frozenset(allowed_keys) if allowed_keys is not None else None,
                )


class AscendLoRAValidation(BaseLayerWithLoRA):
    """Validate selected targets before dispatch; never replace a layer itself."""

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        path = getattr(source_layer, "_fused_preprocess_lora_unsupported", None)
        if isinstance(path, str):
            projection = getattr(source_layer, "prefix", type(source_layer).__name__)
            children = f" (packed targets: {', '.join(packed_modules_list)})" if packed_modules_list else ""
            raise ValueError(
                f"LoRA on {projection}{children} is not supported with {path}: "
                "fused preprocessing reads the base projection weights directly. "
                "Exclude this projection from LoRA target_modules or use native preprocessing."
            )
        return False


def _apply_packed_lora(layer, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    original_shape = output.shape if output.ndim == 3 else None
    if original_shape is not None and x.ndim == 3:
        x, output = x.flatten(0, 1), output.flatten(0, 1)
    lora_output = layer.punica_wrapper.add_lora_linear(
        output,
        x,
        layer.lora_a_stacked,
        layer.lora_b_stacked,
        1.0,
        layer.output_slices,
        packed_lora_a=getattr(layer, "lora_a_packed", None),
        packed_lora_b=layer.lora_b_packed,
    )
    if not current_platform.can_update_inplace():
        output = lora_output
    return output.reshape(original_shape) if original_shape is not None else output


class _PackedLoRAAWeightsMixin(MergedColumnParallelLinearWithLoRA):
    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        rank = self.lora_a_stacked[0].size(2)
        self.lora_a_packed = torch.zeros(
            max_loras,
            1,
            self.n_slices * rank,
            self.input_size,
            dtype=lora_config.lora_dtype,
            device=self.device,
        )
        self.lora_b_packed = torch.zeros(
            max_loras,
            1,
            self.n_slices * rank,
            sum(self.output_slices),
            dtype=lora_config.lora_dtype,
            device=self.device,
        )

    def reset_lora(self, index: int) -> None:
        super().reset_lora(index)
        self.lora_a_packed[index].zero_()
        self.lora_b_packed[index].zero_()

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ) -> None:
        super().set_lora(index, lora_a, lora_b)
        rank = self.lora_a_stacked[0].size(2)
        for slice_index, slice_weight in enumerate(self.lora_a_stacked):
            packed_slice = self.lora_a_packed[index, 0].narrow(0, slice_index * rank, rank)
            packed_slice.copy_(slice_weight[index, 0], non_blocking=True)
        packed_b = self.lora_b_packed[index, 0].zero_()
        offset = 0
        for slice_index, slice_weight in enumerate(self.lora_b_stacked):
            out_size = self.output_slices[slice_index]
            block = packed_b.narrow(0, slice_index * rank, rank).narrow(1, offset, out_size)
            block.copy_(
                slice_weight[index, 0, :out_size].transpose(0, 1),
                non_blocking=True,
            )
            offset += out_size

    def _apply_lora_to_output(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return _apply_packed_lora(self, x, output)


class AscendMergedColumnParallelLinearWithLoRA(_PackedLoRAAWeightsMixin):
    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        return (
            lora_config.max_loras == 1
            and type(source_layer) is maybe_get_oot_by_class(MergedColumnParallelLinear)
            and len(packed_modules_list) == 2
        )


class AscendMergedQKVParallelLinearWithLoRA(_PackedLoRAAWeightsMixin, MergedQKVParallelLinearWithLoRA):
    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        from vllm_ascend.ops.linear import AscendQKVParallelLinear

        return (
            lora_config.max_loras == 1
            and type(source_layer) is AscendQKVParallelLinear
            and len(packed_modules_list) == 3
        )


class _TransposedLoRABMixin(BaseLinearLayerWithLoRA):
    """Keep a contiguous [rank, output] B copy for the Triton expand kernel."""

    def create_lora_weights(
        self,
        max_loras: int,
        lora_config: LoRAConfig,
        model_config: PretrainedConfig | None = None,
    ) -> None:
        super().create_lora_weights(max_loras, lora_config, model_config)
        rank = self.lora_a_stacked[0].size(2)
        self.lora_b_packed = torch.zeros(
            max_loras,
            1,
            rank,
            self.output_slices[0],
            dtype=lora_config.lora_dtype,
            device=self.device,
        )

    def reset_lora(self, index: int) -> None:
        super().reset_lora(index)
        self.lora_b_packed[index].zero_()

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor],
        lora_b: torch.Tensor | list[torch.Tensor],
    ) -> None:
        super().set_lora(index, lora_a, lora_b)
        self.lora_b_packed[index, 0].copy_(
            self.lora_b_stacked[0][index, 0].transpose(0, 1),
            non_blocking=True,
        )

    def _apply_lora_to_output(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        return _apply_packed_lora(self, x, output)


class _SingleLinearLoRAWrapper(_TransposedLoRABMixin):
    base_layer_cls: type[nn.Module]

    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        return lora_config.max_loras == 1 and type(source_layer) is maybe_get_oot_by_class(cls.base_layer_cls)


class AscendRowParallelLinearWithLoRA(_SingleLinearLoRAWrapper, RowParallelLinearWithLoRA):
    base_layer_cls = RowParallelLinear

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None,
    ) -> bool:
        custom_op = getattr(source_layer, "custom_op", None)
        if custom_op is not None:
            from vllm_ascend.ops.linear_op import OProjRowParallelOp

            if isinstance(custom_op, OProjRowParallelOp):
                # The manager has already applied the LoRA target filter.
                # TODO: Allow this once LoRA supports O-TP communication,
                # weight sharding, and token-to-adapter mapping.
                raise ValueError(
                    "LoRA on o_proj does not support fine-grained output-projection "
                    "tensor parallelism (oproj_tensor_parallel_size > 1). "
                    "Exclude o_proj from LoRA target_modules or disable fine-grained O-TP."
                )
        return super().can_replace_layer(
            source_layer=source_layer,
            lora_config=lora_config,
            packed_modules_list=packed_modules_list,
            model_config=model_config,
        )


class AscendColumnParallelLinearWithLoRA(_SingleLinearLoRAWrapper, ColumnParallelLinearWithLoRA):
    base_layer_cls = ColumnParallelLinear


class AscendVariableSliceWithLoRA(MergedColumnParallelLinearVariableSliceWithLoRA):
    """Select upstream variable-slice LoRA for KDA's ordinary TP projections."""

    @classmethod
    @_not_fully_sharded_can_replace
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        # KDA's loader-only subclass derives from the core linear class, so
        # upstream's OOT class check misses it. Its inherited forward can reuse
        # the upstream TP wrapper; custom context-parallel forwards cannot.
        return (
            isinstance(source_layer, MergedColumnParallelLinear)
            and getattr(source_layer, "replicated_shard_ids", None) is not None
            and len(packed_modules_list) > 2
            and len(packed_modules_list) == len(source_layer.output_sizes)
            and type(source_layer).forward is MergedColumnParallelLinear.forward
        )


class AscendUnshardedMergedSubclassWithLoRA(MergedColumnParallelLinearWithLoRA):
    """Select upstream LoRA for the unsharded fused MLA A projection."""

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        if MergedColumnParallelLinearWithLoRA.can_replace_layer(
            source_layer=source_layer,
            lora_config=lora_config,
            packed_modules_list=packed_modules_list,
            model_config=model_config,
        ):
            return False
        # MLA fused-A subclasses inherit the core class rather than its OOT
        # replacement. Only unsharded layers can reuse the upstream execution,
        # including when fully-sharded LoRA is enabled: their TP size is one.
        # Other merged subclasses may need specialized handling for tuple outputs.

        # TODO: Once our vLLM version includes the fix for https://github.com/vllm-project/vllm/issues/76798,
        # retest --lora-target-modules with #24520 and an adapter containing both weights.
        # Targeting either child should update only its slice. Targeting fused_qkv_a_proj should update both.
        return (
            isinstance(source_layer, MergedColumnParallelLinear)
            and type(source_layer).__name__ == "DeepSeekV2FusedQkvAProjLinear"
            and packed_modules_list == ["q_a_proj", "kv_a_proj_with_mqa"]
            and source_layer.tp_size == 1
        )


class AscendReplicatedLinearWithLoRA(_SingleLinearLoRAWrapper, ReplicatedLinearWithLoRA):
    """Replicated (non-TP) linear with the Ascend packed-B expand kernel."""

    base_layer_cls = ReplicatedLinear


class AscendUnshardedVariableSliceWithLoRA(MergedColumnParallelLinearVariableSliceWithLoRA):
    """Allow unsharded (tp_size == 1) 3+-slice merged linears under fully_sharded_loras."""

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        return (
            lora_config.fully_sharded_loras
            and isinstance(source_layer, maybe_get_oot_by_class(MergedColumnParallelLinear))
            and getattr(source_layer, "tp_size", None) == 1
            and len(packed_modules_list) >= 3
        )


class AscendGateLinearWithLoRA(ReplicatedLinearWithLoRA):
    """Wrap AscendGateLinear (a GateLinear subclass) via ReplicatedLinearWithLoRA."""

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        if not isinstance(source_layer, GateLinear):
            return False
        # C++ bgmv_expand/sgmv_expand kernels (used on A2 when max_lora_rank < 128)
        # only support half/bf16 outputs; skip FP32-output routers there so other
        # MoE models on A2 do not hit TORCH_CHECK when max_loras > 1.
        out_dtype = getattr(source_layer, "out_dtype", None)
        if out_dtype not in (torch.float16, torch.bfloat16):
            from vllm_ascend.device.device_config import get_ascend_device_type
            from vllm_ascend.device.hardware import AscendDeviceType

            if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
                return False
        vllm_config = vllm.config.get_current_vllm_config_or_none()
        if vllm_config is not None:
            parallel = vllm_config.parallel_config
            if parallel.tensor_parallel_size > 1 and parallel.use_sequence_parallel_moe:
                # SP MoE routers receive TP-local token shards and require TP-shard-aware Punica mapping.
                return bool(getattr(source_layer, "_ascend_sp_lora_mapped", False))
        return True


def _expand_skipped_module_names(model: nn.Module, adapter_manager, name: str) -> set[str]:
    """Collect module key variants (direct, stripped model., and text-backbone mm aliases)."""
    names = {name}
    if callable(get_text := getattr(adapter_manager, "_get_text_lora_names", None)):
        names.update(get_text(name))
    if callable(get_mm := getattr(model, "get_mm_mapping", None)):
        for mm_prefix in getattr(get_mm(), "language_model", ()) or ():
            if mm_prefix and name.startswith(prefix := f"{mm_prefix.rstrip('.')}."):
                names.add(name.removeprefix(prefix))
    return names | {key.removeprefix("model.") for key in names}


@dataclass(eq=False, repr=False)
class _AscendLoRALoadGuard:
    """Wrap WorkerLoRAManager._load_adapter to reject adapters targeting skipped/unbacked layers."""

    orig_load_adapter: Callable
    skipped_unsupported: dict[str, str]
    allowed_lora_keys: frozenset[str] | None = None

    def __post_init__(self) -> None:
        self._unsupported_prefixes = tuple((f"{p}.", r) for p, r in self.skipped_unsupported.items())

    def __call__(self, lora_request):
        lora_model = self.orig_load_adapter(lora_request)
        loras = getattr(lora_model, "loras", None)
        if not isinstance(loras, dict) or not loras:
            return lora_model
        for key in loras:
            reason = self.skipped_unsupported.get(key) or next(
                (r for p_dot, r in self._unsupported_prefixes if key.startswith(p_dot)), None
            )
            if reason is not None:
                raise NotImplementedError(f"{reason} Unsupported adapter key: {key}.")
            if self.allowed_lora_keys is not None:
                if key not in self.allowed_lora_keys:
                    raise NotImplementedError(
                        f"LoRA adapter key '{key}' does not match any supported wrapped module on this model."
                    )
                if key.endswith(".experts.base_layer") and key.removesuffix(".base_layer") not in loras:
                    raise ValueError(
                        f"Incomplete 3D MoE LoRA adapter: '{key}' is missing its paired "
                        f"'{key.removesuffix('.base_layer')}' weight."
                    )
        return lora_model


def _guard_upstream_lora_class(cls: object) -> object:
    """Wrap upstream linear LoRA classes so unsupported projections stay unwrapped."""
    if (
        not isinstance(cls, type)
        or not issubclass(cls, BaseLinearLayerWithLoRA)
        or not cls.__module__.startswith("vllm.")
        or getattr(cls, "_ascend_unsupported_lora_guarded", False)
    ):
        return cls

    @classmethod  # type: ignore[misc]
    def can_replace_layer(
        sub_cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
        **kwargs,
    ) -> bool:
        if _get_unsupported_lora_module_reason(source_layer, lora_config) is not None:
            return False
        parent: Any = super(guarded_cls, sub_cls)  # type: ignore[arg-type]
        return bool(
            parent.can_replace_layer(
                source_layer=source_layer,
                lora_config=lora_config,
                packed_modules_list=packed_modules_list,
                model_config=model_config,
                **kwargs,
            )
        )

    guarded_cls = type(
        f"_AscendGuarded{cls.__name__}",
        (cls,),
        {"__module__": __name__, "_ascend_unsupported_lora_guarded": True, "can_replace_layer": can_replace_layer},
    )
    return guarded_cls


def refresh_all_lora_classes():
    ascend_classes = (
        AscendLoRAValidation,
        AscendVariableSliceWithLoRA,
        AscendUnshardedVariableSliceWithLoRA,
        AscendUnshardedMergedSubclassWithLoRA,
        AscendRowParallelLinearWithLoRA,
        AscendColumnParallelLinearWithLoRA,
        AscendMergedColumnParallelLinearWithLoRA,
        AscendMergedQKVParallelLinearWithLoRA,
        AscendReplicatedLinearWithLoRA,
        AscendGateLinearWithLoRA,
        AscendFusedMoEWithLoRA,
        AscendFusedMoE3DWithLoRA,
    )
    # Exclude GPU FusedMoE wrappers and guard upstream linear fallbacks.
    seen: set[object] = {*ascend_classes, FusedMoEWithLoRA, FusedMoE3DWithLoRA}
    existing = []
    for cls in vllm.lora.utils._all_lora_classes:
        mapped = _guard_upstream_lora_class(cls) if cls not in seen else cls
        if mapped not in seen:
            seen.add(mapped)
            existing.append(mapped)
    vllm.lora.utils._all_lora_classes = (*ascend_classes, *existing)


def register_lora_wrappers(*wrappers: type[BaseLayerWithLoRA]) -> None:
    """Keep validation first and deduplicate vLLM's ordered wrapper dispatch."""
    existing = vllm.lora.utils._all_lora_classes
    # from_layer stops at the first match, including model-specific selectors.
    vllm.lora.utils._all_lora_classes = tuple(dict.fromkeys((AscendLoRAValidation, *wrappers, *existing)))
