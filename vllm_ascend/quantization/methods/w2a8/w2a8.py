# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed W2/MXFP4 experts loaded through ModelSlim and the standard MoE loader."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import regex as re
import torch

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input

from ..base import AscendMoEScheme, QuantType, require_mx_weight_format
from ..registry import register_scheme

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

# Hardware requirements, checkpoint specifications and validation

NORM_SCALE_TRUNCATED_BITS = (1 << 13) - 1
MAX_EXPERTS = 256
N_TILE = 32
K_TILE = 16


def _require_w2a8_hardware() -> None:
    require_mx_weight_format(WeightFormat.MXFP4)
    if not get_current_hardware_profile().supports(HardwareCapability.MOE_DISPATCH_SHARED_EXPERT_ARGS):
        raise NotImplementedError("W2A8 mixed-precision MoE requires Ascend 950 (A5) hardware support.")


@dataclass(frozen=True)
class W2A8ProjectionSpec:
    rows: int
    columns: int


@dataclass(frozen=True)
class W2A8LayerSpec:
    layer_index: int
    expert_ids: tuple[int, ...]
    specs: Mapping[str, W2A8ProjectionSpec]
    quant_types: Mapping[str, Mapping[int, str]]


def build_w2a8_layer_spec(quant_description: Mapping[str, Any], layer_index: int, hf_config: Any) -> W2A8LayerSpec:
    """Resolve the three expert projections without duplicating the metadata."""
    count = hf_config.n_routed_experts
    if type(count) is not int or not 1 <= count <= MAX_EXPERTS:
        raise ValueError(f"W2A8 requires between 1 and {MAX_EXPERTS} routed experts.")
    if type(layer_index) is not int or not 0 <= layer_index < hf_config.num_hidden_layers:
        raise ValueError(f"Invalid W2A8 layer index: {layer_index}.")
    hidden, intermediate = hf_config.hidden_size, hf_config.moe_intermediate_size
    specs = {
        "gate_up": W2A8ProjectionSpec(2 * intermediate, hidden),
        "down": W2A8ProjectionSpec(hidden, intermediate),
    }
    types: dict[str, dict[int, str]] = {"gate_up": {}, "down": {}}
    for expert in range(count):
        projections = {}
        for projection in ("w1", "w3", "w2"):
            prefix = f"layers.{layer_index}.ffn.experts.{expert}.{projection}."
            fields = {
                field: quant_description.get(prefix + field)
                for field in ("packed_indices", "codebooks", "out_dim_scale", "weight", "scale", "perm")
            }
            present = {field: value for field, value in fields.items() if value is not None}
            if present == dict.fromkeys(("packed_indices", "codebooks", "out_dim_scale"), "W2A8"):
                projections[projection] = "w2"
            elif present == dict.fromkeys(("weight", "scale"), "W4A8_MXFP"):
                projections[projection] = "mxfp4"
            else:
                raise ValueError(f"Incomplete or mixed W2A8 metadata for {prefix}: {present}.")
        if projections["w1"] != projections["w3"]:
            raise ValueError(f"W2A8 expert {layer_index}.{expert} has different gate/up precisions.")
        types["gate_up"][expert] = projections["w1"]
        types["down"][expert] = projections["w2"]
    result = W2A8LayerSpec(layer_index, tuple(range(count)), specs, types)
    validate_full_ffn_spec(result)
    return result


def projection_fields(spec: W2A8ProjectionSpec, quant_type: str) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    """Checkpoint dtypes and shapes, using the standard mapped scale suffix."""
    n, k = spec.rows, spec.columns
    if quant_type == "w2":
        return {
            "packed_indices": (torch.uint8, (n // 32, k // 16, 16, 8)),
            "codebooks": (torch.float8_e4m3fn, (n // 32, k // 32, 16, 2)),
            "out_dim_scale": (torch.uint64, (n,)),
        }
    if quant_type == "mxfp4":
        return {
            "weight": (torch.uint8, (n, k // 2)),
            "weight_scale": (torch.float8_e8m0fnu, (n, k // 32)),
        }
    raise ValueError(f"Unknown W2A8 expert precision: {quant_type}.")


def convert_expert_tensor(field: str, value: torch.Tensor, spec: W2A8ProjectionSpec, quant_type: str) -> torch.Tensor:
    """Validate checkpoint payloads at load time and preserve their exact bits."""
    dtype, shape = projection_fields(spec, quant_type)[field]
    if value.dtype != dtype or tuple(value.shape) != shape:
        raise ValueError(f"Incorrect W2A8 {field} dtype/shape: expected {dtype} {shape}.")
    value = value.contiguous()
    if field == "codebooks":
        raw = value.view(torch.uint8)
        if bool(((raw & 127) == 127).any()):
            raise ValueError("W2A8 codebooks contain NaN.")
        return raw.reshape(spec.rows // 32, spec.columns // 32, 32)
    if field == "out_dim_scale":
        result = value.view(torch.int64)
        scale = result.to(torch.int32).contiguous().view(torch.float32)
        if not bool(((result >= 0) & (result <= 0xFFFFFFFF)).all() & (torch.isfinite(scale) & (scale > 0)).all()):
            raise ValueError("Invalid W2A8 out_dim_scale bit pattern.")
        if bool((result & NORM_SCALE_TRUNCATED_BITS).any()):
            raise ValueError("W2A8 out_dim_scale requires the low 13 FP32 bits to be zero. Re-export the scale.")
        return result
    if field == "weight_scale":
        raw = value.view(torch.uint8)
        if bool((raw == 255).any()):
            raise ValueError("W2A8 MXFP4 scale contains NaN.")
        return raw
    return value


def validate_full_ffn_geometry(gate_spec: W2A8ProjectionSpec, down_spec: W2A8ProjectionSpec) -> None:
    """Reject unsupported shapes before allocating native weight storage."""
    if (
        gate_spec.columns % 64
        or gate_spec.rows % 128
        or down_spec.rows % N_TILE
        or gate_spec.columns <= 0
        or gate_spec.rows <= 0
        or down_spec.rows <= 0
        or down_spec.columns != gate_spec.rows // 2
    ):
        raise ValueError("Complete FFN requires K64, Gate N128, Down N32 and Down K == Gate N/2.")


def validate_full_ffn_spec(layer_spec: W2A8LayerSpec) -> None:
    validate_full_ffn_geometry(layer_spec.specs["gate_up"], layer_spec.specs["down"])
    experts = tuple(layer_spec.expert_ids)
    if experts != tuple(sorted(set(experts))):
        raise ValueError("Complete FFN resident expert ids must be unique and sorted.")
    for expert in experts:
        pair = tuple(layer_spec.quant_types[kind][expert] for kind in ("gate_up", "down"))
        if pair not in (("w2", "w2"), ("w2", "mxfp4"), ("mxfp4", "mxfp4")):
            raise ValueError(f"Complete FFN does not support expert {expert} precision pair {pair}.")


# Resident weight layout and packing

BITMAP_WORD_BITS = 32
# TODO(w2a8): FlashInfer grouped FFN currently exposes only unclipped (0) and
# limit-10 SwiGLU variants. Remove this fixed limit when the operator supports
# arbitrary swiglu_limit values.
SWIGLU_CLIP_LIMIT = 10.0
SWIGLU_VARIANT_TO_ACTIVATION_TYPE = {
    0: "swiglu",
    1: "swiglu_clamped",
}


def swiglu_variant_for_limit(limit):
    """Map the model's clipping semantics to the supported operator variants."""
    limit = 0.0 if limit is None else limit
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit):
        raise ValueError("Complete FFN SwiGLU limit must be a finite non-negative number.")
    if limit == 0:
        return 0
    if limit == SWIGLU_CLIP_LIMIT:
        return 1
    raise ValueError("Grouped FFN supports SwiGLU limit 0 or 10; other limits require an operator extension.")


def activation_type_for_limit(limit):
    """Map the model's clipping semantics to flashinfer activation_type."""
    return SWIGLU_VARIANT_TO_ACTIVATION_TYPE[swiglu_variant_for_limit(limit)]


def pack_precision_bitmap(flags, device):
    words = [0] * ((len(flags) + BITMAP_WORD_BITS - 1) // BITMAP_WORD_BITS)
    for index, flag in enumerate(flags):
        if flag:
            words[index // BITMAP_WORD_BITS] |= 1 << (index % BITMAP_WORD_BITS)
    return torch.tensor(words, dtype=torch.uint32, device=device)


def interleave_gate_up_blocks(value):
    """Interleave the two halves of the first (N32 tile) axis byte-for-byte."""
    blocks = value.shape[0]
    if blocks == 0 or blocks % 2:
        raise ValueError("Complete FFN Gate rows require an even positive number of N32 tiles.")
    return value.reshape(2, blocks // 2, *value.shape[1:]).transpose(0, 1).contiguous().reshape_as(value)


def pack_mxfp4_zn(weight):
    """Convert row-K-packed E2M1 bytes to raw [N/32,K/16,16,16] zN.

    Source bytes pack adjacent K values; destination bytes pack adjacent N rows.
    Integer nibble operations preserve every code, including negative zero. The
    int16 intermediates avoid depending on unsigned-byte arithmetic on the NPU.
    """
    if weight.dtype != torch.uint8 or weight.ndim != 2:
        raise ValueError("Complete FFN MXFP4 weights must be uint8 [N,K/2].")
    rows, half_columns = weight.shape
    columns = half_columns * 2
    if rows < N_TILE or rows % N_TILE or columns < K_TILE or columns % K_TILE:
        raise ValueError("Complete FFN MXFP4 packing requires positive N32/K16 alignment.")
    tiles = weight.reshape(rows // N_TILE, N_TILE, columns // K_TILE, K_TILE // 2).to(torch.int16)
    even_rows, odd_rows = tiles[:, 0::2], tiles[:, 1::2]
    even_k = (even_rows & 15) | ((odd_rows & 15) << 4)
    odd_k = (even_rows >> 4) | (odd_rows & 240)
    return (
        torch.stack((even_k, odd_k), dim=-1)
        .permute(0, 2, 3, 4, 1)
        .contiguous()
        .reshape(rows // N_TILE, columns // K_TILE, K_TILE, N_TILE // 2)
        .to(torch.uint8)
    )


def build_full_ffn_bank(
    layer: torch.nn.Module, layer_spec: W2A8LayerSpec, *, swiglu_limit: float | None
) -> dict[str, Any]:
    """Pack both projections in one resident-expert order, without requantizing.

    Call only after checkpoint field validation. The returned bank owns newly
    allocated storage, allowing the caller to release every source parameter.
    Precision bitmaps are built once from CPU checkpoint metadata and remain
    on device for the standard grouped operator, including graph replay.
    """
    activation_type = activation_type_for_limit(swiglu_limit)
    validate_full_ffn_spec(layer_spec)
    experts = tuple(layer_spec.expert_ids)

    device = layer.w2a8_anchor.device
    bank: dict[str, Any] = {"expert_ids": experts, "fields": {}}
    for kind, prefix, native_name in (("gate_up", "w13", "gate"), ("down", "w2", "down")):
        spec = layer_spec.specs[kind]
        rows = spec.rows
        quant_types = layer_spec.quant_types[kind]
        typed_slots = {
            quant_type: {expert: slot for slot, expert in enumerate(e for e in experts if quant_types[e] == quant_type)}
            for quant_type in ("w2", "mxfp4")
        }
        weights = []
        tables = []
        scales = []
        flags = tuple(quant_types[expert] == "mxfp4" for expert in experts)
        for expert in experts:
            quant_type = quant_types[expert]
            source_slot = typed_slots[quant_type][expert]
            if quant_type == "w2":
                packed = getattr(layer, f"{prefix}_packed_indices")[source_slot]
                source_table = getattr(layer, f"{prefix}_codebooks")[source_slot]
                if kind == "gate_up":
                    packed = interleave_gate_up_blocks(packed)
                    source_table = interleave_gate_up_blocks(source_table)
                weights.append(packed.reshape(-1))
                tables.append(source_table.reshape(-1))
                row_scale_bits = getattr(layer, f"{prefix}_out_dim_scale")[source_slot]
                scales.append(row_scale_bits.to(dtype=torch.int64, device=device).contiguous().view(torch.uint8))
            else:
                packed = pack_mxfp4_zn(getattr(layer, f"{prefix}_weight")[source_slot])
                source_scale = getattr(layer, f"{prefix}_weight_scale")[source_slot]
                if kind == "gate_up":
                    packed = interleave_gate_up_blocks(packed)
                    source_scale = interleave_gate_up_blocks(source_scale.reshape(rows // N_TILE, N_TILE, -1))
                weights.append(packed.reshape(-1))
                scales.append(source_scale.reshape(-1))
        weight = (
            torch.cat(weights).to(device=device, dtype=torch.uint8).contiguous()
            if weights
            else torch.empty(0, dtype=torch.uint8, device=device)
        )
        scale = (
            torch.cat(scales).to(device=device, dtype=torch.uint8).reshape(-1, rows).contiguous()
            if scales
            else torch.empty((0, rows), dtype=torch.uint8, device=device)
        )
        table = torch.cat(tables).to(device=device, dtype=torch.uint8).contiguous() if tables else None
        bank["fields"].update(
            {f"{native_name}_weight": weight, f"{native_name}_table": table, f"{native_name}_row_scale": scale}
        )
        bank[f"{native_name}_w4"] = pack_precision_bitmap(flags, device)
    bank["activation_type"] = activation_type
    return bank


# Lazy FlashInfer registration and grouped FFN execution

OPERATOR_NAME = "flashinfer::mixed_quant_group_matmul_activation_quant_down"
OPERATOR_SCHEMA = (
    f"{OPERATOR_NAME}(Tensor x, Tensor gate_up_weight, Tensor gate_up_weight_scale, "
    "Tensor down_weight, Tensor down_weight_scale, Tensor x_scale, Tensor group_list, "
    "Tensor is_gate_up_weight_w4, Tensor is_down_weight_w4, Tensor? gate_up_weight_table=None, "
    'Tensor? down_weight_table=None, str activation_type="swiglu", int group_list_type=1, '
    "*, str? backend=None, str? kernel_id=None) -> Tensor"
)
EXTENSION_MODULE = "flashinfer.aclnn._ops"
_REQUIREMENT = (
    "Install a FlashInfer Ascend 950 AOT package that includes the merged "
    "mixed_quant_group_matmul_activation_quant_down operator (PR 32)."
)


def _normalize_schema(schema: str) -> str:
    return " ".join(schema.replace("'", '"').split())


def verify_registered_operator(torch_module):
    """Check the exact operator schema and both device and metadata kernels."""
    try:
        schema = str(torch_module._C._dispatch_find_schema_or_throw(OPERATOR_NAME, "").schema())
    except RuntimeError as error:
        raise RuntimeError(f"{OPERATOR_NAME} is not registered. {_REQUIREMENT}") from error
    if _normalize_schema(schema) != _normalize_schema(OPERATOR_SCHEMA):
        raise RuntimeError(f"Grouped W2A8 operator schema mismatch: {schema}. {_REQUIREMENT}")
    for key in ("PrivateUse1", "Meta"):
        if not torch_module._C._dispatch_has_kernel_for_dispatch_key(OPERATOR_NAME, key):
            raise RuntimeError(f"Grouped W2A8 operator has no {key} implementation. {_REQUIREMENT}")
    return schema


def load_grouped_operator(torch_module):
    """Load the AOT registration module before resolving the Torch operator."""
    try:
        ops_module = importlib.import_module(EXTENSION_MODULE)
        ops_module.ensure_registered()
    except (ImportError, OSError, AttributeError, RuntimeError) as error:
        raise RuntimeError(f"Cannot register {OPERATOR_NAME} via {EXTENSION_MODULE}. {_REQUIREMENT}") from error
    verify_registered_operator(torch_module)
    return ops_module


class GroupedFFNRuntime:
    """Invoke the public Torch operator on dispatched activations."""

    def __init__(self, torch_module, device):
        with torch_module.npu.device(device):
            load_grouped_operator(torch_module)
        namespace, op_name = OPERATOR_NAME.split("::", 1)
        self.operator = getattr(getattr(torch_module.ops, namespace), op_name)

    def __call__(
        self,
        x,
        gate_up_weight,
        gate_up_weight_scale,
        down_weight,
        down_weight_scale,
        x_scale,
        group_list,
        is_gate_up_weight_w4,
        is_down_weight_w4,
        gate_up_weight_table=None,
        down_weight_table=None,
        activation_type="swiglu",
        group_list_type=1,
        *,
        backend=None,
        kernel_id=None,
    ):
        return self.operator(
            x,
            gate_up_weight,
            gate_up_weight_scale,
            down_weight,
            down_weight_scale,
            x_scale,
            group_list,
            is_gate_up_weight_w4,
            is_down_weight_w4,
            gate_up_weight_table=gate_up_weight_table,
            down_weight_table=down_weight_table,
            activation_type=activation_type,
            group_list_type=group_list_type,
            backend=backend,
            kernel_id=kernel_id,
        )


class _GroupedFullFFNOps:
    """Adapt the resident bank and K32 scales to the FlashInfer operator."""

    def __init__(self, device):
        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("Grouped FFN requires an explicit NPU index.")
        self.runtime = GroupedFFNRuntime(torch, self.device)

    def full_ffn(self, data, scales, counts, bank):
        fields = bank["fields"]
        rows, columns = data.shape
        x_scales = scales.view(torch.float8_e8m0fnu).reshape(rows, columns // 64, 2)
        return self.runtime(
            data,
            fields["gate_weight"],
            fields["gate_row_scale"],
            fields["down_weight"],
            fields["down_row_scale"],
            x_scales,
            counts,
            bank["gate_w4"],
            bank["down_w4"],
            gate_up_weight_table=fields["gate_table"],
            down_weight_table=fields["down_table"],
            activation_type=bank["activation_type"],
            group_list_type=1,
        )


class W2A8ExpertWeights:
    """Execute one grouped FFN over the local experts in dispatch order."""

    def __init__(self, layer: torch.nn.Module, layer_spec: W2A8LayerSpec, *, _test_ops=None):
        self.specs = layer_spec.specs
        self.num_experts = layer.moe_config.num_local_experts
        self.full_ffn_bank = layer.w2a8_full_ffn_bank
        resident_ids = self.full_ffn_bank["expert_ids"]
        if resident_ids != tuple(layer_spec.expert_ids):
            raise ValueError("Full FFN resident expert order does not match the loaded layer.")
        if not 1 <= self.num_experts <= MAX_EXPERTS:
            raise ValueError(f"W2A8 requires 1..{MAX_EXPERTS} local experts.")
        if any(type(e) is not int for e in resident_ids) or resident_ids != tuple(range(self.num_experts)):
            raise ValueError("Full FFN requires every local expert in contiguous logical order.")
        self.device = layer.w2a8_anchor.device
        self.ops = _test_ops if _test_ops is not None else _GroupedFullFFNOps(self.device)

    @torch.inference_mode()
    def apply(self, hidden_states, group_list, *, dynamic_scale=None):
        if dynamic_scale is None:
            raise ValueError("W2A8 requires dispatched MXFP8 scales.")
        if hidden_states.shape[0] == 0:
            return hidden_states.new_empty((0, self.specs["down"].rows), dtype=torch.bfloat16)
        return self.ops.full_ffn(hidden_states, dynamic_scale, group_list, self.full_ffn_bank)


# ModelSlim MoE scheme


@register_scheme("W2A8", "moe")
class AscendW2A8FusedMoEMethod(AscendMoEScheme):
    """Keep the standard routing pipeline and replace expert storage and compute."""

    quant_type = QuantType.W2A8MXFP
    supports_eplb = False

    def __init__(self, layer_spec: W2A8LayerSpec, *, expert_map=None, moe_config=None):
        _require_w2a8_hardware()
        self.layer_spec = layer_spec
        self._expert_id_set = frozenset(layer_spec.expert_ids)
        self.moe_config = moe_config
        # Check ownership on CPU once the framework has assigned the experts.
        self._expert_map_cpu = None if expert_map is None else expert_map.detach().cpu()
        self.parameter_experts: dict[str, dict[int, int]] = {}
        self.loaded_experts: dict[str, set[tuple[int, str]]] = {}
        self.parameter_metadata: dict[str, tuple[str, str, str, W2A8ProjectionSpec]] = {}

    @staticmethod
    def get_allowed_moe_comm_types(vllm_config: Any) -> frozenset[MoECommType]:
        """Only use MC2 when all ranks can dispatch the same padded token batch.

        Always includes ``MoECommType.ALLGATHER`` as the safe fallback (including
        when non-zero ``combine_quant_mode`` is set, since quantized MC2 combine
        has not yet been validated for W2A8).
        """
        if (
            getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1) > 1
            or getattr(vllm_config, "speculative_config", None) is not None
            or getattr(vllm_config, "lora_config", None) is not None
            or not get_current_hardware_profile().supports(HardwareCapability.MOE_DISPATCH_SHARED_EXPERT_ARGS)
        ):
            return frozenset({MoECommType.ALLGATHER})
        ascend_config = get_ascend_config()
        hf_config = getattr(vllm_config.model_config, "hf_text_config", None) or vllm_config.model_config.hf_config
        hidden_size = hf_config.hidden_size
        # TODO(w2a8): MC2 combine overrides the scheme's communication mode when
        # combine_quant_mode is non-zero. Keep ALLGATHER until quantized combine
        # is validated for W2A8.
        if (
            1024 <= hidden_size <= 8192
            and hidden_size % 64 == 0
            and not (ascend_config.mc2_comm_alg or ascend_config.combine_quant_mode or ascend_config.enable_fused_mc2)
        ):
            return frozenset({MoECommType.ALLGATHER, MoECommType.MC2})
        return frozenset({MoECommType.ALLGATHER})

    @classmethod
    def from_modelslim_config(
        cls,
        quant_description: Mapping[str, Any],
        layer: torch.nn.Module,
        prefix: str,
        vllm_config: Any,
    ) -> AscendW2A8FusedMoEMethod:
        _require_w2a8_hardware()
        hf_config = getattr(vllm_config.model_config, "hf_text_config", None) or vllm_config.model_config.hf_config
        match = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.experts(?:\.routed_experts)?$", prefix)
        if match is None or hf_config.model_type not in ("deepseek_v4", "deepseek_v41"):
            raise ValueError(f"W2A8 requires a DeepSeek routed-expert layer, got {prefix!r}.")
        parallel_config = vllm_config.parallel_config
        if parallel_config.enable_eplb or getattr(parallel_config, "expert_placement_strategy", "linear") != "linear":
            raise ValueError("W2A8 requires linear expert placement without EPLB.")
        try:
            ascend_config = get_ascend_config()
        except RuntimeError:
            ascend_config = None
        if getattr(ascend_config, "mix_placement", False) or getattr(layer, "mix_placement", False):
            raise ValueError("W2A8 does not support mix_placement.")
        if getattr(ascend_config, "multistream_overlap_shared_expert", False):
            raise ValueError("W2A8 fused MLP does not support multistream_overlap_shared_expert.")
        if getattr(vllm_config, "lora_config", None) is not None:
            raise ValueError("W2A8 does not support LoRA.")
        if getattr(hf_config, "hidden_act", "silu") != "silu":
            raise ValueError("W2A8 experts currently support silu activation only.")
        if "group_size" in quant_description:
            group_size = quant_description["group_size"]
            if type(group_size) is not int or group_size != 32:
                raise ValueError("W2A8 requires group_size=32 when specified in quant_model_description.json.")
        layer_spec = build_w2a8_layer_spec(quant_description, int(match[1]), hf_config)
        return cls(layer_spec, expert_map=layer.expert_map_manager.expert_map, moe_config=layer.moe_config)

    def get_weight(self, num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype):
        if params_dtype != torch.bfloat16:
            raise ValueError("W2A8 requires BF16 activations.")
        validate_full_ffn_spec(self.layer_spec)
        self._validate_expert_layout(num_experts)
        expected = {
            "gate_up": (2 * intermediate_size_per_partition, hidden_sizes),
            "down": (hidden_sizes, intermediate_size_per_partition),
        }
        result = {}
        self.parameter_experts.clear()
        self.loaded_experts.clear()
        self.parameter_metadata.clear()
        for prefix, kind in (("w13", "gate_up"), ("w2", "down")):
            spec = self.layer_spec.specs[kind]
            if (spec.rows, spec.columns) != expected[kind]:
                raise ValueError(f"W2A8 {kind} geometry does not match the unsharded MoE layer.")
            for quant_type in ("w2", "mxfp4"):
                global_ids = tuple(
                    e for e in self.layer_spec.expert_ids if self.layer_spec.quant_types[kind][e] == quant_type
                )
                if not global_ids:
                    continue
                # The model looks up each parameter before the loader checks
                # ownership. A remote-only precision needs a name but no storage.
                local_ids = tuple(e for e in global_ids if self.is_local_expert(e))
                for field, (dtype, shape) in projection_fields(spec, quant_type).items():
                    name = f"{prefix}_{field}"
                    if field == "codebooks":
                        dtype, shape = torch.uint8, (*shape[:2], 32)
                    elif field == "out_dim_scale":
                        dtype = torch.int64
                    elif field == "weight_scale":
                        dtype = torch.uint8
                    result[name] = torch.empty((len(local_ids), *shape), dtype=dtype)
                    self.parameter_experts[name] = {expert: slot for slot, expert in enumerate(local_ids)}
                    self.loaded_experts[name] = set()
                    self.parameter_metadata[name] = (kind, quant_type, field, spec)
        return result

    def _validate_expert_layout(self, num_experts):
        """Check kernel storage constraints without computing expert ownership."""
        global_count = getattr(self.moe_config, "num_logical_experts", None)
        if global_count is None:
            global_count = getattr(self.moe_config, "num_experts", num_experts)
        if (
            not self.layer_spec.expert_ids
            or len(self.layer_spec.expert_ids) != global_count
            or any(type(e) is not int or not 0 <= e < global_count for e in self.layer_spec.expert_ids)
        ):
            raise ValueError("Invalid W2A8 expert inventory.")
        ep_size = getattr(self.moe_config, "ep_size", 1)
        mapping = self._expert_map_cpu
        if mapping is None:
            if ep_size != 1 or num_experts != global_count:
                raise ValueError("W2A8 EP requires the framework expert map.")
            return
        if mapping.dtype not in (torch.int32, torch.int64) or mapping.shape != (global_count,):
            raise ValueError("W2A8 framework expert map must be int32/int64 [num_global_experts].")
        ep_rank = getattr(self.moe_config, "ep_rank", None)
        resident = (mapping >= 0).nonzero().flatten()
        if (
            num_experts <= 0
            or ep_size <= 0
            or global_count != ep_size * num_experts
            or type(ep_rank) is not int
            or not 0 <= ep_rank < ep_size
            or len(resident) != num_experts
            or (mapping < -1).any()
            or not torch.equal(mapping[resident], torch.arange(num_experts, dtype=mapping.dtype, device=mapping.device))
            or not torch.equal(
                resident,
                torch.arange(ep_rank * num_experts, (ep_rank + 1) * num_experts, device=mapping.device),
            )
        ):
            raise ValueError("W2A8 requires a complete, contiguous linear framework expert map without redundancy.")

    def is_local_expert(self, expert_id):
        return self._expert_map_cpu is None or int(self._expert_map_cpu[expert_id]) >= 0

    def validate_loaded(self):
        if not self.parameter_experts:
            raise ValueError("W2A8 expert weights have not been created.")
        missing = {}
        for name, experts in self.parameter_experts.items():
            shards = ("w1", "w3") if name.startswith("w13_") else ("w2",)
            expected = {(expert, shard) for expert in experts for shard in shards}
            if absent := expected - self.loaded_experts[name]:
                missing[name] = sorted(absent)
        if missing:
            raise ValueError(f"Incomplete W2A8 expert checkpoint: {missing}.")
        return set(self.parameter_experts)

    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        self.validate_loaded()
        device = next(getattr(layer, name).device for name in self.parameter_experts)
        layer.register_buffer("w2a8_anchor", torch.empty(0, dtype=torch.bfloat16, device=device), persistent=False)
        # The validated linear map assigns consecutive local slots in global
        # expert order, the same order used by the dispatcher and the loader.
        resident = tuple(e for e in self.layer_spec.expert_ids if self.is_local_expert(e))
        local_spec = replace(
            self.layer_spec,
            expert_ids=tuple(range(len(resident))),
            quant_types={
                kind: {slot: types[e] for slot, e in enumerate(resident)}
                for kind, types in self.layer_spec.quant_types.items()
            },
        )
        limit = getattr(layer.moe_config, "swiglu_limit", getattr(layer, "swiglu_limit", None))
        bank = build_full_ffn_bank(layer, local_spec, swiglu_limit=limit)
        for name, tensor in bank["fields"].items():
            if tensor is not None:
                layer.register_buffer(f"w2a8_full_ffn_{name}", tensor, persistent=False)
        for name in ("gate_w4", "down_w4"):
            layer.register_buffer(f"w2a8_full_ffn_{name}", bank[name], persistent=False)
        layer.w2a8_full_ffn_bank = bank
        layer.w2a8_weights = W2A8ExpertWeights(layer, local_spec)
        # The bank now owns all bytes, including on ranks with only one precision.
        for name in tuple(self.parameter_experts):
            delattr(layer, name)
        layer._already_called_process_weights_after_loading = True

    def get_dynamic_quant_param(self, num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype):
        return {}

    def get_weight_attrs(self, name: str) -> dict[str, Any]:
        return {"weight_loader": self.weight_loader, "w2a8_parameter_name": name}

    def weight_loader(
        self, param, loaded_weight, weight_name=None, shard_id=None, expert_id=None, return_success=False
    ):
        """Write standard w1/w3 shards directly into the fused Gate/Up parameter."""
        if type(expert_id) is not int or expert_id not in self._expert_id_set:
            raise ValueError(f"Unknown W2A8 expert: {expert_id}.")
        name = getattr(param, "w2a8_parameter_name", None)
        if name not in self.parameter_metadata:
            raise ValueError(f"Unknown W2A8 parameter: {name!r}.")
        kind, quant_type, field, spec = self.parameter_metadata[name]
        if self.layer_spec.quant_types[kind][expert_id] != quant_type:
            raise ValueError(f"W2A8 expert {expert_id} has a different quantization type for {name}.")
        valid_shards = ("w1", "w3", "w13", None) if kind == "gate_up" else ("w2", None)
        if shard_id not in valid_shards:
            raise ValueError(f"Invalid W2A8 shard {shard_id!r} for {name}.")

        if param.shape[0] == 0:
            assert not self.is_local_expert(expert_id) and not self.parameter_experts[name]
            # Mark the placeholder as handled for the model's parameter tracker.
            return True if return_success else None
        if not self.is_local_expert(expert_id):
            return False if return_success else None

        target = param.data[self.parameter_experts[name][expert_id]]
        shards: tuple[str, ...]
        if shard_id in ("w1", "w3"):
            half = target.shape[0] // 2
            target = target[:half] if shard_id == "w1" else target[half:]
            spec = replace(spec, rows=spec.rows // 2)
            shards = (shard_id,)
        else:
            shards = ("w1", "w3") if kind == "gate_up" else ("w2",)
        loaded = {(expert_id, shard) for shard in shards}
        if loaded & self.loaded_experts[name]:
            raise ValueError(f"Duplicate W2A8 expert field: {expert_id}.{name}.{shard_id}.")
        value = convert_expert_tensor(field, loaded_weight, spec, quant_type)
        target.copy_(value)
        self.loaded_experts[name].update(loaded)
        return True if return_success else None

    def supports_fused_mlp(self, activation) -> bool:
        return getattr(activation, "value", activation) == "silu"

    def apply_fused_mlp(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        """Run the resident complete-FFN bank through the common MLP pipeline."""
        layer = mlp_compute_input.layer
        bank = getattr(layer, "w2a8_weights", None)
        if bank is None:
            raise ValueError("W2A8 expert payload is required on the routed-expert layer.")
        if getattr(layer, "global_redundant_expert_num", 0) or mlp_compute_input.lora_context is not None:
            raise ValueError("W2A8 does not support EPLB or LoRA.")
        if not self.supports_fused_mlp(mlp_compute_input.activation):
            raise ValueError("W2A8 experts currently support silu activation only.")
        return bank.apply(
            mlp_compute_input.hidden_states,
            mlp_compute_input.group_list,
            dynamic_scale=mlp_compute_input.dynamic_scale,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Consume the routes selected by AscendRoutedExperts exactly once."""
        return _EXTRA_CTX.moe_comm_method.fused_experts(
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
                # Keep comm_quant_mode=None: setting 0 would also override MC2 dispatch quant_mode (4).
                mxfp_act_quant_type=torch.float8_e4m3fn,
                mxfp_per_token_scale_dtype=torch.float8_e8m0fnu,
                mxfp_use_bf16=True,
                lora_context=getattr(layer, "_ascend_moe_lora_context", None),
            ),
            quant_method=self,
        )
