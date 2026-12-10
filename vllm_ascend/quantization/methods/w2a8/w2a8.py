# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed W2/MXFP4 experts loaded through ModelSlim and the standard MoE loader."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input

from ..base import AscendMoEScheme, QuantType
from ..registry import register_scheme
from .w2a8_layout import build_full_ffn_bank, validate_full_ffn_spec

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

DEFAULT_GRAPH_ROW_CAPACITY = 8  # Legacy B1 capture for top-k up to eight.
NORM_SCALE_TRUNCATED_BITS = (1 << 13) - 1
MAX_EXPERTS = 256
MAX_GRAPH_REQUESTS = 256
MAX_TOP_K = 8


def w2a8_runtime_options(config):
    """Derive native buffer capacity from the framework's execution envelope."""
    from vllm_ascend.ascend_config import get_ascend_config

    ascend = get_ascend_config()
    parallel = config.parallel_config
    model = config.model_config
    compilation = config.compilation_config
    mode = getattr(compilation.cudagraph_mode, "name", str(compilation.cudagraph_mode))
    graph = not model.enforce_eager
    if (graph and mode != "FULL_DECODE_ONLY") or (not graph and mode not in ("NONE", "0")):
        raise ValueError("W2A8 requires eager mode with NONE, or graph execution with FULL_DECODE_ONLY.")
    if model.dtype != torch.bfloat16:
        raise ValueError("W2A8 requires BF16 model activations.")
    if config.speculative_config is not None or config.lora_config is not None:
        raise ValueError("W2A8 does not yet support speculative decoding or LoRA.")
    if (
        parallel.enable_eplb
        or getattr(parallel.eplb_config, "num_redundant_experts", 0)
        or getattr(ascend.eplb_config, "dynamic_eplb", False)
        or getattr(ascend.eplb_config, "expert_map_path", None)
    ):
        raise ValueError("W2A8 does not yet support EPLB or redundant experts.")
    if any(getattr(ascend, name, False) for name in ("mix_placement", "layer_sharding", "enable_shared_expert_dp")):
        raise ValueError("W2A8 requires complete experts without mixed placement or shared-expert DP.")
    if getattr(parallel, "use_sequence_parallel_moe", False):
        raise ValueError("W2A8 does not support sequence-parallel MoE or FlashComm.")
    offload = getattr(config, "offload_config", None)
    if (
        getattr(model, "enable_sleep_mode", False)
        or getattr(getattr(config, "cache_config", None), "cpu_offload_gb", 0)
        or getattr(getattr(offload, "uva", None), "cpu_offload_gb", 0)
        or getattr(getattr(offload, "prefetch", None), "offload_group_size", 0)
        or ascend.expert_offload_config.enabled
    ):
        raise ValueError("W2A8 packed banks require resident weights; offload and sleep mode are unsupported.")
    if graph and ascend.ascend_compilation_config.enable_static_kernel:
        raise ValueError("W2A8 decode graphs require enable_static_kernel=false.")
    tp, dp = parallel.tensor_parallel_size, parallel.data_parallel_size
    pcp = parallel.prefill_context_parallel_size
    ep = tp * dp * pcp
    if ep not in (1, 2, 4, 8) or (ep > 1 and not parallel.enable_expert_parallel):
        raise ValueError("W2A8 requires whole-expert parallelism of size 1, 2, 4 or 8.")
    if dp > 1 and tp != 1:
        raise ValueError("W2A8 does not support combined TP and DP.")
    if pcp > 1 and (pcp not in (2, 4) or tp != 1 or dp != 1 or graph):
        raise ValueError("W2A8 PCP2/4 requires eager prefill with TP1 and DP1.")
    if parallel.pipeline_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        raise ValueError("W2A8 does not support pipeline or decode-context parallelism.")
    if getattr(parallel, "expert_placement_strategy", "linear") != "linear":
        raise ValueError("W2A8 requires linear expert placement.")
    if model.hf_config.n_routed_experts % ep:
        raise ValueError("W2A8 requires experts to divide evenly across the expert-parallel group.")
    if not graph:
        return {"graph_enabled": False}
    requests = compilation.decode_cudagraph_capture_request_sizes
    limit = config.scheduler_config.max_num_seqs
    top_k = model.hf_config.num_experts_per_tok
    if not 1 <= limit <= MAX_GRAPH_REQUESTS or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError("W2A8 decode graphs support at most 256 requests and top-k up to eight.")
    if not requests or requests != sorted(set(requests)) or requests[0] < 1 or requests[-1] != limit:
        raise ValueError("W2A8 decode graph request sizes must be increasing and end at max_num_seqs.")
    if config.scheduler_config.max_num_batched_tokens < limit or compilation.cudagraph_num_of_warmups < 1:
        raise ValueError("W2A8 decode graphs require a warmup and a token budget covering max_num_seqs.")
    tokens = limit + (-limit % tp)
    return {"graph_enabled": True, "graph_row_capacity": dp * tokens * top_k}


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


def build_w2a8_layer_spec(quant_description, layer_index, hf_config):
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
    types = {"gate_up": {}, "down": {}}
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


def projection_fields(spec, quant_type):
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


def convert_expert_tensor(field, value, spec, quant_type):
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
            raise ValueError("W2A8 out_dim_scale requires the low 13 FP32 bits to be zero; re-export the scale.")
        return result
    if field == "weight_scale":
        raw = value.view(torch.uint8)
        if bool((raw == 255).any()):
            raise ValueError("W2A8 MXFP4 scale contains NaN.")
        return raw
    return value


@register_scheme("W2A8", "moe")
class AscendW2A8FusedMoEMethod(AscendMoEScheme):
    """Keep the standard routing pipeline and replace expert storage and compute."""

    quant_type = QuantType.W2A8
    supports_eplb = False
    shared_activation_overlap_before_mlp = True

    def __init__(
        self,
        layer_spec,
        *,
        graph_enabled=False,
        moe_config=None,
        graph_row_capacity=DEFAULT_GRAPH_ROW_CAPACITY,
        expert_map=None,
    ):
        self.layer_spec = layer_spec
        self._expert_id_set = frozenset(layer_spec.expert_ids)
        self.graph_enabled = graph_enabled
        self.moe_config = moe_config
        self.graph_row_capacity = graph_row_capacity
        # Weight loading queries ownership for every checkpoint field.
        self._expert_map_cpu = None if expert_map is None else expert_map.detach().cpu()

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
        self.parameter_experts = {}
        self.loaded_experts = {}
        self.parameter_metadata = {}
        # Allocated in the same device context as Parameters; empty hash ranks
        # still need a device anchor for routing.
        self.anchor = torch.empty(0, dtype=torch.bfloat16)
        for prefix, kind in (("w13", "gate_up"), ("w2", "down")):
            spec = self.layer_spec.specs[kind]
            if (spec.rows, spec.columns) != expected[kind]:
                raise ValueError(f"W2A8 {kind} geometry does not match the unsharded MoE layer.")
            for quant_type in ("w2", "mxfp4"):
                ids = tuple(
                    e
                    for e in self.layer_spec.expert_ids
                    if self.is_local_expert(e) and self.layer_spec.quant_types[kind][e] == quant_type
                )
                if not ids:
                    continue
                for field, (dtype, shape) in projection_fields(spec, quant_type).items():
                    name = f"{prefix}_{field}"
                    if field == "codebooks":
                        dtype, shape = torch.uint8, (*shape[:2], 32)
                    elif field == "out_dim_scale":
                        dtype = torch.int64
                    elif field == "weight_scale":
                        dtype = torch.uint8
                    result[name] = torch.empty((len(ids), *shape), dtype=dtype)
                    self.parameter_experts[name] = {expert: slot for slot, expert in enumerate(ids)}
                    self.loaded_experts[name] = set()
                    self.parameter_metadata[name] = (kind, quant_type, field, spec)
        return result

    def _validate_expert_layout(self, num_experts):
        """Check kernel storage constraints without computing expert ownership."""
        global_count = getattr(self.moe_config, "num_logical_experts", None)
        if global_count is None:
            global_count = getattr(self.moe_config, "num_experts", num_experts)
        if not self.layer_spec.expert_ids or any(
            type(e) is not int or not 0 <= e < global_count for e in self.layer_spec.expert_ids
        ):
            raise ValueError("Invalid W2A8 expert inventory.")
        mapping = self._expert_map_cpu
        if mapping is None:
            if getattr(self.moe_config, "ep_size", 1) != 1 or num_experts != global_count:
                raise ValueError("W2A8 EP requires the framework expert map.")
            return
        if mapping.dtype not in (torch.int32, torch.int64) or mapping.shape != (global_count,):
            raise ValueError("W2A8 framework expert map must be int32/int64 [num_global_experts].")
        resident = (mapping >= 0).nonzero().flatten()
        if (
            num_experts <= 0
            or len(resident) != num_experts
            or (mapping < -1).any()
            or not torch.equal(mapping[resident], torch.arange(num_experts, dtype=mapping.dtype, device=mapping.device))
            or not torch.equal(resident, torch.arange(resident[0], resident[0] + num_experts, device=mapping.device))
        ):
            raise ValueError("W2A8 requires a complete, contiguous linear framework expert map without redundancy.")

    def is_local_expert(self, expert_id):
        return self._expert_map_cpu is None or int(self._expert_map_cpu[expert_id]) >= 0

    def validate_loaded(self):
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
        self.validate_loaded()
        from vllm_ascend.ops.fused_moe.w2a8 import W2A8ExpertWeights

        if not hasattr(self, "anchor"):
            raise ValueError("W2A8 parameters must be allocated before post-load processing.")
        layer.w2a8_expert_ids = self.layer_spec.expert_ids
        layer.w2a8_layer_index = self.layer_spec.layer_index
        layer.register_buffer("w2a8_anchor", self.anchor, persistent=False)
        global_ids = tuple(e for e in self.layer_spec.expert_ids if self.is_local_expert(e))
        local_ids = (
            global_ids if self._expert_map_cpu is None else tuple(self._expert_map_cpu[list(global_ids)].tolist())
        )
        local_types = {
            kind: {
                local: self.layer_spec.quant_types[kind][expert]
                for expert, local in zip(global_ids, local_ids, strict=True)
            }
            for kind in self.layer_spec.specs
        }
        local_spec = replace(
            self.layer_spec,
            expert_ids=local_ids,
            quant_types=local_types,
        )
        bank = build_full_ffn_bank(layer, local_spec, swiglu_limit=layer.swiglu_limit)
        for name, tensor in bank["fields"].items():
            if tensor is not None:
                layer.register_buffer(f"w2a8_full_ffn_{name}", tensor, persistent=False)
        for name in ("gate_w4", "down_w4"):
            layer.register_buffer(f"w2a8_full_ffn_{name}", bank[name], persistent=False)
        layer.w2a8_full_ffn_bank = bank
        # The complete-FFN bank owns all bytes after packing; release the source
        # Parameters to avoid retaining a second resident checkpoint copy.
        for name in self.parameter_experts:
            delattr(layer, name)
        layer.w2a8_weights = W2A8ExpertWeights(
            layer,
            local_spec,
            graph_enabled=self.graph_enabled,
            graph_row_capacity=self.graph_row_capacity,
        )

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
        if not self.is_local_expert(expert_id):
            return False if return_success else None
        name = param.w2a8_parameter_name
        if expert_id not in self.parameter_experts[name]:
            raise ValueError(f"W2A8 expert {expert_id} has a different quantization type for {name}.")
        kind, quant_type, field, spec = self.parameter_metadata[name]
        target = param.data[self.parameter_experts[name][expert_id]]
        if kind == "gate_up" and shard_id in ("w1", "w3"):
            half = target.shape[0] // 2
            target = target[:half] if shard_id == "w1" else target[half:]
            spec = replace(spec, rows=spec.rows // 2)
            shards = (shard_id,)
        elif kind == "gate_up" and shard_id in ("w13", None):
            shards = ("w1", "w3")
        elif kind == "down" and shard_id in ("w2", None):
            shards = ("w2",)
        else:
            raise ValueError(f"Invalid W2A8 shard {shard_id!r} for {name}.")
        loaded = {(expert_id, shard) for shard in shards}
        if loaded & self.loaded_experts[name]:
            raise ValueError(f"Duplicate W2A8 expert field: {expert_id}.{name}.{shard_id}.")
        value = convert_expert_tensor(field, loaded_weight, spec, quant_type)
        target.copy_(value)
        self.loaded_experts[name].update(loaded)
        return True if return_success else None

    @staticmethod
    def projection_anchor(layer, prefix):
        bank = layer.w2a8_full_ffn_bank
        if bank["expert_ids"]:
            name = "gate_weight" if prefix == "w13" else "down_weight"
            return bank["fields"][name]
        return layer.w2a8_anchor

    def supports_fused_mlp(self, activation) -> bool:
        return getattr(activation, "value", activation) == "silu"

    def apply_fused_mlp(self, mlp_compute_input: MoEMlpComputeInput) -> torch.Tensor:
        """Run the resident complete-FFN bank through the common MLP pipeline."""
        layer = mlp_compute_input.layer
        bank = getattr(layer, "w2a8_weights", None)
        if bank is None:
            raise ValueError("W2A8 expert payload is required on the routed-expert layer.")
        if (
            getattr(mlp_compute_input, "dynamic_eplb", False)
            or getattr(layer, "global_redundant_expert_num", 0)
            or mlp_compute_input.lora_context is not None
        ):
            raise ValueError("W2A8 does not support EPLB or LoRA.")
        if not self.supports_fused_mlp(mlp_compute_input.activation):
            raise ValueError("W2A8 experts currently support silu activation only.")
        output, _ = bank.apply(
            mlp_compute_input.hidden_states,
            mlp_compute_input.group_list,
            mlp_compute_input.group_list_type,
            mlp_compute_input.swiglu_limit,
            dynamic_scale=mlp_compute_input.dynamic_scale,
        )
        return output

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
                w1=self.projection_anchor(layer, "w13"),
                w2=self.projection_anchor(layer, "w2"),
                quant_type=self.quant_type,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=layer.activation,
            ),
            quant_method=self,
        )
