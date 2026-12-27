# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch import nn
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import dequant_mxfp8_to_bf16
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import dequantize_to_dtype
from vllm.models.inkling2.quant_config import Inkling2QuantConfig

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.ops.triton.activation.inkling2_softcapped_swiglu import inkling2_softcapped_swiglu
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

_FP32_EXACT_INT_LIMIT = 1 << 24


def _use_online_w8a8_moe(quant_config) -> bool:
    if not isinstance(quant_config, Inkling2QuantConfig):
        return False
    try:
        return bool(getattr(get_ascend_config(), "inkling2_online_w8a8_moe", False))
    except RuntimeError:
        return False


def _quantize_per_channel_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 quantization along the input dim."""
    wf = weight.float()
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 127.0).to(torch.bfloat16)
    q = torch.clamp(torch.round(wf / scale.float()), -127.0, 127.0).to(torch.int8)
    offset = torch.zeros_like(scale)
    return q, scale, offset


class _OnlineW8A8DynamicMoEQuantConfig(QuantizationConfig):
    """Internal QuantizationConfig wiring online INT8 experts to W8A8_DYNAMIC."""

    @classmethod
    def get_name(cls) -> str:
        return "inkling2_online_w8a8"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "_OnlineW8A8DynamicMoEQuantConfig":
        return cls()

    def get_quant_method(self, layer: nn.Module, prefix: str) -> QuantizeMethodBase | None:
        if isinstance(layer, AscendRoutedExperts):
            return AscendFusedMoEMethod(AscendW8A8DynamicFusedMoEMethod(), layer.moe_config)
        return None


def unpack_inkling2_experts(weights, quant_config, num_experts, *, online_w8a8: bool | None = None):
    if not isinstance(quant_config, Inkling2QuantConfig):
        yield from weights
        return

    quantize_online = _use_online_w8a8_moe(quant_config) if online_w8a8 is None else online_w8a8
    pending: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        layer, sep, field = name.partition(".mlp.experts.")
        if not sep:
            yield name, tensor
            continue
        proj, _, part = field.partition("_")
        mxfp8 = quant_config.is_mxfp8_layer(int(layer.rsplit(".", 1)[1]))
        required = {"weight", "weight_scale"}
        if not mxfp8:
            required.update(("weight_amax", "weight_outer_scale_denominator"))
        if proj not in ("w13", "w2") or part not in required:
            raise ValueError(f"Unexpected Inkling expert tensor: {name}")
        if part != "weight_outer_scale_denominator" and len(tensor) != num_experts:
            raise ValueError(f"Expected {num_experts} experts in {name}, got {len(tensor)}")
        key = (layer, proj)
        pieces = pending.setdefault(key, {})
        pieces[part] = tensor.cpu()
        if pieces.keys() != required:
            continue
        del pending[key]
        weight, scale = pieces["weight"], pieces["weight_scale"]
        outer = None if mxfp8 else pieces["weight_amax"] / pieces["weight_outer_scale_denominator"]
        for i, (packed, scales) in enumerate(zip(weight, scale, strict=True)):
            if outer is None:
                dense = dequant_mxfp8_to_bf16(packed, scales)
            else:
                dense = dequantize_to_dtype(packed, scales, outer[i], torch.bfloat16, swizzle=False)
            prefix = f"{layer}.mlp.experts.{i}"
            if proj == "w13":
                if quantize_online:
                    for proj_name, shard in (("gate_proj", dense[::2]), ("up_proj", dense[1::2])):
                        q, s, offset = _quantize_per_channel_int8(shard)
                        yield f"{prefix}.{proj_name}.weight", q
                        yield f"{prefix}.{proj_name}.weight_scale", s
                        yield f"{prefix}.{proj_name}.weight_offset", offset
                else:
                    yield f"{prefix}.gate_proj.weight", dense[::2]
                    yield f"{prefix}.up_proj.weight", dense[1::2]
            else:
                if quantize_online:
                    q, s, offset = _quantize_per_channel_int8(dense)
                    yield f"{prefix}.down_proj.weight", q
                    yield f"{prefix}.down_proj.weight_scale", s
                    yield f"{prefix}.down_proj.weight_offset", offset
                else:
                    yield f"{prefix}.down_proj.weight", dense
    if pending:
        raise ValueError(f"Incomplete Inkling expert projections: {list(pending)}")


class AscendInkling2MoE(nn.Module):
    def __init__(self, cfg, quant_config, layer_index):
        super().__init__()
        native = isinstance(quant_config, Inkling2QuantConfig)
        online_w8a8 = _use_online_w8a8_moe(quant_config)
        moe_quant_config = _OnlineW8A8DynamicMoEQuantConfig() if online_w8a8 else (None if native else quant_config)
        self.layer = FusedMoEFactory(
            num_experts=cfg["n_routed_experts"],
            top_k=cfg["num_experts_per_tok"],
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            dp_size=1,
            prefix=f"model.llm.layers.{layer_index}.mlp.experts",
            quant_config=moe_quant_config,
            params_dtype=torch.bfloat16,
            routed_experts_cls=AscendRoutedExperts,
        ).routed_experts
        method = self.layer.quant_method
        scheme = method if (native and not online_w8a8) else getattr(method, "quant_method", None)
        if scheme is None or ((not native or online_w8a8) and not isinstance(scheme, AscendW8A8DynamicFusedMoEMethod)):
            raise ValueError("Expected Inkling2 or W8A8_DYNAMIC experts")
        self.scheme = scheme
        self.count = self.layer.local_num_experts
        if self.count != self.layer.global_num_experts:
            raise ValueError("Inkling routing uses global expert IDs and requires all experts on each TP rank")
        self.top_k = cfg["num_experts_per_tok"]
        self.route_scale = cfg["route_scale"]
        self.gate_cap, self.up_cap = cfg["mlp_gate_softcap"], cfg["mlp_up_softcap"]

    def forward(self, x, gate_weight, gate_bias):
        logits = nn.functional.linear(x.float(), gate_weight.float())
        rank = logits.sigmoid() + gate_bias.float()
        ids = rank.argsort(dim=-1, descending=True, stable=True)[:, : self.top_k]
        gamma = nn.functional.logsigmoid(logits.gather(-1, ids)).softmax(-1) * self.route_scale
        return self.run_experts(x, ids, gamma)

    def run_experts(self, x, ids, gamma):
        flat = ids.flatten()
        # Ascend AiCore ArgSort supports float32 (exact for expert IDs < 2^24);
        # int32/int64 inputs fall back to AiCpu.
        order = flat.to(torch.float32).argsort() if self.count < _FP32_EXACT_INT_LIMIT else flat.argsort()
        rows = order // ids.shape[1]
        counts = flat.new_zeros(self.count)
        counts.scatter_add_(0, flat, torch.ones_like(flat))
        weights = self.scheme.get_mlp_weights(self.layer)
        if not isinstance(weights, MoEWeights):
            weights = MoEWeights(w1=weights[0], w2=weights[1])
        group = MoEMlpComputeInput(
            hidden_states=x[rows],
            layer=self.layer,
            weights=weights,
            quant=MoEQuantParams(quant_type=self.scheme.quant_type),
            fusion=False,
            dynamic_scale=None,
            group_list=counts.cumsum(0),
            group_list_type=0,
            topk_scales=None,
        )
        gmm1_out = self.scheme.apply_gmm1(group)
        gamma_sorted = gamma.flatten()[order]
        if isinstance(self.scheme, AscendW8A8DynamicFusedMoEMethod) and self.scheme.act_quant_type == torch.int8:
            q, s = inkling2_softcapped_swiglu(
                gmm1_out,
                gamma_sorted,
                self.gate_cap,
                self.up_cap,
                need_quant=True,
            )
        else:
            value, _ = inkling2_softcapped_swiglu(
                gmm1_out,
                gamma_sorted,
                self.gate_cap,
                self.up_cap,
                need_quant=False,
            )
            q, s = self.scheme.apply_act_quant(group, value.bfloat16())
        output = self.scheme.apply_gmm2(group, q, s)
        # Invert the permutation in O(M) on AiCore instead of a second int64 argsort on AiCpu.
        partial_flat = torch.empty_like(output)
        partial_flat.index_copy_(0, order, output)
        partial = partial_flat.reshape(*ids.shape, -1).float().sum(1)
        return tensor_model_parallel_all_reduce(partial).bfloat16()
