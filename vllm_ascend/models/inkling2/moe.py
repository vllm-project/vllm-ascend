# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch import nn
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import dequant_mxfp8_to_bf16
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import dequantize_to_dtype
from vllm.models.inkling2.quant_config import Inkling2QuantConfig

from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod


def unpack_inkling2_experts(weights, quant_config, num_experts):
    if not isinstance(quant_config, Inkling2QuantConfig):
        yield from weights
        return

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
                yield f"{prefix}.gate_proj.weight", dense[::2]
                yield f"{prefix}.up_proj.weight", dense[1::2]
            else:
                yield f"{prefix}.down_proj.weight", dense
    if pending:
        raise ValueError(f"Incomplete Inkling expert projections: {list(pending)}")


class AscendInkling2MoE(nn.Module):
    def __init__(self, cfg, quant_config, layer_index):
        super().__init__()
        native = isinstance(quant_config, Inkling2QuantConfig)
        self.layer = FusedMoEFactory(
            num_experts=cfg["n_routed_experts"],
            top_k=cfg["num_experts_per_tok"],
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            dp_size=1,
            prefix=f"model.llm.layers.{layer_index}.mlp.experts",
            quant_config=None if native else quant_config,
            params_dtype=torch.bfloat16,
            routed_experts_cls=AscendRoutedExperts,
        ).routed_experts
        method = self.layer.quant_method
        self.scheme = method if native else getattr(method, "quant_method", None)
        if not native and not isinstance(self.scheme, AscendW8A8DynamicFusedMoEMethod):
            raise ValueError("Expected Inkling2 or W8A8_DYNAMIC experts")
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
        order = flat.argsort()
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
        gate, up = self.scheme.apply_gmm1(group).float().chunk(2, -1)
        value = self.gate_cap * (gate / self.gate_cap).tanh() * gate.sigmoid()
        value = value * self.up_cap * (up / self.up_cap).tanh() * gamma.flatten()[order, None]
        q, s = self.scheme.apply_act_quant(group, value.bfloat16())
        output = self.scheme.apply_gmm2(group, q, s)
        partial = output[order.argsort()].reshape(*ids.shape, -1).float().sum(1)
        return tensor_model_parallel_all_reduce(partial).bfloat16()
