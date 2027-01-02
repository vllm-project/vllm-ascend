# SPDX-License-Identifier: Apache-2.0
import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.base import AscendMoEScheme, QuantType

from ..n16 import FIELDS, SUPPORTED, Direct, Geometry, Shards, require_ops
from .registry import register_scheme

N16_FORMAT = "W4A8_N16_G128"


class N16FusedMoEMethod(AscendFusedMoEMethod):
    """Keep the normal MoE parameter lifecycle, but do not re-shard packed bytes."""

    def create_weights(self, layer, *args, **kwargs):
        kwargs["weight_loader"] = self.quant_method.load_shard
        super().create_weights(layer, *args, **kwargs)


@register_scheme(N16_FORMAT, "moe")
class N16Scheme(AscendMoEScheme):
    """Explicit prepacked, symmetric W4, FP16 channel scales and signed group sums."""

    group_size = 128
    quant_type = QuantType.W4A8
    supports_eplb = False

    def __init__(self):
        self.ops = torch.ops.qwen36_int4
        require_ops(self.ops)
        self.shards = None
        self.ready = False

    def validate_weight_shapes(self, layer, intermediate_size_per_partition):
        cfg = layer.moe_config
        if (
            cfg.tp_size != 1
            or cfg.ep_size != 1
            or cfg.experts_per_token != 8
            or not cfg.is_act_and_mul
            or cfg.num_experts != cfg.num_logical_experts
            or self.ready
            or self.shards is not None
        ):
            raise ValueError("N16 requires TP1, EP1, Top8 and no redundant experts")

    def get_weight(self, num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype):
        shape = Geometry(num_experts, hidden_sizes, intermediate_size_per_partition)
        if shape != SUPPORTED or params_dtype != torch.float16:
            raise ValueError("unsupported 310P INT4 geometry")
        self.shards = Shards(shape)
        return self._params(("weight",))

    def _params(self, fields):
        return {
            f"{prefix}_{field}": torch.empty(
                self.shards.data[f"{proj}.{field}"].shape, dtype=self.shards.data[f"{proj}.{field}"].dtype
            )
            for prefix, (proj, _, _) in zip(("w13", "w2"), SUPPORTED.shapes, strict=True)
            for field in fields
        }

    def get_dynamic_quant_param(self, *args):
        return self._params(FIELDS[1:])

    def load_shard(self, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
        if self.shards is None:
            raise RuntimeError("N16 loader is closed")
        name = weight_name.rsplit(".", 1)[-1]
        self.shards.put(name, shard_id, expert_id, loaded_weight)
        return True if return_success else None

    def process_weights_after_loading(self, layer):
        if self.shards is None:
            raise RuntimeError("N16 loader is closed")
        banks = self.shards.finish()
        for prefix, bank in zip(("w13", "w2"), banks, strict=True):
            for field, value in zip(FIELDS, bank, strict=True):
                getattr(layer, f"{prefix}_{field}").copy_(value)
        self.shards = None
        self.ready = True

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        from vllm_ascend._310p.fused_moe.moe_comm_method import AllGatherCommImpl310

        comm = _EXTRA_CTX.moe_comm_method
        if (
            not self.ready
            or type(comm) is not AllGatherCommImpl310
            or comm.lora_context is not None
            or shared_experts is not None
            or shared_experts_input is not None
            or layer.ascend_expert_map is not None
            or layer.ascend_pertoken_scale is not None
            or layer.apply_router_weight_on_input
            or topk_ids.shape != (len(x), 8)
            or topk_weights.shape != topk_ids.shape
        ):
            raise ValueError("unsupported N16 route")
        Direct.supports_fused_activation(layer.activation)
        banks = tuple(tuple(getattr(layer, f"{prefix}_{f}") for f in FIELDS) for prefix in ("w13", "w2"))
        return comm.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights.to(x.dtype),
                topk_ids=topk_ids,
                layer=layer,
                quant_type=self.quant_type,
                activation="silu",
            ),
            quant_method=Direct(banks, self.ops),
        )
