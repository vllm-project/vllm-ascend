# SPDX-License-Identifier: Apache-2.0
import torch
import torch_npu
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_reduce
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward  # type: ignore[import-not-found]

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.quantization.methods.wna16.w4a16_mxfp4 import unpack_uint8_to_fp4_return_float32
from vllm_ascend.quantization.nz import bf16_nz

from .ops import combine_tokens, route_tokens, routed_clamped_relu2


def prepare_mxfp4_gmm_weight(weight: torch.Tensor) -> torch.Tensor:
    """Convert checkpoint E2M1 bytes to the native W4A16 grouped-matmul layout."""
    weight = unpack_uint8_to_fp4_return_float32(weight).transpose(1, 2)
    weight = bf16_nz().cast(weight)
    return torch_npu.npu_convert_weight_to_int4pack(weight).contiguous()


class NanoFFN(ClampedReLU2FeedForward):
    def forward(self, hidden_states):
        x, _ = self.w1(hidden_states)
        # Dense and shared FFNs cast after squaring. Routed experts round before ReLU.
        clamped = self.clamp_scale * torch.tanh(x.float() / self.clamp_scale)
        output, _ = self.w2(torch.relu(clamped).square().to(x.dtype))
        return output


class NanoExperts(nn.Module, WeightReloadValidator):
    """TP experts with BF16 activations and either BF16 or packed MXFP4 weights."""

    def __init__(
        self,
        *,
        num_experts,
        hidden_size,
        intermediate_size,
        top_k,
        renormalize,
        custom_routing_function,
        activation_clamped_relu2_limit,
        **kwargs,
    ):
        super().__init__()
        if custom_routing_function is None or not renormalize:
            raise ValueError("Nano requires normalized sigmoid routing")
        self.route = custom_routing_function
        self.top_k = top_k
        self.limit = activation_clamped_relu2_limit
        width, remainder = divmod(intermediate_size, get_tensor_model_parallel_world_size())
        if remainder:
            raise ValueError("Nano expert width must be divisible by TP size")
        self.packed_mxfp4 = get_ascend_config().enable_mxfp4_expert_gmm
        self._weights_packed = False
        if self.packed_mxfp4:
            for name, k, n in (("w1", hidden_size, width), ("w2", width, hidden_size)):
                if k % 32 or n % 16:
                    raise ValueError("Nano TP shard must contain complete MX groups and NZ tiles")
                weight = torch.empty(num_experts, n, k // 2, dtype=torch.uint8)
                scale = torch.empty(num_experts, k // 32, n, dtype=torch.uint8)
                self.register_parameter(name, nn.Parameter(weight, requires_grad=False))
                self.register_parameter(name + "_scale", nn.Parameter(scale, requires_grad=False))
            return
        self.w1_scale = self.w2_scale = None
        self.w1 = nn.Parameter(torch.empty(num_experts, hidden_size, width, dtype=torch.bfloat16), requires_grad=False)
        self.w2 = nn.Parameter(torch.empty(num_experts, width, hidden_size, dtype=torch.bfloat16), requires_grad=False)

    def validate_weight_reload(self) -> None:
        if self.packed_mxfp4:
            raise NotImplementedError("Reloading packed MXFP4 experts requires a fresh model instance")

    def process_weights_after_loading(self) -> None:
        if self.packed_mxfp4 and not self._weights_packed:
            self.w1.data = prepare_mxfp4_gmm_weight(self.w1.data)
            self.w2.data = prepare_mxfp4_gmm_weight(self.w2.data)
            self._weights_packed = True

    @staticmethod
    def _project(x, weight, scale, ends):
        if scale is not None:
            return torch_npu.npu_grouped_matmul(
                x=[x],
                weight=[weight],
                antiquant_scale=[scale],
                group_list=ends,
                group_list_type=0,
                split_item=3,
                group_type=0,
                output_dtype=x.dtype,
            )[0]
        return torch_npu.npu_grouped_matmul(
            x=[x], weight=[weight], group_list=ends, group_list_type=0, split_item=2, group_type=0
        )[0]

    def forward(self, x, router_logits):
        if x.size(0) == 0:
            return x
        scores, ids = self.route(x, router_logits, self.top_k, True)
        grouped, order, ends = route_tokens(x, ids, self.w1.size(0))
        hidden = self._project(grouped, self.w1, self.w1_scale, ends)
        activated = routed_clamped_relu2(hidden, self.limit)
        output = self._project(activated, self.w2, self.w2_scale, ends)
        return tensor_model_parallel_all_reduce(combine_tokens(output, order, scores))
