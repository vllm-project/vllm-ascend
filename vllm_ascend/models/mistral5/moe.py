# SPDX-License-Identifier: Apache-2.0
import torch
import torch_npu
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_reduce
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward  # type: ignore[import-not-found]

from .ops import clamped_relu2, combine_tokens, route_tokens


class NanoFFN(ClampedReLU2FeedForward):
    def forward(self, hidden_states):
        x, _ = self.w1(hidden_states)
        output, _ = self.w2(clamped_relu2(x, self.clamp_scale, routed=False))
        return output


class NanoExperts(nn.Module):
    """BF16 tensor-parallel experts stored in grouped matmul [E, K, N] order."""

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
        width = intermediate_size // get_tensor_model_parallel_world_size()
        self.w1 = nn.Parameter(torch.empty(num_experts, hidden_size, width, dtype=torch.bfloat16), requires_grad=False)
        self.w2 = nn.Parameter(torch.empty(num_experts, width, hidden_size, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x, router_logits):
        if x.size(0) == 0:
            return x
        scores, ids = self.route(x, router_logits, self.top_k, True)
        grouped, order, ends = route_tokens(x, ids, self.w1.size(0))
        hidden = torch_npu.npu_grouped_matmul(
            x=[grouped], weight=[self.w1], group_list=ends, group_list_type=0, split_item=2, group_type=0
        )[0]
        activated = clamped_relu2(hidden, self.limit, routed=True)
        output = torch_npu.npu_grouped_matmul(
            x=[activated], weight=[self.w2], group_list=ends, group_list_type=0, split_item=2, group_type=0
        )[0]
        return tensor_model_parallel_all_reduce(combine_tokens(output, order, scores))
