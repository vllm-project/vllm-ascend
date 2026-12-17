# SPDX-License-Identifier: Apache-2.0
import torch
import torch_npu
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_reduce
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward  # type: ignore[import-not-found]
from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_routing  # type: ignore[import-not-found]
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (  # type: ignore[import-not-found]
    WideResidualReadout,
)

from .ops import combine_tokens, route_tokens, routed_clamped_relu2


class NanoFFN(ClampedReLU2FeedForward):
    def forward(self, hidden_states):
        x, _ = self.w1(hidden_states)
        # Dense and shared FFNs cast after squaring. Routed experts round before ReLU.
        clamped = self.clamp_scale * torch.tanh(x.float() / self.clamp_scale)
        output, _ = self.w2(torch.relu(clamped).square().to(x.dtype))
        return output


class NanoExperts(nn.Module):
    """BF16 tensor-parallel experts stored in grouped matmul [E, K, N] order."""

    def __init__(self, config):
        super().__init__()
        self.limit = config.activation_tanh_clamp_scale
        count = config.n_routed_experts
        width = config.moe_intermediate_size // get_tensor_model_parallel_world_size()
        latent = config.moe_latent_size
        self.w1 = nn.Parameter(torch.empty(count, latent, width, dtype=torch.bfloat16), requires_grad=False)
        self.w2 = nn.Parameter(torch.empty(count, width, latent, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x, scores, ids):
        if x.size(0) == 0:
            return x
        grouped, order, ends = route_tokens(x, ids, self.w1.size(0))
        hidden = torch_npu.npu_grouped_matmul(
            x=[grouped], weight=[self.w1], group_list=ends, group_list_type=0, split_item=2, group_type=0
        )[0]
        activated = routed_clamped_relu2(hidden, self.limit)
        output = torch_npu.npu_grouped_matmul(
            x=[activated], weight=[self.w2], group_list=ends, group_list_type=0, split_item=2, group_type=0
        )[0]
        return tensor_model_parallel_all_reduce(combine_tokens(output, order, scores))


class NanoMoE(nn.Module):
    def __init__(self, config, prefix):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        latent = config.moe_latent_size
        self.shortcut_wide_residual = WideResidualReadout(config.num_residual_streams)
        self.shortcut_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.gate = nn.Linear(hidden, config.n_routed_experts, bias=False, dtype=torch.float32)
        self.router_biases = nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden, latent, bias=False, prefix=f"{prefix}.routed_expert_down_proj"
        )
        self.experts = NanoExperts(config)
        self.routed_expert_norm = RMSNorm(latent, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent, hidden, bias=False, prefix=f"{prefix}.routed_expert_up_proj"
        )
        self.shared_experts = NanoFFN(
            hidden_size=hidden,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            clamp_scale=config.activation_tanh_clamp_scale,
            quant_config=None,
            prefix=f"{prefix}.shared_experts",
        )

    def forward(self, x, shortcut):
        logits = self.gate(shortcut.float())
        scores, ids = sigmoid_bias_routing(
            shortcut,
            logits,
            self.config.num_experts_per_tok,
            True,
            router_biases=self.router_biases,
            routed_scale=self.config.routed_scaling_factor,
            bias_space=self.config.router_bias_space,
        )
        latent, _ = self.routed_expert_down_proj(shortcut)
        routed = self.experts(latent, scores, ids)
        routed, _ = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        return routed + self.shared_experts(x)
