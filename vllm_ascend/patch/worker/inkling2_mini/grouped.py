# SPDX-License-Identifier: Apache-2.0
"""Grouped expert execution for the Ascend eager adaptation."""

import torch
import torch.nn.functional as F
import torch_npu
from vllm.distributed import tensor_model_parallel_all_reduce

from .eager import experts_after_load, linear_groups


def prepare(self):
    experts_after_load(self)
    for name in ("w13", "w2"):
        weight = getattr(self, f"{name}_weight")
        weight.data = weight.data.transpose(1, 2).contiguous()


def grouped(x, weight, counts):
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        split_item=2,
        group_type=0,
        group_list_type=1,
        group_list=counts,
    )[0]


def local_routes(ids, experts):
    flat_ids = ids.flatten()
    valid = None
    if experts.ep_size > 1:
        flat_ids = flat_ids - experts.ep_rank * experts.num_experts
        valid = (flat_ids >= 0) & (flat_ids < experts.num_experts)
        # Zero-weight remote routes keep the grouped GEMM shape fixed for replay.
        flat_ids = flat_ids.masked_fill(~valid, 0)
    order = flat_ids.argsort(stable=True)
    counts = flat_ids.new_zeros(experts.num_experts)
    counts.scatter_add_(0, flat_ids, torch.ones_like(flat_ids))
    return order, counts, valid


def forward(self, x, reduce=True, push=None, lora=None, pass_idx=0):
    assert reduce and push is None and lora is None
    gate, experts = self.gate, self.experts
    logits = linear_groups(x, gate.weight)
    ids = (logits.sigmoid() + gate.bias).topk(gate.topk, dim=-1).indices
    weights = F.logsigmoid(logits.gather(1, ids)).softmax(-1) * gate.route_scale
    order, counts, valid = local_routes(ids, experts)
    weights = weights.flatten()
    if valid is not None:
        weights = weights.masked_fill(~valid, 0)
    output = torch.zeros_like(x, dtype=torch.float32)
    if order.numel():
        tokens = order // gate.topk
        projected = grouped(x.index_select(0, tokens), experts.w13_weight, counts).float()
        gate_values, up = projected[:, 0::2], projected[:, 1::2]
        activated = experts.gate_cap * (gate_values / experts.gate_cap).tanh() * gate_values.sigmoid()
        activated = activated * experts.up_cap * (up / experts.up_cap).tanh()
        activated = (activated * weights.index_select(0, order).unsqueeze(-1)).bfloat16()
        down = grouped(activated, experts.w2_weight, counts)
        output.index_add_(0, tokens, down.float())
    return tensor_model_parallel_all_reduce(output.bfloat16())


def install():
    from vllm.models.inkling2.nvidia import moe

    moe.Inkling2Experts.process_weights_after_loading = prepare
    moe.Inkling2MoE.forward = forward
