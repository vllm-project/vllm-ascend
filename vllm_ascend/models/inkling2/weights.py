# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch import nn


class DenseWeights(nn.Module):
    """Register the rank-local parameters addressed by dotted checkpoint keys."""

    def add(self, name, *shape, dtype=torch.bfloat16):
        param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        self.register_parameter(name.replace(".", "__"), param)

    def __getitem__(self, name):
        return getattr(self, name.replace(".", "__"))

    def __contains__(self, name):
        return hasattr(self, name.replace(".", "__"))


def shared_weights(config):
    weights = DenseWeights()
    hidden = config.hidden_size
    weights.add("embed_norm.weight", hidden)
    weights.add("norm.weight", hidden)
    weights.add("attn_res.output_query", hidden, dtype=torch.float32)
    for i in range(config.num_hidden_layers):
        weights.add(f"attn_res.mlp_queries.{i}", hidden, dtype=torch.float32)
        if i:
            shape = (hidden,) if i in config.local_layer_ids else (3, hidden)
            weights.add(f"attn_res.attn_queries.{i - 1}", *shape, dtype=torch.float32)
    for name in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
        weights.add(name, 2 * len(config.loop_core_layers), hidden, dtype=torch.float32)
    return weights


def layer_weights(cfg, layer_id, attn):
    weights = DenseWeights()
    hidden, width = cfg["hidden_size"], cfg["sconv_kernel_size"]
    heads, kv_heads = attn.num_heads, attn.num_kv_heads
    dim = cfg["swa_head_dim" if attn.is_local else "head_dim"]
    rel = cfg["d_rel"]
    weights.add("attn.wq_du.weight", heads * dim, hidden)
    weights.add("attn.wk_dv.weight", kv_heads * dim, hidden)
    weights.add("attn.wv_dv.weight", kv_heads * dim, hidden)
    weights.add("attn.wo_ud.weight", hidden, heads * dim)
    weights.add("attn.wr_du.weight", heads * rel, hidden)
    weights.add("attn.gate_attn.weight", heads * dim, hidden)
    weights.add("attn.attn_sink_proj.weight", heads, hidden)
    weights.add("attn.q_l2_clip.scale", heads, dim)
    weights.add("attn.rel_l2_clip.scale", heads, rel)
    weights.add("attn.rel_logits_proj.proj", rel, cfg["rel_extent"])
    for stream in ("k", "v"):
        prefix = f"attn.{stream}_sconv"
        if attn.is_local:
            weights.add(f"{prefix}.weight", kv_heads * dim, 1, width)
        else:
            weights.add(f"{prefix}.static_w", width, kv_heads * dim)
            weights.add(f"{prefix}.weight_proj", kv_heads * width, hidden)
    norms = ("attn_norm",) if attn.is_local else ("q_input_norm", "k_input_norm", "v_input_norm")
    for name in (*norms, "mlp_norm"):
        weights.add(f"{name}.weight", hidden)
    weights.add("attn_sconv.weight", hidden, 1, width)
    weights.add("mlp_sconv.weight", hidden, 1, width)
    weights.add("mlp.gate.weight", cfg["n_routed_experts"], hidden)
    weights.add("mlp.gate.bias", cfg["n_routed_experts"], dtype=torch.float32)
    loop = cfg["loop_config"]
    if loop["core_start"] <= layer_id < loop["core_end"]:
        rank = loop["gate_rank"]
        for stream in ("attn", "k", "v", "mlp"):
            weights.add(f"controllers.{stream}.down_weight", rank, 2 * hidden)
            weights.add(f"controllers.{stream}.forget_weight", hidden, rank)
            weights.add(f"controllers.{stream}.gain_weight", hidden, rank)
    return weights
