# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
import torch.nn.functional as F
from vllm.ir.ops import rms_norm
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

from .model import AscendInkling2ForConditionalGeneration, AscendInkling2Model
from .sconv import VisitCache, prepare_batch


def block_mix(blocks, query):
    states = rms_norm(torch.stack(blocks, dim=1).float(), None, 1e-6)
    query = query.float().reshape(-1, states.shape[-1])
    scores = states @ query.T / math.sqrt(states.shape[-1])
    return (scores.softmax(1).transpose(1, 2) @ states).transpose(0, 1)


def blend(dest, message, weights, stream):
    prefix = "controllers." + stream + "."
    pair = torch.stack((dest, message), dim=1)
    pair = rms_norm(pair.float(), None, 1e-6).bfloat16().flatten(1)
    hidden = F.linear(pair, weights[prefix + "down_weight"]).float()
    forget = F.linear(hidden, weights[prefix + "forget_weight"].float()).tanh()
    gain = F.linear(hidden, weights[prefix + "gain_weight"].float()).tanh()
    return (1 - forget) * dest + gain * message


class AscendInkling2LoopModel(AscendInkling2Model):
    def __init__(self, config, quant_config):
        config.check_loop_options()
        if config.loop_config["is_varloop"]:
            raise ValueError("Inkling Mini currently supports only fixed passes with per-pass caches")
        if not config.attn_res_normalize_values or not config.use_value_norm_no_gamma:
            raise ValueError("Inkling Mini requires normalized AttnRes values and unweighted value normalization")
        super().__init__(config, quant_config)
        self.use_paged_conv = (
            HAS_TRITON
            and config.head_dim == config.swa_head_dim == 128
            and get_current_hardware_profile().supports(HardwareCapability.INKLING2_PAGED_SHORT_CONV)
        )
        self.core_layers = config.loop_core_layers
        visits = {
            visit: (i, p) for i in range(config.num_hidden_layers) for p, visit in enumerate(config.layer_visit_ids(i))
        }
        self.layer_visits = tuple(visits[v] for v in range(config.num_layer_visits))

        for visit_id, (layer_id, _) in enumerate(self.layer_visits):
            self.layers[layer_id].register_visit(config, visit_id)
        self.cache_names = tuple(self.layers[i].attn.cache_layers[p].layer_name for i, p in self.layer_visits)
        if not self.use_paged_conv:
            self.cache_names += tuple(self.layers[i].conv_states[p].prefix for i, p in self.layer_visits)

    def _run_layer(self, i, blocks, bank, cache, tau):
        layer = self.layers[i]
        c, w, cfg = self.common, layer.weights, self.cfg
        local = layer.is_local
        dest = blocks[0][None].float() if i == 0 else block_mix(blocks, c[f"attn_res.attn_queries.{i - 1}"])
        dest = dest.expand(3, -1, -1) if dest.shape[0] == 1 else dest
        norm_keys = ["attn_norm"] * 3 if local else ["q_input_norm", "k_input_norm", "v_input_norm"]
        messages = None
        if bank is not None:
            query_index = (i - self.core_layers.start) * 2
            a = c["middle_cycle_cross_pass_queries"][query_index : query_index + 2]
            kv = c["middle_cycle_cross_pass_kv_queries"][query_index : query_index + 2]
            messages = block_mix(bank, torch.stack((a[0], kv[0], kv[1], a[1])))
        inputs = []
        for j, stream in enumerate(("attn", "k", "v")):
            value = dest[j] if messages is None else blend(dest[j], messages[j], w, stream)
            inputs.append(rms_norm(value.float(), w[norm_keys[j] + ".weight"].float(), cfg["rms_norm_eps"]).bfloat16())
        projected = layer.attn(inputs, w, cache, tau)
        attn = cache.conv(projected, w["attn_sconv.weight"][:, 0], "attention_output")
        new_block = i % cfg["n_layers_per_attn_res_block"] == 0
        prev = blocks if new_block else blocks[:-1]
        partial = attn.float() if new_block else blocks[-1].float() + attn.float()
        mlp = block_mix([*prev, partial], c[f"attn_res.mlp_queries.{i}"])[0]
        if messages is not None:
            mlp = blend(mlp, messages[3], w, "mlp")
        x = rms_norm(mlp.float(), w["mlp_norm.weight"].float(), cfg["rms_norm_eps"]).bfloat16()
        moe = layer.mlp(x, w["mlp.gate.weight"], w["mlp.gate.bias"])
        moe = cache.conv(moe, w["mlp_sconv.weight"][:, 0], "moe_output")
        return [*prev, (partial + moe.float()).bfloat16()]

    def forward(self, positions, inputs_embeds):
        positions = positions.contiguous()
        prepare_batch(self.cache_names, positions, self.use_paged_conv)
        cfg = self.cfg
        tau = 1 + cfg["log_scaling_alpha"] * ((positions.float() + 1) / cfg["log_scaling_n_floor"]).clamp_min(1).log()
        blocks = [inputs_embeds]
        prelude, bank = blocks, None
        for i, p in self.layer_visits:
            if i == self.core_layers.start:
                if p == 0:
                    prelude = blocks
                else:
                    bank = blocks[len(prelude) :]
                    blocks = prelude
            layer = self.layers[i]
            cache = VisitCache(layer.attn.cache_layers[p], layer.conv_states[p], positions)
            blocks = self._run_layer(i, blocks, bank if p else None, cache, tau)
        last = block_mix(blocks, self.common["attn_res.output_query"])[0]
        return rms_norm(last.float(), self.common["norm.weight"].float(), self.cfg["rms_norm_eps"]).bfloat16()


class AscendInkling2LoopForConditionalGeneration(AscendInkling2ForConditionalGeneration):
    model_cls = AscendInkling2LoopModel
