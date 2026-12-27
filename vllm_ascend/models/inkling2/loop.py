# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
import torch.nn.functional as F
from vllm.forward_context import get_forward_context
from vllm.ir.ops import rms_norm

from .model import AscendInkling2ForConditionalGeneration, AscendInkling2Model
from .sconv import SplitVisitCache, request_read_indices, request_write_indices, static_conv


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
        self.core_layers = config.loop_core_layers
        visits = {
            visit: (i, p) for i in range(config.num_hidden_layers) for p, visit in enumerate(config.layer_visit_ids(i))
        }
        self.layer_visits = tuple(visits[v] for v in range(config.num_layer_visits))

        for visit_id, (layer_id, _) in enumerate(self.layer_visits):
            self.layers[layer_id].register_visit(config, visit_id)
        self.cache_names = tuple(
            name
            for i, p in self.layer_visits
            for name in (self.layers[i].attn.cache_layers[p].layer_name, self.layers[i].conv_states[p].prefix)
        )

    def _run_layer(self, i, blocks, bank, cache, offset, tau):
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
        projected = layer.attn(inputs, w, cache, offset, tau)
        attn = static_conv(projected, w["attn_sconv.weight"], cache, "attention_output")
        new_block = i % cfg["n_layers_per_attn_res_block"] == 0
        prev = blocks if new_block else blocks[:-1]
        partial = attn.float() if new_block else blocks[-1].float() + attn.float()
        mlp = block_mix([*prev, partial], c[f"attn_res.mlp_queries.{i}"])[0]
        if messages is not None:
            mlp = blend(mlp, messages[3], w, "mlp")
        x = rms_norm(mlp.float(), w["mlp_norm.weight"].float(), cfg["rms_norm_eps"]).bfloat16()
        moe = layer.mlp(x, w["mlp.gate.weight"], w["mlp.gate.bias"])
        moe = static_conv(moe, w["mlp_sconv.weight"], cache, "moe_output")
        return [*prev, (partial + moe.float()).bfloat16()]

    def _run_visits(self, inputs_embeds, cache, offset):
        cfg = self.cfg
        pos = torch.arange(offset, offset + len(inputs_embeds), device=inputs_embeds.device)
        tau = 1 + cfg["log_scaling_alpha"] * ((pos.float() + 1) / cfg["log_scaling_n_floor"]).clamp_min(1).log()
        blocks = [inputs_embeds]
        prelude, bank = blocks, None
        aux_layers = set(self.aux_hidden_state_layers)
        num_visits = len(self.layer_visits)
        for visit_id in aux_layers:
            if not 0 <= visit_id <= num_visits:
                raise ValueError(f"Aux hidden state visit id {visit_id} out of range [0, {num_visits}].")
        captured: dict[int, torch.Tensor] = {}
        for visit_id, (i, p) in enumerate(self.layer_visits):
            if i == self.core_layers.start:
                if p == 0:
                    prelude = blocks
                else:
                    bank = blocks[len(prelude) :]
                    blocks = prelude
            if visit_id in aux_layers:
                captured[visit_id] = blocks[-1].clone()
            blocks = self._run_layer(i, blocks, bank if p else None, cache(i, p), offset, tau)
        last = block_mix(blocks, self.common["attn_res.output_query"])[0]
        out = rms_norm(last.float(), self.common["norm.weight"].float(), self.cfg["rms_norm_eps"]).bfloat16()
        if self.aux_hidden_state_layers:
            if num_visits in aux_layers:
                captured[num_visits] = out
            return out, [captured[visit_id] for visit_id in self.aux_hidden_state_layers]
        return out

    def forward(self, positions, inputs_embeds):
        meta = get_forward_context().attn_metadata
        first = self.layers[0].attn.cache_layers[0]
        md = meta.get(first.layer_name) if meta else None
        mappings = [meta[name].slot_mapping for name in self.cache_names] if md is not None else []
        boundaries = md.actual_seq_lengths_q if md is not None else [len(inputs_embeds)]
        capture_aux = bool(self.aux_hidden_state_layers)
        outputs: list[torch.Tensor] = []
        aux_outputs: list[list[torch.Tensor]] | None = None
        start = 0
        for request, end in enumerate(boundaries):
            if md is not None:
                end = min(end, md.num_actual_tokens)
            if end <= start:
                continue
            offset = md.seq_lens_list[request] - (end - start) if md else 0

            indices = request_write_indices(mappings, start, end) if mappings else {}

            reads = request_read_indices(request, offset)

            def visit_cache(i, p, reads=reads, indices=indices, offset=offset):
                layer = self.layers[i]
                owner, state = layer.attn.cache_layers[p], layer.conv_states[p]
                attn_md = meta[owner.layer_name] if md else None
                conv_md = meta[state.prefix] if md else None
                return SplitVisitCache(owner, attn_md, state, conv_md, reads, indices, offset)

            result = self._run_visits(inputs_embeds[start:end], visit_cache, offset)
            if capture_aux:
                req_out, req_aux = result
                outputs.append(req_out)
                if aux_outputs is None:
                    aux_outputs = [[t] for t in req_aux]
                else:
                    for tap_list, tap in zip(aux_outputs, req_aux, strict=True):
                        tap_list.append(tap)
            else:
                outputs.append(result)
            start = end
        hidden_size = self.cfg["hidden_size"]
        if start < len(inputs_embeds):
            pad = inputs_embeds.new_zeros((len(inputs_embeds) - start, hidden_size))
            outputs.append(pad)
            if capture_aux:
                if aux_outputs is None:
                    aux_outputs = [[pad.clone()] for _ in self.aux_hidden_state_layers]
                else:
                    for tap_list in aux_outputs:
                        tap_list.append(pad.clone())
        if not outputs:
            empty = inputs_embeds.new_empty((0, hidden_size))
            if capture_aux:
                return empty, [empty.clone() for _ in self.aux_hidden_state_layers]
            return empty
        merged = torch.cat(outputs)
        if capture_aux:
            assert aux_outputs is not None
            return merged, [torch.cat(tap_list) for tap_list in aux_outputs]
        return merged


class AscendInkling2LoopForConditionalGeneration(AscendInkling2ForConditionalGeneration):
    model_cls = AscendInkling2LoopModel
