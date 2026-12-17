# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
import torch.nn.functional as F
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.ir.ops import rms_norm
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950

from .model import AscendInkling2ForConditionalGeneration, AscendInkling2Model
from .sconv import GraphVisitCache, PagedVisitCache, SplitVisitCache, request_write_indices, static_conv


@eager_break_during_capture
def _refresh_requests(names, requests, indices):
    # Equal graph sizes can represent different request boundaries and pages.
    meta = get_forward_context().attn_metadata
    md = meta[names[0]]
    mappings = [meta[name].slot_mapping for name in names]
    requests.clear()
    indices.zero_()
    taps = indices.shape[1]
    start = 0
    for request, end in enumerate(md.actual_seq_lengths_q):
        end = min(end, md.num_actual_tokens)
        if end > start:
            offset = md.seq_lens_list[request] - (end - start)
            requests.append((request, slice(start, end), offset, request_write_indices(mappings, start, end)))
            # Each request owns taps - 1 prefix rows after the current batch.
            rows = torch.arange(start, end, device=indices.device)[:, None] - torch.arange(taps, device=indices.device)
            prefix = len(indices) + len(requests) * (taps - 1)
            indices[start:end].copy_(torch.where(rows >= start, rows, prefix + rows - start))
            start = end


@eager_break_during_capture
def _request_rows(layer_name, requests, starts):
    md = get_forward_context().attn_metadata[layer_name]
    boundaries = md.query_start_loc
    rows = torch.arange(len(requests), device=requests.device, dtype=boundaries.dtype)
    request = torch.searchsorted(boundaries[1:], rows, right=True)
    starts.copy_(boundaries[request])
    requests.copy_(request.masked_fill(rows >= md.num_actual_tokens, -1))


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
        self.use_paged = HAS_TRITON and is_950() and config.head_dim == config.swa_head_dim == 128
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

    def _run_layer(self, i, blocks, bank, cache, offset):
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
        projected = layer.attn(inputs, w, cache, offset)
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
        if isinstance(cache, GraphVisitCache):
            cache.commit()
        return [*prev, (partial + moe.float()).bfloat16()]

    def _run_visits(self, inputs_embeds, cache, offset):
        blocks = [inputs_embeds]
        prelude, bank = blocks, None
        for i, p in self.layer_visits:
            if i == self.core_layers.start:
                if p == 0:
                    prelude = blocks
                else:
                    bank = blocks[len(prelude) :]
                    blocks = prelude
            blocks = self._run_layer(i, blocks, bank if p else None, cache(i, p), offset)
        last = block_mix(blocks, self.common["attn_res.output_query"])[0]
        return rms_norm(last.float(), self.common["norm.weight"].float(), self.cfg["rms_norm_eps"]).bfloat16()

    def forward(self, positions, inputs_embeds):
        context = get_forward_context()
        mode = context.cudagraph_runtime_mode
        if mode != CUDAGraphMode.NONE:
            if self.use_paged and len(inputs_embeds) <= 16 and inputs_embeds.dtype == torch.bfloat16:
                positions = positions.contiguous()
                full = mode == CUDAGraphMode.FULL
                if full:
                    # Uniform decode has one row per request. Exclude padding
                    # using the live device slots on every replay.
                    slots = context.attn_metadata[self.cache_names[1]].slot_mapping
                    starts = torch.arange(len(positions), dtype=torch.int32, device=positions.device)
                    requests = starts.masked_fill(slots[: len(positions)] < 0, -1)
                else:
                    requests = torch.empty_like(positions, dtype=torch.int32)
                    starts = torch.empty_like(requests)
                    _request_rows(self.cache_names[0], requests, starts)

                def paged_visit(i, p):
                    layer = self.layers[i]
                    return PagedVisitCache(
                        layer.attn.cache_layers[p],
                        layer.conv_states[p],
                        positions,
                        requests,
                        starts,
                        full,
                    )

                return self._run_visits(inputs_embeds, paged_visit, 0)

            requests = []
            indices = torch.empty(
                (len(inputs_embeds), self.cfg["sconv_kernel_size"]), device=inputs_embeds.device, dtype=torch.long
            )
            _refresh_requests(self.cache_names, requests, indices)

            def graph_cache(i, p):
                layer = self.layers[i]
                return GraphVisitCache(layer.attn.cache_layers[p], layer.conv_states[p], requests, indices, positions)

            return self._run_visits(inputs_embeds, graph_cache, 0)
        meta = context.attn_metadata
        first = self.layers[0].attn.cache_layers[0]
        md = meta.get(first.layer_name) if meta else None
        mappings = [meta[name].slot_mapping for name in self.cache_names] if md is not None else []
        boundaries = md.actual_seq_lengths_q if md is not None else [len(inputs_embeds)]
        outputs = []
        start = 0
        for request, end in enumerate(boundaries):
            if md is not None:
                end = min(end, md.num_actual_tokens)
            if end <= start:
                continue
            offset = md.seq_lens_list[request] - (end - start) if md else 0

            indices = request_write_indices(mappings, start, end) if mappings else {}

            def visit_cache(i, p, request=request, indices=indices, offset=offset):
                layer = self.layers[i]
                owner, state = layer.attn.cache_layers[p], layer.conv_states[p]
                attn_md = meta[owner.layer_name] if md else None
                conv_md = meta[state.prefix] if md else None
                return SplitVisitCache(owner, attn_md, state, conv_md, request, indices, offset)

            outputs.append(self._run_visits(inputs_embeds[start:end], visit_cache, offset))
            start = end
        if start < len(inputs_embeds):
            outputs.append(inputs_embeds.new_zeros((len(inputs_embeds) - start, self.cfg["hidden_size"])))
        return torch.cat(outputs)


class AscendInkling2LoopForConditionalGeneration(AscendInkling2ForConditionalGeneration):
    model_cls = AscendInkling2LoopModel
