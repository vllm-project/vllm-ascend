# SPDX-License-Identifier: Apache-2.0
"""Eager Ascend operations for the upstream looped decoder."""

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property, wraps
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.v1.attention.backend import AttentionMetadataBuilder

from vllm_ascend.device.device_op import DeviceOperator

from .paged import write_kv

_paged_decode = DeviceOperator.get_inkling2_paged_decode()
_host_metadata = ContextVar("mistral_host_metadata", default=None)


def host_indices(tensor):
    cache = _host_metadata.get()
    if cache is None:
        return tensor.tolist()
    key = (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype)
    if key not in cache:
        # Keep the view alive to prevent the allocator reusing its address
        # for a different tensor within this forward.
        cache[key] = tensor, tensor.tolist()
    return cache[key][1]


@contextmanager
def host_metadata_scope():
    prior = _host_metadata.set({})
    try:
        yield
    finally:
        _host_metadata.reset(prior)


def reuse_host_metadata(forward):
    @wraps(forward)
    def run(*args, **kwargs):
        with host_metadata_scope():
            return forward(*args, **kwargs)

    return run


def rms(x, weight=None, eps=1e-6, out_dtype=None):
    work = x.float()
    work = work * torch.rsqrt(work.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        work = work * weight.float()
    return work.to(out_dtype or x.dtype)


def pair_rms(dest, message):
    return torch.cat((rms(dest), rms(message)), -1).bfloat16()


def blend_rms(dest, message, gain_forget, weight, eps):
    gain, forget = gain_forget.chunk(2, -1)
    mixed = (1 - forget.tanh()) * dest + gain.tanh() * message
    return rms(mixed, weight[:, None], eps, torch.bfloat16)


def attn_res(stack, last, addend, queries, norm_weight, norm_eps, normalize, eps=1e-6):
    tail = last.float()
    if addend is not None:
        tail = tail + addend.float()
    values = torch.cat((stack.float(), tail.unsqueeze(0)))
    scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    normal = values * scale
    probs = torch.einsum("ntd,qd->qtn", normal, queries).softmax(-1)
    mixed = torch.einsum("qtn,ntd->qtd", probs, normal if normalize else values)
    if norm_weight is None:
        return mixed
    return rms(mixed, norm_weight[:, None], norm_eps, last.dtype)


def linear_groups(x, weight, out_dtype=torch.float32):
    chunks = zip(x.split(1024, dim=-1), weight.split(1024, dim=-1))
    products = (F.linear(a.float(), b.float()) for a, b in chunks)
    result = next(products)
    for product in products:
        result = result + product
    return result.to(out_dtype)


def linear(x, weight, out=None):
    result = F.linear(x, weight)
    return result if out is None else out.copy_(result)


def conv_mix_with_int64(conv_mix, x, weights, cache, positions, blocks, seq, slots, *args, **kwargs):
    return conv_mix(x, weights, cache, positions.long(), blocks, seq, slots.long(), *args, **kwargs)


def write_cache(cache, slots, values):
    """Write contiguous token runs into the packed cache's block/token axes."""
    block_size = cache.shape[1]
    if isinstance(slots, torch.Tensor):
        slots = host_indices(slots)
    begin = 0
    while begin < len(slots):
        slot = slots[begin]
        if slot < 0:
            begin += 1
            continue
        block, offset = divmod(slot, block_size)
        end = begin + 1
        while end < len(slots) and slots[end] == slot + end - begin and offset + end - begin < block_size:
            end += 1
        cache[block, offset : offset + end - begin].copy_(values[begin:end])
        begin = end


def short_conv(
    x, weight, cache, pos, blocks, seq, slots, starts, offset, width, addend=None, residual=None, out=None, dynamic=None
):
    heads, block_size = cache.shape[1:3]
    kernel = weight.shape[1] if dynamic is None else weight.shape[0]
    stream = cache[..., offset : offset + width]
    values = x.reshape(-1, heads, width)
    positions, requests, slot_ids, first_rows = (host_indices(tensor) for tensor in (pos, seq, slots, starts))
    block_table = None
    result = values.float()
    for lag in range(kernel):
        previous = torch.zeros_like(values)
        if lag < len(positions):
            previous[lag:].copy_(values.narrow(0, 0, len(positions) - lag))
        for row, (position, request, slot, first) in enumerate(zip(positions, requests, slot_ids, first_rows)):
            if slot < 0 or position < lag:
                previous[row].zero_()
            elif row - lag < first:
                if block_table is None:
                    block_table = host_indices(blocks)
                logical, token = divmod(position - lag, block_size)
                previous[row].copy_(stream[block_table[request][logical], :, token])
        if dynamic is None:
            tap = weight[:, kernel - 1 - lag].reshape(heads, width).float()
        else:
            tap = (
                weight[lag].reshape(heads, width).float() + dynamic.reshape(-1, heads, kernel)[:, :, lag, None].float()
            )
        result = result + previous.float() * tap
    write_cache(stream.transpose(1, 2), slot_ids, values)
    result = (result.reshape_as(x) * (kernel * (2 if dynamic is not None else 1) + 1) ** -0.5).to(x.dtype)
    if addend is not None:
        extra = addend.float()
        if residual is not None:
            extra = residual.float() + extra
        result = (extra + result.float()).to(result.dtype)
    return result if out is None else out.copy_(result)


def clipped(x, scale, limit, eps, tau=None):
    z = x.float()
    if scale is not None:
        z = z * scale.float()
    z = (z * (limit / (z.norm(dim=-1, keepdim=True) + eps)).clamp_max(1)).to(x.dtype)
    return z if tau is None else (z.float() * tau[:, None, None]).to(x.dtype)


class MetadataBuilder(AttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.has_speculation = vllm_config.speculative_config is not None

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        common = common_attn_metadata
        return AttentionMetadata(
            starts=common.query_start_loc_cpu.tolist(),
            upper_bound=common.seq_lens_cpu_upper_bound.tolist(),
            exact_lengths=common.seq_lens if self.has_speculation else None,
            blocks=common.block_table_tensor,
            slots=common.slot_mapping,
        )


class AttentionMetadata(SimpleNamespace):
    @cached_property
    def lengths(self):
        # Paged verification masks by token position on the device. Only
        # the torch fallback and draft need exact host lengths after rejection.
        if self.exact_lengths is None:
            return self.upper_bound
        return self.exact_lengths.tolist()


def conv_metadata_build(self, common_prefix_len, common_attn_metadata, fast_build=False):
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata

    common = common_attn_metadata
    starts = common.query_start_loc.to(torch.int32)
    rows = torch.arange(common.slot_mapping.numel(), device=starts.device)
    request = torch.searchsorted(starts[1:], rows, right=True).clamp_max(common.num_reqs - 1)
    return InklingSconvMetadata(common.block_table_tensor, common.slot_mapping, request.int(), starts[request].int())


def attention(self, positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output, pass_idx=0):
    from vllm.forward_context import get_forward_context
    from vllm.models.inkling2.nvidia.sconv import conv_metadata

    name, cache = self._pass_cache(pass_idx)
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict) or not cache.numel():
        output.zero_()
        return
    md = metadata[name]
    owner = self.conv_states[pass_idx]
    conv = conv_metadata(owner)
    result = []
    for i, (x, layer, dynamic) in enumerate(((k, self.k_sconv, k_dynamic), (v, self.v_sconv, v_dynamic))):
        offset, width = owner.stream_ranges[i]
        x = short_conv(
            x,
            layer.conv_weight,
            owner.kv_cache,
            positions,
            conv.block_table,
            conv.seq_idx,
            conv.slot_mapping,
            conv.query_start,
            offset,
            width,
            dynamic=dynamic,
        )
        result.append(x.view(-1, self.num_kv_heads, self.head_dim))
    k, v = result
    k = clipped(k, None, self.qk_clip, self.eps)
    v = rms(v, eps=self.eps)
    if self.is_local:
        tau = None
    q = clipped(q.reshape(-1, self.num_heads, self.head_dim), self.q_scale, self.qk_clip, self.eps, tau)
    r = clipped(r.reshape(-1, self.num_heads, self.d_rel), self.r_scale, self.rel_clip, self.eps, tau)
    rel = r @ self.rel_logits_proj
    kc, vc = self._split_kv_cache(cache)
    slots = md.slots[: q.shape[0]]
    block_size = kc.shape[1]
    write_kv(k, v, kc, vc, slots)
    window = self.sliding_window if self.is_local else 0
    context = max(md.upper_bound, default=0)
    if (
        _paged_decode is not None
        and q.shape[0] <= 16
        and self.head_dim == 128
        and 0 < (min(context, window) if window else context) <= 8192
        and all(end - start <= 8 for start, end in zip(md.starts, md.starts[1:]))
    ):
        _paged_decode(
            q,
            rel,
            gate,
            sinks,
            kc,
            vc,
            positions,
            slots,
            conv.seq_idx,
            md.blocks,
            context,
            window,
            self.scaling,
            output,
        )
        return
    repeats = self.num_heads // self.num_kv_heads
    for req, (start, end) in enumerate(zip(md.starts, md.starts[1:])):
        if start == end:
            continue
        length = md.lengths[req]
        first_key = max(0, length - (end - start) - self.sliding_window + 1) if self.is_local else 0
        first_page = first_key // block_size
        last_page = (length + block_size - 1) // block_size
        page_start = first_page * block_size
        key_positions = torch.arange(page_start, length, device=q.device)
        pages = md.blocks[req, first_page:last_page].long()
        keys, values = (
            tensor.index_select(0, pages).flatten(0, 1)[: length - page_start].float() for tensor in (kc, vc)
        )
        # Limit each FP32 score tensor to 256 MiB even for a long prefill.
        query_tile = max(1, (64 * 1024**2) // (self.num_heads * (length - page_start)))
        for begin in range(start, end, query_tile):
            finish = min(begin + query_tile, end)
            dist = positions[begin:finish, None] - key_positions
            indices = dist.clamp(0, self.rel_extent - 1).long().expand(self.num_heads, -1, -1)
            relative = rel[begin:finish].float().transpose(0, 1).gather(2, indices)
            relative.masked_fill_((dist < 0) | (dist >= self.rel_extent), 0)
            query = q[begin:finish].float().unflatten(1, (self.num_kv_heads, repeats))
            scores = torch.einsum("qgrd,kgd->grqk", query, keys).flatten(0, 1)
            scores.mul_(self.scaling).add_(relative)
            mask = dist < 0
            if self.is_local:
                mask = mask | (dist >= self.sliding_window)
            scores.masked_fill_(mask, float("-inf"))
            probs = scores.softmax(-1).unflatten(0, (self.num_kv_heads, repeats))
            mixed = torch.einsum("grqk,kgd->qgrd", probs, values).flatten(1)
            multiplier = (scores.logsumexp(-1).T - sinks[begin:finish].float()).sigmoid()
            output[begin:finish].copy_(
                mixed * multiplier.repeat_interleave(self.head_dim, -1) * gate[begin:finish].float().sigmoid()
            )


def experts_after_load(self):
    lookup = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    for name, (rows, cols) in zip(("w13", "w2"), self.shapes):
        packed = getattr(self, f"{name}_weight")
        scales = getattr(self, f"{name}_weight_scale")
        decoded = torch.empty((self.num_experts, rows, cols), dtype=torch.bfloat16, device=packed.device)
        outer, denom = self.scales(name)
        if self.nvfp4:
            outer = outer.cpu() / denom.cpu()
        for start in range(0, self.num_experts, 8):
            group = slice(start, start + 8)
            weight, scale = packed[group].cpu(), scales[group].cpu()
            if self.nvfp4:
                values = torch.stack((lookup[(weight & 15).long()], lookup[(weight >> 4).long()]), -1).flatten(-2)
                values = values.unflatten(-1, (-1, 16)) * scale.float().unsqueeze(-1)
                values = values.flatten(-2) * outer[group, None, None]
            else:
                values = weight.float().unflatten(-1, (-1, 32)) * (scale.float() - 127).exp2().unsqueeze(-1)
                values = values.flatten(-2)
            decoded[group].copy_(values.to(torch.bfloat16))
        setattr(self, f"{name}_weight", nn.Parameter(decoded, requires_grad=False))
        scales.data = scales.data.new_empty(0)


def moe_forward(self, x, reduce=True, push=None, lora=None, pass_idx=0):
    assert reduce and push is None and lora is None
    gate, experts = self.gate, self.experts
    logits = linear_groups(x, gate.weight)
    ids = (logits.sigmoid() + gate.bias).topk(gate.topk, dim=-1).indices
    weights = F.logsigmoid(logits.gather(1, ids)).softmax(-1) * gate.route_scale
    output = torch.zeros_like(x, dtype=torch.float32)
    first = experts.ep_rank * experts.num_experts
    routes = defaultdict(lambda: ([], []))
    for token, row in enumerate(ids.tolist()):
        for slot, expert in enumerate(row):
            local = expert - first
            if 0 <= local < experts.num_experts:
                routes[local][0].append(token)
                routes[local][1].append(slot)
    for expert, (tokens, slots) in routes.items():
        tokens = torch.tensor(tokens, device=x.device, dtype=torch.long)
        slots = torch.tensor(slots, device=x.device, dtype=torch.long)
        gate_up = F.linear(x[tokens], experts.w13_weight[expert]).float()
        g, u = gate_up[:, 0::2], gate_up[:, 1::2]
        hidden = experts.gate_cap * (g / experts.gate_cap).tanh() * g.sigmoid()
        hidden = hidden * experts.up_cap * (u / experts.up_cap).tanh()
        hidden = (hidden * weights[tokens, slots, None]).bfloat16()
        down = F.linear(hidden, experts.w2_weight[expert])
        output.index_add_(0, tokens, down.float())
    return tensor_model_parallel_all_reduce(output.bfloat16())


def loop_blend(self, streams, dest, message, norm_weight, norm_eps):
    pair = pair_rms(dest, message)
    hidden = torch.bmm(pair, self.controller_down[streams].transpose(1, 2))
    gain_forget = torch.bmm(hidden.float(), self.controller_gain_forget[streams].float().transpose(1, 2))
    return blend_rms(dest, message, gain_forget, norm_weight, norm_eps)


def install(loop):
    from functools import partial

    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadataBuilder
    from vllm.models.inkling2.nvidia import attention as attn
    from vllm.models.inkling2.nvidia import model, moe, sconv
    from vllm.models.inkling2.nvidia.ops import conv_mix

    attn.Inkling2Attention._attention = attention
    attn.Inkling2Attention.process_weights_after_loading = lambda self: None
    attn.Inkling2AttentionBackend.get_builder_cls = staticmethod(lambda: MetadataBuilder)
    attn.linear = linear
    attn.use_qkv_bmm = lambda *args: False
    InklingSconvMetadataBuilder.build = conv_metadata_build
    model.rms_norm = rms
    model.compute_log_scaling_tau = lambda pos, n, alpha: 1 + ((pos.float() + 1) / n).clamp_min(1).log() * alpha
    for module in (model, conv_mix, loop):
        module.attn_res = attn_res
    for module in (sconv, conv_mix):
        module.short_conv = short_conv
    sconv.fused_conv_mix = partial(conv_mix_with_int64, conv_mix.conv_mix)
    sconv.linear_k_groups = linear_groups
    loop.Inkling2LoopDecoderLayer.blend = loop_blend
    loop.Inkling2LoopModel.forward = reuse_host_metadata(loop.Inkling2LoopModel.forward)
    moe.Inkling2Experts.process_weights_after_loading = experts_after_load
    moe.Inkling2MoE.forward = moe_forward
