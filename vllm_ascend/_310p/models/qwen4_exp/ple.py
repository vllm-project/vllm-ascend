# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Eager PLE hash and gate for the 310P Qwen4 backend."""

import math
from functools import cached_property
from itertools import pairwise

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.config import get_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpNGramEmbedding, Qwen4ExpPLELayer
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
    PleShortConvAttentionMetadataBuilder,
)

from vllm_ascend.models.qwen4_exp.ops import grouped_gemma_rmsnorm


def ple_ngram_ids(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor | np.ndarray | None,
    ngram_context: torch.Tensor,
    layer_multipliers: torch.Tensor,
    ngram_heads_vocab_sizes: torch.Tensor,
    ngram_heads_offsets: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
    output: torch.Tensor | None = None,
    *,
    return_cpu: bool = False,
) -> torch.Tensor:
    """Compute each n-gram once per token. None denotes one token per context row."""
    tokens = input_ids.cpu().numpy().reshape(-1).astype(np.int64, copy=False)
    context = ngram_context.cpu().numpy()
    factors = layer_multipliers.cpu().numpy()
    sizes = ngram_heads_vocab_sizes.cpu().numpy()
    offsets = ngram_heads_offsets.cpu().numpy()
    result = np.empty((tokens.size, sizes.size), dtype=np.int64)
    if not len(context):
        result.fill(0)
    else:
        if query_start_loc is not None:
            starts = query_start_loc.cpu().numpy() if isinstance(query_start_loc, torch.Tensor) else query_start_loc
            positions = np.arange(tokens.size)
            request = np.searchsorted(starts[1:], positions, side="right").clip(max=len(context) - 1)
            within = positions - starts[request]

        # Signed int64 multiplication must wrap before the per-head remainder.
        value = tokens * factors[0]
        crossed = np.zeros(tokens.size, dtype=bool)
        # Write head groups as soon as their order is complete. If history
        # is shorter than configured, all remaining heads use the last hash.
        first = 0
        for shift, previous in enumerate(context.T[::-1], 1):
            if query_start_loc is not None:
                # A packed query can use earlier tokens in its own chunk only.
                col = (context.shape[1] - shift + within).clip(0, context.shape[1] - 1)
                previous = np.where(within >= shift, tokens[(positions - shift).clip(min=0)], context[request, col])
            crossed |= previous == eos_token_id
            value ^= np.where(crossed, eos_token_id, previous).astype(np.int64, copy=False) * factors[shift]
            if shift * heads_per_ngram >= sizes.size or shift == context.shape[1]:
                break
            columns = slice(first, shift * heads_per_ngram)
            np.remainder(value[:, None], sizes[columns], out=result[:, columns])
            first = columns.stop
        np.remainder(value[:, None], sizes[first:], out=result[:, first:])
        result += offsets
    ids = torch.from_numpy(result)
    if output is not None:
        output.copy_(ids)
        return output
    return ids if return_cpu else ids.to(device=input_ids.device)


def ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = value.shape[-1]
    streams = hidden.shape[-1] // width
    key_norm = grouped_gemma_rmsnorm(key, norm_key_w, eps, streams).unflatten(-1, (streams, width))
    query_norm = grouped_gemma_rmsnorm(hidden, norm_query_w, eps, streams).unflatten(-1, (streams, width))
    dtype = value.dtype
    products = (key_norm.float() * query_norm.float()).to(dtype)
    dot = products.float().sum(dim=-1).to(dtype).float() / math.sqrt(width)
    dot = dot.to(dtype).float()
    magnitude = dot.abs().clamp_min(1e-6).sqrt().to(dtype)
    gate = torch.sigmoid(dot.sign() * magnitude.float()).to(dtype)
    gated = (gate.float().unsqueeze(-1) * value.float().unsqueeze(-2)).to(dtype).flatten(-2)
    return gated, grouped_gemma_rmsnorm(gated, norm_conv_w, eps, streams)


def _ple_conv_compute(sequence, weights, dilation, dtype, *, single_token=False):
    """Channel-wise causal convolution on [T, C] or [B, T, C]."""
    history_len = (weights.shape[1] - 1) * dilation
    if single_token:
        if weights.shape[1] == 4:
            taps = torch.stack(tuple(sequence[:, i * dilation] for i in range(4)), dim=-1)
        else:
            taps = sequence[:, ::dilation, :].transpose(1, 2)
    else:
        taps = sequence.unfold(-2, history_len + 1, 1)[..., ::dilation]
    conv = (taps.float() * weights.float()).sum(dim=-1).to(dtype)
    return torch.nn.functional.silu(conv.float()).to(dtype)


def _ple_conv_residual(activated, residual, outer_residual, rows):
    if outer_residual is None:
        return activated
    return (residual[rows] + activated).to(residual.dtype) + outer_residual[rows]


def _ple_host_metadata(mode, state_indices, query_start_loc, has_initial_states, num_accepted_tokens, spec_query_len):
    count = state_indices.numel()
    speculative = mode == "spec"
    # Pack NPU metadata into one host transfer. CPU metadata is already local.
    fields = [state_indices.reshape(-1)]
    if mode != "decode":
        fields.append(query_start_loc[: count + 1])
    if has_initial_states is not None:
        fields.append(has_initial_states[:count])
    if speculative:
        fields.append(num_accepted_tokens[:count])
    if len(fields) > 1 and fields[0].device.type == "npu" and all(x.device == fields[0].device for x in fields):
        fields = torch.cat([x.reshape(-1).to(torch.int64) for x in fields]).cpu().split([x.numel() for x in fields])
    host = iter(x.cpu().tolist() for x in fields)
    slots = next(host)
    starts = list(range(count + 1)) if mode == "decode" else next(host)
    initialized = next(host) if has_initial_states is not None else [True] * count
    offsets = [min(max(n - 1, 0), spec_query_len - 1) for n in next(host)] if speculative else [0] * count
    return slots, starts, initialized, offsets


def ple_conv(
    *,
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    mode: str,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    spec_query_len: int = 1,
    **kwargs,
) -> None:
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    if mode not in ("prefill", "decode", "spec"):
        raise ValueError(f"Unexpected 310P PLE convolution mode: {mode}")
    speculative = mode == "spec"
    if speculative and state_indices.ndim == 2:
        state_indices = state_indices[:, 0]
    if mode != "decode" and query_start_loc is None:
        raise ValueError("PLE prefill and spec decode require query boundaries")
    if mode == "prefill" and has_initial_states is None:
        raise ValueError("PLE prefill requires state flags")
    if speculative and num_accepted_tokens is None:
        raise ValueError("PLE spec decode requires accepted lengths")

    slots, starts, initialized, offsets = _ple_host_metadata(
        mode, state_indices, query_start_loc, has_initial_states, num_accepted_tokens, spec_query_len
    )
    channels, kernel = conv_weights.shape
    history_size = (kernel - 1) * dilation
    required_width = history_size + (spec_query_len - 1 if speculative else 0)
    if conv_state.shape[1] < required_width or conv_state.shape[2] != channels:
        raise ValueError("Unexpected 310P PLE convolution cache layout")

    for slot, start, end, has_history, offset in zip(
        slots,
        starts[:-1],
        starts[1:],
        initialized,
        offsets,
        strict=True,
    ):
        if start == end:
            continue
        if speculative and end - start > spec_query_len:
            raise ValueError("PLE speculative query exceeds its cache capacity")
        rows = token_indices[start:end].long() if token_indices is not None else slice(start, end)
        tokens = inputs[rows]
        if slot < NULL_BLOCK_ID or (slot == NULL_BLOCK_ID and not speculative):
            activated = torch.zeros_like(tokens)
        else:
            if slot != NULL_BLOCK_ID and has_history:
                history = conv_state[slot, offset : offset + history_size]
            else:
                history = tokens.new_zeros((history_size, channels))
            sequence = torch.cat((history, tokens), dim=0)
            activated = _ple_conv_compute(sequence, conv_weights, dilation, inputs.dtype)
            if slot != NULL_BLOCK_ID and history_size:
                if speculative:
                    # Keep one rolling window per candidate acceptance length.
                    width = history_size + end - start - 1
                    conv_state[slot, :width].copy_(sequence[1 : 1 + width])
                else:
                    conv_state[slot, :history_size].copy_(sequence[-history_size:])
        residual[rows] = _ple_conv_residual(activated, residual, outer_residual, rows)


def commit_decode_history(state, state_indices, offsets, history_len):
    """Select the accepted verify window before ordinary eager decode."""
    if state_indices is None:
        raise ValueError("310P PLE decode requires state indices")
    slots = state_indices[: len(offsets)].reshape(len(offsets), -1)[:, 0].cpu().tolist()
    for slot, offset in zip(slots, offsets, strict=True):
        if slot > 0 and offset > 0:
            if history_len + offset > state.shape[1]:
                raise ValueError("310P PLE acceptance offset exceeds the state capacity")
            state[slot, :history_len].copy_(state[slot, offset : offset + history_len].clone())


def ple_graph_decode(inputs, residual, outer_residual, state, weights, dilation, metadata):
    """Decode a fixed number of target rows per request, retaining rollback history."""
    slots, initialized, offsets = metadata
    requests = slots.numel()
    tokens = inputs.reshape(requests, -1, inputs.shape[-1])
    query_len = tokens.shape[1]
    history_len = (weights.shape[1] - 1) * dilation
    cached = state.index_select(0, slots)
    if cached.shape[1] == history_len:
        history = cached
    else:
        history_idx = torch.arange(history_len, dtype=torch.int64, device=state.device) + offsets[:, None]
        history = cached.gather(1, history_idx[..., None].expand(-1, -1, cached.shape[-1]))
    history = torch.where(initialized.view(-1, 1, 1), history, 0.0)
    sequence = torch.cat((history, tokens), dim=1)
    activated = _ple_conv_compute(sequence, weights, dilation, inputs.dtype, single_token=query_len == 1).reshape_as(
        residual
    )
    new_state = sequence[:, 1 : 1 + history_len + query_len - 1]
    state[:, : new_state.shape[1]].index_copy_(0, slots, new_state.contiguous())
    residual.copy_(_ple_conv_residual(activated, residual, outer_residual, slice(None)))


class _PLEMetadataIndexFill310(TorchDispatchMode):
    """Handle the INT64 request labels used by the upstream mixed builder."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.index_fill_.int_Scalar:
            target, dim, index, value = args
            if target.device.type == "npu" and target.dtype == torch.int64:
                if index.numel():
                    labels = target.cpu()
                    labels.index_fill_(dim, index.cpu(), value)
                    target.copy_(labels)
                return target
        return func(*args, **(kwargs or {}))


class Ascend310PPLEMetadataBuilder(PleShortConvAttentionMetadataBuilder):
    def build(self, *args, **kwargs):
        # The INT64 label writes belong to the speculative metadata path.
        if not self.use_spec_decode or kwargs.get("num_decode_draft_tokens_cpu") is None:
            return super().build(*args, **kwargs)
        with _PLEMetadataIndexFill310():
            return super().build(*args, **kwargs)


class Ascend310PPLEBackend(PleShortConvAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return Ascend310PPLEMetadataBuilder


class Ascend310PNGramEmbedding(Qwen4ExpNGramEmbedding):
    def __init__(self, *args, **kwargs):
        # Device lookup would run the host hash during ACLGraph capture.
        config = get_current_vllm_config()
        if (
            not config.model_config.enforce_eager
            and config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            and not (config.engram_config and config.engram_config.cpu_offload)
        ):
            raise ValueError("310P Qwen4 PLE with Decode ACLGraph requires engram_config.cpu_offload=True")
        super().__init__(*args, **kwargs)

    @cached_property
    def hash_constants_cpu(self):
        constants = tuple(
            value.to("cpu", copy=True)
            for value in (self.layer_multipliers, self.ngram_heads_vocab_sizes, self.ngram_heads_offsets)
        )

        # Validate together after streaming load, before the first host
        # lookup. Individual checkpoint keys can arrive in any order.
        factors, sizes, offsets = constants
        checkpoint = getattr(self.ngram_embedding, "_cpu_checkpoint", None)
        if checkpoint is not None and not torch.compiler.is_compiling():
            self._validate_layout(factors, sizes, offsets, self.heads_per_ngram, checkpoint.rows)
        return constants

    @staticmethod
    def _validate_layout(factors, sizes, offsets, heads_per_ngram, rows):
        heads = (factors.numel() - 1) * heads_per_ngram
        if heads <= 0 or sizes.numel() != heads or offsets.numel() != heads:
            raise ValueError("PLE hash constants do not match the n-gram head count")
        # Python integers avoid wrapping corrupt int64 offsets.
        end = 0
        for head, (size, start) in enumerate(zip(sizes.tolist(), offsets.tolist(), strict=True)):
            if size <= 0 or start != end or start + size > rows:
                raise ValueError(f"PLE invalid vocabulary interval at head {head} for {rows} checkpoint rows")
            end = start + size

    _hash_buffers = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")

    @classmethod
    def _validate_hash_buffer(cls, name, tensor):
        # Casting rounded BF16 constants back to long cannot restore the low bits.
        if name not in cls._hash_buffers:
            return
        if tensor.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"PLE {name} requires an integer checkpoint tensor (int64 or int32), got {tensor.dtype}")

        # Qwen4 generates positive odd multipliers. A lossy checkpoint may
        # already have been cast back to integers before reaching this loader.
        if tensor.ndim != 1 or not tensor.numel():
            raise ValueError(f"PLE {name} must be a non-empty vector")
        values = tensor.detach().cpu().tolist()
        if name == "layer_multipliers" and any(v <= 0 or v % 2 == 0 for v in values):
            raise ValueError(f"PLE {name} must contain positive odd integers")
        if name == "ngram_heads_vocab_sizes" and min(values) <= 0:
            raise ValueError(f"PLE {name} must contain positive sizes")
        if name == "ngram_heads_offsets" and (values[0] != 0 or any(a >= b for a, b in pairwise(values))):
            raise ValueError(f"PLE {name} must start at zero and increase strictly")

    def _record_hash_keys(self, keys):
        seen = self.__dict__.setdefault("_loaded_hash_keys", set())
        seen.update(set(self._hash_buffers).intersection(keys))
        if len(seen) == len(self._hash_buffers):
            _ = self.hash_constants_cpu

    def load_weights(self, weights):
        def checked_weights():
            for name, value in weights:
                self._validate_hash_buffer(name, value)
                yield name, value

        self.__dict__.pop("hash_constants_cpu", None)
        loaded = super().load_weights(checked_weights())
        self._record_hash_keys(loaded)
        return loaded

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in self._hash_buffers:
            if prefix + name in state_dict:
                self._validate_hash_buffer(name, state_dict[prefix + name])
        self.__dict__.pop("hash_constants_cpu", None)
        result = super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._record_hash_keys(name for name in self._hash_buffers if prefix + name in state_dict)
        return result

    def forward(self, input_ids, query_start_loc, ngram_context):
        embedding = self.ngram_embedding
        if getattr(embedding, "use_310p_graph_rows", False):
            if embedding.etp_data_parallel_size != 1:
                raise RuntimeError("310P PLE graph rows require a DP-local embedding table")
            rows = embedding.graph_rows_310p[: input_ids.numel()]
        else:
            from .ple_embedding import Ascend310PPLEHostEmbedding

            if not isinstance(embedding, Ascend310PPLEHostEmbedding) or embedding.etp_data_parallel_size != 1:
                return super().forward(input_ids, query_start_loc, ngram_context)
            # Keep IDs on the host from hashing through local lookup. Only the
            # resulting local embeddings need to reach the device for ETP.
            ids = ple_ngram_ids(
                input_ids,
                query_start_loc,
                ngram_context,
                *self.hash_constants_cpu,
                self.eos_token_id,
                self.heads_per_ngram,
                return_cpu=True,
            )
            rows = embedding.lookup_host_rows(ids).to(input_ids.device)
        if embedding.reduce_results:
            rows = embedding._reduce_etp_embeddings(rows)
        output = rows.flatten(-2)
        return self._sp_shard_embeddings(output) if self.use_sequence_parallel else output


class Ascend310PPLELayer(Qwen4ExpPLELayer):
    def get_cache_checkpoint_alignment(self) -> None:
        # Internal prefill export needs Triton. Keep ordinary prefix hits.
        return None

    def get_attn_backend(self):
        return Ascend310PPLEBackend


_ple_npu_lib = None


def register_ple_ops(upstream):
    global _ple_npu_lib
    if _ple_npu_lib is not None:
        return
    from vllm.forward_context import get_forward_context

    def ngram_ids(input_ids, query_start_loc, ngram_context, output, layer_name):
        layer = get_forward_context().no_compile_layers[layer_name]
        if not getattr(layer.ple_embedding.ngram_embedding, "use_310p_graph_rows", False):
            upstream.qwen4_exp_amd_ple_ngram_ids(input_ids, query_start_loc, ngram_context, output, layer_name)

    from .ple_embedding import register_310p_ple_embedding

    register_310p_ple_embedding()
    upstream.ple_conv = ple_conv
    upstream.ple_ngram_ids = ple_ngram_ids
    upstream.ple_gate = ple_gate
    upstream.Qwen4ExpNGramEmbedding = Ascend310PNGramEmbedding
    _ple_npu_lib = torch.library.Library("vllm", "IMPL", "PrivateUse1")
    _ple_npu_lib.impl("qwen4_exp_ple_gate", ple_gate)
    _ple_npu_lib.impl("qwen4_exp_amd_ple_ngram_ids", ngram_ids)


def prepare_ple_decode(
    layer_attn_metadata, inputs, residual, outer_residual, conv_state, conv_weights, dilation, history_length
) -> bool:
    graph_inputs = getattr(layer_attn_metadata, "ple_310_graph_inputs", None)
    if graph_inputs is not None:
        ple_graph_decode(
            inputs,
            residual,
            outer_residual,
            conv_state,
            conv_weights,
            dilation,
            graph_inputs,
        )
        return True
    decode_offsets = getattr(layer_attn_metadata, "ple_310_decode_offsets", None)
    if decode_offsets is not None:
        commit_decode_history(
            conv_state,
            layer_attn_metadata.state_indices_tensor_d,
            decode_offsets,
            history_length,
        )
    return False


def prepare_ple_decode_offsets(metadata, accepted, scheduled):
    # A width-one row after verification reads the accepted history window.
    offsets = [max(0, int(count) - 1) for count in accepted[scheduled == 1]]
    if any(offsets):
        for item in metadata.values():
            if isinstance(item, PleShortConvAttentionMetadata) and item.num_decodes:
                item.ple_310_decode_offsets = offsets[: item.num_decodes]


def prepare_ple_graph_inputs(metadata, batch, buffers, query_len, capture, padding_base, *, capacity, device):
    tokens = batch.num_tokens_after_padding
    rows = batch.num_reqs_after_padding
    if rows == 0 or tokens % rows or not 1 <= tokens // rows <= query_len:
        raise ValueError("310P Qwen4 Decode ACLGraph requires uniform query widths")
    if not capture and not getattr(batch, "is_dummy", False) and hasattr(batch, "num_scheduled_tokens"):
        scheduled = batch.num_scheduled_tokens[: batch.num_reqs]
        if len(scheduled) != batch.num_reqs or np.any(np.asarray(scheduled) != tokens // rows):
            raise ValueError("310P Qwen4 Decode ACLGraph requires uniform query widths")
    for name, item in metadata.items():
        if not isinstance(item, PleShortConvAttentionMetadata):
            continue
        # Multiple PLE groups can have different physical pages. Keep the
        # backing stable per layer across capture and replay, independent of order.
        if name not in buffers:
            buffers[name] = tuple(
                torch.empty(capacity, device=device, dtype=dtype) for dtype in (torch.long, torch.bool, torch.long)
            )
        ple_inputs = tuple(t[:rows] for t in buffers[name])
        conv_slot, initial, accepted_offset = ple_inputs
        conv_slot.zero_()
        initial.zero_()
        accepted_offset.zero_()
        if not capture:
            if item.spec_state_indices_tensor is not None:
                states = item.spec_state_indices_tensor[:rows].reshape(-1)
                accepted = item.num_accepted_tokens[:rows]
                accepted_offset[: accepted.numel()].copy_((accepted - 1).clamp(0, query_len - 1))
                initial[: states.numel()].fill_(True)
            else:
                states = item.state_indices_tensor[:rows].reshape(-1)
                flags = item.has_initial_states_d
                if flags is None:
                    initial[: states.numel()].fill_(True)
                else:
                    initial[: min(rows, flags.numel())].copy_(flags[:rows])
            conv_slot[: states.numel()].copy_(states.clamp_min(0))
            initial.logical_and_(conv_slot > 0)
            if padding_base is not None and batch.num_reqs < rows:
                initial[batch.num_reqs :].zero_()
                torch.arange(padding_base, padding_base + rows - batch.num_reqs, out=conv_slot[batch.num_reqs :])
        item.ple_310_graph_inputs = ple_inputs
