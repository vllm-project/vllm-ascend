# SPDX-License-Identifier: Apache-2.0
from itertools import accumulate

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.models.mistral.mistral5.nvidia.gdp import (  # type: ignore[import-not-found]
    MistralGDPAttention,
    _expand_householder_updates,
    gated_delta_net_decode,
)

from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule
from vllm_ascend.ops.triton.mamba.causal_conv1d import causal_conv1d_update_varlen

from .gdp_metadata import NanoGDPBackend
from .ops import batch_causal_conv
from .sparse import NanoIndexer, NanoSparseAttention, NanoSparseBackend, sparse_mqa


class NanoGDP(MistralGDPAttention):
    def get_attn_backend(self):
        return NanoGDPBackend

    def _register_jit_warmup(self, vllm_config):
        # The upstream warmup targets the CUDA layer-norm kernel.
        return

    def get_kv_cache_spec(self, vllm_config):
        from vllm.model_executor.layers.mamba.mamba_utils import create_conv_temporal_state_spec

        # GDP has three K and V updates per Q. Standard GDN assumes Q and K are equal.
        spec = MambaBase.get_kv_cache_spec(self, vllm_config)
        return create_conv_temporal_state_spec(
            spec, {"q": self.q_dim // self.tp_size, "k": self.k_dim // self.tp_size, "v": self.v_dim // self.tp_size}
        )

    def _prefill(self, q, k, v, decay, beta, initial_state, step_offsets, step_chunks):
        q, k, v, decay, beta = _expand_householder_updates(q, k, v, decay, beta)
        # The arch22 chunk_fwd_o_vllm scheduler uses V // 128 tiles, so V=64 schedules no work.
        # Extra value channels evolve independently. Keep cache storage at V=64.
        value_dim = v.size(-1)
        if value_dim == 64 and k.size(-1) == 128:
            v = torch.nn.functional.pad(v, (0, 64))
            initial_state = torch.nn.functional.pad(initial_state, (0, 0, 0, 64))
        output, state = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=decay,
            beta=beta,
            initial_state=initial_state.transpose(-1, -2).contiguous(),
            output_final_state=True,
            cu_seqlens=step_offsets,
            prebuilt_meta=step_chunks,
            use_qk_l2norm_in_kernel=True,
        )
        output = output[0, self.num_householder - 1 :: self.num_householder, :, :value_dim]
        return output, state[..., :value_dim].transpose(-1, -2)

    def _project(self, hidden_states, qkv_gate_input=None):
        projected, _ = self.wqkv_gate(hidden_states if qkv_gate_input is None else qkv_gate_input)
        mixed, gate = projected.split(
            [(self.q_dim + self.k_dim + self.v_dim) // self.tp_size, self.output_dim // self.tp_size], dim=-1
        )
        decay_beta, _ = self.w_decay_beta(hidden_states)
        decay, beta = decay_beta.split([self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1)
        decay, beta = self._gates(decay, self._beta_logits(beta))
        return mixed, gate, decay, beta

    def _profile_prefill(self, hidden_states):
        # The memory profile has no bound cache or request metadata. Use the
        # full token budget and scratch state for a batch of synthetic prefills.
        num_tokens = hidden_states.size(0)
        num_reqs = min(num_tokens, self.vllm_config.scheduler_config.max_num_seqs)
        lengths = [num_tokens]
        if num_reqs > 1:
            longest = min(self.vllm_config.model_config.max_model_len, num_tokens - num_reqs + 1)
            lengths[0] = longest
            length, extra = divmod(num_tokens - longest, num_reqs - 1)
            lengths.extend(length + (i < extra) for i in range(num_reqs - 1))
        offsets = tuple(accumulate(lengths, initial=0))
        steps_cpu = torch.tensor(offsets, device="cpu", dtype=torch.int32) * self.num_householder
        step_chunks = _build_non_spec_chunked_prefill_metadata(self, steps_cpu, hidden_states.device)
        step_offsets = steps_cpu.to(hidden_states.device)
        mixed, gate, decay, beta = self._project(hidden_states)
        weight = self.conv1d.weight
        conv_dtype, state_dtype = self.get_state_dtype()
        history = mixed.new_zeros((num_reqs, mixed.size(1), weight.size(1) - 1), dtype=conv_dtype)
        state = mixed.new_zeros((num_reqs, self.local_v_heads, self.head_v_dim, self.head_k_dim), dtype=state_dtype)
        q, k, v = self._split_qkv(batch_causal_conv(mixed, history, weight, offsets))
        output, _ = self._prefill(q, k, v, decay, beta, state, step_offsets, step_chunks)
        output, _ = self.o_proj(self.o_norm(output.flatten(1), gate))
        return output

    def forward(self, positions, hidden_states, *, qkv_gate_input=None):
        metadata = self._metadata()
        if metadata is None:
            if get_forward_context().attn_metadata is not None:
                raise RuntimeError(f"Missing GDP attention metadata for {self.prefix}")
            return self._profile_prefill(hidden_states) if hidden_states.size(0) else torch.zeros_like(hidden_states)

        num_decodes = metadata.num_decodes
        if metadata.num_decode_tokens != num_decodes:
            raise ValueError("Nano GDP expects one token per decode request")
        if not metadata.num_actual_tokens:
            return torch.zeros_like(hidden_states)
        offsets = metadata.non_spec_query_start_loc
        slots = metadata.non_spec_state_indices_tensor[: offsets.numel() - 1]
        num_tokens = metadata.num_actual_tokens
        if qkv_gate_input is not None:
            qkv_gate_input = qkv_gate_input[:num_tokens]
        mixed, gate, decay, beta = self._project(hidden_states[:num_tokens], qkv_gate_input)

        conv_cache, weight = self._conv_state_and_weight()
        state_cache = self.kv_cache[1]
        output = mixed.new_empty(num_tokens, self.local_v_heads, self.head_v_dim)
        if num_decodes:
            # Decodes update their slots in place; null-block graph padding is skipped.
            rows = slice(0, num_decodes)
            decode_offsets = offsets[: num_decodes + 1]
            filtered = causal_conv1d_update_varlen(
                mixed[rows],
                conv_cache.transpose(1, 2),
                weight.T,
                conv_state_indices=slots[rows],
                num_accepted_tokens=decode_offsets.new_ones(num_decodes),
                query_start_loc=decode_offsets,
                max_query_len=1,
                activation="silu",
            )
            q, k, v = self._split_qkv(filtered)
            output[rows] = gated_delta_net_decode(
                q, k, v, decay[rows], beta[rows], state_cache, slots[rows, None], decode_offsets
            )
        if metadata.num_prefills:
            rows = slice(num_decodes, None)
            prefill_slots = slots[num_decodes:].long()
            history = conv_cache.index_select(0, prefill_slots)
            state = state_cache.index_select(0, prefill_slots)
            # Recycled slots can contain a previous request, even for one-token prompts.
            fresh = positions.index_select(0, offsets[num_decodes:-1].long()) == 0
            history.masked_fill_(fresh[:, None, None], 0)
            state.masked_fill_(fresh[:, None, None, None], 0)
            prefill = metadata.non_spec_prefill_metadata
            filtered = batch_causal_conv(mixed[rows], history, weight, prefill.chunk.cu_seqlens_host)
            q, k, v = self._split_qkv(filtered)
            output[rows], state = self._prefill(
                q, k, v, decay[rows], beta[rows], state, prefill.step_offsets, prefill.step_chunks
            )
            conv_cache.index_copy_(0, prefill_slots, history)
            state_cache.index_copy_(0, prefill_slots, state)
        output, _ = self.o_proj(self.o_norm(output.flatten(1), gate))
        padding = hidden_states.size(0) - num_tokens
        if padding:
            output = torch.nn.functional.pad(output, (0, 0, 0, padding))
        return output


class NanoMQA(nn.Module):
    def __init__(self, vllm_config, prefix, sparse, has_indexer):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        if sparse and not has_indexer:
            raise ValueError("Nano requires a dedicated indexer for each MQA layer")
        self.indexer = NanoIndexer(vllm_config, f"{prefix}.indexer") if sparse else None
        dim = config.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=f"{prefix}.qkv_proj",
        )
        kv_size = self.qkv_proj.num_kv_heads * dim
        self.sizes = (self.qkv_proj.num_heads * dim, kv_size, kv_size)
        attention_cls = NanoSparseAttention if sparse else Attention
        self.attn = attention_cls(
            self.qkv_proj.num_heads,
            2 * dim if sparse else dim,
            dim**-0.5,
            head_size_v=config.index_head_dim if sparse else dim,
            attn_backend=NanoSparseBackend if sparse else None,
            num_kv_heads=self.qkv_proj.num_kv_heads,
            cache_config=vllm_config.cache_config,
            prefix=f"{prefix}.attn",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * dim,
            config.hidden_size,
            bias=False,
            reduce_results=True,
            prefix=f"{prefix}.o_proj",
        )

    def forward(self, hidden_states, *, normed_hidden_states=None):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split(self.sizes, dim=-1)
        if self.indexer is None:
            result = self.attn(q, k, v)
        else:
            x = hidden_states if normed_hidden_states is None else normed_hidden_states
            result = sparse_mqa(self.attn, self.indexer, x, q, k, v)
        output, _ = self.o_proj(result)
        return output
