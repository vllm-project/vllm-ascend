# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.models.mistral.mistral_large5.nvidia.gdp import (  # type: ignore[import-not-found]
    MistralGDPAttention,
    _expand_householder_updates,
)

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
    _build_non_spec_chunked_prefill_metadata,
)
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule

from .ops import batch_causal_conv, gdp_decode


class NanoGDPMetadataBuilder(AscendGDNAttentionMetadataBuilder):
    # Only the expanded recurrence needs device chunk tables. Convolution
    # consumes the ordinary builder's host offsets in real tokens.
    build_device_chunk_metadata = False

    def _attach_non_spec_prefill_metadata(self, attn_metadata, chunk_metadata, non_spec_cache_indices):
        super()._attach_non_spec_prefill_metadata(attn_metadata, chunk_metadata, non_spec_cache_indices)
        if attn_metadata.num_prefills:
            steps = self.vllm_config.model_config.hf_text_config.linear_num_householder
            offsets = torch.tensor(chunk_metadata.cu_seqlens_host, device="cpu", dtype=torch.int32) * steps
            device = attn_metadata.prefill_query_start_loc.device
            attn_metadata.gdp_cu_seqlens = attn_metadata.prefill_query_start_loc * steps
            attn_metadata.gdp_chunk = _build_non_spec_chunked_prefill_metadata(self, offsets, device)
        return attn_metadata


class NanoGDPBackend(AscendGDNAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return NanoGDPMetadataBuilder


class NanoGDP(MistralGDPAttention):
    def get_attn_backend(self):
        return NanoGDPBackend

    def _register_jit_warmup(self, vllm_config):
        # The upstream warmup targets the CUDA layer-norm kernel.
        return

    def get_kv_cache_spec(self, vllm_config):
        # This component API ships with the vLLM revision that supports ML5.
        from vllm.model_executor.layers.mamba.mamba_utils import create_conv_temporal_state_spec

        # GDP has three K and V updates per Q. Standard GDN assumes Q and K are equal.
        spec = MambaBase.get_kv_cache_spec(self, vllm_config)
        return create_conv_temporal_state_spec(
            spec, {"q": self.q_dim // self.tp_size, "k": self.k_dim // self.tp_size, "v": self.v_dim // self.tp_size}
        )

    def _prefill(self, q, k, v, decay, beta, initial_state, metadata):
        q, k, v, decay, beta = _expand_householder_updates(q, k, v, decay, beta)
        output, state = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=decay,
            beta=beta,
            initial_state=initial_state.transpose(-1, -2).contiguous(),
            output_final_state=True,
            cu_seqlens=metadata.gdp_cu_seqlens,
            prebuilt_meta=metadata.gdp_chunk,
            use_qk_l2norm_in_kernel=True,
        )
        return output[0, self.num_householder - 1 :: self.num_householder], state.transpose(-1, -2)

    def forward(self, positions, hidden_states):
        metadata = self._metadata()
        if metadata is None:
            if get_forward_context().attn_metadata is not None:
                raise RuntimeError(f"Missing GDP attention metadata for {self.prefix}")
            # Memory profiling runs before the worker has bound the state cache.
            return torch.zeros_like(hidden_states)

        num_decodes = metadata.num_decodes
        if metadata.num_decode_tokens != num_decodes:
            raise ValueError("Nano GDP expects one token per decode request")
        if not metadata.num_actual_tokens:
            return torch.zeros_like(hidden_states)
        offsets = metadata.non_spec_query_start_loc
        slots = metadata.non_spec_state_indices_tensor[: offsets.numel() - 1].long()
        num_tokens = metadata.num_actual_tokens
        projected, _ = self.wqkv_gate(hidden_states[:num_tokens])
        mixed, gate = projected.split(
            [(self.q_dim + self.k_dim + self.v_dim) // self.tp_size, self.output_dim // self.tp_size], dim=-1
        )
        decay_beta, _ = self.w_decay_beta(hidden_states[:num_tokens])
        decay, beta = decay_beta.split([self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1)
        decay, beta = self._gates(decay, self._beta_logits(beta))

        conv_cache, weight = self._conv_state_and_weight()
        state_cache = self.kv_cache[1]
        history = conv_cache.index_select(0, slots)
        state = state_cache.index_select(0, slots)
        # Recycled slots can contain a previous request, even for one-token prompts.
        fresh = positions.index_select(0, offsets[:-1].long()) == 0
        history.masked_fill_(fresh[:, None, None], 0)
        state.masked_fill_(fresh[:, None, None, None], 0)

        boundaries = metadata.non_spec_prefill_metadata.chunk.cu_seqlens_host if metadata.num_prefills else ()
        filtered = batch_causal_conv(mixed, history, weight, num_decodes, boundaries)
        q, k, v = self._split_qkv(filtered)
        output = v.new_empty(num_tokens, self.local_v_heads, self.head_v_dim)
        if num_decodes:
            rows = slice(0, num_decodes)
            output[rows], state[rows] = gdp_decode(q[rows], k[rows], v[rows], decay[rows], beta[rows], state[rows])
        if metadata.num_prefills:
            rows = slice(num_decodes, None)
            output[rows], state[rows] = self._prefill(
                q[rows], k[rows], v[rows], decay[rows], beta[rows], state[rows], metadata
            )
        conv_cache.index_copy_(0, slots, history)
        state_cache.index_copy_(0, slots, state)
        output, _ = self.o_proj(self.o_norm(output.flatten(1), gate))
        return torch.nn.functional.pad(output, (0, 0, 0, hidden_states.size(0) - num_tokens))


class NanoMQA(nn.Module):
    """Within the indexer's top-k budget every causal key is visible."""

    def __init__(self, vllm_config, prefix):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        dim = config.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=f"{prefix}.qkv_proj",
        )
        self.sizes = (self.qkv_proj.num_heads * dim, dim, dim)
        self.attn = Attention(
            self.qkv_proj.num_heads,
            dim,
            dim**-0.5,
            num_kv_heads=1,
            cache_config=vllm_config.cache_config,
            prefix=f"{prefix}.attn",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * dim, config.hidden_size, bias=False, prefix=f"{prefix}.o_proj"
        )

    def forward(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split(self.sizes, dim=-1)
        output, _ = self.o_proj(self.attn(q, k, v))
        return output
