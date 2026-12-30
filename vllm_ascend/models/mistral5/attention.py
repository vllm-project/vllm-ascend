# SPDX-License-Identifier: Apache-2.0
from itertools import accumulate

import torch
from fla_npu.ops.ascendc import causal_conv1d_fn  # type: ignore[import-not-found]
from torch import nn
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture, eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.models.mistral.mistral5.nvidia.gdp import (  # type: ignore[import-not-found]
    MistralGDPAttention,
    _expand_householder_updates,
    gated_delta_net_decode,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
from vllm_ascend.ops.gdn_checkpoint import (
    ensure_gdn_checkpoint_workspace,
    export_gdn_checkpoint,
    initialize_gdn_checkpoints,
)
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule, chunk_gated_delta_rule_checkpoint
from vllm_ascend.ops.triton.mamba.causal_conv1d import causal_conv1d_update_varlen
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_

from .gdp_metadata import NanoGDPBackend
from .ops import read_gdp_states, verify_gdp_window, write_decode_states
from .sparse import NanoIndexer, NanoSparseAttention, NanoSparseBackend, sparse_mqa


@eager_break_during_capture
def _attention_into(output, fn, *args):
    # Replay reads the current batch metadata. The next graph segment needs a stable output address.
    output.copy_(fn(*args))


class NanoGDP(MistralGDPAttention):
    _conv_filter_t: torch.Tensor | None = None
    # The arch22 chunk_fwd_o_vllm scheduler uses V // 128 tiles, so V=64
    # schedules no work. The prefill pads its 64-wide values and states up to
    # this; the extra value channels evolve independently and stay zero, and
    # the cache and its checkpoints keep only the real rows.
    prefill_state_v_dim = 128

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Upstream exports prefill checkpoints from cuDNN only. The Triton
        # recurrence snapshots the same chunk starts, so enable them here.
        initialize_gdn_checkpoints(self)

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

    def _conv_filter(self):
        """The filter as [inputs, dim], the layout both convolution kernels read.

        The projection stores it as [dim, inputs]. Reuse the transposed copy
        between weight updates.
        """
        if self._conv_filter_t is None:
            self._conv_filter_t = self.conv1d.weight.T.contiguous()
        return self._conv_filter_t

    @torch.inference_mode()
    def refresh_gdp_conv_filter(self) -> None:
        if self._conv_filter_t is not None:
            # Captured decode graphs keep the address of the original copy.
            self._conv_filter_t.copy_(self.conv1d.weight.T)

    def _prefill_conv(self, mixed, conv_cache, offsets, slots, has_state):
        """Filter each prompt and update its token history in the given slots."""
        return causal_conv1d_fn(
            mixed,
            self._conv_filter(),
            None,
            conv_states=conv_cache,
            query_start_loc=offsets,
            cache_indices=slots,
            has_initial_state=has_state,
            activation="silu",
            pad_slot_id=PAD_SLOT_ID,
            null_block_id=NULL_BLOCK_ID,
            # GDP's key and value heads differ in width, so the channels stay flat.
            head_num=0,
        )

    def _prefill(
        self,
        q,
        k,
        v,
        decay,
        beta,
        initial_state,
        step_offsets,
        step_chunks,
        snapshots=None,
        checkpoint_offsets=None,
    ):
        """Run the expanded recurrence, snapshotting each checkpoint's chunk start."""
        q, k, v, decay, beta = _expand_householder_updates(q, k, v, decay, beta)
        value_dim = v.size(-1)
        if value_dim < self.prefill_state_v_dim:
            padding = self.prefill_state_v_dim - value_dim
            v = torch.nn.functional.pad(v, (0, padding))
            initial_state = torch.nn.functional.pad(initial_state, (0, 0, 0, padding))
        initial_state = initial_state.transpose(-1, -2).contiguous()
        if snapshots is None:
            output, state = chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=decay,
                beta=beta,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=step_offsets,
                prebuilt_meta=step_chunks,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            output, state = chunk_gated_delta_rule_checkpoint(
                q,
                k,
                v,
                decay,
                beta,
                initial_state,
                step_offsets,
                step_chunks,
                snapshots,
                checkpoint_offsets,
                checkpoint_state_dtype=self.kv_cache[1].dtype,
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
        starts_cpu = torch.tensor(tuple(accumulate(lengths, initial=0)), device="cpu", dtype=torch.int32)
        step_chunks = _build_non_spec_chunked_prefill_metadata(
            self, starts_cpu * self.num_householder, hidden_states.device
        )
        starts = starts_cpu.to(hidden_states.device)
        step_offsets = starts * self.num_householder
        mixed, gate, decay, beta = self._project(hidden_states)
        conv_dtype, state_dtype = self.get_state_dtype()
        rows = torch.arange(num_reqs, device=hidden_states.device, dtype=torch.int32)
        history = mixed.new_zeros((num_reqs, self.conv1d.weight.size(1) - 1, mixed.size(1)), dtype=conv_dtype)
        state = mixed.new_zeros((num_reqs, self.local_v_heads, self.head_v_dim, self.head_k_dim), dtype=state_dtype)
        filtered = self._prefill_conv(mixed, history, starts, rows, torch.zeros_like(rows, dtype=torch.bool))
        q, k, v = self._split_qkv(filtered)
        output, _ = self._prefill(q, k, v, decay, beta, state, step_offsets, step_chunks)
        output, _ = self.o_proj(self.o_norm(output.flatten(1), gate))
        return output

    def forward(self, positions, hidden_states, *, qkv_gate_input=None):
        if getattr(self, "_ascend_internal_checkpoint_enabled", False):
            ensure_gdn_checkpoint_workspace(self, hidden_states)
        if BreakableCUDAGraphCapture.is_active():
            output = torch.empty_like(hidden_states)
            _attention_into(output, self._forward_gdp, positions, hidden_states, qkv_gate_input)
            return output
        return self._forward_gdp(positions, hidden_states, qkv_gate_input)

    def _forward_gdp(self, positions, hidden_states, qkv_gate_input):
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
        num_tokens = metadata.num_actual_tokens
        if qkv_gate_input is not None:
            qkv_gate_input = qkv_gate_input[:num_tokens]
        mixed, gate, decay, beta = self._project(hidden_states[:num_tokens], qkv_gate_input)

        # The pages hold [blocks, channels, inputs]. Speculation reserves
        # trailing rollback inputs that neither path below reads.
        conv_pages, weight = self._conv_state_and_weight()
        caches = conv_pages[..., : weight.size(1) - 1], self.kv_cache[1], weight
        if not metadata.num_spec_decodes:
            output = self._regular(metadata, caches, positions, mixed, decay, beta)
        elif not (num_decodes or metadata.num_prefills):
            output = self._verify(metadata, caches, mixed, decay, beta)
        else:
            spec, regular = metadata.spec_token_indx.long(), metadata.non_spec_token_indx.long()
            verified = self._verify(metadata, caches, mixed[spec], decay[spec], beta[spec])
            normal = self._regular(metadata, caches, positions[regular], mixed[regular], decay[regular], beta[regular])
            output = verified.new_zeros(num_tokens, self.local_v_heads, self.head_v_dim)
            output.index_copy_(0, spec, verified)
            output.index_copy_(0, regular, normal)
        output, _ = self.o_proj(self.o_norm(output.flatten(1), gate))
        padding = hidden_states.size(0) - num_tokens
        if padding:
            output = torch.nn.functional.pad(output, (0, 0, 0, padding))
        return output

    def _verify(self, metadata, caches, mixed, decay, beta):
        conv_cache, state_cache, weight = caches
        slots = metadata.spec_state_indices_tensor
        rows, width = slots.shape
        starts = metadata.spec_query_start_loc[: rows + 1]
        # The count includes the sampled token. Both caches must resume
        # from the same column, including after a partial rejection.
        accepted = metadata.num_accepted_tokens[:rows].long().clamp(1, width)
        source = slots.gather(1, (accepted - 1)[:, None]).flatten()
        history, state = read_gdp_states(conv_cache, state_cache, source, starts)
        n = mixed.size(0)
        if n != rows * width:
            # A partial window can occur at the request's length limit.
            indices = starts[:-1, None].long() + torch.arange(width, device=mixed.device)
            valid = indices < starts[1:, None]
            slots = slots.masked_fill(~valid, -1)
            take = indices.flatten().clamp_max(n - 1)
            mixed, decay, beta = (x.index_select(0, take) for x in (mixed, decay, beta))

        inputs = torch.cat((history, mixed.view(rows, width, -1)), dim=1)
        windows = inputs.unfold(1, weight.size(1), 1)
        filtered = torch.nn.functional.silu((windows.float() * weight.float()).sum(-1)).to(mixed.dtype)
        q, k, v = self._split_qkv(filtered.flatten(0, 1))
        q, k, v, decay, beta = _expand_householder_updates(q, k, v, decay, beta)
        output, snapshots = verify_gdp_window(q, k, v, decay, beta, state, width)
        dest = slots.flatten().long()
        offsets = torch.arange(dest.numel() + 1, device=dest.device, dtype=torch.int32)
        write_decode_states(
            conv_cache,
            state_cache,
            windows[..., 1:].flatten(0, 1),
            snapshots,
            dest,
            offsets,
        )
        if n == rows * width:
            return output
        restored = output.new_zeros(n + 1, *output.shape[1:])
        restored.index_copy_(0, indices.masked_fill(~valid, n).flatten(), output)
        return restored[:n]

    def _regular(self, metadata, caches, positions, mixed, decay, beta):
        # Both convolution kernels read the pages transposed; the checkpoint
        # exporter reads them as they are.
        conv_pages, state_cache, _ = caches
        conv_cache = conv_pages.transpose(1, 2)
        num_decodes = metadata.num_decodes
        offsets = metadata.non_spec_query_start_loc
        slots = metadata.non_spec_state_indices_tensor[: offsets.numel() - 1]
        output = mixed.new_empty(mixed.size(0), self.local_v_heads, self.head_v_dim)
        if num_decodes:
            # Decodes update their slots in place; null-block graph padding is skipped.
            rows = slice(0, num_decodes)
            decode_offsets = offsets[: num_decodes + 1]
            filtered = causal_conv1d_update_varlen(
                mixed[rows],
                conv_cache,
                self._conv_filter(),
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
            # Prefills read and write their own slots. A recycled slot holds a
            # previous request, so a prompt without prior state ignores both caches.
            rows = slice(num_decodes, None)
            prefill = metadata.non_spec_prefill_metadata
            # Not a slice of the decode slots: a checkpoint build drops the
            # padding rows from every per-request prefill tensor.
            prefill_slots = metadata.prefill_state_indices
            has_state = metadata.prefill_has_initial_state
            filtered = self._prefill_conv(
                mixed[rows], conv_cache, metadata.prefill_query_start_loc, prefill_slots, has_state
            )
            q, k, v = self._split_qkv(filtered)
            state = gather_ssm_states(state_cache, prefill_slots, has_state)
            # A checkpoint stores the state and history of a block boundary the
            # prefill runs past, so the scheduler need not split the prompt there.
            checkpoint = metadata.checkpoint if self._exports_checkpoints else None
            snapshots = None if checkpoint is None else self._ascend_checkpoint_workspace[: state.size(0)]
            output[rows], state = self._prefill(
                q,
                k,
                v,
                decay[rows],
                beta[rows],
                state,
                prefill.step_offsets,
                prefill.step_chunks,
                snapshots,
                prefill.step_checkpoint_offsets,
            )
            if checkpoint is not None:
                export_gdn_checkpoint(
                    self, checkpoint, mixed[rows], conv_pages, metadata.prefill_query_start_loc, snapshots
                )
            scatter_ssm_states_(state_cache, prefill_slots, state.contiguous())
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
            if BreakableCUDAGraphCapture.is_active():
                result = torch.empty_like(q)
                _attention_into(result, sparse_mqa, self.attn, self.indexer, x, q, k, v)
            else:
                result = sparse_mqa(self.attn, self.indexer, x, q, k, v)
        output, _ = self.o_proj(result)
        return output
