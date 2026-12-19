# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM/KDA RecoverSSM metadata builder."""

from contextlib import contextmanager
from dataclasses import replace

import torch
from vllm.model_executor.layers.mamba.abstract import get_mamba_num_speculative_blocks
from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

from vllm_ascend.attention.gdn_attn_builder import (
    GDNCausalConv1dMetadata,
    GDNDecodeMetadata,
    GDNPrefillMetadata,
    GDNSpecCausalConv1dMetadata,
    GDNSpecDecodeMetadata,
    _build_actual_seq_lengths,
    _build_non_spec_chunked_prefill_metadata,
)
from vllm_ascend.models.glm5next.kda import Glm5NextPCPMetadataMixin, prepare_glm_pcp_config
from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext
from vllm_ascend.utils import get_mamba_cache_mode


@contextmanager
def _disable_upstream_graph_staging(builder):
    # Only the parent build uses CUDA-specific staging. Restore the real
    # graph mode before preparing persistent NPU buffers, even on failure.
    builder._ascend_full_graph = builder.use_full_cuda_graph
    builder.use_full_cuda_graph = False
    try:
        yield
    finally:
        builder.use_full_cuda_graph = builder._ascend_full_graph
        del builder._ascend_full_graph


class AscendKDARecoverSSMMetadataBuilder(KimiK3KDAMetadataBuilder):
    """Add Ascend descriptors to the upstream KDA RecoverSSM lifecycle."""

    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    _conv_output_buffer: torch.Tensor | None = None

    def build(
        self,
        common_prefix_len,
        common_attn_metadata,
        num_accepted_tokens=None,
        num_decode_draft_tokens_cpu=None,
        fast_build=False,
        num_actual_reqs=None,
    ):
        m, num_decode_draft_tokens_cpu = self._normalize_graph_padding(
            common_attn_metadata, num_actual_reqs, num_decode_draft_tokens_cpu
        )
        if get_mamba_cache_mode(self.vllm_config.cache_config) == "align":
            self.mamba_aligned_state_indices = mamba_get_block_table_tensor(
                m.block_table_tensor[: m.num_reqs],
                m.seq_lens[: m.num_reqs],
                self.kv_cache_spec,
                True,
                get_mamba_num_speculative_blocks(self.vllm_config),
            )
        with _disable_upstream_graph_staging(self):
            metadata = super().build(
                common_prefix_len,
                m,
                num_accepted_tokens,
                num_decode_draft_tokens_cpu,
                fast_build,
            )
        self._build_conv_metadata(m, metadata, num_decode_draft_tokens_cpu)
        metadata.pcp_context = getattr(common_attn_metadata, "pcp_context", None)
        return metadata

    def _normalize_graph_padding(self, m, num_actual_reqs, num_decode_draft_tokens_cpu):
        # Exclude graph-padded requests from sampler rows and accepted-state commit metadata.
        if num_actual_reqs is not None and num_actual_reqs < m.num_reqs:
            # FIA pads graph requests with full query spans. They must not
            # become sampler rows: commit receives only actual request counts.
            starts_cpu = m.query_start_loc_cpu.clone()
            starts_cpu[num_actual_reqs + 1 :] = starts_cpu[num_actual_reqs]
            # Clamp on the current device stream. A blocking host-to-device
            # copy here waits for the previous MTP graph before target launch.
            starts = torch.minimum(m.query_start_loc, m.query_start_loc[num_actual_reqs])
            m = m.replace(
                query_start_loc_cpu=starts_cpu,
                query_start_loc=starts,
                num_actual_tokens=int(starts_cpu[num_actual_reqs]),
            )
            if num_decode_draft_tokens_cpu is not None:
                num_decode_draft_tokens_cpu = num_decode_draft_tokens_cpu.clone()
                num_decode_draft_tokens_cpu[num_actual_reqs:] = -1
        return m, num_decode_draft_tokens_cpu

    def _build_conv_metadata(self, m, metadata, num_decode_draft_tokens_cpu):
        # Build Ascend convolution descriptors for speculative decode, prefill and ordinary decode.
        metadata.non_spec_prefill_metadata = None
        metadata.non_spec_decode_metadata = None
        metadata.spec_decode_metadata = None
        if metadata.num_spec_decodes:
            self._stage_spec(metadata, m.num_reqs)
            conv_output_buffer = self._conv_output_buffer
            if conv_output_buffer is not None:
                # All layers share the same padding rows. Clear them once per
                # step, preserving the buffer address across graph replays.
                required = max(metadata.num_spec_decode_tokens, m.num_reqs * (self.num_spec + 1))
                if required <= conv_output_buffer.shape[0]:
                    conv_output_buffer.zero_()
                else:
                    conv_output_buffer = None
            state_indices = metadata.spec_state_indices_tensor[:, 0]
            starts = metadata.spec_query_start_loc
            metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
                use_upstream_conv=self._adaptive_verification,
                spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                    query_start_loc=starts,
                    cache_indices=state_indices,
                    num_accepted_tokens=metadata.num_accepted_tokens,
                    output_buffer=conv_output_buffer,
                ),
                actual_seq_lengths=None,
            )
        if metadata.num_prefills:
            chunk = self._build_prefill_chunk_metadata(m, metadata, num_decode_draft_tokens_cpu)
            metadata.non_spec_prefill_metadata = GDNPrefillMetadata(
                causal_conv1d=GDNCausalConv1dMetadata(
                    query_start_loc=metadata.non_spec_query_start_loc,
                    cache_indices=metadata.non_spec_state_indices_tensor,
                    initial_state_mode=metadata.has_initial_state,
                ),
                chunk=chunk,
            )
        elif metadata.num_decodes:
            starts = metadata.non_spec_query_start_loc
            if starts is None:
                starts = torch.arange(
                    metadata.num_decodes + 1,
                    dtype=torch.int32,
                    device=m.query_start_loc.device,
                )
                metadata.non_spec_query_start_loc = starts
            metadata.non_spec_decode_metadata = GDNDecodeMetadata(
                causal_conv1d=GDNCausalConv1dMetadata(
                    query_start_loc=starts,
                    cache_indices=metadata.non_spec_state_indices_tensor,
                    initial_state_mode=None,
                ),
                actual_seq_lengths=_build_actual_seq_lengths(starts, metadata.num_decodes),
            )

    def _build_prefill_chunk_metadata(self, m, metadata, num_decode_draft_tokens_cpu):
        # Remove decode rows and rebase prefill offsets before building chunk metadata.
        cpu_starts = self._non_spec_cpu_starts(m, metadata, num_decode_draft_tokens_cpu)
        decode_tokens = metadata.num_decode_tokens
        metadata.prefill_query_start_loc = metadata.non_spec_query_start_loc[metadata.num_decodes :] - decode_tokens
        prefill_cpu_starts = cpu_starts[metadata.num_decodes :] - decode_tokens
        metadata.prefill_state_indices = metadata.non_spec_state_indices_tensor[metadata.num_decodes :]
        metadata.prefill_has_initial_state = metadata.has_initial_state[metadata.num_decodes :]
        return _build_non_spec_chunked_prefill_metadata(
            self,
            prefill_cpu_starts,
            m.query_start_loc.device,
            build_device_metadata=False,
        )

    def _non_spec_cpu_starts(self, m, metadata, draft_counts):
        if metadata.num_spec_decodes == 0:
            return m.query_start_loc_cpu
        lengths = m.query_start_loc_cpu.diff()
        spec = ((draft_counts >= 0) | ((~m.is_prefilling) & (lengths > 0))) & (lengths <= self.num_spec + 1)
        non_spec_lengths = lengths[(~spec) & (lengths > 0)]
        return torch.cat((torch.zeros(1, dtype=lengths.dtype), non_spec_lengths.cumsum(0)))

    def _stage_spec(self, metadata, batch_size):
        if (
            not self.use_full_cuda_graph
            or metadata.num_prefills
            or metadata.num_decodes
            # Eager fallback may exceed the captured token capacity.
            or metadata.num_spec_decode_tokens > self.decode_cudagraph_max_bs
            # State rows use max_num_seqs; offset/acceptance rows use the capture limit.
            or batch_size > min(self.spec_state_indices_tensor.shape[0], self.decode_cudagraph_max_bs)
        ):
            return
        # TODO: Fuse staging with an Ascend Triton kernel; upstream currently requires CUDA tensors.
        count = metadata.num_spec_decodes
        states = self.spec_state_indices_tensor[:batch_size]
        starts = self.spec_query_start_loc[: batch_size + 1]
        accepted = self.num_accepted_tokens[:batch_size]
        states[:count].copy_(metadata.spec_state_indices_tensor)
        states[count:].zero_()
        starts[: count + 1].copy_(metadata.spec_query_start_loc)
        starts[count + 1 :].copy_(metadata.spec_query_start_loc[-1:].expand(batch_size - count))
        accepted.fill_(1)
        metadata.spec_state_indices_tensor = states
        metadata.spec_query_start_loc = starts
        metadata.num_accepted_tokens = accepted
        metadata.recoverssm_commit = replace(
            metadata.recoverssm_commit,
            state_indices=states,
            query_start_loc=starts,
        )


class Glm5NextRecoverSSMMetadataBuilder(Glm5NextPCPMetadataMixin, AscendKDARecoverSSMMetadataBuilder):
    recoverssm_context: KDARecoverSSMCommitContext | None

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_glm_pcp_config(vllm_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_pcp_permutation(vllm_config, device, self.decode_cudagraph_max_bs)
        layer = vllm_config.compilation_config.static_forward_context.get(layer_names[0]) if layer_names else None
        if getattr(layer, "use_shared_conv_output", False):
            capacity = max(
                vllm_config.scheduler_config.max_num_seqs * (self.num_spec + 1),
                self.decode_cudagraph_max_bs,
            )
            self._conv_output_buffer = torch.empty(
                (capacity, 3 * layer.local_projection_size),
                dtype=vllm_config.model_config.dtype,
                device=device,
            )

    def _get_recoverssm_context(self) -> KDARecoverSSMCommitContext:
        if self.recoverssm_context is not None:
            return self.recoverssm_context

        forward_context = self.vllm_config.compilation_config.static_forward_context
        layers = [forward_context[name] for name in self.layer_names]
        self.recoverssm_context = KDARecoverSSMCommitContext.create(
            layers,
            spec_query_len=1 + self.vllm_config.num_speculative_tokens,
            max_num_reqs=self.vllm_config.scheduler_config.max_num_seqs,
        )
        return self.recoverssm_context

    def build(self, *args, **kwargs):
        return self._attach_pcp_permutation(super().build(*args, **kwargs))
