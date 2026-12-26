# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AscendC convolution and KDA kernels for Bailing V3."""

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.utils import refill_derived
from vllm.models.bailing_v3.common.kda import BailingMoeV3KimiDeltaAttention

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend
from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda


class AscendBailingMoeV3KimiDeltaAttention(BailingMoeV3KimiDeltaAttention):
    """Reuse upstream projections, speculative token grouping and output gating."""

    _requires_kda_state_copy = True
    use_contiguous_conv_indices = True
    _conv_weight: torch.Tensor
    _spec_token_rows: torch.Tensor

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.num_speculative_tokens:
            config = get_current_vllm_config()
            capacity = config.scheduler_config.max_num_seqs * config.uniform_decode_query_len
            self.register_buffer("_spec_token_rows", torch.arange(capacity, dtype=torch.int32), persistent=False)

    def get_attn_backend(self):
        return AscendGDNHostMetadataBackend

    def get_cache_checkpoint_alignment(self) -> int | None:
        # The upstream Triton layer advertises 64-token checkpoints. AscendC
        # returns only the final state, so the scheduler must split at the boundary.
        return None

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        # Upstream loads FP32 [3 * local_channels, 1, width]. AscendC reads
        # [width, 3 * local_channels] at the same address across graph replays.
        packed = self.conv1d.weight.squeeze(1).T.to(
            dtype=self.model_config.dtype, memory_format=torch.contiguous_format, copy=True
        )
        refill_derived(self, "_conv_weight", packed)

    @eager_break_during_capture
    def _forward(self, mixed_qkv, raw_g, raw_beta, core_attn_out, output_gate=None):
        by_layer = get_forward_context().attn_metadata
        metadata = by_layer.get(self.prefix) if by_layer else None
        if metadata is None or not metadata.num_actual_tokens:
            return
        # Keep both connector calls inside the eager break, once per layer
        # even when upstream splits verification and prefill into two calls.
        wait_for_kv_layer_from_connector(self.prefix)
        super()._forward(mixed_qkv, raw_g, raw_beta, core_attn_out, output_gate=output_gate)
        maybe_save_kv_layer_to_connector(self.prefix, list(self.kv_cache))

    def _decode(self, m, qkv, g, beta, out):
        return self._run_group(m, qkv, g, beta, speculative=m.spec_sequence_masks is not None)

    def _prefill(self, m, qkv, g, beta, out):
        return self._run_group(m, qkv, g, beta, speculative=False)

    def _chunk_prefill(self, metadata, q, k, v, raw_gate, beta):
        chunk = metadata.non_spec_prefill_metadata.chunk
        indices = metadata.prefill_state_indices
        flags = metadata.prefill_has_initial_state
        if flags is None:
            raise ValueError("KDA needs an initial-state flag for each prefill request")
        starts = chunk.cu_seqlens_host
        if chunk.keep_meta is not None:
            indices = indices[chunk.keep_meta]
            flags = flags[chunk.keep_meta]
            starts = chunk.cu_seqlens_kern
        state = self.kv_cache[1]
        initial = self._ascend_kda_state_copy.gather(state, indices, flags)
        result, final = run_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            beta,
            initial,
            starts,
            chunk.chunk_indices_chunk64_host,
            self.A_log,
            self.dt_bias,
            lower_bound=self.lower_bound,
        )
        self._ascend_kda_state_copy.scatter(state, final, indices)
        return result

    def _run_group(self, metadata, packed, raw_gate, raw_beta, *, speculative):
        """Convolve a group once, then split regular decode and prefill at the token boundary."""
        if packed.shape[0] == 0:
            return torch.empty_like(raw_gate)
        accepted = None
        if speculative:
            conv = metadata.spec_decode_metadata.spec_causal_conv1d
            accepted = conv.num_accepted_tokens
            starts = metadata.spec_query_start_loc
            indices = metadata.spec_state_indices_tensor
        else:
            phase = metadata.non_spec_prefill_metadata if metadata.num_prefills else metadata.non_spec_decode_metadata
            conv = phase.causal_conv1d
            starts = metadata.non_spec_query_start_loc[: metadata.num_decodes + 1]
            indices = metadata.non_spec_state_indices_tensor[: metadata.num_decodes]

        prefill = not speculative and metadata.num_prefills > 0
        # The merged QKVB projection leaves beta columns between QKV rows.
        # Upstream exposes [cache, channels, history], AscendC expects history first.
        convolved = causal_conv1d(
            packed.contiguous(),
            self._conv_weight,
            self._conv_state.transpose(-1, -2),
            conv.query_start_loc,
            conv.cache_indices,
            run_mode=0 if prefill else 1,
            initial_state_mode=conv.initial_state_mode if prefill else None,
            num_accepted_tokens=accepted,
        )
        q, k, v = (x.view_as(raw_gate) for x in convolved.chunk(3, dim=-1))
        # Both kernels apply A_log and dt_bias to raw_gate internally, but
        # expect beta to have already passed through sigmoid.
        beta = raw_beta.float().sigmoid()
        # GDN orders non-speculative decode tokens before prefill tokens.
        n = metadata.num_decode_tokens if prefill else packed.shape[0]
        if n:
            decoded = run_recurrent_kda(
                q[:, :n],
                k[:, :n],
                v[:, :n],
                raw_gate[:, :n],
                beta[:, :n],
                self.kv_cache[1],
                starts,
                indices,
                self.A_log,
                self.dt_bias,
                lower_bound=self.lower_bound,
                num_accepted_tokens=accepted,
            )
            if speculative:
                # A captured draft batch can include unused token rows.
                rows = self._spec_token_rows[:n]
                return torch.where((rows < starts[-1]).view(1, -1, 1, 1), decoded, 0.0)
            if n == packed.shape[0]:
                return decoded
        prompt = self._chunk_prefill(metadata, q[:, n:], k[:, n:], v[:, n:], raw_gate[:, n:], beta[:, n:])
        return torch.cat((decoded, prompt), dim=1) if n else prompt
