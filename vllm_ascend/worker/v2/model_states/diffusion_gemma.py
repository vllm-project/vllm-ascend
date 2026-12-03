# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.config import CUDAGraphMode
from vllm.model_executor.models.diffusion_gemma import DiffusionGemmaModelState

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata


class AscendDiffusionGemmaModelState(DiffusionGemmaModelState):
    # Keep upstream canvas allocation and query offsets together.
    use_upstream_inputs = True

    def __init__(self, vllm_config, *args, **kwargs):
        self._use_bnsd = get_current_hardware_profile().supports(HardwareCapability.FIA_BNSD_LARGE_HEADS)
        if self._use_bnsd and not vllm_config.model_config.enforce_eager:
            raise ValueError("DiffusionGemma on Atlas A2/A3 requires --enforce-eager.")

        super().__init__(vllm_config, *args, **kwargs)
        position_count = self.max_num_tokens
        if self._use_bnsd:
            position_count = max(position_count, self.max_model_len)
        self._token_positions = torch.arange(position_count, device=self.device, dtype=torch.int32)
        self._token_causal = torch.empty(self.max_num_tokens, device=self.device, dtype=torch.bool)

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
    ):
        assert ubatch_idx == 0, "DiffusionGemma does not support microbatching."
        actual_reqs = input_batch.num_reqs
        num_reqs = actual_reqs
        num_tokens = input_batch.num_tokens
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding

        # A persistent token mask lets replay use the current request phases
        # without recapturing attention when a canvas moves to its commit step.
        starts = input_batch.query_start_loc
        mask = self._token_causal[:num_tokens]
        if actual_reqs:
            slots = input_batch.idx_mapping[:actual_reqs]
            positions = self._token_positions[:num_tokens]
            ends = starts[1 : actual_reqs + 1]
            req = torch.searchsorted(ends.contiguous(), positions, right=True)
            phases = self.diffusion_states.is_encoder_phase[slots]
            mask.copy_(phases[req.clamp_max(actual_reqs - 1)])
        else:
            mask.fill_(True)

        # FIA requires exact host-visible lengths, including after a rewind.
        seq_lens = input_batch.seq_lens[:num_reqs]
        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_actual_reqs=actual_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=starts,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=int(input_batch.num_scheduled_tokens.max(initial=0)),
            seq_lens=seq_lens,
            seq_lens_np=seq_lens.cpu().numpy(),
            max_seq_len=self.max_model_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            attn_state=AscendAttentionState.ChunkedPrefill,
            num_actual_tokens=input_batch.num_tokens,
            for_cudagraph_capture=for_capture,
            full_graph_mode=cudagraph_mode == CUDAGraphMode.FULL,
        )
        padded_query_lengths = None
        if num_tokens > input_batch.num_tokens:
            # Upstream leaves padded query offsets at the last real token.
            # Describe the padding to FIA without modifying canvas or logit inputs.
            padded_query_lengths = query_start_loc_cpu[1 : num_reqs + 1].tolist()
            if num_reqs > actual_reqs:
                padded_query_lengths[-1] = num_tokens
            else:
                padded_query_lengths.append(num_tokens)
        for layer_metadata in metadata.values():
            layer_metadata.diffusion_causal = mask
            if self._use_bnsd:
                layer_metadata.diffusion_bnsd_positions = self._token_positions
            if padded_query_lengths is not None:
                layer_metadata.actual_seq_lengths_q = padded_query_lengths
                if len(layer_metadata.seq_lens_list) < len(padded_query_lengths):
                    layer_metadata.seq_lens_list = [*layer_metadata.seq_lens_list, 1]
                    table = layer_metadata.block_tables
                    if table is not None:
                        layer_metadata.block_tables = torch.cat((table, table.new_zeros((1, table.shape[1]))))
        self.attn_metadata = metadata
        return metadata
