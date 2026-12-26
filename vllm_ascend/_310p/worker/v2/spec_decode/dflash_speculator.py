# SPDX-License-Identifier: Apache-2.0
"""Triton-free DFlash for full-attention and sliding-window text drafts on 310P."""

from contextlib import contextmanager

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as upstream

from vllm_ascend._310p.ops.rotary_embedding import AscendRotaryEmbedding310
from vllm_ascend._310p.worker.v2.spec_decode.dflash_inputs import prepare_inputs
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_factory, build_attn_metadata_wrapper
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator

_HAS_INPUT_HOOK = hasattr(ModelState, "prepare_draft_inputs")


@contextmanager
def _draft_rope():
    previous = AscendRotaryEmbedding310._use_dflash_positions
    AscendRotaryEmbedding310._use_dflash_positions = True
    try:
        yield
    finally:
        AscendRotaryEmbedding310._use_dflash_positions = previous


class AscendDFlashSpeculator310(AscendDFlashSpeculator):
    uses_dflash_host_meta = True

    def __init__(self, vllm_config, device):
        spec = vllm_config.speculative_config
        draft = spec.draft_model_config.hf_config
        if (
            "DFlashDraftModel" not in spec.draft_model_config.architectures
            or any(
                layer not in ("full_attention", "sliding_attention")
                for layer in (getattr(draft, "layer_types", None) or ())
            )
            or spec.draft_sample_method != "greedy"
        ):
            raise NotImplementedError("310P DFlash requires a text-only DFlash v1 draft and greedy drafting.")

        super().__init__(vllm_config, device)

    def load_draft_model(self, target_model, target_attn_layer_names):
        from vllm_ascend._310p.worker.v2.spec_decode.dflash_context import adapt_context_kv

        draft = super().load_draft_model(target_model, target_attn_layer_names)
        adapt_context_kv(draft.model)
        return draft

    def init_cudagraph_manager(self, cudagraph_mode):
        from vllm.v1.attention.backend import AttentionCGSupport

        from vllm_ascend._310p.worker.v2.spec_decode.dflash_aclgraph import DFlashAclGraphManager310

        full = (
            not self.speculative_config.enforce_eager
            and not self.context_kv_only
            and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and self.attn_cg_support.min_cg_support.value >= AttentionCGSupport.UNIFORM_BATCH.value
        )
        self.query_cudagraph_manager = DFlashAclGraphManager310(
            self.vllm_config,
            self.device,
            CUDAGraphMode.FULL_DECODE_ONLY if full else CUDAGraphMode.NONE,
            decode_query_lens={self.num_query_per_req: self.max_num_reqs},
            speculator=self,
        )

    def set_attn(self, model_state, *args, **kwargs):
        super().set_attn(model_state, *args, **kwargs)
        model_state.dflash_input_writer = self._prepare_groups

    def _prepare_groups(self, shared, groups):
        for group in groups:
            self._prepare_inputs_310p(**shared, **group)
        return True

    def propose(self, input_batch, *args, dummy_run=False, **kwargs):
        # Share one host preparation across all draft KV groups.
        self._draft_dummy_run = dummy_run
        self._prepared_inputs = None
        if dummy_run:
            self._host_meta = None
        if _HAS_INPUT_HOOK:
            try:
                return super().propose(input_batch, *args, dummy_run=dummy_run, **kwargs)
            finally:
                self._prepared_inputs = None
                self._host_meta = None
        # v0.35 lacks the model-state hook.
        prior = upstream.prepare_dflash_inputs
        upstream.prepare_dflash_inputs = self._prepare_inputs_310p
        try:
            return super().propose(input_batch, *args, dummy_run=dummy_run, **kwargs)
        finally:
            upstream.prepare_dflash_inputs = prior
            self._prepared_inputs = None
            self._host_meta = None

    def _run_model(self, *args, **kwargs):
        with _draft_rope():
            return super()._run_model(*args, **kwargs)

    def _build_uniform_attn_metadata(self, *args, **kwargs):
        if kwargs["batch_desc"].cg_mode == CUDAGraphMode.FULL:
            # Capture already binds the expanded 310P block tables.
            return None
        num_reqs = kwargs["num_reqs"]
        prepared = getattr(self, "_prepared_inputs", None)
        # Without the current host mirror, the target's length upper bound can
        # be shorter than the draft's actual KV length.
        seq_lens_cpu = (
            self.input_buffers.seq_lens[:num_reqs].cpu() if prepared is None else torch.from_numpy(prepared.seq_lens)
        )
        with (
            build_attn_metadata_wrapper(),
            build_attn_metadata_factory(
                self.input_buffers.positions,
                num_reqs * self.num_query_per_req,
                None,
                seq_lens_cpu=seq_lens_cpu,
                attn_state=AscendAttentionState.ChunkedPrefill,
                parallel_config=self.vllm_config.parallel_config,
            ),
        ):
            metadata = upstream.DFlashSpeculator._build_attn_metadata(
                self,
                num_reqs=num_reqs,
                batch_desc=kwargs["batch_desc"],
                query_start_loc_np=self.arange_np[: num_reqs + 1] * self.num_query_per_req,
                seq_lens_cpu_upper_bound=kwargs["seq_lens_cpu_upper_bound"],
                step=kwargs["step"],
                causal=kwargs["causal"],
            )
        masks = {}
        for value in (metadata or {}).values():
            if getattr(value, "dflash_window", None) is not None:
                value.dflash_query_positions = self.input_buffers.positions[: num_reqs * self.num_query_per_req]
                value.dflash_window_masks = masks
        return metadata

    def _prepare_inputs_310p(
        self,
        input_buffers,
        query_slot_mapping,
        context_positions,
        context_slot_mapping,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        input_temperature,
        input_seeds,
        block_table,
        block_size,
        block_stride,
        cp_rank,
        cp_size,
        cp_interleave,
        parallel_drafting_token_id,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        sample_from_anchor=False,
        num_reqs_override=None,
    ):
        if cp_size != 1 or sample_from_anchor:
            raise NotImplementedError("310P DFlash requires fill-in drafting and CP=1.")
        n = input_batch.num_reqs if num_reqs_override is None else num_reqs_override
        write_shared = self._prepared_inputs is None
        if write_shared:
            offsets = input_batch.query_start_loc_np[: n + 1]
            reqs = input_batch.idx_mapping_np[:n]
            positions_cpu = getattr(input_batch, "positions_cpu", None)
            positions = (
                input_batch.positions[: offsets[-1]].cpu().numpy()
                if positions_cpu is None
                else positions_cpu[: offsets[-1]].numpy()
            )
            host = getattr(self, "_host_meta", None)
            self._host_meta = None
            if self._draft_dummy_run:
                rejected = np.zeros(n, dtype=np.int32)
                bonus = np.zeros(n, dtype=np.int32)
            elif host is not None and np.array_equal(host["requests"], reqs):
                rejected = host["num_rejected_np"][:n]
                bonus = np.where(
                    host["num_sampled_np"][:n] > 0,
                    host["last_sampled_np"].reshape(-1)[reqs],
                    host["next_prefill_np"].reshape(-1)[reqs],
                )
            else:
                rejected = num_rejected[:n].cpu().numpy()
                bonus = np.where(
                    num_sampled[:n].cpu().numpy() > 0,
                    last_sampled.cpu().numpy().reshape(-1)[reqs],
                    next_prefill_tokens.cpu().numpy().reshape(-1)[reqs],
                )
            self._prepared_inputs = prepare_inputs(
                positions,
                offsets,
                rejected,
                reqs,
                bonus,
                max_model_len,
                parallel_drafting_token_id,
                num_speculative_steps,
            )
        gid = next(i for i, table in enumerate(self.block_tables.input_block_tables) if table is block_table)
        prepared = self._prepared_inputs
        query_slot_values, context_slot_values = prepared.make_slots(
            self.block_tables.input_block_tables_cpu[gid][:n],
            self.block_tables.kernel_block_sizes[gid],
            max_model_len,
            self.block_tables.blocks_per_kv_block[gid],
        )
        total_queries = n * num_query_per_req
        slots = ((query_slot_mapping, query_slot_values), (context_slot_mapping, context_slot_values))
        shared = (
            (input_buffers.input_ids, prepared.input_ids),
            (input_buffers.positions, prepared.positions),
            (input_buffers.query_start_loc, prepared.query_start_loc),
            (input_buffers.seq_lens, prepared.seq_lens),
            (context_positions, prepared.context_positions),
            (sample_indices, prepared.sample_indices),
            (sample_pos, prepared.sample_positions),
            (sample_idx_mapping, prepared.sample_request_indices),
        )
        for destination, source in slots + (shared if write_shared else ()):
            source_tensor = torch.from_numpy(source).to(dtype=destination.dtype)
            destination[: source.size].copy_(source_tensor, non_blocking=True)
        if not write_shared:
            return
        input_buffers.is_padding[:total_queries].zero_()
