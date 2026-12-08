# SPDX-License-Identifier: Apache-2.0
"""Triton-free DFlash for full-attention and sliding-window text drafts on 310P."""

from contextlib import contextmanager
from inspect import signature

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as upstream

from vllm_ascend._310p.ops.rotary_embedding import AscendRotaryEmbedding310
from vllm_ascend._310p.worker.v2 import spec_utils
from vllm_ascend._310p.worker.v2.spec_decode.dflash_inputs import prepare_inputs
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_factory
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator

_DRAFT_INPUT_PARAMETERS = tuple(signature(upstream.prepare_dflash_inputs).parameters)


@contextmanager
def _draft_rope():
    previous = AscendRotaryEmbedding310._use_dflash_positions
    AscendRotaryEmbedding310._use_dflash_positions = True
    try:
        yield
    finally:
        AscendRotaryEmbedding310._use_dflash_positions = previous


class AscendDFlashSpeculator310(AscendDFlashSpeculator):
    requires_exact_draft_graph_shape = True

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
        from vllm_ascend.patch.worker import patch_qwen3_dflash  # noqa: F401

        super().__init__(vllm_config, device)

    def propose(self, input_batch, *args, dummy_run=False, **kwargs):
        # Upstream's input writer is a module function called once per KV group.
        self._draft_dummy_run = dummy_run
        self._prepared_inputs = None
        prior = upstream.prepare_dflash_inputs
        upstream.prepare_dflash_inputs = (
            self._prepare_inputs_with_stride if "block_stride" in _DRAFT_INPUT_PARAMETERS else self._prepare_inputs_310p
        )
        try:
            return super().propose(input_batch, *args, dummy_run=dummy_run, **kwargs)
        finally:
            upstream.prepare_dflash_inputs = prior
            self._prepared_inputs = None

    def _prepare_inputs_with_stride(self, *args, **kwargs):
        # 310P's host mirror already expands physical IDs into kernel-block IDs.
        pos = _DRAFT_INPUT_PARAMETERS.index("block_stride")
        if "block_stride" in kwargs:
            kwargs.pop("block_stride")
        else:
            args = args[:pos] + args[pos + 1 :]
        return self._prepare_inputs_310p(*args, **kwargs)

    def _run_model(self, *args, **kwargs):
        with _draft_rope():
            return super()._run_model(*args, **kwargs)

    def _build_uniform_attn_metadata(self, *args, **kwargs):
        if kwargs["batch_desc"].cg_mode == CUDAGraphMode.FULL:
            self._map_kernel_block_tables()
            return None
        num_reqs = kwargs["num_reqs"]
        prepared = getattr(self, "_prepared_inputs", None)
        # Without the current host mirror, the target's length upper bound can
        # be shorter than the draft's actual KV length.
        seq_lens_cpu = (
            self.input_buffers.seq_lens[:num_reqs].cpu() if prepared is None else torch.from_numpy(prepared.seq_lens)
        )
        with build_attn_metadata_factory(
            self.input_buffers.positions,
            num_reqs * self.num_query_per_req,
            None,
            seq_lens_cpu=seq_lens_cpu,
            attn_state=AscendAttentionState.ChunkedPrefill,
            parallel_config=self.vllm_config.parallel_config,
        ):
            metadata = super()._build_uniform_attn_metadata(*args, **kwargs)
        masks = {}
        for value in (metadata or {}).values():
            if getattr(value, "dflash_window", None) is not None:
                value.dflash_query_positions = self.input_buffers.positions[: num_reqs * self.num_query_per_req]
                value.dflash_window_masks = masks
        return metadata

    def _prepare_inputs_310p(
        self,
        buffers,
        query_slots,
        context_positions,
        context_slots,
        sample_indices,
        sample_pos,
        sample_idx,
        temperature,
        seeds,
        batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill,
        input_temperature,
        input_seeds,
        block_table,
        block_size,
        cp_rank,
        cp_size,
        cp_interleave,
        mask_token_id,
        query_width,
        spec_tokens,
        max_reqs,
        max_tokens,
        max_len,
        sample_from_anchor=False,
        num_reqs_override=None,
    ):
        assert cp_size == 1 and not sample_from_anchor
        n = batch.num_reqs if num_reqs_override is None else num_reqs_override
        write_shared = self._prepared_inputs is None
        if write_shared:
            offsets = batch.query_start_loc_np[: n + 1]
            reqs = batch.idx_mapping_np[:n]
            positions_cpu = getattr(batch, "positions_cpu", None)
            positions = (
                batch.positions[: offsets[-1]].cpu().numpy()
                if positions_cpu is None
                else positions_cpu[: offsets[-1]].numpy()
            )
            host = spec_utils._PREFILL_HOST_META
            if self._draft_dummy_run:
                rejected = np.zeros(n, dtype=np.int32)
                bonus = np.zeros(n, dtype=np.int32)
            elif host is not None and host["num_reqs"] == n:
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
                    next_prefill.cpu().numpy().reshape(-1)[reqs],
                )
            self._prepared_inputs = prepare_inputs(
                positions,
                offsets,
                rejected,
                reqs,
                bonus,
                max_len,
                mask_token_id,
                spec_tokens,
            )
        gid = next(i for i, table in enumerate(self.block_tables.input_block_tables) if table is block_table)
        prepared = self._prepared_inputs
        query_slot_values, context_slot_values = prepared.make_slots(
            self.block_tables.input_block_tables_cpu[gid][:n],
            self.block_tables.kernel_block_sizes[gid],
            max_len,
            self.block_tables.blocks_per_kv_block[gid],
        )
        total_queries = n * query_width
        slots = ((query_slots, query_slot_values), (context_slots, context_slot_values))
        shared = (
            (buffers.input_ids, prepared.input_ids),
            (buffers.positions, prepared.positions),
            (buffers.query_start_loc, prepared.query_start_loc),
            (buffers.seq_lens, prepared.seq_lens),
            (context_positions, prepared.context_positions),
            (sample_indices, prepared.sample_indices),
            (sample_pos, prepared.sample_positions),
            (sample_idx, prepared.sample_request_indices),
        )
        for destination, source in slots + (shared if write_shared else ()):
            source_tensor = torch.from_numpy(source).to(dtype=destination.dtype)
            destination[: source.size].copy_(source_tensor, non_blocking=True)
        if not write_shared:
            return
        buffers.is_padding[:total_queries].zero_()
        temperature.copy_(input_temperature)
        seeds.copy_(input_seeds)
