# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from typing import NamedTuple

import numpy as np
import torch


class _PendingSample(NamedTuple):
    ready: "torch.npu.Event"
    host: torch.Tensor
    rows: np.ndarray
    slots: np.ndarray
    ends: np.ndarray
    counts: np.ndarray


class PLEHistory:
    """Stage and commit sampled history before reading host embeddings."""

    def defer_sampled_history(self, batch, sampled_ids, num_sampled, states):
        """Stage sampler output with one host-known valid length per request."""
        if not self.uses_ngram_embedding or getattr(batch, "is_dummy", False):
            return False

        counts = np.asarray(num_sampled, dtype=np.int64)
        if (
            sampled_ids.ndim != 2
            or sampled_ids.shape[0] != batch.num_reqs
            or counts.shape != (batch.num_reqs,)
            or np.any(counts < 0)
            or np.any(counts > sampled_ids.shape[1])
        ):
            return False
        valid_rows = np.flatnonzero(counts)
        if not valid_rows.size:
            return False
        slots = batch.idx_mapping_np[valid_rows]
        if np.any(slots < 0):
            return False

        self.flush_sampled_history(states)
        ids = sampled_ids.detach()
        staging = getattr(self, "_host_sample_staging", None)
        width = ids.shape[1]
        if staging is None or staging.dtype != ids.dtype or staging.shape[1] < width:
            capacity = self.vllm_config.scheduler_config.max_num_seqs
            staging = torch.empty((capacity, width), dtype=ids.dtype, device="cpu", pin_memory=True)
            self._host_sample_staging = staging
        host = staging[: ids.shape[0], :width]
        host.copy_(ids, non_blocking=True)
        # The previous transfer was synchronized before reusing its staging buffer and event.
        ready = getattr(self, "_host_sample_ready", None)
        if ready is None:
            self._host_sample_ready = ready = torch.npu.Event()
        ready.record()
        ends = states.total_len.np[slots].copy()
        valid_counts = counts[valid_rows]
        self._pending_host_sample = _PendingSample(ready, host, valid_rows, slots, ends, valid_counts)
        # The next device step reads the last sampled IDs from device state.
        for slot, end, count in zip(slots, ends, valid_counts, strict=True):
            states.total_len.stage_write_elem(int(slot), int(end + count))
        return True

    def finish_sampled_history(self, scheduler_output, states):
        pending = getattr(self, "_pending_host_sample", None)
        if pending is None:
            return
        if (
            scheduler_output.finished_req_ids
            or scheduler_output.scheduled_new_reqs
            or scheduler_output.preempted_req_ids
        ):
            self.flush_sampled_history(states)

    def flush_sampled_history(self, states):
        pending = getattr(self, "_pending_host_sample", None)
        if pending is None:
            return
        ready, host, rows, slots, ends, counts = pending
        ready.synchronize()
        values = host.numpy()
        history = states.all_token_ids.cpu.numpy()
        if host.shape[1] == 1:
            history[slots, ends] = values[rows, 0]
        else:
            for row, slot, end, count in zip(rows, slots, ends, counts, strict=True):
                history[slot, end : end + count] = values[row, :count]
        states.last_sampled_tokens_cpu.numpy()[slots, 0] = values[rows, counts - 1]
        self._pending_host_sample = None

    @staticmethod
    def _can_stage_decode_ple(batch):
        # Padded graph rows must each represent exactly one token.
        return (
            getattr(batch, "is_single_token_decode", False)
            and not getattr(batch, "is_dummy", False)
            and batch.num_reqs_after_padding == batch.num_tokens_after_padding
        )

    def _decode_ple_inputs(self, batch, states, history):
        tokens = torch.from_numpy(states.last_sampled_tokens_cpu.numpy()[batch.idx_mapping_np[: batch.num_reqs], 0])
        padding = batch.num_tokens_after_padding - batch.num_reqs
        if padding:
            tokens = torch.nn.functional.pad(tokens, (0, padding))
            history = torch.nn.functional.pad(history, (0, 0, 0, padding), value=self.ngram_eos_token_id)
        return tokens, history

    def _snapshot_history(self, batch, states):
        """Read accepted host tokens in the current request order."""
        slots = batch.idx_mapping_np[: batch.num_reqs]
        ends = batch.num_computed_tokens_np[: batch.num_reqs]
        indices = ends[:, None] + np.arange(-self.ngram_context_len, 0)
        history = states.all_token_ids.cpu.numpy()[slots[:, None], np.maximum(indices, 0)]
        if np.any(indices < 0):
            history[indices < 0] = self.ngram_eos_token_id
        return torch.from_numpy(history)

    def _prepare_ngram_context(self, input_batch, req_states):
        # Only the host lookup needs accepted IDs. Let the previous step
        # overlap page staging, slot mappings and rotary position setup.
        self.flush_sampled_history(req_states)
        if input_batch.pcp is not None:
            return super()._prepare_ngram_context(input_batch, req_states)

        context = self.ngram_context
        num_reqs = input_batch.num_reqs
        if not num_reqs:
            context.fill_(self.ngram_eos_token_id)
            return context
        history = self._snapshot_history(input_batch, req_states)
        if self._graph_ple_layers and self._graph_ple_layers[0].ngram_embedding.use_310p_graph_rows:
            self._stage_ple_rows(input_batch, req_states, history)
            if not getattr(self, "_remote_ple_layers", ()):
                # All local layers consume staged embeddings directly.
                return context

        context[num_reqs:].fill_(self.ngram_eos_token_id)
        if context.device.type == "npu" and self.uses_sparse_qsa_graph:
            context[:num_reqs].copy_(history.pin_memory(), non_blocking=True)
        else:
            context[:num_reqs].copy_(history)
        return context

    def _stage_ple_rows(self, batch, states, history):
        from .ple import ple_ngram_ids

        if self._can_stage_decode_ple(batch):
            tokens, history = self._decode_ple_inputs(batch, states, history)
            starts = None
        else:
            tokens = batch.input_ids[: batch.num_tokens_after_padding].cpu()
            starts = getattr(batch, "query_start_loc_np", None)
            if starts is None:
                starts = batch.query_start_loc.cpu()
        for layer in self._graph_ple_layers:
            ids = ple_ngram_ids(
                tokens,
                starts,
                history,
                *layer.hash_constants_cpu,
                layer.eos_token_id,
                layer.heads_per_ngram,
                return_cpu=True,
            )
            layer.ngram_embedding.stage_310p_graph_rows(ids, non_blocking=True)
