# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from ..spec_decode.loopmax.config import is_loopmax, use_batch_invariant_verification
from .default import AscendModelState


class HuginnModelState(AscendModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.config = vllm_config.model_config.hf_config
        self.defer_loopmax_verification = (
            is_loopmax(getattr(vllm_config, "speculative_config", None)) and not use_batch_invariant_verification()
        )
        self.overrides: dict[str, int] = {}
        self.prompts: dict[str, int] = {}
        self.latents: dict[str, torch.Tensor] = {}
        self.pending: dict[str, int] = {}
        # Stable addresses for graph capture. Long eager prefill uses scratch
        # space sized to the actual batch only when a latent is needed.
        self.buffer = torch.zeros(self.max_num_reqs, self.config.hidden_size, dtype=self.dtype, device=device)
        self.mask = torch.zeros(self.max_num_reqs, 1, dtype=torch.bool, device=device)
        self.output_buffer = None

    def custom_sampler(self, sampler):
        spec = self.vllm_config.speculative_config
        if is_loopmax(spec) and spec.draft_sample_method == "probabilistic":
            from ..spec_decode.loopmax.sampler import LoopMaxRejectionSampler

            return sampler, LoopMaxRejectionSampler(sampler, spec, self.device)
        return super().custom_sampler(sampler)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        depth = self.config.request_steps(new_req_data.sampling_params)
        if self.config.continuous_compute(new_req_data.sampling_params):
            self.prompts[new_req_data.req_id] = new_req_data.prompt_len
        if depth != self.config.mean_recurrence:
            self.overrides[new_req_data.req_id] = depth

    def remove_request(self, req_id):
        self.overrides.pop(req_id, None)
        self.prompts.pop(req_id, None)
        self.latents.pop(req_id, None)
        self.pending.pop(req_id, None)
        super().remove_request(req_id)

    capture_steps: int | None = None

    def batch_steps(self, req_ids):
        default = self.config.mean_recurrence
        if not self.overrides:
            return default
        depths = {self.overrides.get(req_id, default) for req_id in req_ids}
        if len(depths) > 1:
            return None
        return next(iter(depths), default)

    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if num_tokens <= self.max_num_reqs:
            inputs.update(latent_buffer=self.buffer[:num_tokens], latent_mask=self.mask[:num_tokens])
        if self.capture_steps is not None:
            inputs["num_steps"] = self.capture_steps
        return inputs

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        if getattr(input_batch, "is_dummy", False):
            return inputs
        if self.defer_loopmax_verification and input_batch.num_draft_tokens:
            # The verifier runs native decode only over the matching draft prefix.
            inputs["defer_loopmax_verification"] = True
            return inputs
        self._prepare_latents(input_batch, inputs)
        if not self.overrides:
            return inputs
        # Use the final runner order, including all rows of each prefill chunk.
        spans: dict[int, list[tuple[int, int]]] = {}
        for i, req_id in enumerate(input_batch.req_ids):
            depth = self.overrides.get(req_id, self.config.mean_recurrence)
            start, end = input_batch.query_start_loc_np[i : i + 2]
            spans.setdefault(depth, []).append((int(start), int(end)))
        if spans:
            inputs["num_steps"] = max(spans)
            if len(spans) > 1:
                inputs["step_spans"] = spans
        return inputs

    def _prepare_latents(self, batch, inputs):
        # A captured graph reads the mask even on a regular decode batch.
        self.mask.zero_()
        if not self.prompts:
            return
        for i, req_id in enumerate(batch.req_ids):
            if req_id not in self.prompts:
                continue
            start, end = map(int, batch.query_start_loc_np[i : i + 2])
            computed = int(batch.num_computed_prefill_tokens_np[i])
            prompt = self.prompts[req_id]
            if computed + end - start < prompt:
                continue
            self.pending[req_id] = end - 1

        if not self.pending:
            return
        count = batch.num_tokens_after_padding
        if count <= self.max_num_reqs:
            buffer, mask = self.buffer[:count], self.mask[:count]
        else:
            buffer = self.buffer.new_empty((count, self.config.hidden_size))
            mask = self.mask.new_zeros((count, 1))
        for req_id, row in self.pending.items():
            previous = self.latents.get(req_id)
            if previous is not None:
                buffer[row].copy_(previous)
                mask[row].fill_(True)
        self.output_buffer = buffer
        inputs.update(latent_buffer=buffer, latent_mask=mask)

    def finish_execution(self, *, failed):
        try:
            if not failed and self.output_buffer is not None:
                for req_id, row in self.pending.items():
                    # Never keep a view of a replay buffer or a prefill chunk.
                    self.latents[req_id] = self.output_buffer[row].clone()
        finally:
            self.pending.clear()
            self.output_buffer = None
            super().finish_execution(failed=failed)
