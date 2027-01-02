# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# mypy: ignore-errors

"""MTP rejection sampler for 310P MRv2 (greedy + temperature, no Triton)."""

from __future__ import annotations

import numpy as np
import torch
from vllm.config import SpeculativeConfig
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_ascend._310p.worker.v2.input_batch import Ascend310PInputBatch
from vllm_ascend._310p.worker.v2.sample.logprob import gather_logprobs
from vllm_ascend._310p.worker.v2.sample.rejection_greedy import (
    rejection_greedy_sample_pytorch,
    rejection_greedy_sample_spec_len_1_pytorch,
)
from vllm_ascend._310p.worker.v2.spec_utils import (
    get_num_sampled_and_rejected_cpu,
    probabilistic_rejection_sample_cpu,
)
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.36.0"):
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler as ChainRejectionSampler
else:
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import ChainRejectionSampler

_SAMPLING_EPS = 1e-5
PLACEHOLDER_TOKEN_ID = -1


class RejectionSampler310V2(ChainRejectionSampler):
    """MTP rejection sampler for 310P MRv2.

    - ``temperature≈0``: greedy argmax verify on NPU.
    - ``temperature>0``: probabilistic verification with a one-hot draft,
      residual sampling after rejection, and device sampling for bonus tokens.
    """

    def __init__(
        self,
        sampler,
        spec_config: SpeculativeConfig,
        device: torch.device,
    ) -> None:
        super().__init__(sampler, spec_config, device)
        max_num_reqs = sampler.max_num_reqs
        self.device = device
        pin_memory = is_pin_memory_available()
        self.sampled_tokens_cpu = torch.empty(
            (max_num_reqs, self.num_speculative_steps + 1),
            dtype=torch.int32,
            device="cpu",
            pin_memory=pin_memory,
        )
        self.num_sampled_cpu = torch.empty(
            max_num_reqs,
            dtype=torch.int32,
            device="cpu",
            pin_memory=pin_memory,
        )
        self.num_rejected_cpu = torch.empty_like(self.num_sampled_cpu)
        # One D2H per step: (sampled | num_sampled | num_rejected) packed into a
        # single buffer, so the main stream pays one copy and one event instead
        # of three cross-stream copies on a helper stream.
        width = self.num_speculative_steps + 1
        self._packed_width = width + 2
        self._packed_dev = torch.empty(
            max_num_reqs * self._packed_width,
            dtype=torch.int32,
            device=device,
        )
        self._packed_cpu = torch.empty(
            max_num_reqs * self._packed_width,
            dtype=torch.int32,
            device="cpu",
            pin_memory=pin_memory,
        )
        self._copy_event = torch.npu.Event()
        self._copy_pending = False
        self._pending_num_reqs = 0
        # Pinned staging for the per-step chunked-prefill mask. A numpy source
        # is pageable, so ``.to(non_blocking=True)`` degenerates into a
        # stream-wide synchronous H2D.
        self._chunked_prefill_cpu = torch.empty(
            max_num_reqs,
            dtype=torch.bool,
            device="cpu",
            pin_memory=pin_memory,
        )

    def _build_logprobs_tensors(
        self,
        *,
        logits: torch.Tensor,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        cu_num_logits_np: np.ndarray,
        idx_mapping_np: np.ndarray,
    ):
        """Raw logprobs for emitted tokens (aligned with ``cu_num_logits`` rows).

        Triton-free stand-in for upstream ``RejectionSampler._get_logprobs_tensors``.
        Emitted token ``j`` of request ``r`` uses logits row ``cu[r] + j``.
        """
        max_num_logprobs = self.sampler._batch_max_num_logprobs(idx_mapping_np)
        if max_num_logprobs is None:
            return None
        num_reqs = int(num_sampled.shape[0])
        num_sampled_np = num_sampled.detach().to("cpu").numpy()
        sampled_cpu = sampled.detach().to("cpu")
        row_indices: list[int] = []
        token_ids: list[int] = []
        cu_num_generated_tokens = [0]
        for req_idx in range(num_reqs):
            n = int(num_sampled_np[req_idx])
            start = int(cu_num_logits_np[req_idx])
            for pos in range(n):
                tok = int(sampled_cpu[req_idx, pos].item())
                if tok < 0:
                    break
                row_indices.append(start + pos)
                token_ids.append(tok)
            cu_num_generated_tokens.append(len(token_ids))
        if not token_ids:
            return None
        rows = torch.tensor(row_indices, device=logits.device, dtype=torch.int64)
        tokens = torch.tensor(token_ids, device=logits.device, dtype=torch.int32)
        raw = torch.log_softmax(logits.index_select(0, rows), dim=-1, dtype=torch.float32)
        return gather_logprobs(raw, max_num_logprobs, tokens)._replace(
            cu_num_generated_tokens=cu_num_generated_tokens,
        )

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: Ascend310PInputBatch,
        draft_logits: torch.Tensor | None = None,
        num_drafts: torch.Tensor | None = None,
    ) -> SamplerOutput:
        if num_drafts is not None:
            raise NotImplementedError("310P cannot verify draft_early_exit placeholders.")
        del draft_logits
        num_reqs = input_batch.num_reqs
        idx_mapping_np = input_batch.idx_mapping_np
        expanded_idx_mapping = input_batch.expanded_idx_mapping
        input_ids = getattr(input_batch, "input_ids", None)
        logits_indices = getattr(input_batch, "logits_indices", None)
        if input_ids is not None and logits_indices is not None:
            input_ids = input_ids[logits_indices]
        processed = self.sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping_np,
            input_ids=input_ids,
            expanded_local_pos=getattr(input_batch, "expanded_local_pos", None),
        )

        temperature_np = getattr(self.sampler, "_temperature_np", None)
        if temperature_np is None:
            temperature_np = np.zeros(int(idx_mapping_np.max(initial=0)) + 1, dtype=np.float32)

        any_random = bool(np.any(temperature_np[idx_mapping_np] >= _SAMPLING_EPS))
        if any_random:
            assert input_ids is not None and logits_indices is not None
            # Read the exact token IDs fed into the model so probabilistic
            # verification never observes stale/zeroed host staging buffers.
            draft_sampled_cpu = input_ids.detach().to("cpu")
            source_generators = getattr(self.sampler, "_source_generators", {})
            # Persistent InputBatch arrays; slice to this step's request count.
            cu_num_logits_np = input_batch.cu_num_logits_np[: num_reqs + 1]
            idx_np = idx_mapping_np[:num_reqs]
            sampled, _, sampled_cpu, num_sampled_cpu = probabilistic_rejection_sample_cpu(
                processed,
                draft_sampled_cpu,
                cu_num_logits_np,
                self.num_speculative_steps,
                temperature_np,
                idx_np,
                source_generators,
            )
            num_sampled, num_rejected, num_sampled_cpu, num_rejected_cpu = get_num_sampled_and_rejected_cpu(
                num_sampled_cpu,
                input_batch.seq_lens_np[:num_reqs],
                cu_num_logits_np,
                idx_np,
                input_batch.prefill_len_np[:num_reqs],
                logits.device,
            )
            # Copy into preallocated buffers; do not assign (would shrink capacity).
            self.sampled_tokens_cpu[:num_reqs].copy_(sampled_cpu)
            self.num_sampled_cpu[:num_reqs].copy_(num_sampled_cpu)
            self.num_rejected_cpu[:num_reqs].copy_(num_rejected_cpu)
            self._copy_pending = False
            logprobs_tensors = self._build_logprobs_tensors(
                logits=logits,
                sampled=sampled,
                num_sampled=num_sampled,
                cu_num_logits_np=cu_num_logits_np,
                idx_mapping_np=idx_mapping_np,
            )
            return SamplerOutput(
                sampled_token_ids=sampled,
                logprobs_tensors=logprobs_tensors,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )

        cu_num_logits_np = input_batch.cu_num_logits_np
        num_draft_tokens = (cu_num_logits_np[1 : num_reqs + 1] - cu_num_logits_np[:num_reqs] - 1).tolist()
        cu_num_logits = input_batch.cu_num_logits[: num_reqs + 1]
        draft_counts = cu_num_logits[1:] - cu_num_logits[:-1] - 1
        cu_num_draft_tokens = cu_num_logits[1:] - torch.arange(1, num_reqs + 1, dtype=torch.int32, device=logits.device)

        if min(num_draft_tokens) == 1 and max(num_draft_tokens) == 1:
            # MTP1: every request contributes one target row and one draft row.
            target_rows = cu_num_logits[:-1].to(torch.int64)
        else:
            # Variable/MTP2+: remove one interleaved bonus row per request.
            total_draft_tokens = int(sum(num_draft_tokens))
            if min(num_draft_tokens) == max(num_draft_tokens):
                token_req_ids = torch.arange(num_reqs, device=logits.device).repeat_interleave(num_draft_tokens[0])
            else:
                token_req_ids = torch.repeat_interleave(
                    torch.arange(num_reqs, device=logits.device), draft_counts, output_size=total_draft_tokens
                )
            target_rows = torch.arange(total_draft_tokens, device=logits.device) + token_req_ids
        draft_rows = target_rows + 1
        bonus_rows = (cu_num_logits[1:] - 1).to(torch.int64)

        sampled_inputs = input_batch.input_ids[input_batch.logits_indices]
        draft_token_ids = sampled_inputs.index_select(0, draft_rows)
        greedy_tokens = processed.argmax(dim=-1).to(torch.int32)
        target_argmax = greedy_tokens.index_select(0, target_rows)
        bonus_token_ids = greedy_tokens.index_select(0, bonus_rows).view(-1, 1)
        sampled = torch.full(
            (num_reqs, self.num_speculative_steps + 1),
            PLACEHOLDER_TOKEN_ID,
            dtype=torch.int32,
            device=logits.device,
        )
        if min(num_draft_tokens) == 1 and max(num_draft_tokens) == 1:
            rejection_greedy_sample_spec_len_1_pytorch(
                sampled,
                draft_token_ids,
                target_argmax,
                bonus_token_ids,
            )
        else:
            rejection_greedy_sample_pytorch(
                sampled,
                cu_num_draft_tokens,
                draft_token_ids,
                target_argmax,
                bonus_token_ids,
                num_draft_tokens,
                self.num_speculative_steps,
            )

        num_sampled = (sampled != -1).sum(dim=1).to(torch.int32)
        num_logits = cu_num_logits[1:] - cu_num_logits[:-1]
        chunked_prefill_np = input_batch.seq_lens_np[:num_reqs] < input_batch.prefill_len_np[:num_reqs]
        self._chunked_prefill_cpu[:num_reqs].copy_(torch.from_numpy(chunked_prefill_np))
        is_chunked_prefill = self._chunked_prefill_cpu[:num_reqs].to(device=self.device, non_blocking=True)
        num_sampled = torch.where(is_chunked_prefill, 0, num_sampled)
        num_rejected = torch.where(
            is_chunked_prefill,
            0,
            num_logits.to(torch.int32) - num_sampled,
        )

        logprobs_tensors = self._build_logprobs_tensors(
            logits=logits,
            sampled=sampled,
            num_sampled=num_sampled,
            cu_num_logits_np=cu_num_logits_np[: num_reqs + 1],
            idx_mapping_np=idx_mapping_np,
        )

        width = self.num_speculative_steps + 1
        head = num_reqs * width
        packed_len = head + 2 * num_reqs
        self._packed_dev[:head].copy_(sampled.reshape(-1))
        self._packed_dev[head : head + num_reqs].copy_(num_sampled)
        self._packed_dev[head + num_reqs : packed_len].copy_(num_rejected)
        self._packed_cpu[:packed_len].copy_(self._packed_dev[:packed_len], non_blocking=True)
        self._copy_event.record()
        self._copy_pending = True
        self._pending_num_reqs = num_reqs
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def synchronize_cpu(self) -> None:
        if self._copy_pending:
            self._copy_event.synchronize()
            num_reqs = self._pending_num_reqs
            width = self.num_speculative_steps + 1
            head = num_reqs * width
            self.sampled_tokens_cpu[:num_reqs].copy_(self._packed_cpu[:head].view(num_reqs, width))
            self.num_sampled_cpu[:num_reqs].copy_(self._packed_cpu[head : head + num_reqs])
            self.num_rejected_cpu[:num_reqs].copy_(self._packed_cpu[head + num_reqs : head + 2 * num_reqs])
            self._copy_pending = False
