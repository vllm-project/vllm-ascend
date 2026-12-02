# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""ACLGraph runner capturing target LM-head logits, sampling, and speculative verification."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import graph_capture
from vllm.logger import logger
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler, get_max_chunk_logits

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.utils import lmhead_tp_enable
from vllm_ascend.worker.v2.sample.gumbel import apply_temperature
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample


def _is_int(value: Any, *, min_value: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= min_value


@dataclass(frozen=True)
class TargetSamplingGraphBucket:
    """Captured graph capacity for regular sampling or speculative verification."""

    num_reqs: int
    num_logits: int
    speculative: bool

    @property
    def capture_logits(self) -> int:
        """Projected logit rows inside the graph (speculative keeps +1 sentinel row)."""
        return self.num_logits + 1 if self.speculative else self.num_logits


@dataclass
class _PersistentBuffers:
    """Fixed-address device I/O buffers allocated outside the shared graph pool."""

    hidden: torch.Tensor
    idx_mapping: torch.Tensor
    expanded_idx_mapping: torch.Tensor
    expanded_local_pos: torch.Tensor
    cu_num_logits: torch.Tensor
    seq_lens: torch.Tensor
    pos: torch.Tensor
    draft_sampled: torch.Tensor
    temp: torch.Tensor
    seed: torch.Tensor
    prefill_len: torch.Tensor
    ones_num_sampled: torch.Tensor
    regular_sampled_out: torch.Tensor | None
    spec_sampled_out: torch.Tensor | None
    num_sampled_out: torch.Tensor
    num_rejected_out: torch.Tensor

    @classmethod
    def allocate(
        cls,
        *,
        device: torch.device,
        max_num_reqs: int,
        hidden_size: int,
        hidden_dtype: torch.dtype,
        num_speculative_steps: int,
        regular_buckets: Sequence[TargetSamplingGraphBucket],
        spec_buckets: Sequence[TargetSamplingGraphBucket],
    ) -> _PersistentBuffers:
        all_buckets = [*regular_buckets, *spec_buckets]
        max_reqs = max((b.num_reqs for b in all_buckets), default=0)
        max_logits = max((b.capture_logits for b in all_buckets), default=0)
        max_reg_reqs = max((b.num_reqs for b in regular_buckets), default=0)
        max_spec_reqs = max((b.num_reqs for b in spec_buckets), default=0)
        sentinel = max_num_reqs
        return cls(
            hidden=torch.zeros((max_logits, hidden_size), dtype=hidden_dtype, device=device),
            idx_mapping=torch.full((max_reqs,), sentinel, dtype=torch.int64, device=device),
            expanded_idx_mapping=torch.full((max_logits,), sentinel, dtype=torch.int64, device=device),
            expanded_local_pos=torch.zeros((max_logits,), dtype=torch.int32, device=device),
            cu_num_logits=torch.zeros((max_reqs + 1,), dtype=torch.int32, device=device),
            seq_lens=torch.zeros((max_reqs,), dtype=torch.int32, device=device),
            pos=torch.zeros((max_logits,), dtype=torch.int64, device=device),
            # +1 slot beyond capture_logits keeps draft_sampled[L + 1] in bounds.
            draft_sampled=torch.full((max_logits + 1,), -1, dtype=torch.int32, device=device),
            # Sentinel slot `max_num_reqs` stays permanently 0.0 / 0 so padded
            # requests become zero-work no-ops across temperature and resample kernels.
            temp=torch.zeros((max_num_reqs + 1,), dtype=torch.float32, device=device),
            seed=torch.zeros((max_num_reqs + 1,), dtype=torch.int64, device=device),
            prefill_len=torch.zeros((max_num_reqs + 1,), dtype=torch.int32, device=device),
            ones_num_sampled=torch.ones((max_reqs,), dtype=torch.int32, device=device),
            regular_sampled_out=(
                torch.zeros((max_reg_reqs, 1), dtype=torch.int64, device=device) if max_reg_reqs > 0 else None
            ),
            spec_sampled_out=(
                torch.zeros((max_spec_reqs, num_speculative_steps + 1), dtype=torch.int64, device=device)
                if max_spec_reqs > 0
                else None
            ),
            num_sampled_out=torch.zeros((max_reqs,), dtype=torch.int32, device=device),
            num_rejected_out=torch.zeros((max_reqs,), dtype=torch.int32, device=device),
        )


def build_target_sampling_buckets(
    capture_sizes: Sequence[int] | None,
    *,
    max_num_reqs: int,
    max_num_tokens: int,
    decode_query_len: int,
    max_chunk_logits: int,
    include_speculative: bool,
) -> tuple[tuple[TargetSamplingGraphBucket, ...], tuple[TargetSamplingGraphBucket, ...]]:
    """Build sorted regular and variable-length speculative ACLGraph buckets."""
    for name, val in (
        ("max_num_reqs", max_num_reqs),
        ("max_num_tokens", max_num_tokens),
        ("decode_query_len", decode_query_len),
        ("max_chunk_logits", max_chunk_logits),
    ):
        if not _is_int(val, min_value=1):
            raise ValueError(f"{name} must be a positive int, got {val!r}")

    if not capture_sizes:
        return (), ()

    regular_limit = min(max_num_reqs, max_num_tokens)
    req_sizes = sorted({min(size, regular_limit) for size in capture_sizes if _is_int(size, min_value=1)})
    regular_buckets = tuple(TargetSamplingGraphBucket(size, size, False) for size in req_sizes)
    if not include_speculative or decode_query_len <= 1:
        return regular_buckets, ()

    # Reserve one sentinel logit row inside the FP32 chunk budget.
    spec_logit_limit = min(max_num_tokens, max_chunk_logits - 1)
    if spec_logit_limit < 2:
        return regular_buckets, ()

    spec_list: list[TargetSamplingGraphBucket] = []
    seen_spec: set[tuple[int, int]] = set()
    for req_size in req_sizes:
        num_logits = min(req_size * decode_query_len, spec_logit_limit)
        if num_logits >= max(2, req_size) and (req_size, num_logits) not in seen_spec:
            seen_spec.add((req_size, num_logits))
            spec_list.append(TargetSamplingGraphBucket(req_size, num_logits, True))
    return regular_buckets, tuple(spec_list)


def extract_unsharded_draft_logits(draft_logits: Any) -> tuple[bool, torch.Tensor | None]:
    """Unwrap an unsharded draft logits cache for in-place graph reads."""
    if draft_logits is None:
        return True, None
    if isinstance(draft_logits, torch.Tensor):
        return True, draft_logits
    if getattr(draft_logits, "row_mapping", None) is not None:
        return False, None
    values = getattr(draft_logits, "values", None)
    return (True, values) if isinstance(values, torch.Tensor) else (False, None)


class TargetSamplingAclGraphRunner:
    """Capture target ``compute_sample_logits`` + sampling / verification in ACLGraphs.

    Temporary logits, FP32 temperature-scaled logits, and reduction scratch live
    inside the shared global graph pool; only compact selected hidden states,
    step metadata, and sampled outputs persist outside the pool.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        max_num_reqs: int,
        max_num_tokens: int,
        vocab_size: int,
        hidden_size: int,
        hidden_dtype: torch.dtype,
        decode_query_len: int,
        num_speculative_steps: int,
    ) -> None:
        if not _is_int(vocab_size, min_value=1):
            raise ValueError(f"vocab_size must be a positive int, got {vocab_size!r}")
        if not _is_int(hidden_size, min_value=1):
            raise ValueError(f"hidden_size must be a positive int, got {hidden_size!r}")
        if not _is_int(num_speculative_steps, min_value=0):
            raise ValueError(f"num_speculative_steps must be a non-negative int, got {num_speculative_steps!r}")

        self.vllm_config = vllm_config
        self.device = device
        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.hidden_dtype = hidden_dtype
        self.decode_query_len = decode_query_len
        self.num_speculative_steps = num_speculative_steps
        self._sentinel_req_idx = max_num_reqs

        self._disabled = False
        self._captured = False
        self._spec_captured = False
        self._regular_buckets: tuple[TargetSamplingGraphBucket, ...] = ()
        self._regular_req_sizes: list[int] = []
        self._spec_buckets: tuple[TargetSamplingGraphBucket, ...] = ()
        self._graphs: dict[TargetSamplingGraphBucket, Any] = {}
        self._buffers: _PersistentBuffers | None = None
        self._draft_logits_sig: tuple[int, tuple[int, ...], torch.dtype] | None = None

    @property
    def is_captured(self) -> bool:
        return self._captured and not self._disabled

    @property
    def regular_buckets(self) -> tuple[TargetSamplingGraphBucket, ...]:
        return self._regular_buckets

    @property
    def spec_buckets(self) -> tuple[TargetSamplingGraphBucket, ...]:
        return self._spec_buckets

    @staticmethod
    def is_supported_runner(
        *,
        sampler: Any,
        rejection_sampler: Any,
        model_state: Any,
        batch_sharder: Any = None,
        pcp_manager: Any = None,
        lora_config: Any = None,
    ) -> tuple[bool, bool]:
        """Return ``(supports_regular, supports_speculative)`` for this runner."""
        if (
            sampler is None
            or type(sampler) is not Sampler
            or sampler.compute_nans
            or sampler.use_fp64_gumbel
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
            or lmhead_tp_enable()
            or batch_sharder is not None
            or pcp_manager is not None
            or lora_config is not None
            or getattr(model_state, "num_new_sampled_tokens_per_step", 1) != 1
        ):
            return False, False
        if rejection_sampler is None:
            return True, False

        rej_cfg = get_ascend_config().rejection_sampler_config
        supports_spec = (
            type(rejection_sampler) is RejectionSampler
            and not rejection_sampler.use_block_verification
            and not rejection_sampler.enable_adaptive_verification
            and not rej_cfg.enable_entropy_verify
            and rejection_sampler.synthetic_conditional_rates is None
            and rejection_sampler.fly_window_size == 0
            and rejection_sampler.watermark_key is None
        )
        return True, supports_spec

    def select_bucket(self, num_reqs: int, num_logits: int, *, speculative: bool) -> TargetSamplingGraphBucket | None:
        """Select the smallest captured bucket covering ``(num_reqs, num_logits)``."""
        if num_reqs <= 0 or num_logits <= 0:
            return None
        if not speculative:
            if num_logits != num_reqs:
                return None
            idx = bisect_left(self._regular_req_sizes, num_reqs)
            return self._regular_buckets[idx] if idx < len(self._regular_buckets) else None
        for bucket in self._spec_buckets:
            if bucket.num_reqs >= num_reqs and bucket.num_logits >= num_logits:
                return bucket
        return None

    def can_replay(
        self,
        *,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: Any,
        sampler: Any,
        rejection_sampler: Any,
        draft_logits: Any,
        batch_sharder: Any = None,
        pcp_manager: Any = None,
        lora_config: Any = None,
        model_state: Any = None,
    ) -> bool:
        """Check whether the current step can safely replay a captured graph."""
        if not self.is_captured or self._buffers is None:
            return False
        if (
            hidden_states.ndim != 2
            or hidden_states.shape[1] != self.hidden_size
            or hidden_states.dtype != self.hidden_dtype
            or hidden_states.device != self.device
        ):
            return False
        if grammar_output is not None and bool(getattr(grammar_output, "structured_output_request_ids", ())):
            return False

        supports_reg, supports_spec = self.is_supported_runner(
            sampler=sampler,
            rejection_sampler=rejection_sampler,
            model_state=model_state,
            batch_sharder=batch_sharder,
            pcp_manager=pcp_manager,
            lora_config=lora_config,
        )
        num_reqs, num_logits = input_batch.num_reqs, int(input_batch.logits_indices.shape[0])
        if not supports_reg or num_reqs <= 0 or num_logits <= 0:
            return False

        idx_mapping_np = input_batch.idx_mapping_np
        if sampler.get_logprobs_dims(idx_mapping_np) is not None or bool(
            np.any(sampler.may_mask_logits[idx_mapping_np])
        ):
            return False

        speculative = input_batch.num_draft_tokens > 0 and rejection_sampler is not None
        if speculative:
            if not supports_spec or not self._spec_captured:
                return False
            supported_draft, draft_tensor = extract_unsharded_draft_logits(draft_logits)
            if not supported_draft:
                return False
            live_sig = (
                (draft_tensor.data_ptr(), tuple(draft_tensor.shape), draft_tensor.dtype)
                if draft_tensor is not None
                else None
            )
            if live_sig != self._draft_logits_sig:
                return False

        return self.select_bucket(num_reqs, num_logits, speculative=speculative) is not None

    def _seed_dummy_inputs(self, bucket: TargetSamplingGraphBucket) -> None:
        buf = self._buffers
        assert buf is not None
        b_reqs, cap_logits = bucket.num_reqs, bucket.capture_logits
        buf.hidden[:cap_logits].zero_()
        buf.temp.zero_()
        buf.seed.zero_()
        buf.prefill_len.zero_()
        buf.pos[:cap_logits].zero_()
        buf.cu_num_logits[: b_reqs + 1].copy_(
            torch.arange(b_reqs + 1, dtype=torch.int32, device=self.device), non_blocking=True
        )
        buf.seq_lens[:b_reqs].fill_(1)
        if bucket.speculative:
            buf.idx_mapping[:b_reqs].zero_()
            buf.expanded_idx_mapping[:b_reqs].zero_()
            buf.expanded_idx_mapping[b_reqs:cap_logits].fill_(self._sentinel_req_idx)
            buf.expanded_local_pos[:cap_logits].zero_()
            buf.draft_sampled[: cap_logits + 1].fill_(-1)
        else:
            buf.idx_mapping[:b_reqs].fill_(self._sentinel_req_idx)

    def _run_bucket_body(
        self,
        bucket: TargetSamplingGraphBucket,
        model_state: Any,
        draft_logits_tensor: torch.Tensor | None,
    ) -> None:
        buf = self._buffers
        assert buf is not None
        b_reqs, cap_logits = bucket.num_reqs, bucket.capture_logits
        logits = model_state.compute_sample_logits(buf.hidden[:cap_logits])
        if not bucket.speculative:
            assert buf.regular_sampled_out is not None
            sampled = categorical_sample(
                logits,
                buf.idx_mapping[:b_reqs],
                buf.temp,
                buf.seed,
                buf.pos[:b_reqs],
                apply_temperature=True,
                is_drafting=False,
                use_fp64=False,
            )
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                buf.ones_num_sampled[:b_reqs].clone(),
                buf.seq_lens[:b_reqs],
                buf.cu_num_logits[: b_reqs + 1],
                buf.idx_mapping[:b_reqs],
                buf.prefill_len,
            )
            buf.regular_sampled_out[:b_reqs, 0].copy_(sampled)
        else:
            assert buf.spec_sampled_out is not None
            if logits.dtype != torch.float32:
                logits = logits.to(torch.float32)
            apply_temperature(logits, buf.expanded_idx_mapping[:cap_logits], buf.temp)
            sampled, num_sampled = rejection_sample(
                logits,
                draft_logits_tensor,
                buf.draft_sampled[: cap_logits + 1],
                buf.cu_num_logits[: b_reqs + 1],
                buf.pos[:cap_logits],
                buf.idx_mapping[:b_reqs],
                buf.expanded_idx_mapping[:cap_logits],
                buf.expanded_local_pos[:cap_logits],
                buf.temp,
                buf.seed,
                self.num_speculative_steps,
                None,
                use_fp64=False,
                use_block_verification=False,
                use_entropy_verify=False,
            )
            num_sampled, num_rejected = get_num_sampled_and_rejected(
                num_sampled,
                buf.seq_lens[:b_reqs],
                buf.cu_num_logits[: b_reqs + 1],
                buf.idx_mapping[:b_reqs],
                buf.prefill_len,
            )
            buf.spec_sampled_out[:b_reqs].copy_(sampled)
        buf.num_sampled_out[:b_reqs].copy_(num_sampled)
        buf.num_rejected_out[:b_reqs].copy_(num_rejected)

    def _capture_single_bucket(
        self,
        bucket: TargetSamplingGraphBucket,
        *,
        model_state: Any,
        draft_tensor: torch.Tensor | None,
        graph_pool: tuple[int, int] | None,
        stream: Any,
    ) -> Any:
        self._seed_dummy_inputs(bucket)
        self._run_bucket_body(bucket, model_state, draft_tensor)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with (
            capture_pool(graph_pool, self.vllm_config) as active_pool,
            torch.npu.graph(graph, pool=active_pool, stream=stream),
        ):
            self._run_bucket_body(bucket, model_state, draft_tensor)
        return graph

    @torch.inference_mode()
    def capture(
        self,
        *,
        model_state: Any,
        sampler: Any,
        rejection_sampler: Any,
        draft_logits: Any,
        capture_sizes: Sequence[int] | None,
        graph_pool: tuple[int, int] | None,
        capture_stream: Any = None,
        batch_sharder: Any = None,
        pcp_manager: Any = None,
        lora_config: Any = None,
        profile_only: bool = False,
    ) -> bool:
        """Capture regular and speculative target-sampling ACLGraphs into ``graph_pool``."""
        self.destroy()
        supports_reg, supports_spec = self.is_supported_runner(
            sampler=sampler,
            rejection_sampler=rejection_sampler,
            model_state=model_state,
            batch_sharder=batch_sharder,
            pcp_manager=pcp_manager,
            lora_config=lora_config,
        )
        if not supports_reg:
            return False

        draft_ok, draft_tensor = extract_unsharded_draft_logits(draft_logits) if supports_spec else (False, None)
        reg_buckets, spec_buckets = build_target_sampling_buckets(
            capture_sizes,
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            decode_query_len=self.decode_query_len,
            max_chunk_logits=get_max_chunk_logits(self.vocab_size),
            include_speculative=supports_spec and draft_ok and self.num_speculative_steps > 0,
        )
        if not reg_buckets and not spec_buckets:
            return False

        parallel_config = getattr(self.vllm_config, "parallel_config", None)
        tp_size = parallel_config.tensor_parallel_size if parallel_config is not None else 1
        try:
            # Allocate persistent I/O outside inference mode so replays can stage
            # inputs even if a caller invokes replay() outside inference_mode().
            with torch.inference_mode(False):
                self._buffers = _PersistentBuffers.allocate(
                    device=self.device,
                    max_num_reqs=self.max_num_reqs,
                    hidden_size=self.hidden_size,
                    hidden_dtype=self.hidden_dtype,
                    num_speculative_steps=self.num_speculative_steps,
                    regular_buckets=reg_buckets,
                    spec_buckets=spec_buckets,
                )
            if profile_only:
                # Peak pool allocation is bounded by the widest regular and speculative buckets.
                peak_buckets = (reg_buckets[-1] if reg_buckets else None, spec_buckets[-1] if spec_buckets else None)
                candidates = [b for b in peak_buckets if b is not None]
            else:
                candidates = [*reg_buckets, *spec_buckets]
            ordered = sorted(candidates, key=lambda b: (b.capture_logits, b.num_reqs, int(b.speculative)), reverse=True)
            with set_current_vllm_config(self.vllm_config), graph_capture(self.device, capture_stream) as context:
                for bucket in ordered:
                    self._graphs[bucket] = self._capture_single_bucket(
                        bucket,
                        model_state=model_state,
                        draft_tensor=draft_tensor,
                        graph_pool=graph_pool,
                        stream=context.stream,
                    )

            self._regular_buckets = reg_buckets
            self._regular_req_sizes = [b.num_reqs for b in reg_buckets]
            self._spec_buckets = spec_buckets
            self._spec_captured = bool(spec_buckets)
            self._draft_logits_sig = (
                (draft_tensor.data_ptr(), tuple(draft_tensor.shape), draft_tensor.dtype)
                if draft_tensor is not None and self._spec_captured
                else None
            )
            self._captured = True
            self._disabled = False
            if not profile_only:
                logger.info(
                    "Captured target sampling ACLGraphs (regular=%d buckets, speculative=%d buckets).",
                    len(self._regular_buckets),
                    len(self._spec_buckets),
                )
            return True
        except Exception as exc:
            self.destroy()
            self._disabled = True
            if tp_size > 1:
                # Under TP > 1, swallowing a capture failure locally can diverge
                # ranks on LM-head collectives and hang HCCL.
                raise
            logger.warning("Target sampling ACLGraph capture failed; falling back to eager sampling: %s", exc)
            return False

    def _stage_inputs(
        self,
        bucket: TargetSamplingGraphBucket,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        sampler: Sampler,
        req_states: Any,
    ) -> None:
        buf = self._buffers
        assert buf is not None
        num_reqs = input_batch.num_reqs
        logits_indices = input_batch.logits_indices
        num_logits = int(logits_indices.shape[0])
        b_reqs, cap_logits = bucket.num_reqs, bucket.capture_logits

        torch.index_select(hidden_states, 0, logits_indices, out=buf.hidden[:num_logits])
        if num_logits < cap_logits:
            buf.hidden[num_logits:cap_logits].zero_()
        buf.temp[: self.max_num_reqs].copy_(sampler.sampling_states.temperature.gpu, non_blocking=True)
        buf.seed[: self.max_num_reqs].copy_(sampler.sampling_states.seeds.gpu, non_blocking=True)
        buf.prefill_len[: self.max_num_reqs].copy_(req_states.prefill_len.gpu, non_blocking=True)

        buf.idx_mapping[:num_reqs].copy_(input_batch.idx_mapping, non_blocking=True)
        buf.cu_num_logits[: num_reqs + 1].copy_(input_batch.cu_num_logits, non_blocking=True)
        buf.seq_lens[:num_reqs].copy_(input_batch.seq_lens[:num_reqs], non_blocking=True)
        if num_reqs < b_reqs:
            buf.idx_mapping[num_reqs:b_reqs].fill_(self._sentinel_req_idx)
            buf.cu_num_logits[num_reqs + 1 : b_reqs + 1].fill_(num_logits)
            buf.seq_lens[num_reqs:b_reqs].zero_()

        live_pos = torch.index_select(input_batch.positions, 0, logits_indices)
        buf.pos[:num_logits].copy_(live_pos, non_blocking=True)
        if num_logits < cap_logits:
            buf.pos[num_logits:cap_logits].zero_()

        if bucket.speculative:
            expanded_idx = input_batch.expanded_idx_mapping
            expanded_local_pos = input_batch.expanded_local_pos
            buf.expanded_idx_mapping[:num_logits].copy_(expanded_idx, non_blocking=True)
            buf.expanded_local_pos[:num_logits].copy_(expanded_local_pos, non_blocking=True)
            if num_logits < cap_logits:
                buf.expanded_idx_mapping[num_logits:cap_logits].fill_(self._sentinel_req_idx)
                # Zeroing trailing local positions marks row L - 1 and padded
                # rows as bonus logits so the stats kernel skips them immediately.
                buf.expanded_local_pos[num_logits:cap_logits].zero_()

            live_tokens = torch.index_select(input_batch.input_ids, 0, logits_indices)
            live_prefill_len = torch.index_select(req_states.prefill_len.gpu, 0, expanded_idx)
            is_placeholder = (expanded_local_pos > 0) & (live_pos - expanded_local_pos < live_prefill_len)
            live_tokens.masked_fill_(is_placeholder, -1)
            buf.draft_sampled[:num_logits].copy_(live_tokens, non_blocking=True)
            buf.draft_sampled[num_logits : cap_logits + 1].fill_(-1)

    @torch.inference_mode()
    def replay(
        self,
        *,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        sampler: Sampler,
        req_states: Any,
        speculative: bool,
        output_copy_stream: Any = None,
        pp_broadcast_stream: Any = None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        """Stage per-step inputs, replay the matching ACLGraph, and slice outputs."""
        buf = self._buffers
        assert buf is not None
        num_reqs = input_batch.num_reqs
        num_logits = int(input_batch.logits_indices.shape[0])
        bucket = self.select_bucket(num_reqs, num_logits, speculative=speculative)
        if bucket is None or bucket not in self._graphs:
            raise RuntimeError(
                f"No captured target sampling ACLGraph for num_reqs={num_reqs}, "
                f"num_logits={num_logits}, speculative={speculative}."
            )

        # Wait on prior async consumers before overwriting persistent outputs.
        if output_copy_stream is not None or pp_broadcast_stream is not None:
            current_stream = torch.npu.current_stream()
            if output_copy_stream is not None:
                current_stream.wait_stream(output_copy_stream)
            if pp_broadcast_stream is not None:
                current_stream.wait_stream(pp_broadcast_stream)

        self._stage_inputs(bucket, hidden_states, input_batch, sampler, req_states)
        self._graphs[bucket].replay()

        sampled_buf = buf.spec_sampled_out if speculative else buf.regular_sampled_out
        assert sampled_buf is not None
        sampled_token_ids = sampled_buf[:num_reqs]
        num_sampled = buf.num_sampled_out[:num_reqs]
        num_rejected = buf.num_rejected_out[:num_reqs]
        return (
            SamplerOutput(
                sampled_token_ids=sampled_token_ids,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                sampling_mask_tensors=None,
            ),
            num_sampled,
            num_rejected,
        )

    def destroy(self) -> None:
        """Release all captured graphs and persistent buffers."""
        self._graphs.clear()
        self._regular_buckets = ()
        self._regular_req_sizes = []
        self._spec_buckets = ()
        self._captured = False
        self._spec_captured = False
        self._draft_logits_sig = None
        self._buffers = None
