from ctypes import c_int64

import torch
import vllm.envs as envs
from vllm.logger import logger
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
from vllm.v1.sample.sampler import Sampler

from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.sample.penalties import apply_all_penalties
from vllm_ascend.utils import global_stream, npu_stream_switch
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import _apply_top_k_top_p_pytorch
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p as apply_mrv2_top_k_top_p

DEFAULT_LOGPROBS_MODE = "raw_logprobs"

_SAMPLING_EPS = 1e-5


def random_sample(
    probs: torch.Tensor,
    generators: dict[int, torch.Generator],
) -> torch.Tensor:
    """Randomly sample from the probabilities.

    We use this function instead of torch.multinomial because torch.multinomial
    causes CPU-NPU synchronization.
    """
    # NOTE(woosuk): To batch-process the requests without their own seeds,
    # which is the common case, we first assume that every request does
    # not have its own seed. Then, we overwrite the values for the requests
    # that have their own seeds.
    with npu_stream_switch(global_stream()):
        q = torch.empty_like(probs)
        if len(generators) != probs.shape[0]:
            q.exponential_()
        if generators:
            # TODO(woosuk): This can be slow because we handle each request
            # one by one. Optimize this.
            for i, generator in generators.items():
                q[i].exponential_(generator=generator)
    torch.npu.current_stream().wait_stream(global_stream())
    q.record_stream(torch.npu.current_stream())
    return probs.div_(q).argmax(dim=-1).view(-1)


class AscendSampler(Sampler):
    @staticmethod
    def apply_penalties(
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        output_token_ids: list[list[int]],
    ) -> torch.Tensor:
        """Use Triton-Ascend penalties on NPU when Triton is available; else vLLM default."""
        if not HAS_TRITON:
            logger.warning_once(
                "[sample/sampler] Triton not available, falling back to vLLM default "
                "penalty implementation. Penalty performance may be degraded on NPU. "
            )
            return Sampler.apply_penalties(logits, sampling_metadata, output_token_ids)

        if sampling_metadata.no_penalties:
            return logits
        assert sampling_metadata.prompt_token_ids is not None
        return apply_all_penalties(
            logits,
            sampling_metadata.prompt_token_ids,
            sampling_metadata.presence_penalties,
            sampling_metadata.frequency_penalties,
            sampling_metadata.repetition_penalties,
            output_token_ids,
        )

    def __init__(self, logprobs_mode=DEFAULT_LOGPROBS_MODE):
        # TODO: support logprobs_mode in vllm-ascend
        super().__init__(logprobs_mode=logprobs_mode)
        self.topk_topp_sampler = AscendTopKTopPSampler(logprobs_mode=logprobs_mode)
        logger.debug(
            "[sample/sampler] AscendSampler initialized. logprobs_mode=%s, triton_available=%s",
            logprobs_mode,
            HAS_TRITON,
        )

    @staticmethod
    def greedy_sample(logits: torch.Tensor) -> torch.Tensor:
        return logits.argmax(dim=-1).view(-1)

    def sample_with_positions(
        self, logits: torch.Tensor, sampling_metadata: SamplingMetadata, positions: torch.Tensor
    ) -> SamplerOutput:
        # Pass the position through the upstream logits processor pipeline to
        # the final top-k/top-p sampler, for this call only.
        sampler = self.topk_topp_sampler
        sampler.seeded_positions = positions
        try:
            return self(logits, sampling_metadata)
        finally:
            sampler.seeded_positions = None


class AscendTopKTopPSampler(TopKTopPSampler):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.apply_top_k_top_p = apply_top_k_top_p
        self.seeded_positions: torch.Tensor | None = None

    def forward_native(self, logits, generators, k, p):
        """Override pytorch native implementation to torch_npu"""
        # when batch_invariant mode is enabled, we should use vllm's implementation.
        # or it will make batch_invariant mode not working.
        if envs.VLLM_BATCH_INVARIANT:
            logger.debug_once(
                "[sample/sampler] BATCH_INVARIANT mode enabled, "
                "falling back to vLLM native top-k/top-p implementation.",
            )
            return super().forward_native(logits, generators, k, p)

        if self.seeded_positions is not None and generators:
            sampled, logits = self._sample_with_mrv2_rng(logits, generators, k, p, self.seeded_positions)
        else:
            logits = self.apply_top_k_top_p(logits, k, p)
            sampled = random_sample(logits.softmax(dim=-1, dtype=torch.float32), generators)
        logits_to_return = None
        if self.logprobs_mode == "processed_logits":
            logits_to_return = logits
        elif self.logprobs_mode == "processed_logprobs":
            logits_to_return = logits.log_softmax(dim=-1, dtype=torch.float32)

        return sampled, logits_to_return

    def _sample_with_mrv2_rng(self, logits, generators, k, p, positions):
        # PyTorch exposes seeds as unsigned values, while MRV2 carries the
        # same bits in an int64 tensor.
        mapping = torch.tensor(list(generators), dtype=torch.int64, device="cpu", pin_memory=PIN_MEMORY).to(
            logits.device, non_blocking=True
        )
        seeds = torch.tensor(
            [c_int64(generator.initial_seed()).value for generator in generators.values()],
            dtype=torch.int64,
            device="cpu",
            pin_memory=PIN_MEMORY,
        ).to(logits.device, non_blocking=True)
        # MRV1 already applied each request's temperature to its logits.
        seeded_logits = apply_mrv2_top_k_top_p(
            logits.index_select(0, mapping),
            k.index_select(0, mapping) if k is not None else None,
            p.index_select(0, mapping) if p is not None else None,
        )
        seeded_tokens = categorical_sample(
            seeded_logits,
            torch.arange(len(generators), device=logits.device, dtype=torch.int32),
            torch.ones(len(generators), device=logits.device, dtype=torch.float32),
            seeds,
            positions.index_select(0, mapping),
            apply_temperature=False,
            is_drafting=False,
        )
        if len(generators) == logits.shape[0]:
            sampled = torch.empty_like(seeded_tokens)
        else:
            logits = self.apply_top_k_top_p(logits, k, p)
            sampled = random_sample(logits.softmax(dim=-1, dtype=torch.float32), {})
        sampled.index_copy_(0, mapping, seeded_tokens)
        logits.index_copy_(0, mapping, seeded_logits)
        return sampled, logits


# The sort-based masking implementation lives with the MRv2 worker so that it
# survives the planned removal of the MRv1 sampling package, and it is the only
# implementation: npu_top_k_top_p degrades severely (5-28ms) when k is large or
# the batch mixes k values, while sort+mask is consistently ~1ms. The previous
# hardware-capability dispatch therefore had two identical branches.
apply_top_k_top_p = _apply_top_k_top_p_pytorch
