# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm import envs
from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import SpeculativeConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

BLOCK_SIZE = 16
SHALLOW_DEPTH = 8
FULL_DEPTH = 32
MIN_MATCH = 8
MAX_DRAFT_TOKENS = 2 * BLOCK_SIZE - 1
MAX_EXTENDED_DRAFT_TOKENS = 10 * BLOCK_SIZE - 1


def is_loopmax(spec: SpeculativeConfig | None) -> bool:
    return getattr(spec, "custom_method", None) == "loopmax"


def use_batch_invariant_verification() -> bool:
    if not envs.VLLM_BATCH_INVARIANT:
        return False

    from vllm_ascend.batch_invariant import HAS_ASCENDC_BATCH_INVARIANT

    # The Triton-only fallback does not install batch-invariant attention.
    return HAS_ASCENDC_BATCH_INVARIANT


class LoopMaxSpeculatorConfig(SpeculatorConfig):
    speculator_class = "vllm_ascend.worker.v2.spec_decode.loopmax.speculator.LoopMaxSpeculator"
    supported_options = frozenset({"draft_temperature_scale"})

    @classmethod
    def configure(cls, spec: SpeculativeConfig) -> None:
        if spec.target_model_config.hf_config.model_type != "huginn_raven":
            raise ValueError("LoopMax currently supports Huginn-0125")
        if (
            spec.target_model_config.hf_config.mean_recurrence != FULL_DEPTH
            or spec.target_model_config.hf_config.huginn_max_steps not in (None, FULL_DEPTH)
        ):
            raise ValueError("LoopMax requires a fixed Huginn depth of 32")
        if spec.rejection_sample_method != "standard":
            raise ValueError("LoopMax requires standard rejection sampling")
        if spec.enable_adaptive_verification:
            raise ValueError("LoopMax performs its own shallow window extension")
        if not spec.model:
            raise ValueError("Set speculative_config.model to the Huginn-0125 LoopMax drafter directory or Hub ID")
        if spec.num_speculative_tokens is None:
            spec.num_speculative_tokens = MAX_DRAFT_TOKENS
        width = spec.num_speculative_tokens
        if not MAX_DRAFT_TOKENS <= width <= MAX_EXTENDED_DRAFT_TOKENS or (width + 1) % BLOCK_SIZE:
            raise ValueError(
                "LoopMax num_speculative_tokens must be 16 × the number of draft blocks minus 1 "
                f"(between {MAX_DRAFT_TOKENS} and {MAX_EXTENDED_DRAFT_TOKENS})"
            )
        super().configure(spec)


def validate_loopmax_runner(config: VllmConfig) -> None:
    if config.parallel_config.world_size != 1 or config.parallel_config.data_parallel_size != 1:
        raise ValueError("LoopMax requires a single NPU")
    scheduler = config.scheduler_config
    if scheduler.async_scheduling:
        raise ValueError("LoopMax requires --no-async-scheduling")
    if scheduler.max_num_seqs > 1 and not use_batch_invariant_verification():
        raise ValueError("Multi-request LoopMax requires AscendC batch-invariant verification")
    if not config.model_config.enforce_eager:
        graph_mode = config.compilation_config.cudagraph_mode
        if graph_mode not in (
            CUDAGraphMode.NONE,
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.FULL_AND_PIECEWISE,
            CUDAGraphMode.FULL,
        ):
            raise ValueError("LoopMax requires eager execution or full decode ACLGraphs")
        if graph_mode == CUDAGraphMode.FULL and not use_batch_invariant_verification():
            raise ValueError("LoopMax full prefill replay requires batch-invariant verification")
        if graph_mode == CUDAGraphMode.FULL_AND_PIECEWISE and (
            not is_breakable_cudagraph_enabled(config.compilation_config) or not use_batch_invariant_verification()
        ):
            raise ValueError("LoopMax prefill replay requires breakable ACLGraphs and batch-invariant verification")
    if config.cache_config.enable_prefix_caching or config.kv_transfer_config is not None:
        raise ValueError("LoopMax requires local KV with prefix caching disabled")
    if config.cache_config.cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("LoopMax requires a BF16 KV cache")
