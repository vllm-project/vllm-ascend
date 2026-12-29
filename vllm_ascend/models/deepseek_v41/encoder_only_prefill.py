# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

from vllm_ascend.ascend_config import is_draft_config_context, validate_additional_config_bool
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheGroup
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_ascend.ascend_config import AscendConfig
    from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
    from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState
    from vllm_ascend.observability.runtime_guard.processor import SamplePhaseResult
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


DSV41_ENCODER_ONLY_BOUNDARY_LAYER = 20
_KV_READY_TIMEOUT_S = 30.0
_KV_READY_POLL_INTERVAL_S = 0.001


def is_dsv41_encoder_only_p_enabled(vllm_config: VllmConfig) -> bool:
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    enabled = additional_config.get("dsv41_encoder_only_prefill", False)
    if isinstance(enabled, bool):
        return enabled
    return validate_additional_config_bool(enabled, "additional_config.dsv41_encoder_only_prefill")


def is_dsv41_encoder_only_prefill_instance(vllm_config: VllmConfig) -> bool:
    if not is_dsv41_encoder_only_p_enabled(vllm_config):
        return False
    transfer = vllm_config.kv_transfer_config
    return transfer is not None and transfer.kv_role == "kv_producer"


def preserves_encoder_only_block_size(vllm_config: VllmConfig) -> bool:
    """Keep explicitly requested 64-token pages for encoder-only P/D."""
    return getattr(
        vllm_config.model_config, "architecture", None
    ) == "DeepseekV41ForCausalLM" and is_dsv41_encoder_only_p_enabled(vllm_config)


def _validate_dsv41_encoder_only_p_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    if not is_dsv41_encoder_only_p_enabled(vllm_config) or is_draft_config_context():
        return

    transfer = vllm_config.kv_transfer_config
    if (
        transfer is None
        or transfer.kv_connector != "MooncakeConnectorV2"
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
    ):
        raise ValueError("V4.1 encoder-only prefill requires MooncakeConnectorV2 with a dedicated P or D role.")
    extra_config = transfer.kv_connector_extra_config or {}
    if extra_config.get("transfer_backend") == "memfabric":
        raise ValueError("V4.1 encoder-only prefill requires the Direct transport backend.")
    scheduler = vllm_config.scheduler_config
    if not vllm_config.cache_config.swa_bounded_replay or scheduler.disable_hybrid_kv_cache_manager:
        raise ValueError("V4.1 encoder-only prefill requires SWA bounded replay and the hybrid KV cache manager.")

    model = vllm_config.model_config
    if model.architecture != "DeepseekV41ForCausalLM" or vllm_config.is_mm_encoder_only:
        raise ValueError("Encoder-only prefill requires the DeepSeek V4.1 Flash text generation model.")
    text_config = model.hf_text_config
    if getattr(text_config, "sliding_window", None) != 128:
        raise ValueError("V4.1 encoder-only prefill requires a 128-token SWA window.")

    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size != 1 or parallel.prefill_context_parallel_size != 1 or parallel.use_ubatching:
        raise ValueError("V4.1 encoder-only prefill requires PP=PCP=1 and microbatching disabled.")
    if transfer.kv_role == "kv_consumer":
        spec = vllm_config.speculative_config
        if spec is not None:
            if not spec.use_dspark():
                raise ValueError("V4.1 encoder-only prefill only supports DSpark.")
        return

    if vllm_config.speculative_config is not None:
        raise ValueError("V4.1 encoder-only P requires speculative_config=None. Omit --speculative-config on P.")
    if (
        parallel.decode_context_parallel_size != 1
        or ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size > 1
        or not model.enforce_eager
    ):
        raise ValueError("V4.1 encoder-only P requires DCP=1, eager execution, and no fine-grained LM-head TP.")
    scheduler_cls = "vllm_ascend.core.dsv41_encoder_only_prefill_scheduler.DeepseekV41CacheOnlyScheduler"
    if scheduler.scheduler_cls not in (None, scheduler_cls):
        raise ValueError("V4.1 encoder-only P requires the Ascend cache-only Scheduler.")
    scheduler.scheduler_cls = scheduler_cls


def configure_encoder_only_prefill_transfer_groups(
    vllm_config: VllmConfig, groups: Sequence[KVCacheGroupSpec | KVCacheGroup]
) -> None:
    """Advertise only the Main KV and Indexer K produced by the truncated model."""
    if not is_dsv41_encoder_only_p_enabled(vllm_config):
        return

    text_config = vllm_config.model_config.hf_text_config
    source_ids = text_config.kv_source_layer_ids
    expected = {
        f".layers.{layer_id}.self_attn.{cache}"
        for layer_id in source_ids
        for cache in ("long_kv_cache", "indexer.k_cache")
    }
    if not expected:
        raise ValueError("DeepSeek V4.1 cache-only handoff requires Main KV and Indexer K sources.")

    # The packed indexer also writes a folded candidate cache. Decode needs
    # this persistent view of the transferred prefix before SWA replay.
    candidate = getattr(text_config, "candidate_source_layer_id", None)
    if candidate in source_ids and get_current_hardware_profile().supports(HardwareCapability.DSV41_PACKED_CACHE):
        expected.add(f".layers.{candidate}.self_attn.indexer.k_cache_folded")

    seen: set[str] = set()
    for group in groups:
        selected = [suffix for name in group.layer_names for suffix in expected if name.endswith(suffix)]
        if selected and (
            len(selected) != len(group.layer_names)
            or len(set(selected)) != len(selected)
            or not group.prefix_cacheable
            or seen.intersection(selected)
        ):
            raise ValueError("DeepSeek V4.1 cache-only handoff requires separate global KV groups.")
        group.enable_kv_transfer = bool(selected)
        seen.update(selected)
    if seen != expected:
        raise ValueError(f"DeepSeek V4.1 cache-only handoff is missing KV layers: {sorted(expected - seen)}")


class _DeepseekV41EncoderOnlyPrefillOutput(AsyncModelRunnerOutput):
    """Delay the host result until the P rank's KV writes are visible."""

    def __init__(self, output: ModelRunnerOutput, device: torch.device):
        self._output = output
        self._device = device
        self._kv_ready = torch.npu.Event(blocking=True)
        self._kv_ready.record(torch.npu.current_stream(device))

    def get_output(self) -> ModelRunnerOutput:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else None
        req_ids = self._output.req_ids
        logger.debug(
            "DeepSeek V4.1 encoder-only P waiting for KV-ready: device=%s, rank=%s, req_ids=%r",
            self._device,
            rank,
            req_ids,
        )
        start_time = time.monotonic()
        deadline = start_time + _KV_READY_TIMEOUT_S
        try:
            while True:
                ready = self._kv_ready.query()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"DeepSeek V4.1 encoder-only P KV-ready wait timed out after {_KV_READY_TIMEOUT_S:g} s"
                    )
                if ready:
                    break
                time.sleep(min(_KV_READY_POLL_INTERVAL_S, remaining))
        except Exception:
            logger.exception(
                "DeepSeek V4.1 encoder-only P KV-ready wait failed: device=%s, rank=%s, req_ids=%r, elapsed_ms=%.3f",
                self._device,
                rank,
                req_ids,
                (time.monotonic() - start_time) * 1000,
            )
            raise
        logger.debug(
            "DeepSeek V4.1 encoder-only P KV-ready wait completed: device=%s, rank=%s, req_ids=%r, elapsed_ms=%.3f",
            self._device,
            rank,
            req_ids,
            (time.monotonic() - start_time) * 1000,
        )
        return self._output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self._output.kv_connector_output


def __getattr__(name: str) -> type[EngramModelState]:
    if name != "DeepseekV41EncoderOnlyPrefillModelState":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # Platform and Mooncake configuration load this module before the worker.
    # Delay the worker dependencies until the model selects its prefill state.
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import d2h_record_source_ready
    from vllm_ascend.hisparse.host_mirror import HostMirrorConnector
    from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState
    from vllm_ascend.observability.runtime_guard.hooks import (
        _build_sample_phase_result,
        _peek_sample_pre_state,
        note_postprocess_sampled,
    )

    class DeepseekV41EncoderOnlyPrefillModelState(EngramModelState):
        """Complete DeepSeek V4.1 producer batches directly from execute_model."""

        def dummy_sampler_run(self, sampler, hidden_states: torch.Tensor) -> bool:
            # Cache-only producers do not use the LM head or sampler.
            return True

        def finish_prefill_output(self, runner: NPUModelRunner) -> AsyncModelRunnerOutput:
            guard = getattr(runner, "runtime_guard", None)
            if guard is None or guard.is_fully_off():
                return self._complete_prefill_output(runner)

            note_postprocess_sampled(runner, None, None)
            # Preserve the batch and request IDs before completion clears the pending state.
            input_batch, finished_req_ids = _peek_sample_pre_state(runner)

            def complete() -> SamplePhaseResult:
                output = self._complete_prefill_output(runner)
                return _build_sample_phase_result(runner, output, input_batch, finished_req_ids)

            result = guard.run_sample_phase(sample_fn=complete, speculative_config=None, use_async=False)
            return result.model_runner_output

        def _complete_prefill_output(self, runner: NPUModelRunner) -> AsyncModelRunnerOutput:
            state = runner.execute_model_state
            if state is None:
                raise RuntimeError("Returning a prefill output requires a pending execute_model_state.")
            runner.execute_model_state = None

            input_batch = state.input_batch
            runner.postprocess_num_computed_tokens(input_batch)
            self.postprocess_state(input_batch.idx_mapping, 0)
            req_ids = input_batch.req_ids
            kv_connector_output = runner.kv_connector.post_forward(state.finished_req_ids)
            result = _DeepseekV41EncoderOnlyPrefillOutput(
                ModelRunnerOutput(
                    req_ids=req_ids,
                    sampled_token_ids=[[] for _ in req_ids],
                    kv_connector_output=kv_connector_output,
                    ec_connector_output=state.ec_connector_output,
                    cudagraph_stats=state.cudagraph_stats,
                ),
                self.device,
            )
            runner.eplb.step(is_dummy=False, is_profile=False)
            d2h_record_source_ready(runner)
            runner._lmhead_pad_size = None
            runner._finalize_dump_data()
            if isinstance(mirror := runner.kv_connector, HostMirrorConnector):
                mirror.join_pending()
            return result

    DeepseekV41EncoderOnlyPrefillModelState.__qualname__ = name
    return globals().setdefault(name, DeepseekV41EncoderOnlyPrefillModelState)
