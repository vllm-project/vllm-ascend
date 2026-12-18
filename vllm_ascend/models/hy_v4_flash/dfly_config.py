# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from copy import copy

from vllm.distributed.utils import get_pp_indices
from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig


class AscendFlashDFlyConfig(HYV4FlashDFlySpeculatorConfig):
    """Use the upstream draft policy with an embedded ModelSlim draft."""

    speculator_class = "vllm_ascend.worker.v2.spec_decode.dfly.speculator.AscendFlashDFlySpeculator"

    @classmethod
    def verify_target_parallel_config(cls, spec) -> None:
        super().verify_target_parallel_config(spec)
        pp_size = spec.target_parallel_config.pipeline_parallel_size
        if pp_size == 1:
            return

        # The drafter reads the target's local Top-K snapshots and KV pages.
        # Neither is sent with the hidden states across PP boundaries.
        num_layers = spec.target_model_config.hf_text_config.num_hidden_layers
        start, end = get_pp_indices(num_layers, pp_size - 1, pp_size)
        draft = spec.draft_model_config.hf_config
        indices = draft.target_index_layer
        # Upstream expands a shared index only after parallel validation.
        sources = set(draft.target_kv_layers)
        sources.update([indices] if isinstance(indices, int) else indices)
        missing = sorted(sources.difference(range(start, end)))
        if missing:
            raise ValueError(
                f"HY4 DFly target index and KV layers must belong to the last PP stage [{start}, {end}). "
                f"Off-stage layers: {missing}"
            )

    @classmethod
    def apply_options(cls, spec) -> None:
        if spec.kv_cache_dtype not in (None, "auto", "bfloat16", "fp8"):
            raise ValueError("HY4 DFly on Ascend supports auto, bfloat16 or fp8 KV cache")
        if spec.kv_cache_dtype == "fp8":
            # Upstream only recognizes CUDA's FP8 layout. Validate as inherited
            # here and check the explicit dtype against the target in the worker.
            spec = copy(spec)
            spec.kv_cache_dtype = None
        super().apply_options(spec)

    @classmethod
    def adapt_draft_model_config(cls, spec):
        target, draft = spec.target_model_config, spec.draft_model_config
        if target.quantization != "ascend":
            return super().adapt_draft_model_config(spec)
        if draft.quantization not in (None, "ascend") or spec.quantization not in (None, "ascend"):
            raise ValueError("HY4 DFly must use the target ModelSlim checkpoint")

        # The Ascend loader resolves the quantization of each embedded tensor
        # from ModelSlim. Run the upstream shape, topology and RoPE checks on
        # local copies without entering its CUDA quantizer validation.
        validation = copy(spec)
        validation.target_model_config = copy(target)
        validation.draft_model_config = copy(draft)
        validation.target_model_config.quantization = None
        validation.draft_model_config.quantization = None
        validation.quantization = None
        super().adapt_draft_model_config(validation)
        draft.model_weights = target.model_weights
        draft.quantization = "ascend"
