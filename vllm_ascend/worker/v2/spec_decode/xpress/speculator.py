# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu.spec_decode.xpress.speculator import XPressSpeculator

from vllm_ascend.ascend_config import draft_config_context
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator


class AscendXPressSpeculator(XPressSpeculator, AscendDFlashSpeculator):
    """Reuse XPress loading/draft forward and Ascend DFlash attention/KV handling."""

    # XPress calls model.compute_draft_logits directly on whole query blocks;
    # it bypasses the mixin's group-aligned sample_draft padding.
    _lmhead_tp_sample_draft_supported = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        config = vllm_config.speculative_config
        assert config is not None
        assert config.draft_model_config is not None
        draft_hf_config = config.draft_model_config.hf_config
        # TODO: Remove each check once the supported vLLM version enforces the
        # same XPress block capacity limits or greedy-only draft sampling.
        for name in ("block_size", "xpress_block_size"):
            block_size = getattr(draft_hf_config, name, None)
            if block_size is not None and config.num_speculative_tokens >= block_size:
                raise ValueError(
                    f"XPress config.json {name}={block_size} supports num_speculative_tokens "
                    f"between 1 and {block_size - 1}, got {config.num_speculative_tokens}."
                )
        if config.draft_sample_method != "greedy":
            raise NotImplementedError(
                "The current XPress implementation, including upstream vLLM, uses greedy draft generation; "
                "probabilistic draft sampling is not implemented. Set draft_sample_method='greedy'."
            )
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            reason = config.speculator_config.pcp_unsupported_reason(vllm_config.parallel_config)
            if reason is not None:
                raise ValueError(reason)
        super().__init__(vllm_config, device)

    @draft_config_context()
    def load_draft_model(self, target_model: torch.nn.Module, target_attn_layer_names: set[str]) -> torch.nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        # The upstream loader has now installed any shared target vocab layers.
        if hasattr(model, "post_process"):
            model.post_process(self.vllm_config)
        return model
