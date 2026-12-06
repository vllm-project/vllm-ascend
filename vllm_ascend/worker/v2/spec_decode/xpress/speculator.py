# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu.spec_decode.xpress.speculator import XPressSpeculator

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.xpress.refiner import jacobi_refine_greedy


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
        # Validate both the draft block and the refiner's positional capacity
        # before the parent allocates buffers or loads any model weights.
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
        if config.use_local_argmax_reduction:
            raise NotImplementedError("XPress requires full-vocabulary logits; disable use_local_argmax_reduction.")
        super().__init__(vllm_config, device)
        if self.num_jacobi_passes < 1:
            raise ValueError("xpress_num_passes must be positive.")

    def _jacobi_refine(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if num_reqs == 0:
            return
        block_size = self.num_query_per_req
        num_rows = num_reqs * block_size
        # Ascend LM-head operators consume token rows. Restore the block axis
        # only after projection, without including padded request rows.
        hidden_rows = head_hidden[:num_rows]
        hidden = hidden_rows.reshape(num_reqs, block_size, -1)
        base_logits = self.model.compute_draft_logits(hidden_rows).reshape(num_reqs, block_size, -1)
        anchor_ids = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        # Match upstream's fill-in convention: slot 0 is the verified anchor
        # and also stands in for the inaccessible token preceding that anchor.
        draft, logits = jacobi_refine_greedy(
            self.model.model.xpress_head,
            base_logits,
            hidden,
            anchor_ids,
            anchor_ids,
            self.num_jacobi_passes,
            return_logits=self.acceptance_estimator is not None,
        )
        self.draft_tokens[:num_reqs, : self.num_speculative_steps] = draft
        if logits is not None:
            # Feed the logits that actually selected the LAST pass's tokens.
            # sample_idx_mapping addresses persistent request state, whereas
            # sample_col addresses draft slots; the estimator writes the
            # batch-ordered confidence buffer before adaptive budgeting runs.
            num_sample = num_reqs * self.num_speculative_steps
            self._maybe_predict_acceptance(
                logits,
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )
