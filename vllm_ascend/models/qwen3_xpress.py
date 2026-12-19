# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Ascend projection and refinement for the Qwen3 XPress draft model."""

from functools import partial

import torch
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.models.qwen3_xpress import Qwen3XPressForCausalLM, XPressRefinerHead
from vllm.utils.math_utils import cdiv

from vllm_ascend.models.quarot_utils import align_draft_weights
from vllm_ascend.ops.triton.spec_decode.fused_add_argmax_to_blk import (
    DEFAULT_VOCAB_TILE_SIZE,
    register_argmax_warmup,
)
from vllm_ascend.ops.triton.spec_decode.xpress_latent_pass import register_latent_warmup
from vllm_ascend.utils import get_rotation_path
from vllm_ascend.worker.v2.spec_decode.xpress.config import AscendXPressSpeculatorConfig


def _short_block_scratch(head: XPressRefinerHead, steps: int, dtype: torch.dtype, device: torch.device) -> dict:
    """Allocate the full-vocabulary path's cached buffers at the serving width during profiling."""
    if head._scratch is None:
        rows = head.max_num_reqs * steps
        chunks = cdiv(head.vocab_size, DEFAULT_VOCAB_TILE_SIZE)
        head._scratch = {
            "lat": torch.empty(head.max_num_reqs, steps, head.rank, dtype=dtype, device=device),
            "base": torch.empty(rows, head.vocab_size, dtype=dtype, device=device),
            "bias": torch.empty(rows, head.vocab_size, dtype=dtype, device=device),
            "ov": torch.empty(rows, chunks, dtype=torch.float32, device=device),
            "oi": torch.empty(rows, chunks, dtype=torch.int64, device=device),
        }
    return head._scratch


class AscendQwen3XPressForCausalLM(Qwen3XPressForCausalLM):
    speculator_config_class = AscendXPressSpeculatorConfig

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        head = self.model.xpress_head
        steps = vllm_config.speculative_config.num_speculative_tokens
        # TODO: Remove once the pinned vLLM checks the XPress head capacity.
        if steps + 1 > head.block_size:
            raise ValueError(
                f"XPress requires num_speculative_tokens + 1 (anchor) <= head.block_size "
                f"({head.block_size}), got {steps + 1}."
            )
        register_latent_warmup(head, steps)
        if not head.topc:
            register_argmax_warmup(head, steps)
            if steps < head.block_size - 1:
                head._scratch_buffers = partial(_short_block_scratch, head, steps)

    def post_process(self, vllm_config: VllmConfig) -> None:
        rotation_path = get_rotation_path(vllm_config)
        if rotation_path is None:
            description = getattr(vllm_config.quant_config, "quant_description", None) or {}
            if description.get("is_rot_used"):
                raise ValueError("XPress requires a global_rotation matrix for this QuaRot target.")
            if not get_pp_group().is_first_rank and not getattr(self, "has_own_embed_tokens", False):
                # The DSpark loader defers the missing target embedding to this hook.
                # Without a rotation the helper only needs a reference device and dtype.
                align_draft_weights(self, self.model.embed_tokens, vllm_config)
            return
        if not hasattr(self.model, "fc"):
            raise ValueError("XPress with a QuaRot target requires an auxiliary hidden-state projection.")
        align_draft_weights(self, self.model.fc, vllm_config)

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Ascend vocabulary collectives expect token rows and vocabulary on axis 1.
        rows = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = super().compute_draft_logits(rows)
        return logits.reshape(*hidden_states.shape[:-1], logits.shape[-1])
