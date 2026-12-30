# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode
from vllm.logger import logger

from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendMegaTreeSpeculator


class AscendGlmDFlash2TreeSpeculator(AscendMegaTreeSpeculator):
    """Use the shared MegaTree proposal with GLM's draft graph staging."""

    _compacts_inputs_on_commit = True

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        logger.info(
            "GLM DSA MegaTree W%d with draft depth %d, raw scores and target-only sampling",
            self.draft_tokens.shape[1] + 1,
            self.num_speculative_steps,
        )

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        # The fixed-width draft is captured directly. Keep the native model
        # loader and sharing hooks while avoiding a separate RoPE trace.
        config = self.vllm_config
        self.vllm_config = copy.copy(config)
        self.vllm_config.compilation_config = copy.copy(config.compilation_config)
        self.vllm_config.compilation_config.mode = CompilationMode.NONE
        try:
            return super().load_draft_model(target_model, target_attn_layer_names)
        finally:
            self.vllm_config = config

    def _configure_decode_metadata_update(self) -> None:
        # MegaTree stages all context before replay. Rebuild draft tiling
        # eagerly in DFlash.propose so only the query runs in the graph.
        self.supports_decode_metadata_update = False
