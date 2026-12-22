# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.lilicorr.speculator import (
    LiLiCorrSpeculator,
)

from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import (
    AscendDFlash2Speculator,
)


class AscendLiLiCorrSpeculator(LiLiCorrSpeculator, AscendDFlash2Speculator):
    """Keep upstream LiLiCorr scoring and reuse Ascend DFlash2 runtime guards."""

    _lmhead_tp_sample_draft_supported = False

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # DFlash2 supports ACL graphs, but LiLiCorr's scoring path still
        # requires eager execution. Keep this restriction local to LiLiCorr.
        if not self.context_kv_only and not self.speculative_config.enforce_eager:
            raise NotImplementedError("LiLiCorr does not currently support graph mode; please enable enforce_eager.")
        super().init_cudagraph_manager(CUDAGraphMode.NONE)

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        if self.context_kv_only:
            # Context-KV-only prefill never scores or samples candidates; reuse
            # the common Ascend DFlash loader before LiLiCorr's candidate
            # target-embedding and LM-head checks.
            return AscendDFlashSpeculator.load_draft_model(self, target_model, target_attn_layer_names)
        model = super().load_draft_model(target_model, target_attn_layer_names)
        # Upstream groups handle both top-k exchange and candidate embeddings
        # shaped [requests, steps, topk]. Legacy Ascend buffers expect flat IDs.
        unsupported_modes = (VocabParallelMode.FINE_GRAINED, VocabParallelMode.PCP_X_TP)
        for name, layer in (("target embedding", self.target_embeddings), ("candidate LM head", model.lm_head)):
            if getattr(layer, "use_vocab_group", False) is True:
                continue
            if getattr(layer, "parallel_mode", None) in unsupported_modes:
                raise NotImplementedError(
                    f"LiLiCorr does not support {name} with {layer.parallel_mode.name} vocabulary sharding "
                    "on Ascend; disable fine-grained embedding/LM head TP and PCP vocabulary weight sharding. "
                    "Standard tensor parallelism is supported."
                )
        return model
