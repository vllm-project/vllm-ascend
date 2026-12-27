# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend MRV2 DSpark speculator for Inkling2 (`mtp.safetensors`)."""

import torch
import vllm.v1.worker.gpu.spec_decode.dspark.utils as dspark_utils
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


class AscendInkling2DSparkSpeculator(AscendDSparkSpeculator, Inkling2DSparkSpeculator):
    """Combine Ascend DSpark runtime setup with Inkling2's recurrent Markov head."""

    _speculator_name = "Inkling2 DSpark"
    # Inkling2DSparkSpeculator samples via compute_base_logits + markov_step
    # rather than compute_draft_logits or sample_draft, so lmhead-TP padding is
    # not applied here; LmheadTPDraftSamplingMixin validates this in __init__.
    _lmhead_tp_sample_draft_supported = False

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        # Resolve load_dspark_model through dspark_utils so worker/patch_dspark
        # always applies regardless of module import order.
        model = dspark_utils.load_dspark_model(target_model, self.vllm_config)
        target_lm = target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        model.attach_target(target_lm)
        if not self.context_kv_only:
            # Inkling2DSparkModel gathers draft logits across the TP group only;
            # fine-grained and PCPxTP vocabulary sharding would slice/gather only
            # a fraction of the vocabulary. Standard tensor parallelism is supported.
            unsupported_modes = (VocabParallelMode.FINE_GRAINED, VocabParallelMode.PCP_X_TP)
            for name, layer in (("target embedding", model.model.embed_tokens), ("target LM head", model.lm_head)):
                if getattr(layer, "parallel_mode", None) in unsupported_modes:
                    raise NotImplementedError(
                        f"Inkling2 DSpark does not support {name} with {layer.parallel_mode.name} "
                        "vocabulary sharding on Ascend; disable fine-grained embedding/LM head TP "
                        "and PCP vocabulary weight sharding. Standard tensor parallelism is supported."
                    )
        return model
