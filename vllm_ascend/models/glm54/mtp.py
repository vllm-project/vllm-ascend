# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable
from copy import copy

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.utils import WeightsMapper, get_draft_quant_config, maybe_prefix
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP
from vllm_ascend.models.glm54.loop import register_mrope, use_model_rope
from vllm_ascend.models.glm54.model import map_glm54_checkpoint_weight
from vllm_ascend.models.glm54.quantization import GLM54_MTP_PREFIX, get_mtp_weights_mapper
from vllm_ascend.ops.layernorm import AscendRMSNorm
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD


def _get_mtp_quant_config(vllm_config: VllmConfig, prefix: str) -> QuantizationConfig | None:
    quant = get_draft_quant_config(vllm_config)
    if quant is None:
        return None

    # Class-level mappings would also be applied to the target by the model loader.
    quant.packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }
    if quant.get_name() == ASCEND_QUANTIZATION_METHOD:
        quant.packed_modules_mapping["experts"] = ["experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj"]
    else:
        quant.apply_vllm_mapper(get_mtp_weights_mapper())
    if prefix:
        quant.apply_vllm_mapper(
            WeightsMapper(orig_to_new_prefix={f"{GLM54_MTP_PREFIX}.": f"{prefix}.{GLM54_MTP_PREFIX}."})
        )
    return quant


class Glm54MTP(AscendDeepSeekMTP):
    speculator_config_class = MTPSpeculatorConfig

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        spec = vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        draft = copy(vllm_config)
        draft.model_config = spec.draft_model_config
        draft.quant_config = _get_mtp_quant_config(vllm_config, prefix)
        # A physical predictor can have the same index as an expanded target layer.
        self._mtp_prefix = maybe_prefix(prefix, GLM54_MTP_PREFIX)
        context = draft.compilation_config.static_forward_context
        previous_layers = set(context)
        with set_current_vllm_config(draft):
            super().__init__(vllm_config=draft, prefix=self._mtp_prefix)
        self.rope_layer_names = tuple(name for name in context if name not in previous_layers)
        register_mrope(self, self.config, current_platform.device_type)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        with use_model_rope(positions, self.rope_frequency, self.rope_axes, hidden_states.dtype, self.rope_layer_names):
            positions = positions[0] if positions.ndim == 2 else positions
            return super().forward(
                input_ids, positions, hidden_states, intermediate_tensors, inputs_embeds, spec_step_idx
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(
            map_glm54_checkpoint_weight(name, tensor, self.quant_config) for name, tensor in weights
        )
        self._remove_unused_norm_biases()
        return loaded

    def _remove_unused_norm_biases(self) -> None:
        # Indexer or vision biases can cause AscendRMSNorm to allocate a bias for every layer.
        # Keep missing declared parameters visible to the loader's strict weight check.
        description = getattr(self.quant_config, "quant_description", None)
        if not description:
            return
        for name, module in self.named_modules():
            if not isinstance(module, AscendRMSNorm) or module.bias is None or module.bias_loaded:
                continue
            # Only the module tree includes mtp_block. Quantization uses the decoder prefix.
            prefix = maybe_prefix(self._mtp_prefix, name.replace(".mtp_block.", ".", 1))
            if f"{prefix}.weight" in description and f"{prefix}.bias" not in description:
                module.register_parameter("bias", None)
