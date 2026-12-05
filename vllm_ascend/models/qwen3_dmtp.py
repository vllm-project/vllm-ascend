# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections.abc import Iterable

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_dmtp import DMTPQwen3ForCausalLM, MTPT1Residual

from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM, DFlash2Qwen3Model


class Qwen3DMTPModel(DFlash2Qwen3Model):
    """Use the upstream T1 residual with a single Ascend DFlash2 selector."""

    def __init__(self, *, vllm_config: VllmConfig, start_layer_id: int = 0, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix)
        layout = self.config.dflash_config
        self.mtp_prefix_conditioner = MTPT1Residual(
            self.config.hidden_size,
            layout["mtp_prefix_rank"],
            layout.get("mtp_prefix_eps", 1e-6),
            vllm_config.model_config.dtype,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        source_names: set[str] = set()
        zero_centered_gamma = self.config.dflash_config.get("hidden_norm_zero_centered_gamma", False) or getattr(
            self.config, "hidden_norm_zero_centered_gamma", False
        )

        def record_sources():
            for name, tensor in weights:
                source_names.add(name)
                if name == "hidden_norm.weight" and zero_centered_gamma:
                    # The checkpoint exports gamma as an offset. Both context
                    # projection paths read the same ordinary RMSNorm weight.
                    tensor = (tensor.float() + 1).to(tensor.dtype)
                yield name, tensor

        loaded = super().load_weights(record_sources())
        # vLLM shares the embedding with the target after draft loading. The
        # exported MASK uses that embedding too. Everything else is trained.
        required = set(dict(self.named_parameters())) - {"embed_tokens.weight", "mask_embedding"}
        missing = required - loaded
        # The loader reports a packed QKV or gate/up parameter as loaded after
        # seeing any one component. Check the source names for each split pack.
        for source, (packed, _) in self.hf_to_vllm_mapper.orig_to_new_stacked.items():
            suffix = packed + ".weight"
            for name in loaded - source_names:
                if name.endswith(suffix):
                    component = name.removesuffix(suffix) + source + ".weight"
                    if component not in source_names:
                        missing.add(component)
        if missing:
            raise ValueError(f"Incomplete DMTP draft checkpoint. Missing weights: {sorted(missing)}")
        return loaded


class Qwen3DMTPForCausalLM(DFlash2Qwen3ForCausalLM, DMTPQwen3ForCausalLM):
    model_cls = Qwen3DMTPModel
    speculator_config_class = DMTPQwen3ForCausalLM.speculator_config_class
