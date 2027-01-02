# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections.abc import Iterable

import torch
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.models.qwen3_dmtp import DMTPQwen3ForCausalLM, DMTPQwen3Model

from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer, DFlash2Qwen3ForCausalLM


class Qwen3DMTPModel(DMTPQwen3Model):
    decoder_layer_cls = DFlash2Qwen3DecoderLayer

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Upstream reads this flag from dflash_config. Some exports put it
        # only at the top level.
        if getattr(self.config, "hidden_norm_zero_centered_gamma", False):
            self.config.dflash_config["hidden_norm_zero_centered_gamma"] = True

        try:
            loaded = super().load_weights(weights)
        finally:
            # Reading the per-shard result also clears it before the next load.
            missing = {
                f"{name}.{shard}"
                for name, module in self.named_modules()
                if isinstance(module, StackedColumnParallelLinear)
                for shard in module.pop_missing_shards()
            }
        # vLLM shares the embedding with the target after draft loading. The
        # exported MASK uses that embedding too. Everything else is trained.
        required = set(dict(self.named_parameters())) - {"embed_tokens.weight", "mask_embedding"}
        missing.update(required - loaded)
        if missing:
            raise ValueError(f"Incomplete DMTP draft checkpoint. Missing weights: {sorted(missing)}")
        return loaded


class Qwen3DMTPForCausalLM(DFlash2Qwen3ForCausalLM, DMTPQwen3ForCausalLM):
    model_cls = Qwen3DMTPModel
    speculator_config_class = DMTPQwen3ForCausalLM.speculator_config_class
