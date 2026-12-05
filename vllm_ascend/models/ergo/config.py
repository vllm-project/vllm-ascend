# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import PretrainedConfig


class ErgoConfig(PretrainedConfig):
    model_type = "ergo"
    supports_shared_full_sliding_kv_cache = True

    def __init__(
        self,
        num_hidden_layers: int = 64,
        global_attention_every_n_layers: int = 4,
        rope_theta: float = 1_000_000.0,
        quantization_config: dict | None = None,
        checkpoint_quantization: dict | None = None,
        **kwargs,
    ) -> None:
        layer_types = kwargs.pop("layer_types", None)
        super().__init__(**kwargs)
        self.num_hidden_layers = num_hidden_layers
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.rope_theta = rope_theta
        self.layer_types = layer_types or [
            "full_attention" if (index + 1) % global_attention_every_n_layers == 0 else "sliding_attention"
            for index in range(num_hidden_layers)
        ]
        self.checkpoint_quantization = (
            quantization_config if quantization_config is not None else checkpoint_quantization
        )

    @property
    def quantization_config(self) -> None:
        # The Ergo loader owns its expert format; dense layers remain unquantized.
        return None

    @quantization_config.setter
    def quantization_config(self, value: dict | None) -> None:
        if value is not None:
            self.checkpoint_quantization = value
