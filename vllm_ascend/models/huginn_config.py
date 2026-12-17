# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import PreTrainedConfig


class HuginnConfig(PreTrainedConfig):
    """Map Raven checkpoint fields to vLLM dimensions and effective depth."""

    model_type = "huginn_raven"

    def __init__(
        self,
        n_embd=5280,
        n_heads=55,
        num_key_value_heads=None,
        head_dim=None,
        block_size=4096,
        vocab_size=65536,
        padded_vocab_size=None,
        n_layers_in_prelude=2,
        n_layers_in_recurrent_block=4,
        n_layers_in_coda=2,
        mean_recurrence=32,
        huginn_max_steps=None,
        huginn_graph_steps=None,
        intermediate_size=17920,
        rope_base=50000,
        norm_eps=1e-6,
        tie_embeddings=True,
        bias=False,
        qk_bias=True,
        init_values=None,
        huginn_init_scale=1.0,
        huginn_latent_seed: int | None = None,
        state_init="like-init",
        injection_type="linear",
        block_class_name="SandwichBlock",
        test_time_noise=0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_embd = self.hidden_size = n_embd
        self.n_heads = self.num_attention_heads = n_heads
        self.num_key_value_heads = num_key_value_heads or n_heads
        self.head_dim = head_dim if head_dim is not None else n_embd // n_heads
        self.block_size = self.max_position_embeddings = block_size
        self.vocab_size = vocab_size
        self.padded_vocab_size = padded_vocab_size or vocab_size
        self.n_layers_in_prelude = n_layers_in_prelude
        self.n_layers_in_recurrent_block = n_layers_in_recurrent_block
        self.n_layers_in_coda = n_layers_in_coda
        self.mean_recurrence = mean_recurrence
        self.huginn_max_steps = huginn_max_steps
        self.huginn_graph_steps = huginn_graph_steps
        self._update_depth()
        self.intermediate_size = intermediate_size
        self.rope_base = rope_base
        self.norm_eps = norm_eps
        self.tie_embeddings = self.tie_word_embeddings = tie_embeddings
        self.bias = bias
        self.qk_bias = qk_bias
        self.init_values = (
            init_values
            if init_values is not None
            else {
                "embed_scale": n_embd**0.5,
                "std": (0.4 / n_embd) ** 0.5,
            }
        )
        self.huginn_init_scale = huginn_init_scale
        self.huginn_latent_seed = huginn_latent_seed
        self.state_init = state_init
        self.injection_type = injection_type
        self.block_class_name = block_class_name
        self.test_time_noise = test_time_noise

    def update(self, config_dict):
        # vLLM applies --hf-overrides after constructing the checkpoint config.
        super().update(config_dict)
        self._update_depth()

    def _update_depth(self):
        default = self.mean_recurrence
        limit = default if self.huginn_max_steps is None else self.huginn_max_steps
        if type(default) is not int or default < 1 or type(limit) is not int or limit < default:
            raise ValueError("Huginn requires integer 1 <= mean_recurrence <= huginn_max_steps")
        depths = self.huginn_graph_steps
        if depths is not None and (
            not isinstance(depths, list) or any(type(d) is not int or not 1 <= d <= limit for d in depths)
        ):
            raise ValueError(f"huginn_graph_steps must be a list of integers between 1 and {limit}")
        self.num_hidden_layers = (
            self.n_layers_in_prelude + limit * self.n_layers_in_recurrent_block + self.n_layers_in_coda
        )

    def decode_graph_steps(self) -> list[int]:
        limit = self.huginn_max_steps or self.mean_recurrence
        depths = self.huginn_graph_steps
        if depths is None:
            depths = [d for d in (8, 16, 32, 64) if d <= limit]
        return sorted({self.mean_recurrence, *depths}, reverse=True)

    def request_steps(self, params):
        extra = getattr(params, "extra_args", None) or {}
        steps = extra.get("num_steps", self.mean_recurrence)
        limit = self.huginn_max_steps or self.mean_recurrence
        if type(steps) is not int or not 1 <= steps <= limit:
            from vllm.exceptions import VLLMValidationError

            raise VLLMValidationError(
                f"Huginn num_steps must be an integer between 1 and {limit}", parameter="num_steps", value=steps
            )
        return steps

    @staticmethod
    def continuous_compute(params) -> bool:
        extra = getattr(params, "extra_args", None) or {}
        flag = extra.get("continuous_compute", False)
        # The OpenAI vllm_xargs schema can convert JSON booleans to integers.
        if type(flag) not in (bool, int) or flag not in (0, 1):
            from vllm.exceptions import VLLMValidationError

            raise VLLMValidationError(
                "Huginn continuous_compute must be a boolean or 0/1", parameter="continuous_compute", value=flag
            )
        return bool(flag)
