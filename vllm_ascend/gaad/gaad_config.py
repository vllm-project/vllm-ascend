# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GaaD options, usable before AscendConfig initialization."""

from typing import Any, Literal

from pydantic import StrictInt, model_validator

from vllm_ascend.config_utils import config

# Target-dependent AR speculator methods supported by GaaD.
SUPPORTED_GAAD_METHODS: tuple[str, ...] = ("deepseek_mtp", "eagle", "eagle3", "mtp")


@config
class GaadConfig:
    """Grammar-as-a-Drafter for speculative decoding with structured outputs.

    GaaD is on when ``additional_config`` has a ``gaad`` entry (``{}`` keeps
    every default). ``num_speculative_tokens`` is the width of a structured
    request's draft row; ``draft_tokens`` is how many of its slots the model
    drafter fills (default: all of them). The grammar fills the rest with the
    tokens it forces.

    ``mode``:
      * ``"fast"`` (default): a grammar-forced draft is accepted without
        comparing it with the target. Forced text is the only valid
        continuation, so only its tokenization can differ from what the model
        would have sampled.
      * ``"lossless"``: grammar-forced drafts are verified like model drafts,
        so outputs equal decoding without speculation. It helps only where the
        grammar's canonical tokenization matches the model's (compact JSON).
    """

    draft_tokens: StrictInt | None = None
    mode: Literal["fast", "lossless"] = "fast"

    @model_validator(mode="after")
    def _validate(self):
        if self.draft_tokens is not None and self.draft_tokens < 1:
            raise ValueError(f"gaad.draft_tokens must be >= 1, got {self.draft_tokens}")
        return self

    @property
    def fast(self) -> bool:
        return self.mode == "fast"

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> "GaadConfig | None":
        additional_config = getattr(vllm_config, "additional_config", None) or {}
        options = additional_config.get("gaad")
        if options is None:
            return None
        if isinstance(options, GaadConfig):
            return options
        if not isinstance(options, dict):
            raise ValueError("additional_config.gaad must be a dict")
        return cls(**options)

    def num_draft_tokens(self, num_speculative_tokens: int) -> int:
        """Slots of a row the model drafter fills."""
        if self.draft_tokens is None:
            return num_speculative_tokens
        return min(self.draft_tokens, num_speculative_tokens)
