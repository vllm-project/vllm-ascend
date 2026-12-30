# SPDX-License-Identifier: Apache-2.0
"""Text generation support for Mistral 5 Nano."""

NANO_ARCHITECTURES = tuple(f"Mistral5For{task}" for task in ("CausalLM", "ConditionalGeneration"))
