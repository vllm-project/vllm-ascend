# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 4 models registered by the Ascend plugin."""

from .upstream import ensure_mistral_package

ensure_mistral_package()

from .model import (  # noqa: E402
    AscendMistralIndexer,
    AscendMistralIndexerBackend,
    AscendMistralLarge4DSparkForCausalLM,
    AscendMistralLarge4ForCausalLM,
    AscendMistralMLAAttention,
    MistralLarge4MixtureOfExperts,
    adopt_ascend_modules,
    adopt_shared_kv_skip,
    has_shared_kv_skip,
    install_log_positions_hook,
    prepare_indexer_for_ascend,
    validate_moe_parallelism,
)

__all__ = [
    "AscendMistralIndexer",
    "AscendMistralIndexerBackend",
    "AscendMistralLarge4DSparkForCausalLM",
    "AscendMistralLarge4ForCausalLM",
    "AscendMistralMLAAttention",
    "MistralLarge4MixtureOfExperts",
    "adopt_ascend_modules",
    "adopt_shared_kv_skip",
    "has_shared_kv_skip",
    "install_log_positions_hook",
    "prepare_indexer_for_ascend",
    "validate_moe_parallelism",
]
