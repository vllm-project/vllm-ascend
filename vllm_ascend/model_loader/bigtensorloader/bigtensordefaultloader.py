# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thin subclass of DefaultModelLoader for the bigtensorloader format."""

import copy

from vllm.config import LoadConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader


def _copy_load_config(load_config: LoadConfig, load_format: str) -> LoadConfig:
    """Return a shallow copy of ``load_config`` with ``load_format`` replaced.

    The shared config object is never mutated: a temporary masquerade on it
    would be visible to concurrently loading draft/target models that share
    one LoadConfig. A shallow copy suffices (only the top-level attribute
    changes) and works for both the dataclass and the pydantic-model shapes
    ``LoadConfig`` takes across upstream releases.
    """
    copied = copy.copy(load_config)
    copied.load_format = load_format
    return copied


def _copy_load_config_without_extra_config(load_config: LoadConfig) -> LoadConfig:
    """Return a shallow copy of ``load_config`` with the extra config cleared.

    Upstream ``DefaultModelLoader.__init__`` validates
    ``model_loader_extra_config`` against a hardcoded whitelist and rejects the
    plugin-specific keys (``fast_restore``, ``checkpoint_path``, ``verify``,
    ``bulk_h2d``, ``bulk_chunk_mb``) before ``BigTensorConfig.from_extra_config``
    gets to parse them. Clearing the extra config on a copy keeps the shared
    config object untouched (see ``_copy_load_config``) while the superclass
    sees no keys it cannot validate; ``BigTensorLoader`` reads the plugin config
    from the original object.
    """
    copied = copy.copy(load_config)
    copied.model_loader_extra_config = {}
    return copied


class BigTensorDefaultLoader(DefaultModelLoader):
    """DefaultModelLoader that treats 'bigtensorloader' like 'safetensors'.

    The fresh-load path expects a safetensors checkpoint (the format the
    snapshot round-trip is validated with); ``_prepare_weights`` masquerades
    as safetensors so upstream keeps setting its allow_patterns.
    """

    def __init__(self, load_config: LoadConfig):
        # BigTensorLoader parses the plugin-specific model_loader_extra_config
        # itself (BigTensorConfig.from_extra_config) after this call; upstream
        # DefaultModelLoader.__init__ would reject fast_restore / checkpoint_path
        # against its hardcoded whitelist before that parsing runs. Hand the
        # superclass a shallow copy with the extra config cleared -- never mutate
        # the shared config object, which concurrently loading draft/target
        # models can read (see _copy_load_config).
        super().__init__(_copy_load_config_without_extra_config(load_config))

    def _prepare_weights(self, *args, **kwargs):
        # Masquerade on a copied config handed to an independent loader --
        # never by mutating the shared LoadConfig, which draft/target models
        # can read concurrently off one config object. Signature-agnostic
        # passthrough (*args, **kwargs): upstream changes this method's
        # positional signature across releases.
        if self.load_config.load_format == "bigtensorloader":
            fallback_loader = DefaultModelLoader(_copy_load_config(self.load_config, "safetensors"))
            return fallback_loader._prepare_weights(*args, **kwargs)
        return super()._prepare_weights(*args, **kwargs)
