# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-local options for the precompiled Ascend GDN prefill kernel."""

from copy import copy
from typing import TYPE_CHECKING, Literal

from pydantic import TypeAdapter, model_validator

from vllm_ascend.config_utils import config

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@config(frozen=True)
class GDNPrefillConfig:
    backend: Literal["auto", "tilelang_fused"] = "auto"
    artifact_dir: str | None = None
    fuse_norm: bool = True

    @model_validator(mode="after")
    def validate_artifact_dir(self):
        if self.backend == "tilelang_fused" and not self.artifact_dir:
            raise ValueError("gdn_prefill_config.artifact_dir is required for tilelang_fused")
        return self


_DEFAULT = GDNPrefillConfig()
_KERNEL_CONFIG_ATTR = "_ascend_gdn_prefill_config"


def configure_gdn_prefill(vllm_config: "VllmConfig") -> None:
    """Consume the GDN option before the common Ascend schema validates the other keys."""
    additional = vllm_config.additional_config
    if not additional or "gdn_prefill_config" not in additional:
        return
    options = TypeAdapter(GDNPrefillConfig).validate_python(additional["gdn_prefill_config"])

    # Derived model configs retain kernel_config, and workers receive it by pickle.
    # Copy it before binding so engines initialized from the same input stay independent.
    kernel_config = copy(vllm_config.kernel_config)
    setattr(kernel_config, _KERNEL_CONFIG_ATTR, options)
    vllm_config.kernel_config = kernel_config
    vllm_config.additional_config = {key: value for key, value in additional.items() if key != "gdn_prefill_config"}


def get_gdn_prefill_config(vllm_config: "VllmConfig") -> GDNPrefillConfig:
    return getattr(vllm_config.kernel_config, _KERNEL_CONFIG_ATTR, _DEFAULT)
