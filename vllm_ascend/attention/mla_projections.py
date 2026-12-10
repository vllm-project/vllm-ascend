# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind MLA projection attributes to the modules the LoRA manager replaces."""

from typing import Any

from torch import nn

MLA_PROJECTION_NAMES = (
    "fused_qkv_a_proj",
    "q_b_proj",
    "q_proj",
    "kv_a_proj_with_mqa",
    "o_proj",
    "g_proj",
)


class MLAProjectionMixin:
    """Resolve MLA projections through the container the LoRA manager rewires.

    The attention implementations are not nn.Modules, so modules captured in
    ``__init__`` are invisible to module replacement. With LoRA enabled the
    model-facing wrapper shares a ``ModuleDict`` of the same projections; the
    LoRA manager rewires that container, and these attributes read it lazily.
    """

    q_lora_rank: int | None
    q_proj: nn.Module
    o_proj: nn.Module
    fused_qkv_a_proj: nn.Module | None
    kv_a_proj_with_mqa: nn.Module | None
    g_proj: nn.Module | None
    projections: Any

    def _init_projections(self, layers: dict[str, Any]) -> None:
        query = "q_proj" if self.q_lora_rank is None else "q_b_proj"
        self._projection_keys = {
            "q_proj": query,
            "fused_qkv_a_proj": "fused_qkv_a_proj",
            "kv_a_proj_with_mqa": "kv_a_proj_with_mqa",
            "o_proj": "o_proj",
            "g_proj": "g_proj",
        }
        shared = layers.get("projections")
        self.projections = shared or {
            name: layers.get(name) for name in MLA_PROJECTION_NAMES if layers.get(name) is not None
        }

    def __getattr__(self, name: str) -> Any:
        keys = self.__dict__.get("_projection_keys")
        if keys is not None and name in keys:
            try:
                return self.projections[keys[name]]
            except KeyError:
                return None
        if hasattr(super(), "__getattr__"):
            return super().__getattr__(name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        keys = self.__dict__.get("_projection_keys")
        if keys is not None and name in keys:
            self.projections[keys[name]] = value
        else:
            super().__setattr__(name, value)
