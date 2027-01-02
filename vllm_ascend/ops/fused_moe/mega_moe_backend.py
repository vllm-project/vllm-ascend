# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pluggable backend contract and registry for self-dispatching MegaMoE experts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig

from vllm_ascend.ascend_config import (
    DEEPEP_MEGA_MOE_BACKEND,
    DEEPEP_MEGA_MOE_OPT_BACKEND,
    DEEPGEMM_MEGA_MOE_BACKEND,
    DEEPGEMM_MEGA_MOE_OPT_BACKEND,
    _get_requested_moe_backend,
)
from vllm_ascend.quantization.quant_type import QuantType

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult


class MegaMoEBackend(ABC):
    """Runtime contract for self-dispatching MegaMoE expert backends."""

    topk_ids: torch.Tensor

    @abstractmethod
    def __init__(self, layer: torch.nn.Module) -> None:
        """Pack weights and allocate symmetric buffers for ``layer``."""

    @classmethod
    @abstractmethod
    def is_supported(
        cls,
        moe_config: Any,
        quant_type: QuantType,
        packed_weights: Any,
        *,
        backend_name: str,
    ) -> bool:
        """Return whether this backend can execute a layer with the given config."""

    @abstractmethod
    def supports_mega_gate(
        self,
        layer: torch.nn.Module,
        gate: torch.nn.Module | None,
        hidden_states: torch.Tensor,
        image_token_mask: torch.Tensor | None = None,
    ) -> bool:
        """Return whether routing can fuse with ``gate`` (populates ``self.topk_ids``)."""

    @abstractmethod
    def mx_activation_output(self, x: torch.Tensor) -> tuple[torch.Tensor, ...] | None:
        """Return pre-allocated MX activation destinations for fused mHC, if supported."""

    @abstractmethod
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor | None,
        topk_ids: torch.Tensor | None,
        *,
        gate: torch.nn.Module | None = None,
        prequantized_mx: tuple[torch.Tensor, ...] | None = None,
        image_token_mask: torch.Tensor | None = None,
    ) -> FusedExpertsResult:
        """Run fused dispatch, grouped GEMM, and combine for one MoE layer."""


def get_out_of_tree_mega_moe_backends() -> dict[str, type[MegaMoEBackend]]:
    """Return Ascend out-of-tree MegaMoE backends registered on ``NPUPlatform``."""
    from vllm_ascend.ops.fused_moe.deepep_mega_moe import DeepEpMegaMoEExperts
    from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts

    return {
        DEEPGEMM_MEGA_MOE_OPT_BACKEND: DeepGemmExperts,
        DEEPEP_MEGA_MOE_BACKEND: DeepEpMegaMoEExperts,
        DEEPEP_MEGA_MOE_OPT_BACKEND: DeepEpMegaMoEExperts,
    }


def get_registered_mega_moe_backends() -> dict[str, type[MegaMoEBackend]]:
    """Return all MegaMoE backends (in-tree + platform out-of-tree) keyed by name."""
    from vllm.platforms import current_platform

    from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts

    # Keep in-tree ``deep_gemm_mega_moe`` out of NPUPlatform.get_moe_backends()
    # so vLLM's InTreeMoEBackend allowlist check never rejects it.
    backends: dict[str, type[MegaMoEBackend]] = {
        DEEPGEMM_MEGA_MOE_BACKEND: DeepGemmExperts,
    }
    get_moe_backends = getattr(current_platform, "get_moe_backends", None)
    if callable(get_moe_backends):
        for name, backend_cls in get_moe_backends().items():
            if isinstance(backend_cls, type) and issubclass(backend_cls, MegaMoEBackend):
                backends[name] = backend_cls
    return backends


def resolve_mega_moe_backend_for_layer(
    moe_config: Any,
    quant_type: QuantType,
    packed_weights: Any,
    vllm_config: VllmConfig | None = None,
) -> type[MegaMoEBackend] | None:
    """Return the active ``MegaMoEBackend`` class for a layer, or ``None`` if unsupported."""
    backend_name = _get_requested_moe_backend(vllm_config)
    if not backend_name:
        return None
    backend_cls = get_registered_mega_moe_backends().get(backend_name)
    if backend_cls is None or not backend_cls.is_supported(
        moe_config,
        quant_type,
        packed_weights,
        backend_name=backend_name,
    ):
        return None
    return backend_cls


def build_mega_moe_experts(layer: torch.nn.Module) -> MegaMoEBackend:
    """Instantiate the resolved ``MegaMoEBackend`` for a layer after weight loading."""
    moe_config = getattr(layer, "moe_config", None)
    backend_cls: type[MegaMoEBackend] | None = getattr(moe_config, "mega_moe_backend_cls", None)
    if backend_cls is None:
        backend_name = _get_requested_moe_backend()
        if backend_name:
            backend_cls = get_registered_mega_moe_backends().get(backend_name)
    if backend_cls is None:
        # Legacy fallback when tests set moe_config.deepgemm_mega_moe=True
        # without configuring kernel_config.moe_backend or setup_moe_comm_method().
        from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts

        backend_cls = DeepGemmExperts
    return backend_cls(layer)
