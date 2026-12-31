# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pluggable backend interface and registry for self-dispatching MegaMoE experts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig

from vllm_ascend.ascend_config import DEEPGEMM_MEGA_MOE_BACKEND, _get_requested_moe_backend
from vllm_ascend.quantization.quant_type import QuantType

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult


class MegaMoEBackend(ABC):
    """Abstract runtime contract for self-dispatching MegaMoE expert backends.

    Subclasses own backend-specific layer admission (``is_supported``), weight
    packing and symmetric buffer setup (``__init__``), optional fused gate /
    mHC direct-write hooks, and fused dispatch-GEMM-combine execution
    (``apply``).

    Out-of-tree backends register themselves in
    ``NPUPlatform.get_moe_backends()``; in-tree vLLM backend names (such as
    ``deep_gemm_mega_moe``) are mapped here so ``NPUPlatform.get_moe_backends``
    never collides with vLLM's ``InTreeMoEBackend`` allowlist.
    """

    @abstractmethod
    def __init__(self, layer: torch.nn.Module) -> None:
        """Initialize backend state and pack layer weights after checkpoint loading."""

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
        """Return whether this backend can fuse routing with ``gate``.

        Backends returning ``True`` must populate ``self.topk_ids`` during
        ``apply(..., gate=...)`` so EPLB load recording can slice it.
        """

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


def get_registered_mega_moe_backends() -> dict[str, type[MegaMoEBackend]]:
    """Return all Ascend MegaMoE backends keyed by ``kernel_config.moe_backend``."""
    from vllm.platforms import current_platform

    from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts

    backends: dict[str, type[MegaMoEBackend]] = {
        DEEPGEMM_MEGA_MOE_BACKEND: DeepGemmExperts,
    }
    get_moe_backends = getattr(current_platform, "get_moe_backends", None)
    if callable(get_moe_backends):
        for name, backend_cls in get_moe_backends().items():
            if isinstance(backend_cls, type) and issubclass(backend_cls, MegaMoEBackend):
                backends[name] = backend_cls
    return backends


def resolve_requested_mega_moe_backend(
    vllm_config: VllmConfig | None = None,
) -> tuple[str, type[MegaMoEBackend]] | None:
    """Resolve the requested ``--moe-backend`` name to a registered ``MegaMoEBackend`` class."""
    moe_backend = _get_requested_moe_backend(vllm_config)
    if not moe_backend:
        return None
    backend_cls = get_registered_mega_moe_backends().get(moe_backend)
    if backend_cls is None:
        return None
    return moe_backend, backend_cls


def resolve_mega_moe_backend_for_layer(
    moe_config: Any,
    quant_type: QuantType,
    packed_weights: Any,
    vllm_config: VllmConfig | None = None,
) -> type[MegaMoEBackend] | None:
    """Return the active ``MegaMoEBackend`` class for a layer, or ``None`` if unsupported."""
    resolved = resolve_requested_mega_moe_backend(vllm_config)
    if resolved is None:
        return None
    backend_name, backend_cls = resolved
    if not backend_cls.is_supported(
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
        # Fallback for callers/tests that set moe_config.deepgemm_mega_moe=True
        # without running setup_moe_comm_method().
        from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts

        backend_cls = DeepGemmExperts
    return backend_cls(layer)
