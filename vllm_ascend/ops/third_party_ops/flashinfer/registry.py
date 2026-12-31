# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Declarative inventory of the FlashInfer APIs consumed by vllm-ascend.

FlashInfer owns the implementation catalog and creates its public model
namespaces dynamically. vllm-ascend therefore registers only the entry points
it actually consumes, together with their version-compatible export paths and
any vLLM-specific resolver policy.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..common.registry import BaseOpSpec, BaseRegistry

PACKAGE = "flashinfer"
_KNOWN_POLICIES = frozenset({"dsl_full_miss_fused"})


@dataclass(frozen=True)
class FlashInferOpSpec(BaseOpSpec):
    """One managed FlashInfer entry point.

    Attributes:
        name: FlashInfer's canonical logical operator name, such as
            ``attention.quant_flash_attn`` or ``hy_v4.key_pool_indexer``.
        group: Functional area used by inventory and coverage checks.
        paths: Candidate ``(module, attribute)`` locations in priority order.
            This supports wheels that expose generic operators both at the
            package top level and in their domain module.
        companion: Compute or metadata partner operator, when applicable.
        policy: Optional vLLM-specific resolver policy for entry points that
            cannot use the public callable directly.
        requirements: Optional dependency modules needed by ``policy``.
    """

    paths: tuple[tuple[str, str], ...]
    companion: str | None = None
    policy: str | None = None
    requirements: tuple[str, ...] = ()


def _flat_paths(name: str, domain: str) -> tuple[tuple[str, str], ...]:
    return (
        (PACKAGE, name),
        (f"{PACKAGE}.{domain}", name),
    )


OP_SPECS: tuple[FlashInferOpSpec, ...] = (
    # Quantized attention and its metadata schedule.
    FlashInferOpSpec(
        "attention.quant_flash_attn",
        "attention",
        _flat_paths("quant_flash_attn", "attention"),
        companion="attention.quant_flash_attn_metadata",
    ),
    FlashInferOpSpec(
        "attention.quant_flash_attn_metadata",
        "attention",
        _flat_paths("quant_flash_attn_metadata", "attention"),
        companion="attention.quant_flash_attn",
    ),
    # HY4 operators are model-owned and therefore only live in flashinfer.hy_v4.
    FlashInferOpSpec(
        "hy_v4.key_pool_norm",
        "hy_v4",
        ((f"{PACKAGE}.hy_v4", "key_pool_norm"),),
    ),
    FlashInferOpSpec(
        "hy_v4.pool_key_indexer",
        "hy_v4",
        ((f"{PACKAGE}.hy_v4", "pool_key_indexer"),),
        companion="hy_v4.pool_key_indexer_metadata",
    ),
    FlashInferOpSpec(
        "hy_v4.pool_key_indexer_metadata",
        "hy_v4",
        ((f"{PACKAGE}.hy_v4", "pool_key_indexer_metadata"),),
        companion="hy_v4.pool_key_indexer",
    ),
    # GLM-5.4 HiSparse operators.
    FlashInferOpSpec(
        "glm_v5.quant_sparse_flash_attention",
        "glm_v5",
        ((f"{PACKAGE}.glm_v5", "quant_sparse_flash_attention"),),
    ),
    FlashInferOpSpec(
        "glm_v5.mixed_quant_sparse_flash_mla",
        "glm_v5",
        ((f"{PACKAGE}.glm_v5", "mixed_quant_sparse_flash_mla"),),
    ),
    FlashInferOpSpec(
        "glm_v5.mixed_qsfa_gather",
        "glm_v5",
        ((f"{PACKAGE}.glm_v5", "mixed_qsfa_gather"),),
        policy="dsl_full_miss_fused",
        requirements=("catlass.tla",),
    ),
    # Fused MoE operator used behind a capture-safe policy.
    FlashInferOpSpec(
        "fused_moe.add_rms_norm_moe",
        "fused_moe",
        (
            (f"{PACKAGE}.fused_moe", "add_rms_norm_moe"),
            (PACKAGE, "add_rms_norm_moe"),
        ),
    ),
)


class FlashInferRegistry(BaseRegistry[FlashInferOpSpec]):
    """Validate FlashInfer export paths, policies, and metadata companions."""

    def _validate_spec(self, spec: FlashInferOpSpec) -> None:
        super()._validate_spec(spec)
        if not spec.paths:
            raise ValueError(f"FlashInfer operator '{spec.name}' must declare at least one path")
        for module, attr in spec.paths:
            self._validate_module(spec, module, self.package)
            self._validate_attr(spec, attr, required=True)
        if spec.policy is not None and spec.policy not in _KNOWN_POLICIES:
            raise ValueError(f"FlashInfer operator '{spec.name}' uses unknown policy '{spec.policy}'")

    def _validate_registry(self) -> None:
        self._validate_companions()


_registry = FlashInferRegistry(OP_SPECS, package=PACKAGE, display_name="FlashInfer")


def get_spec(name: str) -> FlashInferOpSpec | None:
    """Return the spec for ``name`` or ``None`` when it is not registered."""
    return _registry.get_spec(name)


def operator_names() -> frozenset[str]:
    """Return all managed FlashInfer logical operator names."""
    return _registry.operator_names()
