# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Declarative registry of the CANN ``cann_ops_transformer`` operators used here.

Every Python operator, torch-registered operator, and submodule entry point
that vllm-ascend consumes from the optional ``cann_ops_transformer`` package is
declared once in :data:`OP_SPECS`. Adding a new operator means adding one
:class:`OpSpec` entry and resolving it through the package facade; the loader,
capability probes, tests, and generated inventories derive from this table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..common.registry import BaseOpSpec, BaseRegistry

OpSource = Literal["python", "torch", "dual", "submodule"]


@dataclass(frozen=True)
class OpSpec(BaseOpSpec):
    """One managed entry point from ``cann_ops_transformer``.

    Attributes:
        name: Public name exposed by the ``ops_transformer`` facade.
        group: Functional area used for documentation and coverage reports.
        source: Where the entry point lives: an attribute of
            ``cann_ops_transformer.ops`` (``python``), a ``torch.ops`` entry
            (``torch``), either binding with the Python attribute preferred
            (``dual``), or a submodule below ``cann_ops_transformer.ops``
            (``submodule``).
        module: Relative to ``cann_ops_transformer.ops``. For ``submodule``
            entries it is the module that provides ``attr``; for ``python`` and
            ``torch`` entries it is an optional submodule imported and prepared
            first so the operator is registered or its native backend is loaded.
        legacy_modules: Alternate submodule paths tried when ``module`` is
            unavailable, for CANN builds that expose the same code at the root.
        attr: Symbol to read from the resolved submodule. ``None`` returns the
            module itself (preload-only entries).
        companion: Compute or metadata partner operator, when applicable.
        features: Capability probes from ``capabilities.py`` that this
            operator is known to gate on.
    """

    source: OpSource
    module: str | None = None
    legacy_modules: tuple[str, ...] = ()
    attr: str | None = None
    companion: str | None = None
    features: frozenset[str] = frozenset()


def _pair(
    name: str,
    group: str,
    source: OpSource,
    *,
    features: frozenset[str] = frozenset(),
) -> tuple[OpSpec, OpSpec]:
    """Declare a compute operator and its metadata operator as one pair."""
    metadata = f"{name}_metadata"
    return (
        OpSpec(name=name, group=group, source=source, companion=metadata, features=features),
        OpSpec(name=metadata, group=group, source=source, companion=name, features=features),
    )


OP_SPECS: tuple[OpSpec, ...] = (
    # Attention, sparse attention, and indexer operators.
    *_pair("flash_attn", "attention", "python"),
    *_pair("quant_flash_attn", "attention", "python"),
    OpSpec(
        "generic_block_sparse_attention",
        "attention",
        "python",
        module="attention.generic_block_sparse_attention.generic_block_sparse_attention",
        companion="generic_block_sparse_attention_metadata",
    ),
    OpSpec(
        "generic_block_sparse_attention_metadata",
        "attention",
        "python",
        companion="generic_block_sparse_attention",
    ),
    *_pair("lightning_indexer", "attention", "dual"),
    *_pair("quant_lightning_indexer", "attention", "dual"),
    OpSpec("kv_quant_sparse_flash_attention", "attention", "python"),
    OpSpec("msa_index_score", "attention", "python", features=frozenset({"return_choice"})),
    OpSpec("msa_index_score_v2", "attention", "python", features=frozenset({"return_choice"})),
    OpSpec("indexer_quant_cache", "attention", "python"),
    OpSpec("key_pool", "attention", "torch"),
    OpSpec("pool_key_indexer", "attention", "torch"),
    OpSpec("kv_compress_epilog", "attention", "torch"),
    # MLA and sparse MLA operators.
    *_pair("flash_mla", "mla", "python"),
    *_pair("quant_flash_mla", "mla", "python"),
    *_pair("sparse_flash_mla", "mla", "torch"),
    *_pair("quant_sparse_flash_mla", "mla", "torch"),
    *_pair("mixed_quant_sparse_flash_mla", "mla", "torch"),
    OpSpec("mla_prolog", "mla", "python"),
    OpSpec(
        "quant_mla_prolog",
        "mla",
        "submodule",
        module="attention.quant_mla_prolog.quant_mla_prolog",
        attr="quant_mla_prolog",
    ),
    # MHC fusion operators.
    OpSpec("mega_mhc", "mhc", "python"),
    OpSpec(
        "text_gated_residual",
        "mhc",
        "torch",
        module="mhc.text_gated_residual.text_gated_residual",
    ),
    # MoE operators.
    OpSpec("mega_moe", "moe", "python", features=frozenset({"mixed_int_shared"})),
    OpSpec("get_symm_buffer_for_mega_moe", "moe", "python"),
    # MC2 and communication helpers.
    OpSpec("all_gather_quant_matmul", "mc2", "python"),
    OpSpec(
        "comm_channel_builder_manager",
        "mc2",
        "submodule",
        module="mc2.common",
        attr="CommChannelBuilderManager",
    ),
    OpSpec(
        "comm_context",
        "mc2",
        "submodule",
        module="mc2.common.comm_context",
        legacy_modules=("comm_context",),
    ),
)


class OpsTransformerRegistry(BaseRegistry[OpSpec]):
    """Validate ops-transformer binding sources and metadata companions."""

    def _validate_spec(self, spec: OpSpec) -> None:
        super()._validate_spec(spec)
        if spec.source not in {"python", "torch", "dual", "submodule"}:
            raise ValueError(f"ops-transformer operator '{spec.name}' has unknown source '{spec.source}'")
        if spec.source == "submodule" and spec.module is None:
            raise ValueError(f"submodule operator '{spec.name}' must declare a module path")
        if spec.source != "submodule" and spec.attr is not None:
            raise ValueError(f"non-submodule operator '{spec.name}' must not declare attr")
        if spec.source == "dual" and spec.module is not None:
            raise ValueError(f"dual-binding operator '{spec.name}' must not declare module")
        if spec.source != "submodule" and spec.legacy_modules:
            raise ValueError(f"non-submodule operator '{spec.name}' must not declare legacy_modules")

    def _validate_registry(self) -> None:
        self._validate_companions()


_registry = OpsTransformerRegistry(OP_SPECS, package="cann_ops_transformer", display_name="ops-transformer")


def get_spec(name: str) -> OpSpec | None:
    """Return the spec for ``name`` or ``None`` when it is not registered."""
    return _registry.get_spec(name)


def operator_names() -> frozenset[str]:
    """Return the names of all managed ops-transformer entry points."""
    return _registry.operator_names()
