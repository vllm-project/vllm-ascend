# SPDX-License-Identifier: Apache-2.0
"""KV cache layout identification and transfer-route selection.

This module deliberately contains no Mooncake or device code.  It turns the
local and remote cache descriptions into a stable route decision so that the
homogeneous DMA path and heterogeneous conversion path cannot fall through to
one another.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

import regex as re

LAYOUT_METADATA_VERSION = 3
LAYOUT_VERSION = 1

# These names were emitted by the first heterogeneous implementation.  Keep
# accepting them during a rolling upgrade, but never use them as a model-wide
# selector without the detailed layout metadata and a compatible local target.
LEGACY_DSA_INT8_BF16 = "DSA_INT8_BF16"
LEGACY_DSA_FP8_PACKED = "DSA_FP8_PACKED"

DEEPSEEK_V4_FLASH_INT8_BF16 = "deepseek_v4_flash.dsa.int8_bf16.v1"
DEEPSEEK_V4_FLASH_FP8_PACKED = "deepseek_v4_flash.dsa.fp8_packed.v1"
DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8 = "deepseek_v4_flash.dsa.int8_bf16-to-fp8_packed.v1"

RouteMode = Literal["homogeneous", "heterogeneous", "unsupported"]


class KVCacheConverter(Protocol):
    """Model-specific converter interface selected by a layout-kind pair."""

    def transfer(self, req_meta: dict[str, Any], peer: Any) -> None: ...


@dataclass(frozen=True)
class KVTransferRoute:
    """The complete decision made before any remote DMA is submitted."""

    mode: RouteMode
    source_layout_kind: str
    target_layout_kind: str
    converter_key: str | None = None
    reason: str = ""


# A converter is selected by the pair of concrete layouts. Add new model pairs
# here without changing the connector's transfer-path dispatch.
HETEROGENEOUS_CONVERTERS: tuple[tuple[str, str, str], ...] = (
    (
        DEEPSEEK_V4_FLASH_INT8_BF16,
        DEEPSEEK_V4_FLASH_FP8_PACKED,
        DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8,
    ),
)


def _get_model_type(vllm_config: Any) -> str:
    model_config = getattr(vllm_config, "model_config", None)
    for config_name in ("hf_text_config", "hf_config"):
        config = getattr(model_config, config_name, None)
        model_type = getattr(config, "model_type", None)
        if model_type:
            return str(model_type)
    return "unknown"


def get_model_family(vllm_config: Any) -> str:
    """Return a stable model-family component for a layout kind."""
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    model_types = {
        str(getattr(config, "model_type", "")).lower().replace("-", "_").replace(".", "_")
        for config in (hf_config, hf_text_config)
        if getattr(config, "model_type", None)
    }
    model_type = _get_model_type(vllm_config).lower().replace("-", "_").replace(".", "_")
    if model_types & {"deepseek_v4_1", "deepseek_v4_1_text", "deepseek_v41", "deepseek_v41_text"}:
        return "deepseek_v41"
    if model_type.startswith("deepseek_v4_flash"):
        return "deepseek_v4_flash"
    if model_type.startswith("deepseek_v4_pro"):
        return "deepseek_v4_pro"
    if model_type.startswith("deepseek_v4"):
        text_config = hf_text_config if getattr(hf_text_config, "model_type", None) == "deepseek_v4" else hf_config
        num_experts = getattr(text_config, "n_routed_experts", None)
        if num_experts == 256:
            return "deepseek_v4_flash"
        if num_experts == 384:
            return "deepseek_v4_pro"
        return "deepseek_v4"
    if model_type.startswith("glm5_next"):
        return "glm5_next"
    return re.sub(r"[^a-z0-9_]+", "_", model_type).strip("_") or "unknown"


def get_cache_schema(vllm_config: Any) -> str:
    """Return the model cache schema used in a layout kind."""
    model_family = get_model_family(vllm_config)
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    if model_family.startswith("deepseek_v4") or hasattr(hf_config, "compress_ratios"):
        return "dsa"
    if model_family == "glm5_next":
        return "kda"
    return "generic"


def _get_layout_dtypes(tensor_layouts: list[Any]) -> set[str]:
    return {str(getattr(layout, "dtype", "")) for layout in tensor_layouts}


def get_physical_encoding(tensor_layouts: list[Any], model_family: str) -> str:
    """Describe the physical cache encoding without naming a model."""
    dtypes = _get_layout_dtypes(tensor_layouts)
    if model_family == "deepseek_v4_flash":
        if "torch.int8" in dtypes and "torch.bfloat16" in dtypes:
            return "int8_bf16"
        if "torch.float8_e4m3fn" in dtypes:
            return "fp8_packed"

    dtype_aliases = {
        "bfloat16": "bf16",
        "float16": "fp16",
        "float32": "fp32",
        "float64": "fp64",
        "float8_e4m3fn": "fp8_e4m3fn",
        "float8_e5m2": "fp8_e5m2",
    }
    dtype_names = sorted(
        dtype_aliases.get(dtype.removeprefix("torch."), dtype.removeprefix("torch."))
        for dtype in dtypes
        if dtype.startswith("torch.")
    )
    return "_".join(dtype_names) if dtype_names else "unknown"


def build_layout_kind(vllm_config: Any, tensor_layouts: list[Any]) -> str:
    """Build ``model.schema.encoding.version`` from the registered cache."""
    model_family = get_model_family(vllm_config)
    return (
        f"{model_family}.{get_cache_schema(vllm_config)}."
        f"{get_physical_encoding(tensor_layouts, model_family)}.v{LAYOUT_VERSION}"
    )


def _upgrade_legacy_kind(layout_kind: str, target_layout_kind: str) -> str:
    """Scope legacy labels to the local DeepSeek profile during migration."""
    if not target_layout_kind.startswith("deepseek_v4_flash.dsa."):
        return layout_kind
    target_prefix = target_layout_kind.rsplit(".", 2)[0]
    if layout_kind == LEGACY_DSA_INT8_BF16:
        return f"{target_prefix}.int8_bf16.v{LAYOUT_VERSION}"
    if layout_kind == LEGACY_DSA_FP8_PACKED:
        return f"{target_prefix}.fp8_packed.v{LAYOUT_VERSION}"
    return layout_kind


def resolve_transfer_route(
    source_layout_kind: str,
    target_layout_kind: str,
    *,
    source_heterogeneous_enabled: bool,
    target_heterogeneous_enabled: bool,
) -> KVTransferRoute:
    """Resolve a route before any transfer-engine operation is submitted."""
    source = _upgrade_legacy_kind(source_layout_kind, target_layout_kind)
    target = target_layout_kind

    # A legacy producer may not advertise a layout kind.  Existing compatible
    # direct-DMA deployments remain valid and are guarded by physical-layout
    # checks in the connector.
    if not source or not target:
        if not source_heterogeneous_enabled and not target_heterogeneous_enabled:
            return KVTransferRoute("homogeneous", source, target, reason="legacy peer metadata")
        return KVTransferRoute(
            "unsupported",
            source,
            target,
            reason="layout metadata is required when heterogeneous transfer is enabled",
        )
    if source == target:
        return KVTransferRoute("homogeneous", source, target)

    if not source_heterogeneous_enabled or not target_heterogeneous_enabled:
        return KVTransferRoute(
            "unsupported",
            source,
            target,
            reason="heterogeneous KV transfer is disabled on one side",
        )

    converter_key = next(
        (
            key
            for source_kind, target_kind, key in HETEROGENEOUS_CONVERTERS
            if (source_kind, target_kind) == (source, target)
        ),
        None,
    )
    if converter_key is None:
        return KVTransferRoute(
            "unsupported",
            source,
            target,
            reason="no registered KV layout converter exists for this pair",
        )
    return KVTransferRoute("heterogeneous", source, target, converter_key=converter_key)


def resolve_metadata_route(
    source_layout_kind: str,
    target_layout_kind: str,
    *,
    source_heterogeneous_enabled: bool,
    target_heterogeneous_enabled: bool,
    source_metadata_version: int,
    target_metadata_version: int,
) -> KVTransferRoute:
    """Resolve both peers' declarations and reject incomplete conversion schemas."""
    route = resolve_transfer_route(
        source_layout_kind,
        target_layout_kind,
        source_heterogeneous_enabled=source_heterogeneous_enabled,
        target_heterogeneous_enabled=target_heterogeneous_enabled,
    )
    minimum_metadata_version = min(source_metadata_version, target_metadata_version)
    if route.mode == "heterogeneous" and minimum_metadata_version < LAYOUT_METADATA_VERSION:
        return KVTransferRoute(
            "unsupported",
            route.source_layout_kind,
            route.target_layout_kind,
            reason=f"heterogeneous conversion requires metadata version {LAYOUT_METADATA_VERSION}",
        )
    return route
