# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Configuration validation and reconciliation for Ascend HiSparse."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_ASCEND_UNSUPPORTED_EXTERNAL_STORE_CONNECTORS = (
    "MooncakeConnectorStoreV1",
    "UCMConnector",
    "UCMConnectorV1",
)


def validate_hisparse_auto_host_mem_config(vllm_config: VllmConfig) -> None:
    """Validate connectors used with ``hisparse_config.auto_total_host_mem_gib``."""
    attention_config = getattr(vllm_config, "attention_config", None)
    hisparse_config = getattr(attention_config, "hisparse_config", None)
    auto_host_mem = getattr(hisparse_config, "auto_total_host_mem_gib", None)
    if auto_host_mem is None:
        return

    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer_config is None:
        return

    if kv_transfer_config.has_connector("AscendStoreConnector"):
        raise ValueError(
            "hisparse_config.auto_total_host_mem_gib cannot be combined with AscendStoreConnector; "
            "configure HiSparseConnector and AscendStoreConnector explicitly in MultiConnector."
        )

    for name in _ASCEND_UNSUPPORTED_EXTERNAL_STORE_CONNECTORS:
        if kv_transfer_config.has_connector(name):
            raise ValueError(
                f"hisparse_config.auto_total_host_mem_gib cannot be combined with {name}; "
                f"HiSparseConnector is not supported with {name}."
            )

    if kv_transfer_config.has_connector("AscendOffloadingConnector"):
        raise ValueError(
            "hisparse_config.auto_total_host_mem_gib cannot be combined with AscendOffloadingConnector; "
            "remove it so auto_total_host_mem_gib manages OffloadingConnector automatically or configure "
            "connectors explicitly."
        )

    parallel_config = getattr(vllm_config, "parallel_config", None)
    pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
    if pcp_size > 1 and kv_transfer_config.has_connector("OffloadingConnector"):
        raise ValueError(
            "hisparse_config.auto_total_host_mem_gib with prefix caching (OffloadingConnector) "
            "is not supported when prefill_context_parallel_size > 1; "
            "pass --no-enable-prefix-caching or configure HiSparseConnector explicitly."
        )


def reconcile_hisparse_auto_host_mem_config(vllm_config: VllmConfig) -> None:
    """Order connectors built by ``hisparse_config.auto_total_host_mem_gib``."""
    attention_config = getattr(vllm_config, "attention_config", None)
    hisparse_config = getattr(attention_config, "hisparse_config", None)
    if getattr(hisparse_config, "auto_total_host_mem_gib", None) is None:
        return

    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer_config is None:
        return

    if getattr(kv_transfer_config, "kv_connector", None) == "MultiConnector":
        extra = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
        connectors = extra.get("connectors")
        if isinstance(connectors, list):
            hisparse_idx = next(
                (i for i, c in enumerate(connectors) if c.get("kv_connector") == "HiSparseConnector"),
                None,
            )
            memfabric_idx = next(
                (
                    i
                    for i, c in enumerate(connectors)
                    if c.get("kv_connector") == "MooncakeConnectorV2"
                    and (c.get("kv_connector_extra_config") or {}).get("transfer_backend") == "memfabric"
                ),
                None,
            )
            if memfabric_idx is not None:
                if hisparse_idx is not None and hisparse_idx > memfabric_idx:
                    # validate_hisparse_pd_order() requires HiSparseConnector before MemFabric MooncakeConnectorV2.
                    connectors.insert(memfabric_idx, connectors.pop(hisparse_idx))
                    memfabric_idx += 1
                offload_idx = next(
                    (i for i, c in enumerate(connectors) if c.get("kv_connector") == "OffloadingConnector"),
                    None,
                )
                if offload_idx is not None and offload_idx > memfabric_idx:
                    # Place OffloadingConnector ahead of MemFabric MooncakeConnectorV2 so D checks local CPU offload
                    # before claiming remote prefill tokens from P.
                    connectors.insert(memfabric_idx, connectors.pop(offload_idx))
