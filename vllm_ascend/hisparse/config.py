# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Configuration validation and reconciliation for Ascend HiSparse."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.config.attention import HiSparseConfig
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.hisparse.utils import URMA_PREFETCH_KEY as _URMA_KEY
from vllm_ascend.hisparse.utils import is_urma_prefetch_enabled

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_ASCEND_UNSUPPORTED_EXTERNAL_STORE_CONNECTORS = (
    "MooncakeConnectorStoreV1",
    "UCMConnector",
    "UCMConnectorV1",
)


def defer_colocated_hisparse(config: VllmConfig) -> None:
    """Let Ascend configure direct HiSparse after Core's PP check."""
    transfer = getattr(config, "kv_transfer_config", None)
    if transfer is None or transfer.kv_connector != "HiSparseConnector":
        return
    parallel = config.parallel_config
    hisparse = config.attention_config.hisparse_config or HiSparseConfig()
    # TODO(vllm-project/vllm#71721): Remove both hooks once Core supports PP.
    # Leave all other combinations to Core's normal validation. The direct
    # connector does not require a piecewise graph or layerwise transfers.
    if (
        parallel.pipeline_parallel_size > 1
        and transfer.kv_connector_module_path is None
        and transfer.kv_role == "kv_both"
        and hisparse.auto_total_host_mem_gib is None
        and parallel.decode_context_parallel_size == 1
        and not parallel.use_ubatching
        # DSpark replaces the projected groups with its own page ownership.
        and (config.speculative_config is None or config.speculative_config.method != "dspark")
        and config.scheduler_config.scheduler_reserve_full_isl
        and config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL
        and config.model_config is not None
        and hasattr(config.model_config.hf_text_config, "index_topk")
    ):
        config._ascend_hisparse_pp = (transfer, hisparse)
        config.kv_transfer_config = None
        config.attention_config.hisparse_config = None


def restore_colocated_hisparse(config: VllmConfig) -> None:
    """Restore the original options before Ascend validation and HMA setup."""
    pending = vars(config).pop("_ascend_hisparse_pp", None)
    if pending is not None:
        config.kv_transfer_config, config.attention_config.hisparse_config = pending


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


def validate_urma_prefetch_config(config: VllmConfig) -> None:
    """Validate local URMA options and connector roles during startup."""
    transfer = getattr(config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", None)
    if transfer is None or not extra:
        return
    entries: list[dict[str, Any]]
    if transfer.kv_connector == "MultiConnector":
        entries = extra.get("connectors", [])
    elif transfer.kv_connector == "HiSparseConnector":
        entries = [
            {
                "kv_connector": transfer.kv_connector,
                "kv_role": getattr(transfer, "kv_role", None),
                "kv_connector_extra_config": extra,
            }
        ]
    else:
        return

    for connector in entries:
        if connector.get("kv_connector") != "HiSparseConnector":
            continue
        if _URMA_KEY in connector:
            raise ValueError(f"{_URMA_KEY} belongs in HiSparseConnector.kv_connector_extra_config")
        options = connector.get("kv_connector_extra_config") or {}
        if _URMA_KEY in options and not isinstance(options[_URMA_KEY], bool):
            raise ValueError(f"HiSparseConnector {_URMA_KEY} must be a JSON boolean")

    if not is_urma_prefetch_enabled(config):
        return

    if getattr(transfer, "kv_connector_module_path", None) or any(c.get("kv_connector_module_path") for c in entries):
        raise ValueError(f"{_URMA_KEY}=true requires built-in connectors")
    seen_mooncake = False
    for connector in entries:
        name = connector.get("kv_connector")
        role = connector.get("kv_role")
        if role == "kv_producer":
            raise ValueError(f"{_URMA_KEY}=true requires a Decode worker in P/D deployments")
        if name in ("HiSparseConnector", "AscendStoreConnector", "OffloadingConnector"):
            continue
        if name != "MooncakeConnectorV2":
            raise ValueError(f"{_URMA_KEY}=true requires MooncakeConnectorV2 for P/D transfer, got {name}")
        if seen_mooncake:
            raise ValueError(f"{_URMA_KEY}=true supports at most one MooncakeConnectorV2")
        seen_mooncake = True
        if role != "kv_consumer":
            raise ValueError(f"{_URMA_KEY}=true requires a Decode worker with MooncakeConnectorV2 kv_role=kv_consumer")
        if (connector.get("kv_connector_extra_config") or {}).get("transfer_backend") != "memfabric":
            raise ValueError(f"{_URMA_KEY}=true requires MooncakeConnectorV2 transfer_backend=memfabric")

    if seen_mooncake:
        p = config.parallel_config
        parallel = (
            p.tensor_parallel_size,
            p.pipeline_parallel_size,
            p.prefill_context_parallel_size,
            p.decode_context_parallel_size,
        )
        if parallel != (1, 1, 1, 1):
            raise ValueError(
                f"{_URMA_KEY}=true requires TP=PP=PCP=DCP=1 on P/D Decode workers. "
                f"Got (TP, PP, PCP, DCP) = {parallel}. Disable URMA prefetch to keep this configuration."
            )
