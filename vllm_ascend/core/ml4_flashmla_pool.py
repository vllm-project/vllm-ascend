# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Opt-in for Mistral Large 4's replicated, BF16 DSpARK KV in Memcache PD."""

from typing import Any

# TODO: Replace this model-specific opt-in when the attention backend and both
# connectors negotiate the same physical cache layout through a shared interface.
ML4_POOL_OPTION = "enable_ml4_dspark_flashmla_pool"
ML4_POOL_LAYOUT = "ml4-dspark-bf16-b128-token512x64-v1"


def ml4_pool_requested(config: Any) -> bool:
    extra = getattr(config, "additional_config", None)
    if not isinstance(extra, dict):
        return False
    value = extra.get(ML4_POOL_OPTION, False)
    if type(value) is not bool:
        raise ValueError(f"additional_config.{ML4_POOL_OPTION} must be a boolean")
    return value


def validate_ml4_pool(config: Any) -> None:
    """Validate the original MultiConnector before it is split into children."""
    spec = getattr(config, "speculative_config", None)
    draft = getattr(spec, "draft_model_config", None)
    if getattr(spec, "method", None) != "dspark" or "MistralLarge4DSparkModel" not in (
        getattr(draft, "architectures", None) or ()
    ):
        raise ValueError(f"{ML4_POOL_OPTION} requires a Mistral Large 4 DSpARK draft")
    transfer = config.kv_transfer_config
    if (
        getattr(transfer, "kv_connector", None) != "MultiConnector"
        or getattr(transfer, "kv_connector_module_path", None) is not None
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
    ):
        raise ValueError(f"{ML4_POOL_OPTION} requires a native producer/consumer MultiConnector")
    producer = transfer.kv_role == "kv_producer"
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.tensor_parallel_size != 4
        or parallel.prefill_context_parallel_size != (2 if producer else 1)
        or config.additional_config.get("enable_kvpp", False)
    ):
        raise ValueError(f"{ML4_POOL_OPTION} requires TP4, P PCP2, D PCP1, PP1, DCP1 and no KVPP")
    extra = transfer.kv_connector_extra_config
    children = extra.get("connectors") if isinstance(extra, dict) else None
    if (
        not isinstance(children, list)
        or len(children) != 2
        or any(
            not isinstance(child, dict)
            or child.get("kv_connector_module_path") is not None
            or child.get("kv_role") != transfer.kv_role
            or not isinstance(child.get("kv_connector_extra_config", {}), dict)
            for child in children
        )
        or [child.get("kv_connector") for child in children] != ["MooncakeConnectorV2", "AscendStoreConnector"]
    ):
        raise ValueError(f"{ML4_POOL_OPTION} requires native MooncakeConnectorV2 followed by AscendStoreConnector")
    pd = children[0].get("kv_connector_extra_config", {})
    store = children[1].get("kv_connector_extra_config", {})
    if (
        type(pd.get("use_layerwise", False)) is not bool
        or store.get("backend") != "memcache"
        or store.get("use_layerwise", False) is not producer
        or store.get("enable_lookup", producer) is not producer
        or store.get("save_decode_cache", False) is not False
        or "store_tp_size" in store
        or "layerwise_num_shared_buffers" in store
    ):
        raise ValueError(f"{ML4_POOL_OPTION} requires Memcache layerwise on P only, without shared buffers")


def ml4_pool_draft(config: Any, *, is_draft: bool) -> bool:
    if not is_draft or not ml4_pool_requested(config):
        return False
    validate_ml4_pool(config)
    return True


def uses_ml4_pool_flashmla(impl: Any) -> bool:
    """Use the layer's saved decision even after leaving the draft loading scope."""
    return getattr(impl, "_ml4_pool_flashmla", False) is True and getattr(impl, "use_flashmla", False) is True
