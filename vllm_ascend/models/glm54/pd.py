# SPDX-License-Identifier: Apache-2.0
"""GLM Loop policy for the native layerwise Mooncake and HiSparse paths."""


def mooncake_child(config):
    transfer = getattr(config, "kv_transfer_config", None)
    model = getattr(config, "model_config", None)
    if getattr(getattr(model, "hf_text_config", None), "model_type", None) != "glm_loop_text":
        return None
    if getattr(transfer, "kv_connector", None) != "MultiConnector":
        return None
    children = (transfer.kv_connector_extra_config or {}).get("connectors", ())
    indices = [i for i, child in enumerate(children) if child.get("kv_connector") == "MooncakeConnectorV2"]
    return indices[0] if len(indices) == 1 else None


def validate_pd(config):
    """Section 5.2 topology. Use the native context-only drafter on P."""
    transfer = config.kv_transfer_config
    sparse = getattr(getattr(config, "attention_config", None), "hisparse_config", None) is not None
    if transfer is None and not sparse:
        return
    index = mooncake_child(config)
    if index is None:
        raise ValueError("GLM-5.4 PD requires one MooncakeConnectorV2 in MultiConnector")
    children = transfer.kv_connector_extra_config["connectors"]
    producer = transfer.kv_role == "kv_producer"
    expected = (
        ["MooncakeConnectorV2", "AscendStoreConnector"] if producer else ["HiSparseConnector", "MooncakeConnectorV2"]
    )
    if (
        transfer.kv_role not in ("kv_producer", "kv_consumer")
        or sparse == producer
        or [child.get("kv_connector") for child in children] != expected
        or any(child.get("kv_role") != transfer.kv_role for child in children)
    ):
        raise ValueError("GLM-5.4 PD requires matching roles, Prefill Store and Decode HiSparse in documented order")
    extra = children[index].get("kv_connector_extra_config") or {}
    if extra.get("use_layerwise") is not True or extra.get("transfer_backend") != "memfabric":
        raise ValueError("GLM-5.4 PD requires layerwise Mooncake memfabric")
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or (not producer and parallel.prefill_context_parallel_size != 1)
    ):
        raise ValueError("GLM-5.4 PD requires PP1, DCP1 and Decode PCP1")
    if config.cache_config.cache_dtype not in ("int8", "fp8"):
        raise ValueError("GLM-5.4 PD requires a packed C8 or FP8 target")
    spec = config.speculative_config
    if spec is not None:
        if getattr(spec, "prefill_context_kv_only", None) is not producer:
            raise ValueError("GLM-5.4 requires prefill_context_kv_only=true on P and false on D")
        if getattr(spec, "kv_cache_dtype", "auto") not in ("auto", "bfloat16"):
            raise ValueError("GLM-5.4 PD requires BF16 draft KV independent of the packed target")
