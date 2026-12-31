# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in policy for layerwise BF16 FlashMLA draft KV in Mooncake PD + MemCache."""

from typing import Any

import torch

LAYERWISE_FLASHMLA_OPTION = "enable_layerwise_flashmla_kv"
_ALLOWED_DRAFT_KV_DTYPES = (None, "auto", "bfloat16")


def layerwise_flashmla_requested(vllm_config: Any, ascend_config: Any = None) -> bool:
    """Return whether the strict boolean opt-in is enabled on this config."""
    if ascend_config is not None and hasattr(ascend_config, LAYERWISE_FLASHMLA_OPTION):
        value = getattr(ascend_config, LAYERWISE_FLASHMLA_OPTION)
        if type(value) is not bool:
            raise ValueError(f"additional_config.{LAYERWISE_FLASHMLA_OPTION} must be a boolean")
        return value
    extra = getattr(vllm_config, "additional_config", None)
    if not isinstance(extra, dict):
        return False
    value = extra.get(LAYERWISE_FLASHMLA_OPTION, False)
    if type(value) is not bool:
        raise ValueError(f"additional_config.{LAYERWISE_FLASHMLA_OPTION} must be a boolean")
    return value


def _is_supported_ml4_dspark_model(vllm_config: Any) -> bool:
    spec = getattr(vllm_config, "speculative_config", None)
    draft = getattr(spec, "draft_model_config", None)
    if getattr(spec, "method", None) != "dspark" or "MistralLarge4DSparkModel" not in (
        getattr(draft, "architectures", None) or ()
    ):
        return False
    model_config = getattr(vllm_config, "model_config", None)
    arch = getattr(model_config, "architecture", None)
    if arch in ("MistralLarge4ForCausalLM", "MistralLarge4ForConditionalGeneration", "MistralLarge4DSparkModel"):
        return True
    text_type = getattr(getattr(model_config, "hf_text_config", None), "model_type", None)
    return arch == "PixtralForConditionalGeneration" and text_type in ("mistral_large_4", "mistral_large4")


def validate_layerwise_flashmla_config(vllm_config: Any, ascend_config: Any = None) -> None:
    """Validate the full parent configuration before connectors are split."""
    if not _is_supported_ml4_dspark_model(vllm_config):
        raise ValueError(f"{LAYERWISE_FLASHMLA_OPTION} currently supports only Mistral Large 4 with a DSpARK draft")

    spec = getattr(vllm_config, "speculative_config", None)
    draft_kv_dtype = getattr(spec, "kv_cache_dtype", None)
    if draft_kv_dtype not in _ALLOWED_DRAFT_KV_DTYPES:
        raise ValueError(
            f"{LAYERWISE_FLASHMLA_OPTION} requires BF16 draft KV cache "
            f"(speculative_config.kv_cache_dtype in ('auto', 'bfloat16')), got {draft_kv_dtype!r}"
        )
    model_dtype = getattr(getattr(vllm_config, "model_config", None), "dtype", None)
    if model_dtype is not None and model_dtype not in (torch.bfloat16, "bfloat16"):
        raise ValueError(f"{LAYERWISE_FLASHMLA_OPTION} requires a BF16 model dtype, got {model_dtype!r}")

    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if (
        getattr(transfer, "kv_connector", None) != "MultiConnector"
        or getattr(transfer, "kv_connector_module_path", None) is not None
        or getattr(transfer, "kv_role", None) not in ("kv_producer", "kv_consumer")
    ):
        raise ValueError(f"{LAYERWISE_FLASHMLA_OPTION} requires a native producer/consumer MultiConnector")

    producer = transfer.kv_role == "kv_producer"
    parallel = getattr(vllm_config, "parallel_config", None)
    extra_additional = getattr(vllm_config, "additional_config", None) or {}
    kvpp_enabled = bool(
        (ascend_config is not None and getattr(getattr(ascend_config, "kvpp_config", None), "size", 1) > 1)
        or extra_additional.get("enable_kvpp", False)
        or (
            isinstance(extra_additional.get("kvpp_config"), dict) and extra_additional["kvpp_config"].get("size", 1) > 1
        )
    )
    sparse_offload_enabled = bool(
        (
            ascend_config is not None
            and getattr(getattr(ascend_config, "sparse_kv_offload_config", None), "enabled", False)
        )
        or (
            isinstance(extra_additional.get("sparse_kv_offload_config"), dict)
            and extra_additional["sparse_kv_offload_config"].get("enabled", False)
        )
    )
    if (
        parallel is None
        or parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.tensor_parallel_size != 4
        or parallel.prefill_context_parallel_size != (2 if producer else 1)
        or kvpp_enabled
        or sparse_offload_enabled
    ):
        raise ValueError(
            f"{LAYERWISE_FLASHMLA_OPTION} requires TP4, P PCP2, D PCP1, PP1, DCP1, "
            "with KVPP and sparse KV offload disabled"
        )

    extra = getattr(transfer, "kv_connector_extra_config", None)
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
        raise ValueError(
            f"{LAYERWISE_FLASHMLA_OPTION} requires native MooncakeConnectorV2 followed by AscendStoreConnector"
        )

    pd = children[0].get("kv_connector_extra_config", {})
    store = children[1].get("kv_connector_extra_config", {})
    if pd.get("use_layerwise") is not True:
        raise ValueError(f"{LAYERWISE_FLASHMLA_OPTION} requires MooncakeConnectorV2 Push (use_layerwise=true)")
    if pd.get("local_decode_benchmark", False) is not False:
        raise ValueError(f"{LAYERWISE_FLASHMLA_OPTION} cannot be combined with local_decode_benchmark=true")
    if pd.get("kv_transform") is not None:
        raise ValueError(f"{LAYERWISE_FLASHMLA_OPTION} cannot be combined with Mooncake kv_transform")
    if (
        store.get("backend") != "memcache"
        or store.get("use_layerwise", False) is not producer
        or store.get("enable_lookup", producer) is not producer
        or store.get("save_decode_cache", False) is not False
        or "store_tp_size" in store
        or "layerwise_num_shared_buffers" in store
    ):
        raise ValueError(
            f"{LAYERWISE_FLASHMLA_OPTION} requires MemCache layerwise and lookup on prefill only, "
            "without save_decode_cache, store_tp_size, or layerwise_num_shared_buffers"
        )


def is_layerwise_flashmla_draft(vllm_config: Any, *, is_draft: bool) -> bool:
    if not is_draft or not layerwise_flashmla_requested(vllm_config):
        return False
    validate_layerwise_flashmla_config(vllm_config)
    return True


def uses_layerwise_flashmla(impl: Any) -> bool:
    """Return the layer's saved decision even after leaving the draft loading scope."""
    return getattr(impl, "_layerwise_flashmla_kv", False) is True and getattr(impl, "use_flashmla", False) is True
