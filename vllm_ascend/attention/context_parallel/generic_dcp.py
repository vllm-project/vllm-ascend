# SPDX-License-Identifier: Apache-2.0
"""Shared DCP scenario gating, model dispatch, and KV cache interleave helpers."""

from typing import TYPE_CHECKING, Any, Protocol

from vllm.logger import logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheGroup


class ProducerDCPValidator(Protocol):
    def validate_topology(self, parallel: "ParallelConfig") -> None: ...

    def validate_kv_interleave(self, model_config: "ModelConfig", interleave: int) -> None: ...


def get_producer_dcp_validator(model_config: Any) -> ProducerDCPValidator | None:
    """Return the validator for models that only support DCP on pooled PCP producers."""
    if getattr(model_config, "architecture", None) == "DeepseekV41ForCausalLM":
        from vllm_ascend.models.deepseek_v41 import cache_config

        return cache_config

    from vllm_ascend.models.qwen4_exp import qsa_dcp

    if qsa_dcp.supports_dcp(model_config):
        return qsa_dcp
    return None


def prepare_producer_dcp_pool_identity(vllm_config: "VllmConfig") -> None:
    """Prepare pool identity after producer DCP validation and config setup."""
    if vllm_config.parallel_config.decode_context_parallel_size <= 1:
        return

    model = vllm_config.model_config
    adapter = get_producer_dcp_validator(model)
    if prepare_identity := getattr(adapter, "prepare_pool_model_identity", None):
        prepare_identity(vllm_config)
        return

    from vllm.config.utils import hash_config

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
        get_layerwise_ascend_store_config,
    )

    # A producer may also consume pooled KV. Freeze its identity before loading quantized weights.
    if (
        not hasattr(model, "_ascend_cp_pool_model_hash")
        and get_layerwise_ascend_store_config(vllm_config.kv_transfer_config) is not None
    ):
        model._ascend_cp_pool_model_hash = hash_config(model)


def is_pooled_pcp_producer(config: "VllmConfig") -> bool:
    """Check the shared deployment requirements for producer DCP and Engram."""
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
        get_layerwise_ascend_store_config,
    )

    transfer = getattr(config, "kv_transfer_config", None)
    return (
        transfer is not None
        and transfer.is_kv_producer
        and not transfer.is_kv_consumer
        and config.parallel_config.prefill_context_parallel_size > 1
        and transfer.has_connector("MooncakeConnectorV2")
        and get_layerwise_ascend_store_config(transfer) is not None
    )


def validate_producer_dcp_config(
    vllm_config: "VllmConfig",
    validator: ProducerDCPValidator,
) -> None:
    """Enforce the shared pooled-PCP-producer scenario before model-specific topology checks."""
    if not is_pooled_pcp_producer(vllm_config):
        arch = getattr(vllm_config.model_config, "architecture", None) or "this model"
        raise ValueError(
            f"DCP for {arch} is only supported on a pure KV producer with PCP > 1, "
            "MooncakeConnectorV2 P-to-D transfer, and layerwise KV pooling."
        )
    validator.validate_topology(vllm_config.parallel_config)
    validate_layout = getattr(validator, "validate_producer_dcp_cache_layout", None)
    if validate_layout is not None:
        validate_layout(vllm_config)


def _get_kv_transfer_kernel_block_size(vllm_config: "VllmConfig", block_size: int) -> int | None:
    """Use kernel blocks only when both the model and the transfer path support them."""
    transfer_config = vllm_config.kv_transfer_config
    hf_config = getattr(vllm_config.model_config, "hf_config", None)
    get_kernel_size = getattr(hf_config, "get_kv_transfer_kernel_block_size", None)
    if transfer_config is None or not callable(get_kernel_size):
        return None

    from vllm_ascend.utils import uses_ascend_store_memcache

    # Memcache pooling preserves Mooncake V2's kernel-block transfers.
    if transfer_config.kv_connector in ("MooncakeConnectorV2", "MooncakePullConnector") or (
        transfer_config.kv_connector == "MultiConnector"
        and transfer_config.has_connector("MooncakeConnectorV2")
        and uses_ascend_store_memcache(transfer_config)
    ):
        return get_kernel_size(vllm_config.cache_config.cache_dtype, block_size)
    return None


def _apply_legacy_dcp_kv_interleave(vllm_config: "VllmConfig") -> None:
    # TODO: When upstream removes --dcp-kv-cache-interleave-size, remove this
    # helper and the legacy field check in allows_dcp_kv_interleave_auto_resolution().
    parallel_config = vllm_config.parallel_config
    kv_transfer_config = vllm_config.kv_transfer_config
    if (
        parallel_config.decode_context_parallel_size <= 1
        or kv_transfer_config is None
        or not kv_transfer_config.is_kv_transfer_instance
    ):
        return

    # Match EngineCore's precedence for an explicitly set legacy value.
    legacy_interleave = parallel_config.dcp_kv_cache_interleave_size
    if legacy_interleave > 1 and legacy_interleave != parallel_config.cp_kv_cache_interleave_size:
        parallel_config.cp_kv_cache_interleave_size = legacy_interleave
        logger.warning_once(
            "cp_kv_cache_interleave_size is overridden by dcp_kv_cache"
            "_interleave_size. And dcp-kv-cache-interleave-size will be "
            "deprecated when PCP is fully supported."
        )


def validate_dcp_kv_interleave(vllm_config: "VllmConfig", block_size: int) -> None:
    _apply_legacy_dcp_kv_interleave(vllm_config)
    parallel_config = vllm_config.parallel_config
    kv_transfer_config = vllm_config.kv_transfer_config

    if parallel_config.decode_context_parallel_size <= 1:
        return

    # Consecutive KV tokens assigned to one DCP rank before switching ranks.
    cp_kv_cache_interleave_size = parallel_config.cp_kv_cache_interleave_size
    validator = get_producer_dcp_validator(vllm_config.model_config)
    if validator is not None:
        validator.validate_kv_interleave(vllm_config.model_config, cp_kv_cache_interleave_size)
    interleave_hint = (
        "Set --cp-kv-cache-interleave-size to the final KV cache block size "
        "or omit it to use that size automatically. "
        "Remove the legacy --dcp-kv-cache-interleave-size if set."
    )

    kernel_block_size = _get_kv_transfer_kernel_block_size(vllm_config, block_size)
    if kernel_block_size is not None:
        if (
            cp_kv_cache_interleave_size <= 0
            or block_size % cp_kv_cache_interleave_size
            or cp_kv_cache_interleave_size % kernel_block_size
        ):
            raise ValueError(
                "Mooncake DCP requires the interleave size to divide the KV cache block size "
                "and be a positive multiple of the kernel block size. "
                f"Got interleave={cp_kv_cache_interleave_size}, block_size={block_size}, "
                f"kernel_block_size={kernel_block_size}. {interleave_hint}"
            )
        return

    if block_size == cp_kv_cache_interleave_size:
        return
    if kv_transfer_config is not None:
        raise ValueError(
            "DCP with P/D disaggregation or KV pooling requires the interleave size "
            "to match the KV cache block size. "
            f"Got interleave={cp_kv_cache_interleave_size}, block_size={block_size}. {interleave_hint}"
        )

    from vllm_ascend.utils import model_uses_sfa_sparse

    if model_uses_sfa_sparse(vllm_config.model_config, include_kpool=True):
        logger.warning_once(
            "The current SFA decode-context-parallel implementation requires "
            f"cp_kv_cache_interleave_size({cp_kv_cache_interleave_size})"
            f" == block_size({block_size}). "
            f"Override cp_kv_cache_interleave_size to {block_size}."
        )
        parallel_config.cp_kv_cache_interleave_size = block_size


def allows_dcp_kv_interleave_auto_resolution(vllm_config: "VllmConfig") -> bool:
    """Return whether this configuration allows automatic DCP interleave resolution.

    This stays true after the interleave is resolved so workers can sync the
    final value to draft configs. The legacy setting must be at its default.
    """
    transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if transfer_config is None or not transfer_config.is_kv_transfer_instance:
        return False

    parallel_config = vllm_config.parallel_config
    return (
        parallel_config.decode_context_parallel_size > 1
        and parallel_config._allow_auto_resolve_cp_interleave_size
        and parallel_config.dcp_kv_cache_interleave_size == 1
    )


def adjust_dcp_kv_cache_interleave_size(
    vllm_config: "VllmConfig",
    kv_cache_groups: list["KVCacheGroup"],
) -> None:
    """Fill the default DCP KV cache interleave from the global cache groups."""
    if (
        not kv_cache_groups
        or not allows_dcp_kv_interleave_auto_resolution(vllm_config)
        or vllm_config.parallel_config.cp_kv_cache_interleave_size != 1
    ):
        return

    # Prefer groups that participate in prefix caching.
    block_sizes = [group.block_size for group in kv_cache_groups if group.prefix_cacheable]
    block_size = min(block_sizes or [group.block_size for group in kv_cache_groups])
    validator = get_producer_dcp_validator(vllm_config.model_config)
    if validator is not None:
        validator.validate_kv_interleave(vllm_config.model_config, block_size)
    if block_size != 1:
        logger.info_once(
            "KV transfer with DCP adjusts cp_kv_cache_interleave_size from 1 to block_size %d.",
            block_size,
        )
    vllm_config.parallel_config.cp_kv_cache_interleave_size = block_size


def _validate_initial_dcp_kv_interleave(vllm_config: "VllmConfig") -> None:
    # KV cache grouping fills the omitted interleave from the final block size.
    skip_initial_validation = (
        vllm_config.parallel_config.cp_kv_cache_interleave_size == 1
        and allows_dcp_kv_interleave_auto_resolution(vllm_config)
    )
    if not skip_initial_validation:
        validate_dcp_kv_interleave(vllm_config, vllm_config.cache_config.block_size)
