# mypy: ignore-errors

import functools
import math

import vllm.model_executor.models.config
from vllm.logger import logger
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MambaModelConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, get_dtype_size


def _get_sparse_index_kpool(model_config) -> int | None:
    """Return the active sparse index-kpool ratio, if configured."""
    for config_name in ("hf_text_config", "hf_config"):
        config = getattr(model_config, config_name, None)
        if config is None or getattr(config, "index_topk", None) is None:
            continue
        if not hasattr(config, "index_kpool"):
            continue
        index_kpool = config.index_kpool
        if not isinstance(index_kpool, int) or index_kpool <= 1:
            raise ValueError("Sparse index-kpool models require index_kpool to be an integer greater than 1.")
        return index_kpool
    return None


def _using_sparse_sfa_c8(vllm_config, model_config) -> bool:
    """Mirror AscendConfig.enable_sparse_sfa_c8 gating at config time.

    This runs from ModelConfig.__post_init__, which precedes
    init_ascend_config(), so the derivation is repeated from vllm_config
    primitives instead of reading the not-yet-existing AscendConfig.
    """
    if vllm_config.cache_config.cache_dtype not in ("fp8", "int8"):
        return False
    from vllm_ascend.utils import model_uses_kpool_indexer, model_uses_sfa_sparse

    return model_uses_sfa_sparse(model_config) or model_uses_kpool_indexer(model_config)


def _using_kv_store(vllm_config) -> bool:
    """
    Check whether AscendStoreConnector is used.
    In the scenario where only PD separation is used, mamba_cache_mode is not automatically set to align.
    """
    if not vllm_config.kv_transfer_config:
        return False
    if vllm_config.kv_transfer_config.kv_connector == "AscendStoreConnector":
        return True
    if vllm_config.kv_transfer_config.kv_connector == "MultiConnector":
        kv_connector_extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        if not kv_connector_extra_config:
            return False
        if connectors := kv_connector_extra_config.get("connectors"):
            return any(connector.get("kv_connector") == "AscendStoreConnector" for connector in connectors)
    return False


def align_mamba_blocks_for_kv_store(vllm_config) -> None:
    """Give AscendStoreConnector hybrid Mamba layers aligned checkpoints.

    vLLM 0.34 derives the Mamba block size from ``enable_prefix_caching``:
    without it one Mamba block covers the whole ``max_model_len``, and
    ``resolve_kv_cache_block_sizes`` then falls back to the scheduler (LCM)
    hash granularity, which breaks AscendStore's per-group divisibility
    contract. External prefix reuse through the KV pool needs aligned
    checkpoints regardless of HBM prefix caching, so mirror the
    ``enable_prefix_caching`` derivation for the store case.

    Must run AFTER ``VllmConfig`` validation (which rejects a non-default
    ``mamba_block_size`` without prefix caching) and BEFORE the engine/worker
    collects KV cache specs. See ``vllm_ascend.worker.worker`` and
    ``patch_engine_core._run_engine_core_patch_func``.
    """
    cache_config = vllm_config.cache_config
    if cache_config.enable_prefix_caching or not _using_kv_store(vllm_config):
        return
    if cache_config.mamba_block_size in (None, vllm_config.model_config.max_model_len):
        cache_config.mamba_block_size = cache_config.block_size
        logger.info(
            "AscendStoreConnector active without HBM prefix caching: aligning "
            "mamba block size to %d tokens for external prefix reuse.",
            cache_config.mamba_block_size,
        )


def _patch_mamba_layer_config_for_kv_store() -> None:
    """Force Mamba layers into prefix-caching manager params for AscendStore.

    With HBM prefix caching disabled but AscendStoreConnector active, the
    Mamba group must still expose prefix-caching manager params, otherwise
    upstream ``resolve_kv_cache_block_sizes`` backs the hash granularity off
    to the scheduler LCM and the pool worker divisibility assertion fails.
    HBM reuse stays governed by the global flag (block-pool hash indexing),
    so external-only hit metrics remain clean.

    Upstream ``MambaBase.get_kv_cache_config`` builds the layer config through
    ``MambaManager.layer_config(spec, enable_prefix_caching=<global flag>,
    ...)``, so a second call with the flipped flag and the same ancillary
    params is enough; no other field is derived from the global setting.
    """
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    orig_get_kv_cache_config = MambaBase.get_kv_cache_config

    def get_kv_cache_config(self, vllm_config):
        layer_config = orig_get_kv_cache_config(self, vllm_config)
        if layer_config is None:
            return layer_config
        cache_config = vllm_config.cache_config
        params = layer_config.manager_config.params
        if (
            isinstance(params, MambaManager.Params)
            and not params.enable_prefix_caching
            and not cache_config.enable_prefix_caching
            and _using_kv_store(vllm_config)
        ):
            logger.debug(
                "AscendStoreConnector active: enabling Mamba prefix-caching "
                "manager params for %s despite HBM prefix caching disabled.",
                type(self).__name__,
            )
            # Reuse the upstream spec so the aligned mamba_block_size and the
            # padded page size stay identical to the non-store path.
            return MambaManager.layer_config(
                layer_config.spec,
                enable_prefix_caching=True,
                num_speculative_blocks=params.num_speculative_blocks,
                num_prefill_checkpoint_blocks=params.num_prefill_checkpoint_blocks,
                prefill_checkpoint_alignment=params.prefill_checkpoint_alignment,
            )
        return layer_config

    MambaBase.get_kv_cache_config = get_kv_cache_config


def _patch_vllm_config_replace_for_kv_store() -> None:
    """Keep VllmConfig reconstruction working with aligned Mamba blocks.

    ``align_mamba_blocks_for_kv_store`` injects the aligned
    ``mamba_block_size`` after ``VllmConfig`` validation, because
    ``validate_mamba_block_size`` rejects a set value without prefix
    caching. Any later reconstruction (``vllm.config.replace``) re-runs
    that validation and would reject the injected value, e.g. in the
    MTP speculator's and the Qwen4Exp MTP head's draft-config builders.

    Wrap the single ``replace`` funnel (``vllm.config.replace`` is a
    re-export of ``vllm.config.utils.replace``) so that, while the store
    is active and HBM prefix caching is off, the aligned value is hidden
    for the duration of the reconstruction and restored right after. The
    ``CacheConfig`` instance is shared by reference between the original
    and the derived configs, so one restore covers both.

    Speculative draft heads have no Mamba layers, and no other consumer
    reads ``mamba_block_size`` inside the constructor, so the derived
    configs are unaffected; everything reading the aligned value does so
    from the shared instance after the restore.
    """
    import vllm.config
    import vllm.config.utils
    from vllm.config import VllmConfig

    orig_replace = vllm.config.utils.replace

    @functools.wraps(orig_replace)
    def replace(dataclass_instance, /, **kwargs):
        if isinstance(dataclass_instance, VllmConfig) and _using_kv_store(dataclass_instance):
            cache_config = kwargs.get("cache_config", dataclass_instance.cache_config)
            if (
                cache_config is not None
                and cache_config.mamba_block_size is not None
                and not cache_config.enable_prefix_caching
            ):
                aligned_block_size = cache_config.mamba_block_size
                cache_config.mamba_block_size = None
                try:
                    return orig_replace(dataclass_instance, **kwargs)
                finally:
                    cache_config.mamba_block_size = aligned_block_size
        return orig_replace(dataclass_instance, **kwargs)

    if vllm.config.replace is orig_replace:
        vllm.config.replace = replace
    vllm.config.utils.replace = replace


# The manager params are needed before any worker builds KV cache specs.
_patch_mamba_layer_config_for_kv_store()
# Draft-config builders reconstruct VllmConfig later in the worker, after
# the aligned mamba_block_size is in place; both patch installs must run
# before those modules bind `from vllm.config import replace`.
_patch_vllm_config_replace_for_kv_store()


@classmethod
def verify_and_update_config(cls, vllm_config) -> None:
    """
    Update Hybrid Attention/Mamba cache configuration without forcing
    attention and Mamba cache page sizes to be equal.

    Args:
        vllm_config: vLLM configuration.
    """
    using_kv_store_with_hybrid = not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager and _using_kv_store(
        vllm_config
    )
    logger.debug("Using kv store: %s", using_kv_store_with_hybrid)
    explicit_mamba_block_size = vllm_config.cache_config.mamba_block_size
    MambaModelConfig.verify_and_update_config(vllm_config)

    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config
    index_kpool = _get_sparse_index_kpool(model_config)
    if index_kpool is not None:
        parallel_config = vllm_config.parallel_config
        if cache_config.cache_dtype == "auto":
            kv_cache_dtype = model_config.dtype
        else:
            kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        kernel_block_size = 128
        model_cls, _ = ModelRegistry.resolve_model_cls(
            model_config.architecture,
            model_config=model_config,
        )
        mamba_shapes = model_cls.get_mamba_state_shape_from_config(vllm_config)
        mamba_dtypes = model_cls.get_mamba_state_dtype_from_config(vllm_config)
        mamba_raw_page_size = sum(
            math.prod(shape) * get_dtype_size(dtype) for shape, dtype in zip(mamba_shapes, mamba_dtypes)
        )

        attn_num_kv_heads = model_config.get_num_kv_heads(parallel_config)
        if model_config.use_mla:
            kv_lora_rank = model_config.hf_text_config.kv_lora_rank
            qk_rope_head_dim = model_config.hf_text_config.qk_rope_head_dim
            attn_token_page_size = (
                (kv_lora_rank + qk_rope_head_dim) * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)
            )
        else:
            attn_head_size = model_config.get_head_size()
            attn_token_page_size = 2 * attn_head_size * attn_num_kv_heads * get_dtype_size(kv_cache_dtype)

        sfa_c8_packed = model_config.use_mla and _using_sparse_sfa_c8(vllm_config, model_config)
        if sfa_c8_packed:
            # A C8-packed SFA page holds one token in kv_lora_rank int8 bytes
            # plus fp32 scale metadata, roughly half the bf16 page. Size the
            # shared mamba page from the packed page, otherwise it stays at
            # bf16 geometry and the C8 capacity gain is lost to padding.
            from vllm_ascend.attention.utils import get_sfa_qsfa_packed_head_dim

            attn_token_page_size = get_sfa_qsfa_packed_head_dim(
                model_config.hf_text_config.kv_lora_rank,
                model_config.hf_text_config.qk_rope_head_dim,
            )

        # The compressed indexer storage block is consumed by a CANN kernel
        # whose block size must be a multiple of 16. Keep the scheduler block
        # C128-aligned while making block_size / index_kpool C16-aligned too.
        alignment_tokens = math.lcm(kernel_block_size, index_kpool * 16)
        min_block_size = cdiv(mamba_raw_page_size, attn_token_page_size)
        requested_block_size = cache_config.block_size or kernel_block_size
        attn_block_size = alignment_tokens * cdiv(max(requested_block_size, min_block_size), alignment_tokens)
        if sfa_c8_packed:
            # The packed C8 page must cover the mamba state page, otherwise
            # the page-strided KV view gains a per-block hole and the CANN
            # operator's AutoContiguous copies the whole KV pool once per
            # layer per decode step. The covering size is what the alignment
            # formula derives from min_block_size alone (544 -> 640 for
            # GLM-5.3-Flash); cap larger requests at it, since they only
            # coarsen scheduling granularity without adding coverage.
            c8_block_size = alignment_tokens * cdiv(min_block_size, alignment_tokens)
            attn_block_size = min(attn_block_size, c8_block_size)
        if cache_config.block_size != attn_block_size:
            cache_config.block_size = attn_block_size
            logger.info(
                "Setting attention block size to %d tokens to align MLA, "
                "recurrent-state, and compressed indexer cache pages.",
                attn_block_size,
            )

        attn_page_size = cache_config.block_size * attn_token_page_size
        target_mamba_page_size = max(attn_page_size, mamba_raw_page_size)
        if cache_config.mamba_page_size_padded != target_mamba_page_size:
            cache_config.mamba_page_size_padded = target_mamba_page_size
            padding_bytes = target_mamba_page_size - mamba_raw_page_size
            mamba_padding_pct = 100 * padding_bytes / target_mamba_page_size
            logger.info(
                "Padding mamba page size by %.2f%% to align the sparse indexer and recurrent-state cache pages.",
                mamba_padding_pct,
            )
    if cache_config.enable_prefix_caching and explicit_mamba_block_size is None:
        cache_config.mamba_block_size = cache_config.block_size


vllm.model_executor.models.config.HybridAttentionMambaModelConfig.verify_and_update_config = verify_and_update_config
