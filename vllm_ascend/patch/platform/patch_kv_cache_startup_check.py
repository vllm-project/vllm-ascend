# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup self-check: can `max_model_len` actually be admitted by this KV cache?

The upstream startup guard compares the KV *bytes* a max-length sequence needs
with the bytes left after profiling. On hybrid caches that also carry a
length-independent block floor (DeepSeek-V4 groups capped at
``2 x --max-num-batched-tokens``, GLM5-Next, HiSparse, mamba / circular state
groups), a configuration can pass that byte guard while the per-request block
demand still exceeds the shared pool. The admission gate then refuses every
max-length request for the whole life of the engine, without any error: the
request stays in the waiting queue until the client disconnects.

This patch runs right after ``update_kv_cache_capacity`` and reports the
longest sequence a single request can be admitted with:

* log ``[KVCAP]`` with the configured and admissible lengths plus the block
  demand, because the existing ``Maximum concurrency ... 0.93x`` line is
  derived as ``int(concurrency * max_model_len)`` and overstates the capacity
  whenever a group carries a fixed reservation;
* correct ``cache_config.kv_cache_size_tokens`` (and the derived token count
  printed by ``update_kv_cache_capacity``) to that admissible length;
* optionally abort the startup via ``--additional-config
  '{"kv_capacity_check": {"mode": "error"}}'``.

``additional_config.kv_capacity_check.mode`` accepts ``off``, ``warn`` (the
default) or ``error``.
"""

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.logger import init_logger

# Emit through the vLLM namespace so the engine log line keeps the standard
# "WARNING <time> [file:line]" prefix instead of the bare message format.
logger = init_logger("vllm.v1.core.kv_cache_utils")

_DEFAULT_MODE = "warn"
_VALID_MODES = ("off", "warn", "error")


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _configured_check(vllm_config):
    """The ``kv_capacity_check`` value the user configured.

    Reads the user-supplied ``additional_config`` first, because
    ``AscendConfig`` is a process-wide singleton and its ``kv_capacity_check``
    default (``warn``) would otherwise mask what this engine passed. Both a
    mapping and an attribute accessor are accepted, and the typed singleton is
    the fallback when the raw value is absent.
    """
    additional_config = getattr(vllm_config, "additional_config", None)
    if isinstance(additional_config, dict):
        if "kv_capacity_check" in additional_config:
            return additional_config["kv_capacity_check"]
    else:
        configured = getattr(additional_config, "kv_capacity_check", None)
        if configured is not None:
            return configured
    try:
        from vllm_ascend.ascend_config import get_ascend_config

        return getattr(get_ascend_config(), "kv_capacity_check", None)
    except Exception:
        # AscendConfig is not initialised (unit tests, non-Ascend path).
        return None


def _mode(vllm_config) -> str:
    configured = _configured_check(vllm_config)
    if isinstance(configured, dict):
        mode = configured.get("mode", _DEFAULT_MODE)
    else:
        mode = getattr(configured, "mode", _DEFAULT_MODE)
    mode = str(mode).strip().lower()
    return mode if mode in _VALID_MODES else _DEFAULT_MODE


def _blocks_per_request(vllm_config, kv_cache_config, length: int) -> tuple[int, int]:
    """Device / host blocks one full-length request needs.

    Uses the same per-group ratio as
    :func:`~vllm.v1.core.kv_cache_utils.get_max_concurrency_for_kv_cache_config`,
    but for an arbitrary sequence length: the block demand is
    ``ceil(spec.max_memory_usage_bytes / spec.page_size_bytes)``, which already
    contains the length-independent reservation of recycling-aware specs.
    """
    model_config = vllm_config.model_config
    original = model_config.max_model_len
    device = host = 0
    model_config.max_model_len = length
    try:
        for group in kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            required = _cdiv(spec.max_memory_usage_bytes(vllm_config), spec.page_size_bytes)
            if group.host_resident:
                host += required
            else:
                device += required
    finally:
        model_config.max_model_len = original
    return device, host


def longest_admissible_len(vllm_config, kv_cache_config) -> int:
    """Largest sequence length whose per-request block demand fits the pools."""
    max_model_len = int(vllm_config.model_config.max_model_len)
    if max_model_len <= 0:
        return 0
    pool = int(kv_cache_config.num_blocks)
    host_pool = kv_cache_config.hisparse_host_num_blocks

    def fits(length: int) -> bool:
        device, host = _blocks_per_request(vllm_config, kv_cache_config, length)
        if device > pool:
            return False
        return not (host and host_pool is not None and host > host_pool)

    if not fits(1):
        return 0
    low, high = 1, max_model_len
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    return low


def _startup_check(vllm_config, kv_cache_config) -> None:
    mode = _mode(vllm_config)
    if mode == "off":
        return
    try:
        max_model_len = int(vllm_config.model_config.max_model_len)
        pool = int(kv_cache_config.num_blocks)
        need_max, _ = _blocks_per_request(vllm_config, kv_cache_config, max_model_len)
        reported = int(getattr(vllm_config.cache_config, "kv_cache_size_tokens", -1) or -1)
        if 0 < reported < max_model_len:
            # ``_patched_get_kv_cache_capacity`` already found and stored it.
            longest = reported
        else:
            longest = longest_admissible_len(vllm_config, kv_cache_config)
    except Exception:
        logger.exception("[KVCAP] startup capacity self-check failed; continuing")
        return

    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    if longest >= max_model_len:
        logger.info(
            "[KVCAP] max_model_len=%d is admissible (needs %d of %d blocks, max_num_batched_tokens=%d)",
            max_model_len,
            need_max,
            pool,
            max_num_batched_tokens,
        )
        return

    vllm_config.cache_config.kv_cache_size_tokens = longest
    message = (
        f"max_model_len={max_model_len} exceeds the longest sequence this KV "
        f"cache can admit ({longest} tokens): a full-length request needs "
        f"{need_max} blocks but the pool holds {pool}. Requests longer than "
        f"{longest} tokens would be rejected by the admission gate for the whole "
        f"life of this engine. Lower --max-model-len or --max-num-batched-tokens "
        f"(currently {max_num_batched_tokens}), or raise "
        f"--gpu-memory-utilization."
    )
    if mode == "error":
        raise ValueError("[KVCAP] " + message)
    logger.warning("[KVCAP] %s", message)
    if getattr(vllm_config.scheduler_config, "scheduler_reserve_full_isl", True) is False:
        logger.warning(
            "[KVCAP] scheduler_reserve_full_isl is disabled: an over-long request "
            "fails later (preemption / OOM) instead of at admission"
        )


def _patched_update_kv_cache_capacity(vllm_config, kv_cache_config) -> None:
    _original_update_kv_cache_capacity(vllm_config, kv_cache_config)
    _startup_check(vllm_config, kv_cache_config)


def _patched_get_kv_cache_capacity(vllm_config, kv_cache_config):
    num_tokens, max_concurrency = _original_get_kv_cache_capacity(vllm_config, kv_cache_config)
    if _mode(vllm_config) == "off":
        return num_tokens, max_concurrency
    try:
        longest = longest_admissible_len(vllm_config, kv_cache_config)
    except Exception:
        return num_tokens, max_concurrency
    if longest and longest < vllm_config.model_config.max_model_len:
        # Store it so ``_startup_check`` reuses the result instead of running
        # the same binary search a second time during this startup.
        vllm_config.cache_config.kv_cache_size_tokens = longest
        logger.info(
            "[KVCAP] KV capacity corrected: %d -> %d tokens (the derived value assumes no fixed reservation)",
            num_tokens,
            longest,
        )
        return longest, max_concurrency
    return num_tokens, max_concurrency


_original_update_kv_cache_capacity = kv_cache_utils.update_kv_cache_capacity
_original_get_kv_cache_capacity = kv_cache_utils.get_kv_cache_capacity


def apply_patch() -> None:
    """Wrap the capacity accounting once; idempotent."""
    if getattr(kv_cache_utils.update_kv_cache_capacity, "_ascend_kvcap", False):
        return
    _patched_update_kv_cache_capacity._ascend_kvcap = True  # type: ignore[attr-defined]
    kv_cache_utils.update_kv_cache_capacity = _patched_update_kv_cache_capacity
    kv_cache_utils.get_kv_cache_capacity = _patched_get_kv_cache_capacity

    # ``vllm.v1.engine.core`` binds the function by name at import time, so the
    # call site must be rebound as well. The module is already imported by other
    # platform patches; keep this defensive for import-order variations.
    try:
        import vllm.v1.engine.core as engine_core
    except ImportError:
        logger.info("[KVCAP] vllm.v1.engine.core not imported yet; capacity module patched only")
        return
    engine_core.update_kv_cache_capacity = _patched_update_kv_cache_capacity
    # Newer vLLM releases bind ``get_kv_cache_capacity`` in this module as well;
    # rebind it when present, and stay silent on releases that only import the
    # wrapper (0.30 imports ``update_kv_cache_capacity`` alone).
    if hasattr(engine_core, "get_kv_cache_capacity"):
        engine_core.get_kv_cache_capacity = _patched_get_kv_cache_capacity


apply_patch()
