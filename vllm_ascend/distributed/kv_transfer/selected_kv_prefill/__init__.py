# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TopK-selected prefill for SFA layers that reuse AscendStore HBM slots.

Submodules:
- ``spec.py``: startup op validation, whole-block workspace reservation, TopK owner and column layout discovery.
- ``plan.py``: host per-step batch eligibility, protected-block filtering, GVA->UVA export, and native SDMA trimming.
- ``store.py``: GVA lease tracking, column-omitting batch builder, cancellable recv thread, and worker fence handoff.
- ``runtime.py``: multi-stream step runtime, follower copy overlap, SFA/connector hooks, and fence state machine.

Flow: at startup, ``reserve()`` budgets whole pool blocks during memory profiling, and ``start()`` loads
``libselected_kv.so``, binds HyBM, and attaches reused SFA Main-KV layers after cache registration. Per step,
``pre_forward`` leases GVAs, exports UVAs, and trims omitted Main-KV SDMA columns; sparse attention hooks run on-chip
TopK union and direct UVA->HBM copies (overlapping shared-owner followers); ``finish_forward``/``get_finished`` fence
HBM and lease reuse.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import AscendConfig


def _store_config(transfer: Any) -> tuple[str | None, dict[str, Any] | None]:
    connector = getattr(transfer, "kv_connector", None)
    role = getattr(transfer, "kv_role", None)
    extra = getattr(transfer, "kv_connector_extra_config", None)
    if connector == "MultiConnector" and isinstance(extra, dict):
        children = extra.get("connectors")
        if not isinstance(children, (list, tuple)) or len(children) != 1 or not isinstance(children[0], dict):
            return None, None
        child = children[0]
        connector, role = child.get("kv_connector"), child.get("kv_role")
        extra = child.get("kv_connector_extra_config")
    if connector in ("AscendStoreConnector", "MooncakeConnectorStoreV1") and isinstance(extra, dict):
        return role, extra
    return None, None


def validate_selected_kv_deployment(
    vllm_config: VllmConfig, ascend_config: AscendConfig | None, *, selected_kv_config: Any = None
) -> None:
    """Check both the initial platform configuration and the final worker deployment."""
    import torch

    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    from .spec import MAX_BATCHED_TOKENS, MAX_HISTORY_TOKENS, MAX_REQUESTS

    model = getattr(vllm_config, "model_config", None)
    unsupported = {
        "kimi_k31": "Kimi K3.1 (kimi_k31)",
        "deepseek_v4": "DeepSeek V4 (deepseek_v4) compressed DSA",
        "deepseek_v41": "DeepSeek V4.1 (deepseek_v41) compressed DSA",
        "deepseek_v41_text": "DeepSeek V4.1 (deepseek_v41_text) compressed DSA",
    }
    for config in (getattr(model, "hf_config", None), getattr(model, "hf_text_config", None)):
        if (label := unsupported.get(getattr(config, "model_type", ""))) is not None:
            raise ValueError(f"selected_kv_config does not support {label}")
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    role, extra = _store_config(transfer)
    if not (
        extra is not None
        and str(extra.get("backend", "")).lower() == "memcache"
        and extra.get("use_layerwise") is True
        and extra.get("load_async", False) is False
    ):
        raise ValueError(
            "selected_kv_config requires synchronous GVA MemCache layerwise AscendStore "
            "(backend='memcache', use_layerwise=True, load_async=False)"
        )
    for key, optional in (("layerwise_num_shared_buffers", False), ("layerwise_prefetch_layers", True)):
        val = extra.get(key)
        if not (optional and val is None) and (type(val) is not int or val < 1):
            raise ValueError(f"selected_kv_config requires a positive integer {key}")
    if "store_tp_size" in extra:
        raise ValueError(
            "selected_kv_config requires native GVA layerwise transfer. Omit store_tp_size to disable shared pool."
        )
    # The planner reads the outer role, while the store uses the child's effective role.
    if role != "kv_producer" or getattr(transfer, "kv_role", None) != "kv_producer":
        raise ValueError(
            "selected_kv_config requires kv_role='kv_producer' for GVA MemCache shared buffers "
            "on the store and its MultiConnector parent, if present"
        )
    parallel = getattr(vllm_config, "parallel_config", None)
    if getattr(parallel, "worker_cls", "auto") not in ("auto", "vllm_ascend.worker.worker.NPUWorker"):
        raise ValueError("selected_kv_config requires --worker-cls=auto or vllm_ascend.worker.worker.NPUWorker")
    pp = getattr(parallel, "pipeline_parallel_size", None)
    axes = ("prefill_context_parallel_size", "decode_context_parallel_size")
    if (
        type(pp) is not int
        or pp < 1
        or any(getattr(parallel, axis, 0) != 1 for axis in axes)
        or getattr(parallel, "enable_dbo", False)
        or getattr(parallel, "enable_fault_tolerance", False)
    ):
        raise ValueError(
            "selected_kv_config requires PP>=1, PCP=1, DCP=1, enable_dbo=False, and enable_fault_tolerance=False"
        )
    attention = getattr(vllm_config, "attention_config", None)
    if not (
        getattr(model, "enforce_eager", False) is True
        and not getattr(model, "enable_sleep_mode", False)
        and getattr(vllm_config, "speculative_config", None) is None
        and getattr(attention, "hisparse_config", None) is None
        and not getattr(ascend_config, "enable_kv_nz", False)
        and getattr(getattr(ascend_config, "kvpp_config", None), "size", 1) == 1
        and not getattr(getattr(ascend_config, "sparse_kv_offload_config", None), "enabled", False)
        and not getattr(getattr(ascend_config, "xlite_graph_config", None), "enabled", False)
    ):
        raise ValueError(
            "selected_kv_config requires enforce_eager=True, enable_sleep_mode=False, "
            "and no speculative/KVPP/HiSparse/offload/NZ/Xlite options"
        )
    if (
        hasattr(torch, "npu")
        and torch.npu.is_available() is True
        and not get_current_hardware_profile().supports(HardwareCapability.SELECTED_KV_PREFILL_OPS)
    ):
        raise ValueError("selected_kv_config currently requires an Atlas A3 build")

    if extra.get("use_scheduler_lookup") is True and getattr(parallel, "distributed_executor_backend", None) == "mp":
        raise ValueError("selected_kv_config requires use_scheduler_lookup=false with the mp executor")
    sel = selected_kv_config if selected_kv_config is not None else getattr(ascend_config, "selected_kv_config", None)
    if (min_history := getattr(sel, "min_history_tokens", None)) is not None and min_history > MAX_HISTORY_TOKENS:
        raise ValueError(f"selected_kv_config min_history_tokens must be <= {MAX_HISTORY_TOKENS}")
    scheduler = getattr(vllm_config, "scheduler_config", None)
    tokens = getattr(scheduler, "max_num_batched_tokens", 0)
    seqs = getattr(scheduler, "max_num_seqs", 0)
    if not (
        type(tokens) is int
        and type(seqs) is int
        and 0 < tokens <= MAX_BATCHED_TOKENS
        and seqs > 0
        and min(seqs, tokens) <= MAX_REQUESTS
    ):
        raise ValueError(
            f"selected_kv_config requires 0 < max_num_batched_tokens <= {MAX_BATCHED_TOKENS}, "
            f"max_num_seqs > 0, and min(max_num_seqs, max_num_batched_tokens) <= {MAX_REQUESTS}"
        )
    cache = getattr(vllm_config, "cache_config", None)
    if getattr(cache, "num_gpu_blocks_override", None) is not None:
        raise ValueError("selected_kv_config does not support num_gpu_blocks_override")
    raw_dtype = getattr(cache, "cache_dtype", None)
    dtype = "auto" if raw_dtype in (None, "") else raw_dtype
    if dtype not in ("auto", "bfloat16", "bf16", "float16", "fp16", "int8"):
        raise ValueError(f"selected_kv_config does not support cache_dtype={raw_dtype!r}")


def reserve(worker: Any, scaled: int) -> int:
    from .spec import reserve_selected_kv_workspace

    return reserve_selected_kv_workspace(worker, scaled)


def start(runner: Any) -> None:
    from .runtime import start_selected_kv

    # Only the runner's final configuration includes the layerwise reuse plan.
    start_selected_kv(runner, runner.kv_cache_config)


def _default_shutdown_transfer() -> None:
    try:
        from vllm.distributed.kv_transfer import ensure_kv_transfer_shutdown
    except ImportError:
        return
    if callable(ensure_kv_transfer_shutdown):
        ensure_kv_transfer_shutdown()


def shutdown(worker: Any, shutdown_transfer: Callable[[], None] | None = None) -> None:
    """Retire readers before any other shutdown service can fail."""
    runner = getattr(worker, "model_runner", None)
    rt = getattr(runner, "_selected_kv_runtime", None)
    if rt is not None and rt.is_unsynced:
        raise RuntimeError("Cannot release unsynchronized selected KV reads")
    if shutdown_transfer is None:
        _default_shutdown_transfer()
    else:
        shutdown_transfer()
    if rt is not None:
        from .runtime import stop_selected_kv

        # A failed dummy run may have unset the global connector already.
        # Keep owners attached if the thread join or device sync fails.
        rt.pool_worker.shutdown()
        stop_selected_kv(runner)


class SelectedKVController:
    """Thin worker-scoped lifecycle facade for Selected Main-KV prefill."""

    def __init__(self, worker: Any) -> None:
        self._worker = worker

    def reserve(self, scaled: int) -> int:
        return reserve(self._worker, scaled)

    def start(self) -> None:
        start(self._worker.model_runner)

    def shutdown(self, shutdown_transfer: Callable[[], None] | None = None) -> None:
        shutdown(self._worker, shutdown_transfer)
