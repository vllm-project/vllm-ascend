#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args
from urllib.parse import urlparse

from pydantic import ConfigDict, Field, TypeAdapter, field_validator, model_validator
from pydantic_core import ArgsKwargs
from vllm.logger import logger
from vllm.utils.math_utils import cdiv

from vllm_ascend.config_utils import config
from vllm_ascend.device.device_config import get_ascend_device_type, is_950
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.expert_transfer.expert_offload_config import validate_expert_offload_config

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_KVPP_SUPPORTED_CONNECTORS = ("MooncakeConnectorV2", "MooncakePushConnector", "AscendStoreConnector")
_MEGA_MOE_SUPPORTED = None
_DEFAULT_ASCEND_LOG_PATH = os.path.join(os.path.expanduser("~"), "ascend", "log", "vllm_ascend")


@config
class LogFileConfig:
    enable: bool = True
    path: str = ""
    level: str = ""
    max_bytes: int = 0
    backup_count: int = 0

    @model_validator(mode="after")
    def _validate(self):
        if self.max_bytes < 0:
            raise ValueError("ascend_log_config.file.max_bytes must be non-negative")
        if self.backup_count < 0:
            raise ValueError("ascend_log_config.file.backup_count must be non-negative")
        if self.level:
            from vllm.config.logging import LogLevel

            levels = get_args(LogLevel)
            self.level = self.level.upper()
            if self.level not in levels:
                raise ValueError(f"ascend_log_config.file.level must be one of {levels}")

        if not self.enable:
            return self
        if not self.path:
            self.path = _DEFAULT_ASCEND_LOG_PATH
        if not self.level:
            from vllm import envs

            self.level = envs.VLLM_LOGGING_LEVEL
        if self.max_bytes == 0:
            from vllm_ascend.logger import _LOG_MAX_BYTES

            self.max_bytes = _LOG_MAX_BYTES
        if self.backup_count == 0:
            from vllm_ascend.logger import _LOG_MAX_COUNT

            self.backup_count = _LOG_MAX_COUNT
        return self


@config
class AscendLogConfig:
    config_enabled: bool = False
    file: LogFileConfig = dataclasses.field(default_factory=LogFileConfig)

    @classmethod
    def from_config(cls, vllm_config: VllmConfig) -> tuple[AscendLogConfig, str]:
        additional_config = vllm_config.additional_config or {}
        ascend_log_path = additional_config.get("ascend_log_path", _DEFAULT_ASCEND_LOG_PATH)
        if not isinstance(ascend_log_path, str):
            raise ValueError("ascend_log_path must be a string.")
        ascend_log_path = ascend_log_path or _DEFAULT_ASCEND_LOG_PATH
        ascend_log_cfg = additional_config.get("ascend_log_config", {})
        log_config = cls(**ascend_log_cfg)
        return log_config, ascend_log_path


@config(config=ConfigDict(frozen=True, extra="forbid"))
class EngramOffloadConfig:
    """A shared MemFabric pool spanning independent prefill/decode engines.

    MemFabric discovers ranks and contributors and synchronizes table readiness
    through the native ConfigStore at ``store_url``.
    """

    store_url: str
    world_size: int
    contribute: bool
    timeout_seconds: int = 1800

    @model_validator(mode="after")
    def validate_layout(self):
        endpoint = urlparse(self.store_url)
        if endpoint.scheme != "tcp" or not endpoint.hostname or not endpoint.port:
            raise ValueError("shared_engram.store_url must be tcp://host:port, with port in [1, 65535]")
        if self.world_size <= 0 or self.timeout_seconds <= 0:
            raise ValueError("shared_engram world size and timeout must be positive")
        return self


def _ensure_statetier_vllm_main() -> None:
    from vllm_ascend.utils import vllm_version_is

    if vllm_version_is("0.35.0"):
        raise NotImplementedError("StateTier requires vLLM main (> 0.35.0).")


@config(config=ConfigDict(frozen=True, extra="forbid"))
class StateTierConfig:
    """Configuration for StateTier ("Run Exact, Rest Compressed") recurrent state caching."""

    enabled: bool = False

    @model_validator(mode="after")
    def _validate_vllm_version(self) -> StateTierConfig:
        if self.enabled:
            _ensure_statetier_vllm_main()
        return self


def _resolve_vllm_cfg(vllm_config: Any) -> Any:
    if vllm_config is not None:
        return vllm_config
    from vllm.config import get_current_vllm_config_or_none

    return get_current_vllm_config_or_none() or _INIT_VLLM_CONFIG


def is_statetier_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """Return whether StateTier is enabled (safe before and after ``init_ascend_config()``)."""
    if vllm_config is None and _ASCEND_CONFIG is not None and _is_ascend_config_initialized(_ASCEND_CONFIG):
        raw: Any = getattr(_ASCEND_CONFIG, "statetier_config", None)
    else:
        additional = getattr(_resolve_vllm_cfg(vllm_config), "additional_config", None)
        raw = additional.get("statetier_config") if isinstance(additional, dict) else None
    if raw is None or isinstance(raw, StateTierConfig):
        enabled = bool(raw and raw.enabled)
    elif isinstance(raw, dict):
        enabled = StateTierConfig(**raw).enabled
    else:
        raise ValueError(f"additional_config.statetier_config must be a mapping, got {type(raw).__name__}.")
    if enabled:
        _ensure_statetier_vllm_main()
    return enabled


def set_statetier_active(cache_config: Any, active: bool) -> None:
    """Record the authoritative layout-validated StateTier activation on ``cache_config``."""
    if cache_config is not None:
        cache_config._statetier_active = bool(active)


def is_statetier_active(vllm_config: VllmConfig | None = None) -> bool:
    """Return True only once StateTier is layout- and capacity-verified as active on ``cache_config``."""
    vllm_config = _resolve_vllm_cfg(vllm_config)
    cache_cfg = getattr(vllm_config, "cache_config", None) if vllm_config is not None else None
    return bool(
        vllm_config is not None
        and is_statetier_enabled(vllm_config)
        and getattr(cache_cfg, "enable_prefix_caching", False)
        and getattr(cache_cfg, "_statetier_active", None) is True
    )


def has_statetier_unsupported_spec_blocks(vllm_config: Any, kv_cache_config: Any = None) -> bool:
    """Return True when speculative state slots (``num_speculative_blocks > 0``) are requested."""
    if kv_cache_config is not None:
        from vllm.v1.kv_cache_interface import MambaSpec

        from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts

        for group in getattr(kv_cache_config, "kv_cache_groups", ()) or ():
            params = getattr(getattr(group, "manager_config", None), "params", None)
            if int(getattr(params, "num_speculative_blocks", 0) or 0) > 0 or any(
                isinstance(s, MambaSpec) and int(getattr(s, "num_speculative_blocks", 0) or 0) > 0
                for s in get_group_layer_layouts(group).values()
            ):
                return True
    if vllm_config is not None:
        num_spec = getattr(vllm_config, "num_spec_tokens_for_verification", None)
        if isinstance(num_spec, int) and not isinstance(num_spec, bool):
            return num_spec > 0
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        return spec_cfg is not None and int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0) > 0
    return False


_STATETIER_SUPPORTED_SCHEDULERS = frozenset(
    {
        ("vllm.v1.core.sched.scheduler", "Scheduler"),
        ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler"),
        ("vllm_ascend.patch.platform.patch_balance_schedule", "BalanceScheduler"),
        ("vllm_ascend.core.batch_job_aware_scheduler", "BatchJobAwareScheduler"),
        ("vllm_ascend.core.batch_job_aware_scheduler", "BatchJobAwareAsyncScheduler"),
        ("vllm_ascend.core.decoder_append_prefill_scheduler", "DecoderAppendPrefillScheduler"),
        ("vllm_ascend.core.decoder_append_prefill_scheduler", "AsyncDecoderAppendPrefillScheduler"),
    }
)


def _is_statetier_hook(fn: Any) -> bool:
    return fn is not None and fn is getattr(fn, "_statetier_hook_fn", None)


def is_statetier_supported_scheduler_cls(sched_cls: Any) -> bool:
    """Return True only for allowlisted built-in schedulers whose lifecycle hooks execute StateTier."""
    if not isinstance(sched_cls, type):
        return False
    key = (getattr(sched_cls, "__module__", ""), getattr(sched_cls, "__qualname__", ""))
    if key not in _STATETIER_SUPPORTED_SCHEDULERS:
        return False
    from vllm.utils.import_utils import resolve_obj_by_qualname

    try:
        if resolve_obj_by_qualname(f"{key[0]}.{key[1]}") is not sched_cls:
            return False
    except Exception:
        return False
    delegates = {"schedule": "BatchJobAwareScheduler", "update_from_output": "DecoderCacheAdmissionMixin"}
    for attr in ("schedule", "update_from_output", "reset_prefix_cache"):
        owners = [cls for cls in sched_cls.__mro__ if attr in cls.__dict__]
        if not owners:
            return False
        owner = owners[0]
        if _is_statetier_hook(owner.__dict__[attr]):
            continue
        if not (
            owner.__module__.startswith("vllm_ascend.core.")
            and owner.__name__ == delegates.get(attr)
            and len(owners) > 1
            and _is_statetier_hook(owners[1].__dict__[attr])
        ):
            return False
    return True


def has_statetier_unsupported_scheduler(vllm_config: Any) -> bool:
    """Return True when a specialized or custom scheduler does not execute StateTier hooks."""
    if vllm_config is None:
        return False
    if getattr(getattr(vllm_config, "cache_config", None), "_statetier_scheduler_unsupported", False):
        return True
    if (sched_cfg := getattr(vllm_config, "scheduler_config", None)) is not None:
        if type(sched_cfg).__name__ == "RecomputeSchedulerConfig":
            return True
        sched_cls = getattr(sched_cfg, "scheduler_cls", None)
        if sched_cls is None:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler
            from vllm.v1.core.sched.scheduler import Scheduler

            sched_cls = AsyncScheduler if getattr(sched_cfg, "async_scheduling", False) else Scheduler
        elif isinstance(sched_cls, str) and sched_cls.startswith(("vllm.", "vllm_ascend.")):
            from vllm.utils.import_utils import resolve_obj_by_qualname

            try:
                sched_cls = resolve_obj_by_qualname(sched_cls)
            except Exception:
                sched_cls = None
        if not is_statetier_supported_scheduler_cls(sched_cls):
            return True
    add = getattr(vllm_config, "additional_config", None)
    return isinstance(add, dict) and any(
        isinstance(d, dict)
        and (
            d.get("recompute_scheduler_enable")
            or (isinstance(lb := d.get("dyntra_lb_config"), dict) and lb.get("enabled"))
        )
        for d in (add.get("scheduler_config"), add)
    )


def has_statetier_unsupported_parallel(vllm_config: Any) -> bool:
    """Return True when parallel topology (DCP/PCP/PP > 1) is outside StateTier's single-stage scope."""
    pc = getattr(vllm_config, "parallel_config", None)
    return pc is not None and any(
        getattr(pc, f, 1) != 1
        for f in ("decode_context_parallel_size", "prefill_context_parallel_size", "pipeline_parallel_size")
    )


def resolve_statetier_slab_capacity(
    vllm_config: Any,
    kv_cache_config: Any,
    cache_config: Any = None,
    *,
    enable_caching: bool | None = None,
    dcp_world_size: int = 1,
) -> int | None:
    """Resolve authoritative StateTier slab capacity (or None) and record activation on ``cache_config``."""
    vllm_config = _resolve_vllm_cfg(vllm_config)
    cfg_cache = getattr(vllm_config, "cache_config", None)
    target_cache = cache_config if cache_config is not None else cfg_cache
    if not is_statetier_enabled(vllm_config) or (target_cache is None and enable_caching is None):
        return None
    has_hisparse = getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None or (
        getattr(kv_cache_config, "hisparse_host_num_blocks", None) is not None
    )
    has_kv_transfer = getattr(vllm_config, "kv_transfer_config", None) is not None or (
        getattr(kv_cache_config, "kv_transfer_config", None) is not None
    )
    if has_hisparse or has_kv_transfer:
        reason = "HiSparse attention (hisparse_config)" if has_hisparse else "kv_transfer_config"
        logger.warning_once("StateTier is incompatible with %s; falling back to native Mamba prefix caching.", reason)
    prefix_on = (bool(enable_caching) if enable_caching is not None else True) and (
        target_cache is None or bool(getattr(target_cache, "enable_prefix_caching", False))
    )
    slab_cap: int | None = None
    if (
        prefix_on
        and dcp_world_size == 1
        and not getattr(target_cache, "use_replayssm", False)
        and not (has_hisparse or has_kv_transfer)
        and not has_statetier_unsupported_parallel(vllm_config)
        and not has_statetier_unsupported_spec_blocks(vllm_config, kv_cache_config)
        and not has_statetier_unsupported_scheduler(vllm_config)
    ):
        from vllm_ascend.ops.triton.mamba.statetier import compute_statetier_slab_capacity

        if (cap := compute_statetier_slab_capacity(kv_cache_config)) is not None and cap >= 1:
            slab_cap = cap
    set_statetier_active(target_cache, slab_cap is not None)
    if cfg_cache is not None and cfg_cache is not target_cache:
        set_statetier_active(cfg_cache, slab_cap is not None)
    return slab_cap


def resolve_statetier_active(vllm_config: Any, kv_cache_config: Any, cache_config: Any = None) -> bool:
    """Resolve and record authoritative StateTier activation from the final ``KVCacheConfig``."""
    return resolve_statetier_slab_capacity(vllm_config, kv_cache_config, cache_config=cache_config) is not None


def _get_requested_moe_backend(vllm_config: VllmConfig | None = None) -> str | None:
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none() or _INIT_VLLM_CONFIG
    kernel_config = getattr(vllm_config, "kernel_config", None)
    return getattr(kernel_config, "moe_backend", None)


def is_optimized_deepgemm_mega_moe_requested(vllm_config: VllmConfig | None = None) -> bool:
    moe_backend = _get_requested_moe_backend(vllm_config)
    if moe_backend != "deep_gemm_mega_moe_opt":
        return False
    from vllm.platforms import current_platform

    get_moe_backends = getattr(current_platform, "get_moe_backends", None)
    return callable(get_moe_backends) and moe_backend in get_moe_backends()


def is_deepgemm_mega_moe_requested(vllm_config: VllmConfig | None = None) -> bool:
    return _get_requested_moe_backend(vllm_config) == "deep_gemm_mega_moe" or is_optimized_deepgemm_mega_moe_requested(
        vllm_config
    )


def is_mega_moe_supported() -> bool:
    """Whether the megamoe op is available at runtime.

    Always read _MEGA_MOE_SUPPORTED through this accessor instead of
    ``from ascend_config import _MEGA_MOE_SUPPORTED``: the global is rebound
    when the worker config is published, and a direct import binds a stale
    snapshot for the bool.
    """
    global _MEGA_MOE_SUPPORTED
    if _MEGA_MOE_SUPPORTED is None:
        _MEGA_MOE_SUPPORTED = importlib.util.find_spec("cann_ops_transformer") is not None
    return _MEGA_MOE_SUPPORTED


def validate_additional_config_bool(value: Any, path: str) -> bool:
    """Apply the same pydantic bool rules to values read before config init."""
    try:
        return TypeAdapter(bool).validate_python(value)
    except ValueError as exc:
        raise ValueError(f"{path} must be a boolean, got {value!r}.") from exc


@config(config=ConfigDict(frozen=True))
class KVPPConfig:
    """Configuration for KV layer parallelism on Ascend."""

    size: int = 1

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> KVPPConfig:
        additional_config = vllm_config.additional_config or {}
        enabled = validate_additional_config_bool(
            additional_config.get("enable_kvpp", False), "additional_config.enable_kvpp"
        )
        if not enabled:
            return cls()
        parallel_config = vllm_config.parallel_config
        # With DCP disabled, MLA caches are replicated after PCP's KV gather.
        # Share layer ownership over that replica domain, not across DP or PP.
        return cls(size=parallel_config.tensor_parallel_size * parallel_config.prefill_context_parallel_size)

    def validate(self, vllm_config: VllmConfig) -> None:
        parallel_config = vllm_config.parallel_config
        if parallel_config.decode_context_parallel_size != 1:
            raise ValueError("KVPP and DCP cannot be enabled at the same time.")
        kv_transfer_config = vllm_config.kv_transfer_config
        if kv_transfer_config is not None:
            if kv_transfer_config.kv_connector == "MultiConnector":
                connectors = kv_transfer_config.kv_connector_extra_config.get("connectors", [])
                if not connectors:
                    raise ValueError("KVPP MultiConnector requires a non-empty connectors list.")
            else:
                connectors = [{"kv_connector": kv_transfer_config.kv_connector, "kv_role": kv_transfer_config.kv_role}]
            for connector in connectors:
                name = connector.get("kv_connector")
                if name not in _KVPP_SUPPORTED_CONNECTORS:
                    raise ValueError(f"KVPP does not support kv connector {name!r}.")
                if (
                    name in ("MooncakeConnectorV2", "MooncakePushConnector")
                    and connector.get("kv_role") == "kv_consumer"
                ):
                    raise ValueError("KVPP must be disabled on the decode-only node.")

        model_config = vllm_config.model_config
        if not model_config.enforce_eager:
            from vllm.config import CUDAGraphMode

            if vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.PIECEWISE:
                raise ValueError("KVPP supports eager execution or PIECEWISE only.")
        if not model_config.use_mla or model_config.is_hybrid:
            raise ValueError("KVPP currently supports only non-hybrid MLA models.")


@config
class AscendCompilationConfig:
    """Configuration for controlling the behavior of Ascend graph optimization.

    Migrated to ``@config`` (pydantic dataclass). Hardware-profile runtime
    downgrades (disable npugraph_ex / static_kernel / super_kernel) and the
    super_kernel→static_kernel dependency checks are applied in
    an ``after`` model_validator.
    """

    enable_npugraph_ex: bool = True
    enable_static_kernel: bool = False
    enable_super_kernel: bool = False
    fuse_norm_quant: bool = True
    fuse_qknorm_rope: bool = True
    fuse_muls_add: bool = True

    @model_validator(mode="before")
    @classmethod
    def _default_super_kernel_to_static_kernel(cls, data: Any) -> Any:
        if isinstance(data, ArgsKwargs):
            if data.kwargs is None:
                return data
            kw = dict(data.kwargs)
            if "enable_super_kernel" not in kw and "enable_static_kernel" in kw:
                kw["enable_super_kernel"] = kw["enable_static_kernel"]
            return ArgsKwargs(data.args, kw)
        if isinstance(data, dict):
            if "enable_super_kernel" not in data and "enable_static_kernel" in data:
                data = dict(data)
                data["enable_super_kernel"] = data["enable_static_kernel"]
        return data

    @model_validator(mode="after")
    def _apply_unsupported_hardware_downgrade_and_static_kernel_check(self):
        from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

        # TODO: Validate static kernel compilation during graph warmup on profiles without npugraph_ex support.
        if not get_current_hardware_profile().supports(HardwareCapability.NPUGRAPH_EX):
            if self.enable_npugraph_ex:
                logger.warning("Disabling npugraph_ex for the current hardware profile.")
            if self.enable_static_kernel:
                logger.warning("Disabling static kernel compilation for the current hardware profile.")
            if self.enable_super_kernel:
                logger.warning("Disabling SuperKernel for the current hardware profile.")
            self.enable_npugraph_ex = False
            self.enable_static_kernel = False
            self.enable_super_kernel = False
        if self.enable_super_kernel:
            assert self.enable_static_kernel, "Super kernel generation requires static kernel to be enabled."
        return self


@config
class AscendFusionConfig:
    """Configuration for controlling whether to use a fused operator gmmswigluquant.

    Migrated to ``@config`` (pydantic dataclass): bool field gets lax coercion
    (``"false"``→False) and unknown keys are forbidden (``extra="forbid"``),
    fixing the ``bool("false")`` pitfall and surfacing typos.
    """

    fusion_ops_gmmswigluquant: bool = True


@config(config=ConfigDict(frozen=True))
class StairConfig:
    """Advanced tuning for the MRv2 STAIR policy.

    Covariance-aware risk and hysteresis are mandatory policy behavior. Balance
    is the reciprocal of the mean max-to-average rank-load ratio.

    Attributes:
        load_window_bins: Maximum chronological bins used to compress the
            upstream EPLB load window. Bin means and weights represent all
            samples in that window.
        load_risk_quantile: One-sided standard-normal quantile converted to a
            z-score for mean-plus-deviation expert and rank risk.
        relative_balance_threshold: Rebalance when current balance divided by
            the last committed balance is at or below this value.
        absolute_balance_threshold: Rebalance when current balance is at or
            below this value.
        rank_transfer_limit: Maximum outgoing and incoming expert transfers
            for each rank in one layer plan. Minus one removes this limit.
        cross_node_transfer_limit: Maximum outgoing and incoming cross-node
            expert transfers for each node in one layer plan. Minus one removes
            this limit; zero disables cross-node transfers.
        replica_search_num_stages: Number of risk-ordered expert groups handled
            by the FlashTree-style replica search.
        replica_search_radius: Maximum distance from the greedy extra-replica
            budget explored at each search stage.
        replica_search_beam_size: Maximum unique replica-count candidates kept
            after each search stage.
        placement_search_backtrack_limit: Maximum feasible-branch reversals
            while constrained LPT places one candidate. Zero disables them.
    """

    load_window_bins: int = 64
    load_risk_quantile: float = 0.75
    relative_balance_threshold: float = 0.95
    absolute_balance_threshold: float = 0.90
    rank_transfer_limit: int = -1
    cross_node_transfer_limit: int = -1
    replica_search_num_stages: int = 4
    replica_search_radius: int = 8
    replica_search_beam_size: int = 64
    placement_search_backtrack_limit: int = 32

    @property
    def z_score(self) -> float:
        return NormalDist().inv_cdf(self.load_risk_quantile)

    @field_validator("*", mode="before")
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("STAIR numeric fields must not be booleans")
        return value

    @model_validator(mode="after")
    def _validate(self):
        if not 2 <= self.load_window_bins <= 256:
            raise ValueError("stair_config.load_window_bins must be between 2 and 256")
        if not math.isfinite(self.load_risk_quantile) or not 0.5 < self.load_risk_quantile < 1:
            raise ValueError("stair_config.load_risk_quantile must be between 0.5 and one")
        for name in ("relative_balance_threshold", "absolute_balance_threshold"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"stair_config.{name} must be between zero and one")
        if self.rank_transfer_limit != -1 and self.rank_transfer_limit < 1:
            raise ValueError("stair_config.rank_transfer_limit must be -1 or positive")
        if self.cross_node_transfer_limit < -1:
            raise ValueError("stair_config.cross_node_transfer_limit must be at least -1")
        if not 1 <= self.replica_search_num_stages <= 8:
            raise ValueError("stair_config.replica_search_num_stages must be between 1 and 8")
        if not 0 <= self.replica_search_radius <= 32:
            raise ValueError("stair_config.replica_search_radius must be between 0 and 32")
        if not 1 <= self.replica_search_beam_size <= 128:
            raise ValueError("stair_config.replica_search_beam_size must be between 1 and 128")
        if not 0 <= self.placement_search_backtrack_limit <= 64:
            raise ValueError("stair_config.placement_search_backtrack_limit must be between 0 and 64")
        return self


@config
class AscendWarmupConfig:
    """Configuration for startup warmup that overlaps weight loading.

    The early warmup threads are joined at the end of ``load_model``, before
    memory profiling, so they never touch the KV cache budget.
    """

    # Deprecated no-op: Triton kernels now register into the upstream
    # JitWarmupRegistry and compile in ``kernel_warmup`` (see
    # vllm_ascend/model_executor/warmup/kernel_warmup.py). Kept so existing
    # additional_config JSON keeps parsing.
    enable_early_kernel_warmup: bool = False
    enable_early_nz_warmup: bool = False


def validate_expert_placement_path(path: Any, field_name: str = "eplb_config.expert_placement_path") -> str:
    if not isinstance(path, str):
        raise ValueError(f"{field_name} must point to a .json file.")
    normalized = path.strip()
    basename = os.path.basename(normalized)
    if not normalized or not basename.endswith(".json") or basename == ".json" or os.path.isdir(normalized):
        raise ValueError(f"{field_name} must point to a .json file.")
    return normalized


# Keys of additional_config.eplb_config (and of its stair_config) that the
# Model Runner V2 EPLB supports. Any other key is warned about and left out of
# the typed config.
_V2_EPLB_CONFIG_FIELDS = frozenset({"load_collection_phase", "mode", "expert_placement_path", "stair_config"})
_V2_STAIR_CONFIG_FIELDS = frozenset(StairConfig.__dataclass_fields__)


@config
class EplbConfig:
    """Ascend extensions to the upstream EPLB configuration."""

    # Restricts which batch phase contributes to the upstream EPLB expert-load
    # window; any prefill request marks the batch as prefill.
    load_collection_phase: str = "all"
    mode: Literal["dynamic", "static"] = "dynamic"
    stair_config: StairConfig = dataclasses.field(default_factory=StairConfig)
    expert_placement_path: str | None = None

    @classmethod
    def from_additional_config(cls, eplb_config: Any) -> EplbConfig:
        """Build the typed config from ``additional_config.eplb_config``.

        ``eplb_config`` is the raw dict as the user wrote it; any other type,
        including an ``EplbConfig`` instance, is rejected. ``additional_config``
        is never rewritten: keys that EPLB does not support are reported and
        left out of the copy handed to pydantic, whose ``extra="forbid"`` would
        otherwise reject them.
        """
        if not isinstance(eplb_config, dict):
            raise TypeError("additional_config.eplb_config must be a dictionary.")
        unsupported_fields = sorted(set(eplb_config) - _V2_EPLB_CONFIG_FIELDS)
        stair_config = eplb_config.get("stair_config")
        unsupported_stair_fields = (
            sorted(set(stair_config) - _V2_STAIR_CONFIG_FIELDS) if isinstance(stair_config, dict) else []
        )
        if unsupported_fields or unsupported_stair_fields:
            ignored_fields = unsupported_fields + [f"stair_config.{field}" for field in unsupported_stair_fields]
            # warning_once drops repeated messages, so it takes one formatted
            # string: its arguments have to be hashable, and lists are not.
            message = (
                "Model Runner V2 EPLB currently supports only these parameters: "
                f"additional_config.eplb_config fields {sorted(_V2_EPLB_CONFIG_FIELDS)}; "
                f"stair_config fields {sorted(_V2_STAIR_CONFIG_FIELDS)}. "
                f"The following parameters are unsupported and will be ignored: {ignored_fields}."
            )
            logger.warning_once(message)
            fields = {key: value for key, value in eplb_config.items() if key in _V2_EPLB_CONFIG_FIELDS}
            if isinstance(stair_config, dict):
                fields["stair_config"] = {
                    key: value for key, value in stair_config.items() if key in _V2_STAIR_CONFIG_FIELDS
                }
            eplb_config = fields
        return cls(**eplb_config)  # type: ignore[call-arg]

    @model_validator(mode="after")
    def _validate_config(self):
        if self.load_collection_phase not in ["all", "prefill", "decode"]:
            raise ValueError('load_collection_phase must be one of ["all", "prefill", "decode"]')
        if self.expert_placement_path is not None:
            self.expert_placement_path = validate_expert_placement_path(self.expert_placement_path)
        return self


@config
class RejectionSamplerConfig:
    """Configuration for Block Verify and Entropy Verify in Rejection Sampler.

    Migrated to ``@config`` (pydantic dataclass). Type checks (bool/float) are
    now handled by pydantic field types; range checks moved to an ``after``
    model_validator.
    """

    enable_block_verify: bool = False
    enable_entropy_verify: bool = False
    posterior_threshold: float = 0.95
    posterior_alpha: float = 0.4

    @model_validator(mode="after")
    def _validate(self):
        if self.enable_block_verify:
            raise ValueError(
                "rejection_sampler_config.enable_block_verify is no longer supported: Block Verify was only "
                "implemented in Model Runner V1. Use enable_entropy_verify instead."
            )
        if not (0 < self.posterior_threshold <= 1):
            raise ValueError(
                f"rejection_sampler_config.posterior_threshold must be in (0, 1], got {self.posterior_threshold}"
            )
        if self.posterior_alpha < 0:
            raise ValueError(f"rejection_sampler_config.posterior_alpha must be >= 0, got {self.posterior_alpha}")
        return self


@config
class RlConfig:
    """Unified defaults for reinforcement-learning workloads.

    Migrated to ``@config`` so bool values use the same pydantic lax coercion
    and unknown-key rejection as other vLLM-independent sub-configs.
    """

    enabled: bool = False
    sleep_mode_extra_cleanup: bool = False
    enable_training_consistency: bool = False
    enable_batch_invariant: bool = False

    def apply(self, ascend_config: AscendConfig) -> None:
        if not self.enabled:
            return

        if ascend_config.weight_nz_mode != 0:
            logger.warning(
                "RL config requires weight_nz_mode=0; overriding AscendConfig.weight_nz_mode from %s to 0.",
                ascend_config.weight_nz_mode,
            )
        ascend_config.weight_nz_mode = 0

        RlConfig._disable_expandable_segments()

        if self.enable_batch_invariant:
            os.environ["VLLM_BATCH_INVARIANT"] = "1"

        os.environ["VLLM_SERVER_DEV_MODE"] = "1"

    @staticmethod
    def _disable_expandable_segments() -> None:
        """Remove the allocator option that conflicts with sleep mode."""
        npu_alloc_configs = os.getenv("PYTORCH_NPU_ALLOC_CONF", "")
        if not npu_alloc_configs:
            return

        filtered_configs = [
            config.strip()
            for config in npu_alloc_configs.split(",")
            if config.strip() and not config.strip().startswith("expandable_segments:")
        ]
        updated_configs = ",".join(filtered_configs)
        if updated_configs != npu_alloc_configs:
            os.environ["PYTORCH_NPU_ALLOC_CONF"] = updated_configs
            logger.info("Removed expandable_segments from PYTORCH_NPU_ALLOC_CONF: %s", updated_configs)


@config(config=ConfigDict(frozen=True))
class QuantizedAllReduceConfig:
    """Configuration Object for ``additional_config["quantized_all_reduce_config"]``.

    Opt-in quantized all-reduce for large bf16 collectives. ``quant_dtype``
    selects shared-scale int8 (default on A2) or MXFP8 AllToAll/AllGather
    with BF16 dequantization and local SUM output (default on A5). An explicit
    value overrides the hardware default. Both select calls by group size,
    dtype, shape and payload rather than forward phase.
    A collective takes the selected path only when its payload reaches
    ``min_numel`` elements, i.e. ``min_numel * 2`` bytes of bf16 data. Left at
    ``None`` (the default) the int8 gate is picked per tensor-parallel degree
    from the A2 measurements: 8,388,608 (16 MiB) at TP=2, 16,777,216 (32 MiB)
    at TP=4 and 31,457,280 (60 MiB) at TP=8. The first two are 1.5x above their
    measured break-even; the TP=8 gate is 1.6-1.9x above its 31-38 MiB
    collective crossing and is the lowest payload that is strictly profitable
    end to end. These gates are A2-only: A5 has no int8 payload calibration,
    so forcing the int8 backend there requires an explicit ``min_numel``.
    MXFP8 has no per-TP calibration yet and keeps 16,777,216 (32 MiB);
    benchmark it on the intended A5 workload before lowering it.

    The wrapper is built for every parallel group; unsupported group sizes
    keep bf16. MXFP8 supports groups of 2/4/8 ranks, while INT8 supports up to
    8 ranks. The TP degree itself is validated here before group construction.
    """

    enable: bool = False
    # None selects the per-TP int8 default measured on A2. A5 int8 has no
    # calibration, so it requires an explicit value; MXFP8 falls back to its
    # own 32 MiB default. See vllm_ascend.distributed.device_communicators.
    min_numel: int | None = None
    quant_dtype: Literal["int8", "mxfp8"] = dataclasses.field(default_factory=lambda: "mxfp8" if is_950() else "int8")

    @field_validator("min_numel")
    @classmethod
    def _check_min_numel(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("additional_config.quantized_all_reduce_config.min_numel must be >= 1")
        return value

    def _validate_preconditions(self, vllm_config: Any) -> None:
        if not self.enable:
            return
        # Imported lazily: the wrapper module imports torch_npu, which should not
        # be pulled in from the config factory at module import time.
        from vllm_ascend.distributed.device_communicators.int8_all_reduce import (
            _MAX_VALID_WORLD_SIZE,
        )

        tp_size = vllm_config.parallel_config.tensor_parallel_size
        # TODO: the per-TP int8 payload gates and their end-to-end gain have not
        # been measured on A5, so A5 must not inherit the A2 defaults. Remove
        # this guard once the A5 per-TP min_numel values are measured and added
        # to default_min_numel() in the int8 wrapper.
        if self.quant_dtype == "int8" and self.min_numel is None and is_950():
            raise ValueError(
                "the per-TP min_numel defaults are measured on Atlas A2 only, and "
                "A5 has no int8 payload calibration. Set "
                "additional_config.quantized_all_reduce_config.min_numel explicitly, "
                "or leave quant_dtype as mxfp8."
            )
        if self.quant_dtype == "int8" and tp_size > _MAX_VALID_WORLD_SIZE:
            raise ValueError(
                "additional_config.quantized_all_reduce_config supports "
                f"tensor_parallel_size <= {_MAX_VALID_WORLD_SIZE} (the integer-safe "
                f"int8 bound leaves too few quantization levels beyond that), but "
                f"tensor_parallel_size is {tp_size}. Disable the feature or lower TP."
            )
        if self.quant_dtype == "mxfp8":
            from vllm_ascend.distributed.device_communicators.mxfp8_all_reduce import (
                _SUPPORTED_WORLD_SIZES,
            )

            if not is_950():
                raise ValueError("quantized_all_reduce_config.quant_dtype='mxfp8' requires Atlas A5.")
            if tp_size != 1 and tp_size not in _SUPPORTED_WORLD_SIZES:
                raise ValueError("MXFP8 AllToAll quantized all-reduce requires TP=2/4/8 (or TP=1 to bypass).")


@config
class SharedEngramConfig:
    """Shared Engram owner and per-rank receive capacity."""

    model_config = ConfigDict(extra="forbid")
    backend: Literal["a2", "a3", "a5"]
    endpoints: list[str]
    capacity: int = 65536
    library_path: str | None = None
    listen_port: int | None = None
    local_comm_res: str | None = None
    timeout_seconds: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _validate_backend_options(cls, data: Any) -> Any:
        options = data.kwargs if isinstance(data, ArgsKwargs) else data
        if isinstance(options, dict):
            options = dict(options)
            if "endpoint" in options:
                if "endpoints" in options:
                    raise ValueError("set only one of shared Engram endpoint or endpoints")
                endpoint = options.pop("endpoint")
                if not isinstance(endpoint, str):
                    raise ValueError("legacy shared Engram endpoint must be a single host:port string")
                options["endpoints"] = [endpoint]
            if options.get("backend") == "a3":
                # Serialized dataclasses include the other backend's default fields.
                defaults = {"capacity": 65536, "library_path": None, "listen_port": None, "local_comm_res": None}
                if any(name in options and options[name] != default for name, default in defaults.items()):
                    raise ValueError("A3 does not accept A2/A5 shared Engram options")
            if isinstance(data, ArgsKwargs):
                return ArgsKwargs(data.args, options)
            return options
        return data

    @model_validator(mode="after")
    def _validate(self):
        if not self.endpoints:
            raise ValueError("shared Engram endpoints must not be empty")
        if len(set(self.endpoints)) != len(self.endpoints):
            raise ValueError("shared Engram endpoints must be distinct")
        for endpoint in self.endpoints:
            host, separator, port = endpoint.rpartition(":")
            if not separator or not host or not port.isdigit() or not 0 < int(port) < 65536:
                raise ValueError("shared Engram endpoint must be host:port")
        if not 0 < self.capacity <= 262144:
            raise ValueError("shared Engram capacity must be in [1, 262144]")
        if self.listen_port is not None and not 0 < self.listen_port < 65536:
            raise ValueError("shared Engram listen_port must be in [1, 65535]")
        if self.listen_port is not None and self.local_comm_res:
            raise ValueError("listen_port and local_comm_res are mutually exclusive")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("shared Engram timeout_seconds must be positive")
        return self


def has_deepseek_v41_engram(vllm_config: VllmConfig) -> bool:
    model = vllm_config.model_config
    spec = vllm_config.speculative_config
    if spec is not None and model is spec.draft_model_config:
        model = spec.target_model_config
    return (
        model is not None
        and getattr(model, "architecture", None) == "DeepseekV41ForCausalLM"
        and bool(getattr(model.hf_text_config, "engram_layer_ids", None))
    )


def normalize_engram_config(vllm_config: VllmConfig) -> None:
    """Resolve the unified input before upstream Engram validation and hashing."""
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict) or "engram_config" not in additional:
        return

    from vllm.config.engram import EngramConfig

    options = TypeAdapter(dict[str, Any]).validate_python(additional["engram_config"])
    embedded = options.pop("embedded_pool", None)
    standalone = options.pop("standalone_pool", None)
    if sum(pool is not None for pool in (embedded, standalone, additional.get("shared_engram"))) > 1:
        raise ValueError("Configure only one shared pool")

    upstream = vllm_config.engram_config
    values = dataclasses.asdict(upstream) if upstream is not None else {}
    engram = EngramConfig(**(values | options))

    pool = None
    if embedded is not None:
        pool = TypeAdapter(EngramOffloadConfig).validate_python(embedded)
    elif standalone is not None:
        owner = TypeAdapter(dict[str, Any]).validate_python(standalone)
        backend = get_ascend_device_type().name.lower()
        if owner.setdefault("backend", backend) != backend:
            raise ValueError("standalone_pool backend must match the detected device")
        pool = TypeAdapter(SharedEngramConfig).validate_python(owner)

    resolved = {name: value for name, value in additional.items() if name != "engram_config"}
    if pool is not None:
        resolved["shared_engram"] = dataclasses.asdict(pool)
    vllm_config.engram_config = engram
    vllm_config.additional_config = resolved


@config(config=ConfigDict(frozen=True))
class ExpertOffloadConfig:
    """Single-worker expert offload with optional lossy DSpark routing."""

    enabled: bool = False
    num_device_experts: int | None = Field(default=None, gt=0)
    # Both parameters must be set to opt in; None preserves native routing.
    # Protected positions include the anchor; suffix experts may be zero.
    protected_positions: int | None = None
    suffix_experts: int | None = None

    @model_validator(mode="after")
    def _validate_capacity(self):
        if self.enabled and self.num_device_experts is None:
            raise ValueError("expert_offload_config.num_device_experts is required when enabled")
        return self


@config
class AscendConfig:
    """Configuration Object for additional_config from vllm.configs.

    Migrated to ``@config`` (pydantic dataclass). User-input switches are now
    typed fields with lax bool/int coercion (``"false"``→False, ``"2"``→2),
    fixing the ``bool("false")``/``"2"==2`` pitfalls. Unknown keys are
    forbidden (``extra="forbid"``). Cross-config derivations, downgrades and
    mutex checks that need ``vllm_config`` run in
    ``derive_and_validate()``, a plain method invoked explicitly by
    ``init_ascend_config`` (not a pydantic validator) — preserving original
    ordering and error messages.

    ``vllm_config`` is NOT a member of AscendConfig (neither a declared
    pydantic field nor a plain instance attribute). Pydantic handles only
    type/range/enum validation here; the factory passes ``vllm_config``
    explicitly to ``derive_and_validate()``. This keeps AscendConfig a pure
    Ascend-configuration container, free of the heavy upstream VllmConfig
    graph (and drops ``arbitrary_types_allowed``, which existed only for the
    former ``vllm_config`` field).

    Example: pass this dict via ``--additional-config '<json>'``. All keys
    are optional; the values below show every supported key with its default
    value (see the mutex/validation notes below before copying).

    ``quantized_all_reduce_config.quant_dtype`` is omitted below because its
    default depends on the hardware: ``mxfp8`` on A5 and ``int8`` on A2.

        {
            "refresh": false,
            "enable_cpu_binding": true,
            "multistream_dsv4_dsa_overlap": true,
            "multistream_engram_overlap": true,
            "enable_prefill_mc2": false,
            "multistream_overlap_shared_expert": false,
            "enable_kv_nz": false,
            "kv_pool_range_debug": false,
            "kv_pool_get_merge_layers": 1,
            "sfa_dcp_force_tmajor_restore": false,
            "enable_force_eplb": false,
            "force_eplb_peak_to_mean": 1.0,
            "enable_pcp_o_proj_weight_sharding": true,
            "enable_pcp_embedding_lmhead_weight_sharding": true,
            "mix_placement": false,
            "pa_shape_list": [],
            "mega_moe_max_tokens": 0,
            "ascend_log_path": "~/ascend/log/vllm_ascend",
            "enable_fused_mc2": 0,
            "enable_mlapo": true,
            "mlapo_keep_prefill_weights": false,
            "msmonitor_use_daemon": false,
            "torch_npu_profiler_with_stack": false,
            "enable_transpose_kv_cache_by_block": true,
            "weight_nz_mode": 1,
            "fp8_mode": "mxfp8",
            "enable_shared_expert_dp": false,
            "enable_sparse_sfa_c8": false,
            "enable_sparse_li_c8": false,
            "enable_sparse_li_c4": false,
            "ascend_compilation_config": {
                "enable_npugraph_ex": true,
                "enable_static_kernel": false,
                "fuse_norm_quant": true,
                "fuse_qknorm_rope": true,
                "fuse_muls_add": true
            },
            "ascend_fusion_config": {
                "fusion_ops_gmmswigluquant": true
            },
            "ascend_warmup_config": {
                "enable_early_kernel_warmup": false,
                "enable_early_nz_warmup": false
            },
            "eplb_config": {
                "load_collection_phase": "all",
                "stair_config": {}
            },
            "rejection_sampler_config": {
                "enable_entropy_verify": false,
                "posterior_threshold": 0.95,
                "posterior_alpha": 0.4
            },
            "rl_config": {
                "enabled": false,
                "sleep_mode_extra_cleanup": false,
                "enable_training_consistency": false,
                "enable_batch_invariant": false
            },
            "quantized_all_reduce_config": {
                "enable": false,
                "min_numel": null
            },
            "xlite_graph_config": {
                "enabled": false,
                "full_mode": false
            },
            "finegrained_tp_config": {
                "oproj_tensor_parallel_size": 1,
                "lmhead_tensor_parallel_size": 1,
                "embedding_tensor_parallel_size": 1,
                "mlp_tensor_parallel_size": 1
            },
            "scheduler_config": {
                "enable_balance_scheduling": false,
                "recompute_scheduler_enable": false,
                "short_request_first_config": {
                    "enabled": false,
                    "threshold": 256,
                    "short_queue_policy": "fcfs",
                    "long_max_wait_ms": 0.0
                },
                "batch_job_sched_config": {
                    "enabled": false,
                    "max_jobs": 20,
                    "reserve_margin_blocks": 2,
                    "reserve_max_blocks": 8,
                    "low_available_tokens_threshold": 4096,
                    "short_decode_token_threshold": 32
                },
                "dyntra_lb_config": {
                    "enabled": false,
                    "enable_diagnostics": false,
                    "mode": "dynamic",
                    "start_step": 250,
                    "end_step": -1,
                    "bubble_threshold": 5.0,
                    "long_req_block_threshold": 700,
                    "dynamic_max_step": 256
                },
                "decoder_append_prefill_enable": false
            },
            "sparse_kv_offload_config": {
                "enabled": false,
                "topk_buffer_size": -1,
                "dram_size_per_dp_GB": 110,
                "keep_device_kv_cache": false,
                "store_port_base": 8500
            }
        }

    Additional notes:

    - Unknown keys are rejected (``extra="forbid"``); a typo fails fast.
    - ``dump_config_path`` (str path) / ``dump_config`` (inline dict, mutually
      exclusive with ``dump_config_path``; materialized by the factory to
      ``.vllm_ascend/msprobe/msprobe_dump_config.json``) are msprobe dump
      options consumed by the factory before schema validation.
    - ``refresh`` forces reconstruction of the cached singleton config.
    - Pure-derived fields computed automatically and not user-settable:
      ``pd_tp_ratio``, ``pd_head_ratio``, ``num_head_replica``.
    - Deprecated top-level scheduler keys (``enable_balance_scheduling``,
      ``recompute_scheduler_enable``, ``short_request_first_config``,
      ``batch_job_sched_config``) still resolve,
      but emit deprecation warnings; prefer nesting under
      ``scheduler_config`` as shown above.
    """

    model_config = ConfigDict(extra="forbid")

    # ---- user-input switches: bool/int/list/str, auto type validation ----
    enable_cpu_binding: bool = True
    shared_engram: SharedEngramConfig | EngramOffloadConfig | None = None
    multistream_dsv4_dsa_overlap: bool = True
    # Prepare Engram hashes, lookups and DP/TP exchanges on an auxiliary stream;
    # FULL graphs wait on descriptor-specific external events at consumers.
    # Default to overlap on A5 only; explicit settings override this policy.
    multistream_engram_overlap: bool = dataclasses.field(
        default_factory=lambda: (
            get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED
        )
    )
    enable_prefill_mc2: bool = False
    multistream_overlap_shared_expert: bool = False
    enable_kv_nz: bool = False
    kv_pool_range_debug: bool = False
    kv_pool_get_merge_layers: int = Field(default=1, ge=1, strict=True)
    sfa_dcp_force_tmajor_restore: bool = False
    enable_force_eplb: bool = False
    force_eplb_peak_to_mean: float = Field(default=1.0, strict=True, ge=1.0, allow_inf_nan=False)
    enable_pcp_o_proj_weight_sharding: bool = True
    enable_pcp_embedding_lmhead_weight_sharding: bool = True
    mix_placement: bool = False
    # When non-zero, force the MC2 combine stage's comm quant_mode to this
    # value (e.g. 4 = MXFP float8_e4m3 communication quantization) regardless of the
    # model's quant_type, 0 means disabled (use the model's own quant).
    combine_quant_mode: Literal[0, 2, 3, 4] = 0
    pa_shape_list: list[Any] = dataclasses.field(default_factory=list)
    # Per-rank token capacity after dispatch in the fused MC2/MegaMoe path.
    # MegaMoe (enable_fused_mc2=2/3): passed as the symm buffer's
    # max_recv_token_num. 0 (default) lets the operator auto-compute it as
    # num_max_tokens_per_rank * ep_world_size * min(num_topk, expert_per_rank).
    # A positive value is used as a reference capacity instead: if the actual
    # per-rank received token count exceeds it, tokens may be truncated,
    # causing precision degradation. Do not set it too large because
    # workspace memory scales linearly with this value.
    # Plain MC2 (enable_fused_mc2=1): the same value is passed as
    # dispatch_ffn_combine's max_output_size; 0 falls back to 65536 there.
    mega_moe_max_tokens: int = 0
    # Deprecated: `ascend_log_path` will be removed in a future release.
    # Use `ascend_log_config` with `config_enabled=True` instead.
    ascend_log_path: str = dataclasses.field(default_factory=lambda: _DEFAULT_ASCEND_LOG_PATH)
    ascend_log_config: AscendLogConfig = dataclasses.field(default_factory=AscendLogConfig)
    dump_config_path: str | None = None
    runtime_config_path: str | None = None
    runtime_config_hot_reload: bool = False
    # Runtime object constructed in init_ascend_config (not from additional_config dict).
    runtime_config: Any = None
    mc2_comm_alg: Literal["", "fullmesh", "hierarchy", "fullmesh_v2"] = ""

    # ---- A-family (envs fallback): default = envs module value, before-validator injects ----
    enable_fused_mc2: int = 0
    # Derived from enable_fused_mc2=3: MegaMoE runs the shared expert inside
    # the operator instead of the separate shared-expert forward. enable_fused_mc2=2
    # keeps the shared expert separate. Internal flag, not user-settable.
    megamoe_shared_expert_fusion: bool = False
    enable_mlapo: bool = True
    # When True, keep MLAPO prefill weights on NPU instead of freeing them
    # on kv_consumer D nodes. Trades NPU memory for stability — D nodes have
    # normal local-prefill paths (recompute / fallback / preempt) that crash
    # when the weights are freed (issue #11882). Default False (preserve
    # existing memory-saving behavior).
    mlapo_keep_prefill_weights: bool = False
    msmonitor_use_daemon: bool = False
    # Opt in to torch_npu.profiler's with_stack (operator-level call stacks) in
    # addition to with_modules. Off by default because of its time overhead;
    # only takes effect when profiler_config.torch_profiler_with_stack is true.
    torch_npu_profiler_with_stack: bool = False
    enable_transpose_kv_cache_by_block: bool = True
    weight_nz_mode: int = 1
    fp8_mode: Literal["mxfp8", "native"] = "mxfp8"
    # NPU operator execution timeout in seconds (default: 60; values below 1 are invalid).
    npu_op_timeout_seconds: int = Field(default=60, ge=1)

    # ---- sub-configs (no vllm_config dep): pydantic dict→dataclass coercion ----
    ascend_compilation_config: AscendCompilationConfig = dataclasses.field(default_factory=AscendCompilationConfig)
    ascend_fusion_config: AscendFusionConfig = dataclasses.field(default_factory=AscendFusionConfig)
    ascend_warmup_config: AscendWarmupConfig = dataclasses.field(default_factory=AscendWarmupConfig)
    eplb_config: EplbConfig = dataclasses.field(default_factory=EplbConfig)
    rejection_sampler_config: RejectionSamplerConfig = dataclasses.field(default_factory=RejectionSamplerConfig)
    rl_config: RlConfig = dataclasses.field(default_factory=RlConfig)
    quantized_all_reduce_config: QuantizedAllReduceConfig = dataclasses.field(default_factory=QuantizedAllReduceConfig)
    statetier_config: StateTierConfig = dataclasses.field(default_factory=StateTierConfig)

    # ---- sub-configs declared later in this module ----
    # Lambdas defer class lookup until construction, after module initialization.
    xlite_graph_config: XliteGraphConfig = dataclasses.field(default_factory=lambda: XliteGraphConfig())
    finegrained_tp_config: FinegrainedTPConfig = dataclasses.field(default_factory=lambda: FinegrainedTPConfig())
    scheduler_config: SchedulerConfig = dataclasses.field(default_factory=lambda: SchedulerConfig())
    sparse_kv_offload_config: Any = dataclasses.field(kw_only=True)
    kvpp_config: KVPPConfig = dataclasses.field(default_factory=KVPPConfig, kw_only=True)
    expert_offload_config: ExpertOffloadConfig = dataclasses.field(default_factory=ExpertOffloadConfig)

    # ---- derived fields: sentinel default, after-validator overwrites ----
    # This switches the prefill recurrence; keep opt-in until cold/cache-hit
    # numerical equivalence and performance are qualified on supported NPUs.
    gdn_internal_prefill_checkpoints: bool = False
    enable_shared_expert_dp: bool = False
    # Kept for compatibility after vLLM removed the sequence-parallel compilation pass.
    enable_sp_by_pass: bool = False
    enable_sparse_sfa_turboquant: bool = False
    enable_sparse_sfa_c8: bool = False
    enable_sparse_li_c8: bool = False
    enable_sparse_li_c4: bool = False
    pd_tp_ratio: int = 1
    pd_head_ratio: int = 1
    num_head_replica: int = 1

    # ---- private derived state (init=False) ----
    _megamoe_supported: bool = dataclasses.field(default=False, init=False, repr=False)
    _sparse_li_c8_layer_ids: set[int] = dataclasses.field(default_factory=set, init=False, repr=False)
    _sparse_li_c8_layer_names: set[str] = dataclasses.field(default_factory=set, init=False, repr=False)
    _sparse_li_c4_layer_ids: set[int] = dataclasses.field(default_factory=set, init=False, repr=False)
    _sparse_li_c4_layer_names: set[str] = dataclasses.field(default_factory=set, init=False, repr=False)
    _sparse_li_layer_filter_enabled: bool = dataclasses.field(default=False, init=False, repr=False)

    @model_validator(mode="after")
    def _validate_user_inputs(self):
        if self.force_eplb_peak_to_mean > 1.0 and not self.enable_force_eplb:
            raise ValueError("force_eplb_peak_to_mean > 1 requires enable_force_eplb=true")
        if self.weight_nz_mode not in (0, 1, 2):
            raise ValueError(f"weight_nz_mode must be one of 0, 1, or 2; got {self.weight_nz_mode}")
        if self.mega_moe_max_tokens < 0:
            raise ValueError(f"mega_moe_max_tokens must be a non-negative integer, got {self.mega_moe_max_tokens}")
        if self.mlapo_keep_prefill_weights and not self.enable_mlapo:
            raise ValueError(
                "mlapo_keep_prefill_weights=True requires enable_mlapo=True. "
                "The prefill weights are only freed when MLAPO is enabled."
            )

        # TODO(zzzzwwjj): Currently, there are many problems with the megamoe op.
        # We will first roll back the megamoe internally and keep `enable_fused_mc2=2`
        # to enable the megamoe for testing capabilities.
        # These codes will be removed after megamoe is ready.
        if self.enable_fused_mc2 in (0, 1):
            # When enable_fused_mc2=1, roll back to dispatch_ffn_combine.
            self._megamoe_supported = False
        elif self.enable_fused_mc2 in (2, 3):
            # =2: MegaMoe with the shared expert kept separate; =3: MegaMoe
            # with the shared expert fused into the operator.
            self.megamoe_shared_expert_fusion = self.enable_fused_mc2 == 3
            self._megamoe_supported = importlib.util.find_spec("cann_ops_transformer") is not None
            self.enable_fused_mc2 = 1
        else:
            raise ValueError(
                "enable_fused_mc2 must be one of 0, 1, 2 (MegaMoE) or 3 "
                f"(MegaMoE + shared-expert fusion); got {self.enable_fused_mc2}"
            )
        self.ascend_log_path = self.ascend_log_path or _DEFAULT_ASCEND_LOG_PATH
        return self

    # ---- derivations + cross-config downgrades/mutex ----
    # This is not a Pydantic after-validator. init_ascend_config calls it
    # explicitly to preserve validation order across dependent configuration updates.
    def derive_and_validate(self, vllm_config: VllmConfig) -> AscendConfig:
        from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled

        vc = vllm_config
        validate_expert_offload_config(self.expert_offload_config, vc, self)
        shared_config = self.shared_engram
        offload_config = shared_config if isinstance(shared_config, EngramOffloadConfig) else None
        if isinstance(shared_config, SharedEngramConfig) and shared_config.backend in ("a2", "a5"):
            if getattr(vc, "shutdown_timeout", 0) <= 0:
                raise ValueError("shared_engram requires --shutdown-timeout > 0 to retire reader leases")
            os.environ.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "120")
        engram_config = getattr(vc, "engram_config", None)
        if isinstance(shared_config, SharedEngramConfig) and shared_config.backend == "a3":
            if not engram_config or not engram_config.cpu_offload:
                raise ValueError("shared_engram requires Engram cpu_offload")
            if vc.load_config.load_format == "dummy" or vc.model_config.enable_sleep_mode:
                raise ValueError("Shared host Engram does not support dummy loading or sleep mode")
        if offload_config is not None:
            if engram_config is None or not engram_config.cpu_offload:
                raise ValueError("shared_engram requires Engram cpu_offload to be enabled")
            if vc.model_config.enable_sleep_mode:
                raise ValueError("shared_engram does not support sleep mode")
            if vc.load_config.load_format != "dummy" and (
                vc.load_config.load_format not in ("auto", "safetensors")
                or vc.load_config.safetensors_load_strategy not in (None, "lazy")
            ):
                raise ValueError("shared_engram requires auto/safetensors loading with the lazy safetensors strategy")
            if vc.parallel_config.pipeline_parallel_size != 1:
                raise ValueError("shared_engram worker pools currently require pipeline_parallel_size=1")
            workers = (
                vc.parallel_config.tensor_parallel_size
                * vc.parallel_config.pipeline_parallel_size
                * vc.parallel_config.prefill_context_parallel_size
                * vc.parallel_config.data_parallel_size
            )
            if workers > offload_config.world_size:
                raise ValueError("shared_engram engine worker count exceeds the pool world size")
        if (
            engram_config is not None
            and getattr(engram_config, "cpu_offload", False)
            and not engram_config.dp_shared_memory
            and (vc.parallel_config.data_parallel_size > 1 or vc.parallel_config.prefill_context_parallel_size > 1)
        ):
            if has_deepseek_v41_engram(vc):
                dp = vc.parallel_config.data_parallel_size
                pcp = vc.parallel_config.prefill_context_parallel_size
                message = (
                    "DeepSeek V4.1 Engram CPU offload requires dp_shared_memory=true "
                    f"when DP or PCP is greater than 1 (DP={dp}, PCP={pcp})."
                )
                logger.error(message)
                raise ValueError(message)
            engram_config.dp_shared_memory = True
        if self.force_eplb_peak_to_mean > 1.0:
            parallel_config = vc.parallel_config
            if not parallel_config.enable_expert_parallel or not (vc.model_config and vc.model_config.is_moe):
                raise ValueError("force_eplb_peak_to_mean > 1 requires expert parallelism and a MoE model")
            if (
                parallel_config.enable_eplb
                or parallel_config.expert_placement_strategy != "linear"
                or self.mix_placement
            ):
                raise ValueError(
                    "force_eplb_peak_to_mean > 1 requires linear expert placement without EPLB or mix_placement"
                )
        if self.enable_force_eplb:
            logger.warning(
                "enable_force_eplb replaces the real MoE router output with synthetic routing "
                "at target rank peak-to-mean ratio %g. Model outputs are invalid for accuracy evaluation. "
                "This profiling mode must not be used in production.",
                self.force_eplb_peak_to_mean,
            )
        self._derive_eplb_config(vc)
        self._check_mooncake_c8_kv_cache_quant(vc)

        # enable_shared_expert_dp = val and ep and tp>1
        from vllm_ascend.utils import enable_sp

        self.enable_shared_expert_dp = (
            self.enable_shared_expert_dp
            and vc.parallel_config.enable_expert_parallel
            and vc.parallel_config.tensor_parallel_size > 1
        )
        # FlashComm remains the SP MoE switch on Ascend.
        effective_flashcomm = validate_additional_config_bool(
            (vc.additional_config or {}).get("enable_flashcomm1", False),
            "additional_config.enable_flashcomm1",
        ) or os.getenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0").strip().lower() in ("1", "true")

        # Dense Qwen3.5-family sequence parallelism: the same FlashComm switch
        # also drives SP for dense checkpoints (no MoE to shard).
        # vllm_ascend.patch.worker.patch_qwen3_5.enable_dense_sp is the single
        # predicate for runtime reads that only see a VllmConfig (reached
        # through utils.enable_sp); it is not an AscendConfig field (not an
        # external interface).
        if not effective_flashcomm:
            vllm_config.parallel_config.all2all_backend = (
                "flashinfer_all2allv"  # TODO: a tricky way to disable SP moe. Disable this when SP is supported.
            )
            logger.info_once("FlashComm1 is disabled. Using flashinfer_all2allv as the all2all backend.")
        elif vc.parallel_config.use_sequence_parallel_moe:
            logger.info_once("FlashComm1 is enabled.")
        elif enable_sp(vllm_config=vc):
            logger.info_once("FlashComm1 dense sequence parallelism is enabled for the Qwen3.5 dense family.")
        else:
            logger.warning_once(
                "FlashComm1 is enabled, but the current config does not support sequence "
                "parallelism (requires tensor_parallel_size > 1, pipeline_parallel_size == 1, "
                "and an SP-capable model family: MoE with expert parallelism or the dense "
                "Qwen3.5 family). Disabling."
            )

        # quantized_all_reduce_config and FlashComm1/SP are mutually exclusive:
        # SP replaces TP all-reduce with all-gather/reduce-scatter, so the
        # quantized all-reduce wrapper would never be invoked.
        sp_active = effective_flashcomm and vc.parallel_config.use_sequence_parallel_moe
        if sp_active and self.quantized_all_reduce_config.enable:
            logger.warning_once(
                "additional_config.quantized_all_reduce_config is enabled together "
                "with FlashComm1/SP. Sequence parallelism replaces TP all-reduce "
                "with all-gather/reduce-scatter, so the int8 quantized all-reduce "
                "would never be used. Disabling quantized_all_reduce_config."
            )
            self.quantized_all_reduce_config = dataclasses.replace(self.quantized_all_reduce_config, enable=False)
        # Sequence-parallel max_num_batched_tokens divisibility writeback
        if vc.parallel_config.prefill_context_parallel_size > 1 and enable_sp(vllm_config=vc):
            tp_pcp_size = vc.parallel_config.tensor_parallel_size * vc.parallel_config.prefill_context_parallel_size
            if vc.scheduler_config.max_num_batched_tokens % tp_pcp_size != 0:
                vc.scheduler_config.max_num_batched_tokens = (
                    cdiv(vc.scheduler_config.max_num_batched_tokens, tp_pcp_size) * tp_pcp_size
                )
                logger.warning_once(
                    "When using sequence parallelism, the max_num_batched_tokens should be divisible "
                    "by tp_size * pcp_size (%s). It has been adjusted to %s.",
                    str(tp_pcp_size),
                    str(vc.scheduler_config.max_num_batched_tokens),
                )

        finegrained_tp_requires_graph = self.finegrained_tp_config.requires_graph(vc)
        if finegrained_tp_requires_graph and not self.scheduler_config.recompute_scheduler_enable:
            raise AssertionError(
                "Graph-only fine-grained TP requires recompute_scheduler_enable=true "
                "to keep decode-node steps decode-shaped."
            )

        model_architectures = getattr(vc.model_config, "architectures", None) or []
        is_minimax_m3 = any(architecture.startswith("MiniMaxM3") for architecture in model_architectures)
        # dispatch_ffn_combine (enable_fused_mc2=1 after MegaMoe rollback) does not
        # support MiniMax M3 SwiGLU-OAI. MegaMoe (enable_fused_mc2=2) is allowed.
        assert not (self.enable_fused_mc2 == 1 and is_minimax_m3 and not self._megamoe_supported), (
            "MiniMax M3 does not support enable_fused_mc2=1 (dispatch_ffn_combine). "
            "Set additional_config.enable_fused_mc2 to 2 to enable MegaMoe, or 0 to disable fused MC2."
        )
        # Use regular MoE for per-layer post-SiLU limits. Fall back before the
        # shared-expert overlap check so the requested overlap is preserved.
        fallback_for_swiglu_limits = self.enable_fused_mc2 == 1 and self._has_per_layer_swiglu_limit(vc)
        if fallback_for_swiglu_limits:
            self.enable_fused_mc2 = 0
            logger.warning_once("Disabling fused MC2 because per-layer SwiGLU limits require regular MoE.")
        if self.megamoe_shared_expert_fusion and not self._megamoe_supported and not is_deepgemm_mega_moe_requested(vc):
            logger.warning_once(
                "enable_fused_mc2=3 requires the cann_ops_transformer package; "
                "MegaMoe (and its shared-expert fusion) will be disabled."
            )
        if (
            self.enable_fused_mc2 == 1 or is_deepgemm_mega_moe_requested(vc)
        ) and self.multistream_overlap_shared_expert:
            self.multistream_overlap_shared_expert = False
            logger.warning_once(
                "Fused MoE is incompatible with multistream_overlap_shared_expert. "
                "Setting multistream_overlap_shared_expert to False."
            )
        fallback_for_unsupported_megamoe = (
            self.enable_fused_mc2 == 1 and self._megamoe_supported and not self._is_megamoe_supported_by_config(vc)
        )
        if fallback_for_unsupported_megamoe:
            self.enable_fused_mc2 = 0
            logger.warning_once(
                "MegaMoe is not supported for this model config; additional_config.enable_fused_mc2 will be set to 0."
            )

        if self.mlapo_keep_prefill_weights and (vc.model_config is None or not vc.model_config.is_deepseek_mla):
            raise ValueError(
                "mlapo_keep_prefill_weights=True is only supported for MLA models "
                "(e.g., DeepSeek). The prefill weights are only freed by MLAPO "
                "in the MLA attention path."
            )

        # PD tp_ratio / head_ratio / num_head_replica derivation
        if vc.kv_transfer_config is not None and vc.model_config is not None and not vc.model_config.is_deepseek_mla:
            prefill_tp_size = vc.kv_transfer_config.get_from_extra_config("prefill", {"tp_size": 1})["tp_size"]
            decode_tp_size = vc.kv_transfer_config.get_from_extra_config("decode", {"tp_size": 1})["tp_size"]
            if prefill_tp_size <= 0 or decode_tp_size <= 0:
                raise ValueError("KV transfer prefill and decode TP sizes must be positive.")
            if prefill_tp_size % decode_tp_size:
                raise AssertionError("Prefill TP size must be divisible by Decode TP size.")
            self.pd_tp_ratio = prefill_tp_size // decode_tp_size
            if self.pd_tp_ratio > 1:
                num_kv_head = vc.model_config.get_total_num_kv_heads()
                if not num_kv_head or num_kv_head < 1:
                    raise ValueError(
                        "Could not determine a positive total KV head count for PD "
                        "disaggregation (pd_tp_ratio > 1). Check that the model config "
                        "is compatible with vLLM."
                    )
                self.num_head_replica = prefill_tp_size // num_kv_head if prefill_tp_size >= num_kv_head else 1
                prefill_tp_size = min(prefill_tp_size, num_kv_head)
                decode_tp_size = min(decode_tp_size, num_kv_head)
                self.pd_head_ratio = prefill_tp_size // decode_tp_size

        # enable_kv_nz preconditions
        if self.enable_kv_nz:
            if vc.model_config is None:
                raise RuntimeError("enable_kv_nz requires a valid model_config.")
            from vllm_ascend.utils import model_uses_sfa_sparse

            use_sparse = model_uses_sfa_sparse(vc.model_config)
            if not vc.model_config.is_deepseek_mla or use_sparse:
                raise RuntimeError("enable_kv_nz is only supported for mla currently.")
            if vc.kv_transfer_config is None or not vc.kv_transfer_config.is_kv_consumer:
                raise NotImplementedError(
                    "enable_kv_nz is only supported in pd scenario and can only be used in D node."
                )

        # Sparse C8 derivation. StoreKVBlock can be disabled by users, and is
        # otherwise enabled only for SFA + Lightning Indexer C8 on PD prefill
        # nodes.
        from vllm_ascend.utils import (
            is_hif8_c8_kv_quant,
            model_uses_kpool_indexer,
            model_uses_sfa_sparse,
        )

        use_sparse = model_uses_sfa_sparse(vc.model_config)
        # The SFA C8 packed KV cache path is indexer-agnostic; kpool-indexer
        # models (e.g. GLM-5.3-Flash) can use it as well. LI C8 requires the
        # LightningIndexer cache layout, so it stays gated by use_sparse.
        use_sparse_sfa = use_sparse or model_uses_kpool_indexer(vc.model_config)

        cache_config = getattr(vc, "cache_config", None)
        cache_dtype = getattr(cache_config, "cache_dtype", None)
        self.enable_sparse_sfa_turboquant = cache_dtype == "turboquant_4bit_nc" and use_sparse_sfa
        self.enable_sparse_sfa_c8 = vllm_config.cache_config.cache_dtype in ["fp8", "int8"] and use_sparse_sfa
        indexer_kv_dtype = vc.attention_config.indexer_kv_dtype
        self.enable_sparse_li_c8 = indexer_kv_dtype in ("fp8", "int8") and use_sparse
        self.enable_sparse_li_c4 = indexer_kv_dtype == "mxfp4" and use_sparse
        quant_config = getattr(vc, "quant_config", None)
        (
            self._sparse_li_c8_layer_ids,
            self._sparse_li_c8_layer_names,
        ) = self._parse_sparse_li_layers_from_quant_config(
            quant_config,
            # Some ModelSlim checkpoints describe only the INT8 projection,
            # not indexer.quant_type. Treat it as C8 only when explicitly
            # requested; W8A8 projection alone does not imply a C8 cache.
            ("INT8_DYNAMIC", "W8A8_MXFP8", "W8A8_DYNAMIC")
            if get_current_hardware_profile().supports(HardwareCapability.NATIVE_INT8_SPARSE)
            and indexer_kv_dtype == "int8"
            else ("INT8_DYNAMIC", "W8A8_MXFP8"),
        )
        (
            self._sparse_li_c4_layer_ids,
            self._sparse_li_c4_layer_names,
        ) = self._parse_sparse_li_layers_from_quant_config(quant_config, ("W8A8_MXFP8",))
        self._sparse_li_layer_filter_enabled = self._has_sparse_li_layer_config(quant_config)

        self._validate_mc2_comm_alg(vc)
        self._validate_megamoe_shared_expert_fusion(vc)

        # batch-sharded sampling (Model Runner V2) shards the sampler inputs
        # per TP rank, while lmhead TP overrides NPUModelRunner.sample with a
        # whole-group LM-head collective path; the two are mutually exclusive.
        if vc.parallel_config.enable_batch_sharded_sampling:
            if self.finegrained_tp_config.lmhead_tensor_parallel_size > 1:
                raise ValueError(
                    "enable_batch_sharded_sampling is incompatible with "
                    "finegrained_tp_config.lmhead_tensor_parallel_size. "
                    "Please disable one of them."
                )
            if (
                self.enable_pcp_embedding_lmhead_weight_sharding
                and vc.parallel_config.prefill_context_parallel_size > 1
            ):
                raise ValueError(
                    "batch-sharded sampling is incompatible with "
                    "enable_pcp_embedding_lmhead_weight_sharding when PCP is enabled. "
                    "Please disable one of them."
                )

        # mix_placement mutex
        self._check_mix_placement()

        # sparse KV offload vs packed SFA main cache mutex
        self._validate_sparse_packed_kv_offload_compatibility(is_hif8_c8_kv_quant(vllm_config))
        if fallback_for_swiglu_limits or fallback_for_unsupported_megamoe:
            # Keep the derived flags until the mode-3 hardware and model checks have run.
            self._megamoe_supported = False
            self.megamoe_shared_expert_fusion = False
        if is_breakable_cudagraph_enabled(vc.compilation_config):
            # Breakable skips model compilation. The worker only compiles static kernels
            # during graph warmup when enable_npugraph_ex is False.
            self.ascend_compilation_config.enable_npugraph_ex = False

        if vc.parallel_config.enable_fault_tolerance and is_950():
            logger.warning_once("[FT] Fault-tolerant scale-down is not supported on Ascend 950 (A5).")
        return self

    def _derive_eplb_config(self, vllm_config: VllmConfig) -> None:
        """Validate and derive the EPLB settings that come from ``additional_config``.

        ``_fix_incompatible_config`` runs before this config exists and only
        fixes the vllm_config parts other than ``additional_config``, so the
        checks that read ``additional_config.eplb_config`` belong here. The
        user's ``additional_config`` itself is never rewritten. The upstream
        ``parallel_config.eplb_config`` fixes that depend on the EPLB mode are
        applied by the platform afterwards, once this config exists.
        """
        parallel_config = vllm_config.parallel_config
        if not parallel_config.enable_eplb and not is_draft_config_context():
            # Disabled drafts inherit the target-only settings below but never
            # collect EPLB load. Keep target validation strict.
            if self.eplb_config.mode == "static":
                raise ValueError("additional_config.eplb_config.mode='static' requires --enable-eplb.")
            if self.eplb_config.load_collection_phase != "all":
                raise ValueError("additional_config.eplb_config.load_collection_phase requires --enable-eplb.")
            if self.eplb_config.expert_placement_path is not None:
                raise ValueError("additional_config.eplb_config.expert_placement_path requires --enable-eplb.")
        # Checked here rather than when the EplbConfig is built, so that a static
        # configuration without --enable-eplb reports --enable-eplb and not the path.
        if self.eplb_config.mode == "static" and self.eplb_config.expert_placement_path is None:
            raise ValueError("Static EPLB requires additional_config.eplb_config.expert_placement_path.")
        # Phase-filtered load collection is not supported with data parallelism
        # yet: owner-counted MoE paths cannot tell which DP rank sent a token,
        # so a mixed-phase step is dropped and the other phase's windows starve.
        # Force "all" on the derived config so data-parallel deployments keep
        # the supported behavior; additional_config stays as the user wrote it.
        if self.eplb_config.load_collection_phase != "all" and parallel_config.data_parallel_size > 1:
            logger.warning_once(
                "additional_config.eplb_config.load_collection_phase=%r is not "
                "supported with data_parallel_size=%d yet; it is forced to 'all'.",
                self.eplb_config.load_collection_phase,
                parallel_config.data_parallel_size,
            )
            self.eplb_config.load_collection_phase = "all"

    @property
    def uses_packed_sfa_main_cache(self) -> bool:
        """Whether SFA stores its main KV cache in one packed tensor."""
        return bool(
            getattr(self, "enable_sparse_sfa_c8", False) or getattr(self, "enable_sparse_sfa_turboquant", False)
        )

    def _validate_mc2_comm_alg(self, vllm_config: VllmConfig) -> None:
        from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

        hardware_profile = get_current_hardware_profile()
        if self.mc2_comm_alg == "fullmesh_v2" and not hardware_profile.supports(
            HardwareCapability.MC2_FULLMESH_V2_COMM
        ):
            raise NotImplementedError("mc2_comm_alg == 'fullmesh_v2' is not supported by the current hardware profile.")

        if self.mc2_comm_alg != "hierarchy":
            return

        if not hardware_profile.supports(HardwareCapability.MC2_HIERARCHY_COMM):
            raise NotImplementedError("mc2_comm_alg == 'hierarchy' is not supported by the current hardware profile.")

        num_experts = vllm_config.model_config.get_num_experts()
        if num_experts > 512:
            raise ValueError(
                f"mc2_comm_alg == 'hierarchy' supports at most 512 experts, but got {num_experts} experts."
            )

        # Fused MC2 and hierarchy communication are mutually exclusive.
        if self.enable_fused_mc2:
            raise ValueError(
                "fused mc2 op cannot be used with hierarchy communication. "
                "Please set additional_config.enable_fused_mc2 to 0."
            )

    def _validate_megamoe_shared_expert_fusion(self, vllm_config: VllmConfig) -> None:
        """Reject ``enable_fused_mc2=3`` on unsupported hardware and latent-MoE models.

        The shared expert is fused into the routed MegaMoe operator. The
        capability ``CANN_MEGAMOE_SHARED_EXPERT_FUSION`` states that the platform
        can run it; the payload family follows the machine's routed MegaMoe
        contract (A5 MXFP, arch22 (A2/A3) INT8). Both assume the shared expert and the
        routed experts share the residual width. Latent-MoE models (e.g. Kimi K3)
        project the residual stream before the routed FFN and expose
        ``routed_expert_hidden_size``; the shared expert cannot be fused in that
        layout. Fail fast instead of silently downgrading, because a silent
        downgrade would change results without failing the launch.
        """
        if not self.megamoe_shared_expert_fusion:
            return

        hardware_profile = get_current_hardware_profile()
        if not hardware_profile.supports(HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION):
            raise NotImplementedError(
                "enable_fused_mc2=3 (MegaMoe shared-expert fusion) is only supported on "
                "A5 (MXFP) or A2/A3 (arch22 INT8); the current hardware profile does not support it. "
                "Set additional_config.enable_fused_mc2 to 0, 1, or 2."
            )

        model_config = getattr(vllm_config, "model_config", None)
        hf_text_config = getattr(model_config, "hf_text_config", None)
        if getattr(hf_text_config, "routed_expert_hidden_size", None) is not None:
            raise NotImplementedError(
                "enable_fused_mc2=3 (MegaMoe shared-expert fusion) does not support latent-MoE models "
                "such as Kimi K3. Set additional_config.enable_fused_mc2 to 0, 1, or 2."
            )

    def _validate_sparse_packed_kv_offload_compatibility(self, is_hif8_c8_kv_quant) -> None:
        if self.sparse_kv_offload_config.enabled and (self.uses_packed_sfa_main_cache or is_hif8_c8_kv_quant):
            raise NotImplementedError(
                "Sparse KV offload does not support SFA main-cache quantization (C8, TQ4 or HIF8). "
                "Sparse LI C8 is supported because the indexer cache remains device-resident."
            )

    @classmethod
    def _check_mooncake_c8_kv_cache_quant(cls, vllm_config: VllmConfig) -> None:
        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        if kv_transfer_config is None:
            return

        quant_config = getattr(vllm_config, "quant_config", None)
        enable_c8_quant = getattr(quant_config, "enable_c8_quant", False)
        if enable_c8_quant is not True:
            return

        from vllm_ascend.utils import is_gqa_backend, uses_mooncake_connector

        if not is_gqa_backend(vllm_config):
            return

        if not uses_mooncake_connector(kv_transfer_config):
            return

        raise ValueError(
            "MooncakeConnector does not support C8 KV cache quantization on GQA models. "
            "The producer keeps KV cache in bf16 while the consumer allocates int8 KV cache, so raw "
            "Mooncake transfer would reinterpret bf16 bytes as int8. Please disable C8 KV cache quantization "
            "or use MooncakeLayerwiseConnector, which quantizes KV cache before transfer."
        )

    def _check_mix_placement(self):
        if self.mix_placement:
            if self.enable_shared_expert_dp or self.multistream_overlap_shared_expert:
                raise ValueError("Mix placement is not supported with shared expert DP or multistream overlap.")

    @staticmethod
    def _has_per_layer_swiglu_limit(vllm_config: VllmConfig) -> bool:
        draft_model_config = getattr(vllm_config.speculative_config, "draft_model_config", None)
        for model_config in (vllm_config.model_config, draft_model_config):
            if any(getattr(getattr(model_config, "hf_text_config", None), "expert_swiglu_limit_list", None) or ()):
                return True
        return False

    @staticmethod
    def _is_megamoe_supported_by_config(vllm_config: VllmConfig) -> bool:
        """Unified MegaMoe config eligibility check for A3 and A5.

        The A3 and A5 MegaMoe operators are converging on the same supported
        ranges, so this check intentionally uses one set of bounds for both
        platforms. Where the operators currently differ, the stricter bound is
        applied and the per-platform actuals are documented inline.
        """
        # Guard against early-init phases where model_config is still None
        # (derive_and_validate may run before it is populated; other validators
        # in it check for None as well). Dense models need no extra guard here:
        # a non-MiniMax config without moe_intermediate_size is rejected below,
        # and the MiniMax family has no dense variants.
        model_config = vllm_config.model_config
        if model_config is None:
            return False
        model_architectures = getattr(model_config, "architectures", None) or []
        # MiniMax-family configs (MiniMaxM2/M3/...) have no moe_intermediate_size
        # field; their intermediate_size IS the MoE expert FFN width (the dense
        # layers use a separate dense_intermediate_size field). For every other
        # family intermediate_size carries dense-FFN semantics and must NOT be
        # used as a fallback, so this quirk is gated on the architecture.
        is_minimax = any(architecture.startswith("MiniMaxM") for architecture in model_architectures)
        hf_text_config = model_config.hf_text_config

        # Latent-MoE models (e.g. Kimi K3) project the residual stream before the
        # routed FFN and expose the expert width as routed_expert_hidden_size;
        # other models simply don't have that field and fall through.
        hidden_size = getattr(hf_text_config, "routed_expert_hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(hf_text_config, "hidden_size", None)
        if hidden_size is None and hasattr(model_config, "get_hidden_size"):
            hidden_size = model_config.get_hidden_size()
        if hidden_size is None:
            return False
        # hidden must be in [1024, 8192] and aligned to 512.
        # Actual operator bounds: A3 requires %512 == 0; the A5 operator only
        # requires %64 == 0. The unified %512 check is the intersection of both
        # and stays valid on every platform.
        hidden_size = int(hidden_size)
        if hidden_size < 1024 or hidden_size > 8192 or hidden_size % 512 != 0:
            logger.warning(
                "MegaMoe requires hidden_size in [1024, 8192] aligned to 512; got %s.",
                hidden_size,
            )
            return False

        # MiniMax-family quirk (see the is_minimax comment above): fall back to
        # intermediate_size, which for MiniMax configs is the MoE expert width.
        moe_intermediate_size = getattr(hf_text_config, "moe_intermediate_size", None)
        if moe_intermediate_size is None and is_minimax:
            moe_intermediate_size = getattr(hf_text_config, "intermediate_size", None)
        if moe_intermediate_size is None:
            return False
        # intermediate_hidden (the post-activation intermediate width) must be in
        # [256, 4096] and aligned to 128.
        # Actual operator bounds: A5 supports [256, 4096] aligned to 128; the A3
        # operator only supports [512, 3072] aligned to 256. The unified A5-style
        # bound is kept here; tighten per-platform if A3 rejects a passing model.
        moe_intermediate_size = int(moe_intermediate_size)
        if not (256 <= moe_intermediate_size <= 4096) or moe_intermediate_size % 128 != 0:
            logger.warning(
                "MegaMoe requires moe_intermediate_size in [256, 4096] aligned to 128; got %s.",
                moe_intermediate_size,
            )
            return False

        # num_experts must divide evenly across the EP group (required by both
        # the A3 and A5 operators; MegaMoe assumes an equal per-rank expert
        # count for its symmetric-memory dispatch layout).
        ep_world_size = (
            vllm_config.parallel_config.world_size_across_dp // vllm_config.parallel_config.pipeline_parallel_size
        )
        if ep_world_size < 2:
            return False
        if int(vllm_config.model_config.get_num_experts()) % ep_world_size != 0:
            logger.warning(
                "MegaMoe requires num_experts divisible by ep_world_size (%s).",
                ep_world_size,
            )
            return False

        # num_top_k must be in [1, 16].
        # Actual operator bounds: A3 supports [1, 16]; the A5 operator supports
        # [1, 32]. The unified [1, 16] bound is the intersection of both and
        # stays valid on every platform.
        # Field-name chain covers model config variations: Kimi K3 uses
        # num_experts_per_token, most models num_experts_per_tok, older
        # configs top_k_experts.
        num_top_k = getattr(
            hf_text_config,
            "num_experts_per_tok",
            getattr(hf_text_config, "num_experts_per_token", getattr(hf_text_config, "top_k_experts", 1)),
        )
        # The getattr chain only falls back on *missing* attributes; a field
        # explicitly set to null in the HF config resolves to None and would
        # crash int(num_top_k) below.
        if num_top_k is None:
            num_top_k = 1
        if not (1 <= int(num_top_k) <= 16):
            logger.warning(
                "MegaMoe requires num_top_k in [1, 16]; got %s.",
                num_top_k,
            )
            return False

        quant_type = getattr(hf_text_config, "moe_quantize", getattr(hf_text_config, "quantize", None))
        if quant_type is None:
            return True
        quant_name = str(getattr(quant_type, "name", quant_type)).lower()
        supported_quant_names = {
            "w8a8",
            "w4a8",
            "w8a8_dynamic",
            "w4a8_dynamic",
            "quanttype.w8a8",
            "quanttype.w4a8",
        }
        return quant_name in supported_quant_names

    @staticmethod
    def _materialize_dump_config_to_file(dump_config: dict[str, Any]) -> str:
        dump_config_dir = os.path.join(os.getcwd(), ".vllm_ascend", "msprobe")
        os.makedirs(dump_config_dir, exist_ok=True)
        dump_config_file_path = os.path.join(dump_config_dir, "msprobe_dump_config.json")
        with open(dump_config_file_path, "w", encoding="utf-8") as file:
            json.dump(dump_config, file, ensure_ascii=False, indent=2)
        logger.info("Materialized additional_config.dump_config to file: %s", dump_config_file_path)
        return dump_config_file_path

    @classmethod
    def _resolve_dump_config_path(cls, additional_config: dict[str, Any]) -> str | None:
        dump_config_path = additional_config.get("dump_config_path")
        dump_config = additional_config.get("dump_config")
        if dump_config_path is not None and dump_config is not None:
            raise ValueError(
                "Only one of additional_config.dump_config_path or additional_config.dump_config can be set."
            )
        if dump_config is not None:
            if not isinstance(dump_config, dict):
                raise ValueError(f"additional_config.dump_config must be a dict, got {type(dump_config).__name__}.")
            return cls._materialize_dump_config_to_file(dump_config)
        if dump_config_path is not None and not isinstance(dump_config_path, str):
            raise ValueError(
                f"additional_config.dump_config_path must be a string, got {type(dump_config_path).__name__}."
            )
        return dump_config_path

    @staticmethod
    def _has_sparse_li_layer_config(quant_config: Any) -> bool:
        quant_description = getattr(quant_config, "quant_description", None)
        if not isinstance(quant_description, dict):
            return False
        quant_suffixes = (".indexer.quant_type", ".indexer.wq_b.weight")
        return any(isinstance(key, str) and key.endswith(quant_suffixes) for key in quant_description)

    @classmethod
    def _parse_sparse_li_layers_from_quant_config(
        cls, quant_config: Any, valid_quant_types: tuple[str, ...]
    ) -> tuple[set[int], set[str]]:
        """Prefer explicit indexer cache types over projection-type fallback."""
        quant_description = getattr(quant_config, "quant_description", None)
        if not isinstance(quant_description, dict):
            return set(), set()

        QUANT_SUFFIXES = (".indexer.quant_type", ".indexer.wq_b.weight")

        layer_ids: set[int] = set()
        layer_names: set[str] = set()
        from vllm.model_executor.models.utils import extract_layer_index

        for key, value in quant_description.items():
            if not isinstance(key, str):
                continue
            matched_suffix = next((s for s in QUANT_SUFFIXES if key.endswith(s)), None)
            if matched_suffix is None:
                continue
            layer_name = key[: -len(matched_suffix)].rstrip(".")
            if not layer_name:
                continue
            # A projection's quantization does not override an explicit
            # indexer cache rollback, such as quant_type="FLOAT".
            if (
                get_current_hardware_profile().supports(HardwareCapability.NATIVE_INT8_SPARSE)
                and matched_suffix == ".indexer.wq_b.weight"
                and f"{layer_name}.indexer.quant_type" in quant_description
            ):
                continue
            if value not in valid_quant_types:
                continue
            layer_names.add(layer_name)
            layer_ids.add(extract_layer_index(layer_name))
        return layer_ids, layer_names

    @staticmethod
    def _is_sparse_li_layer(
        layer_name: str | None,
        enable_flag: bool,
        filter_enabled: bool,
        layer_names: set[str],
        layer_ids: set[int],
    ) -> bool:
        if not enable_flag:
            return False
        if not filter_enabled:
            return True
        if layer_name is None:
            return False

        normalized_layer_name = layer_name.rstrip(".")
        if any(
            normalized_layer_name == candidate or normalized_layer_name.startswith(f"{candidate}.")
            for candidate in layer_names
        ):
            return True
        from vllm.model_executor.models.utils import extract_layer_index

        ids = {extract_layer_index(normalized_layer_name)}
        return any(layer_id in layer_ids for layer_id in ids)

    def is_sparse_li_c8_layer(self, layer_name: str | None) -> bool:
        return self._is_sparse_li_layer(
            layer_name,
            self.enable_sparse_li_c8,
            self._sparse_li_layer_filter_enabled,
            self._sparse_li_c8_layer_names,
            self._sparse_li_c8_layer_ids,
        )

    def is_sparse_li_c4_layer(self, layer_name: str | None) -> bool:
        return self._is_sparse_li_layer(
            layer_name,
            self.enable_sparse_li_c4,
            self._sparse_li_layer_filter_enabled,
            self._sparse_li_c4_layer_names,
            self._sparse_li_c4_layer_ids,
        )

    @staticmethod
    def _get_compile_ranges(compilation_config):
        return compilation_config.compile_ranges_endpoints or []

    @staticmethod
    def _set_compile_ranges(compilation_config, value):
        compilation_config.compile_ranges_endpoints = value

    def update_compile_ranges_split_points(self):
        return

    def get_mc2_comm_alg(self) -> str:
        from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

        # When A3 and comm_alg == "fullmesh", dispatch/combine op need pass in "fullmesh_v1" instead of "fullmesh"
        # TODO(zzzzwwjj): Remove it when op's param is uniformed between A2/A3/A5.
        if self.mc2_comm_alg == "fullmesh" and get_current_hardware_profile().supports(
            HardwareCapability.MC2_FULLMESH_V2_COMM
        ):
            return "fullmesh_v1"
        return self.mc2_comm_alg


@config
class FinegrainedTPConfig:
    """Configuration Object for ``additional_config["finegrained_tp_config"]``.

    Migrated to ``@config`` (pydantic dataclass). Integer fields get lax coercion
    ('2'→2). vllm_config-dependent preconditions (TP/eager/kv_consumer/is_moe/
    data_parallel divisibility) are validated in ``_validate_preconditions()``,
    a plain method invoked explicitly by ``init_ascend_config`` (Plan B:
    business validation stays out of pydantic). ``vllm_config`` is no longer a
    member field.
    """

    oproj_tensor_parallel_size: int = 1
    lmhead_tensor_parallel_size: int = 1
    embedding_tensor_parallel_size: int = 1
    mlp_tensor_parallel_size: int = 1
    shared_expert_tensor_parallel_size: int = 1
    # DP-axis projection TP, adapted from upstream PR20574. 0/1 both disable.
    qkv_iproj_tensor_parallel_size: int = 1
    gproj_tensor_parallel_size: int = 1

    def requires_graph(self, vllm_config: Any) -> bool:
        # Kimi's projection pipeline uses graph-aligned owner capacities.
        # GLM QKV TP pads explicitly and also supports eager execution.
        from vllm_ascend.utils import model_uses_kimi_kda

        return (
            self.oproj_tensor_parallel_size > 1
            or self.mlp_tensor_parallel_size > 1
            or self.shared_expert_tensor_parallel_size > 1
            or self.gproj_tensor_parallel_size > 1
            or (self.qkv_iproj_tensor_parallel_size > 1 and model_uses_kimi_kda(vllm_config.model_config))
        )

    @model_validator(mode="after")
    def _validate_sizes(self):
        size_fields = (
            "oproj_tensor_parallel_size",
            "lmhead_tensor_parallel_size",
            "embedding_tensor_parallel_size",
            "mlp_tensor_parallel_size",
            "shared_expert_tensor_parallel_size",
            "qkv_iproj_tensor_parallel_size",
            "gproj_tensor_parallel_size",
        )
        for field_name in size_fields:
            value = getattr(self, field_name)
            if value < 0:
                raise ValueError(f"finegrained_tp_config.{field_name} must be non-negative, got {value}")
        return self

    def _validate_preconditions(self, vllm_config: Any):
        # Local import to avoid a circular import during platform resolution.
        from vllm.config.compilation import CUDAGraphMode

        vc = vllm_config
        enabled_configs = []
        from vllm_ascend.utils import model_uses_kimi_kda

        if self.gproj_tensor_parallel_size > 1 and getattr(vc.model_config.hf_config, "model_type", None) != "kimi_k31":
            raise ValueError("gproj_tensor_parallel_size > 1 is supported only on Kimi K3.1 Pro.")

        kimi_kda_qkv_iproj_tp = self.qkv_iproj_tensor_parallel_size > 1 and model_uses_kimi_kda(vc.model_config)
        kimi_projection_tp = self.gproj_tensor_parallel_size > 1 or kimi_kda_qkv_iproj_tp
        shared_tp = self.shared_expert_tensor_parallel_size > 1
        if self.qkv_iproj_tensor_parallel_size > 1:
            parallel = vc.parallel_config
            if (
                parallel.tensor_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
                or parallel.pipeline_parallel_size != 1
            ):
                raise ValueError("QKV input projection TP requires TP=1, PCP=1 and PP=1.")
            if vc.kv_transfer_config is None or not vc.kv_transfer_config.is_kv_consumer:
                raise ValueError("QKV input projection TP is supported only on a PD decode node.")
            text_config = vc.model_config.hf_text_config
            if getattr(text_config, "model_type", None) in ("glm5_next", "glm5_next_text"):
                if text_config.linear_num_heads % self.qkv_iproj_tensor_parallel_size:
                    raise ValueError("qkv_iproj_tensor_parallel_size must divide the KDA head count.")
            elif vc.model_config.hf_config.model_type != "kimi_k31":
                raise ValueError("QKV input projection TP currently supports GLM-5.3-Flash and Kimi-K3.1 only.")
            enabled_configs.append(f"qkv_iproj_tensor_parallel_size={self.qkv_iproj_tensor_parallel_size}")
        if kimi_projection_tp or shared_tp:
            parallel = vc.parallel_config
            if (
                parallel.tensor_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
                or parallel.decode_context_parallel_size != 1
                or parallel.pipeline_parallel_size != 1
            ):
                raise ValueError("Projection/shared-expert fine-grained TP requires TP=PCP=DCP=PP=1.")
        if shared_tp:
            text_config = getattr(vc.model_config, "hf_text_config", None)
            if (
                getattr(text_config, "model_type", None) == "qwen3_moe"
                and getattr(text_config, "shared_expert_intermediate_size", 0) <= 0
            ):
                raise ValueError("shared_expert_tensor_parallel_size > 1 requires a model with shared experts.")
            if (vc.additional_config or {}).get("enable_shared_expert_dp", False):
                raise ValueError(
                    "Shared-expert fine-grained TP cannot replicate shared weights with enable_shared_expert_dp."
                )
            if vc.lora_config is not None:
                raise ValueError("Shared-expert fine-grained TP does not support LoRA.")
            enabled_configs.append(f"shared_expert_tensor_parallel_size={self.shared_expert_tensor_parallel_size}")
        if self.gproj_tensor_parallel_size > 1:
            enabled_configs.append(f"gproj_tensor_parallel_size={self.gproj_tensor_parallel_size}")
        if self.oproj_tensor_parallel_size > 1 or self.mlp_tensor_parallel_size > 1 or kimi_projection_tp or shared_tp:
            # o_proj's _forward_o_proj reshape misaligns under tp > 1; mlp is untested there.
            if not (kimi_projection_tp or shared_tp) and vc.parallel_config.tensor_parallel_size > 1:
                raise AssertionError(
                    "oproj_tensor_parallel_size / mlp_tensor_parallel_size currently "
                    "require tensor_parallel_size == 1, got "
                    f"{vc.parallel_config.tensor_parallel_size}."
                )
            # Graph dispatch is the only lane that aligns DP token counts (eager keeps per-rank counts).
            if vc.compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
                raise AssertionError(
                    "Fine-grained TP for Kimi KDA QKV input, Kimi output gates, attention output projections, "
                    "dense MLP, or shared experts is only supported in graph mode."
                )
            if vc.kv_transfer_config is None or not vc.kv_transfer_config.is_kv_consumer:
                raise AssertionError("The selected graph-only fine-grained TP settings require a PD decode node.")
            # PCP's dispatch recomputes num_tokens per rank, breaking the group-uniform step size.
            if not (kimi_projection_tp or shared_tp) and vc.parallel_config.prefill_context_parallel_size > 1:
                raise AssertionError(
                    "oproj_tensor_parallel_size / mlp_tensor_parallel_size are not supported "
                    "with prefill_context_parallel_size > 1."
                )
            # decode_query_len mirrors _get_default_max_cudagraph_capture_size in platform.py.
            decode_query_len = 1
            speculative_config = vc.speculative_config
            if speculative_config and speculative_config.num_speculative_tokens:
                decode_query_len += speculative_config.num_speculative_tokens
            max_step = min(
                vc.scheduler_config.max_num_batched_tokens, vc.scheduler_config.max_num_seqs * decode_query_len
            )
            capture_bound = vc.compilation_config.max_cudagraph_capture_size
            # An explicit sizes list is the bound until _set_cudagraph_sizes backfills the capture max.
            if capture_bound is None:
                capture_sizes = vc.compilation_config.cudagraph_capture_sizes
                capture_bound = max(capture_sizes) if capture_sizes else None
            # A step beyond the capture bound dispatches to eager and desyncs the cross-DP collectives.
            if capture_bound is None or capture_bound < max_step:
                if kimi_projection_tp or shared_tp:
                    raise ValueError("Fine-grained TP requires graph capture capacity covering every decode step.")
                logger.warning(
                    "Disabling oproj_tensor_parallel_size=%d and mlp_tensor_parallel_size=%d: "
                    "the largest cudagraph capture size (%s) does not cover the largest "
                    "possible step (%d tokens); an oversized step would dispatch to eager "
                    "and hang the cross-DP HCCL collectives. Raise max_cudagraph_capture_size "
                    "to re-enable them.",
                    self.oproj_tensor_parallel_size,
                    self.mlp_tensor_parallel_size,
                    str(capture_bound),
                    max_step,
                )
                self.oproj_tensor_parallel_size = 1
                self.mlp_tensor_parallel_size = 1
            else:
                if self.oproj_tensor_parallel_size > 1:
                    enabled_configs.append(f"oproj_tensor_parallel_size={self.oproj_tensor_parallel_size}")
                if self.mlp_tensor_parallel_size > 1:
                    enabled_configs.append(f"mlp_tensor_parallel_size={self.mlp_tensor_parallel_size}")
        if self.lmhead_tensor_parallel_size > 1:
            enabled_configs.append(f"lmhead_tensor_parallel_size={self.lmhead_tensor_parallel_size}")
        if self.embedding_tensor_parallel_size > 1:
            enabled_configs.append(f"embedding_tensor_parallel_size={self.embedding_tensor_parallel_size}")
        module_tp_sizes = [
            self.oproj_tensor_parallel_size,
            self.lmhead_tensor_parallel_size,
            self.embedding_tensor_parallel_size,
            self.mlp_tensor_parallel_size,
            self.shared_expert_tensor_parallel_size,
            self.qkv_iproj_tensor_parallel_size,
            self.gproj_tensor_parallel_size,
        ]
        if any(size > 1 for size in module_tp_sizes) and vc.parallel_config.pipeline_parallel_size > 1:
            raise ValueError(
                "finegrained_tp_config is not supported with pipeline_parallel_size > 1. "
                "Set pipeline_parallel_size to 1 or disable fine-grained TP."
            )
        for module_tp_size in module_tp_sizes:
            # If it is a dense model, then expert parallel is not needed,
            # and data parallel is also not needed. If the data parallel size is set
            # to greater than 1 in the model launch configuration, its value will be changed to 1 later.
            # This will cause an issue when finegrained tp is enabled, as it
            # cannot be split into the data parallel communication group, leading to an error.
            if module_tp_size > 1 and not vc.model_config.is_moe:
                raise AssertionError("The finegrained tp sizes can be enabled only for MOE models.")
            if module_tp_size > 1 and vc.parallel_config.data_parallel_size % module_tp_size != 0:
                raise AssertionError("finegrained tp sizes must divide by data_parallel_size.")
        if any(size > 1 for size in module_tp_sizes) and enabled_configs:
            logger.info("finegrained_tp_config enabled: %s", ", ".join(enabled_configs))


@config
class XliteGraphConfig:
    """Configuration Object for ``additional_config["xlite_graph_config"]``.

    Migrated to ``@config`` (pydantic dataclass). The vllm_config-dependent
    preconditions (speculative decoding / pipeline parallelism / cache block
    size) are validated in ``_validate_preconditions()``, a plain method
    invoked explicitly by ``init_ascend_config`` (Plan B: business validation
    stays out of pydantic). ``vllm_config`` is no longer a member field.
    """

    enabled: bool = False
    full_mode: bool = False

    def _validate_preconditions(self, vllm_config: VllmConfig):
        if not self.enabled:
            return

        if spec := vllm_config.speculative_config:
            xlite_supports = ("mtp", "eagle3", "extract_hidden_states", "dflash", "dspark", "draft_model")
            logger.info_once(
                "xlite graph supports speculative methods: %s; current: %s.", ", ".join(xlite_supports), spec.method
            )
            if (meth := str(spec.method)) not in xlite_supports:
                raise RuntimeError(
                    f"xlite does not support speculative method {meth!r}; supported: {', '.join(xlite_supports)}."
                )
            if meth == "draft_model":
                logger.warning_once("xlite graph may not be compatible with SpecDecode using draft_model.")
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise RuntimeError(
                "xlite graph is not compatible with pipeline parallelism. Please set pipeline_parallel_size to 1."
            )
        if vllm_config.cache_config.block_size != 128:
            logger.warning_once(
                "Current cache block size may not be optimal for xlite graph mode: current=%d, recommended=128.",
                vllm_config.cache_config.block_size,
            )


@config
class BatchJobSchedConfig:
    """Configuration for batch-job-aware scheduler.

    Migrated to ``@config`` (pydantic dataclass). Range checks moved to an
    ``after`` model_validator.
    """

    enabled: bool = False
    max_jobs: int = 20
    reserve_margin_blocks: int = 2
    reserve_max_blocks: int = 8
    low_available_tokens_threshold: int = 4096
    short_decode_token_threshold: int = 32

    @model_validator(mode="after")
    def _validate(self):
        if self.max_jobs < 0:
            raise ValueError(f"batch_job_sched_config.max_jobs must be non-negative, got {self.max_jobs}")
        if self.reserve_margin_blocks < 0:
            raise ValueError(
                f"batch_job_sched_config.reserve_margin_blocks must be non-negative, got {self.reserve_margin_blocks}"
            )
        if self.reserve_max_blocks <= 0:
            raise ValueError(
                f"batch_job_sched_config.reserve_max_blocks must be positive, got {self.reserve_max_blocks}"
            )
        if self.low_available_tokens_threshold <= 0:
            raise ValueError(
                f"batch_job_sched_config.low_available_tokens_threshold must be positive, "
                f"got {self.low_available_tokens_threshold}"
            )
        if self.short_decode_token_threshold <= 0:
            raise ValueError(
                f"batch_job_sched_config.short_decode_token_threshold must be positive, "
                f"got {self.short_decode_token_threshold}"
            )
        return self


@config
class ShortRequestFirstConfig:
    """Configuration object for ``additional_config["scheduler_config"]["short_request_first_config"]``.

    Migrated to ``@config`` (pydantic dataclass). Unknown-key detection is now
    handled by ``extra="forbid"`` (replaces the hand-written ``unknown`` set
    check); range checks moved to an ``after`` model_validator.
    """

    enabled: bool = False
    threshold: int = 256
    long_max_wait_ms: float = 0.0
    short_queue_policy: Literal["fcfs", "sjf"] = "fcfs"

    @model_validator(mode="after")
    def _validate_config(self):
        if self.threshold < 0:
            raise ValueError(f"short_request_first_config.threshold must be a non-negative int; got {self.threshold}")
        if self.long_max_wait_ms < 0:
            raise ValueError(f"short_request_first_config.long_max_wait_ms must be >= 0; got {self.long_max_wait_ms}")
        return self


@config
class DyntraLBConfig:
    """Configuration object for ``scheduler_config.dyntra_lb_config``."""

    enabled: bool = False
    enable_diagnostics: bool = False
    mode: str = "dynamic"
    start_step: int = 250
    end_step: int = -1
    bubble_threshold: float = 5.0
    long_req_block_threshold: int = 700
    dynamic_max_step: int = 256

    _valid_modes: ClassVar[set[str]] = {"static", "dynamic"}

    @model_validator(mode="after")
    def _validate_config(self) -> DyntraLBConfig:
        if self.mode not in self._valid_modes:
            raise ValueError(f"dyntra_lb_config.mode must be one of {sorted(self._valid_modes)}, got {self.mode!r}.")
        if self.start_step < 0:
            raise ValueError(f"dyntra_lb_config.start_step must be >= 0, got {self.start_step}.")
        if self.end_step < -1:
            raise ValueError(f"dyntra_lb_config.end_step must be -1 or >= 0, got {self.end_step}.")
        if self.end_step != -1 and self.end_step <= self.start_step:
            raise ValueError(
                "dyntra_lb_config.end_step must be greater than start_step when it is set, "
                f"got start_step={self.start_step}, end_step={self.end_step}."
            )
        if self.bubble_threshold <= 0:
            raise ValueError(f"dyntra_lb_config.bubble_threshold must be > 0, got {self.bubble_threshold}.")
        if self.long_req_block_threshold <= 0:
            raise ValueError(
                f"dyntra_lb_config.long_req_block_threshold must be > 0, got {self.long_req_block_threshold}."
            )
        if self.dynamic_max_step <= 0:
            raise ValueError(f"dyntra_lb_config.dynamic_max_step must be > 0, got {self.dynamic_max_step}.")
        return self


@config
class SchedulerConfig:
    """Configuration object for ``additional_config["scheduler_config"]``.

    Migrated to ``@config`` (pydantic dataclass). ``from_additional_config``
    resolves the precedence (nested scheduler_config > top-level legacy >
    default), preserving the original deprecation warnings, and then constructs
    this class from final configuration values. Sub-configs
    (ShortRequestFirstConfig / BatchJobSchedConfig) are
    typed fields that pydantic coerces from nested dicts.
    """

    enable_balance_scheduling: bool = False
    recompute_scheduler_enable: bool = False
    decoder_append_prefill_enable: bool = False
    short_request_first_config: ShortRequestFirstConfig = dataclasses.field(default_factory=ShortRequestFirstConfig)
    batch_job_sched_config: BatchJobSchedConfig = dataclasses.field(default_factory=BatchJobSchedConfig)
    dyntra_lb_config: DyntraLBConfig = dataclasses.field(default_factory=DyntraLBConfig)

    @classmethod
    def from_additional_config(cls, additional_config: dict[str, Any]) -> SchedulerConfig:
        """Resolve legacy fallbacks and construct the final config."""
        scheduler_config = additional_config.get("scheduler_config")
        if scheduler_config is None:
            scheduler_config = {}
        elif not isinstance(scheduler_config, dict):
            raise ValueError(
                f"additional_config.scheduler_config must be a dict, got {type(scheduler_config).__name__}."
            )

        def _resolve(config_key: str, default: Any) -> Any:
            if config_key in scheduler_config:
                if config_key in additional_config:
                    logger.warning_once(
                        "additional_config.%s is deprecated and ignored because "
                        "additional_config.scheduler_config.%s is set.",
                        config_key,
                        config_key,
                    )
                return scheduler_config[config_key]
            if config_key in additional_config:
                logger.warning_once(
                    "additional_config.%s is deprecated; use additional_config.scheduler_config.%s instead.",
                    config_key,
                    config_key,
                )
                return additional_config[config_key]
            return default

        resolved = {
            # Balance scheduling is configured only through additional_config;
            # the legacy environment fallback has been removed.
            "enable_balance_scheduling": _resolve("enable_balance_scheduling", False),
            "recompute_scheduler_enable": _resolve("recompute_scheduler_enable", False),
            # Let pydantic coerce the resolved dicts into typed sub-configs.
            "short_request_first_config": _resolve("short_request_first_config", {}),
            "batch_job_sched_config": _resolve("batch_job_sched_config", {}),
            "dyntra_lb_config": scheduler_config.get("dyntra_lb_config", {}),
        }
        # Forward nested unknown keys to pydantic so extra="forbid" reports
        # typos instead of the resolver silently dropping them.
        resolved.update({key: value for key, value in scheduler_config.items() if key not in resolved})
        return cls(**resolved)  # type: ignore[arg-type]

    @model_validator(mode="after")
    def _warn_balance_scheduling_deprecated(self) -> SchedulerConfig:
        if self.enable_balance_scheduling:
            logger.warning_once(
                "Balance scheduling (scheduler_config.enable_balance_scheduling) is deprecated as of "
                "vLLM Ascend v0.33.0 and will be removed in a future release. "
                "It remains active while enabled. Set "
                "additional_config.scheduler_config.enable_balance_scheduling=false (the default) "
                "to use the normal scheduler path. See "
                "https://github.com/vllm-project/vllm-ascend/issues/23229 for the sunset plan "
                "and to share workloads that still require the global admission gate."
            )
        return self


@config
class SparseKVOffloadConfig:
    """
    Configuration for the Sparse KV cache offloading.
    """

    enabled: bool = False
    # -1 resolves to (1 + num_speculative_tokens) * 2048.
    topk_buffer_size: int = -1
    dram_size_per_dp_GB: int = 110
    keep_device_kv_cache: bool = False
    # Base TCP port of the MemFabric shared offload store. The data parallel
    # group ``i`` binds ``store_port_base + i``. Independent services that share
    # a network namespace must use distinct bases.
    store_port_base: int = 8500
    topk: int = dataclasses.field(default=0, init=False)
    use_fused_overlap: bool = False

    @property
    def use_fused_copy_sfa(self) -> bool:
        """Use fused LIM + Copy-SFA unless the overlap operator is selected."""
        return self.enabled and not self.use_fused_overlap

    @model_validator(mode="after")
    def _validate_values(self):
        if self.topk_buffer_size != -1 and self.topk_buffer_size <= 0:
            raise ValueError("sparse_kv_offload_config.topk_buffer_size must be -1 or positive")
        if self.dram_size_per_dp_GB <= 0:
            raise ValueError("sparse_kv_offload_config.dram_size_per_dp_GB must be positive")
        if not 1 <= self.store_port_base <= 65535:
            raise ValueError("sparse_kv_offload_config.store_port_base must be a valid TCP port")
        return self

    @classmethod
    def from_additional_config(cls, vllm_config: VllmConfig, user_config: Any) -> SparseKVOffloadConfig:
        if not isinstance(user_config, dict):
            raise ValueError(
                f"additional_config.sparse_kv_offload_config must be a dict, got {type(user_config).__name__}."
            )
        config = cls(**user_config)  # type: ignore[call-arg]
        if config.topk_buffer_size == -1:
            speculative = getattr(vllm_config, "speculative_config", None)
            num_speculative_tokens = speculative.num_speculative_tokens if speculative is not None else 0
            config.topk_buffer_size = (1 + num_speculative_tokens) * 2048
        config._validate_preconditions(vllm_config)
        return config

    def _validate_preconditions(self, vllm_config: VllmConfig) -> None:
        if not self.enabled:
            return

        logger.warning_once(
            "Sparse KV offload (additional_config.sparse_kv_offload_config) is deprecated and "
            "will be removed in the next vLLM Ascend release. Please migrate to HiSparse "
            "(hisparse_config in --attention-config with the HiSparseConnector)."
        )

        if is_950():
            raise ValueError("Sparse KV offload is not supported on 950PR&950DT Products")

        kv_transfer_config = vllm_config.kv_transfer_config
        if kv_transfer_config is not None and kv_transfer_config.has_connector("PreemptOffloadConnector"):
            raise ValueError("Sparse KV offload cannot be combined with PreemptOffloadConnector")

        if hasattr(vllm_config.model_config.hf_text_config, "compress_ratios"):
            raise ValueError("Sparse KV offload don't support compress now.")
        if not hasattr(vllm_config.model_config.hf_text_config, "index_topk"):
            raise ValueError("Sparse KV offload only support sparse attention model.")
        parallel_config = vllm_config.parallel_config
        if parallel_config.prefill_context_parallel_size * parallel_config.decode_context_parallel_size > 1:
            raise ValueError("Sparse KV offload don't support context parallel now.")
        if parallel_config.pipeline_parallel_size > 1:
            raise ValueError("Sparse KV offload don't support pipeline parallel now.")
        if self.keep_device_kv_cache:
            logger.warning_once(
                "Init sparse KV offload with keep_device_kv_cache enabled, "
                "in this case we will still allocate device kv cache "
                "and can not improve sequence length or batch_size. "
                "You should only use it for debugging in PD colocate scenario."
            )
        else:
            if vllm_config.kv_transfer_config is None or not vllm_config.kv_transfer_config.is_kv_consumer:
                raise AssertionError(
                    "Sparse KV offload is only supported in PD disaggregate scenario "
                    "and can only be used in D node. For debugging in PD colocate scenario, "
                    "you can enable keep_device_kv_cache."
                )
        self.topk = vllm_config.model_config.hf_text_config.index_topk
        if self.topk_buffer_size < self.topk:
            raise ValueError(
                "sparse_kv_offload_config.topk_buffer_size must be >= topk, "
                f"got topk_buffer_size={self.topk_buffer_size}, topk={self.topk}"
            )


_ASCEND_CONFIG: AscendConfig | None = None
# Identity key for the singleton cache: the vllm_config that initialized it.
# Private module state (not a field on AscendConfig) — replaces the former
# ``getattr(_ASCEND_CONFIG, "vllm_config", None) is vllm_config`` check, now
# that vllm_config is no longer a member of AscendConfig.
_INIT_VLLM_CONFIG: Any = None
# Marks synchronous draft construction/loading for validation and config publication.
# Nested scopes restore their caller's marker, including on failure.
_DRAFT_CONFIG_CONTEXT: ContextVar[bool] = ContextVar("ascend_draft_config", default=False)


def is_draft_config_context() -> bool:
    return _DRAFT_CONFIG_CONTEXT.get()


@contextmanager
def draft_config_context() -> Iterator[None]:
    """Identify draft reconstruction without changing configuration values."""
    token = _DRAFT_CONFIG_CONTEXT.set(True)
    try:
        yield
    finally:
        _DRAFT_CONFIG_CONTEXT.reset(token)


def _is_ascend_config_initialized(config: AscendConfig | None) -> bool:
    """Check whether a config object has essential initialized fields.

    Some unit tests monkeypatch ``AscendConfig.__init__`` to bypass heavy
    initialization. In that case, the singleton cache can be polluted with a
    partially initialized instance. This guard prevents reusing such instances
    across tests.
    """
    if config is None:
        return False
    return hasattr(config, "ascend_compilation_config") and hasattr(config, "eplb_config")


def init_ascend_config(vllm_config: VllmConfig) -> AscendConfig:
    from vllm_ascend.platform import apply_ascend_breakable_cudagraph_allowlist

    apply_ascend_breakable_cudagraph_allowlist()

    # The P/D ratio calculation needs valid transfer sizes. Check the local
    # TP and DP settings even when this VllmConfig has a cached AscendConfig.
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        from vllm_ascend.utils import check_kv_extra_config

        check_kv_extra_config(vllm_config)

    additional_config = vllm_config.additional_config if vllm_config.additional_config is not None else {}
    offload_options = additional_config.get("expert_offload_config")
    if "dspark_expert_pool" in additional_config or (
        isinstance(offload_options, dict) and "dspark_expert_pool" in offload_options
    ):
        raise ValueError(
            "dspark_expert_pool configuration has been replaced by "
            "expert_offload_config.protected_positions and "
            "expert_offload_config.suffix_experts; set both fields to enable expert-pool routing"
        )
    # Upstream EngineArgs injects --gdn-prefill-backend / --kda-prefill-backend
    # into additional_config. The generic GDN/KDA model layers consume them
    # (qwen_gdn_linear_attn / kimi_gdn_linear_attn), but on non-CUDA platforms
    # only the triton path is available: the FLA Triton kernels run on Ascend
    # via triton-ascend (the CUDA triton package is replaced in Ascend images).
    # CUDA-only values (flashinfer/cutedsl for GDN, flashkda for KDA) have no
    # kernel on Ascend. Strip the keys here so extra="forbid" does not reject
    # them as typos, and warn only when the user requested an unsupported value.
    _TRITON_COMPATIBLE_VALUES = ("auto", "triton")
    for _prefill_key in ("gdn_prefill_backend", "kda_prefill_backend"):
        _prefill_value = additional_config.get(_prefill_key)
        if _prefill_value is not None and str(_prefill_value).strip().lower() not in _TRITON_COMPATIBLE_VALUES:
            logger.warning_once(
                "Ascend does not support %s=%r; only the 'triton' value is "
                "available on Ascend for GDN/KDA prefill (FLA kernels run via "
                "triton-ascend). The option is ignored.",
                _prefill_key,
                _prefill_value,
            )

    refresh = validate_additional_config_bool(additional_config.get("refresh", False), "additional_config.refresh")
    raw_rl_config = additional_config.get("rl_config", {})
    if isinstance(raw_rl_config, dict):
        refresh = refresh or validate_additional_config_bool(
            raw_rl_config.get("enabled", False), "additional_config.rl_config.enabled"
        )
    elif "rl_config" in additional_config:
        # Do not reuse a cached config: let AscendConfig's normal nested
        # pydantic validation report the invalid sub-config input below.
        refresh = True
    global _ASCEND_CONFIG, _INIT_VLLM_CONFIG, _MEGA_MOE_SUPPORTED
    is_draft = is_draft_config_context()
    if (
        not is_draft
        and _ASCEND_CONFIG is not None
        and not refresh
        and _is_ascend_config_initialized(_ASCEND_CONFIG)
        and _INIT_VLLM_CONFIG is vllm_config
    ):
        return _ASCEND_CONFIG

    # Pre-construct sub-configs that need precedence resolution or vllm_config.
    sched = SchedulerConfig.from_additional_config(additional_config)
    sparse_kv = SparseKVOffloadConfig.from_additional_config(
        vllm_config, additional_config.get("sparse_kv_offload_config", {})
    )
    kvpp_config = KVPPConfig.from_vllm_config(vllm_config)
    # dump_config: keep the mutual-exclusion / materialize logic as a factory
    # pre-step; the resolved path is passed as the dump_config_path field.
    dump_config_path = AscendConfig._resolve_dump_config_path(additional_config)
    # Unsupported eplb_config keys are dropped from the typed config instead of
    # being filtered in additional_config; extra="forbid" would reject them.
    eplb_config = EplbConfig.from_additional_config(additional_config.get("eplb_config", {}))

    from vllm_ascend.observability.runtime_config import (
        ADDITIONAL_CONFIG_STRIP_KEYS as _RUNTIME_CONFIG_STRIP_KEYS,
    )
    from vllm_ascend.observability.runtime_config import (
        build_runtime_config_from_additional,
    )

    runtime_boot = build_runtime_config_from_additional(additional_config)

    # Keys that must NOT flow from additional_config into AscendConfig.
    # These are stripped so that only user-configurable keys reach pydantic,
    # where extra="forbid" can reject unknown options.
    _NON_USER_INPUT_KEYS = {
        # control-flow flag (singleton/cache refresh), not a configuration field
        "refresh",
        # Upstream-injected by EngineArgs for the generic GDN/KDA prefill
        # backend selector; Ascend supports only the triton value (FLA kernels
        # run via triton-ascend), and the triton default applies either way
        # (warned above when the user requested a CUDA-only value). Strip
        # instead of letting extra="forbid" report them as typos.
        "gdn_prefill_backend",
        "kda_prefill_backend",
        # Consumed in derive_and_validate as the SP MoE switch. Not an
        # AscendConfig field, so strip it before extra="forbid" validation.
        "enable_flashcomm1",
        # injected fields (factory passes explicitly; a copy in additional_config would conflict)
        "scheduler_config",
        "sparse_kv_offload_config",
        "eplb_config",
        # Factory-injected: derived from additional_config.enable_kvpp + TP.
        "enable_kvpp",
        "kvpp_config",
        # Factory-only input: materialized by _resolve_dump_config_path and
        # replaced with the validated dump_config_path field below.
        "dump_config",
        "dump_config_path",
        *_RUNTIME_CONFIG_STRIP_KEYS,
        # Ignore the retired sequence-parallel pass flag in older configs.
        "enable_sp_by_pass",
        # pure-derived fields (derive_and_validate computes them; user input would residualize)
        # enable_sparse_li_c4 is selected by attention_config.indexer_kv_dtype
        # and the model's sparse-attention support,not additional config.
        "enable_sparse_li_c4",
        "enable_sparse_sfa_turboquant",
        "pd_tp_ratio",
        "pd_head_ratio",
        "num_head_replica",
        # private derived state (init=False, but listed for safety)
        "_sparse_li_c8_layer_ids",
        "_sparse_li_c8_layer_names",
        "_sparse_li_c4_layer_ids",
        "_sparse_li_c4_layer_names",
        "_sparse_li_layer_filter_enabled",
        # SchedulerConfig-internal top-level legacy keys (resolved internally,
        # then replaced by the typed scheduler_config passed above).
        "enable_balance_scheduling",
        "recompute_scheduler_enable",
        "short_request_first_config",
        "batch_job_sched_config",
    }
    kwargs = {k: v for k, v in additional_config.items() if k not in _NON_USER_INPUT_KEYS}
    unknown_keys = sorted(set(kwargs) - AscendConfig.__dataclass_fields__.keys())
    # vLLM-Omni shares this mapping with the platform plugin. Preserve its
    # extension keys on VllmConfig while excluding them from Ascend validation.
    if unknown_keys and importlib.util.find_spec("vllm_omni") is not None:
        logger.warning(
            "The following additional_config keys are invalid for vLLM-Ascend: %s. "
            "They may be used by vLLM-Omni or another project. "
            "Please remove them if they are not needed for your use case.",
            unknown_keys,
        )
        kwargs = {k: v for k, v in kwargs.items() if k not in unknown_keys}

    if is_deepgemm_mega_moe_requested(vllm_config):
        kwargs["enable_fused_mc2"] = 3

    new_config = AscendConfig(  # type: ignore[call-arg]
        scheduler_config=sched,
        sparse_kv_offload_config=sparse_kv,
        eplb_config=eplb_config,
        kvpp_config=kvpp_config,
        dump_config_path=dump_config_path,
        runtime_config_path=runtime_boot.path,
        runtime_config_hot_reload=runtime_boot.hot_reload,
        runtime_config=runtime_boot.runtime_config,
        **kwargs,
    )
    # Business validation (Plan B): pydantic did type/range/enum checks during
    # construction; the cross-config derivations and mutex checks that need
    # vllm_config run here, explicitly, before the instance is usable. This is
    # the single legitimate entry point — bypassing the factory leaves derived
    # fields at their sentinel defaults.
    new_config.derive_and_validate(vllm_config)
    new_config.quantized_all_reduce_config._validate_preconditions(vllm_config)
    new_config.rl_config.apply(new_config)
    new_config.finegrained_tp_config._validate_preconditions(vllm_config)
    new_config.xlite_graph_config._validate_preconditions(vllm_config)
    if is_draft:
        return new_config
    if _is_ascend_config_initialized(new_config):
        _ASCEND_CONFIG = new_config
        _INIT_VLLM_CONFIG = vllm_config
        _MEGA_MOE_SUPPORTED = new_config._megamoe_supported
        # Publish the fully validated singleton before invalidating derived
        # process caches. The next runtime read rebuilds them from new_config;
        # failed construction leaves the previous singleton/cache untouched.
        from vllm_ascend.utils import clear_enable_sp

        clear_enable_sp()
    else:
        logger.warning("Ascend config instance is not fully initialized. action: skip singleton cache update. ")
    return new_config


def clear_ascend_config():
    global _ASCEND_CONFIG, _INIT_VLLM_CONFIG
    _ASCEND_CONFIG = None
    _INIT_VLLM_CONFIG = None
    from vllm_ascend.utils import clear_enable_sp

    clear_enable_sp()


def get_ascend_config():
    global _ASCEND_CONFIG
    if _ASCEND_CONFIG is None or not _is_ascend_config_initialized(_ASCEND_CONFIG):
        raise RuntimeError("Ascend config is not initialized. Please call init_ascend_config first.")
    return _ASCEND_CONFIG
