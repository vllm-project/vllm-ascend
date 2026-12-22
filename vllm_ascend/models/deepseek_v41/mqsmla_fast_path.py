# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Capability gate for the DeepSeek-V4.1 A5 mqsmla attention TP path.

The mixed-quant sparse flash MLA (mqsmla) A5 packed-cache operator supports
any local Q-head count in ``1..64`` (64 local heads for stock attention TP1,
and sharded local Q heads such as 32/16/8 for TP2/TP4/TP8). When attention
``TP > 1`` is requested on DeepSeek-V4.1, the deployment is automatically
admitted if it satisfies the validated capability gate below, and unvalidated
combinations are rejected with an explicit configuration error.

Gate scope (all checked, failures list every unmet requirement):
  * model family is DeepSeek-V4.1;
  * the active hardware profile supports ``HardwareCapability.DSV41_PACKED_CACHE``
    (Ascend 950DT/A5 packed-cache backend);
  * ``tensor_parallel_size > 1`` cleanly divides ``num_attention_heads`` with
    ``1 <= local_q_heads <= 64``;
  * validated parallel topology: DP=1, PP=1, PCP=1, DCP=1;
  * no KV-transfer connector and no LoRA (colocated deployment only).
"""

from __future__ import annotations

from typing import Any, TypeGuard

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import is_deepseek_v41_vllm_config, resolve_target_model_config

MAX_A5_SMLA_LOCAL_Q_HEADS = 64
STOCK_LOCAL_Q_HEADS = 64
_REQUIRED_UNIT_PARALLEL_FIELDS = (
    "data_parallel_size",
    "pipeline_parallel_size",
    "prefill_context_parallel_size",
    "decode_context_parallel_size",
)


def _read_config_field(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _parallel_int(parallel_config: Any, name: str, default: int = 1) -> int:
    value = getattr(parallel_config, name, default)
    return value if _is_int(value) else default


is_dsv41_model_config = is_deepseek_v41_vllm_config


def get_local_q_heads(vllm_config: Any) -> int | None:
    model_config = resolve_target_model_config(vllm_config)
    if model_config is None:
        return None
    num_heads = None
    for attr in ("hf_text_config", "hf_config"):
        candidate = getattr(model_config, attr, None)
        if candidate is None:
            continue
        num_heads = _read_config_field(candidate, "num_attention_heads")
        if _is_int(num_heads):
            break
        text_config = _read_config_field(candidate, "text_config")
        if text_config is not None:
            num_heads = _read_config_field(text_config, "num_attention_heads")
            if _is_int(num_heads):
                break
        num_heads = None
    if not _is_int(num_heads):
        return None
    tp_size = _parallel_int(getattr(vllm_config, "parallel_config", None), "tensor_parallel_size", 1)
    if tp_size <= 0 or num_heads % tp_size != 0:
        return None
    return num_heads // tp_size


def hardware_supports_dsv41_packed_cache() -> bool:
    profile = get_current_hardware_profile()
    supports = getattr(profile, "supports", None)
    return bool(callable(supports) and supports(HardwareCapability.DSV41_PACKED_CACHE))


def dsv41_mqsmla_tp_unsupported(vllm_config: Any) -> list[str]:
    """Return every reason the requested attention TP deployment is outside its scope."""
    reasons: list[str] = []
    if not is_deepseek_v41_vllm_config(vllm_config):
        reasons.append("model family must be DeepSeek-V4.1")
    if not hardware_supports_dsv41_packed_cache():
        reasons.append("device must support HardwareCapability.DSV41_PACKED_CACHE (Ascend 950DT/A5)")
    parallel_config = getattr(vllm_config, "parallel_config", None)
    tp_size = _parallel_int(parallel_config, "tensor_parallel_size", 1)
    if tp_size <= 1:
        reasons.append(f"tensor_parallel_size must be > 1 (got {tp_size})")
    local_heads = get_local_q_heads(vllm_config)
    if local_heads is None or not (1 <= local_heads <= MAX_A5_SMLA_LOCAL_Q_HEADS):
        reasons.append(
            f"local attention Q heads must be in 1..{MAX_A5_SMLA_LOCAL_Q_HEADS} "
            f"and divide num_attention_heads evenly (got {local_heads})"
        )
    for field in _REQUIRED_UNIT_PARALLEL_FIELDS:
        value = _parallel_int(parallel_config, field, 1)
        if value != 1:
            reasons.append(f"parallel_config.{field} must be 1 (got {value})")
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        reasons.append("kv_transfer_config must be None (colocated deployment only)")
    if getattr(vllm_config, "lora_config", None) is not None:
        reasons.append("lora_config must be None")
    return reasons


def ensure_dsv41_mqsmla_tp_config(vllm_config: Any) -> bool:
    """Validate DeepSeek-V4.1 attention TP during AscendConfig initialization.

    Returns True when attention TP (> 1) is active and supported, False for
    TP=1 stock deployments or other models. Raises ValueError when DeepSeek-V4.1
    is configured with attention TP > 1 on an unsupported deployment.
    """
    parallel_config = getattr(vllm_config, "parallel_config", None)
    tp_size = _parallel_int(parallel_config, "tensor_parallel_size", 1)
    if not (is_deepseek_v41_vllm_config(vllm_config) and tp_size > 1):
        return False
    reasons = dsv41_mqsmla_tp_unsupported(vllm_config)
    if reasons:
        raise ValueError(
            f"DeepSeek-V4.1 attention TP={tp_size} is unsupported on this deployment: " + "; ".join(reasons)
        )
    return True


def validate_a5_smla_runtime_gate(*, local_q_heads: int, uses_a5_packed_cache: bool) -> None:
    """Defense-in-depth check at the A5 SMLA metadata planner boundary."""
    if not (1 <= local_q_heads <= MAX_A5_SMLA_LOCAL_Q_HEADS):
        raise ValueError(f"DS41 A5 SMLA supports local Q heads in 1..{MAX_A5_SMLA_LOCAL_Q_HEADS}, got {local_q_heads}")
    if local_q_heads < STOCK_LOCAL_Q_HEADS and not uses_a5_packed_cache:
        raise RuntimeError("DeepSeek-V4.1 A5 mqsmla attention TP path requires the packed-cache A5 backend")
