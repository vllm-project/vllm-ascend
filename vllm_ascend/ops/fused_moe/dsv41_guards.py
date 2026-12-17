# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#
# DeepSeek-V4.1 model detection cache shared by Ascend 950DT TP-MoE fast paths.

from __future__ import annotations

from dataclasses import dataclass

from vllm.config import get_current_vllm_config_or_none

from vllm_ascend.utils import is_deepseek_v41


@dataclass
class _DSV41ModelState:
    """Process-scoped DeepSeek-V4.1 detection cache.

    Lifetime & concurrency: populated once per worker process during model
    construction (inside ``set_current_vllm_config``) and read-only during
    forward execution and ACLGraph capture/replay. Keyed by ``id(vllm_config)``
    so unit tests that switch configs remain isolated.
    """

    cache: tuple[int, bool] | None = None
    flag: bool = False


_MODEL_STATE = _DSV41ModelState()


def register_dsv41_model_from_current_config() -> bool:
    """Resolve and cache whether the active model is DeepSeek-V4.1.

    vLLM only binds ``get_current_vllm_config()`` inside ``set_current_vllm_config``
    (model construction / unit tests), not during forward or ACLGraph capture.
    Calling this in ``AscendMoERunner.__init__`` / ``TokenDispatcherWithAllGather.__init__``
    captures the flag once for the worker process while preserving per-config
    isolation when ``set_current_vllm_config`` is active.
    """
    try:
        vllm_config = get_current_vllm_config_or_none()
    except Exception:
        vllm_config = None
    if vllm_config is None:
        return _MODEL_STATE.flag
    cfg_id = id(vllm_config)
    cached = _MODEL_STATE.cache
    if cached is not None and cached[0] == cfg_id:
        _MODEL_STATE.flag = cached[1]
        return cached[1]
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None) if model_config is not None else None
    result = bool(is_deepseek_v41(hf_config)) if hf_config is not None else False
    _MODEL_STATE.cache = (cfg_id, result)
    _MODEL_STATE.flag = result
    return result


def is_dsv41_model() -> bool:
    """Return True only when the active vLLM model is DeepSeek-V4.1 (O(1) cached)."""
    return register_dsv41_model_from_current_config()
