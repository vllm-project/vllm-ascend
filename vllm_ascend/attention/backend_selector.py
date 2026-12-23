"""Ascend attention backend selection helpers."""

from __future__ import annotations

from importlib import import_module, util

from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.gqa.selector import QWEN_FA3_TARGETS as QWEN_FA3_TARGETS
from vllm_ascend.attention.gqa.selector import select_gqa_backend
from vllm_ascend.device.hardware_profile import AttentionBackendFamily, get_current_hardware_profile


def _validate_fa3_backend(key, _attn_selector_config):
    rl_config = get_ascend_config().rl_config
    if not (rl_config.enabled and rl_config.enable_training_consistency):
        logger.info(
            "FA3 will not be enabled when rl_config.enable_training_consistency is false. "
            "Note that Ascend NPU will use its registered plugin backend instead."
        )
        return False
    if key != (False, False):
        raise ValueError("FA3 backend does not support MLA and SFA.")
    if util.find_spec("flash_attn_npu_v3") is None:
        raise ValueError(
            "flash_attn_npu_v3 is not installed but FA3 backend is requested. "
            "Please install flash_attn_npu_v3 to enable FA3."
        )
    mod = import_module("flash_attn_npu_v3")
    if not hasattr(mod, "flash_attn_with_kvcache"):
        raise ValueError(
            "flash_attn_npu_v3 is installed but does not provide "
            "flash_attn_with_kvcache. Please check flash_attn_npu_v3 "
            "whether it supports flash_attn_with_kvcache."
        )
    logger.info(
        "In training-inference consistency scenario, FA3 will be enabled, which may cause performance degradation."
    )
    return True


def _select_attn_backend_cls(attn_selector_config) -> str:
    use_compress = getattr(attn_selector_config, "use_compress", False)
    use_mla = attn_selector_config.use_mla
    use_sparse = attn_selector_config.use_sparse
    key = (use_mla, use_sparse)
    backend_key = (*key, use_compress)

    if not attn_selector_config.use_pcp and _validate_fa3_backend(key, attn_selector_config):
        return "vllm_ascend.attention.fa3_v1.AscendFABackend"

    profile = get_current_hardware_profile()
    if profile.attention_backend_family is AttentionBackendFamily.COMPATIBILITY:
        return "vllm_ascend._310p.attention.attention_v1.AscendAttentionBackend310"
    if backend_key == (False, False, False):
        return select_gqa_backend(attn_selector_config, profile)

    backend_map = {
        (True, False, False): "vllm_ascend.attention.mla_v1.AscendMLABackend",
        (True, True, False): "vllm_ascend.attention.sfa_v1.AscendSFABackend",
        (True, False, True): "vllm_ascend.attention.dsa_v1.AscendDSABackend",
    }
    if attn_selector_config.use_pcp and backend_key not in backend_map:
        raise NotImplementedError(f"Ascend MRV2 PCP does not support attention backend {backend_key}.")
    return backend_map[backend_key]
