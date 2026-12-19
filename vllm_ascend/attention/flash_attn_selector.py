# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Dense device-length backend contracts, importable without the optional FA3 wheel."""

from dataclasses import dataclass
from importlib import util

import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, HardwareProfile


@dataclass(frozen=True)
class FlashAttentionCapabilities:
    path: str
    hardware: HardwareCapability
    head_sizes: tuple[int, ...]
    supports_sink: bool
    local_dspark_capability: HardwareCapability | None = None
    package: str | None = None
    dtypes: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16)
    kv_cache_dtypes: tuple[str, ...] = ("auto", "float16", "bfloat16")

    def supports(self, selector) -> bool:
        from vllm.v1.attention.backend import AttentionType

        return (
            selector.attn_type == AttentionType.DECODER
            and selector.head_size in self.head_sizes
            and selector.dtype in self.dtypes
            and selector.kv_cache_dtype in (None, *self.kv_cache_dtypes)
            and (self.supports_sink or not getattr(selector, "has_sink", False))
            and not any(
                getattr(selector, flag, False)
                for flag in (
                    "use_dcp",
                    "use_mm_prefix",
                    "use_per_head_quant_scales",
                    "use_batch_invariant",
                    "use_rswa",
                    "use_hisparse",
                    "use_adaptive_verification",
                )
            )
        )


CANN_FLASH_ATTN = FlashAttentionCapabilities(
    path="vllm_ascend.attention.fa_v1.AscendFlashAttentionBackend",
    hardware=HardwareCapability.DEVICE_LENGTH_FLASH_ATTN,
    head_sizes=(64, 72, 128, 192, 256),
    supports_sink=True,
)
FA3 = FlashAttentionCapabilities(
    path="vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend",
    hardware=HardwareCapability.FLASH_ATTN_NPU_3,
    head_sizes=(64, 128, 192, 256),
    supports_sink=False,
    local_dspark_capability=HardwareCapability.FA3_LOCAL_DSPARK,
    package="flash_attn_npu_3",
)


_DRAFT_TAGS = {
    "dflash": "dflash_head",
    "dspark": "dspark_head",
    "eagle": "eagle_head",
    "eagle3": "eagle_head",
    "mtp": "eagle_head",
    "draft_model": "draft_model",
}


def select_flash_attn_backend(selector, profile: HardwareProfile) -> str | None:
    """Select for a dense layer using its live loader role and effective KV configuration."""
    from vllm.compilation import backends
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None or config.model_config is None:
        return None
    spec = config.speculative_config
    if spec is None or spec.draft_model_config is None or getattr(spec, "enable_adaptive_verification", False):
        return None

    tag = getattr(backends, "model_tag", None)
    # The target config can remain active while the loader constructs a draft.
    draft_tag = _DRAFT_TAGS.get(spec.method)
    if draft_tag is None or tag not in ("backbone", draft_tag):
        return None

    parallel = config.parallel_config
    local_dflash = tag == "dflash_head" and not selector.use_pcp
    local_dspark = tag == "dspark_head"
    if local_dspark and (selector.use_pcp or parallel.pipeline_parallel_size != 1):
        return None

    # A replicated draft can have floating-point KV even for a C8 or sharded target.
    for backend in (CANN_FLASH_ATTN, FA3):
        if not profile.supports(backend.hardware) or not backend.supports(selector):
            continue
        independent_kv = local_dflash or (
            local_dspark
            and (backend.local_dspark_capability is None or profile.supports(backend.local_dspark_capability))
        )
        if not independent_kv and (
            parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or config.cache_config.cache_dtype not in backend.kv_cache_dtypes
            or getattr(config.quant_config, "enable_c8_quant", False)
        ):
            continue
        if backend.package is None or util.find_spec(backend.package) is not None:
            return backend.path
    return None
