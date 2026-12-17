# SPDX-License-Identifier: Apache-2.0
"""Hardware capability gates shared by Qwen4Exp model components."""

from functools import lru_cache
from importlib.util import find_spec

import torch
import vllm.envs as envs
from vllm.config import VllmConfig

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

_QSA_KERNEL_BUNDLE_AVAILABLE = (
    find_spec("vllm_ascend.models.qwen4_exp.qsa_projection_quant") is not None
    and find_spec("vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache") is not None
    and find_spec("vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope") is not None
)


@lru_cache(maxsize=1)
def use_qsa_hotpath() -> bool:
    """Return whether the A2/A3/A5 QSA optimization bundle is available."""
    if get_ascend_device_type() not in {AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5}:
        return False
    return _QSA_KERNEL_BUNDLE_AVAILABLE


def use_batch_invariant_attention(config: VllmConfig) -> bool:
    """Keep QSA and GDN on the same scheduling-independent path."""
    if not envs.VLLM_BATCH_INVARIANT or get_ascend_device_type() != AscendDeviceType.A5:
        return False
    model = config.model_config
    return (
        "Qwen4MoeForConditionalGeneration" in (model.hf_config.architectures or ())
        and model.hf_text_config.num_hidden_layers == 40
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and config.cache_config.cache_dtype in ("auto", "bfloat16")
        and config.speculative_config is None
        and config.parallel_config.prefill_context_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
        and config.attention_config.hisparse_config is None
    )
