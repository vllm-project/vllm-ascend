# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Model-side JIT warmup registration for the Qwen4Exp Triton kernels.

The HyperConnection launch inputs belong with the model: the stream count,
the low-rank width, the hidden width and the norm epsilon are read from the
model config here. The shared warmup driver only opens the registry window,
calls this hook, prunes what it cannot launch and compiles the rest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ops.triton.qwen4_exp.qwen4_exp_warmup import Qwen4ExpWarmupConfig


def qwen4exp_warmup_config(vllm_config: VllmConfig) -> Qwen4ExpWarmupConfig | None:
    """Build the Qwen4Exp warmup configuration of this deployment.

    Returns ``None`` when the model config does not describe a
    HyperConnection.
    """
    from vllm_ascend.ops.triton.qwen4_exp.qwen4_exp_warmup import Qwen4ExpWarmupConfig

    model_config = vllm_config.model_config
    hf_config = getattr(model_config, "hf_text_config", None)
    if hf_config is None:
        return None
    hc_count = getattr(hf_config, "hc_count", None)
    hc_lowrank = getattr(hf_config, "hc_lowrank", None)
    hidden_size = getattr(hf_config, "hidden_size", None)
    if not hc_count or not hc_lowrank or not hidden_size:
        return None

    return Qwen4ExpWarmupConfig(
        hc_count=int(hc_count),
        hc_lowrank=int(hc_lowrank),
        hidden_size=int(hidden_size),
        rms_norm_eps=float(getattr(hf_config, "rms_norm_eps", 1e-6)),
        dtype=model_config.dtype,
    )


def register_jit_warmup_variants(vllm_config: VllmConfig) -> int:
    """Register the Qwen4Exp Triton warmup variants of this deployment.

    Returns the number of registered variants.
    """
    from vllm_ascend.ops.triton.qwen4_exp.qwen4_exp_warmup import register_qwen4exp_warmup

    config = qwen4exp_warmup_config(vllm_config)
    if config is None:
        return 0
    return register_qwen4exp_warmup(config)
