# SPDX-License-Identifier: Apache-2.0
"""Provider modules grouped by the point at which their consumers are ready."""


def worker_providers():
    from vllm.triton_utils import HAS_TRITON

    from vllm_ascend.device.device_config import is_950

    immediate = ["vllm_ascend.ops.batch_invariant.moe"]
    deferred = {}
    if HAS_TRITON and is_950():
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

        from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention

        if QwenGatedDeltaNetAttention._forward_core is AscendGatedDeltaNetAttention._forward_core:
            immediate.append("vllm_ascend.attention.batch_invariant.gdn")

        deferred["vllm_ascend.models.qwen4_exp.model"] = (
            "vllm_ascend.attention.batch_invariant.qsa",
            "vllm_ascend.attention.batch_invariant.ple",
            "vllm_ascend.ops.batch_invariant.gbsa",
            "vllm_ascend.ops.batch_invariant.lightning_indexer",
            "vllm_ascend.ops.batch_invariant.hc",
        )
    return immediate, deferred
