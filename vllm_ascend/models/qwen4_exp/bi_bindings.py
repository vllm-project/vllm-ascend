# SPDX-License-Identifier: Apache-2.0
"""Install Qwen4 batch invariance after native Ascend registration and before layer construction."""

import sys
from functools import cache

from vllm.triton_utils import HAS_TRITON

from vllm_ascend.attention.batch_invariant import validate_attention_config
from vllm_ascend.batch_invariant import BatchInvariantBindings
from vllm_ascend.device.device_config import is_950


def install(config):
    validate_attention_config(config, "Qwen4")
    if not HAS_TRITON or not is_950():
        raise ValueError("Qwen4 batch invariance requires Ascend 950 and Triton packing")
    if config.attention_config.hisparse_config is not None or config.cache_config.cache_dtype not in (
        "auto",
        "bfloat16",
    ):
        raise ValueError("Qwen4 batch invariance requires dense BF16 cache pages without HiSparse")
    _install_worker_bindings().verify()


@cache
def _install_worker_bindings():
    # Import the native adapter first. It publishes the upstream aliases that
    # the decoder reads at construction. Earlier patches would be overwritten.
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    from vllm_ascend import ascend_forward_context as context
    from vllm_ascend.attention.batch_invariant.gdn import BatchInvariantQwenGDN
    from vllm_ascend.attention.batch_invariant.ple import build_ple
    from vllm_ascend.attention.batch_invariant.qsa import BatchInvariantQSAAttention, make_prepare_gbsa
    from vllm_ascend.models.qwen4_exp import gbsa, hc_fused, lightning_indexer, model, qsa
    from vllm_ascend.models.qwen4_exp.input_adapter import Qwen4ExpPreparedInputAdapter
    from vllm_ascend.ops.batch_invariant.gbsa import batch_invariant_gbsa
    from vllm_ascend.ops.batch_invariant.lightning_indexer import make_indexer
    from vllm_ascend.ops.batch_invariant.moe import make_moe_selector
    from vllm_ascend.ops.triton.qwen4_exp.hc import _fallback_hc_combine

    decoder = model.upstream_model
    hc = model.upstream_hc
    residual = hc_fused.GatedResidual
    prepare = Qwen4ExpPreparedInputAdapter
    selector = context.select_moe_comm_method
    # Platform and utils import at call time. V2 and sentinel may already
    # hold a local alias. Do not import optional runners just to patch them.
    consumers = [context]
    for path in ("vllm_ascend.worker.v2.model_runner", "vllm_ascend.worker.sentinel.npu_worker_sentinel"):
        module = sys.modules.get(path)
        if module is not None:
            consumers.append(module)

    expected = {
        (decoder, "QwenGatedDeltaNetAttention"): QwenGatedDeltaNetAttention,
        (decoder, "Qwen4ExpQSAAttention"): qsa.AscendQwen4ExpQSAAttention,
        (decoder, "Qwen4ExpPLELayer"): model._build_ascend_ple,
        (decoder, "GatedResidual"): hc_fused.AscendTextGatedResidual,
        (hc, "GatedResidual"): hc_fused.AscendTextGatedResidual,
        (hc, "hc_combine"): model.hc_combine,
        (qsa, "qsa_gbsa_attention"): gbsa.qsa_gbsa_attention,
        (qsa, "qsa_select_paged_tokens_lightning_v2"): lightning_indexer.qsa_select_paged_tokens_lightning_v2,
        (prepare, "_prepare_gbsa"): prepare._prepare_gbsa,
        **{(owner, "select_moe_comm_method"): selector for owner in consumers},
    }
    # Restore the upstream producer, which supplies logits to hc_combine.
    # TextGR supplies final weights, so its combine method must stay untouched.
    group = BatchInvariantBindings(
        expected, class_contracts={(decoder, "GatedResidual"): residual, (hc, "GatedResidual"): residual}
    )
    group.collect(
        {"decoder": decoder, "qsa": qsa, "prepare": prepare, "moe": tuple(consumers)},
        BatchInvariantQwenGDN,
        BatchInvariantQSAAttention,
        build_ple,
        batch_invariant_gbsa,
        make_indexer,
        make_prepare_gbsa,
        make_moe_selector,
    )
    # These existing objects must remain untouched, including their metadata.
    group.bind((decoder, hc), "GatedResidual", residual)
    group.bind(hc, "hc_combine", _fallback_hc_combine)
    group.install()
    return group
