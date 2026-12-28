# SPDX-License-Identifier: Apache-2.0
"""Bind QSA, PLE and residual interfaces after their native aliases are published."""

from functools import cache

from vllm_ascend.batch_invariant import BatchInvariantBindings, use_batch_invariant_impl


@use_batch_invariant_impl("exports", "__getattr__", factory=True)
def make_lazy_exports(original):
    """Preserve lazy loading. The native export installs its aliases before returning."""
    from vllm_ascend.models import qwen4_exp

    def resolve(name):
        result = original(name)
        bind_loaded_interfaces(qwen4_exp)
        return result

    return resolve


def bind_loaded_interfaces(exports):
    # A worker can also inherit an already imported adapter. Never trigger a
    # model import just to look for these optional interfaces.
    adapter = vars(exports).get("model")
    if adapter is not None:
        _bind_interfaces(adapter).verify()


@cache
def _bind_interfaces(model):
    from vllm_ascend.attention.batch_invariant.ple import build_ple
    from vllm_ascend.attention.batch_invariant.qsa import BatchInvariantQSAAttention, make_prepare_gbsa
    from vllm_ascend.models.qwen4_exp import gbsa, hc_fused, lightning_indexer, qsa
    from vllm_ascend.models.qwen4_exp.input_adapter import Qwen4ExpPreparedInputAdapter
    from vllm_ascend.ops.batch_invariant.gbsa import batch_invariant_gbsa
    from vllm_ascend.ops.batch_invariant.lightning_indexer import make_indexer
    from vllm_ascend.ops.triton.qwen4_exp.hc import _fallback_hc_combine

    decoder = model.upstream_model
    hc = model.upstream_hc
    residual = hc_fused.GatedResidual
    prepare = Qwen4ExpPreparedInputAdapter

    expected = {
        (decoder, "Qwen4ExpQSAAttention"): qsa.AscendQwen4ExpQSAAttention,
        (decoder, "Qwen4ExpPLELayer"): model._build_ascend_ple,
        (decoder, "GatedResidual"): hc_fused.AscendTextGatedResidual,
        (hc, "GatedResidual"): hc_fused.AscendTextGatedResidual,
        (hc, "hc_combine"): model.hc_combine,
        (qsa, "qsa_gbsa_attention"): gbsa.qsa_gbsa_attention,
        (qsa, "qsa_select_paged_tokens_lightning_v2"): lightning_indexer.qsa_select_paged_tokens_lightning_v2,
        (prepare, "_prepare_gbsa"): prepare._prepare_gbsa,
    }
    # Restore the upstream producer, which supplies logits to hc_combine.
    # TextGR supplies final weights, so its combine method must stay untouched.
    group = BatchInvariantBindings(
        expected, class_contracts={(decoder, "GatedResidual"): residual, (hc, "GatedResidual"): residual}
    )
    group.collect(
        {"decoder": decoder, "qsa": qsa, "prepare": prepare},
        BatchInvariantQSAAttention,
        build_ple,
        batch_invariant_gbsa,
        make_indexer,
        make_prepare_gbsa,
    )
    # These existing objects must remain untouched, including their metadata.
    group.bind((decoder, hc), "GatedResidual", residual)
    group.bind(hc, "hc_combine", _fallback_hc_combine)
    group.install()
    return group
