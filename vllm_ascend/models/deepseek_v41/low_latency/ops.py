# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Lazy operator imports resolved only when the specialized backend executes."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str | None]] = {
    "kernels": ("dsv41_kernels", None),
    "DECODE_GRID": ("dsv41_kernels", "DECODE_GRID"),
    "attention": ("dsv41_kernels", "attention"),
    "cache_for": ("dsv41_kernels", "cache_for"),
    "resident": ("dsv41_kernels", "resident"),
    "stream_grid": ("dsv41_kernels", "stream_grid"),
    "prepare_decode_qkv_buffers": ("dsv41_kernels.attention", "prepare_decode_qkv_buffers"),
    "prepare_decode_qkv_weights_cached": ("dsv41_kernels.attention", "prepare_decode_qkv_weights_cached"),
    "run_draft_swa_inputs_checked": ("dsv41_kernels.attention", "run_draft_swa_inputs_checked"),
    "run_native_smla_plan_checked": ("dsv41_kernels.attention", "run_native_smla_plan_checked"),
    "pack_qb_32aic_1d_nz": ("dsv41_kernels.attention.qkv_prelude", "pack_qb_32aic_1d_nz"),
    "pack_qkv_32aic_5chunk": ("dsv41_kernels.attention.qkv_prelude", "pack_qkv_32aic_5chunk"),
    "gather_lookback": ("dsv41_kernels.engram", "gather_lookback"),
    "lookup_pair": ("dsv41_kernels.engram", "lookup_pair"),
    "run_engram_hash": ("dsv41_kernels.engram", "run_engram_hash"),
    "validate_engram_pair_storage": ("dsv41_kernels.engram", "validate_engram_pair_storage"),
    "validate_six_token_hash_tensors": ("dsv41_kernels.engram", "validate_six_token_hash_tensors"),
    "BackEndKind": ("dsv41_kernels.fused_layer", "BackEndKind"),
    "FrontEndKind": ("dsv41_kernels.fused_layer", "FrontEndKind"),
    "FusedGroupSpec": ("dsv41_kernels.fused_layer", "FusedGroupSpec"),
    "FusedLayerSpec": ("dsv41_kernels.fused_layer", "FusedLayerSpec"),
    "MHCInputs": ("dsv41_kernels.fused_layer", "MHCInputs"),
    "R21FrontBundle": ("dsv41_kernels.fused_layer", "R21FrontBundle"),
    "bind_w4a_inputs": ("dsv41_kernels.fused_layer", "bind_w4a_inputs"),
    "build_fused_group_descriptor": ("dsv41_kernels.fused_layer", "build_fused_group_descriptor"),
    "initial_hc_pre_norm": ("dsv41_kernels.fused_layer", "initial_hc_pre_norm"),
    "launch_fused_decode_group": ("dsv41_kernels.fused_layer", "launch_fused_decode_group"),
    "launch_fused_layer": ("dsv41_kernels.fused_layer", "launch_fused_layer"),
    "prepare_fused_layer_launch": ("dsv41_kernels.fused_layer", "prepare_fused_layer_launch"),
    "try_hc_boot": ("dsv41_kernels.fused_layer", "try_hc_boot"),
    "FP4MoEWeights": ("dsv41_kernels.moe", "FP4MoEWeights"),
    "KernelShard": ("dsv41_kernels.moe", "TP8MoEShard"),
    "TP8FP4MoERunner": ("dsv41_kernels.moe", "TP8FP4MoERunner"),
    "bind_fp4_moe_weights": ("dsv41_kernels.moe", "bind_fp4_moe_weights"),
    "pack_local_w4a8": ("dsv41_kernels.moe", "pack_local_w4a8"),
    "pack_routed_fp4_inplace": ("dsv41_kernels.moe", "pack_routed_fp4_inplace"),
    "run_local_w4a8": ("dsv41_kernels.moe", "run_local_w4a8"),
    "run_standalone_fp4_moe": ("dsv41_kernels.moe", "run_standalone_fp4_moe"),
    "pack_resident": ("dsv41_kernels.moe.resident", "pack_resident"),
    "resident_prefill": ("dsv41_kernels.moe.resident", "resident_prefill"),
    "resident_prefill_w4a8": ("dsv41_kernels.moe.prefill_w4a8", "resident_prefill_w4a8"),
    "DraftStage": ("dsv41_kernels.spec_decode", "DraftStage"),
    "draft_counts": ("dsv41_kernels.spec_decode", "draft_counts"),
    "post_collapse_hc": ("dsv41_kernels.spec_decode", "post_collapse_hc"),
    "validate_decode_graph_outputs": ("dsv41_kernels.spec_decode", "validate_decode_graph_outputs"),
    "prepare_markov_weights_cached": ("dsv41_kernels.spec_decode", "prepare_markov_weights_cached"),
    "restore_draft_cache": ("dsv41_kernels.spec_decode", "restore_draft_cache"),
    "run_draft_embedding_hc5": ("dsv41_kernels.spec_decode", "run_draft_embedding_hc5"),
    "run_tp8_dspark_markov_chain": ("dsv41_kernels.spec_decode", "run_tp8_dspark_markov_chain"),
    "run_tp8_verify_and_sample": ("dsv41_kernels.spec_decode", "run_tp8_verify_and_sample"),
    "try_project_draft_context": ("dsv41_kernels.spec_decode", "try_project_draft_context"),
    "try_store_draft_context_kv": ("dsv41_kernels.spec_decode", "try_store_draft_context_kv"),
    "try_tp8_lmhead_projection": ("dsv41_kernels.spec_decode", "try_tp8_lmhead_projection"),
    "try_tp8_mix_lmhead_projection": ("dsv41_kernels.spec_decode", "try_tp8_mix_lmhead_projection"),
    "stage_draft": ("dsv41_kernels.spec_decode", "run_opt41_draft_staging"),
    "stage_target": ("dsv41_kernels.spec_decode", "run_opt41_target_staging"),
    "prepare_markov": ("dsv41_kernels.spec_decode.markov", "prepare_markov"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = spec
    module = import_module(module_name)
    value = module if attr is None else getattr(module, attr)
    globals()[name] = value
    return value
