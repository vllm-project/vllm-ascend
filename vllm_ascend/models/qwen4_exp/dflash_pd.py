# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Validate the cold-context contract for target-only Qwen4 PD producers."""


def validate_qwen4_dflash_pd_cache(vllm_config, kv_cache_config, draft_layer_names):
    """Reject a consumer that could read stale, untransferred draft rows.

    A target-only producer does not populate DFlash's projected auxiliary KV.
    A consumer may run an explicitly cold draft bank, but those private groups
    must be excluded from externally loaded groups and zeroed before use.
    This validates memory initialization, not full-prompt draft-context parity.
    """
    model = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model, "hf_config", None)
    if getattr(hf_config, "model_type", None) not in ("qwen4_exp", "qwen4_exp_text"):
        return
    spec = getattr(vllm_config, "speculative_config", None)
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if getattr(spec, "method", None) != "dflash" or transfer is None or not transfer.is_kv_consumer:
        return
    draft_names = set(draft_layer_names or ())
    if not draft_names:
        raise ValueError("Qwen4 DFlash PD requires explicit draft KV layer ownership")
    found = set()
    for group in kv_cache_config.kv_cache_groups:
        names = set(group.layer_names)
        owned = names & draft_names
        if not owned:
            continue
        found.update(owned)
        if names - draft_names:
            raise ValueError("Qwen4 DFlash PD cannot mix target and private draft layers in one KV group")
        if group.enable_kv_transfer:
            raise ValueError(
                "Qwen4 DFlash PD with a target-only producer requires non-transferable private draft KV groups; "
                "otherwise the connector can mark missing draft context as loaded and skip zeroing"
            )
    if found != draft_names:
        raise ValueError("Qwen4 DFlash PD is missing private draft layer groups")
    if not kv_cache_config.needs_kv_cache_zeroing:
        raise ValueError("Qwen4 DFlash PD cold context requires KV cache block zeroing")
