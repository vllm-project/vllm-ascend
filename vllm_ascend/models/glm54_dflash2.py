# SPDX-License-Identifier: Apache-2.0
"""DFlash2 target-side integration for the experimental Ascend GLM-5.4 decoder."""

from collections.abc import Sequence


def validate_boundaries(layers: Sequence[int], start: int, end: int) -> tuple[int, ...]:
    """DFlash2 consumes committed residuals at coda boundaries, including the end."""
    ids = tuple(layers)
    if not ids or any(type(i) is not int or not start <= i <= end for i in ids):
        raise ValueError(f"GLM-5.4 DFlash2 needs auxiliary boundaries in [{start}, {end}], got {ids}")
    if any(a >= b for a, b in zip(ids, ids[1:])):
        raise ValueError("GLM-5.4 DFlash2 auxiliary boundaries must be strictly increasing")
    return ids


def validate_dflash2(vllm_config, layout):
    """Validate the normalized vLLM draft, leaving MTP and plain decoding alone."""
    spec = vllm_config.speculative_config
    if spec is None or getattr(spec, "method", None) == "mtp":
        return
    draft = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
    if getattr(spec, "method", None) != "dflash" or "DFlash2DraftModel" not in (
        getattr(draft, "architectures", None) or ()
    ):
        raise ValueError("GLM-5.4 supports MTP or a DFlash2 draft with method=dflash")
    parallel = vllm_config.parallel_config
    if not vllm_config.model_config.enforce_eager or any(
        size != 1
        for size in (
            parallel.pipeline_parallel_size,
            parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
        )
    ):
        raise ValueError("GLM-5.4 DFlash2 requires eager execution with PP=PCP=DCP=1")
    if (
        vllm_config.kv_transfer_config is not None
        or getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None
    ):
        raise ValueError("GLM-5.4 DFlash2 requires a local cache without HiSparse")
    # Speculators stores 1-based boundaries and 0-based target layer indices.
    config = getattr(draft, "dflash_config", None) or {}
    indices = config.get("target_layer_ids") or ()
    if any(type(i) is not int for i in indices):
        raise ValueError("DFlash2 target layer indices must be integers")
    boundaries = tuple(i + 1 for i in indices)
    requested = getattr(draft, "eagle_aux_hidden_state_layer_ids", None) or boundaries
    ids = validate_boundaries(requested, layout.coda_start, layout.effective_layers)
    if boundaries and ids != boundaries:
        raise ValueError("DFlash2 target indices disagree with the requested auxiliary boundaries")
    target = vllm_config.model_config.hf_text_config
    width = getattr(draft, "target_hidden_size", None) or draft.hidden_size
    if width != target.hidden_size:
        raise ValueError(f"DFlash2 expects target width {width}, got {target.hidden_size}")
    # The Qwen3 attention layer shards KV heads, or replicates whole heads.
    # The 12-KV-head GLM draft cannot use the usual target-only TP8/16.
    tp = parallel.tensor_parallel_size
    kv = draft.num_key_value_heads
    if draft.num_attention_heads % tp or (kv % tp and tp % kv):
        raise ValueError(f"DFlash2 head layout ({draft.num_attention_heads} Q, {kv} KV) is incompatible with TP={tp}")


def forward_dflash2_coda(decoder, positions, hidden):
    """Run after the last damp gate, keeping the original decoder's TP layout."""
    start, end = decoder.loop_layout.coda_start, decoder.end_layer
    ids = validate_boundaries(decoder.aux_hidden_state_layers, start, end)
    rows = positions.shape[0]
    residual = None
    aux = []
    cursor = start
    for boundary in ids:
        if cursor != boundary:
            hidden, residual = decoder._run_layers(positions, hidden, residual, cursor, boundary)
        # _finish_region gathers sequence-parallel shards for the draft only.
        # The next fused add+norm can overwrite a residual alias in place.
        stream = decoder._finish_region(hidden, residual, rows)
        aux.append(stream.clone() if residual is None else stream)
        cursor = boundary
    if cursor < end:
        hidden, residual = decoder._run_layers(positions, hidden, residual, cursor, end)
    output = decoder.norm(hidden) if residual is None else decoder.norm(hidden, residual)[0]
    return decoder._finish_region(output, None, rows), aux
