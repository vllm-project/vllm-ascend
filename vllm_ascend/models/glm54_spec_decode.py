# SPDX-License-Identifier: Apache-2.0
"""DFlash2 and DSpark compatibility for the GLM-5.4 deployment image."""

try:
    from vllm.models.glm_loop.common.spec_decode import validate_glm_loop_draft
except ModuleNotFoundError as exc:
    if exc.name not in {
        "vllm",
        "vllm.models",
        "vllm.models.glm_loop",
        "vllm.models.glm_loop.common",
        "vllm.models.glm_loop.common.spec_decode",
    }:
        raise
    validate_glm_loop_draft = None


def _validate_image_draft(method, draft, end, width, *, glm_mla=False):
    # The experimental image predates upstream GLM Loop registration.
    expected = {"dflash": "DFlash2DraftModel", "dspark": "Qwen3DSparkModel"}.get(method)
    if glm_mla:
        expected = "Glm5DSparkForCausalLM"
    architectures = getattr(draft, "architectures", None) or ()
    if not expected or not architectures or expected != architectures[0]:
        raise ValueError("GLM-5.4 requires a matching draft for DFlash2 or DSpark")
    if (getattr(draft, "target_hidden_size", None) or draft.hidden_size) != width:
        raise ValueError("GLM-5.4 draft target width mismatch")
    ids = tuple(getattr(draft, "eagle_aux_hidden_state_layer_ids", None) or ())
    for indices in (
        (getattr(draft, "dflash_config", None) or {}).get("target_layer_ids"),
        getattr(draft, "dspark_target_layer_ids", None),
        getattr(draft, "target_layer_ids", None),
    ):
        if indices:
            if any(type(i) is not int for i in indices):
                raise ValueError("Draft target layer indices must be integers")
            converted = tuple(i + 1 for i in indices)
            if ids and ids != converted:
                raise ValueError("Draft auxiliary layer IDs disagree")
            ids = ids or converted
    if not ids or any(type(i) is not int or not 0 <= i <= end for i in ids):
        raise ValueError(f"GLM-5.4 needs auxiliary boundaries in [0, {end}]")
    if tuple(sorted(set(ids))) != ids:
        raise ValueError("GLM-5.4 auxiliary boundaries must be strictly increasing")


def validate_ascend_draft(vllm_config, layout):
    spec = vllm_config.speculative_config
    if spec is None or getattr(spec, "method", None) == "mtp":
        return
    method = getattr(spec, "method", None)
    draft = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
    parallel = vllm_config.parallel_config
    width = vllm_config.model_config.hf_text_config.hidden_size
    # The image restores the GLM MLA architecture after Speculators conversion.
    # Upstream only recognizes the Qwen3 DSpark backbone.
    glm_mla = method == "dspark" and (getattr(draft, "architectures", None) or [])[:1] == ["Glm5DSparkForCausalLM"]
    if validate_glm_loop_draft is None or glm_mla:
        _validate_image_draft(method, draft, layout.effective_layers, width, glm_mla=glm_mla)
    else:
        validate_glm_loop_draft(
            method,
            draft,
            effective_layers=layout.effective_layers,
            hidden_size=width,
            pipeline_parallel_size=parallel.pipeline_parallel_size,
        )
    if not vllm_config.model_config.enforce_eager or any(
        size != 1
        for size in (
            parallel.pipeline_parallel_size,
            parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
        )
    ):
        raise ValueError("GLM-5.4 draft decoding requires eager execution with PP=PCP=DCP=1")
    if (
        vllm_config.kv_transfer_config is not None
        or getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None
    ):
        raise ValueError("GLM-5.4 draft decoding requires a local cache without HiSparse")
    overrides = getattr(vllm_config.model_config, "hf_overrides", None)
    override = overrides.get("aux_hidden_state") if isinstance(overrides, dict) else None
    for source in (getattr(draft, "aux_hidden_state", None), override):
        if source not in (None, "residual"):
            raise ValueError(f"Unsupported GLM Loop aux_hidden_state={source!r}")
    if getattr(draft, "use_aux_hidden_state", None) is False:
        raise ValueError("GLM Loop drafts require auxiliary hidden states")
    tp = getattr(spec, "draft_tensor_parallel_size", None) or parallel.tensor_parallel_size
    if glm_mla:
        # MLA shards query heads and caches a shared latent vector plus RoPE.
        for field in (
            "num_hidden_layers",
            "num_attention_heads",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
        ):
            value = getattr(draft, field, None)
            if type(value) is not int or value <= 0:
                raise ValueError(f"GLM MLA DSpark requires positive {field}")
        if draft.num_attention_heads % tp:
            raise ValueError(f"GLM MLA DSpark query heads must be divisible by TP={tp}")
        return
    # The Qwen3 attention layer shards KV heads, or replicates whole heads.
    # The 12-KV-head GLM draft cannot use the usual target-only TP8/16.
    kv = draft.num_key_value_heads
    if draft.num_attention_heads % tp or (kv % tp and tp % kv):
        raise ValueError(f"Draft head layout ({draft.num_attention_heads} Q, {kv} KV) is incompatible with TP={tp}")


def split_draft_groups(names, configs):
    """Native vLLM keeps window policy on the layer config, outside the tensor spec."""
    if configs is None:
        return [names]
    groups = []
    for name in names:
        layer = configs[name]
        for group in groups:
            first = configs[group[0]]
            if layer.manager_config == first.manager_config and layer.spec.dcp_sharded == first.spec.dcp_sharded:
                group.append(name)
                break
        else:
            groups.append([name])
    return groups


class ImageAuxCapture:
    """Collect complete residual streams while preserving the image's sharded layer inputs."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.ids = decoder.aux_hidden_state_layers
        self.states = []

    def finish(self, output):
        if len(self.states) != len(self.ids) or any(state.shape != output.shape for state in self.states):
            raise RuntimeError("Incomplete GLM-5.4 auxiliary capture")
        return output, self.states

    def run(self, positions, hidden, residual, start, end):
        # Each region owns its input. The next cycle starts after the previous
        # gate commits, so never capture the ungated output at a region end.
        cursor = start
        for boundary in self.ids:
            if not start <= boundary < end:
                continue
            if cursor < boundary:
                hidden, residual = self.decoder._run_layers(positions, hidden, residual, cursor, boundary)
            self.capture(hidden, residual, positions.shape[0])
            cursor = boundary
        return self.decoder._run_layers(positions, hidden, residual, cursor, end)

    def capture(self, hidden, residual, rows):
        stream = self.decoder._finish_region(hidden, residual, rows)
        self.states.append(stream.clone() if residual is None else stream)
