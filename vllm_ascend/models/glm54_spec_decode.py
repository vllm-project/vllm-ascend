# SPDX-License-Identifier: Apache-2.0
"""DFlash2 and DSpark compatibility for the GLM-5.4 deployment image."""

from contextvars import ContextVar
from copy import copy
from math import lcm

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


try:
    from vllm.v1.worker.gpu.spec_decode.dflash.kv_sharding import DFlashKVLayout
except ModuleNotFoundError as exc:
    # Old images predate rank-local DFlash projection loading.
    if not exc.name or not ("vllm.v1.worker.gpu.spec_decode.dflash.kv_sharding.").startswith(exc.name + "."):
        raise
    DFlashKVLayout = None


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
    if not ids:
        raise ValueError(f"GLM-5.4 needs auxiliary boundaries in [0, {end}]")
    validate_capture_layers(ids, end)


def validate_capture_layers(layers, end):
    """Validate before the runner can silently reorder the draft FC inputs."""
    ids = tuple(layers)
    if any(type(i) is not int or not 0 <= i <= end for i in ids):
        raise ValueError(f"GLM-5.4 needs auxiliary boundaries in [0, {end}]")
    if tuple(sorted(set(ids))) != ids:
        raise ValueError("GLM-5.4 auxiliary boundaries must be strictly increasing")
    return ids


def check_target_layout(text, layout):
    """Accept physical configs and configs already expanded by the core."""
    prelude = getattr(text, "loop_prelude_layers", None)
    coda = getattr(text, "loop_coda_layers", None)
    if prelude is None or coda is None:
        return
    physical = prelude + text.loop_layers + coda
    expanded = physical + (text.loop_cycles - 1) * text.loop_layers
    recorded = getattr(text, "loop_physical_num_hidden_layers", None)
    if (recorded is not None and recorded != physical) or layout.effective_layers != expanded:
        raise ValueError("Inconsistent GLM-5.4 physical and expanded layer counts")
    if text.num_hidden_layers not in ((physical,) if recorded is None else (physical, expanded)):
        raise ValueError("Invalid GLM-5.4 expanded layer marker")


def _kv_copies(draft, tp):
    if (
        getattr(draft, "architectures", []) == ["Qwen3DSparkModel"]
        and tp in (8, 16)
        and not getattr(draft, "quantization_config", None)
        and getattr(draft, "head_dim", None)
    ):
        q, kv = draft.num_attention_heads, draft.num_key_value_heads
        if q > 0 and kv > 0 and not q % tp and not q % kv and tp % kv:
            return lcm(kv, tp) // kv

    # With 96 queries, TP8 owns 12 queries and TP16 owns 6. Repeat each
    # original KV head 2 or 4 times, leaving exactly three KV heads per rank.
    if (
        tp in (8, 16)
        and draft.num_attention_heads == 96
        and draft.num_key_value_heads == 12
        and getattr(draft, "head_dim", None) == 64
        and getattr(draft, "architectures", []) == ["DFlash2DraftModel"]
        and not getattr(draft, "quantization_config", None)
        and (getattr(draft, "dflash_config", None) or {}).get("attention_mode") != "mla"
    ):
        return tp // 4
    return 1


def shard_dflash2_config(config, tp):
    """Only expand on old vLLM builds. New DFlash attention selects its own local rows."""
    if DFlashKVLayout is not None:
        return config, 1
    spec = config.speculative_config
    draft = spec.draft_model_config.hf_config
    copies = _kv_copies(draft, tp)
    if copies == 1:
        return config, copies
    if getattr(spec.draft_model_config, "quantization", None):
        raise ValueError("GLM-5.4 KV expansion requires an unquantized draft")
    local = copy(config)
    local.speculative_config = copy(spec)
    model = copy(spec.draft_model_config)
    local.speculative_config.draft_model_config = model
    model.hf_config = copy(draft)
    model.hf_config.num_key_value_heads = draft.num_key_value_heads * copies
    if getattr(model, "hf_text_config", None) is draft:
        model.hf_text_config = model.hf_config
    return local, copies


def _split_qkv(weights, config, heads):
    for name, weight in weights:
        if ".self_attn.qkv_proj." not in name:
            yield name, weight
            continue
        rows = heads * config.head_dim
        sizes = (config.num_attention_heads * config.head_dim, rows, rows)
        if weight.shape[0] != sum(sizes) or not name.endswith((".weight", ".bias")):
            raise ValueError(f"Invalid packed draft QKV projection {name}")
        for key, part in zip("qkv", weight.split(sizes), strict=True):
            yield name.replace(".qkv_proj.", f".{key}_proj."), part


def expand_dflash2_weights(weights, copies, config):
    """Expand K/V before the normal QKV loader and context writer split by TP."""
    import torch

    dim = config.head_dim
    heads = config.num_key_value_heads // copies
    expected = {
        f"layers.{layer}.self_attn.{proj}_proj.weight"
        for layer in range(config.num_hidden_layers)
        for proj in ("k", "v")
    }
    for name, weight in _split_qkv(weights, config, heads):
        if ".self_attn.k_proj." in name or ".self_attn.v_proj." in name:
            shape = (heads * dim, config.hidden_size) if name.endswith(".weight") else (heads * dim,)
            if (
                weight.dtype != torch.bfloat16
                or tuple(weight.shape) != shape
                or not name.endswith((".weight", ".bias"))
            ):
                raise ValueError(f"Expected a BF16 draft projection of shape {shape} for {name}")
            if name.endswith(".weight"):
                if name not in expected:
                    raise ValueError(f"Unexpected or duplicate draft projection {name}")
                expected.remove(name)
            weight = weight.unflatten(0, (heads, dim)).repeat_interleave(copies, dim=0).flatten(0, 1)
        yield name, weight
    if expected:
        raise ValueError(f"Missing draft projections: {sorted(expected)}")


def _validate_execution(config, allow_acl_graph):
    if config.model_config.enforce_eager:
        return
    mode = getattr(getattr(config, "compilation_config", None), "cudagraph_mode", None)
    # Legacy image patches do not install the V2 graph metadata hooks.
    if not allow_acl_graph or getattr(mode, "name", None) != "FULL_DECODE_ONLY":
        raise ValueError("GLM-5.4 requires eager execution or native FULL_DECODE_ONLY")


def validate_context_parallel(vllm_config, *, allow_acl_graph=False):
    parallel = vllm_config.parallel_config
    pcp = parallel.prefill_context_parallel_size
    dcp = parallel.decode_context_parallel_size
    tp = parallel.tensor_parallel_size
    # DCP reuses TP ranks without PCP. Otherwise it spans PCP or TP x PCP.
    if min(pcp, dcp, tp) < 1 or (tp % dcp != 0 if pcp == 1 else dcp not in (1, pcp, pcp * tp)):
        raise ValueError(f"GLM-5.4 invalid context parallel layout: TP={tp}, PCP={pcp}, DCP={dcp}")
    if pcp == dcp == 1:
        return
    _validate_execution(vllm_config, allow_acl_graph)
    spec = vllm_config.speculative_config
    if spec is None:
        return
    draft_dcp = getattr(spec, "draft_decode_context_parallel_size", None)
    if draft_dcp is None:
        draft_dcp = 1 if spec.method == "dflash" else dcp
    if draft_dcp not in (1, dcp):
        raise ValueError("GLM-5.4 draft DCP must be 1 or match target DCP")
    if draft_dcp > 1 and (spec.method == "dflash" or (pcp > 1 and dcp != pcp)):
        raise ValueError("GLM-5.4 requires draft_decode_context_parallel_size=1 for this draft layout")


def validate_ascend_draft(vllm_config, layout, *, allow_acl_graph=False, native_pd=False):
    spec = vllm_config.speculative_config
    if spec is None or getattr(spec, "method", None) == "mtp":
        return
    if getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None) == "int8":
        if getattr(spec, "kv_cache_dtype", None) not in ("auto", "bfloat16"):
            raise ValueError("GLM-5.4 C8 requires independent draft kv_cache_dtype=auto or bfloat16")
        if getattr(getattr(spec, "draft_model_config", None), "quantization", None) == "ascend":
            raise ValueError("Do not inherit Ascend W8A8 quantization in a BF16 draft")
    check_target_layout(vllm_config.model_config.hf_text_config, layout)
    method = getattr(spec, "method", None)
    draft = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
    parallel = vllm_config.parallel_config
    width = vllm_config.model_config.hf_text_config.hidden_size
    # The image restores the GLM MLA architecture after Speculators conversion.
    # Upstream only recognizes the Qwen3 DSpark backbone.
    glm_mla = method == "dspark" and (getattr(draft, "architectures", None) or [])[:1] == ["Glm5DSparkForCausalLM"]
    pp = parallel.pipeline_parallel_size
    if pp == 4 and (
        layout.cycles != 2
        or layout.loop_layers % 2
        or parallel.data_parallel_size != 1
        or parallel.enable_expert_parallel
    ):
        raise ValueError("GLM-5.4 PP4 drafts require two equal loop halves, DP=1 and EP disabled")
    if validate_glm_loop_draft is None or glm_mla or pp == 4:
        _validate_image_draft(method, draft, layout.effective_layers, width, glm_mla=glm_mla)
    else:
        validate_glm_loop_draft(
            method,
            draft,
            effective_layers=layout.effective_layers,
            hidden_size=width,
            pipeline_parallel_size=parallel.pipeline_parallel_size,
        )
    if pp not in (1, 4):
        raise ValueError("GLM-5.4 draft decoding requires PP=1 or PP=4")
    _validate_execution(vllm_config, allow_acl_graph)
    validate_context_parallel(vllm_config, allow_acl_graph=allow_acl_graph)
    if not native_pd and (
        vllm_config.kv_transfer_config is not None
        or getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None
    ):
        raise ValueError("GLM-5.4 draft decoding requires a local cache without HiSparse")
    overrides = getattr(vllm_config.model_config, "hf_overrides", None)
    override = overrides.get("aux_hidden_state") if isinstance(overrides, dict) else None
    for source in (getattr(draft, "aux_hidden_state", None), override):
        if source not in (None, "residual"):
            raise ValueError(f"Unsupported GLM Loop aux_hidden_state={source!r}")
    options = getattr(draft, "dflash_config", None) or {}
    if options.get("use_aux_hidden_state", getattr(draft, "use_aux_hidden_state", True)) is False:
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
    if DFlashKVLayout is not None:
        layout = DFlashKVLayout(draft.num_attention_heads, draft.num_key_value_heads, tp)
        if layout.projection_heads != draft.num_key_value_heads and (
            getattr(spec.draft_model_config, "quantization", None) or getattr(draft, "quantization_config", None)
        ):
            raise ValueError("Uneven DFlash KV partitioning requires unquantized draft projections")
        return
    # Older images need whole-head replication before the native TP loader.
    kv = draft.num_key_value_heads * _kv_copies(draft, tp)
    if draft.num_attention_heads % tp or (kv % tp and tp % kv):
        raise ValueError(f"Draft head layout ({draft.num_attention_heads} Q, {kv} KV) is incompatible with TP={tp}")


def draft_group_layouts(runner, cache_config):
    from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts

    layouts = {}
    for gid in runner.draft_kv_cache_group_ids:
        if not 0 <= gid < len(cache_config.kv_cache_groups):
            raise ValueError("Invalid GLM-5.4 draft group ID")
        group = cache_config.kv_cache_groups[gid]
        layouts[gid] = get_group_layer_layouts(group)
        if set(layouts[gid]) != set(group.layer_names):
            raise ValueError("Missing GLM-5.4 draft layer layout")
    return layouts


def check_draft_bindings(runner, layouts):
    """Validate the final MRV2 group ordering, including the implicit single-group map."""
    names = runner.model.get_draft_kv_cache_layer_names()
    groups = tuple(runner.draft_kv_cache_group_ids)
    if not names or len(set(names)) != len(names) or len(set(groups)) != len(groups):
        raise ValueError("Missing or duplicate draft KV owner")
    if any(g < 0 for g in groups) or set(groups) != set(layouts):
        raise ValueError("Invalid draft KV group IDs")
    if runner._context_slot_mappings.ndim != 2 or runner._context_slot_mappings.shape[0] != len(groups):
        raise ValueError("Missing draft KV slot mappings")
    indices = runner._layer_group_idx
    if indices is None and len(groups) == 1:
        indices = [0] * len(names)
    if indices is None or len(indices) != len(names) or set(indices) != set(range(len(groups))):
        raise ValueError("Invalid layer to KV group mapping")
    for i, gid in enumerate(groups):
        members = {name for name, idx in zip(names, indices) if idx == i}
        if set(layouts[gid]) != members:
            raise ValueError(f"Unexpected draft KV members for group {gid}")
        sizes = getattr(getattr(runner, "block_tables", None), "block_sizes", None)
        if sizes is not None and (gid >= len(sizes) or any(p.block_size != sizes[gid] for p in layouts[gid].values())):
            raise ValueError(f"Draft block table size mismatch for group {gid}")
        # The speculator may run DCP=1 under a sharded target. Check the
        # resolved draft world, since its slot writer uses those coordinates.
        draft_dcp = getattr(runner, "dcp_size", 1)
        if draft_dcp > 1 and not all(page.dcp_sharded for page in layouts[gid].values()):
            raise ValueError("GLM-5.4 sharded draft requires DCP-owned KV pages")
        check_c8_draft_cache(runner.vllm_config, layouts[gid], members)
    return names, [layouts[groups[idx]][name] for name, idx in zip(names, indices)]


def _split_mla_geometry(spec, source=(None, None)):
    """Only unpacked BF16 latent/RoPE storage can back another BF16 group."""
    import torch

    # Loop windows inherit the physical owner's split and do not repeat these fields.
    rank = getattr(spec, "kv_lora_rank", None) or source[0]
    rope = getattr(spec, "qk_rope_head_dim", None) or source[1]
    if (
        not rank
        or not rope
        or spec.dtype != torch.bfloat16
        or spec.head_size != rank + rope
        or spec.num_kv_heads != 1
        or spec.page_size_bytes != spec.block_size * spec.head_size * 2
        or getattr(spec, "num_states", spec.block_size) != spec.block_size
        or any(
            getattr(spec, key, False)
            for key in (
                "uses_packed_sfa_main_cache",
                "cache_sparse_sfa_c8",
                "cache_sparse_sfa_turboquant",
                "cache_sparse_sfa_hif8",
                "store_on_host",
                "dcp_sharded",
            )
        )
    ):
        return None
    return rank, rope, spec.block_size


def place_draft_slots(slots, layouts, draft_groups, dense):
    """Match distinct draft owners within a group to disjoint pool slots.

    GLM's hybrid allocator already shares physical IDs across groups. Only
    different groups with disjoint live block IDs may use a common slot.
    """
    import torch

    if not draft_groups:
        return
    candidates = {}
    for key, owners in slots.items():
        if key[0] != "mla":
            continue
        geometry = _split_mla_geometry(layouts[owners[0]])
        if geometry and all(_split_mla_geometry(layouts[n], geometry) == geometry for n in owners):
            candidates[key] = geometry

    for group in draft_groups:
        free = dict(candidates)
        for name in sorted(group, key=lambda n: -layouts[n].page_size_bytes):
            spec = layouts[name]
            size = spec.page_size_bytes
            if dense(spec):
                if spec.head_size != spec.head_size_v or size != spec.real_page_size_bytes:
                    raise ValueError("GLM-5.4 draft attention needs equal, unpadded K and V pages")
                compatible = (
                    spec.dtype == torch.bfloat16
                    and not getattr(spec, "dcp_sharded", False)
                    and getattr(spec, "num_states", spec.block_size) == spec.block_size
                    and size == 4 * spec.block_size * spec.num_kv_heads * spec.head_size
                )
                fits = [
                    key
                    for key, (rank, _, block) in free.items()
                    if compatible and block == spec.block_size and 2 * block * rank >= size
                ]
            else:
                geometry = _split_mla_geometry(spec)
                fits = [key for key, shape in free.items() if shape == geometry]
            if fits:
                key = min(fits, key=lambda k: free[k][0])
                del free[key]
            else:
                key = ("draft", size, name, 0)
            slots.setdefault(key, []).append(name)


class SharedDraftKV:
    """One dense draft view over a split MLA latent allocation (never the RoPE component)."""

    def __init__(self, latent, num_blocks, spec):
        if num_blocks <= 0 or latent.element_size() != 1 or not latent.is_contiguous():
            raise ValueError("Invalid GLM-5.4 latent storage")
        self.raw = latent
        self.stride, remainder = divmod(latent.numel(), num_blocks)
        if remainder or self.stride < spec.page_size_bytes or self.stride % spec.dtype.itemsize:
            raise ValueError("Invalid GLM-5.4 draft block stride")


def check_dflash2_runtime(runner, layouts):
    """Check the actual bindings after attention setup, before writing the first block."""
    import torch

    spec = runner.vllm_config.speculative_config
    draft = runner.model.config
    names, pages = check_draft_bindings(runner, layouts)
    if len(names) != draft.num_hidden_layers:
        raise ValueError("GLM-5.4 DFlash2 requires one KV owner per draft layer")
    for i, name in enumerate(names):
        page = pages[i]
        layer = runner.model.model.layers[i].self_attn
        if page is None or page.num_kv_heads != layer.num_kv_heads or page.head_size != layer.head_dim:
            raise ValueError(f"GLM-5.4 draft KV layout mismatch for {name}")
    # Context-only Prefill stores draft KV without allocating sampling logits.
    if getattr(runner, "context_kv_only", False) or spec.draft_sample_method != "probabilistic":
        return
    cache = runner.draft_logits
    if cache is None or getattr(cache, "row_mapping", None) is not None:
        raise ValueError("GLM-5.4 probabilistic verification requires replicated draft logits")
    scores = cache if isinstance(cache, torch.Tensor) else cache.values
    if scores.dtype != torch.float32 or scores.shape != (
        runner.max_num_reqs,
        runner.num_speculative_steps,
        runner.vocab_size,
    ):
        raise ValueError("Expected FP32 draft logits indexed by request, step and vocabulary")
    if runner.use_fp64_gumbel:
        raise ValueError("NPU DFlash2 sampling requires FP32 Gumbel noise")


def check_c8_draft_cache(config, specs, names):
    """Check actual draft pages after cache planning, including MLA DSpark."""
    if getattr(getattr(config, "cache_config", None), "cache_dtype", None) != "int8":
        return
    import torch

    for name in names:
        if specs[name].dtype != torch.bfloat16 or getattr(specs[name], "uses_packed_sfa_main_cache", False):
            raise ValueError(f"GLM-5.4 C8 requires BF16 draft cache pages for {name}")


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


# Keep captures local to the forward call, including nested model execution.
active_capture: ContextVar["ImageAuxCapture | None"] = ContextVar("glm54_capture", default=None)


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
