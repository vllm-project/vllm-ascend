# SPDX-License-Identifier: Apache-2.0
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from vllm_ascend.models import glm54_spec_decode as glm_spec
from vllm_ascend.models.glm54_spec_decode import (
    ImageAuxCapture,
    check_dflash2_runtime,
    expand_dflash2_weights,
    shard_dflash2_config,
    split_draft_groups,
    validate_ascend_draft,
)

BOUNDARIES = (82, 88, 94, 100, 106)
LAYOUT = SimpleNamespace(coda_start=82, effective_layers=106, cycles=2, loop_layers=28)


def config():
    draft = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        hidden_size=6144,
        num_attention_heads=96,
        num_key_value_heads=12,
        eagle_aux_hidden_state_layer_ids=BOUNDARIES,
        dflash_config={"target_layer_ids": [81, 87, 93, 99, 105]},
    )
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash", draft_model_config=SimpleNamespace(hf_config=draft)),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=4,
        ),
        kv_transfer_config=None,
        model_config=SimpleNamespace(enforce_eager=True, hf_text_config=SimpleNamespace(hidden_size=6144)),
    )


def test_config():
    cfg = config()
    validate_ascend_draft(cfg, LAYOUT)
    cfg.speculative_config.draft_model_config.hf_config.eagle_aux_hidden_state_layer_ids = None
    validate_ascend_draft(cfg, LAYOUT)
    cfg.speculative_config = SimpleNamespace(method="mtp")
    validate_ascend_draft(cfg, LAYOUT)
    cfg.speculative_config = None
    validate_ascend_draft(cfg, LAYOUT)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("architectures", ["DFlashDraftModel"], "matching draft"),
        ("hidden_size", 4096, "width"),
        ("eagle_aux_hidden_state_layer_ids", [-1, 88], "boundaries in"),
        ("eagle_aux_hidden_state_layer_ids", [82, 107], "boundaries in"),
        ("eagle_aux_hidden_state_layer_ids", [82, 82], "strictly increasing"),
        ("eagle_aux_hidden_state_layer_ids", [106, 82], "strictly increasing"),
        ("eagle_aux_hidden_state_layer_ids", [82, 89, 94, 100, 106], "disagree"),
        ("dflash_config", {"target_layer_ids": ["81"]}, "integers"),
    ],
)
def test_incompatible_draft(field, value, message):
    cfg = config()
    draft = cfg.speculative_config.draft_model_config.hf_config
    if field == "eagle_aux_hidden_state_layer_ids" and message != "disagree":
        draft.dflash_config = {}
    setattr(draft, field, value)
    with pytest.raises(ValueError, match=message):
        validate_ascend_draft(cfg, LAYOUT)


@pytest.mark.parametrize("tp", [8, 16])
def test_incompatible_target_tp(tp, monkeypatch):
    monkeypatch.setattr(glm_spec, "DFlashKVLayout", None)
    cfg = config()
    cfg.parallel_config.tensor_parallel_size = tp
    with pytest.raises(ValueError, match="12 KV"):
        validate_ascend_draft(cfg, LAYOUT)


@pytest.mark.parametrize("key", ["target_layer_ids", "dspark_target_layer_ids"])
def test_dspark_layer_ids(key):
    cfg = config()
    cfg.speculative_config.method = "dspark"
    draft = cfg.speculative_config.draft_model_config.hf_config
    draft.architectures = ["Qwen3DSparkModel"]
    draft.dflash_config = {}
    draft.eagle_aux_hidden_state_layer_ids = None
    setattr(draft, key, [0, 25, 53, 81, 105])
    validate_ascend_draft(cfg, LAYOUT)
    cfg.speculative_config.method = "dflash"
    with pytest.raises(ValueError, match="matching draft"):
        validate_ascend_draft(cfg, LAYOUT)


def mla_config():
    cfg = config()
    cfg.speculative_config.method = "dspark"
    cfg.parallel_config.tensor_parallel_size = 16
    cfg.speculative_config.draft_model_config.hf_config = SimpleNamespace(
        architectures=["Glm5DSparkForCausalLM"],
        hidden_size=2048,
        target_hidden_size=6144,
        num_hidden_layers=2,
        num_attention_heads=32,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        dspark_target_layer_ids=[0, 25, 53, 81, 105],
    )
    return cfg


@pytest.mark.parametrize("architecture", ["Qwen3DSparkModel", "Glm5DSparkForCausalLM"])
def test_offline_dspark_checks_resolved_engine(architecture):
    script = Path(__file__).resolve().parents[3] / "examples/offline_glm54_spec_decode.py"
    check = runpy.run_path(str(script))["check_engine_draft"]
    spec = mla_config().speculative_config
    spec.draft_model_config.hf_config.architectures = [architecture]
    check(None, None)
    check(spec, "dspark")
    with pytest.raises(RuntimeError, match="Baseline"):
        check(spec, None)
    with pytest.raises(RuntimeError, match="engine resolved"):
        check(config().speculative_config, "dspark")
    spec.draft_model_config.hf_config.architectures = ["DFlash2DraftModel"]
    with pytest.raises(RuntimeError, match="architecture"):
        check(spec, "dspark")


def test_glm_mla_dspark_without_gqa_heads():
    cfg = mla_config()
    validate_ascend_draft(cfg, LAYOUT)
    cfg.speculative_config.method = "dflash"
    with pytest.raises(ValueError, match="matching draft"):
        validate_ascend_draft(cfg, LAYOUT)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("num_attention_heads", 24, "TP=16"),
        ("num_hidden_layers", 0, "num_hidden_layers"),
        ("kv_lora_rank", None, "kv_lora_rank"),
        ("qk_rope_head_dim", False, "qk_rope_head_dim"),
        ("target_hidden_size", 4096, "width"),
        ("dspark_target_layer_ids", [81, 106], "boundaries"),
        ("eagle_aux_hidden_state_layer_ids", [1, 26, 54, 83, 106], "disagree"),
    ],
)
def test_glm_mla_dspark_invalid_config(field, value, message):
    cfg = mla_config()
    setattr(cfg.speculative_config.draft_model_config.hf_config, field, value)
    with pytest.raises(ValueError, match=message):
        validate_ascend_draft(cfg, LAYOUT)


def test_draft_tp_is_independent_of_target(monkeypatch):
    monkeypatch.setattr(glm_spec, "DFlashKVLayout", None)
    cfg = config()
    cfg.parallel_config.tensor_parallel_size = 16
    cfg.speculative_config.draft_tensor_parallel_size = 1
    validate_ascend_draft(cfg, LAYOUT)
    cfg.speculative_config.draft_tensor_parallel_size = 8
    with pytest.raises(ValueError, match="TP=8"):
        validate_ascend_draft(cfg, LAYOUT)


def test_dspark_invalid_source_and_override():
    cfg = mla_config()
    cfg.speculative_config.draft_model_config.hf_config.aux_hidden_state = "hc_mix"
    with pytest.raises(ValueError, match="aux_hidden_state"):
        validate_ascend_draft(cfg, LAYOUT)
    cfg.speculative_config.draft_model_config.hf_config.aux_hidden_state = None
    cfg.model_config.hf_overrides = {"aux_hidden_state": "block_input"}
    with pytest.raises(ValueError, match="aux_hidden_state"):
        validate_ascend_draft(cfg, LAYOUT)


def test_dspark_native_cache_policies():
    # Dense attention layers can have equal tensor shapes but different managers.
    configs = {
        name: SimpleNamespace(manager_config=policy, spec=SimpleNamespace(dcp_sharded=sharded))
        for name, policy, sharded in [
            ("a", None, False),
            ("b", 128, False),
            ("c", None, False),
            ("d", 512, False),
            ("e", 128, True),
        ]
    }
    names = list(configs)
    assert split_draft_groups(names, configs) == [["a", "c"], ["b"], ["d"], ["e"]]
    assert split_draft_groups(names, None) == [names]


def test_incomplete_capture():
    capture = ImageAuxCapture(SimpleNamespace(aux_hidden_state_layers=(0,)))
    with pytest.raises(RuntimeError, match="Incomplete"):
        capture.finish(torch.ones(2, 4))
    capture.states.append(torch.ones(1, 4))
    with pytest.raises(RuntimeError, match="Incomplete"):
        capture.finish(torch.ones(2, 4))


@pytest.mark.parametrize("method,architecture", [("dflash", "DFlash2DraftModel"), ("dspark", "Qwen3DSparkModel")])
@pytest.mark.parametrize("pcp,dcp", [(1, 2), (2, 1), (2, 2), (2, 8)])
def test_draft_context_parallel(method, architecture, pcp, dcp):
    cfg = config()
    cfg.parallel_config.prefill_context_parallel_size = pcp
    cfg.parallel_config.decode_context_parallel_size = dcp
    spec = cfg.speculative_config
    spec.method = method
    spec.draft_model_config.hf_config.architectures = [architecture]
    spec.draft_decode_context_parallel_size = 1
    validate_ascend_draft(cfg, LAYOUT)
    spec.draft_decode_context_parallel_size = dcp
    if dcp > 1 and (method == "dflash" or (pcp > 1 and pcp != dcp)):
        with pytest.raises(ValueError, match="draft_decode_context_parallel_size"):
            validate_ascend_draft(cfg, LAYOUT)
    else:
        validate_ascend_draft(cfg, LAYOUT)
    spec.draft_decode_context_parallel_size = 3
    with pytest.raises(ValueError, match="draft DCP"):
        validate_ascend_draft(cfg, LAYOUT)


@pytest.mark.parametrize("method", ["dflash", "dspark"])
@pytest.mark.parametrize("pcp,dcp", [(1, 1), (1, 4), (2, 2), (2, 8)])
def test_native_decode_graph(method, pcp, dcp):
    cfg = config()
    cfg.model_config.enforce_eager = False
    cfg.parallel_config.pipeline_parallel_size = 4
    cfg.parallel_config.data_parallel_size = 1
    cfg.parallel_config.enable_expert_parallel = False
    cfg.parallel_config.prefill_context_parallel_size = pcp
    cfg.parallel_config.decode_context_parallel_size = dcp
    cfg.speculative_config.draft_decode_context_parallel_size = 1
    cfg.speculative_config.method = method
    if method == "dspark":
        draft = cfg.speculative_config.draft_model_config.hf_config
        draft.architectures = ["Qwen3DSparkModel"]
        draft.dflash_config = {}
        draft.eagle_aux_hidden_state_layer_ids = None
        draft.target_layer_ids = [0, 25, 53, 81, 105]
    cfg.compilation_config = SimpleNamespace(cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"))
    validate_ascend_draft(cfg, LAYOUT, allow_acl_graph=True)
    with pytest.raises(ValueError, match="eager"):
        validate_ascend_draft(cfg, LAYOUT)
    cfg.compilation_config.cudagraph_mode.name = "FULL"
    with pytest.raises(ValueError, match="FULL_DECODE_ONLY"):
        validate_ascend_draft(cfg, LAYOUT, allow_acl_graph=True)


def test_local_eager_only():
    cfg = config()
    cfg.kv_transfer_config = object()
    with pytest.raises(ValueError, match="local cache"):
        validate_ascend_draft(cfg, LAYOUT)
    cfg.kv_transfer_config = None
    cfg.parallel_config.decode_context_parallel_size = 2
    validate_ascend_draft(cfg, LAYOUT)
    cfg.parallel_config.decode_context_parallel_size = 3
    with pytest.raises(ValueError, match="context parallel layout"):
        validate_ascend_draft(cfg, LAYOUT)


class Decoder:
    loop_layout = LAYOUT
    end_layer = 106

    def __init__(self, ids, sharded):
        self.aux_hidden_state_layers = ids
        self.sharded = sharded
        self.calls = []

    def _run_layers(self, positions, hidden, residual, start, end):
        for i in range(start, end):
            self.calls.append(i)
            if residual is None:
                residual = hidden[:1] if self.sharded else hidden
            else:
                residual.add_(hidden)
            hidden = torch.full_like(residual, i)
        return hidden, residual

    @staticmethod
    def _finish_region(hidden, residual, rows):
        stream = hidden if residual is None else hidden + residual
        # Simulate two identical shards. Keep local tensors sharded between captures.
        return stream.repeat(rows, 1) if stream.shape[0] != rows else stream

    def norm(self, hidden, residual):
        assert hidden.shape[0] == (1 if self.sharded else 2)
        residual.add_(hidden)
        return -residual, residual


def test_dspark_uses_committed_cycle_inputs():
    decoder = Decoder((1, 26, 54, 82, 106), False)
    capture = ImageAuxCapture(decoder)
    positions = torch.arange(2)
    stream = torch.ones(2, 4)
    for start, end in ((0, 26), (26, 54), (54, 82), (82, 106)):
        hidden, residual = capture.run(positions, stream.clone(), None, start, end)
        candidate = decoder._finish_region(hidden, residual, 2)
        stream = (stream + candidate) / 2 if start in (26, 54) else candidate
    capture.capture(hidden, residual, 2)
    first = 1 + sum(range(26))
    second = first + sum(range(26, 54)) / 2
    coda = second + sum(range(54, 82)) / 2
    assert decoder.calls == list(range(106))
    expected = [1, first, second, coda, coda + sum(range(82, 106))]
    for state, value in zip(capture.states, expected, strict=True):
        torch.testing.assert_close(state, torch.full_like(stream, value))


@pytest.mark.parametrize("ids", [BOUNDARIES, (88, 100), (106,), (82,)])
@pytest.mark.parametrize("sharded", [False, True])
def test_capture_and_unchanged_output(ids, sharded):
    decoder = Decoder(ids, sharded)
    stream = torch.full((2, 4), 53.0)
    capture = ImageAuxCapture(decoder)
    hidden, residual = capture.run(torch.arange(2), stream, None, 82, 106)
    if 106 in ids:
        capture.capture(hidden, residual, 2)
    output = decoder._finish_region(decoder.norm(hidden, residual)[0], None, 2)
    aux = capture.states
    assert decoder.calls == list(range(82, 106))
    assert len(aux) == len(ids)
    for state, boundary in zip(aux, ids):
        torch.testing.assert_close(state, torch.full_like(output, 53 + sum(range(82, boundary))))
    torch.testing.assert_close(output, torch.full((2, 4), -float(53 + sum(range(82, 106)))))


@pytest.mark.parametrize(("tp", "expanded"), [(8, 24), (16, 48)])
def test_replicated_kv_preserves_grouped_attention(tmp_path, tp, expanded):
    script = Path(__file__).resolve().parents[3] / "examples/glm54_spec_decode/prepare_dflash2.py"
    prepare = runpy.run_path(str(script))["prepare"]
    text = dict(num_attention_heads=96, num_key_value_heads=12, head_dim=4, num_hidden_layers=1)
    raw = dict(architectures=["DFlash2DraftModel"], transformer_layer_config=text)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    generator = torch.Generator().manual_seed(42)
    weights = {
        f"layers.0.self_attn.{p}_proj.weight": torch.randn(n * 4, 8, generator=generator).bfloat16()
        for p, n in [("q", 96), ("k", 12), ("v", 12)]
    }
    save_file(weights, tmp_path / "model.safetensors")
    dest = tmp_path / "expanded"
    prepare(tmp_path, dest, tp)
    config = json.loads((dest / "config.json").read_text(encoding="utf-8"))
    assert config["transformer_layer_config"]["num_key_value_heads"] == expanded
    inputs = torch.randn(5, 8, generator=generator)

    def attention(state, ranks):
        def project(p):
            weight = state[f"layers.0.self_attn.{p}_proj.weight"].float()
            return (inputs @ weight.T).view(5, -1, 4).transpose(0, 1).chunk(ranks)

        outputs = []
        for q, k, v in zip(project("q"), project("k"), project("v"), strict=True):
            copies = len(q) // len(k)
            outputs.append(
                torch.nn.functional.scaled_dot_product_attention(
                    q, k.repeat_interleave(copies, 0), v.repeat_interleave(copies, 0)
                )
            )
        return torch.cat(outputs)

    torch.testing.assert_close(attention(load_file(dest / "model.safetensors"), tp), attention(weights, 1))
    with pytest.raises(FileExistsError):
        prepare(tmp_path, dest, tp)


def test_acceptance_includes_bonus_and_sums_counters():
    script = Path(__file__).resolve().parents[3] / "examples/offline_glm54_spec_decode.py"
    report = runpy.run_path(str(script))["report_acceptance"]
    metrics = [
        SimpleNamespace(name=f"vllm:spec_decode_num_{key}", value=value)
        for key, value in [("drafts", 2), ("drafts", 3), ("draft_tokens", 35), ("accepted_tokens", 12)]
    ]
    assert report(metrics) == pytest.approx(3.4)
    metrics[-1].value = 0
    assert report(metrics, require_acceptance=False) == 1
    with pytest.raises(RuntimeError, match="No accepted"):
        report(metrics)
    with pytest.raises(RuntimeError, match="Missing"):
        report(metrics[:-1])
    metrics[-1].value = 36
    with pytest.raises(RuntimeError, match="Invalid"):
        report(metrics)


@pytest.mark.parametrize(("tp", "copies"), [(8, 2), (16, 4)])
def test_dflash2_load_time_sharding(tp, copies, monkeypatch):
    monkeypatch.setattr(glm_spec, "DFlashKVLayout", None)
    cfg = config()
    cfg.parallel_config.tensor_parallel_size = tp
    model = cfg.speculative_config.draft_model_config
    hf = model.hf_config
    hf.head_dim = 64
    hf.num_hidden_layers = 5
    model.hf_text_config = hf
    validate_ascend_draft(cfg, LAYOUT)
    local, factor = shard_dflash2_config(cfg, tp)
    assert factor == copies
    expanded = local.speculative_config.draft_model_config.hf_config
    assert expanded.num_key_value_heads == 3 * tp
    assert hf.num_key_value_heads == 12
    assert local.speculative_config.draft_model_config.hf_text_config is expanded
    assert shard_dflash2_config(local, tp)[1] == 1
    # Tiny projections preserve the real head layout and all five layers.
    expanded.hidden_size = 2
    weight = torch.arange(12).bfloat16().repeat_interleave(64).view(-1, 1).expand(-1, 2)
    weights = {f"layers.{i}.self_attn.{p}_proj.weight": weight for i in range(5) for p in ("k", "v")}
    weights["fc.weight"] = torch.ones(2, 10)
    loaded = dict(expand_dflash2_weights(weights.items(), copies, expanded))
    assert loaded["fc.weight"] is weights["fc.weight"]
    for key in weights:
        if key == "fc.weight":
            continue
        heads = loaded[key].view(tp, 3, 64, 2)[:, :, 0, 0]
        assignments = heads.repeat_interleave(96 // tp // 3, dim=1)
        torch.testing.assert_close(assignments.flatten(), torch.arange(96).div(8, rounding_mode="floor").bfloat16())
    with pytest.raises(ValueError, match="Missing"):
        list(expand_dflash2_weights([], copies, expanded))
    with pytest.raises(ValueError, match="BF16"):
        list(expand_dflash2_weights([("layers.0.self_attn.k_proj.weight", weight.float())], copies, expanded))


def test_dflash2_block_cache_bindings():
    cfg = config()
    cfg.speculative_config.draft_sample_method = "probabilistic"
    names = [f"draft.{i}" for i in range(5)]
    attn = SimpleNamespace(num_kv_heads=3, head_dim=64)
    model = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=5),
        get_draft_kv_cache_layer_names=lambda: names,
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)] * 5),
    )
    cache = SimpleNamespace(values=torch.full((2, 7, 32), -torch.inf), row_mapping=None)
    runner = SimpleNamespace(
        vllm_config=cfg,
        model=model,
        draft_kv_cache_group_ids=[3],
        _context_slot_mappings=torch.zeros(1, 8, dtype=torch.int32),
        _layer_group_idx=[0] * 5,
        draft_logits=cache,
        max_num_reqs=2,
        num_speculative_steps=7,
        vocab_size=32,
        use_fp64_gumbel=False,
    )
    pages = {3: {name: SimpleNamespace(num_kv_heads=3, head_size=64) for name in names}}
    check_dflash2_runtime(runner, pages)
    runner.context_kv_only = True
    runner.draft_logits = None
    check_dflash2_runtime(runner, pages)
    runner.context_kv_only = False
    runner.draft_logits = cache
    cache.row_mapping = torch.tensor([1, 0])
    with pytest.raises(ValueError, match="replicated"):
        check_dflash2_runtime(runner, pages)
    cache.row_mapping = None
    cache.values = cache.values.half()
    with pytest.raises(ValueError, match="FP32"):
        check_dflash2_runtime(runner, pages)
    cfg.speculative_config.draft_sample_method = "greedy"
    runner.draft_logits = None
    check_dflash2_runtime(runner, pages)
    pages[3][names[-1]].num_kv_heads = 12
    with pytest.raises(ValueError, match="KV layout"):
        check_dflash2_runtime(runner, pages)


def test_block_acceptance_prefix():
    script = Path(__file__).resolve().parents[3] / "examples/offline_glm54_spec_decode.py"
    report = runpy.run_path(str(script))["report_acceptance"]
    metrics = [
        SimpleNamespace(name=f"vllm:spec_decode_num_{k}", value=v)
        for k, v in [("drafts", 3), ("draft_tokens", 21), ("accepted_tokens", 6)]
    ]
    metrics.append(SimpleNamespace(name="vllm:spec_decode_num_accepted_tokens_per_pos", values=[3, 2, 1, 0, 0, 0, 0]))
    assert report(metrics, steps=7) == 3
    with pytest.raises(RuntimeError, match="budget"):
        report(metrics, steps=6)
    metrics[-1].values = [3, 1, 2, 0, 0, 0, 0]
    with pytest.raises(RuntimeError, match="prefix"):
        report(metrics, steps=7)


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize(("method", "arch"), [("dflash", "DFlash2DraftModel"), ("dspark", "Qwen3DSparkModel")])
def test_native_loader_keeps_original_kv(tp, method, arch, monkeypatch):
    cfg = config()
    cfg.parallel_config.tensor_parallel_size = tp
    draft = cfg.speculative_config.draft_model_config
    draft.hf_config.head_dim = 64
    cfg.speculative_config.method = method
    draft.hf_config.architectures = [arch]
    if glm_spec.DFlashKVLayout is None:
        # Model an upgraded core while testing on the pinned release.
        def layout(q, kv, degree):
            assert (q, kv, degree) == (96, 12, tp)
            return SimpleNamespace(projection_heads=3 * degree)

        monkeypatch.setattr(glm_spec, "DFlashKVLayout", layout)
    validate_ascend_draft(cfg, LAYOUT)
    local, copies = shard_dflash2_config(cfg, tp)
    assert local is cfg and copies == 1
    assert draft.hf_config.num_key_value_heads == 12
    draft.quantization = "fp8"
    with pytest.raises(ValueError, match="unquantized"):
        validate_ascend_draft(cfg, LAYOUT)


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("packed", [False, True])
def test_dspark_legacy_shards_only_attention(tp, packed, monkeypatch):
    monkeypatch.setattr(glm_spec, "DFlashKVLayout", None)
    cfg = config()
    cfg.parallel_config.tensor_parallel_size = tp
    cfg.speculative_config.method = "dspark"
    draft = cfg.speculative_config.draft_model_config.hf_config
    draft.architectures = ["Qwen3DSparkModel"]
    draft.dflash_config = {}
    draft.num_attention_heads = 48
    draft.num_hidden_layers = 1
    draft.head_dim = 4
    validate_ascend_draft(cfg, LAYOUT)
    local, copies = shard_dflash2_config(cfg, tp)
    expanded = local.speculative_config.draft_model_config.hf_config
    assert copies == tp // 4
    assert expanded.num_key_value_heads == 3 * tp
    assert draft.num_key_value_heads == 12
    assert shard_dflash2_config(local, tp)[1] == 1
    prefix = "layers.0.self_attn."
    weights = {"markov_head.markov_w1.weight": torch.ones(4, 2), "confidence_head.proj.bias": torch.ones(1)}
    for suffix, shape in (("weight", (6144,)), ("bias", ())):
        heads = torch.arange(72, dtype=torch.bfloat16).repeat_interleave(4)
        data = heads.view(-1, *([1] * len(shape))).expand(-1, *shape)
        if packed:
            weights[f"{prefix}qkv_proj.{suffix}"] = data
        else:
            for key, part in zip("qkv", data.split([192, 48, 48]), strict=True):
                weights[f"{prefix}{key}_proj.{suffix}"] = part
    loaded = dict(expand_dflash2_weights(weights.items(), copies, expanded))
    for name in ("markov_head.markov_w1.weight", "confidence_head.proj.bias"):
        assert loaded[name] is weights[name]
    for key, start in (("q", 0), ("k", 48), ("v", 60)):
        for suffix in ("weight", "bias"):
            heads = loaded[f"{prefix}{key}_proj.{suffix}"].reshape(tp, -1, 4, *(() if suffix == "bias" else (6144,)))
            ids = heads.flatten(2)[:, :, 0].repeat_interleave(48 // tp // heads.size(1), 1)
            expected = torch.arange(48) // (1 if key == "q" else 4) + start
            torch.testing.assert_close(ids.flatten(), expected.bfloat16())


@pytest.mark.parametrize("layers", [(), (1, 26, 54, 82, 106), BOUNDARIES])
def test_image_capture_order(layers):
    assert glm_spec.validate_capture_layers(layers, 106) == layers


@pytest.mark.parametrize("layers", [(0, 107), (1, 1), (82, 54), (False,)])
def test_image_bad_capture_order(layers):
    with pytest.raises(ValueError, match="boundaries"):
        glm_spec.validate_capture_layers(layers, 106)


def test_glm_core_expanded_layout():
    cfg = config()
    text = cfg.model_config.hf_text_config
    text.loop_prelude_layers, text.loop_layers, text.loop_cycles, text.loop_coda_layers = 26, 28, 2, 24
    text.num_hidden_layers = 78
    validate_ascend_draft(cfg, LAYOUT)
    text.num_hidden_layers = 106
    with pytest.raises(ValueError, match="marker"):
        validate_ascend_draft(cfg, LAYOUT)
    text.loop_physical_num_hidden_layers = 78
    validate_ascend_draft(cfg, LAYOUT)
    assert text.num_hidden_layers == 106
    text.loop_physical_num_hidden_layers = 106
    with pytest.raises(ValueError, match="layer counts"):
        validate_ascend_draft(cfg, LAYOUT)
