# SPDX-License-Identifier: Apache-2.0
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

if find_spec("vllm.v1.worker.gpu.spec_decode.dmtp") is None:
    pytest.skip("Requires upstream DMTP support from vLLM #71185", allow_module_level=True)

from vllm.v1.worker.gpu.spec_decode.dmtp.config import DMTP_ARCHITECTURES  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.speculator_config import get_custom_speculator_config_class  # noqa: E402

from vllm_ascend import register_model  # noqa: E402
from vllm_ascend.worker.v2.spec_decode.dmtp.config import (  # noqa: E402
    AscendDMTPSpeculatorConfig,
    validate_dmtp_engine_config,
)


def test_custom_method_registration_and_request_validation():
    register_model()
    register_model()  # Plugin re-entry must not replace or duplicate upstream registration.
    assert get_custom_speculator_config_class("dmtp") is AscendDMTPSpeculatorConfig
    assert AscendDMTPSpeculatorConfig.draft_kv_depends_on_lookahead
    spec = SimpleNamespace(
        custom_method="dmtp", num_speculative_tokens=7, prefill_context_kv_only=False, draft_model_config=None
    )
    assert AscendDMTPSpeculatorConfig(spec).num_lookahead_tokens == 8
    model = MagicMock(max_logprobs=5)
    model.get_vocab_size.return_value = 248320
    SamplingParams(temperature=0).verify(model, spec, None, None)
    SamplingParams(temperature=0.8).verify(model, spec, None, None)
    with pytest.raises(VLLMValidationError, match="logprobs"):
        SamplingParams(temperature=0, logprobs=6).verify(model, spec, None, None)


@pytest.mark.parametrize("architecture", DMTP_ARCHITECTURES)
def test_dmtp_checkpoint_cannot_fall_through_to_vanilla_dflash(architecture):
    draft = SimpleNamespace(architectures=[architecture])
    spec = SimpleNamespace(custom_method=None, draft_model_config=draft)
    with pytest.raises(ValueError, match="method='dmtp'"):
        validate_dmtp_engine_config(SimpleNamespace(speculative_config=spec))


@pytest.fixture
def dmtp_config():
    parallel = SimpleNamespace(
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    target = SimpleNamespace(
        dtype=torch.bfloat16,
        quantization=None,
        hf_text_config=SimpleNamespace(
            model_type="qwen3_5_text", mtp_num_hidden_layers=1, hidden_size=4096, num_hidden_layers=32, vocab_size=512
        ),
    )
    draft = SimpleNamespace(
        architectures=["DFlash2T1ResidualDraftModel"],
        max_model_len=3072,
        dtype=torch.bfloat16,
        quantization=None,
        hf_config=SimpleNamespace(
            hidden_size=4096,
            num_hidden_layers=3,
            vocab_size=512,
            dflash_config={
                "mtp_prefix_rank": 64,
                "target_layer_ids": [0, 12, 25],
                "block_size": 8,
                "known_prefix_tokens": 2,
                "mtp_t1_residual": True,
                "mtp_t1_input_slot": 1,
                "mtp_proposal_token_count": 1,
                "dflash_proposal_token_count": 6,
                "block_attention": "bidirectional",
                "context_kv_boundary": "strictly_before_anchor",
                "mtp_prefix_injection": "add_to_t1_input_embedding",
            },
        ),
    )
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            custom_method="dmtp",
            draft_parallel_config=SimpleNamespace(**vars(parallel)),
            target_model_config=target,
            draft_model_config=draft,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
            enable_adaptive_verification=False,
            kv_cache_dtype=None,
            num_speculative_tokens_per_batch_size=None,
            num_speculative_tokens=7,
            prefill_context_kv_only=False,
        ),
        model_config=SimpleNamespace(enforce_eager=True, max_model_len=3072, multimodal_config=None),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
        parallel_config=parallel,
        kv_transfer_config=None,
        lora_config=None,
    )


def test_accepts_compatible_dmtp_checkpoint(dmtp_config):
    validate_dmtp_engine_config(dmtp_config)
    draft = dmtp_config.speculative_config.draft_model_config.hf_config
    draft.target_hidden_size = 4096
    draft.num_target_layers = 32
    draft.dflash_config.update(
        native_hidden_layer=31, draft_layer_context_windows=[3072, 4096, 8192], hidden_norm_zero_centered_gamma=False
    )
    validate_dmtp_engine_config(dmtp_config)


def test_low_rank_export_uses_the_checkpoint_window_for_each_layer(dmtp_config):
    from vllm.model_executor.models.qwen3_dflash import _resolve_layer_attention

    spec = dmtp_config.speculative_config
    spec.draft_model_config.architectures = ["DFlash2T1LowRankResidualDraftModel"]
    hf = spec.draft_model_config.hf_config
    hf.max_position_embeddings = 3072
    hf.layer_types = ["full_attention"] * 3
    del hf.dflash_config["block_attention"]
    hf.dflash_config.update(mtp_prefix_activation="none", draft_layer_context_windows=[1024, None, 3072])
    AscendDMTPSpeculatorConfig.apply_options(spec)
    validate_dmtp_engine_config(dmtp_config)
    assert [_resolve_layer_attention(hf, i) for i in range(3)] == [(1024, False), (None, False), (None, False)]


@pytest.mark.parametrize("architecture", DMTP_ARCHITECTURES)
def test_qwen_fa3_applies_to_both_dmtp_components_only(dmtp_config, architecture, monkeypatch):
    from vllm.compilation import backends

    from vllm_ascend.attention import backend_selector as platform

    profile = SimpleNamespace(flash_attn_npu_3_models={platform.FlashAttentionNpu3Model.QWEN})
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: profile)
    dmtp_config.model_config.hf_config = SimpleNamespace(architectures=["Qwen3_5ForConditionalGeneration"])
    spec = dmtp_config.speculative_config
    spec.method = "dflash"
    spec.draft_model_config.architectures = [architecture]
    for tag in ("backbone", "dflash_head", "dmtp_native_mtp"):
        monkeypatch.setattr(backends, "model_tag", tag)
        assert platform._uses_qwen_fa3(dmtp_config)
    monkeypatch.setattr(backends, "model_tag", "unrelated_head")
    assert not platform._uses_qwen_fa3(dmtp_config)
    monkeypatch.setattr(backends, "model_tag", "dmtp_native_mtp")
    spec.custom_method = None
    spec.draft_model_config.architectures = ["DFlash2DraftModel"]
    assert not platform._uses_qwen_fa3(dmtp_config)


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_experimental_engine_options_are_not_rejected(dmtp_config, tp_size):
    config = dmtp_config
    config.parallel_config.tensor_parallel_size = tp_size
    config.speculative_config.draft_parallel_config.tensor_parallel_size = tp_size
    config.scheduler_config.async_scheduling = True
    config.cache_config.enable_prefix_caching = True
    config.model_config.multimodal_config = SimpleNamespace(language_model_only=False)
    validate_dmtp_engine_config(config)


@pytest.mark.parametrize("count", [1, 3, 5, 7])
def test_ascend_preserves_the_proposal_count_validated_by_core(dmtp_config, count):
    # The paired core owns the checkpoint's draft width and prefix validation.
    spec = dmtp_config.speculative_config
    spec.num_speculative_tokens = count
    AscendDMTPSpeculatorConfig.apply_options(spec)
    assert AscendDMTPSpeculatorConfig(spec).num_lookahead_tokens == 8
    validate_dmtp_engine_config(dmtp_config)
    assert spec.num_speculative_tokens == count


@pytest.mark.parametrize(("target_tp", "draft_tp"), [(1, 2), (2, 1), (2, 4), (4, 2)])
def test_rejects_mismatched_target_and_draft_tp(dmtp_config, target_tp, draft_tp):
    dmtp_config.parallel_config.tensor_parallel_size = target_tp
    dmtp_config.speculative_config.draft_parallel_config.tensor_parallel_size = draft_tp
    with pytest.raises(ValueError, match="matching target and draft TP sizes"):
        validate_dmtp_engine_config(dmtp_config)


@pytest.mark.parametrize(
    "parallelism",
    ["pipeline_parallel_size", "data_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"],
)
def test_rejects_unsupported_parallelism(dmtp_config, parallelism):
    setattr(dmtp_config.parallel_config, parallelism, 2)
    with pytest.raises(ValueError, match="PP/DP/PCP/DCP of 1"):
        validate_dmtp_engine_config(dmtp_config)


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("draft_sample_method", "probabilistic", "greedy"),
        ("enable_adaptive_verification", True, "adaptive verification"),
    ],
)
def test_keeps_upstream_sampling_requirements(dmtp_config, option, value, message):
    spec = dmtp_config.speculative_config
    setattr(spec, option, value)
    with pytest.raises(ValueError, match=message):
        AscendDMTPSpeculatorConfig.apply_options(spec)


def test_rejects_synthetic_verification(dmtp_config):
    dmtp_config.speculative_config.rejection_sample_method = "synthetic"
    with pytest.raises(ValueError, match="standard verification"):
        validate_dmtp_engine_config(dmtp_config)


@pytest.mark.parametrize(
    ("name", "value"),
    [("hidden_size", 2048), ("target_hidden_size", 2048), ("vocab_size", 1024), ("num_target_layers", 48)],
)
def test_rejects_incompatible_target_dimensions(dmtp_config, name, value):
    setattr(dmtp_config.speculative_config.draft_model_config.hf_config, name, value)
    with pytest.raises(ValueError):
        validate_dmtp_engine_config(dmtp_config)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("native_hidden_layer", 30),
        ("mtp_prefix_rank", 0),
        ("mtp_prefix_rank", 2.5),
        ("target_layer_ids", [-1, 12]),
        ("target_layer_ids", [0, 32]),
        ("target_layer_ids", [12, 0]),
        ("target_layer_ids", [0, 0]),
        ("draft_layer_context_windows", [4096, 4096]),
        ("draft_layer_context_windows", [4096, 0, 4096]),
        ("draft_layer_context_windows", [4096, -1, 4096]),
        ("draft_layer_context_windows", [4096, True, 4096]),
    ],
)
def test_rejects_incompatible_draft_layout(dmtp_config, name, value):
    layout = dmtp_config.speculative_config.draft_model_config.hf_config.dflash_config
    layout[name] = value
    with pytest.raises(ValueError):
        validate_dmtp_engine_config(dmtp_config)


def test_checks_the_capture_layers_selected_by_vllm(dmtp_config):
    draft = dmtp_config.speculative_config.draft_model_config.hf_config
    draft.dflash_config["target_layer_ids"] = [40]
    draft.eagle_aux_hidden_state_layer_ids = [0, 13, 32]
    validate_dmtp_engine_config(dmtp_config)
    draft.dflash_config["target_layer_ids"] = [0, 12, 25]
    draft.eagle_aux_hidden_state_layer_ids = [33]
    with pytest.raises(ValueError):
        validate_dmtp_engine_config(dmtp_config)


def test_uses_default_target_captures_when_context_projection_fits(dmtp_config):
    draft = dmtp_config.speculative_config.draft_model_config.hf_config
    del draft.dflash_config["target_layer_ids"]
    validate_dmtp_engine_config(dmtp_config)
    draft.num_hidden_layers = 4
    with pytest.raises(ValueError):
        validate_dmtp_engine_config(dmtp_config)


def test_uses_configured_draft_context_limit(dmtp_config):
    draft = dmtp_config.speculative_config.draft_model_config
    dmtp_config.model_config.max_model_len = 6144
    with pytest.raises(ValueError, match="3072"):
        validate_dmtp_engine_config(dmtp_config)
    draft.max_model_len = 6144
    validate_dmtp_engine_config(dmtp_config)


@pytest.mark.parametrize("length", [32768, 32769, 40960, 65536])
def test_dmtp_honors_resized_rotary_cache(dmtp_config, length):
    draft = dmtp_config.speculative_config.draft_model_config
    draft.max_model_len = 32768
    draft.hf_text_config = SimpleNamespace(max_position_embeddings=length)
    dmtp_config.model_config.max_model_len = length
    validate_dmtp_engine_config(dmtp_config)
    dmtp_config.model_config.max_model_len += 1
    with pytest.raises(ValueError, match=str(length)):
        validate_dmtp_engine_config(dmtp_config)


def test_rejects_non_bf16_draft(dmtp_config):
    dmtp_config.speculative_config.draft_model_config.dtype = torch.float16
    with pytest.raises(ValueError):
        validate_dmtp_engine_config(dmtp_config)


def test_non_eager_requires_fa3_and_bf16_kv_cache(dmtp_config, monkeypatch):
    from vllm_ascend.worker.v2.spec_decode.dmtp import config as module

    config = dmtp_config
    config.model_config.enforce_eager = False
    monkeypatch.setattr(module, "find_spec", lambda _: None)
    with pytest.raises(ValueError, match="requires flash_attn_npu_3"):
        validate_dmtp_engine_config(config)
    config.model_config.enforce_eager = True
    validate_dmtp_engine_config(config)
    config.model_config.enforce_eager = False
    config.speculative_config.kv_cache_dtype = "fp8"
    monkeypatch.setattr(module, "find_spec", lambda _: object())
    monkeypatch.setattr(
        module,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(flash_attn_npu_3_models={module.FlashAttentionNpu3Model.QWEN}),
    )
    with pytest.raises(ValueError, match="BF16 KV cache"):
        validate_dmtp_engine_config(config)
    config.speculative_config.kv_cache_dtype = None
    validate_dmtp_engine_config(config)
    config.scheduler_config.async_scheduling = True
    validate_dmtp_engine_config(config)


def test_mrv2_dispatches_dmtp_to_the_ascend_speculator(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode import init_speculator

    from vllm_ascend.worker.v2 import spec_decode
    from vllm_ascend.worker.v2.spec_decode.dmtp.speculator import AscendDMTPSpeculator

    spec = SimpleNamespace(custom_method="dmtp", enforce_eager=False, num_speculative_tokens=3)
    spec.speculator_config = AscendDMTPSpeculatorConfig(spec)
    config = SimpleNamespace(speculative_config=spec)
    device = torch.device("cpu")
    monkeypatch.setattr(AscendDMTPSpeculator, "__init__", lambda self, vllm_config, device: None)
    # K=3 must select the NPU class in the base runner's first construction.
    assert isinstance(init_speculator(config, device, None), AscendDMTPSpeculator)
    assert spec_decode.can_reuse_speculator(config)
    assert isinstance(spec_decode.init_speculator(config, device), AscendDMTPSpeculator)


@pytest.fixture
def qwen4_config(dmtp_config):
    spec = dmtp_config.speculative_config
    cfg = spec.target_model_config.hf_text_config
    cfg.model_type, cfg.hc_count, cfg.num_hidden_layers = "qwen4_exp_text", 4, 40
    draft = spec.draft_model_config.hf_config
    cfg.hidden_size = draft.hidden_size = 2048
    cfg.vocab_size = draft.vocab_size = 248320
    draft.num_hidden_layers = 5
    draft.dflash_config = dict(
        use_hc=True,
        hc_count=4,
        mtp_t1_residual=True,
        known_prefix_tokens=2,
        block_size=8,
        hc_method="gated_residual_simple",
        hc_final_method="gated_residual_simple",
        hc_per_branch_norm=True,
        hc_prev_mix=False,
        use_final_hc_mixer=True,
        has_final_layernorm=False,
        use_attn_output_gate=True,
        is_causal=False,
        rope_is_neox_style=True,
        hc_lowrank=256,
        zero_centered_gamma=dict(block_norms=True, hidden_norm=True, hc_norm=True),
        clip_mlp_output=1000.0,
        mtp_t1_residual_eps=1e-6,
        mtp_t1_input_slot=1,
        mtp_proposal_token_count=1,
        dflash_proposal_token_count=6,
        mtp_t1_residual_type="frozen_t1_lowrank_rmsnorm",
        mtp_t1_residual_rank=256,
        mtp_t1_residual_norm_zero_centered_gamma=False,
        mtp_drop_anchor=False,
        total_proposal_token_count=8,
        target_hidden_source="post_next_hc_mix",
        sample_from_anchor=True,
        scored_query_slots=list(range(1, 7)),
        mask_mode="consecutive",
        mask_token_id=248280,
        target_layer_ids=[0, 10, 20, 30, 39],
        fc_in_features=10240,
    )
    spec.draft_model_config.architectures = ["DFlash2Qwen4DMTPDraftModel"]
    return dmtp_config


@pytest.mark.parametrize("model_type", ["qwen4_moe_text", "qwen4_exp_text"])
def test_qwen4_dmtp_config(qwen4_config, model_type):
    spec = qwen4_config.speculative_config
    cfg = spec.target_model_config.hf_text_config
    cfg.model_type = model_type
    draft = spec.draft_model_config.hf_config
    AscendDMTPSpeculatorConfig.apply_options(spec)
    assert AscendDMTPSpeculatorConfig(spec).num_query_tokens == 8
    validate_dmtp_engine_config(qwen4_config)
    cfg.hc_count = 2
    with pytest.raises(ValueError, match="four HC"):
        validate_dmtp_engine_config(qwen4_config)
    cfg.hc_count = 4
    draft.eagle_aux_hidden_state_layer_ids = [0, 12]
    with pytest.raises(ValueError, match="decoder layer"):
        validate_dmtp_engine_config(qwen4_config)


def test_qwen4_native_qsa_decode_graph(qwen4_config, monkeypatch):
    from vllm_ascend.worker.v2.spec_decode.dmtp import config as module

    monkeypatch.setattr(module, "find_spec", lambda _: None)
    qwen4_config.model_config.enforce_eager = False
    qwen4_config.compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    validate_dmtp_engine_config(qwen4_config)
    qwen4_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    with pytest.raises(ValueError, match="FULL_DECODE_ONLY"):
        validate_dmtp_engine_config(qwen4_config)
    qwen4_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    qwen4_config.compilation_config.mode = CompilationMode.VLLM_COMPILE
    with pytest.raises(ValueError, match="compilation mode NONE"):
        validate_dmtp_engine_config(qwen4_config)


def test_qwen4_dmtp_model_constraint_hook(qwen4_config):
    from vllm_ascend.models.config import _validate_dmtp_config

    ascend = SimpleNamespace(finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=1))
    _validate_dmtp_config(qwen4_config, ascend)
    ascend.finegrained_tp_config.lmhead_tensor_parallel_size = 2
    with pytest.raises(ValueError, match="LM head"):
        _validate_dmtp_config(qwen4_config, ascend)


def test_qwen4_legacy_architecture_requires_dmtp(qwen4_config):
    spec = qwen4_config.speculative_config
    spec.custom_method = None
    spec.draft_model_config.architectures = ["DFlash2DraftModel"]
    with pytest.raises(ValueError, match="method='dmtp'"):
        validate_dmtp_engine_config(qwen4_config)
    spec.draft_model_config.hf_config.dflash_config.pop("mtp_t1_residual")
    validate_dmtp_engine_config(qwen4_config)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("mask_mode", "constant"),
        ("scored_query_slots", list(range(2, 8))),
        ("target_hidden_source", "post_layer_hc_mean"),
        ("mtp_drop_anchor", True),
    ],
)
def test_qwen4_rejects_incompatible_layout(qwen4_config, field, invalid):
    spec = qwen4_config.speculative_config
    spec.draft_model_config.hf_config.dflash_config[field] = invalid
    with pytest.raises(ValueError, match=field):
        AscendDMTPSpeculatorConfig.apply_options(spec)


@pytest.mark.parametrize(
    "field,value",
    [
        ("hc_lowrank", 0),
        ("mtp_t1_residual_eps", -1),
        ("clip_mlp_output", None),
        ("zero_centered_gamma", {"block_norms": False}),
    ],
)
def test_qwen4_rejects_incompatible_parameters(qwen4_config, field, value):
    qwen4_config.speculative_config.draft_model_config.hf_config.dflash_config[field] = value
    with pytest.raises(ValueError, match=field):
        validate_dmtp_engine_config(qwen4_config)


def test_qwen4_requires_text_only(qwen4_config):
    qwen4_config.model_config.multimodal_config = SimpleNamespace(language_model_only=False)
    with pytest.raises(ValueError, match="language-model-only"):
        validate_dmtp_engine_config(qwen4_config)


@pytest.mark.parametrize("fixture", ["dmtp_config", "qwen4_config"])
def test_dmtp_rejects_more_tokens_than_the_checkpoint_proposes(request, fixture):
    spec = request.getfixturevalue(fixture).speculative_config
    spec.num_speculative_tokens = 8
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        AscendDMTPSpeculatorConfig.apply_options(spec)


def test_dmtp_quantized_target_requires_opt_in_and_unquantized_draft(dmtp_config):
    spec = dmtp_config.speculative_config
    spec.target_model_config.quantization = "ascend"
    with pytest.raises(ValueError, match="allow_quantized_target"):
        AscendDMTPSpeculatorConfig.apply_options(spec)
    spec.speculator_options = {"allow_quantized_target": True}
    spec.num_speculative_tokens = 3
    AscendDMTPSpeculatorConfig.apply_options(spec)
    assert spec.target_model_config.quantization == "ascend"
    assert spec.num_speculative_tokens == 3
    spec.draft_model_config.quantization = "ascend"
    with pytest.raises(ValueError, match="unquantized draft"):
        AscendDMTPSpeculatorConfig.apply_options(spec)


@pytest.mark.parametrize("field, value", [("total_proposal_token_count", 8), ("input_layout", ["A", "T1", "MASK"])])
def test_dmtp_rejects_inconsistent_proposals(dmtp_config, field, value):
    spec = dmtp_config.speculative_config
    spec.draft_model_config.hf_config.dflash_config[field] = value
    with pytest.raises(ValueError, match=field):
        AscendDMTPSpeculatorConfig.apply_options(spec)
