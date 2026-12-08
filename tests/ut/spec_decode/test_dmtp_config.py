# SPDX-License-Identifier: Apache-2.0
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

if find_spec("vllm.v1.worker.gpu.spec_decode.dmtp") is None:
    pytest.skip("Requires upstream DMTP support from vLLM #71185", allow_module_level=True)

from vllm.v1.worker.gpu.spec_decode.dmtp.config import DMTPSpeculatorConfig  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.speculator_config import get_custom_speculator_config_class  # noqa: E402

from vllm_ascend import register_model  # noqa: E402
from vllm_ascend.worker.v2.spec_decode.dmtp.config import validate_dmtp_engine_config  # noqa: E402


def test_custom_method_registration_and_request_validation():
    register_model()
    register_model()  # Plugin re-entry must not replace or duplicate upstream registration.
    assert get_custom_speculator_config_class("dmtp") is DMTPSpeculatorConfig
    spec = SimpleNamespace(
        custom_method="dmtp", num_speculative_tokens=7, prefill_context_kv_only=False, draft_model_config=None
    )
    assert DMTPSpeculatorConfig(spec).num_lookahead_tokens == 8
    model = MagicMock(max_logprobs=5)
    model.get_vocab_size.return_value = 248320
    SamplingParams(temperature=0).verify(model, spec, None, None)
    SamplingParams(temperature=0.8).verify(model, spec, None, None)
    with pytest.raises(VLLMValidationError, match="logprobs"):
        SamplingParams(temperature=0, logprobs=6).verify(model, spec, None, None)


def test_dmtp_checkpoint_cannot_fall_through_to_vanilla_dflash():
    draft = SimpleNamespace(architectures=["DFlash2T1ResidualDraftModel"])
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


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_experimental_engine_options_are_not_rejected(dmtp_config, tp_size):
    config = dmtp_config
    config.parallel_config.tensor_parallel_size = tp_size
    config.speculative_config.draft_parallel_config.tensor_parallel_size = tp_size
    config.scheduler_config.async_scheduling = True
    config.cache_config.enable_prefix_caching = True
    config.model_config.multimodal_config = SimpleNamespace(language_model_only=False)
    validate_dmtp_engine_config(config)


@pytest.mark.parametrize("count", [1, 3, 7, 15])
def test_experimental_proposal_count_with_paired_vllm(dmtp_config, count):
    # Requires the companion vLLM guard-removal commit documented in the guide.
    spec = dmtp_config.speculative_config
    spec.num_speculative_tokens = count
    DMTPSpeculatorConfig.apply_options(spec)
    validate_dmtp_engine_config(dmtp_config)
    assert DMTPSpeculatorConfig(spec).num_query_tokens == count + 1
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
        DMTPSpeculatorConfig.apply_options(spec)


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
        ("draft_layer_context_windows", [4096, 3071, 4096]),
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


def test_parent_defers_gpu_dmtp_until_ascend_request_state_is_ready(monkeypatch):
    from vllm_ascend.patch.worker import patch_model_runner
    from vllm_ascend.worker.v2 import spec_decode

    upstream = MagicMock()
    monkeypatch.setattr(patch_model_runner, "_init_speculator", upstream)
    spec = SimpleNamespace(
        custom_method="dmtp",
        enforce_eager=False,
        speculator_config=SimpleNamespace(speculator_class=DMTPSpeculatorConfig.speculator_class),
    )
    config = SimpleNamespace(speculative_config=spec)
    device = torch.device("cpu")
    assert patch_model_runner.upstream.init_speculator(config, device, "old-state") is None
    upstream.assert_not_called()
    ascend = MagicMock()
    monkeypatch.setattr(spec_decode, "resolve_obj_by_qualname", lambda name: ascend)
    assert spec_decode.init_speculator(config, device, "new-state") is ascend.return_value
    ascend.assert_called_once_with(config, device)
    spec.custom_method = None
    assert patch_model_runner.upstream.init_speculator(config, device, "state") is upstream.return_value
    upstream.assert_called_once_with(config, device, "state")
