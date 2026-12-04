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
    from vllm_ascend.patch.platform import patch_dmtp_sampling  # noqa: F401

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
    with pytest.raises(VLLMValidationError, match="temperature=0"):
        SamplingParams(temperature=0.8).verify(model, spec, None, None)
    SamplingParams(temperature=0.8).verify(model, None, None, None)
    with pytest.raises(VLLMValidationError, match="logprobs"):
        SamplingParams(temperature=0, logprobs=6).verify(model, spec, None, None)


def test_dmtp_checkpoint_cannot_fall_through_to_vanilla_dflash():
    draft = SimpleNamespace(architectures=["DFlash2T1ResidualDraftModel"])
    spec = SimpleNamespace(custom_method=None, draft_model_config=draft)
    with pytest.raises(ValueError, match="method='dmtp'"):
        validate_dmtp_engine_config(SimpleNamespace(speculative_config=spec))


@pytest.mark.parametrize("count", [1, 6, 8])
def test_rejects_mismatched_proposal_count(count):
    spec = SimpleNamespace(
        custom_method="dmtp",
        draft_model_config=SimpleNamespace(architectures=["DFlash2T1ResidualDraftModel"]),
        num_speculative_tokens=count,
    )
    with pytest.raises(ValueError, match="num_speculative_tokens=7"):
        DMTPSpeculatorConfig.apply_options(spec)


def test_non_eager_requires_fa3_and_keeps_scheduling_guards(monkeypatch):
    from vllm_ascend.worker.v2.spec_decode.dmtp import config as module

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
            model_type="qwen3_5_text", mtp_num_hidden_layers=1, hidden_size=5120, num_hidden_layers=64
        ),
    )
    draft = SimpleNamespace(
        quantization=None,
        hf_config=SimpleNamespace(
            dflash_config={
                "mtp_prefix_rank": 256,
                "target_layer_ids": [0, 15, 30, 45, 60],
                "draft_layer_context_windows": [4096] * 5,
                "hidden_norm_zero_centered_gamma": True,
            }
        ),
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            custom_method="dmtp",
            draft_parallel_config=parallel,
            target_model_config=target,
            draft_model_config=draft,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
            enable_adaptive_verification=False,
            kv_cache_dtype=None,
            num_speculative_tokens_per_batch_size=None,
        ),
        model_config=SimpleNamespace(enforce_eager=False, max_model_len=3072, multimodal_config=None),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
        parallel_config=parallel,
        kv_transfer_config=None,
        lora_config=None,
    )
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
    for key in ("draft_layer_context_windows", "hidden_norm_zero_centered_gamma"):
        layout = draft.hf_config.dflash_config
        value = layout.pop(key)
        with pytest.raises(ValueError, match=key):
            validate_dmtp_engine_config(config)
        layout[key] = value
    config.scheduler_config.async_scheduling = True
    with pytest.raises(ValueError, match="--no-async-scheduling"):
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
