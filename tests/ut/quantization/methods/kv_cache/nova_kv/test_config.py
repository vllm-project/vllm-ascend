# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE, configure_nova_kv_draft, is_nova_kv
from vllm_ascend.quantization.methods.kv_cache.nova_kv import config as nova_config
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import weight_identity


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(nova_config, "HAS_TRITON", True)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang", SimpleNamespace(HAS_TILELANG=True))
    monkeypatch.setattr(nova_config, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: True))
    (tmp_path / "nova_kv").mkdir()
    (tmp_path / "nova_kv/layer_01.pt").write_bytes(b"example")
    (tmp_path / "config.json").write_text("{}")
    return SimpleNamespace(
        additional_config={},
        quant_config=None,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            model=str(tmp_path),
            hf_text_config=SimpleNamespace(
                model_type="qwen3_5_text", num_hidden_layers=2, layer_types=["linear_attention", "full_attention"]
            ),
            get_head_size=lambda: 256,
            get_num_attention_heads=lambda p: 12,
            get_num_kv_heads=lambda p: 2,
            max_model_len=91024,
        ),
        use_v2_model_runner=True,
        scheduler_config=SimpleNamespace(async_scheduling=False, max_num_seqs=4, max_num_batched_tokens=8192),
        compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name="NONE")),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False,
            cache_dtype=NOVA_KV_CACHE_DTYPE,
            kv_cache_dtype_skip_layers=[],
            sliding_window_cache_dtype=None,
        ),
        speculative_config=None,
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
    )


def test_scheduler_drives_capacity(config):
    config.scheduler_config.async_scheduling = True
    config.scheduler_config.max_num_seqs = 65
    config.scheduler_config.max_num_batched_tokens = 16384
    config.model_config.max_model_len = 262145
    config.additional_config["enable_flashcomm1"] = True
    nova_config.validate_nova_kv(config)


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "turboquant_4bit_nc"])
def test_only_dtype_enables_nova(config, dtype):
    config.cache_config.cache_dtype = dtype
    config.model_config = None
    assert not is_nova_kv(config)
    nova_config.validate_nova_kv(config)


def test_model_dtype_and_v2_only_runtime(config):
    del config.use_v2_model_runner
    assert is_nova_kv(config)
    nova_config.validate_nova_kv(config)
    config.model_config.dtype = torch.float16
    with pytest.raises(ValueError, match="BF16 model"):
        nova_config.validate_nova_kv(config)


def test_model_and_geometry(config):
    config.model_config.hf_text_config.model_type = "qwen3_5_moe_text"
    with pytest.raises(ValueError, match="qwen3_5_text"):
        nova_config.validate_nova_kv(config)
    config.model_config.hf_text_config.model_type = "qwen3_5_text"
    config.model_config.get_num_attention_heads = lambda p: 14
    with pytest.raises(ValueError, match="query heads"):
        nova_config.validate_nova_kv(config)


def test_unsupported_hardware(config, monkeypatch):
    monkeypatch.setattr(
        nova_config, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: False)
    )
    with pytest.raises(ValueError, match="Ascend 950"):
        nova_config.validate_nova_kv(config)


@pytest.mark.parametrize("triton,tilelang", [(False, True), (True, False)])
def test_missing_operators_fail_at_startup(config, monkeypatch, triton, tilelang):
    monkeypatch.setattr(nova_config, "HAS_TRITON", triton)
    monkeypatch.setattr(sys.modules["vllm_ascend.ops.tilelang"], "HAS_TILELANG", tilelang)
    with pytest.raises(ValueError, match="Triton and Ascend TileLang"):
        nova_config.validate_nova_kv(config)


def test_no_partial_quantization(config):
    config.cache_config.kv_cache_dtype_skip_layers = ["1"]
    with pytest.raises(ValueError, match="skipped"):
        nova_config.validate_nova_kv(config)


@pytest.mark.parametrize("flag", ["enable_c8_quant", "enable_fa_quant", "enable_qfa_int8_quant"])
def test_no_second_attention_quantizer(config, flag):
    config.quant_config = SimpleNamespace(**{flag: True})
    with pytest.raises(ValueError, match="another attention quantizer"):
        nova_config.validate_nova_kv(config)


@pytest.mark.parametrize("method,dtype", [("mtp", "int8"), ("ngram", None)])
def test_invalid_speculative_decoding(config, method, dtype):
    config.speculative_config = SimpleNamespace(method=method, kv_cache_dtype=dtype)
    with pytest.raises(ValueError, match="speculative decoding"):
        nova_config.validate_nova_kv(config)


def test_decode_capture_uses_resolved_buckets(config):
    compilation = config.compilation_config
    compilation.cudagraph_capture_sizes = [1, 64]
    # Eager execution ignores graph sizes.
    nova_config.validate_nova_kv(config)
    compilation.cudagraph_mode.name = "FULL_DECODE_ONLY"
    nova_config.validate_nova_kv(config)
    assert nova_config.decode_capture_sizes(config) == (1, 64)
    compilation.decode_cudagraph_capture_request_sizes = [1, 4, 32]
    nova_config.validate_nova_kv(config)
    assert nova_config.decode_capture_sizes(config) == (1, 4, 32)


def test_local_directory_required(config):
    config.model_config.model = "remote/model-id"
    with pytest.raises(ValueError, match="local model"):
        nova_config.validate_nova_kv(config)


def test_modelslim_cannot_fall_back_to_legacy_bf16(config):
    config.model_config.quantization = "ascend"
    with pytest.raises(ValueError, match="quant_model_description.json"):
        nova_config.validate_nova_kv(config)


@pytest.mark.parametrize(
    "field,recipe", [("kv_cache_type", "C8"), ("model.layers.1.self_attn.quant_type", "QK_INT8_DYNAMIC_V_INT8")]
)
def test_checkpoint_has_kv_recipe(config, tmp_path, field, recipe):
    description = {"q_proj.weight": "W8A8_DYNAMIC", field: recipe}
    (tmp_path / "quant_model_description.json").write_text(json.dumps(description))
    with pytest.raises(ValueError, match="KV/FA quantization recipe"):
        nova_config.validate_nova_kv(config)


@pytest.mark.parametrize("method", ["W8A8", "W8A8_DYNAMIC"])
def test_require_matching_quantized_weights(config, tmp_path, method):
    config.model_config.quantization = "ascend"
    (tmp_path / "quant_model_description.json").write_text(json.dumps({"q_proj.weight": method}))
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"quantized")
    with pytest.raises(ValueError, match="manifest"):
        nova_config.validate_nova_kv(config)
    info = {
        "model_config_sha256": hashlib.sha256(b"{}").hexdigest(),
        "layers": {"layer_01.pt": {"sha256": hashlib.sha256(b"example").hexdigest()}},
        "weight_identity": weight_identity(tmp_path),
    }
    (tmp_path / "nova_kv/artifact_manifest.json").write_text(json.dumps(info))
    nova_config.validate_nova_kv(config)
    weights.write_bytes(b"different")
    with pytest.raises(ValueError, match="weight identity"):
        nova_config.validate_nova_kv(config)


def test_manifest_checks(config, tmp_path):
    path = tmp_path / "nova_kv"
    report = {
        "model_config_sha256": hashlib.sha256(b"{}").hexdigest(),
        "layers": {"layer_01.pt": {"sha256": hashlib.sha256(b"example").hexdigest()}},
    }
    (path / "artifact_manifest.json").write_text(json.dumps(report))
    nova_config.validate_nova_kv(config)
    (path / "layer_01.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="layer_01.pt"):
        nova_config.validate_nova_kv(config)
    (tmp_path / "config.json").write_text("changed")
    with pytest.raises(ValueError, match="config.json"):
        nova_config.validate_nova_kv(config)


def test_full_attention_layer_coverage(config):
    text = config.model_config.hf_text_config
    text.layer_types = None
    text.full_attention_interval = 2
    text.num_hidden_layers = 4
    with pytest.raises(ValueError, match="missing.*layer_03.pt"):
        nova_config.validate_nova_kv(config)


def test_mtp_keeps_target_cache_independent(config):
    spec = config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=3, kv_cache_dtype=None)
    nova_config.validate_nova_kv(config)
    assert nova_config.verification_width(config) == 4
    config.compilation_config.cudagraph_mode.name = "FULL_DECODE_ONLY"
    config.compilation_config.cudagraph_capture_sizes = [1, 4, 5, 16]
    assert nova_config.decode_capture_sizes(config) == (1, 2, 4)
    config.compilation_config.decode_cudagraph_capture_request_sizes = []
    assert nova_config.decode_capture_sizes(config) == ()
    draft = SimpleNamespace(cache_config=config.cache_config)
    configure_nova_kv_draft(config, draft)
    assert is_nova_kv(config)
    assert draft.cache_config.cache_dtype == "bfloat16"
    assert draft.cache_config is not config.cache_config
    spec.enable_adaptive_verification = True
    with pytest.raises(ValueError, match="fixed-width"):
        nova_config.validate_nova_kv(config)


def test_non_nova_draft_is_untouched(config):
    config.cache_config.cache_dtype = "auto"
    draft = SimpleNamespace(cache_config=config.cache_config)
    configure_nova_kv_draft(config, draft)
    assert draft.cache_config is config.cache_config


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_speculative_tokens_per_batch_size": [(1, 4, 2)]},
        {"prefill_skip_draft_verification": True},
        {"use_multi_module_mtp": lambda: True},
    ],
)
def test_mtp_rejects_incompatible_draft_layout(config, overrides):
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=3, **overrides)
    with pytest.raises(ValueError, match="MTP"):
        nova_config.validate_nova_kv(config)
