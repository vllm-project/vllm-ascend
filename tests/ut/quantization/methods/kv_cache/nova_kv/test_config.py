# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from copy import copy
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ascend_config import NovaKVConfig
from vllm_ascend.quantization.methods.kv_cache.nova_kv import NOVA_KV_CACHE_DTYPE, is_nova_kv
from vllm_ascend.quantization.methods.kv_cache.nova_kv import config as nova_config


def test_compression_configuration():
    assert NovaKVConfig(artifact_path="/artifacts").artifact_path == "/artifacts"


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"artifact_path": "  "},
        {"capture_path": "/capture"},
        {"artifact_path": "/books", "capture_path": "/capture"},
        {"artifact_path": "/books", "sample_tokens": 4096},
        {"artifact_path": "/books", "recent_tokens": 0},
        {"artifact_path": "/books", "sink_tokens": 0},
        {"artifact_path": "/books", "bf16_layers": []},
        {"artifact_path": "/books", "codec_batch_size": 256},
    ],
)
def test_invalid_config(options):
    with pytest.raises((TypeError, ValueError)):
        NovaKVConfig(**options)


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(nova_config, "enable_sp", lambda config: False)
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


@pytest.mark.parametrize(
    "v2,batch,length,tokens",
    [(False, 4, 91024, 8192), (True, 33, 91024, 8192), (True, 4, 262145, 8192), (True, 4, 91024, 8193)],
)
def test_unsupported_configuration(config, v2, batch, length, tokens):
    config.use_v2_model_runner = v2
    config.scheduler_config.max_num_seqs = batch
    config.scheduler_config.max_num_batched_tokens = tokens
    config.model_config.max_model_len = length
    with pytest.raises(ValueError, match="NOVA-KV"):
        nova_config.validate_nova_kv(config)


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "turboquant_4bit_nc"])
def test_only_dtype_enables_nova(config, dtype):
    config.cache_config.cache_dtype = dtype
    config.model_config = None
    assert not is_nova_kv(config)
    nova_config.validate_nova_kv(config)
    with pytest.raises(ValueError, match="--kv-cache-dtype nova_kv_2bit"):
        nova_config.validate_nova_kv(config, NovaKVConfig(artifact_path="/artifacts"))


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


def test_no_partial_quantization(config):
    config.cache_config.kv_cache_dtype_skip_layers = ["1"]
    with pytest.raises(ValueError, match="skipped"):
        nova_config.validate_nova_kv(config)
    config.cache_config.kv_cache_dtype_skip_layers = []
    config.quant_config = SimpleNamespace(enable_c8_quant=True)
    with pytest.raises(ValueError, match="C8"):
        nova_config.validate_nova_kv(config)


def test_draft_configuration(config):
    config.speculative_config = SimpleNamespace(method="ngram")
    with pytest.raises(ValueError, match="Qwen MTP"):
        nova_config.validate_nova_kv(config)
    config.speculative_config = SimpleNamespace(method="mtp", kv_cache_dtype=None)
    nova_config.validate_nova_kv(config)
    config.speculative_config.kv_cache_dtype = NOVA_KV_CACHE_DTYPE
    with pytest.raises(ValueError, match="BF16 MTP"):
        nova_config.validate_nova_kv(config)


def test_explicit_directory_wins(config, tmp_path):
    path = tmp_path / "P8"
    override = NovaKVConfig(artifact_path=str(path))
    with pytest.raises(ValueError, match="P8"):
        nova_config.validate_nova_kv(config, override)
    path.mkdir()
    with pytest.raises(ValueError, match="layer_01.pt"):
        nova_config.validate_nova_kv(config, override)
    (path / "layer_01.pt").write_bytes(b"example")
    config.model_config.model = "remote/model-id"
    nova_config.validate_nova_kv(config, override)
    with pytest.raises(ValueError, match="local model"):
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


def test_draft_cache_does_not_mutate_target(config):
    config.cache_config.kv_cache_layout = "LBNHC"
    config.additional_config = {"nova_kv": {"artifact_path": "/artifacts"}, "enable_flashcomm1": False}
    draft = copy(config)
    nova_config.configure_nova_kv_draft(config, draft)
    assert draft.cache_config.cache_dtype == "bfloat16"
    assert draft.cache_config.kv_cache_layout == "LBNHC"
    assert draft.additional_config == {"enable_flashcomm1": False}
    assert config.cache_config.cache_dtype == NOVA_KV_CACHE_DTYPE
    assert config.additional_config["nova_kv"]["artifact_path"] == "/artifacts"
    nova_config.validate_nova_kv(draft)
