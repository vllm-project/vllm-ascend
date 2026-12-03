# SPDX-License-Identifier: Apache-2.0
"""Engine configuration and worker transport for the A3 ChunkGDN backend."""

import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm.config import DeviceConfig, KernelConfig, ModelConfig, VllmConfig

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.attention.gdn_config import configure_gdn_prefill, get_gdn_prefill_config


def test_chunkgdn_settings_follow_engine_to_submodel_and_worker():
    model_config = ModelConfig(
        model=str(Path(__file__).resolve().parents[1] / "_fake_weight"),
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=128,
    )
    engine = VllmConfig(device_config=DeviceConfig(device="cpu"), model_config=model_config)
    shared_kernel_config = engine.kernel_config
    other_engine = SimpleNamespace(kernel_config=shared_kernel_config, additional_config={})
    raw = {"backend": "tilelang_fused", "artifact_dir": "/bundles/35b-tp2", "fuse_norm": "false"}
    options = {"gdn_prefill_config": raw, "enable_shared_expert_dp": False}
    engine.additional_config = options

    configure_gdn_prefill(engine)
    configure_gdn_prefill(engine)
    settings = get_gdn_prefill_config(engine)
    assert (settings.backend, settings.artifact_dir, settings.fuse_norm) == (
        "tilelang_fused",
        "/bundles/35b-tp2",
        False,
    )
    assert engine.additional_config == {"enable_shared_expert_dp": False}
    assert options["gdn_prefill_config"] is raw
    assert get_gdn_prefill_config(other_engine).backend == "auto"

    submodel = engine.with_hf_config(model_config.hf_config)
    assert get_gdn_prefill_config(submodel) == settings
    worker = pickle.loads(pickle.dumps(submodel))
    assert get_gdn_prefill_config(worker) == settings


def test_chunkgdn_keeps_unrelated_ascend_options_strict():
    engine = SimpleNamespace(kernel_config=KernelConfig(), additional_config={"gdn_prefill_config": {}, "typo": True})
    configure_gdn_prefill(engine)
    settings = get_gdn_prefill_config(engine)
    assert (settings.backend, settings.artifact_dir, settings.fuse_norm) == ("auto", None, True)
    with pytest.raises(ValueError, match="typo"):
        AscendConfig(**engine.additional_config)


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "tilelang_fused"},
        {"backend": "unknown"},
        {"fuse_norm": "maybe"},
        {"artifacts_dir": "/bundles/typo"},
        None,
    ],
)
def test_invalid_chunkgdn_option_is_rejected_before_binding(options):
    additional = {"gdn_prefill_config": options}
    engine = SimpleNamespace(kernel_config=KernelConfig(), additional_config=additional)
    with pytest.raises(ValueError):
        configure_gdn_prefill(engine)
    assert engine.additional_config == {"gdn_prefill_config": options}
    assert get_gdn_prefill_config(engine).backend == "auto"
