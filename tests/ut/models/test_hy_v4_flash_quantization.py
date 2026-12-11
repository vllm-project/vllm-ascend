# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.models.hy_v4_flash import native_model as model


@pytest.fixture
def runtime(monkeypatch):
    text = SimpleNamespace(
        validate_flash_config=lambda: None,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        engram_layer_ids=[],
        enable_ihc=True,
        learnable_sink=True,
        gated_mla=True,
        gating_type="elementwise",
        swa_qk_rope_head_dim=64,
        num_attention_heads=32,
        swa_num_attention_heads=64,
    )
    monkeypatch.setattr(model, "is_950", lambda: True)
    monkeypatch.setattr(model, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=0))
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16, quantization="ascend"),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
            enable_dbo=False,
            tensor_parallel_size=1,
        ),
        use_v2_model_runner=True,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        quant_config=SimpleNamespace(quant_description={"model_quant_type": "W4A8_MXFP", "group_size": 32}),
    )


def test_modelslim_mxfp4_weights_with_fp8_kv(runtime):
    model.validate_runtime(runtime)


def _mooncake_transfer(role):
    return SimpleNamespace(
        kv_role=role,
        kv_connector="MooncakeConnectorV2",
        get_from_extra_config=lambda key, default: default,
    )


@pytest.mark.parametrize("tp", [1, 4])
def test_modelslim_w4a4_supports_dedicated_prefill(runtime, tp):
    runtime.kv_transfer_config = _mooncake_transfer("kv_producer")
    runtime.parallel_config.tensor_parallel_size = tp
    runtime.quant_config.quant_description["model_quant_type"] = "W4A4_MXFP4"
    model.validate_runtime(runtime)


@pytest.mark.parametrize("role", [None, "kv_consumer", "kv_both"])
def test_modelslim_w4a4_rejects_non_prefill_roles(runtime, role):
    runtime.kv_transfer_config = _mooncake_transfer(role) if role else None
    runtime.quant_config.quant_description["model_quant_type"] = "W4A4_MXFP4"
    with pytest.raises(ValueError, match="Dedicated prefill"):
        model.validate_runtime(runtime)


@pytest.mark.parametrize("is_950,group_size", [(False, 32), (True, 64)])
def test_modelslim_w4a4_requires_950_and_group_size_32(runtime, monkeypatch, is_950, group_size):
    monkeypatch.setattr(model, "is_950", lambda: is_950)
    runtime.kv_transfer_config = _mooncake_transfer("kv_producer")
    runtime.quant_config.quant_description = {"model_quant_type": "W4A4_MXFP4", "group_size": group_size}
    with pytest.raises(ValueError, match="group size 32 on Ascend 950"):
        model.validate_runtime(runtime)


@pytest.mark.parametrize("recipe,group_size", [("W4A8_DYNAMIC", 32), ("W4A8_MXFP", 64)])
def test_modelslim_rejects_other_weight_encodings(runtime, recipe, group_size):
    runtime.quant_config.quant_description = {"model_quant_type": recipe, "group_size": group_size}
    with pytest.raises(ValueError, match="W4A8_MXFP with group size 32"):
        model.validate_runtime(runtime)


def test_modelslim_requires_mxfp_hardware(runtime, monkeypatch):
    monkeypatch.setattr(model, "is_950", lambda: False)
    with pytest.raises(ValueError, match="Ascend 950"):
        model.validate_runtime(runtime)


@pytest.mark.parametrize("block", [(128, 128), (64, 128)])
def test_native_fp8_retains_its_block_scale_contract(runtime, block):
    runtime.model_config.quantization = "fp8"
    runtime.quant_config = SimpleNamespace(weight_block_size=block)
    if block == (128, 128):
        model.validate_runtime(runtime)
    else:
        with pytest.raises(ValueError, match="128x128 block scales"):
            model.validate_runtime(runtime)


def test_prepared_mxfp_linear_input_preserves_scale_pair():
    from vllm.model_executor.layers.linear import apply_flattened

    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

    for shape in ((4, 32), (2, 2, 32)):
        packed = PreparedLinearInput(torch.zeros(shape, dtype=torch.uint8), torch.ones(shape[:-1]), torch.bfloat16)
        assert apply_flattened(lambda values: values, packed) is packed
