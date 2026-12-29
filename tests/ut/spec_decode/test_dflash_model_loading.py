# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import nullcontext
from copy import copy
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from transformers import Qwen3MoeConfig
from vllm.config import DeviceConfig, ModelConfig, SpeculativeConfig, VllmConfig
from vllm.config.parallel import ParallelConfig
from vllm.model_executor import model_loader
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode import utils as spec_utils
from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash_utils
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend import ascend_config, ascend_forward_context, utils
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models import qwen3_dflash
from vllm_ascend.patch.worker import patch_dspark
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator


@pytest.fixture
def megamoe_target(tmp_path, monkeypatch):
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", None)
    monkeypatch.setattr(ascend_config, "_INIT_VLLM_CONFIG", None)
    monkeypatch.setattr(ascend_config, "_MEGA_MOE_SUPPORTED", None)
    monkeypatch.setattr(utils, "_IS_MOE_MODEL", None)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    cann_ops = ModuleType("cann_ops_transformer")
    cann_ops.__spec__ = ModuleSpec(cann_ops.__name__, loader=None)
    monkeypatch.setitem(sys.modules, cann_ops.__name__, cann_ops)
    monkeypatch.setattr(
        ascend_forward_context, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    monkeypatch.setattr(ascend_forward_context, "get_ep_group", lambda: SimpleNamespace(world_size=8))
    monkeypatch.setattr(patch_dspark, "get_pp_group", lambda: SimpleNamespace(world_size=2))
    # v0.33.0 queries PP through these imported getters; main no longer does.
    # Only replace an existing getter so the fixture follows the real loader.
    for module in (spec_utils, eagle_utils):
        if hasattr(module, "get_pp_group"):
            monkeypatch.setattr(module, "get_pp_group", lambda: SimpleNamespace(world_size=2))
    if hasattr(eagle_utils, "in_single_pp_stage"):
        monkeypatch.setattr(eagle_utils, "in_single_pp_stage", lambda: False)

    # On CPU, wire the real factory into the platform hook used by VllmConfig.
    # Keep each returned config so the test can inspect the draft's own derivation.
    initialized = []

    def check_and_update_config(config):
        initialized.append(ascend_config.init_ascend_config(config))

    monkeypatch.setattr(current_platform, "check_and_update_config", check_and_update_config)
    monkeypatch.setattr(current_platform, "uses_standalone_cpu_model_runner", lambda: False, raising=False)

    Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=32,
        hidden_size=1024,
        intermediate_size=2048,
        moe_intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=128,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=128,
    ).save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path), skip_tokenizer_init=True, enforce_eager=True, max_model_len=128, dtype="bfloat16"
    )
    parallel_config = ParallelConfig(
        pipeline_parallel_size=2, prefill_context_parallel_size=8, enable_expert_parallel=True
    )
    # Resolve metadata locally, without downloading a draft checkpoint.
    speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=1,
        target_model_config=model_config,
        target_parallel_config=parallel_config,
    )
    speculative_config.draft_model_config = copy(model_config)
    speculative_config.draft_parallel_config = parallel_config
    config = VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
        parallel_config=parallel_config,
        speculative_config=speculative_config,
        additional_config={"enable_fused_mc2": 2},
    )
    target_ascend_config = ascend_config.get_ascend_config()
    assert initialized == [target_ascend_config]

    def assert_target_active():
        assert ascend_config.get_ascend_config() is target_ascend_config
        assert ascend_config._INIT_VLLM_CONFIG is config
        assert ascend_config._MEGA_MOE_SUPPORTED is True
        assert ascend_forward_context.use_cann_megamoe(config)

    assert_target_active()
    return config, initialized, assert_target_active


@pytest.mark.parametrize(
    ("method", "speculator_cls"),
    [
        pytest.param("dflash", AscendDFlashSpeculator, id="dflash"),
        pytest.param("dflash", AscendDFlash2Speculator, id="dflash2"),
        pytest.param("dspark", AscendDSparkSpeculator, id="dspark"),
        pytest.param("mtp", AscendMTPSpeculator, id="mtp"),
    ],
)
def test_draft_loading_preserves_target_megamoe(monkeypatch, megamoe_target, method, speculator_cls):
    target_config, initialized, assert_target_active = megamoe_target
    target_config.speculative_config.method = method
    target = nn.Module()
    target.model = nn.Module()
    draft = nn.Module()
    draft.model = nn.Module()
    draft_config = copy(target_config)

    calls = []

    def get_model(*, vllm_config, model_config):
        assert ascend_config.is_draft_config_context()
        assert_target_active()
        assert not utils.lmhead_tp_enable()
        assert model_config is target_config.speculative_config.draft_model_config
        assert vllm_config is not target_config
        assert vllm_config.parallel_config.prefill_context_parallel_size == 8
        # Replicated attention still uses the physical expert-parallel group.
        assert initialized[-1] is not initialized[0]
        assert initialized[-1].enable_fused_mc2 == 1
        calls.append("get_model")
        return draft

    def post_process(config):
        assert config is draft_config
        if speculator_cls is AscendDFlashSpeculator:
            assert config.model_config is target_config.model_config
        assert_target_active()
        calls.append("post_process")

    has_post_process = speculator_cls in (AscendDFlashSpeculator, AscendDFlash2Speculator)
    if has_post_process:
        draft.post_process = post_process

    # Stop before model construction and checkpoint I/O. Keep the real
    # upstream loaders and VllmConfig and AscendConfig initialization.
    for module in (dflash_utils, eagle_utils, model_loader):
        monkeypatch.setattr(module, "get_model", get_model)

    spec = speculator_cls.__new__(speculator_cls)
    spec.vllm_config = draft_config
    spec.draft_model_config = draft_config.speculative_config.draft_model_config
    if method == "dspark":
        spec.context_kv_only = draft_config.speculative_config.prefill_context_kv_only
        spec.use_draft_logits = False
        spec.draft_logits = None
        spec.enable_adaptive_verification = False
    if method == "mtp":
        spec.method = method
        spec.use_draft_logits = False
        spec.use_acceptance_estimator = False
        # Trigger a second reconstruction inside the real MTP weight loader.
        target_config.speculative_config.moe_backend = "auto"
        spec.draft_vllm_config = spec._create_draft_vllm_config()
        assert len(initialized) == 2
        assert_target_active()
    assert spec.load_draft_model(target, set()) is draft

    assert len(initialized) == (3 if method == "mtp" else 2)
    assert calls == (["get_model", "post_process"] if has_post_process else ["get_model"])
    assert not ascend_config.is_draft_config_context()
    assert_target_active()


def test_draft_tp_prefetch_skips_tp1_and_bounds_local_shard(monkeypatch):
    npu = SimpleNamespace(Stream=Mock(return_value=object()))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(qwen3_dflash.torch_npu, "npu_prefetch", Mock(), raising=False)
    profile = SimpleNamespace(device_adaptor_family=qwen3_dflash.DeviceAdaptorFamily.STANDARD)
    monkeypatch.setattr(qwen3_dflash, "get_current_hardware_profile", lambda: profile)
    bind = Mock(return_value=["pre", "post"])
    monkeypatch.setattr(qwen3_dflash, "_bind_prefetch", bind)

    proj = SimpleNamespace(tp_size=1, reduce_results=True)
    weight = Mock(spec=torch.Tensor, dtype=torch.bfloat16, device=SimpleNamespace(type="npu"))
    weight.is_contiguous.return_value = True
    weight.numel.return_value = 800
    weight.element_size.return_value = 2
    gate = SimpleNamespace(weight=weight, quant_method=Mock(spec=qwen3_dflash.UnquantizedLinearMethod))
    layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=proj), mlp=SimpleNamespace(gate_up_proj=gate))
    missing_weight = SimpleNamespace(quant_method=gate.quant_method)
    partial = SimpleNamespace(self_attn=layer.self_attn, mlp=SimpleNamespace(gate_up_proj=missing_weight))
    model = SimpleNamespace(layers=[SimpleNamespace(), partial, layer])
    qwen3_dflash._install_tp_prefetch(model, 2048)
    proj.tp_size = 4
    qwen3_dflash._install_tp_prefetch(model, 0)
    npu.Stream.assert_not_called()
    with monkeypatch.context() as patch:
        patch.delattr(torch, "npu")
        qwen3_dflash._install_tp_prefetch(model, 2048)
        patch.setattr(torch, "npu", SimpleNamespace(), raising=False)
        qwen3_dflash._install_tp_prefetch(model, 2048)
        bind.assert_not_called()
    qwen3_dflash._install_tp_prefetch(model, 2048)
    qwen3_dflash._install_tp_prefetch(model, 2048)
    # The local 1600-byte shard has only three complete 512-byte lines.
    bind.assert_called_once_with(proj, gate, npu.Stream.return_value, 1536)
    assert model._tp_prefetch_hooks == ["pre", "post"]


def test_draft_tp_prefetch_standalone_loader(monkeypatch):
    draft = SimpleNamespace(model=Mock(spec=qwen3_dflash.DFlashQwen3Model))
    config = SimpleNamespace(additional_config={"draft_tp_prefetch_bytes": 0})
    lookup = Mock(side_effect=RuntimeError("Ascend config is not initialized"))
    install = Mock()
    monkeypatch.setattr(qwen3_dflash, "get_ascend_config", lookup)
    monkeypatch.setattr(qwen3_dflash, "_install_tp_prefetch", install)
    monkeypatch.setattr(qwen3_dflash, "get_rotation_path", lambda cfg: None)
    post_process = qwen3_dflash.AscendDFlashQwen3ForCausalLM.post_process

    post_process(draft, config)
    lookup.assert_not_called()
    config.additional_config["draft_tp_prefetch_bytes"] = 2048
    post_process(draft, config)
    install.assert_not_called()

    lookup.side_effect = None
    lookup.return_value = SimpleNamespace(draft_tp_prefetch_bytes=2048)
    install.side_effect = RuntimeError("stream creation failed")
    with pytest.raises(RuntimeError, match="stream creation failed"):
        post_process(draft, config)
    install.assert_called_once_with(draft.model, 2048)


def test_draft_tp_prefetch_brackets_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str] | tuple[str, SimpleNamespace] | tuple[str, torch.Tensor, torch.Tensor, int, int]] = []
    current = SimpleNamespace(wait_stream=lambda s: events.append(("join", s)))
    side = SimpleNamespace(wait_stream=lambda s: events.append(("start", s)))
    npu = SimpleNamespace(current_stream=lambda: current, stream=lambda s: nullcontext())
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(
        qwen3_dflash.torch_npu,
        "npu_prefetch",
        lambda w, dep, size, offset: events.append(("read", w, dep, size, offset)),
        raising=False,
    )

    class Projection(nn.Module):
        def forward(self, x):
            events.append(("reduce",))
            return x + 1

    proj = Projection()
    gate = nn.Linear(16, 32, bias=False)
    handles = qwen3_dflash._bind_prefetch(proj, gate, side, 512)
    x = torch.ones(1, 16)
    assert torch.equal(proj(x), x + 1)
    assert events == [("start", current), ("read", gate.weight, x, 512, 0), ("reduce",), ("join", side)]
    events.clear()
    assert torch.equal(proj(x=x), x + 1)
    assert events == [("reduce",)]
    for handle in handles:
        handle.remove()
    events.clear()
    proj(x)
    assert events == [("reduce",)]


def test_dflash_rejects_quantized_fc_only_with_quarot(monkeypatch):
    cls = qwen3_dflash.AscendDFlashQwen3ForCausalLM
    draft = cls.__new__(cls)
    nn.Module.__init__(draft)
    draft.model = nn.Module()
    monkeypatch.setattr(qwen3_dflash, "get_rotation_path", lambda config: config.rotation_path)
    align = Mock()
    monkeypatch.setattr(qwen3_dflash, "align_draft_weights", align)

    config = SimpleNamespace(rotation_path="rotation.safetensors")
    draft.post_process(config)  # No auxiliary FC.
    draft.model.fc = SimpleNamespace(quant_method=object())
    with pytest.raises(ValueError, match="unquantized DFlash FC"):
        draft.post_process(config)
    draft.post_process(SimpleNamespace(rotation_path=None))
    align.assert_not_called()
