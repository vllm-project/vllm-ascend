# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import PretrainedConfig
from vllm.config import LoadConfig, VllmConfig, set_current_vllm_config

from vllm_ascend.quantization.configs.modelslim_config import get_quant_type_for_layer
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="HY4 DFly model APIs require paired vLLM main")

if not vllm_version_is("0.34.0"):
    from vllm_ascend.models.hy_v4_flash.dfly import FlashDFlyDraft
    from vllm_ascend.models.hy_v4_flash.dfly21 import DFlyConfidenceHead, DFlyFusion012, Fuse012DFlyDraft
    from vllm_ascend.models.hy_v4_flash.dfly_config import (
        AscendFlashDFlyConfig,
        _derive_fuse012_draft_config,
        _validate_fuse012_target,
    )
    from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, project_fp32_lm_head
    from vllm_ascend.worker.v2.spec_decode.dfly import speculator as dfly_speculator
    from vllm_ascend.worker.v2.spec_decode.dfly.speculator import _get_draft_quant_config


def _draft_config(path, hf, quantization):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=str(path),
            revision=None,
            quantization=quantization,
            quantization_config=None,
            hf_config=hf,
            hf_text_config=hf,
            hf_overrides={},
            dtype=torch.bfloat16,
        ),
        load_config=LoadConfig(),
    )


@pytest.mark.parametrize("fusion,recipe", [("slot0", "W4A8_MXFP"), ("fuse012", "W4A4_MXFP4"), ("fuse012", "W4A8_MXFP")])
def test_draft_loads_modelslim_file_before_mapping_float_layers(tmp_path, fusion, recipe):
    description = {
        "model_quant_type": recipe,
        "group_size": 32,
        "model.layers.1.mlp.experts.0.gate_proj.weight": recipe,
        "model.dfly_layers.0.mlp.gate_proj.weight": "FLOAT",
        "model.dfly_layers.0.mlp.up_proj.weight": "FLOAT",
        "model.dfly_layers.0.mlp.down_proj.weight": "FLOAT",
    }
    if fusion == "fuse012":
        description["model.dfly_layers.logit_correction.out_proj.weight"] = "FLOAT"
    (tmp_path / "quant_model_description.json").write_text(json.dumps(description))
    config = _draft_config(tmp_path, PretrainedConfig(num_hidden_layers=1, mtp_fusion=fusion), "ascend")
    quant = _get_draft_quant_config(config)
    assert quant.quant_description["dfly.layers.0.mlp.gate_proj.weight"] == "FLOAT"
    assert quant.quant_description["model.layers.1.mlp.experts.0.gate_proj.weight"] == recipe
    if fusion == "fuse012":
        assert quant.quant_description["dfly.logit_correction.out_proj.weight"] == "FLOAT"
    assert (
        get_quant_type_for_layer(
            quant.quant_description, "dfly.layers.0.mlp.gate_up_proj", quant.packed_modules_mapping
        )
        is None
    )


def test_draft_preserves_native_fp8_exclusions(tmp_path):
    hf = PretrainedConfig(
        num_hidden_layers=1,
        quantization_config={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["model.dfly_layers.0.mlp"],
        },
    )
    quant = _get_draft_quant_config(_draft_config(tmp_path, hf, "fp8"))
    assert tuple(quant.weight_block_size) == (128, 128)
    assert "dfly.layers.0.mlp" in quant.ignored_layers


def test_fuse012_rejects_mixed_checkpoint_before_draft_loading():
    spec = SimpleNamespace(
        target_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(dfly_mtp_fusion="fuse012"), quantization="compressed-tensors"
        ),
        draft_model_config=SimpleNamespace(hf_text_config=PretrainedConfig()),
    )
    with pytest.raises(ValueError, match="ModelSlim checkpoint with a BF16 draft"):
        AscendFlashDFlyConfig.adapt_draft_model_config(spec)


def test_slot0_rejects_private_draft_lm_head():
    spec = SimpleNamespace(
        target_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(dfly_mtp_fusion="slot0", dfly_has_own_lm_head=True),
            quantization="ascend",
        ),
        draft_model_config=SimpleNamespace(hf_text_config=PretrainedConfig(has_own_lm_head=True)),
    )
    with pytest.raises(ValueError, match="dfly_has_own_lm_head=False"):
        AscendFlashDFlyConfig.adapt_draft_model_config(spec)


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="slot0 sample_from_anchor is a main DFly option")
@pytest.mark.parametrize("sample_from_anchor,width", [(False, 5), (True, 4)])
def test_slot0_draft_derives_sample_from_anchor_from_config(monkeypatch, sample_from_anchor, width):
    for module, names in (
        ("dfly", ("DFlyLayer", "DFlyFusion", "DFlyHiddenCorrection")),
        ("dfly21", ("DFlyFusion012", "DFlyLogitCorrection")),
    ):
        for name in names:
            monkeypatch.setattr(
                f"vllm_ascend.models.hy_v4_flash.{module}.{name}", lambda *args, **kwargs: torch.nn.Identity()
            )
    monkeypatch.setattr("vllm_ascend.models.hy_v4_flash.dfly.is_950", lambda: False)
    hf = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=4,
        dfly_intermediate_size=8,
        rms_norm_eps=1e-5,
        vocab_size=8,
        enable_lm_head_fp32=False,
        dfly_enable_confidence_head=False,
        sample_from_anchor=sample_from_anchor,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf),
        speculative_config=SimpleNamespace(num_speculative_tokens=4),
        quant_config=None,
        kv_transfer_config=None,
    )
    load_config = VllmConfig(load_config=LoadConfig(load_format="safetensors"))
    with set_current_vllm_config(load_config):
        draft = FlashDFlyDraft(config)
    assert draft.sample_from_anchor is sample_from_anchor
    assert draft.query_width == width
    query = draft.create_query_model(torch.nn.Module(), torch.empty(2, 4, dtype=torch.long), lambda *args: None)
    assert query.sample_from_anchor is sample_from_anchor
    assert query.query_width == width
    assert query.num_speculative_steps == 4


@pytest.mark.parametrize("uses_logit_correction", [False, True])
def test_checkpoint_filter_keeps_confidence_head_for_fuse012(uses_logit_correction):
    draft_cls = Fuse012DFlyDraft if uses_logit_correction else FlashDFlyDraft
    skip = draft_cls.is_unused_checkpoint_weight
    assert skip("model.dfly_layers.confidence_head.proj.weight") is not uses_logit_correction
    assert skip("model.layers.0.mlp.up_proj.weight")
    assert not skip("model.dfly_layers.0.mlp.up_proj.weight")


@pytest.mark.parametrize("fusion", ["slot0", "fuse012"])
@pytest.mark.parametrize("hook_owner", [None, "processor", "head"])
def test_draft_loading_preserves_target_projection_policy(monkeypatch, fusion, hook_owner):
    for module, names in (
        ("dfly", ("DFlyLayer", "DFlyFusion", "DFlyHiddenCorrection")),
        ("dfly21", ("DFlyFusion012", "DFlyLogitCorrection")),
    ):
        for name in names:
            monkeypatch.setattr(
                f"vllm_ascend.models.hy_v4_flash.{module}.{name}", lambda *args, **kwargs: torch.nn.Identity()
            )
    monkeypatch.setattr("vllm_ascend.models.hy_v4_flash.dfly.is_950", lambda: True)
    hf = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=4,
        dfly_intermediate_size=8,
        rms_norm_eps=1e-5,
        vocab_size=8,
        enable_lm_head_fp32=False,
        dfly_enable_confidence_head=False,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=hf),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        quant_config=None,
        kv_transfer_config=None,
    )
    draft_cls = FlashDFlyDraft if fusion == "slot0" else Fuse012DFlyDraft
    load_config = VllmConfig(load_config=LoadConfig(load_format="safetensors"))
    with set_current_vllm_config(load_config):
        draft = draft_cls(config)
        processor = AscendLogitsProcessor(hf.vocab_size)

    existing_hook = Mock()
    head = torch.nn.Identity()
    head.projection_hook = existing_hook if hook_owner == "head" else None
    if hook_owner == "processor":
        processor.projection_hook = existing_hook
    target = SimpleNamespace(lm_head=head, logits_processor=processor)

    worker = object.__new__(dfly_speculator.AscendFlashDFlySpeculator)
    worker._draft_vllm_config = load_config
    worker.draft_model_config = config.model_config
    worker.device = torch.device("cpu")
    worker.dtype = torch.float32
    worker.max_num_tokens = worker.query_capacity = 1
    worker.enable_adaptive_verification = False
    worker.draft_tokens = torch.empty(1, 1, dtype=torch.long)
    worker.num_speculative_steps = 5
    monkeypatch.setattr(worker, "draft_cls", lambda _: draft, raising=False)
    monkeypatch.setattr(draft, "create_query_model", lambda *args: None)
    monkeypatch.setattr(dfly_speculator, "_get_draft_quant_config", lambda _: None)

    def load_weights(model, _):
        model.ffn_width = hf.dfly_intermediate_size

    monkeypatch.setattr(dfly_speculator, "DefaultModelLoader", lambda _: SimpleNamespace(load_weights=load_weights))
    monkeypatch.setattr(dfly_speculator, "process_weights_after_loading", lambda *args: None)
    monkeypatch.setattr(dfly_speculator, "AscendDFlyTargetReuse", lambda *args: SimpleNamespace(target=target))

    assert worker.load_draft_model(target, []) is draft
    assert head.projection_hook is (existing_hook if hook_owner == "head" else None)
    if hook_owner is None and fusion == "slot0":
        assert processor.projection_hook is project_fp32_lm_head
    else:
        assert processor.projection_hook is (existing_hook if hook_owner == "processor" else None)
    assert draft.logits_processor.projection_hook is (project_fp32_lm_head if fusion == "slot0" else None)
    if fusion == "fuse012":
        assert draft.logits_processor.head_dtype is None


@pytest.mark.parametrize(
    "slots,proposals,expected",
    [(3, None, 3), (5, None, 5), (7, None, 7), (3, 3, 3)] + [(7, k, k) for k in range(1, 8)],
)
def test_fuse012_resolves_proposal_count(slots, proposals, expected):
    target = SimpleNamespace(dfly_mtp_fusion="fuse012", dfly_block_size=7, dfly_logit_correction_num_slots=slots)
    spec = SimpleNamespace(num_speculative_tokens=proposals, target_model_config=SimpleNamespace(hf_config=target))
    AscendFlashDFlyConfig.resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens == expected


@pytest.mark.parametrize("proposals", [0, -1])
def test_fuse012_rejects_unsupported_proposal_counts(proposals):
    target = SimpleNamespace(dfly_mtp_fusion="fuse012", dfly_block_size=7, dfly_logit_correction_num_slots=7)
    spec = SimpleNamespace(num_speculative_tokens=proposals, target_model_config=SimpleNamespace(hf_config=target))
    with pytest.raises(ValueError, match="at least one"):
        AscendFlashDFlyConfig.resolve_num_speculative_tokens(spec)


@pytest.mark.parametrize("block,slots,proposals,limit", [(8, 8, 8, 7), (7, 3, 4, 3), (6, 7, 7, 6)])
def test_fuse012_rejects_proposals_above_checkpoint_or_target_limit(block, slots, proposals, limit):
    target = SimpleNamespace(dfly_mtp_fusion="fuse012", dfly_block_size=block, dfly_logit_correction_num_slots=slots)
    spec = SimpleNamespace(num_speculative_tokens=proposals, target_model_config=SimpleNamespace(hf_config=target))
    with pytest.raises(ValueError, match=f"at most {limit} proposals"):
        AscendFlashDFlyConfig.resolve_num_speculative_tokens(spec)


def test_slot0_keeps_the_upstream_default_proposal_count():
    target = SimpleNamespace(dfly_mtp_fusion="slot0", dfly_block_size=7)
    spec = SimpleNamespace(num_speculative_tokens=None, target_model_config=SimpleNamespace(hf_config=target))
    AscendFlashDFlyConfig.resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens == 6


def test_implicit_fuse012_limits_default_to_checkpoint_capacity():
    target = SimpleNamespace(
        dfly_use_mtp_fuse012=True,
        dfly_sample_from_anchor=True,
        dfly_block_size=7,
        dfly_logit_correction_num_slots=3,
    )
    spec = SimpleNamespace(num_speculative_tokens=None, target_model_config=SimpleNamespace(hf_config=target))
    AscendFlashDFlyConfig.resolve_num_speculative_tokens(spec)
    assert spec.num_speculative_tokens == 3


def test_fuse012_implicit_fusion_field_falls_back_to_use_mtp_fuse012(monkeypatch, fuse012_target):
    del fuse012_target.dfly_mtp_fusion
    monkeypatch.setattr(
        AscendFlashDFlyConfig,
        "target_rope_parameters",
        classmethod(lambda cls, text, draft: {"rope_theta": 10000.0, "rope_type": "default"}),
    )
    draft = _derive_fuse012_draft_config(fuse012_target)
    assert draft.mtp_fusion == "fuse012"
    assert draft.sample_from_anchor is True


@pytest.fixture
def fuse012_target():
    text = PretrainedConfig(
        model_type="hy_v4_flash",
        vocab_size=32,
        index_topk=4,
        num_hidden_layers=2,
        hidden_size=8,
    )
    target = SimpleNamespace(
        get_text_config=lambda: text,
        dfly_num_hidden_layers=2,
        dfly_intermediate_size=16,
        dfly_block_size=7,
        dfly_logit_correction_num_slots=7,
        dfly_logit_correction_rank=2,
        dfly_logit_correction_intermediate_size=16,
        dfly_use_mtp_fuse012=True,
        dfly_sample_from_anchor=True,
        dfly_attn_causal=True,
        dfly_enable_ihc=False,
        dfly_has_own_lm_head=False,
        dfly_enable_logit_correction=True,
        dfly_enable_hidden_correction=False,
        dfly_mask_token_id=0,
        dfly_mlp_type="dense",
        dfly_target_index_topk=4,
        dfly_target_kv_layers=[0, 1],
        dfly_target_index_layer=[0, 1],
        dfly_mtp_fusion="fuse012",
        dfly_context_local_window=None,
        dfly_attn_post_proj_norm=True,
        dfly_rms_norm_eps=1e-5,
        dfly_enable_lm_head_fp32=False,
        dfly_enable_confidence_head=True,
        dfly_confidence_head_with_lc=True,
    )
    return target


@pytest.mark.parametrize(
    "missing",
    [
        "dfly_mlp_type",
        "dfly_target_index_topk",
        "dfly_target_kv_layers",
        "dfly_target_index_layer",
        "dfly_context_local_window",
        "dfly_attn_post_proj_norm",
        "dfly_rms_norm_eps",
        "dfly_enable_lm_head_fp32",
        "dfly_enable_confidence_head",
        "dfly_confidence_head_with_lc",
    ],
)
def test_fuse012_reports_missing_checkpoint_fields(fuse012_target, missing):
    delattr(fuse012_target, missing)
    with pytest.raises(ValueError, match=missing):
        _derive_fuse012_draft_config(fuse012_target)


@pytest.mark.parametrize(
    "field,value",
    [
        ("dfly_context_local_window", -1),
        ("dfly_context_local_window", True),
        ("dfly_context_local_window", 1.5),
        ("dfly_attn_post_proj_norm", "false"),
        ("dfly_attn_post_proj_norm", 0),
    ],
)
def test_fuse012_rejects_invalid_window_or_post_norm(fuse012_target, field, value):
    setattr(fuse012_target, field, value)
    with pytest.raises(ValueError, match=field):
        _derive_fuse012_draft_config(fuse012_target)


@pytest.mark.parametrize("window,norm", [(None, None), (0, False)])
def test_fuse012_accepts_nullable_or_disabled_window_and_post_norm(fuse012_target, window, norm):
    fuse012_target.dfly_context_local_window = window
    fuse012_target.dfly_attn_post_proj_norm = norm
    fields = _validate_fuse012_target(fuse012_target)
    assert fields["dfly_context_local_window"] == window
    assert fields["dfly_attn_post_proj_norm"] is norm


@pytest.mark.parametrize("with_correction", [False, True])
def test_confidence_head_uses_explicit_hidden_and_correction(with_correction):
    config = SimpleNamespace(hidden_size=4, dfly_logit_correction_rank=2, dfly_confidence_head_with_lc=with_correction)
    head = DFlyConfidenceHead(config)
    with torch.no_grad():
        head.proj.weight.fill_(1)
        head.proj.bias.zero_()
    hidden = torch.zeros(3, 4)
    latent = torch.ones(3, 2)
    expected = torch.full((3,), 2.0 if with_correction else 0.0).sigmoid()
    torch.testing.assert_close(head(hidden, latent), expected, rtol=0, atol=0)


def test_fuse012_reload_updates_packed_gates_in_place(monkeypatch):
    # The gate loader is independent of the distributed projection.
    monkeypatch.setattr("vllm.models.hy_v4.nvidia.dfly.ReplicatedLinear", lambda *args, **kwargs: torch.nn.Identity())
    draft = Fuse012DFlyDraft.__new__(Fuse012DFlyDraft)
    torch.nn.Module.__init__(draft)
    draft.config = SimpleNamespace(hidden_size=4, rms_norm_eps=1e-6, attn_post_proj_norm=False)
    draft.layers = torch.nn.ModuleList()
    draft.ffn_width = 4
    with set_current_vllm_config(VllmConfig()):
        draft.mtp_fusion = DFlyFusion012(draft.config)
    gates = draft.mtp_fusion.gates
    address = gates.data_ptr()
    assert "mtp_fusion.gates" not in draft.state_dict()
    for offset in (0, 10):
        values = torch.arange(12, dtype=gates.dtype).reshape(3, 4) + offset
        weights = {name: torch.ones_like(p) for name, p in draft.named_parameters()}
        for name, value in zip(("gate", "gate1", "gate2"), values, strict=True):
            weights[f"mtp_fusion.{name}"] = value
        draft.load_weights((f"model.dfly_layers.{name}", tensor) for name, tensor in weights.items())
        assert draft.mtp_fusion.gates.data_ptr() == address
        torch.testing.assert_close(gates, values)
