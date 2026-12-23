# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the MRV2 GQA DSpark target/draft contract."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.model_loader.utils import get_model_cls
from vllm.model_executor.models import ModelRegistry
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.worker.v2.spec_decode.dspark.speculator as dspark_module
from vllm_ascend.models import register_model
from vllm_ascend.models.quarot_utils import process_weight
from vllm_ascend.models.qwen3_dspark import AscendQwen3DSparkForCausalLM
from vllm_ascend.worker.v2.spec_decode import lmhead_tp_utils
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import (
    AscendDSparkSpeculator,
)

_HIDDEN = 8


def _spec(vllm_config, draft_hf_config) -> AscendDSparkSpeculator:
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.vllm_config = vllm_config
    spec.context_kv_only = False
    spec.draft_model_config = SimpleNamespace(hf_config=draft_hf_config)
    vllm_config.speculative_config = SimpleNamespace(draft_model_config=spec.draft_model_config)
    return spec


def _target() -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(embed_tokens=object(), dspark_aux_capture_materialized=False),
        lm_head=object(),
    )


def _vllm_config(*, quarot: bool) -> SimpleNamespace:
    quant_config = None
    if quarot:
        quant_config = SimpleNamespace(
            quant_description={"optional": {"quarot": {"rotation_map": {"global_rotation": "rotation.safetensors"}}}}
        )
    return SimpleNamespace(
        quant_config=quant_config,
        model_config=SimpleNamespace(model="/target"),
    )


@pytest.mark.parametrize("architecture", ["Qwen3DSparkModel", "Qwen3OmniDSparkModel", "DSparkDraftModel"])
def test_registered_draft_class_declares_capabilities(architecture, monkeypatch):
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    register_model()
    config = SimpleNamespace(
        model=f"/test/{architecture}",
        convert_type="none",
        runner_type="generate",
        trust_remote_code=False,
        model_impl="vllm",
        hf_config=SimpleNamespace(architectures=[architecture]),
        registry=ModelRegistry,
        _get_transformers_backend_cls=lambda: "TransformersForCausalLM",
    )
    draft_cls = get_model_cls(config)
    assert not hasattr(draft_cls, "configure_target_aux_hidden_capture")
    if architecture != "DSparkDraftModel":
        assert draft_cls is AscendQwen3DSparkForCausalLM


def test_draft_without_hook_preserves_target_capture(monkeypatch):
    config = SimpleNamespace(architectures=["DSparkDraftModel"])
    target = _target()
    draft = object()

    def load(*args):
        return draft

    monkeypatch.setattr(DSparkSpeculator, "load_draft_model", load)
    assert _spec(_vllm_config(quarot=True), config).load_draft_model(target, set()) is draft
    assert target.model.dspark_aux_capture_materialized is False
    assert vars(config) == {"architectures": ["DSparkDraftModel"]}


def test_process_weight_preserves_the_unrotated_projection():
    generator = torch.Generator().manual_seed(7)
    rotation, _ = torch.linalg.qr(torch.randn(_HIDDEN, _HIDDEN, dtype=torch.float64, generator=generator))
    inputs = torch.randn(3, 5, _HIDDEN, dtype=torch.float64, generator=generator)
    weight = torch.randn(_HIDDEN, 5 * _HIDDEN, dtype=torch.float64, generator=generator)

    expected = torch.nn.functional.linear(inputs.reshape(3, -1), weight)
    actual = torch.nn.functional.linear((inputs @ rotation).reshape(3, -1), process_weight(weight, rotation))

    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-6)


@pytest.mark.parametrize(
    "num_rows,mode",
    [(rows, "tp") for rows in (0, 3, 8, 9)] + [(9, "disabled"), (3, "adaptive"), (3, "context-only")],
)
def test_dspark_lmhead_aligns_collective_rows_and_trims_logits(monkeypatch, num_rows, mode):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.context_kv_only = mode == "context-only"
    spec.max_num_reqs, spec.num_speculative_steps = 4, 2
    spec.use_local_argmax_reduction = False
    spec.enable_adaptive_verification = mode == "adaptive"
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    compute_logits = MagicMock(side_effect=lambda hidden: hidden @ weight)
    model = SimpleNamespace(compute_draft_logits=compute_logits)
    for module in (dspark_module, lmhead_tp_utils):
        monkeypatch.setattr(module, "lmhead_tp_enable", lambda: mode != "disabled")
    if mode == "adaptive":
        spec._lmhead_tp_validate_draft_sampling()
    spec._lmhead_tp_wrap_draft_logits(model)

    if mode in ("disabled", "context-only"):
        assert model.compute_draft_logits is compute_logits
    if spec.context_kv_only:
        return
    hidden = torch.arange(num_rows * 2, dtype=torch.float32).reshape(num_rows, 2)
    if mode != "disabled" and num_rows > 8:
        with pytest.raises(ValueError, match="exceed the group-agreed capacity"):
            model.compute_draft_logits(hidden)
        compute_logits.assert_not_called()
        return
    torch.testing.assert_close(model.compute_draft_logits(hidden), hidden @ weight)
    compute_logits.assert_called_once()
    padded = compute_logits.call_args.args[0]
    assert padded.shape == (num_rows if mode == "disabled" else 8, 2)
    torch.testing.assert_close(padded[:num_rows], hidden)
    assert torch.count_nonzero(padded[num_rows:]) == 0


@pytest.mark.parametrize("architecture,use_flashmla", [("MLA", True), ("GQA", False), (None, False)])
def test_non_dcp_draft_does_not_copy_lengths_to_host(architecture, use_flashmla):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.use_dcp = False
    spec.attn_architecture = architecture
    spec.use_flashmla = use_flashmla
    spec.input_buffers = MagicMock()
    spec.input_buffers.seq_lens.__getitem__.side_effect = AssertionError("unexpected host length access")
    lengths = spec._prepare_draft_dcp_metadata_inputs(2, 3)
    assert lengths is None


def test_non_dcp_fia_mla_copies_exact_lengths_and_zeros_padding():
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.use_dcp = False
    spec.use_flashmla = False
    spec.attn_architecture = "MLA"
    spec.input_buffers = SimpleNamespace(seq_lens=torch.tensor([11, 23, 99], dtype=torch.int32))
    lengths = spec._prepare_draft_dcp_metadata_inputs(2, 3)
    torch.testing.assert_close(lengths, torch.tensor([11, 23, 0], dtype=torch.int32))


@pytest.mark.parametrize("use_flashmla", [False, True])
def test_mla_dcp_draft_uses_exact_device_lengths(monkeypatch, use_flashmla):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.use_dcp = True
    spec.use_flashmla = use_flashmla
    spec.attn_architecture = "MLA"
    spec.target_input_buffers = SimpleNamespace(seq_lens_cpu=object())
    spec.input_buffers = SimpleNamespace(seq_lens=torch.tensor([11, 23, 99], dtype=torch.int32))
    monkeypatch.setattr(AscendDSparkSpeculator, "max_model_len", 1024, raising=False)
    spec.dcp_manager = MagicMock()
    lengths = spec._prepare_draft_dcp_metadata_inputs(2, 3)
    if use_flashmla:
        assert lengths is None
    else:
        torch.testing.assert_close(lengths, torch.tensor([11, 23, 0], dtype=torch.int32))
    spec.dcp_manager.prepare_draft_dcp_metadata_inputs.assert_not_called()
