# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused tests for Qwen4Exp DSpark hc_mix capture and baseline guards."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig

from vllm_ascend.patch.platform.patch_speculative_config import (
    _QWEN4_EXP_PATCH_MARK,
    _install_qwen4_exp_speculative_patch,
)
from vllm_ascend.utils import vllm_version_is


def _import_qwen4_model():
    from vllm_ascend.models.qwen4_exp import model as qwen4_model

    return qwen4_model


class _AddAttn(nn.Module):
    def __init__(self, delta: float) -> None:
        super().__init__()
        self.delta = delta

    def forward(self, *, hidden_states: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        del positions
        return hidden_states + self.delta


class _MiniLayer(nn.Module):
    def __init__(self, layer_type: str, delta: float) -> None:
        super().__init__()
        self.layer_type = layer_type
        setattr(self, "linear_attn" if layer_type == "linear_attention" else "self_attn", _AddAttn(delta))

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        attn = self.linear_attn if self.layer_type == "linear_attention" else self.self_attn
        return attn(hidden_states=hidden_states, positions=positions)


def _upstream_qwen4_model_base(qwen4_model):
    return next(cls for cls in qwen4_model.AscendQwen4ExpModel.__mro__[1:] if cls.__name__ == "Qwen4ExpModel")


def _make_qwen4_config(
    *, arch: str = "Qwen3DSparkModel", aux_hidden_state: str = "hc_mix", pp_size: int = 1, enable_dbo: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(mamba_ssm_cache_dtype="auto"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hc_count=2, ple_layer_ids=[1], indexer_n_heads=4, mamba_ssm_dtype=None),
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False,
            pipeline_parallel_size=pp_size,
            enable_dbo=enable_dbo,
            ubatch_size=1,
            prefill_context_parallel_size=1,
            use_ubatching=False,
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            draft_model_config=SimpleNamespace(
                architectures=[arch], hf_config=SimpleNamespace(aux_hidden_state=aux_hidden_state)
            ),
        ),
    )


def _make_backbone(qwen4_model, *, vllm_config: SimpleNamespace | None = None):
    def init_layers(self, *, vllm_config, prefix=""):
        del prefix
        nn.Module.__init__(self)
        if not vllm_version_is("0.35.0"):
            from vllm.models.qwen4_exp.common.hyperconnection import resolve_aux_hidden_state_source

            self._aux_hidden_state_source = resolve_aux_hidden_state_source(vllm_config.speculative_config)
        self.config = SimpleNamespace(num_hidden_layers=4, hc_num_streams=2)
        self.start_layer, self.end_layer = 0, 4
        self.use_hc_sequence_parallel = False
        self._mtp_hidden_buffer = None
        self.aux_hidden_state_layers = ()
        self.layers = nn.ModuleList(
            [
                _MiniLayer("linear_attention", 1.0),
                _MiniLayer("linear_attention", 2.0),
                _MiniLayer("indexed_attention", 3.0),
                _MiniLayer("linear_attention", 4.0),
            ]
        )

    base_cls = _upstream_qwen4_model_base(qwen4_model)
    with patch.object(base_cls, "__init__", init_layers):
        return qwen4_model.AscendQwen4ExpModel(vllm_config=vllm_config or _make_qwen4_config())


def test_dspark_aux_capture_matches_pinned_baseline(monkeypatch) -> None:
    """Use local hc_mix hooks on v0.35.0 and delegate directly to upstream on main."""
    qwen4_model = _import_qwen4_model()
    with pytest.raises(NotImplementedError, match="pipeline_parallel_size == 1"):
        _make_backbone(qwen4_model, vllm_config=_make_qwen4_config(pp_size=2))

    backbone = _make_backbone(qwen4_model)
    base_cls = _upstream_qwen4_model_base(qwen4_model)
    monkeypatch.setattr(qwen4_model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    # Guard against calling @torch.compiler.disable-wrapped vllm_version_is inside compiled forward().
    monkeypatch.setattr(
        qwen4_model,
        "vllm_version_is",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("vllm_version_is must be cached in __init__")),
    )
    x = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    positions = torch.tensor([0])

    if vllm_version_is("0.35.0"):

        def fake_super_forward(self, input_ids, pos, **_kwargs):
            hidden = input_ids.to(torch.float32)
            for layer in self.layers:
                hidden = layer(hidden, pos)
            return hidden * 10.0

        monkeypatch.setattr(base_cls, "forward", fake_super_forward)
        backbone._set_aux_hidden_state_layers((1, 2))
        for bad_layers in ((-1,), (1, 5)):
            with pytest.raises(ValueError, match="Invalid Qwen4 hc_mix layer index"):
                backbone._set_aux_hidden_state_layers(bad_layers)
        assert backbone.aux_hidden_state_layers == (1, 2) and len(backbone._hc_mix_handles) == 2

        backbone._set_aux_hidden_state_layers((0, 2, 4))
        assert len(backbone._hc_mix_handles) == 2
        sample, captured = backbone.forward(x, positions)
        assert backbone._hc_mix_inputs is None and len(captured) == 3
        torch.testing.assert_close(captured[0], x)
        torch.testing.assert_close(captured[1], x + 3.0)
        torch.testing.assert_close(captured[2], sample)
        torch.testing.assert_close(sample, (x + 10.0) * 10.0)

        backbone.layers[0].linear_attn(hidden_states=x)
        assert backbone._hc_mix_inputs is None
        backbone._set_aux_hidden_state_layers(())
        assert backbone._hc_mix_handles == []
    else:
        with pytest.raises(ValueError, match="aux_hidden_state"):
            _make_backbone(qwen4_model, vllm_config=_make_qwen4_config(aux_hidden_state="block_input"))
        native_sample = x * 5.0
        native_aux = [x, x + 3.0, native_sample]
        monkeypatch.setattr(base_cls, "forward", lambda self, *a, **kw: (native_sample, native_aux))
        backbone._set_aux_hidden_state_layers((0, 2, 4))
        assert backbone._hc_mix_handles == []
        sample, aux = backbone.forward(x, positions)
        assert sample is native_sample and aux is native_aux


@pytest.mark.parametrize(
    ("arch", "aux_hidden_state", "pp_size", "allowed"),
    [
        ("Qwen3DSparkModel", "hc_mix", 1, True),
        ("Qwen3DSparkModel", "block_input", 1, False),
        ("Qwen3DSparkModel", "hc_mean", 1, False),
        ("Qwen3DSparkModel", "hc_mix", 2, False),
        ("OtherDraftModel", "hc_mix", 1, False),
    ],
)
def test_qwen4_speculative_config_baseline_behavior(
    monkeypatch, arch: str, aux_hidden_state: str, pp_size: int, allowed: bool
) -> None:
    config = _make_qwen4_config(arch=arch, aux_hidden_state=aux_hidden_state, pp_size=pp_size)
    if vllm_version_is("0.35.0"):
        _install_qwen4_exp_speculative_patch()
        if allowed:
            Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(config)
            dbo_cfg = _make_qwen4_config(enable_dbo=True)
            with (
                patch("vllm.model_executor.models.config.logger"),
                pytest.raises(NotImplementedError, match="dual-batch"),
            ):
                Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(dbo_cfg)
        else:
            expected_msg = "pipeline_parallel_size == 1" if pp_size != 1 else "speculative decoding"
            with pytest.raises(NotImplementedError, match=expected_msg):
                Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(config)
    else:
        import vllm.platforms as vllm_platforms
        from vllm.models.qwen4_exp.common.hyperconnection import resolve_aux_hidden_state_source

        from vllm_ascend.platform import NPUPlatform

        monkeypatch.setattr(vllm_platforms, "current_platform", NPUPlatform())
        verify_fn = Qwen4ExpForConditionalGenerationConfig.verify_and_update_config
        assert not getattr(verify_fn, _QWEN4_EXP_PATCH_MARK, False)
        verify_fn(config)
        if aux_hidden_state == "block_input":
            with pytest.raises(ValueError, match="aux_hidden_state"):
                resolve_aux_hidden_state_source(config.speculative_config)
        else:
            assert resolve_aux_hidden_state_source(config.speculative_config) == aux_hidden_state


@pytest.mark.parametrize(
    "source,fmt,pp,enabled",
    [
        (None, "sglang", 1, True),
        ("", "sglang", 1, True),
        ("hc_mix", None, 1, True),
        ("block_input", "sglang", 1, False),
        ("block_input", "sglang", 2, False),
        ("hc_mean", "sglang", 1, False),
        (None, "other", 1, False),
        (None, "sglang", 2, False),
    ],
)
def test_dflash2_legacy_hc_mix(source, fmt, pp, enabled):
    model = _import_qwen4_model()
    config = _make_qwen4_config(arch="DFlash2DraftModel", pp_size=pp)
    spec = config.speculative_config
    spec.method = "dflash"
    hf = spec.draft_model_config.hf_config
    if source is None:
        del hf.aux_hidden_state
    else:
        hf.aux_hidden_state = source
    hf.specforge_artifact = {"format": fmt}
    if source == "block_input":
        with pytest.raises(ValueError, match="aux_hidden_state"):
            model._uses_qwen4_hc_mix(config)
        return
    assert model._uses_qwen4_hc_mix(config) is enabled
    if vllm_version_is("0.35.0"):
        backbone = _make_backbone(model, vllm_config=config)
        backbone._set_aux_hidden_state_layers((0, 2, 4))
        assert len(backbone._hc_mix_handles) == (2 if enabled else 0)
