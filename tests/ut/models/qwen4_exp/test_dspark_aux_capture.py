# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Qwen4Exp DSpark block_input capture and config patch."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig

from vllm_ascend.patch.platform.patch_speculative_config import _install_qwen4_exp_speculative_patch
from vllm_ascend.utils import vllm_version_is


def _import_qwen4_model():
    try:
        from vllm_ascend.models.qwen4_exp import model as qwen4_model
    except ModuleNotFoundError as exc:
        if exc.name == "vllm.models.qwen4_exp" or (exc.name or "").startswith("vllm.models.qwen4_exp."):
            pytest.skip("This vLLM version does not provide Qwen4Exp.")
        raise
    return qwen4_model


class _RecordingAttn(nn.Module):
    def __init__(self, delta: float) -> None:
        super().__init__()
        self.delta = delta
        self.seen: list[torch.Tensor] = []

    def forward(self, *, hidden_states: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        del positions
        self.seen.append(hidden_states)
        return hidden_states + self.delta


class _MiniLayer(nn.Module):
    def __init__(self, layer_type: str, delta: float) -> None:
        super().__init__()
        self.layer_type = layer_type
        if layer_type == "linear_attention":
            self.linear_attn = _RecordingAttn(delta)
        else:
            self.self_attn = _RecordingAttn(delta)

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        attn = self.linear_attn if self.layer_type == "linear_attention" else self.self_attn
        return attn(hidden_states=hidden_states, positions=positions)


def _upstream_qwen4_model_base(qwen4_model):
    return next(cls for cls in qwen4_model.AscendQwen4ExpModel.__mro__[1:] if cls.__name__ == "Qwen4ExpModel")


def _make_backbone(qwen4_model, *, spec_cfg: object = ..., native_aux_source: str | None = None):
    if spec_cfg is ...:
        spec_cfg = SimpleNamespace(
            method="dspark",
            draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(aux_hidden_state="block_input")),
        )

    def init_layers(self, *, vllm_config, prefix=""):
        del vllm_config, prefix
        nn.Module.__init__(self)
        self.config = SimpleNamespace(num_hidden_layers=4, hc_num_streams=2)
        self.start_layer = 0
        self.end_layer = 4
        self.use_hc_sequence_parallel = False
        self._mtp_hidden_buffer = None
        self.aux_hidden_state_layers = ()
        if native_aux_source is not None:
            self._aux_hidden_state_source = native_aux_source
        self.layers = nn.ModuleList(
            [
                _MiniLayer("linear_attention", 1.0),
                _MiniLayer("linear_attention", 2.0),
                _MiniLayer("indexed_attention", 3.0),
                _MiniLayer("linear_attention", 4.0),
            ]
        )

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_ubatching=False),
        speculative_config=spec_cfg,
    )
    # Replace only upstream layer construction so Ascend __init__ and activation predicate run live.
    base_cls = _upstream_qwen4_model_base(qwen4_model)
    with patch.object(base_cls, "__init__", init_layers):
        return qwen4_model.AscendQwen4ExpModel(vllm_config=config)


@pytest.mark.parametrize(
    ("spec_cfg", "expected"),
    [
        (
            SimpleNamespace(
                method="dspark",
                draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(aux_hidden_state="block_input")),
            ),
            True,
        ),
        (
            SimpleNamespace(
                method="dspark",
                draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(aux_hidden_state="hc_mix")),
            ),
            True,
        ),
        (
            SimpleNamespace(
                method="dspark",
                draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(aux_hidden_state="hc_mean")),
            ),
            False,
        ),
        (
            SimpleNamespace(
                method="dflash",
                draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(aux_hidden_state="block_input")),
            ),
            False,
        ),
        (SimpleNamespace(method="dspark", draft_model_config=None), False),
        (None, False),
    ],
    ids=[
        "dspark_block_input",
        "dspark_hc_mix",
        "dspark_hc_mean",
        "dflash_block_input",
        "missing_draft_cfg",
        "no_spec_cfg",
    ],
)
def test_dspark_block_input_init_derivation(spec_cfg, expected: bool) -> None:
    backbone = _make_backbone(_import_qwen4_model(), spec_cfg=spec_cfg)
    assert backbone._dspark_block_input is expected
    assert backbone._use_native_dspark_aux is False
    backbone._set_aux_hidden_state_layers((1,))
    assert backbone.aux_hidden_state_layers == (1,)
    assert len(backbone._dspark_handles) == (1 if expected else 0)


def test_dspark_block_input_hooks_capture_exact_inputs_and_cleanup(monkeypatch) -> None:
    qwen4_model = _import_qwen4_model()
    backbone = _make_backbone(qwen4_model)
    monkeypatch.setattr(qwen4_model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))

    def fake_super_forward(self, input_ids, positions, **_kwargs):
        hidden = input_ids.to(torch.float32)
        for layer in self.layers:
            hidden = layer(hidden, positions)
        return hidden * 10.0

    # Run through real AscendQwen4ExpModel.forward -> super().forward by patching the direct upstream base.
    base_cls = _upstream_qwen4_model_base(qwen4_model)
    monkeypatch.setattr(base_cls, "forward", fake_super_forward)

    # Repeated calls must replace old hooks cleanly without duplicate captures,
    # and invalid layer indices must not mutate existing aux layers or hooks.
    backbone._set_aux_hidden_state_layers((1, 2))
    with pytest.raises(ValueError, match="Invalid Qwen4 DSpark block input index"):
        backbone._set_aux_hidden_state_layers((1, 0))
    assert backbone.aux_hidden_state_layers == (1, 2)
    assert len(backbone._dspark_handles) == 2

    backbone._set_aux_hidden_state_layers((1, 2, 4))
    assert len(backbone._dspark_handles) == 2

    x = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    positions = torch.tensor([0])
    sample, captured = backbone.forward(x, positions)

    assert backbone._dspark_inputs is None
    assert len(captured) == 3
    torch.testing.assert_close(captured[0], x + 1.0)
    torch.testing.assert_close(captured[1], x + 3.0)
    torch.testing.assert_close(captured[2], sample)
    torch.testing.assert_close(sample, (x + 10.0) * 10.0)

    # Calling an attention submodule outside forward() must not crash or leak state.
    backbone.layers[1].linear_attn(hidden_states=x)
    assert backbone._dspark_inputs is None

    # Clearing aux layers removes all forward pre-hooks.
    backbone._set_aux_hidden_state_layers(())
    assert backbone._dspark_handles == []


def test_dspark_native_hc_mix_delegates_without_local_hooks_and_checks_source(monkeypatch) -> None:
    qwen4_model = _import_qwen4_model()
    base_cls = _upstream_qwen4_model_base(qwen4_model)
    monkeypatch.setattr(qwen4_model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(base_cls, "_aux_hidden_state_source", "hc_mean", raising=False)

    hc_mix_spec = SimpleNamespace(
        method="dspark",
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(aux_hidden_state="hc_mix")),
    )
    backbone = _make_backbone(qwen4_model, spec_cfg=hc_mix_spec, native_aux_source="hc_mix")
    assert backbone._dspark_block_input is True
    assert backbone._use_native_dspark_aux is True

    backbone._set_aux_hidden_state_layers((0, 1, 4))
    assert backbone._dspark_handles == []

    x = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    positions = torch.tensor([0])
    native_sample = x * 5.0
    native_aux = [x + 0.5, x + 1.5, native_sample]
    monkeypatch.setattr(base_cls, "forward", lambda self, *a, **kw: (native_sample, native_aux))

    sample, aux = backbone.forward(x, positions)
    assert backbone._dspark_inputs is None
    assert sample is native_sample
    assert aux is native_aux

    # An upstream baseline exposing only 'hc_mean' must not enable native DSpark delegation
    # and must reject mismatched tuple returns rather than silently feeding hc_mean to DSpark.
    mismatched = _make_backbone(qwen4_model, spec_cfg=hc_mix_spec, native_aux_source="hc_mean")
    assert mismatched._use_native_dspark_aux is False
    mismatched._set_aux_hidden_state_layers((1, 2))
    assert len(mismatched._dspark_handles) == 2
    monkeypatch.setattr(base_cls, "forward", lambda self, *a, **kw: (native_sample, [x + 1.0, x + 2.0]))
    with pytest.raises(RuntimeError, match="expected 'hc_mix'"):
        mismatched.forward(x, positions)


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="mono_forward exists only on vLLM main")
def test_mono_forward_bypasses_when_aux_layers_requested(monkeypatch) -> None:
    qwen4_model = _import_qwen4_model()
    backbone = _make_backbone(qwen4_model)
    base_cls = _upstream_qwen4_model_base(qwen4_model)
    sentinel = torch.ones(1, 2)
    monkeypatch.setattr(base_cls, "mono_forward", lambda self, *a, **kw: sentinel)

    assert backbone.mono_forward(torch.zeros(1), torch.zeros(1), None, None, None, None) is sentinel
    backbone._set_aux_hidden_state_layers((1,))
    assert backbone.mono_forward(torch.zeros(1), torch.zeros(1), None, None, None, None) is None


@pytest.mark.parametrize(
    ("arch", "aux_hidden_state", "pp_size", "allowed"),
    [
        ("Qwen3DSparkModel", "block_input", 1, True),
        ("Qwen3DSparkModel", "hc_mix", 1, True),
        ("Qwen3DSparkModel", "hc_mean", 1, False),
        ("Qwen3DSparkModel", "block_input", 2, False),
        ("Qwen3DSparkModel", "hc_mix", 2, False),
        ("OtherDraftModel", "block_input", 1, False),
        ("OtherDraftModel", "hc_mix", 1, False),
    ],
)
def test_qwen4_speculative_config_patch_guards_dspark_scope(
    arch: str,
    aux_hidden_state: str | None,
    pp_size: int,
    allowed: bool,
) -> None:
    _install_qwen4_exp_speculative_patch()

    def make_config(*, enable_dbo: bool = False):
        return SimpleNamespace(
            cache_config=SimpleNamespace(mamba_ssm_cache_dtype="auto"),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    hc_count=2,
                    ple_layer_ids=[1],
                    indexer_n_heads=4,
                    mamba_ssm_dtype=None,
                ),
                multimodal_config=None,
            ),
            parallel_config=SimpleNamespace(
                use_sequence_parallel_moe=False,
                pipeline_parallel_size=pp_size,
                enable_dbo=enable_dbo,
                ubatch_size=1,
            ),
            speculative_config=SimpleNamespace(
                method="dspark",
                draft_model_config=SimpleNamespace(
                    architectures=[arch],
                    hf_config=SimpleNamespace(aux_hidden_state=aux_hidden_state),
                ),
            ),
        )

    config = make_config()
    if allowed:
        from vllm_ascend.patch.platform import patch_speculative_config

        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(config)
        expected_aux = (
            "hc_mix"
            if aux_hidden_state == "block_input" and patch_speculative_config._supports_native_qwen4_exp_hc_mix()
            else aux_hidden_state
        )
        assert config.speculative_config.draft_model_config.hf_config.aux_hidden_state == expected_aux
        # Unrelated upstream errors (e.g. DBO) must still propagate unchanged.
        with (
            patch("vllm.model_executor.models.config.logger"),
            pytest.raises(NotImplementedError, match="dual-batch overlap"),
        ):
            Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(make_config(enable_dbo=True))
    else:
        with pytest.raises(NotImplementedError, match="speculative decoding"):
            Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(config)


@pytest.mark.parametrize(
    ("arch", "aux_hidden_state", "pp_size", "allowed", "expected_aux"),
    [
        ("Qwen3DSparkModel", "block_input", 1, True, "hc_mix"),
        ("Qwen3DSparkModel", "hc_mix", 1, True, "hc_mix"),
        ("Qwen3DSparkModel", "hc_mean", 1, False, "hc_mean"),
        ("Qwen3DSparkModel", "block_input", 2, False, "block_input"),
        ("Qwen3DSparkModel", "hc_mix", 2, False, "hc_mix"),
        ("OtherDraftModel", "block_input", 1, False, "block_input"),
        ("OtherDraftModel", "hc_mix", 1, False, "hc_mix"),
    ],
)
def test_qwen4_speculative_config_patch_post72364_oot_guard_and_normalization(
    monkeypatch,
    arch: str,
    aux_hidden_state: str,
    pp_size: int,
    allowed: bool,
    expected_aux: str,
) -> None:
    """When post-#72364 upstream allows dspark on OOT, normalize block_input and still reject unsupported configs."""
    _import_qwen4_model()
    from vllm.models.qwen4_exp.common import hyperconnection as qwen4_hc

    def fake_resolve(spec_config: object | None) -> str:
        draft_hf = getattr(getattr(spec_config, "draft_model_config", None), "hf_config", None)
        source = getattr(draft_hf, "aux_hidden_state", None)
        if source not in ("hc_mean", "hc_mix"):
            raise ValueError(f"Unsupported Qwen4Exp aux_hidden_state source: {source!r}")
        return str(source)

    def fake_post72364_verify(vllm_config) -> None:
        if getattr(getattr(vllm_config, "parallel_config", None), "enable_dbo", False):
            raise NotImplementedError("Qwen4Exp PLE/QSA does not support dual-batch overlap or microbatching")
        # Mirrors post-#72364 upstream: OOT platform accepts method == "dspark" without raising.

    monkeypatch.setattr(qwen4_hc, "_AUX_HIDDEN_STATE_SOURCES", ("hc_mean", "hc_mix"), raising=False)
    monkeypatch.setattr(qwen4_hc, "resolve_aux_hidden_state_source", fake_resolve, raising=False)
    monkeypatch.setattr(
        Qwen4ExpForConditionalGenerationConfig,
        "verify_and_update_config",
        staticmethod(fake_post72364_verify),
    )
    _install_qwen4_exp_speculative_patch()

    def make_config(*, enable_dbo: bool = False):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size, enable_dbo=enable_dbo),
            speculative_config=SimpleNamespace(
                method="dspark",
                draft_model_config=SimpleNamespace(
                    architectures=[arch],
                    hf_config=SimpleNamespace(aux_hidden_state=aux_hidden_state),
                ),
            ),
        )

    config = make_config()
    if allowed:
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(config)
        assert config.speculative_config.draft_model_config.hf_config.aux_hidden_state == expected_aux
        assert fake_resolve(config.speculative_config) == "hc_mix"
        with pytest.raises(NotImplementedError, match="dual-batch overlap"):
            Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(make_config(enable_dbo=True))
    else:
        with pytest.raises(NotImplementedError, match="Qwen4Exp DSpark speculative decoding on Ascend"):
            Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(config)
        assert config.speculative_config.draft_model_config.hf_config.aux_hidden_state == expected_aux
        # Unrelated upstream errors must still fire before the Ascend DSpark scope error.
        with pytest.raises(NotImplementedError, match="dual-batch overlap"):
            Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(make_config(enable_dbo=True))
