# SPDX-License-Identifier: Apache-2.0
"""Unit tests for deferring Qwen4Exp MTP hidden-buffer copies outside compile."""

from types import SimpleNamespace
from typing import Any

import torch

from vllm_ascend.models.qwen4_exp import model as qwen4_model


def _make_backbone(*, with_aux: bool = False) -> Any:
    backbone: Any = object.__new__(qwen4_model.AscendQwen4ExpModel)
    torch.nn.Module.__init__(backbone)
    backbone._defer_mtp_hidden_copy = False
    backbone._mtp_hidden_buffer = torch.full((8, 12), -7.0)
    backbone.aux_hidden_state_layers = [1] if with_aux else []
    backbone.use_hc_sequence_parallel = False
    backbone.start_layer = 0
    backbone.end_layer = 0
    backbone.layers = torch.nn.ModuleList()
    backbone.config = SimpleNamespace(hidden_size=3, hc_count=4)
    backbone.embed_input_ids = lambda ids: torch.ones((ids.shape[0], 3))
    expected_sample = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    expected_multi = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    backbone._expected_sample = expected_sample
    backbone._expected_multi = expected_multi
    backbone._expected_aux = [torch.full((2, 3), 5.0)]
    backbone.hyper_connection_mixer = SimpleNamespace(
        mix=lambda _h: (expected_multi, expected_sample, None),
        combine_and_mix=lambda _h, _b, _i: (expected_multi, expected_sample, None),
    )
    return backbone


def test_mtp_hidden_copy_deferred_outside_compiled_forward(monkeypatch) -> None:
    monkeypatch.setattr(
        qwen4_model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    observed: dict[str, bool] = {}

    def _fake_compiled_call(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = self.forward(*args, **kwargs)
        observed["mutated_inside_compile"] = not torch.all(self._mtp_hidden_buffer == -7.0).item()
        observed["defer_flag_during_compile"] = self._defer_mtp_hidden_copy
        return out

    monkeypatch.setattr(qwen4_model.AscendQwen4ExpModel.__bases__[0], "__call__", _fake_compiled_call)
    backbone = _make_backbone(with_aux=False)
    out = backbone(torch.tensor([1, 2]), torch.tensor([0, 1]))

    assert isinstance(out, torch.Tensor)
    assert torch.equal(out, backbone._expected_sample)
    assert observed == {"mutated_inside_compile": False, "defer_flag_during_compile": True}
    assert backbone._defer_mtp_hidden_copy is False
    assert torch.equal(backbone._mtp_hidden_buffer[:2], backbone._expected_multi)
    assert torch.all(backbone._mtp_hidden_buffer[2:] == -7.0)


def test_mtp_hidden_copy_deferred_preserves_dflash2_aux_tuple(monkeypatch) -> None:
    monkeypatch.setattr(
        qwen4_model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    observed: dict[str, bool] = {}

    def _fake_compiled_call(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = self.forward(*args, **kwargs)
        observed["mutated_inside_compile"] = not torch.all(self._mtp_hidden_buffer == -7.0).item()
        return out

    monkeypatch.setattr(qwen4_model.AscendQwen4ExpModel.__bases__[0], "__call__", _fake_compiled_call)
    backbone = _make_backbone(with_aux=True)

    def _fake_forward_with_aux(*_args: Any, **_kwargs: Any) -> Any:
        assert backbone._defer_mtp_hidden_copy is True
        return backbone._expected_sample, backbone._expected_aux, backbone._expected_multi

    monkeypatch.setattr(backbone, "_forward_with_dflash2_aux", _fake_forward_with_aux)
    out = backbone(torch.tensor([1, 2]), torch.tensor([0, 1]))

    assert isinstance(out, tuple) and len(out) == 2
    sample_out, aux_out = out
    assert torch.equal(sample_out, backbone._expected_sample)
    assert aux_out == backbone._expected_aux
    assert observed["mutated_inside_compile"] is False
    assert torch.equal(backbone._mtp_hidden_buffer[:2], backbone._expected_multi)
    assert torch.all(backbone._mtp_hidden_buffer[2:] == -7.0)


def test_finalize_deferred_mtp_hidden_passes_through_intermediate_tensors() -> None:
    backbone: Any = object.__new__(qwen4_model.AscendQwen4ExpModel)
    backbone._mtp_hidden_buffer = torch.zeros((4, 8))
    sentinel = object()
    assert backbone._finalize_deferred_mtp_hidden(sentinel) is sentinel
    assert torch.all(backbone._mtp_hidden_buffer == 0.0)
