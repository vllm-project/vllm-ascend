# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from vllm_ascend.quantization.quarot_mtp_boundary import (
    QUAROT_MTP_SCHEME,
    _refresh_mtp_transforms,
    load_quarot_mtp_boundary,
    prepare_quarot_target_hidden_states,
    quarot_mtp_packed_final_states,
    wrap_quarot_mtp_load_weights,
)

_GATE = "mtp.layers.0.mlp.shared_expert_gate"


def _write_boundary(root, rotation, gamma, *, file="optional/mtp-boundary.safetensors", gamma_name="main_norm_gamma"):
    tensors = {gamma_name: gamma}
    if rotation is not None:
        tensors["rotation_block"] = rotation
    data = save(tensors)
    manifest = {
        "scheme": QUAROT_MTP_SCHEME,
        "runtime_overlay_required": True,
        "sidecar": file,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    sidecar = root / manifest["sidecar"]
    sidecar.parent.mkdir(exist_ok=True)
    sidecar.write_bytes(data)
    (root / "mtp-boundary-manifest.json").write_text(json.dumps(manifest))
    return sidecar


@pytest.mark.parametrize("with_boundary,with_metadata", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16])
def test_mtp_loader_preserves_native_gate_weights(tmp_path, with_boundary, with_metadata, dtype):
    model = torch.nn.Module()
    model.norm = torch.nn.LayerNorm(32)
    draft = SimpleNamespace(
        model=model,
        config=SimpleNamespace(hidden_size=32),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path))),
    )
    weight = torch.arange(-16, 16, dtype=dtype).reshape(1, 32)
    weights = {"mtp.norm.weight": torch.zeros(32), _GATE + ".weight": weight}
    if dtype == torch.int8:
        # Dequantizing first would truncate every value to zero on copy into an INT8 gate.
        weights[_GATE + ".weight_scale"] = torch.tensor([[0.000274658203125]])
        weights[_GATE + ".weight_offset"] = torch.zeros(1, 1)

    rotation = torch.eye(32).roll(1, 0)
    gamma = torch.linspace(0.5, 1.5, 32)
    if with_metadata:
        metadata = {
            "scheme": "qwen3_5_mtp_quarot_v1",
            "file": "optional/other-boundary.safetensors",
            "gamma_tensor": "other_gamma",
            "rotation_file": "optional/quarot.safetensors",
        }
        draft.vllm_config.quant_config = SimpleNamespace(quant_description={"optional": {"mtp_boundary": metadata}})
        if with_boundary:
            _write_boundary(tmp_path, rotation, gamma, file=metadata["file"], gamma_name=metadata["gamma_tensor"])
    elif with_boundary:
        _write_boundary(tmp_path, rotation, gamma)

    params = {name: torch.empty_like(tensor) for name, tensor in weights.items()}

    def load_into_parameters(draft, items):
        loaded = set()
        for name, tensor in items:
            params[name].copy_(tensor)
            loaded.add(name)
        return loaded

    loaded = wrap_quarot_mtp_load_weights(load_into_parameters)(draft, iter(weights.items()))
    assert loaded == set(weights)
    torch.testing.assert_close(params, weights)
    if not with_boundary:
        assert not hasattr(model, "quarot_mtp_target")
        assert not hasattr(model, "quarot_mtp_output")
        return

    torch.testing.assert_close(model.quarot_mtp_target[0], rotation.T @ torch.diag(gamma) @ rotation)
    assert not any(key.startswith("quarot_mtp_") for key in model.state_dict())


def test_mtp_reload_refreshes_both_transforms_in_place(tmp_path):
    model = torch.nn.Module()
    model.norm = torch.nn.LayerNorm(64, dtype=torch.bfloat16)
    draft = SimpleNamespace(
        model=model,
        config=SimpleNamespace(hidden_size=64),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path))),
    )

    def load_norm(draft, weight):
        with torch.no_grad():
            draft.model.norm.weight.copy_(weight)

    load_weights = wrap_quarot_mtp_load_weights(load_norm)
    _write_boundary(tmp_path, torch.eye(32), torch.ones(64))
    load_weights(draft, torch.zeros(64))
    target, output = model.quarot_mtp_target, model.quarot_mtp_output

    gamma = torch.linspace(0.5, 1.5, 64)
    _write_boundary(tmp_path, torch.eye(32), gamma)
    load_weights(draft, torch.full((64,), 0.25))
    assert model.quarot_mtp_target is target and model.quarot_mtp_output is output
    torch.testing.assert_close(target, torch.diag_embed(gamma.reshape(2, 32)))
    logits, feedback = output.chunk(2, dim=-1)
    torch.testing.assert_close(logits, torch.diag_embed(1.25 / gamma.reshape(2, 32)))
    torch.testing.assert_close(feedback, 1.25 * torch.eye(32).expand(2, -1, -1))

    (tmp_path / "mtp-boundary-manifest.json").unlink()
    load_weights(draft, torch.zeros(64))
    hidden = torch.randn(1, 64)
    assert prepare_quarot_target_hidden_states(draft, hidden) is hidden
    assert not hasattr(model, "quarot_mtp_output")


@pytest.mark.parametrize("corruption", ["checksum", "zero_gamma", "nonorthogonal", "missing_block"])
def test_reject_invalid_boundary_before_drafting(tmp_path, corruption):
    rotation = torch.eye(32)
    gamma = torch.ones(32)
    if corruption == "zero_gamma":
        gamma[0] = 0
    elif corruption == "nonorthogonal":
        rotation[0, 0] = 2
    elif corruption == "missing_block":
        rotation = None
    sidecar = _write_boundary(tmp_path, rotation, gamma)
    if corruption == "checksum":
        sidecar.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="hash mismatch|Invalid QuaRot|not orthogonal|Missing rotation_block"):
        load_quarot_mtp_boundary(str(tmp_path), 32)


@pytest.mark.parametrize("file", ["optional/different.safetensors", "../outside.safetensors"])
def test_reject_conflicting_mtp_metadata(tmp_path, file):
    _write_boundary(tmp_path, torch.eye(32), torch.ones(32))
    metadata = {"scheme": "qwen3_5_mtp_quarot_v1", "file": file, "gamma_tensor": "main_norm_gamma"}
    with pytest.raises(ValueError, match="manifest|mtp_boundary.file"):
        load_quarot_mtp_boundary(str(tmp_path), 32, {"optional": {"mtp_boundary": metadata}})


@pytest.mark.parametrize("use_residual", [True, False])
def test_rotated_mtp_matches_unrotated_shared_head_and_feedback(use_residual):
    rng = torch.Generator().manual_seed(42)
    block, _ = torch.linalg.qr(torch.randn(32, 32, generator=rng))
    rotation = torch.block_diag(block, block)
    gamma = torch.linspace(0.5, 2.0, 64)
    norm_weight = torch.linspace(-0.25, 0.25, 64)
    hidden = torch.randn(3, 64, generator=rng)
    residual = torch.randn(3, 64, generator=rng) if use_residual else None
    head = torch.randn(7, 64, generator=rng)
    model = torch.nn.Module()
    model.norm = torch.nn.LayerNorm(64)
    with torch.no_grad():
        model.norm.weight.copy_(norm_weight)
    _refresh_mtp_transforms(model, block, gamma)
    draft = SimpleNamespace(model=model)
    target = prepare_quarot_target_hidden_states(draft, hidden @ rotation)
    torch.testing.assert_close(target, (hidden * gamma) @ rotation)

    packed = quarot_mtp_packed_final_states(
        hidden @ rotation, residual @ rotation if use_residual else None, 1e-6, model.quarot_mtp_output
    )
    logits_input, feedback = packed.chunk(2, dim=-1)
    summed = hidden + residual if use_residual else hidden
    reference = torch.nn.functional.rms_norm(summed, (64,), 1 + norm_weight, eps=1e-6)
    folded_head = (head * gamma) @ rotation
    torch.testing.assert_close(logits_input @ folded_head.T, reference @ head.T, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(feedback, reference @ rotation)
