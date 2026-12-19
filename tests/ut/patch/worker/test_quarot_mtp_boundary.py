# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from vllm_ascend.patch.worker.gate_adapter import adapt_mtp_shared_expert_gate
from vllm_ascend.patch.worker.quarot_mtp_boundary import (
    QUAROT_MTP_SCHEME,
    load_quarot_mtp_boundary,
    load_quarot_mtp_weights,
    quarot_mtp_final_states,
    restore_quarot_target_hidden,
)

_GATE = "mtp.layers.0.mlp.shared_expert_gate"


def _write_boundary(root, rotation, gamma):
    data = save({"rotation_block": rotation, "main_norm_gamma": gamma})
    manifest = {
        "scheme": QUAROT_MTP_SCHEME,
        "runtime_overlay_required": True,
        "sidecar": "optional/mtp-boundary.safetensors",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    sidecar = root / manifest["sidecar"]
    sidecar.parent.mkdir()
    sidecar.write_bytes(data)
    (root / "mtp-boundary-manifest.json").write_text(json.dumps(manifest))
    return sidecar


def test_gate_conversion_only_for_quarot_checkpoints(tmp_path):
    model = torch.nn.Module()
    model.norm = torch.nn.LayerNorm(32)
    draft = SimpleNamespace(
        model=model,
        config=SimpleNamespace(hidden_size=32),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path))),
    )
    weight = torch.arange(-16, 16, dtype=torch.int8).reshape(1, 32)
    weights = [
        (_GATE + ".weight_scale", torch.tensor([[0.125]])),
        ("mtp.norm.weight", torch.zeros(32)),
        (_GATE + ".weight", weight),
        (_GATE + ".weight_offset", torch.zeros(1, 1)),
    ]

    def collect(draft, items):
        return dict(items)

    plain = load_quarot_mtp_weights(draft, iter(weights), collect)
    assert plain == dict(weights)
    assert not hasattr(model, "quarot_mtp_rotation")

    rotation = torch.eye(32).roll(1, 0)
    gamma = torch.linspace(0.5, 1.5, 32)
    _write_boundary(tmp_path, rotation, gamma)
    loaded = load_quarot_mtp_weights(draft, iter(weights), collect)
    assert set(loaded) == {"mtp.norm.weight", _GATE + ".weight"}
    torch.testing.assert_close(loaded[_GATE + ".weight"], (weight.float() / 8).bfloat16())
    torch.testing.assert_close(model.quarot_mtp_rotation, rotation)
    torch.testing.assert_close(model.quarot_mtp_main_gamma, gamma)
    assert not any(key.startswith("quarot_mtp_") for key in model.state_dict())


@pytest.mark.parametrize("corruption", ["checksum", "zero_gamma", "nonorthogonal"])
def test_reject_invalid_boundary_before_drafting(tmp_path, corruption):
    rotation = torch.eye(32)
    gamma = torch.ones(32)
    if corruption == "zero_gamma":
        gamma[0] = 0
    elif corruption == "nonorthogonal":
        rotation[0, 0] = 2
    sidecar = _write_boundary(tmp_path, rotation, gamma)
    if corruption == "checksum":
        sidecar.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="hash mismatch|Invalid QuaRot|not orthogonal"):
        load_quarot_mtp_boundary(str(tmp_path), 32)


@pytest.mark.parametrize("offset", [None, 1.0])
def test_reject_incomplete_or_asymmetric_gate(offset):
    weights = [
        (_GATE + ".weight", torch.ones(1, 32, dtype=torch.int8)),
        (_GATE + ".weight_scale", torch.ones(1, 1)),
    ]
    if offset is not None:
        weights.append((_GATE + ".weight_offset", torch.tensor([[offset]])))
    with pytest.raises(ValueError, match="missing|must be zero"):
        list(adapt_mtp_shared_expert_gate(weights, hidden_size=32))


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
    target = restore_quarot_target_hidden(hidden @ rotation, block, gamma)
    torch.testing.assert_close(target, (hidden * gamma) @ rotation)

    logits_input, feedback = quarot_mtp_final_states(
        hidden @ rotation, residual @ rotation if use_residual else None, norm_weight, 1e-6, block, gamma
    )
    summed = hidden + residual if use_residual else hidden
    reference = torch.nn.functional.rms_norm(summed, (64,), 1 + norm_weight, eps=1e-6)
    folded_head = (head * gamma) @ rotation
    torch.testing.assert_close(logits_input @ folded_head.T, reference @ head.T, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(feedback, reference @ rotation)
