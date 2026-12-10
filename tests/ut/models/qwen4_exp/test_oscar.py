# SPDX-License-Identifier: Apache-2.0
"""ModelSlim QSA checkpoint registration, orientation and gate ordering."""

from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vllm_ascend.models.qwen4_exp.oscar import (
    register_oscar_rotations,
    restore_oscar_output_,
    rotate_oscar_qkv,
    validate_oscar_rotations,
)
from vllm_ascend.models.qwen4_exp.qsa_quantization import modelslim_layer_recipe

_PREFIX = "model.language_model.layers.3.self_attn"
_NAMES = ("q_rot", "k_rot", "v_rot", "o_rot")


def _recipe():
    return {f"{_PREFIX}.{name}": "FLOAT" for name in _NAMES}


def test_modelslim_mtp_layer_recipe_is_independent_of_target():
    key = "indexer.quant_type"
    target = f"{_PREFIX}.{key}"
    draft = f"mtp.layers.3.self_attn.{key}"
    recipe = {target: "QK_MXFP4_DYNAMIC"}
    assert modelslim_layer_recipe(recipe, "language_model.model.layers.3.self_attn", key) == "QK_MXFP4_DYNAMIC"
    assert modelslim_layer_recipe(recipe, "mtp.layers.3.self_attn", key) is None
    recipe[draft] = "QK_FP8_DYNAMIC"
    assert modelslim_layer_recipe(recipe, "model.mtp.layers.3.self_attn", key) == "QK_FP8_DYNAMIC"


@pytest.mark.parametrize("prefix", [_PREFIX, "model.layers.3.self_attn", "language_model.model.layers.3.self_attn"])
def test_qsa_oscar_replicated_parameters_and_validation(prefix):
    layer = nn.Module()
    register_oscar_rotations(layer, _recipe(), prefix, 4)
    assert set(dict(layer.named_parameters())) == set(_NAMES)
    assert all(p.shape == (4, 4) and p.dtype == torch.float32 and not p.requires_grad for p in layer.parameters())
    weights = {name: torch.eye(4) for name in _NAMES}
    layer.load_state_dict({k: v for k, v in weights.items() if k != "v_rot"}, strict=False)
    with pytest.raises(ValueError, match="v_rot"):
        validate_oscar_rotations(layer)
    layer.load_state_dict(weights)
    validate_oscar_rotations(layer)
    layer.v_rot[1, 0] = torch.inf
    with pytest.raises(ValueError, match="v_rot"):
        validate_oscar_rotations(layer)


def test_partial_or_quantized_rotation_recipe_fails():
    recipe = _recipe()
    recipe.pop(f"{_PREFIX}.v_rot")
    with pytest.raises(ValueError, match="four FLOAT"):
        register_oscar_rotations(nn.Module(), recipe, _PREFIX, 4)
    recipe[f"{_PREFIX}.v_rot"] = "W8A8"
    with pytest.raises(ValueError, match="four FLOAT"):
        register_oscar_rotations(nn.Module(), recipe, _PREFIX, 4)


def test_absent_mtp_matrices_preserve_tensor_identity():
    layer = nn.Module()
    register_oscar_rotations(layer, _recipe(), "mtp.layers.3.self_attn", 4)
    assert not dict(layer.named_parameters())
    validate_oscar_rotations(layer)
    q, k, v = (torch.randn(3, 2, 4) for _ in range(3))
    result = rotate_oscar_qkv(layer, q, k, v)
    assert all(a is b for a, b in zip(result, (q, k, v)))
    original = q.clone()
    restore_oscar_output_(layer, q)
    torch.testing.assert_close(q, original)


@pytest.mark.parametrize("shared_qk", [True, False])
def test_rotations_match_exported_modelslim_weights_and_restore_before_gate(shared_qk):
    layer = nn.Module()
    register_oscar_rotations(layer, _recipe(), _PREFIX, 4)
    # Different non-symmetric permutations detect transpose and role swaps.
    qk_rotation = torch.eye(4)[[2, 0, 3, 1]]
    value_rotation = torch.eye(4)[[1, 2, 0, 3]]
    key_rotation = qk_rotation if shared_qk else value_rotation
    layer.load_state_dict(
        {"q_rot": qk_rotation.T, "k_rot": key_rotation.T, "v_rot": value_rotation.T, "o_rot": value_rotation}
    )
    validate_oscar_rotations(layer)
    q = torch.arange(24).reshape(2, 3, 4).to(torch.bfloat16)
    k = torch.arange(8).reshape(2, 1, 4).to(torch.bfloat16)
    v = torch.arange(8, 16).reshape(2, 1, 4).to(torch.bfloat16)
    with patch.object(F, "linear", wraps=F.linear) as linear:
        qr, kr, vr = rotate_oscar_qkv(layer, q, k, v)
    assert linear.call_count == (2 if shared_qk else 3)
    for result, source, rotation in ((qr, q, qk_rotation), (kr, k, key_rotation), (vr, v, value_rotation)):
        torch.testing.assert_close(result, (source.float() @ rotation).to(source.dtype))
    gate = torch.linspace(-2, 2, 4).sigmoid()
    exposed = vr.expand(-1, 3, -1).clone()
    address = exposed.data_ptr()
    restore_oscar_output_(layer, exposed)
    assert exposed.data_ptr() == address
    torch.testing.assert_close(exposed * gate, v.expand_as(exposed) * gate)
