# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from vllm import ModelRegistry
from vllm.config import set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear

if find_spec("vllm.v1.worker.gpu.spec_decode.dmtp") is None:
    pytest.skip("Requires upstream DMTP support from vLLM #71185", allow_module_level=True)

from vllm.model_executor.models.qwen3_dmtp import MTPT1Residual  # noqa: E402

from vllm_ascend.models import register_model  # noqa: E402
from vllm_ascend.models.qwen3_dmtp import Qwen3DMTPForCausalLM, Qwen3DMTPModel  # noqa: E402


@pytest.mark.parametrize("architecture", ["DFlash2T1ResidualDraftModel", "DFlash2T1LowRankResidualDraftModel"])
def test_registered_checkpoint_uses_the_ascend_dmtp_model(architecture):
    register_model()
    assert ModelRegistry.models[architecture].load_model_cls() is Qwen3DMTPForCausalLM


def _tiny_model(activation="silu") -> Qwen3DMTPForCausalLM:
    # Exercise the real loader and embedding entry point without creating TP
    # groups or allocating a target model.
    wrapper = Qwen3DMTPForCausalLM.__new__(Qwen3DMTPForCausalLM)
    nn.Module.__init__(wrapper)
    model = Qwen3DMTPModel.__new__(Qwen3DMTPModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=4, dflash_config={"block_size": 8})
    wrapper.config = model.config
    model._context_kv_proj = None
    model.embed_tokens = nn.Embedding(32, 4, dtype=torch.bfloat16)
    model.input_embedding_scale = 1.0
    model.mask_embedding = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16), requires_grad=False)
    model.has_separate_mask_embedding = False
    model.mtp_prefix_conditioner = MTPT1Residual(4, 2, 1e-6, torch.bfloat16, activation=activation)
    wrapper.model = model
    return wrapper


@pytest.mark.parametrize("separate_mask", [False, True])
@pytest.mark.parametrize("activation", ["silu", "none"])
def test_t1_embedding_matches_checkpoint_reference_for_each_request(separate_mask, activation):
    torch.manual_seed(47)
    wrapper = _tiny_model(activation)
    model = wrapper.model
    model.input_embedding_scale = 0.5
    model.has_separate_mask_embedding = separate_mask
    model.mask_token_id = 7
    if separate_mask:
        model.mask_embedding = nn.Parameter(torch.randn(4, dtype=torch.bfloat16))
    down = torch.randn(2, 4, dtype=torch.bfloat16)
    up = torch.randn(4, 2, dtype=torch.bfloat16)
    model.load_weights(iter([("mtp_prefix_conditioner.down.weight", down), ("mtp_prefix_conditioner.up.weight", up)]))
    tokens = torch.tensor([[2, 3, 7, 7, 7, 7, 7, 7], [3, 2, 7, 7, 7, 7, 7, 7]])
    predictor = torch.tensor([[5.0, 1.0, -1.0, -5.0], [3.0, -5.0, 0.0, 1.0]], dtype=torch.bfloat16)
    result = wrapper.embed_dmtp_inputs(tokens.flatten(), predictor).view(2, 8, 4)
    reference = model.embed_tokens(tokens) * model.input_embedding_scale
    if separate_mask:
        reference[:, 2:] = model.mask_embedding * model.input_embedding_scale
    for row, state in enumerate(predictor):
        normalized = torch.nn.functional.rms_norm(state.float(), (4,), eps=1e-6).bfloat16()
        projected = down @ normalized
        if activation == "silu":
            projected = torch.nn.functional.silu(projected)
        reference[row, 1] += up @ projected
    torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_loader_rejects_checkpoint_with_missing_t1_residual():
    model = _tiny_model().model
    with pytest.raises(ValueError, match=r"mtp_prefix_conditioner\.up\.weight"):
        model.load_weights(iter([("mtp_prefix_conditioner.down.weight", torch.zeros(2, 4))]))


@pytest.mark.parametrize(
    ("nested", "top_level", "centered"),
    [(None, None, False), (False, None, False), (True, None, True), (None, True, True), (True, True, True)],
)
def test_loader_applies_checkpoint_hidden_norm_convention(nested, top_level, centered):
    model = _tiny_model().model
    if nested is not None:
        model.config.dflash_config["hidden_norm_zero_centered_gamma"] = nested
    if top_level is not None:
        model.config.hidden_norm_zero_centered_gamma = top_level
    config = MagicMock()
    config.quant_config = None
    config.compilation_config.custom_ops = ["all"]
    with set_current_vllm_config(config):
        model.hidden_norm = RMSNorm(4, eps=1e-6)
    gamma = torch.tensor([0.1, -0.2, 0.3, -0.4])
    weights = [(name, parameter.detach().clone()) for name, parameter in model.named_parameters()]
    weights = [(name, gamma if name == "hidden_norm.weight" else tensor) for name, tensor in weights]
    model.load_weights(iter(weights))
    hidden = torch.tensor([[1.0, -2.0, 3.0, -4.0]])
    expected = torch.nn.functional.rms_norm(hidden, (4,), eps=1e-6) * (1 + gamma if centered else gamma)
    torch.testing.assert_close(model.hidden_norm.forward_native(hidden), expected)


@pytest.mark.parametrize("loader", ["weight_loader", "weight_loader_v2"])
def test_loader_checks_packed_and_split_weights_on_each_load(monkeypatch, loader):
    model = _tiny_model().model
    layer = nn.Module()
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1))
    with set_current_vllm_config(MagicMock()):
        layer.qkv_proj = QKVParallelLinear(4, 2, 2, bias=False, disable_tp=True)
        layer.gate_up_proj = MergedColumnParallelLinear(4, [4, 4], bias=False, disable_tp=True)
    for projection in (layer.qkv_proj, layer.gate_up_proj):
        projection.weight.weight_loader = getattr(projection, loader)
    model.layers = nn.ModuleList([layer])
    residual = [
        (name, parameter.detach().clone())
        for name, parameter in model.named_parameters()
        if name.startswith("mtp_prefix_conditioner.")
    ]
    split = [(f"layers.0.{shard}_proj.weight", torch.randn(4, 4)) for shard in ("q", "k", "v", "gate", "up")]
    qkv = torch.cat([tensor for _, tensor in split[:3]])
    gate_up = torch.cat([tensor for _, tensor in split[3:]])
    packed = [("layers.0.qkv_proj.weight", qkv), ("layers.0.gate_up_proj.weight", gate_up)]

    for weights in (packed, split):
        model.load_weights(iter(residual + weights))
        torch.testing.assert_close(layer.qkv_proj.weight, qkv)
        torch.testing.assert_close(layer.gate_up_proj.weight, gate_up)

    def interrupted_checkpoint():
        yield split[0]
        raise OSError("interrupted checkpoint")

    with pytest.raises(OSError, match="interrupted checkpoint"):
        model.load_weights(interrupted_checkpoint())
    with pytest.raises(ValueError) as exc:
        model.load_weights(iter(residual + split[1:4]))
    assert "layers.0.qkv_proj.weight.q" in str(exc.value)
    assert "layers.0.gate_up_proj.weight.1" in str(exc.value)
