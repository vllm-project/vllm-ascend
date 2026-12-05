# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import silu
from vllm.config import SpeculativeConfig
from vllm.model_executor.models.qwen3_xpress import XPressRefinerHead
from vllm.v1.worker.gpu.spec_decode.xpress.config import XPressSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.xpress.speculator import XPressSpeculator

from vllm_ascend.worker.v2.spec_decode import init_speculator
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.xpress import refiner
from vllm_ascend.worker.v2.spec_decode.xpress.speculator import AscendXPressSpeculator


def make_config(steps):
    spec = object.__new__(SpeculativeConfig)
    spec.method = "dflash"
    spec.custom_method = None
    spec.enforce_eager = False
    spec.num_speculative_tokens = steps
    spec.draft_sample_method = "greedy"
    spec.use_local_argmax_reduction = False
    spec.draft_model_config = SimpleNamespace(
        architectures=["DFlashQwen3XPressModel"],
        hf_config=SimpleNamespace(block_size=16, xpress_block_size=16),
        speculator_config_class=f"{XPressSpeculatorConfig.__module__}.{XPressSpeculatorConfig.__name__}",
    )
    return SimpleNamespace(speculative_config=spec)


@pytest.mark.parametrize("steps", [3, 7, 15])
def test_xpress_dispatches_to_ascend(monkeypatch, steps):
    def init_upstream(self, config, device):
        self.num_jacobi_passes = 6

    monkeypatch.setattr(XPressSpeculator, "__init__", init_upstream)
    assert type(init_speculator(make_config(steps), torch.device("cpu"))) is AscendXPressSpeculator


@pytest.mark.parametrize(
    ("field", "value", "exception", "message"),
    [
        ("num_speculative_tokens", 16, ValueError, "block_size=16"),
        ("xpress_block_size", 3, ValueError, "xpress_block_size=3"),
        ("draft_sample_method", "probabilistic", NotImplementedError, "greedy"),
        ("use_local_argmax_reduction", True, NotImplementedError, "use_local_argmax_reduction"),
    ],
)
def test_xpress_rejects_unsupported_config(field, value, exception, message):
    config = make_config(3)
    spec = config.speculative_config
    target = spec.draft_model_config.hf_config if field == "xpress_block_size" else spec
    setattr(target, field, value)
    with pytest.raises(exception, match=message):
        AscendXPressSpeculator(config, torch.device("cpu"))


def test_xpress_inherits_dflash_graph_policy():
    assert AscendXPressSpeculator.init_cudagraph_manager is AscendDFlashSpeculator.init_cudagraph_manager


def test_xpress_inherits_upstream_draft_loader():
    assert AscendXPressSpeculator.load_draft_model is XPressSpeculator.load_draft_model


@pytest.mark.parametrize("topc", [0, 2])
@pytest.mark.parametrize("steps", [3, 15])
@torch.no_grad()
def test_xpress_refines_active_block_and_returns_last_pass_logits(monkeypatch, topc, steps):
    def swiglu(gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return silu(gate) * up

    def argmax_to_block(base, bias, candidates, block):
        choice = (base + bias).argmax(dim=-1, keepdim=True)
        block[:, 1:] = candidates.gather(-1, choice).squeeze(-1)

    monkeypatch.setattr(refiner.torch_npu, "npu_swiglu", swiglu, raising=False)
    monkeypatch.setattr(refiner, "fused_topc_argmax_to_blk", argmax_to_block)
    head = XPressRefinerHead(3, 1, 16, rank=1, mlp_hidden=1, max_num_reqs=2, topc=topc)
    for parameter in head.parameters():
        if parameter is not head.mix_L:
            parameter.fill_(1.0)
    head.w1.weight[:, 0] = torch.tensor([0.0, 2.0, -2.0])
    head.w2.weight[:, 0] = torch.tensor([0.0, 1.0, -1.0])
    head.mix_L[0, 1, 0] = 0.5
    mixer = head.mix_L.clone()
    head.process_weights_after_loading()

    hidden = torch.zeros(2, steps + 1, 1)
    base = torch.tensor([1.0, 0.0, -4.0]).expand(2, steps + 1, -1)
    anchors = torch.tensor([1, 0])
    draft, logits = refiner.jacobi_refine_greedy(head, base, hidden, anchors, anchors, steps, return_logits=True)

    # The base predicts 0 everywhere. Request 0's anchor changes one more
    # draft slot each pass, while request 1 stays at the original prediction.
    torch.testing.assert_close(draft, anchors[:, None].expand(-1, steps))
    torch.testing.assert_close(head.mix_L, mixer)
    converged = anchors[:, None].expand(-1, head.block_size)
    full_hidden = torch.zeros(2, head.block_size, 1)
    bias = head.refine_bias(converged, head.hidden_cache(full_hidden))[:, 1 : steps + 1]
    expected = (base[:, 1:] + bias)[..., : topc or head.vocab_size]
    torch.testing.assert_close(logits, expected.reshape(steps * 2, -1))
