# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm.config import ParallelConfig, SpeculativeConfig
from vllm.model_executor.models.qwen3_xpress import Qwen3XPressForCausalLM, XPressRefinerHead
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.xpress.speculator import XPressSpeculator

from vllm_ascend.ascend_config import is_draft_config_context
from vllm_ascend.models.qwen3_xpress import AscendQwen3XPressForCausalLM
from vllm_ascend.worker.v2.spec_decode import init_speculator
from vllm_ascend.worker.v2.spec_decode.xpress.speculator import AscendXPressSpeculator


@pytest.fixture
def xpress_config():
    spec = object.__new__(SpeculativeConfig)
    cls = AscendQwen3XPressForCausalLM.speculator_config_class
    spec.enable_adaptive_verification = False
    spec.method = "dflash"
    spec.custom_method = None
    spec.enforce_eager = False
    spec.num_speculative_tokens = 3
    spec.draft_sample_method = "greedy"
    spec.draft_model_config = SimpleNamespace(
        speculator_config_class=f"{cls.__module__}.{cls.__name__}",
    )
    return SimpleNamespace(speculative_config=spec, parallel_config=SimpleNamespace(prefill_context_parallel_size=1))


def test_xpress_pcp_policy(xpress_config):
    spec = xpress_config.speculative_config
    parallel = ParallelConfig(prefill_context_parallel_size=2)
    dflash = DFlashSpeculatorConfig(spec)
    assert spec.speculator_config.pcp_unsupported_reason(parallel) == dflash.pcp_unsupported_reason(parallel)


def test_xpress_requires_greedy_drafts(xpress_config):
    xpress_config.speculative_config.draft_sample_method = "probabilistic"
    with pytest.raises(NotImplementedError, match="greedy"):
        init_speculator(xpress_config, torch.device("cpu"))


def test_loaded_xpress_draft_aligns_rotated_aux_inputs(monkeypatch, xpress_config):
    draft = AscendQwen3XPressForCausalLM.__new__(AscendQwen3XPressForCausalLM)
    nn.Module.__init__(draft)
    draft.model = SimpleNamespace(fc=object())
    align = Mock()
    monkeypatch.setattr("vllm_ascend.models.qwen3_xpress.get_rotation_path", lambda config: "/rotation")
    monkeypatch.setattr("vllm_ascend.models.qwen3_xpress.align_draft_weights", align)

    def load(self, target_model, target_attn_layer_names):
        assert is_draft_config_context()
        return draft

    monkeypatch.setattr(XPressSpeculator, "load_draft_model", load)
    spec = AscendXPressSpeculator.__new__(AscendXPressSpeculator)
    spec.vllm_config = xpress_config
    assert spec.load_draft_model(nn.Module(), set()) is draft
    align.assert_called_once_with(draft, draft.model.fc, xpress_config)


@pytest.fixture
def xpress_head(monkeypatch):
    head = XPressRefinerHead(3, 1, 16, rank=1, mlp_hidden=1, max_num_reqs=2, topc=0)

    def init_model(model, *, vllm_config, prefix):
        nn.Module.__init__(model)
        model.model = nn.Module()
        model.model.xpress_head = head

    monkeypatch.setattr(Qwen3XPressForCausalLM, "__init__", init_model)
    return head


def test_xpress_capacity_includes_anchor(xpress_config, xpress_head):
    xpress_config.speculative_config.num_speculative_tokens = xpress_head.block_size
    with pytest.raises(ValueError, match="head.block_size"):
        AscendQwen3XPressForCausalLM(vllm_config=xpress_config)


def test_xpress_short_block_scratch(xpress_config, xpress_head):
    AscendQwen3XPressForCausalLM(vllm_config=xpress_config)
    device = torch.device("cpu")
    buffers = xpress_head._scratch_buffers(torch.bfloat16, device)
    assert xpress_head._scratch_buffers(torch.bfloat16, device) is buffers
    assert buffers["lat"].shape == (2, 3, 1)
    assert buffers["base"].shape == buffers["bias"].shape == (6, 3)
    assert buffers["ov"].shape == buffers["oi"].shape == (6, 1)


@pytest.mark.parametrize(("topc", "steps", "tiles"), [(512, 7, []), (0, 3, [2, 8]), (0, 7, [2, 8]), (0, 15, [2])])
def test_xpress_warmup(monkeypatch, xpress_config, xpress_head, topc, steps, tiles):
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    from vllm_ascend.ops.triton.spec_decode import fused_add_argmax_to_blk as argmax
    from vllm_ascend.ops.triton.spec_decode.xpress_latent_pass import XPressJitKernel

    monkeypatch.setattr(argmax, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(argmax, "get_vectorcore_num", lambda: 48)
    compiled = []
    monkeypatch.setattr(XPressJitKernel, "compile", lambda self, key: compiled.append((self, key)))
    xpress_config.speculative_config.num_speculative_tokens = steps
    xpress_head.topc, xpress_head.vocab_size, xpress_head.max_num_reqs = topc, 151936, 32
    registry = JitWarmupRegistry(None)
    with registry.activate():
        AscendQwen3XPressForCausalLM(vllm_config=xpress_config)
    registry.warmup()
    assert len(compiled) == 3 + int(not topc) + len(tiles)
    assert sorted(key[-1] for kernel, key in compiled if kernel is argmax._MERGE) == tiles
