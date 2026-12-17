# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import torch_npu
from torch import nn

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.models.qwen4_exp import hc_fused
from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

pytest.importorskip("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")


def _assert_accuracy(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert_dcp_close(actual, expected)


def make_hc(use_combine, hc_per_branch_norm=True):
    # Exercise the checkpoint-facing weight preparation without distributed
    # Linear initialization; the operator consumes these ordinary ND tensors.
    module = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    nn.Module.__init__(module)
    module.config = SimpleNamespace(hc_lowrank=320, rms_norm_eps=1e-6, hc_per_branch_norm=hc_per_branch_norm)
    module.hc_count = 4
    module.hidden_size = 2560
    module.use_combine = use_combine
    module._textgr_enabled = hc_per_branch_norm
    module._textgr_gamma = None
    module._textgr_nz_down = module._textgr_nz_up = None
    module.hc_norm = nn.Linear(10240, 1, bias=False, dtype=torch.bfloat16, device="npu")
    module.hc_norm.weight.data = torch.randn(10240, device="npu", dtype=torch.bfloat16) * 0.1
    down = nn.Linear(10240, 336 if use_combine else 320, bias=False, dtype=torch.bfloat16, device="npu")
    if use_combine:
        module.input_mix_weight_down_block_inject = down
    else:
        module.input_mix_weight_down = down
    module.input_mix_weight_up = nn.Linear(320, 10240, bias=False, dtype=torch.bfloat16, device="npu")
    module.prepare_textgr_weights()
    return module


def reference_mix(module, x):
    groups = x.float().reshape(-1, 4, 2560)
    norm = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + module.config.rms_norm_eps)
    norm = (norm.flatten(1) * (1 + module.hc_norm.weight.float())).to(x.dtype)
    down = module.input_mix_weight_down_block_inject if module.use_combine else module.input_mix_weight_down
    w_down = down.weight[: module.config.hc_lowrank] if module.use_combine else down.weight
    lowrank = F.linear(norm, w_down)
    lowrank = F.silu(lowrank.float() / 4).to(x.dtype)
    gates = F.linear(lowrank, module.input_mix_weight_up.weight)
    mixed = (norm.float() * gates.float().sigmoid()).reshape(-1, 4, 2560).mean(1).to(x.dtype)
    injection = None
    if module.use_combine:
        w_gate = down.weight[module.config.hc_lowrank : module.config.hc_lowrank + module.hc_count]
        injection = (2 * torch.sigmoid(F.linear(norm, w_gate).float() / 4)).to(x.dtype)
    return mixed, injection


@pytest.mark.parametrize("tokens", [1, 4, 512, 4096])
@pytest.mark.parametrize("use_combine", [False, True])
@torch.inference_mode()
def test_mix_and_pending_combine(tokens, use_combine):
    torch.manual_seed(21794)
    module = make_hc(use_combine)
    x = torch.randn(tokens, 10240, device="npu", dtype=torch.bfloat16)
    expected, expected_injection = reference_mix(module, x)
    residual, mixed, injection = module.mix(x)
    assert residual is x
    _assert_accuracy(mixed, expected)
    if use_combine:
        _assert_accuracy(injection, expected_injection)
    else:
        assert injection is None

    block = torch.randn(tokens, 2560, device="npu", dtype=torch.bfloat16)
    final_injection = torch.rand(tokens, 4, device="npu", dtype=torch.bfloat16) * 2
    combined = x.float().reshape(-1, 4, 2560) + block.float()[:, None] * final_injection.float()[:, :, None]
    combined = combined.flatten(1).to(x.dtype)
    actual_residual, actual_mixed, _ = module.combine_and_mix(x, block, final_injection)
    torch.testing.assert_close(actual_residual, combined, atol=0, rtol=0)
    _assert_accuracy(actual_mixed, reference_mix(module, combined)[0])


@pytest.fixture
def nz_enabled():
    if not hc_fused._textgr_decomposed_nz_supported():
        pytest.skip("TextGR NZ is unavailable on this device")
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        torch.npu.config.allow_internal_format = True
        yield
    finally:
        torch.npu.config.allow_internal_format = previous


@pytest.mark.parametrize("rows,norm", [(79, "_hc_combine_final_norm"), (80, "_hc_combine_final_norm_segmented")])
@torch.inference_mode()
def test_nz_combine_and_mix_graph(rows, norm, nz_enabled):
    torch.manual_seed(21794)
    module = make_hc(True)
    assert module.prepare_textgr_nz_weights()
    x = torch.randn(rows, 10240, device="npu", dtype=torch.bfloat16)
    block = torch.randn(rows, 2560, device="npu", dtype=x.dtype)
    injection = torch.rand(rows, 4, device="npu", dtype=x.dtype) * 2
    # Warm the real NZ kernels before capture. Let capture select the path itself.
    with patch.object(hc_fused, "_hc_decomposed_scope_active", return_value=True):
        module.combine_and_mix(x, block, injection)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with patch.object(hc_fused, norm, wraps=getattr(hc_fused, norm)) as selected:
        with torch.npu.graph(graph):
            residual, mixed, gate = module.combine_and_mix(x, block, injection)
        selected.assert_called_once()
    block.normal_()
    graph.replay()
    torch.npu.synchronize()
    combined = x.float().reshape(rows, 4, 2560) + block.float()[:, None] * injection.float()[:, :, None]
    combined = combined.flatten(1).to(x.dtype)
    expected_mix, expected_gate = reference_mix(module, combined)
    torch.testing.assert_close(residual, combined, atol=0, rtol=0)
    _assert_accuracy(mixed, expected_mix)
    _assert_accuracy(gate, expected_gate)


@pytest.mark.parametrize("tokens", [0, 1, 7])
@pytest.mark.parametrize("with_injection", [False, True])
@torch.inference_mode()
def test_combine_uses_final_weights(tokens, with_injection):
    x = torch.randn(tokens, 10240, device="npu", dtype=torch.bfloat16)
    block = torch.randn(tokens, 2560, device="npu", dtype=torch.bfloat16)
    # Zero weights distinguish final weights from logits (sigmoid(0) != 0).
    injection = torch.zeros(tokens, 4, device="npu", dtype=x.dtype) if with_injection else None
    expected = x if with_injection else (x.float().reshape(-1, 4, 2560) + block.float()[:, None]).flatten(1).to(x.dtype)
    torch.testing.assert_close(combine_final(x, block, injection, 4), expected, atol=0, rtol=0)


def test_shared_hc_norm_uses_upstream_implementation():
    module = make_hc(True, hc_per_branch_norm=False)
    module.prepare_textgr_weights()
    assert module._textgr_enabled is False
    assert module._textgr_gamma is None


@torch.inference_mode()
def test_reject_incompatible_inputs():
    module = make_hc(True)
    x = torch.zeros(1, 10240, device="npu", dtype=torch.bfloat16)
    block = torch.zeros(1, 2560, device="npu", dtype=x.dtype)
    with pytest.raises(ValueError, match="model input"):
        module.mix(x.unsqueeze(0))
    with pytest.raises(ValueError, match="block output"):
        combine_final(x, block[:, :-1], None, 4)
    with pytest.raises(ValueError, match="final injection"):
        combine_final(x, block, torch.zeros(1, 3, device="npu"), 4)
    with pytest.raises(ValueError, match="divisible"):
        combine_final(torch.zeros(1, 10242, device="npu"), block, None, 4)
    with pytest.raises(ValueError, match="inner strides"):
        combine_final(x, block, torch.zeros(1, 8, device="npu")[:, ::2], 4)
    with pytest.raises(ValueError, match="inner strides"):
        combine_final(torch.zeros(1, 20480, device="npu")[:, ::2], block, None, 4)
    cpu_residual = torch.zeros(1, 10240)
    cpu_block = torch.ones(1, 2560)
    expected = cpu_residual.reshape(1, 4, 2560) + cpu_block[:, None]
    torch.testing.assert_close(combine_final(cpu_residual, cpu_block, None, 4), expected.flatten(1))


@pytest.mark.parametrize(
    "rows,nz_inputs",
    [(n, False) for n in (1024, 2047, 2048, 2052, 2053, 3076, 4096, 4100)] + [(2048, True), (2052, True)],
)
@torch.inference_mode()
def test_a3_combine_mix_exact(rows, nz_inputs, request):
    if not Path(hc_fused.__file__).with_name("libhc_torch.so").exists():
        pytest.skip("Optional A3 combine/mix extension is not built")
    torch.manual_seed(26186)
    module = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    nn.Module.__init__(module)
    module.config = SimpleNamespace(hc_lowrank=256, rms_norm_eps=1e-6, hc_per_branch_norm=True)
    module.use_combine = module._textgr_enabled = True
    module.hc_count, module.hidden_size = 4, 2048
    opts = {"device": "npu", "dtype": torch.bfloat16}
    module._textgr_nz_down = module._textgr_nz_up = None
    module._textgr_gamma = torch.randn(8192, device="npu") * 0.1
    module.input_mix_weight_down_block_inject = nn.Linear(8192, 272, bias=False, **opts)
    module.input_mix_weight_up = nn.Linear(256, 8192, bias=False, **opts)
    x = torch.randn(rows, 8192, **opts)
    block = torch.randn(rows, 2048, **opts)
    scale = torch.rand(rows, 4, **opts) * 2
    scale[:, 0] = 0
    scale[::3, 1] = 1
    expected = module.combine_and_mix(x, block, scale)
    config = SimpleNamespace(qwen4_exp=SimpleNamespace(fused_hc_combine_mix=True))
    with patch("vllm_ascend.ascend_config.get_ascend_config", return_value=config):
        module._hc_mix_cores = hc_fused._prepare_combine_mix(module)
    if not module._hc_mix_cores:
        pytest.skip("Requires A3")
    if nz_inputs:
        request.getfixturevalue("nz_enabled")
        # Contiguous logical strides can hide blocked storage, even for a partial tile.
        x, block, scale = (torch_npu.npu_format_cast(t, ACL_FORMAT_FRACTAL_NZ) for t in (x, block, scale))
        for t in (x, block, scale):
            assert torch_npu.get_npu_format(t) == ACL_FORMAT_FRACTAL_NZ
            assert t.is_contiguous() and t.storage_offset() == 0
    with patch.object(module, "combine", wraps=module.combine) as reference:
        actual = module.combine_and_mix(x, block, scale)
    assert reference.call_count == int(rows not in (2048, 2052, 3076, 4096))
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.view(torch.int32), reference.view(torch.int32), atol=0, rtol=0)


def test_combine_mix_input_guard():
    from vllm_ascend.models.qwen4_exp.hc_fused import _can_fuse_inputs

    opts = {"device": "npu", "dtype": torch.bfloat16}
    x = torch.empty(2048, 8192, **opts)
    block = torch.empty(2048, 2048, **opts)
    scale = torch.empty(2048, 4, **opts)
    assert _can_fuse_inputs(x, block, scale)
    assert not _can_fuse_inputs(x, block.t(), scale)
    assert not _can_fuse_inputs(x, block, scale.float())
    assert not _can_fuse_inputs(x, block, torch.empty(2049, 4, **opts)[1:])
    assert not _can_fuse_inputs(x, block, scale[:, :3])


def test_combine_mix_disabled_by_default():
    from vllm_ascend.ascend_config import Qwen4ExpOptimizationConfig
    from vllm_ascend.models.qwen4_exp.hc_fused import _prepare_combine_mix

    cfg = SimpleNamespace(qwen4_exp=Qwen4ExpOptimizationConfig())
    assert cfg.qwen4_exp.fused_hc_combine_mix is False
    module = SimpleNamespace(
        _textgr_enabled=True,
        use_combine=True,
        _textgr_gamma=torch.zeros(8192, device="npu", dtype=torch.float32),
        hc_count=4,
        config=SimpleNamespace(hc_lowrank=256),
    )
    with patch("vllm_ascend.ascend_config.get_ascend_config", return_value=cfg):
        assert _prepare_combine_mix(module) == 0
