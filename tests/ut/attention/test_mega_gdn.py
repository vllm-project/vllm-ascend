# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import mega_gdn as gdn


def test_wheel_requires_decode_package(tmp_path, monkeypatch):
    packages = tmp_path / "op_packages"
    path = packages / "decode"
    path.mkdir(parents=True)
    loader = Mock()
    kernel = Mock()
    monkeypatch.setitem(sys.modules, "flashinfer._resources", NS(data_root=lambda: tmp_path))
    monkeypatch.setitem(sys.modules, "flashinfer.jit.op_package", NS(load_op_packages=loader))
    monkeypatch.setitem(sys.modules, "flashinfer.qwen", NS(mega_gdn_decode=kernel))
    # Exercise the uncached loader without populating the process-wide cache.
    load = gdn.load_mega_gdn.__wrapped__
    with pytest.raises(RuntimeError, match="mega_gdn_decode"):
        load()
    loader.assert_not_called()
    recipe = {"kernel_id": "ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910C"}
    (path / "op-package.json").write_text(json.dumps({"recipe": recipe}))
    assert load() is kernel
    loader.assert_called_once_with([path], target_soc="Ascend910C")


@pytest.fixture
def batch(monkeypatch):
    commit = NS(
        state_indices=torch.tensor([[5], [2], [-1]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 5, 5], dtype=torch.int32),
    )
    meta = NS(num_prefills=0, num_decodes=0, num_spec_decodes=2, num_spec_decode_tokens=5, recoverssm_commit=commit)
    layer = NS(_mega_gdn_weights=(None,) * 10, kv_cache=(1, 2, 3), layer_norm_epsilon=1e-6)
    ctx = NS(no_compile_layers={"gdn": layer}, attn_metadata={"gdn": meta})
    kernel = Mock(side_effect=lambda x, *args, **kwargs: x + 1)
    monkeypatch.setattr(gdn, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(gdn, "load_mega_gdn", lambda: kernel)
    monkeypatch.setattr(gdn, "_nd", lambda x: x)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(gdn, "wait_for_kv_layer_from_connector", Mock())
    monkeypatch.setattr(gdn, "maybe_save_kv_layer_to_connector", Mock())
    return meta, kernel


def test_decode_reuses_recover_buffers(batch, monkeypatch):
    meta, kernel = batch
    commit = meta.recoverssm_commit
    x = torch.randn(5, 4)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.ops.vllm, "mega_gdn_decode", gdn._run_decode)
    layer = NS(prefix="gdn", vllm_config=NS(compilation_config=NS(cudagraph_mode=gdn.CUDAGraphMode.FULL_DECODE_ONLY)))
    torch.testing.assert_close(gdn.mega_gdn_forward(layer, x), x + 1)
    args = kernel.call_args.args
    assert args[0].data_ptr() == x.data_ptr()
    assert args[-5:-2] == (1, 2, 3)
    offsets, slots = args[-2:]
    assert slots.data_ptr() == commit.state_indices.data_ptr()
    assert offsets.data_ptr() == commit.query_start_loc.data_ptr()
    assert slots.tolist() == [5, 2]
    assert offsets.tolist() == [0, 3, 5]
    gdn.wait_for_kv_layer_from_connector.assert_called_once_with("gdn")
    gdn.maybe_save_kv_layer_to_connector.assert_called_once_with("gdn", [])


@pytest.mark.parametrize(
    "field,value", [("num_prefills", 1), ("num_decodes", 1), ("num_spec_decodes", 0), ("num_spec_decode_tokens", 4)]
)
def test_native_fallback(batch, monkeypatch, field, value):
    meta, kernel = batch
    setattr(meta, field, value)
    native = Mock()
    monkeypatch.setattr(gdn.AscendGatedDeltaNetAttention, "forward", native)
    assert gdn._run_decode(torch.randn(5, 4), "gdn") is native.return_value
    kernel.assert_not_called()
    gdn.wait_for_kv_layer_from_connector.assert_not_called()


def test_missing_checkpoint(batch):
    meta, kernel = batch
    meta.recoverssm_commit = None
    with pytest.raises(RuntimeError, match="checkpoint"):
        gdn._run_decode(torch.randn(5, 4), "gdn")
    kernel.assert_not_called()


def test_piecewise_writes_only_active_output(batch, monkeypatch):
    monkeypatch.setattr(torch.ops.vllm, "mega_gdn_decode_with_output", gdn._write_decode)
    layer = NS(prefix="gdn", vllm_config=NS(compilation_config=NS(cudagraph_mode=gdn.CUDAGraphMode.PIECEWISE)))
    x = torch.randn(5, 4)
    output = torch.zeros(4, 6).T
    result = gdn.mega_gdn_forward(layer, x, output)
    assert result.data_ptr() == output.data_ptr()
    torch.testing.assert_close(output[:5], x + 1)
    assert not output[5].any()


def test_weight_reload_preserves_storage(monkeypatch):
    monkeypatch.setattr(gdn, "_nd", lambda x: x)
    monkeypatch.setattr(gdn, "_get_packed_conv_weights", lambda layer: layer.conv)
    layer = NS(
        hidden_size=32,
        key_dim=16,
        value_dim=16,
        num_v_heads=16,
        in_proj_qkvz=NS(weight=torch.zeros(32, 64, dtype=torch.int8), weight_scale=torch.ones(64)),
        in_proj_ba=NS(weight=torch.zeros(32, 32, dtype=torch.int8), weight_scale=torch.ones(32)),
        out_proj=NS(weight=torch.randn(16, 32, dtype=torch.bfloat16)),
        conv=torch.randn(4, 48),
        A_log=torch.rand(16),
        dt_bias=torch.rand(16),
        norm=NS(weight=torch.rand(16)),
    )
    gdn.pack_mega_gdn_weights(layer)
    packed, _, out, *_ = layer._mega_gdn_weights
    addr = packed.data_ptr()
    layer.in_proj_qkvz.weight[17, 35] = 7
    gdn.pack_mega_gdn_weights(layer)
    assert layer._mega_gdn_weights[0].data_ptr() == addr
    assert packed[1, 1, 1, 3] == 7
    torch.testing.assert_close(out, layer.out_proj.weight.T)
