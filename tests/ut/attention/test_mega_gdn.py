# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, kInt8StaticTensorSym

from vllm_ascend.attention import mega_gdn as gdn
from vllm_ascend.models import qwen_gdn_recoverssm as recoverssm
from vllm_ascend.ops import mega_gdn_decode_aot as aot


@pytest.fixture
def config(monkeypatch):
    aot._get_decode_op.cache_clear()
    monkeypatch.setattr(recoverssm, "_uses_gdn_recoverssm", lambda c: c.recover)
    hf = NS(
        hidden_size=2048,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    yield NS(
        lora_config=None,
        kv_transfer_config=None,
        recover=True,
        parallel_config=NS(tensor_parallel_size=1),
        cache_config=NS(mamba_ssm_cache_dtype="float32"),
        model_config=NS(hf_text_config=hf),
    )
    aot._get_decode_op.cache_clear()


def test_missing_flashinfer(config, monkeypatch):
    warning = Mock()
    monkeypatch.setattr(aot.logger, "warning", warning)
    monkeypatch.setitem(sys.modules, "flashinfer._resources", None)
    assert aot.get_mega_gdn_decode(config) is None
    assert aot.get_mega_gdn_decode(config) is None
    warning.assert_called_once()
    assert "Falling back" in warning.call_args.args[0]


@pytest.mark.parametrize("invalid", ["{", "{}", "null", None])
@pytest.mark.parametrize("has_valid", [False, True])
def test_invalid_manifest_does_not_block_discovery(config, monkeypatch, invalid, has_valid):
    warning = Mock()
    monkeypatch.setattr(aot.logger, "warning", warning)
    bad, valid, kernel = Mock(), Mock(), Mock()
    bad.read_text.side_effect = PermissionError() if invalid is None else None
    bad.read_text.return_value = invalid
    valid.read_text.return_value = json.dumps({"recipe": {"kernel_id": aot._MEGA_GDN_KERNEL_ID}})
    root = MagicMock()
    (root / "op_packages").glob.return_value = [bad, valid] if has_valid else [bad]
    monkeypatch.setitem(sys.modules, "flashinfer._resources", NS(data_root=lambda: root))
    monkeypatch.setitem(sys.modules, "flashinfer.qwen", NS(mega_gdn_decode=kernel))
    assert aot.get_mega_gdn_decode(config) is (kernel if has_valid else None)
    assert "Skipping invalid" in warning.call_args_list[0].args[0]
    if not has_valid:
        assert "Falling back" in warning.call_args.args[0]


def test_kv_producer_skips_decode_even_after_consumer(config, monkeypatch):
    resolve = Mock()
    monkeypatch.setattr(aot, "_get_decode_op", resolve)
    config.kv_transfer_config = NS(is_kv_producer=False, is_kv_consumer=True)
    assert aot.get_mega_gdn_decode(config) is resolve.return_value
    config.kv_transfer_config = NS(is_kv_producer=True, is_kv_consumer=False)
    assert aot.get_mega_gdn_decode(config) is None
    resolve.assert_called_once_with()


@pytest.mark.parametrize("reason", ["lora", "tp", "cache", "geometry", "recover"])
def test_ineligible_model_does_not_reuse_loaded_kernel(config, monkeypatch, reason):
    resolve = Mock()
    monkeypatch.setattr(aot, "_get_decode_op", resolve)
    if reason == "lora":
        config.lora_config = object()
    elif reason == "tp":
        config.parallel_config.tensor_parallel_size = 2
    elif reason == "cache":
        config.cache_config.mamba_ssm_cache_dtype = "bfloat16"
    elif reason == "geometry":
        config.model_config.hf_text_config.hidden_size = 4096
    else:
        config.recover = False
    assert aot.get_mega_gdn_decode(config) is None
    resolve.assert_not_called()


@pytest.mark.parametrize("soc", ["Ascend910C", "Ascend950", None])
def test_layer_resolves_decode_without_loading_packages(config, tmp_path, monkeypatch, soc):
    packages = tmp_path / "op_packages"
    path = packages / "decode"
    path.mkdir(parents=True)
    loader = Mock()
    kernel = Mock()
    monkeypatch.setitem(sys.modules, "flashinfer._resources", NS(data_root=lambda: tmp_path))
    monkeypatch.setitem(sys.modules, "flashinfer.jit.op_package", NS(load_op_packages=loader))
    monkeypatch.setitem(sys.modules, "flashinfer.qwen", NS(mega_gdn_decode=kernel))
    if soc:
        recipe = {"kernel_id": f"ascendc/qwen/mega_gdn_decode/catlass/op_package/{soc}"}
        (path / "op-package.json").write_text(json.dumps({"recipe": recipe}))
    expected = kernel if soc == "Ascend910C" else None
    assert aot.get_mega_gdn_decode(config) is expected
    assert aot.get_mega_gdn_decode(config) is expected
    loader.assert_not_called()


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
    layer._mega_gdn_decode = kernel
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
    monkeypatch.setattr(torch.ops.vllm, "mega_gdn_decode", gdn._dispatch_gdn_forward)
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


@pytest.mark.parametrize("missing, message", [("metadata", "attention metadata"), ("weights", "Profile MegaGDN")])
def test_capture_requires_metadata_and_packed_weights(batch, monkeypatch, missing, message):
    _, kernel = batch
    ctx = gdn.get_forward_context()
    if missing == "metadata":
        ctx.attn_metadata = None
    else:
        del ctx.no_compile_layers["gdn"]._mega_gdn_weights
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    pack = Mock()
    monkeypatch.setattr(gdn, "pack_mega_gdn_weights", pack)
    with pytest.raises(RuntimeError, match=message):
        gdn._dispatch_gdn_forward(torch.randn(5, 4), "gdn")
    pack.assert_not_called()
    kernel.assert_not_called()


@pytest.mark.parametrize("profiling", [True, False])
def test_pack_once_before_capture(batch, monkeypatch, profiling):
    meta, kernel = batch
    ctx = gdn.get_forward_context()
    layer = ctx.no_compile_layers["gdn"]
    weights = layer._mega_gdn_weights
    del layer._mega_gdn_weights
    pack = Mock(side_effect=lambda layer: setattr(layer, "_mega_gdn_weights", weights))
    monkeypatch.setattr(gdn, "pack_mega_gdn_weights", pack)
    native = Mock()
    monkeypatch.setattr(gdn.AscendGatedDeltaNetAttention, "forward", native)
    x = torch.randn(5, 4)
    if profiling:
        ctx.attn_metadata = None
        assert gdn._dispatch_gdn_forward(x, "gdn") is native.return_value
        kernel.assert_not_called()
        ctx.attn_metadata = {"gdn": meta}
    else:
        torch.testing.assert_close(gdn._dispatch_gdn_forward(x, "gdn"), x + 1)
        native.assert_not_called()
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    torch.testing.assert_close(gdn._dispatch_gdn_forward(x, "gdn"), x + 1)
    pack.assert_called_once_with(layer)


@pytest.mark.parametrize(
    "field,value", [("num_prefills", 1), ("num_decodes", 1), ("num_spec_decodes", 0), ("num_spec_decode_tokens", 4)]
)
def test_native_fallback(batch, monkeypatch, field, value):
    meta, kernel = batch
    setattr(meta, field, value)
    native = Mock()
    monkeypatch.setattr(gdn.AscendGatedDeltaNetAttention, "forward", native)
    assert gdn._dispatch_gdn_forward(torch.randn(5, 4), "gdn") is native.return_value
    kernel.assert_not_called()
    gdn.wait_for_kv_layer_from_connector.assert_not_called()


def test_missing_checkpoint(batch):
    meta, kernel = batch
    meta.recoverssm_commit = None
    with pytest.raises(RuntimeError, match="checkpoint"):
        gdn._dispatch_gdn_forward(torch.randn(5, 4), "gdn")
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


def _int8_projection(weight, scale, key=kInt8DynamicTokenSym):
    scheme = NS(input_quant_key=lambda: key)
    return NS(weight=weight, weight_scale=scale, quant_method=NS(quant_method=scheme))


@pytest.fixture
def eligible_layer():
    with torch.device("meta"):
        layer = NS(
            tp_size=1,
            hidden_size=2048,
            num_k_heads=16,
            num_v_heads=32,
            head_k_dim=128,
            head_v_dim=128,
            key_dim=2048,
            value_dim=4096,
            conv_kernel_size=4,
            gqa_interleaved_layout=False,
        )
        for attr, rows, cols in (("in_proj_qkvz", 12288, 2048), ("in_proj_ba", 64, 2048), ("out_proj", 2048, 4096)):
            proj = NS(weight=torch.empty(rows, cols, dtype=torch.bfloat16), quant_method=UnquantizedLinearMethod())
            setattr(layer, attr, proj)
    assert gdn.supports_mega_gdn(layer)
    return layer


@pytest.mark.parametrize(
    "field, value",
    [
        ("tp_size", 2),
        ("hidden_size", 4096),
        ("num_k_heads", 8),
        ("num_v_heads", 16),
        ("head_k_dim", 64),
        ("head_v_dim", 64),
        ("conv_kernel_size", 2),
        ("gqa_interleaved_layout", True),
        ("in_proj_qkv", object()),
        ("out_proj.pcp_group", object()),
    ],
)
def test_incompatible_layer_skips_decode(eligible_layer, field, value):
    if field == "out_proj.pcp_group":
        eligible_layer.out_proj.pcp_group = value
    else:
        setattr(eligible_layer, field, value)
    assert not gdn.supports_mega_gdn(eligible_layer)


def test_missing_qkvz_skips_decode(eligible_layer):
    del eligible_layer.in_proj_qkvz
    assert not gdn.supports_mega_gdn(eligible_layer)


@pytest.mark.parametrize("name", ["in_proj_qkvz", "in_proj_ba", "out_proj"])
def test_projection_selection_before_weight_loading(eligible_layer, name):
    layer = eligible_layer
    with torch.device("meta"):
        # Both schemes start in [out, in] layout with unflattened scales.
        weight = torch.empty_like(getattr(layer, name).weight, dtype=torch.int8)
        scale = torch.empty(weight.size(0), 1)
        setattr(layer, name, _int8_projection(weight, scale))
        assert gdn.supports_mega_gdn(layer)
        for key in (kInt8StaticTensorSym, None):
            setattr(layer, name, _int8_projection(weight, scale, key))
            assert not gdn.supports_mega_gdn(layer)


@pytest.mark.parametrize("invalid", ["static", "bias", "missing_scale", "group_scale"])
def test_reject_incompatible_projection_at_pack(invalid):
    key = kInt8StaticTensorSym if invalid == "static" else kInt8DynamicTokenSym
    proj = _int8_projection(torch.empty(32, 64, dtype=torch.int8), torch.ones(64), key)
    if invalid == "bias":
        proj.bias = torch.ones(64)
    elif invalid == "missing_scale":
        del proj.weight_scale
    elif invalid == "group_scale":
        proj.weight_scale = torch.ones(64, 2)
    with pytest.raises(ValueError, match="MegaGDN requires"):
        gdn._pack_linear(proj, 32, 64)


def test_weight_reload_preserves_storage(monkeypatch):
    monkeypatch.setattr(gdn, "_nd", lambda x: x)
    monkeypatch.setattr(gdn, "_get_packed_conv_weights", lambda layer: layer.conv)
    layer = NS(
        hidden_size=32,
        key_dim=16,
        value_dim=16,
        num_v_heads=16,
        in_proj_qkvz=_int8_projection(torch.zeros(32, 64, dtype=torch.int8), torch.ones(64)),
        in_proj_ba=_int8_projection(torch.zeros(32, 32, dtype=torch.int8), torch.ones(32)),
        out_proj=NS(weight=torch.randn(16, 32, dtype=torch.bfloat16), quant_method=UnquantizedLinearMethod()),
        conv=torch.randn(4, 48),
        A_log=torch.rand(16),
        dt_bias=torch.rand(16),
        norm=NS(weight=torch.rand(16)),
    )
    # Profiling creates inference tensors, but the reload caller can run outside inference mode.
    with torch.inference_mode():
        gdn.pack_mega_gdn_weights(layer)
    packed, _, out, *_ = layer._mega_gdn_weights
    addr = packed.data_ptr()
    layer.in_proj_qkvz.weight[17, 35] = 7
    gdn.pack_mega_gdn_weights(layer)
    assert layer._mega_gdn_weights[0].data_ptr() == addr
    assert packed[1, 1, 1, 3] == 7
    torch.testing.assert_close(out, layer.out_proj.weight.T)
