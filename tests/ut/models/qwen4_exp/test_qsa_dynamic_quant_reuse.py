# SPDX-License-Identifier: Apache-2.0

import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


@dataclass(frozen=True)
class PreparedLinearInput:
    quantized: torch.Tensor
    scale: torch.Tensor
    output_dtype: torch.dtype


class AscendW8A8DynamicLinearMethod:
    act_quant_type = torch.int8

    def __init__(self):
        self.quant_calls = 0

    def prepare_input_for_overlap(self, layer, x):
        self.quant_calls += 1
        scale = x.float().abs().amax(dim=-1).clamp_min(1e-8) / 127
        return PreparedLinearInput((x.float() / scale[:, None]).round().to(torch.int8), scale, x.dtype)


class AscendW8A8MXFP8DynamicLinearMethod:
    group_size = 32
    dynamic_mx_quant_scale_alg = 0


class UnquantizedLinearMethod:
    pass


class AscendLinearMethod:
    quant_method: Any

    def __init__(self):
        self.quant_method = AscendW8A8DynamicLinearMethod()


class AscendQKVParallelLinear:
    quant_method: Any
    mxfp8_tp_padding: tuple[int, int]
    weight_scale: torch.Tensor

    def __init__(self, width=8):
        self.quant_method = AscendLinearMethod()
        self.params_dtype = torch.bfloat16
        self.gather_output = False
        self.custom_op = None
        self.return_bias = True
        self.bias = None
        self.weight = (torch.arange(width * 8).reshape(8, width) % 17 - 8).to(torch.int8)

    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            x = self.quant_method.quant_method.prepare_input_for_overlap(self, x)
        accum = x.quantized.int() @ self.weight.int()
        return (accum.float() * x.scale[:, None]).to(x.output_dtype), None


class AscendReplicatedLinear(AscendQKVParallelLinear):
    pass


class CustomReplicatedOp:
    pass


@pytest.fixture
def projection():
    # The QSA module imports NPU extensions at initialization. Load only
    # the projection helpers under test with CPU stand-ins for its wrappers.
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/qsa_projection_quant.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    tree.body = [
        stmt
        for stmt in tree.body
        if isinstance(stmt, ast.FunctionDef)
        or (isinstance(stmt, ast.ClassDef) and stmt.name == "QsaPreparedLinearInput")
    ]
    ns = dict(globals())
    exec(compile(tree, str(source), "exec"), ns)
    return SimpleNamespace(**ns)


@pytest.mark.parametrize(("total", "active"), [(1, 1), (9, 7), (64, 17), (32, 32)])
def test_sharing_matches_both_projections_and_saves_one_quantization(projection, total, active):
    torch.manual_seed(113)
    hidden = torch.randn(total, 8, dtype=torch.bfloat16)
    main = AscendQKVParallelLinear()
    side = AscendReplicatedLinear()
    side.custom_op = CustomReplicatedOp()
    assert projection.can_reuse_qsa_dynamic_quant(main, side)

    want_main, _ = main(hidden)
    want_side, _ = side(hidden[:active])
    prepared = projection.prepare_qsa_dynamic_quant(main, hidden)
    shared_main, _ = main(prepared)
    shared_side, _ = side(projection.qsa_dynamic_quant_prefix(prepared, active))

    assert main.quant_method.quant_method.quant_calls == 2
    assert side.quant_method.quant_method.quant_calls == 1
    torch.testing.assert_close(want_main, shared_main, rtol=0, atol=0)
    torch.testing.assert_close(want_side, shared_side, rtol=0, atol=0)


@pytest.mark.parametrize("where", ["custom_main", "custom_side", "wrapper"])
def test_incompatible_projection_preserves_separate_quantization(projection, where):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    if where == "custom_main":
        main.custom_op = object()
    elif where == "custom_side":
        side.custom_op = object()
    else:
        side.quant_method = object()
    assert not projection.can_reuse_qsa_dynamic_quant(main, side)


def test_empty_and_unsupported_inputs_use_original_projection(projection):
    assert projection.can_share_qsa_quant_input(torch.empty((17, 8), dtype=torch.bfloat16))
    assert not projection.can_share_qsa_quant_input(torch.empty((0, 8), dtype=torch.bfloat16))
    assert not projection.can_share_qsa_quant_input(torch.empty((4, 8), dtype=torch.float32))
    assert not projection.can_share_qsa_quant_input(torch.empty((4, 8), dtype=torch.bfloat16).T)
    assert not projection.can_share_qsa_quant_input(torch.empty((4, 1, 8), dtype=torch.bfloat16))


@pytest.mark.parametrize("incompatible", [None, "group", "scale_alg", "padding_main", "padding_side", "mixed"])
def test_mxfp8_reuse_requires_matching_quantization_and_unpadded_inputs(projection, incompatible):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    main.quant_method.quant_method = AscendW8A8MXFP8DynamicLinearMethod()
    side.quant_method.quant_method = AscendW8A8MXFP8DynamicLinearMethod()
    if incompatible == "group":
        side.quant_method.quant_method.group_size = 64
    elif incompatible == "scale_alg":
        side.quant_method.quant_method.dynamic_mx_quant_scale_alg = 1
    elif incompatible == "padding_main":
        main.mxfp8_tp_padding = (0, 32)
    elif incompatible == "padding_side":
        side.mxfp8_tp_padding = (32, 0)
    elif incompatible == "mixed":
        side.quant_method.quant_method = AscendW8A8DynamicLinearMethod()
    assert projection.can_reuse_qsa_dynamic_quant(main, side) == (incompatible is None)


@pytest.mark.parametrize("tokens", [256, 257, 3584, 4096])
def test_prefill_inputs_have_no_decode_size_ceiling(projection, tokens):
    hidden = torch.randn(tokens, 8, dtype=torch.bfloat16)
    assert projection.can_share_qsa_quant_input(hidden)


def test_widened_projection_keeps_int8_contract_for_mxfp8_reuse(projection):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    assert projection.can_fuse_qsa_qkv_indexer_projection(main, side)
    for layer in (main, side):
        layer.quant_method.quant_method = AscendW8A8MXFP8DynamicLinearMethod()
    assert projection.can_reuse_qsa_dynamic_quant(main, side)
    assert not projection.can_fuse_qsa_qkv_indexer_projection(main, side)
    assert projection.can_fuse_qsa_separate_projection_prepare(main, side)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_mxfp_packed_projection_accepts_raw_weight_and_group_scale_rows(projection, tp):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    # Q/Gate are sharded; K/V are replicated once TP exceeds two KV heads.
    local_main_width = 12288 // tp + 2 * max(512 // tp, 256)
    for layer, width in [(main, local_main_width), (side, 640)]:
        layer.quant_method.quant_method = AscendW8A8MXFP8DynamicLinearMethod()
        layer.weight = torch.empty((width, 2560), dtype=torch.float8_e4m3fn, device="meta")
        layer.weight_scale = torch.empty((width, 80), dtype=torch.uint8, device="meta")
    assert projection.can_fuse_qsa_mxfp8_qkv_indexer_projection(main, side)
    # Extending MXFP eligibility must not widen the established INT8 predicate.
    assert not projection.can_fuse_qsa_qkv_indexer_projection(main, side)


@pytest.mark.parametrize(
    "incompatible",
    ["weight_dtype", "scale_dtype", "scale_shape", "transformed_scale", "output_tail", "input_tail", "group", "alg"],
)
def test_mxfp_packed_projection_keeps_unvalidated_layouts_on_dual_path(projection, incompatible):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    for layer, width in [(main, 13312), (side, 640)]:
        layer.quant_method.quant_method = AscendW8A8MXFP8DynamicLinearMethod()
        layer.weight = torch.empty((width, 2560), dtype=torch.float8_e4m3fn, device="meta")
        layer.weight_scale = torch.empty((width, 80), dtype=torch.uint8, device="meta")
    if incompatible == "weight_dtype":
        side.weight = side.weight.to(torch.int8)
    elif incompatible == "scale_dtype":
        side.weight_scale = side.weight_scale.to(torch.float32)
    elif incompatible == "scale_shape":
        side.weight_scale = torch.empty((640, 40), dtype=torch.uint8, device="meta")
    elif incompatible == "transformed_scale":
        side.weight_scale = torch.empty((40, 640, 2), dtype=torch.uint8, device="meta")
    elif incompatible == "output_tail":
        side.weight = torch.empty((639, 2560), dtype=torch.float8_e4m3fn, device="meta")
        side.weight_scale = torch.empty((639, 80), dtype=torch.uint8, device="meta")
    elif incompatible == "input_tail":
        side.weight = torch.empty((640, 2559), dtype=torch.float8_e4m3fn, device="meta")
    elif incompatible == "group":
        for layer in (main, side):
            layer.quant_method.quant_method.group_size = 64
    else:
        side.quant_method.quant_method.dynamic_mx_quant_scale_alg = 1
    assert not projection.can_fuse_qsa_mxfp8_qkv_indexer_projection(main, side)


@pytest.mark.parametrize("target", ["main", "side"])
@pytest.mark.parametrize("guard", ["bias", "return_bias", "wrapper_subclass", "adapter_subclass", "scheme_subclass"])
def test_exact_projection_contract_rejects_unsupported_variants(projection, target, guard):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    layer = main if target == "main" else side
    if guard == "bias":
        layer.bias = torch.zeros(8)
    elif guard == "return_bias":
        layer.return_bias = False
    elif guard == "wrapper_subclass":
        layer.__class__ = type("DerivedWrapper", (type(layer),), {})
    elif guard == "adapter_subclass":
        layer.quant_method = type("DerivedAdapter", (AscendLinearMethod,), {})()
    else:
        layer.quant_method.quant_method = type("DerivedScheme", (AscendW8A8DynamicLinearMethod,), {})()
    assert not projection.can_reuse_qsa_dynamic_quant(main, side)
    assert not projection.can_fuse_qsa_qkv_indexer_projection(main, side)


def test_replicated_custom_op_requires_exact_supported_type(projection):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    side.custom_op = CustomReplicatedOp()
    assert projection.can_reuse_qsa_dynamic_quant(main, side)
    side.custom_op = type("DerivedReplicatedOp", (CustomReplicatedOp,), {})()
    assert not projection.can_reuse_qsa_dynamic_quant(main, side)


@pytest.mark.parametrize("shape", [(), (8,), (0, 8), (8, 0), (2, 1, 8)])
def test_quant_input_rejects_empty_or_nonmatrix_shape(projection, shape):
    assert not projection.can_share_qsa_quant_input(torch.empty(shape, dtype=torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int8, torch.int64])
def test_quant_input_rejects_unsupported_dtype(projection, dtype):
    assert not projection.can_share_qsa_quant_input(torch.empty((2, 8), dtype=dtype))


@pytest.mark.parametrize("active", [0, 1, 7, 8])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16])
def test_prefix_preserves_storage_values_and_output_dtype(projection, active, output_dtype):
    quantized = torch.arange(64, dtype=torch.int8).reshape(8, 8)
    scale = torch.arange(1, 9, dtype=torch.float32)
    before_quantized, before_scale = quantized.clone(), scale.clone()
    packet = PreparedLinearInput(quantized, scale, output_dtype)
    prefix = projection.qsa_dynamic_quant_prefix(packet, active)
    assert prefix.output_dtype == output_dtype
    assert prefix.quantized.shape == (active, 8)
    assert prefix.scale.shape == (active,)
    assert prefix.quantized.untyped_storage().data_ptr() == quantized.untyped_storage().data_ptr()
    assert prefix.scale.untyped_storage().data_ptr() == scale.untyped_storage().data_ptr()
    torch.testing.assert_close(prefix.quantized, before_quantized[:active], rtol=0, atol=0)
    torch.testing.assert_close(prefix.scale, before_scale[:active], rtol=0, atol=0)
    torch.testing.assert_close(quantized, before_quantized, rtol=0, atol=0)
    torch.testing.assert_close(scale, before_scale, rtol=0, atol=0)


def test_prepare_preserves_input_and_requested_output_dtype(projection):
    main = AscendQKVParallelLinear()
    hidden = torch.tensor([[0.0, -1.0, 2.0, -3.0, 4.0, 0.0, 1.0, 2.0]], dtype=torch.bfloat16)
    before = hidden.clone()
    prepared = projection.prepare_qsa_dynamic_quant(main, hidden)
    assert prepared.output_dtype == hidden.dtype
    assert prepared.quantized.dtype == torch.int8
    assert main.quant_method.quant_method.quant_calls == 1
    torch.testing.assert_close(hidden, before, rtol=0, atol=0)


@pytest.mark.parametrize("empty_axis", [0, 1])
def test_mxfp_packed_projection_rejects_empty_weights(projection, empty_axis):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    for layer in (main, side):
        layer.quant_method.quant_method = AscendW8A8MXFP8DynamicLinearMethod()
        layer.weight = torch.empty((32, 64), dtype=torch.float8_e4m3fn, device="meta")
        layer.weight_scale = torch.empty((32, 2), dtype=torch.uint8, device="meta")
    shape = (0, 64) if empty_axis == 0 else (32, 0)
    side.weight = torch.empty(shape, dtype=torch.float8_e4m3fn, device="meta")
    side.weight_scale = torch.empty((shape[0], shape[1] // 32), dtype=torch.uint8, device="meta")
    assert not projection.can_fuse_qsa_mxfp8_qkv_indexer_projection(main, side)


@pytest.mark.parametrize(
    "incompatible",
    [None, "custom_replicated_ok", "quantized", "fp16", "gather_output", "bias", "custom_main", "subclass"],
)
def test_bf16_packed_projection_contract(projection, incompatible):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    main.quant_method = UnquantizedLinearMethod()
    side.quant_method = UnquantizedLinearMethod()
    if incompatible == "custom_replicated_ok":
        side.custom_op = CustomReplicatedOp()
    elif incompatible == "quantized":
        side.quant_method = AscendLinearMethod()
    elif incompatible == "fp16":
        side.params_dtype = torch.float16
    elif incompatible == "gather_output":
        main.gather_output = True
    elif incompatible == "bias":
        main.bias = torch.zeros(8, dtype=torch.bfloat16)
    elif incompatible == "custom_main":
        main.custom_op = object()
    elif incompatible == "subclass":
        main.__class__ = type("DerivedQKV", (AscendQKVParallelLinear,), {})
    expected = incompatible in (None, "custom_replicated_ok")
    assert projection.can_fuse_qsa_bf16_qkv_indexer_projection(main, side) is expected
