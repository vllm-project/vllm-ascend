# SPDX-License-Identifier: Apache-2.0

import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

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


class AscendLinearMethod:
    def __init__(self):
        self.quant_method = AscendW8A8DynamicLinearMethod()


class AscendQKVParallelLinear:
    def __init__(self, width=8):
        self.quant_method = AscendLinearMethod()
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
def model_methods(projection):
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/qsa.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    owner = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "AscendQSAIndexer")
    indexer_forward = next(x for x in owner.body if isinstance(x, ast.FunctionDef) and x.name == "forward")
    indexer_forward.name = "indexer_forward"
    opaque_op = next(
        x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "_qsa_shared_dynamic_quant_with_output"
    )
    tree.body = [indexer_forward, opaque_op]
    ns = vars(projection).copy()
    ns.update(LayerNameType=str, _resolve_layer_name=lambda x: x)
    exec(compile(tree, str(source), "exec"), ns)
    return ns


@pytest.fixture
def projection():
    # The QSA module imports NPU extensions at initialization. Load only
    # the projection helpers under test with CPU stand-ins for its wrappers.
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/qsa_projection_quant.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    tree.body = [stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef)]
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


@pytest.mark.parametrize("where", ["activation", "custom_main", "custom_side", "gather", "wrapper"])
def test_incompatible_projection_preserves_separate_quantization(projection, where):
    main, side = AscendQKVParallelLinear(), AscendReplicatedLinear()
    if where == "activation":
        side.quant_method.quant_method.act_quant_type = torch.uint8
    elif where == "custom_main":
        main.custom_op = object()
    elif where == "custom_side":
        side.custom_op = object()
    elif where == "gather":
        main.gather_output = True
    else:
        side.quant_method = object()
    assert not projection.can_reuse_qsa_dynamic_quant(main, side)


def test_empty_and_unsupported_inputs_use_original_projection(projection):
    assert projection.can_share_qsa_quant_input(torch.empty((17, 8), dtype=torch.bfloat16))
    assert not projection.can_share_qsa_quant_input(torch.empty((0, 8), dtype=torch.bfloat16))
    assert not projection.can_share_qsa_quant_input(torch.empty((4, 8), dtype=torch.float32))
    assert not projection.can_share_qsa_quant_input(torch.empty((4, 8), dtype=torch.bfloat16).T)
    assert not projection.can_share_qsa_quant_input(torch.empty((4, 1, 8), dtype=torch.bfloat16))


@pytest.mark.parametrize("pcp", [False, True])
@pytest.mark.parametrize("fused_prepare", [False, True])
def test_opaque_owner_forwards_shared_prefix_to_indexer(model_methods, pcp, fused_prepare):
    main = AscendQKVParallelLinear(width=6)
    side = AscendReplicatedLinear()
    metadata = SimpleNamespace(num_actual_tokens=3, pcp_context=object() if pcp else None)
    hidden = torch.randn(5, 8, dtype=torch.bfloat16)
    positions = torch.arange(5).repeat(3, 1)

    def project_qk(prepared, pos):
        assert isinstance(prepared, PreparedLinearInput)
        expected_rows = 5 if pcp else 3
        assert prepared.quantized.shape == (expected_rows, 8)
        assert prepared.scale.shape == (expected_rows,)
        assert pos.shape[-1] == expected_rows
        result, _ = side(prepared)
        return result, result

    indexer = SimpleNamespace(
        _metadata=lambda: (metadata, metadata),
        project_qk=project_qk,
        _update_and_compress=lambda *args, **kwargs: None,
        _select=lambda x, metadata, out, **kwargs: x,
        skip_topk=False,
    )

    def run_qsa(original, pos, query, key, value, output, *, qkv=None, gate=None, prepared_input):
        assert original is hidden
        if fused_prepare:
            assert qkv.shape == (5, 6)
            assert gate.shape == (5, 1, 2)
            assert query is key is value is None
        else:
            assert qkv is gate is None
            assert query.shape == key.shape == value.shape == (5, 1, 2)
        selected, _ = model_methods["indexer_forward"](
            indexer, original, pos, attn=object(), prepared_input=prepared_input
        )
        output.copy_(selected[:, :2].view(3, 1, 2))

    layer = SimpleNamespace(
        fuse_indexer_projection=False,
        qkv_proj=main,
        indexer=SimpleNamespace(index_qk_proj=side),
        num_heads=1,
        num_kv_heads=1,
        head_dim=2,
        use_fused_qsa_prepare=fused_prepare,
        _run_qsa=run_qsa,
        _project_qkv_gate=lambda qkv, pos: (*qkv.split(2, dim=-1), qkv[:, :2]),
    )
    model_methods["get_forward_context"] = lambda: SimpleNamespace(no_compile_layers={"test.attn": layer})
    want, _ = side(hidden if pcp else hidden[:3])
    out = torch.empty((3, 1, 2), dtype=hidden.dtype)
    gate = torch.empty((5, 1, 2), dtype=hidden.dtype)
    model_methods["_qsa_shared_dynamic_quant_with_output"](hidden, positions, out, gate, "test.attn")

    torch.testing.assert_close(out.view(3, 2), want[:3, :2], rtol=0, atol=0)
    assert main.quant_method.quant_method.quant_calls == 1
    assert side.quant_method.quant_method.quant_calls == 1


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


@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("capturing", [False, True])
def test_mxfp_owner_routes_dual_outputs_without_repeating_index_projection(model_methods, monkeypatch, mtp, capturing):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capturing, raising=False)
    hidden = torch.randn(17, 8, dtype=torch.bfloat16)
    positions = torch.arange(17).repeat(3, 1)
    prepared = PreparedLinearInput(hidden.to(torch.int8), torch.ones(17), hidden.dtype)
    main_output = torch.empty((17, 6), dtype=hidden.dtype)
    side_output = torch.empty((17, 8), dtype=hidden.dtype)
    calls = []

    def main(packet):
        assert packet is prepared
        calls.append("main")
        return main_output, None

    def side(packet):
        assert packet is prepared
        calls.append("indexer")
        return side_output, None

    def run(*args, **kwargs):
        calls.append(kwargs)

    layer = SimpleNamespace(
        fuse_indexer_projection=False,
        use_fused_qsa_prepare=True,
        layer_name="mtp.attn" if mtp else "layers.3.attn",
        qkv_proj=main,
        indexer=SimpleNamespace(index_qk_proj=side),
        _main_fused_norm_rope_eligible=lambda *args: True,
        _run_qsa=run,
    )
    model_methods["get_forward_context"] = lambda: SimpleNamespace(no_compile_layers={"test": layer})
    model_methods["prepare_qsa_dynamic_quant"] = lambda *args: prepared
    model_methods["can_fuse_qsa_separate_projection_prepare"] = lambda *args: True
    output = torch.empty((17, 1, 2), dtype=hidden.dtype)
    model_methods["_qsa_shared_dynamic_quant_with_output"](hidden, positions, output, output, "test")
    assert calls[0] == "main"
    if mtp and capturing:
        assert len(calls) == 2
        assert calls[-1]["qkv"] is main_output
        assert calls[-1]["prepared_input"] is prepared
    else:
        assert calls[1] == "indexer"
        assert calls[-1]["fused_projection"] is main_output
        assert calls[-1]["index_projection"] is side_output
        assert "prepared_input" not in calls[-1]


def test_int8_packed_owner_never_enters_mxfp_separate_prepare(model_methods):
    hidden = torch.empty((17, 8), dtype=torch.bfloat16)
    packed = torch.empty((17, 7296), dtype=hidden.dtype)
    gate = torch.empty((17, 3072), dtype=hidden.dtype)
    calls = []

    def main(x):
        assert x is hidden
        return packed, None

    def reject_mxfp(*args):
        pytest.fail("The existing INT8 packed owner must not consult the MXFP-only branch")

    def run(*args, **kwargs):
        calls.append(kwargs)

    layer = SimpleNamespace(fuse_indexer_projection=True, qkv_proj=main, _run_qsa=run)
    model_methods["get_forward_context"] = lambda: SimpleNamespace(no_compile_layers={"test": layer})
    model_methods["can_fuse_qsa_separate_projection_prepare"] = reject_mxfp
    model_methods["prepare_qsa_dynamic_quant"] = reject_mxfp
    model_methods["_qsa_shared_dynamic_quant_with_output"](
        hidden, torch.arange(17), torch.empty_like(gate), gate, "test"
    )
    assert len(calls) == 1
    assert calls[0]["fused_projection"] is packed
    assert "index_projection" not in calls[0]
