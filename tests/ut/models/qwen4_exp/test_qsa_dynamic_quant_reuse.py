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
        _update_and_compress=lambda *args: None,
        _select=lambda x, metadata, out: x,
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
        qkv_proj=main,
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


def test_opaque_owner_skips_shared_quant_above_256_rows(model_methods):
    main = AscendQKVParallelLinear(width=6)
    seen_prepared = []
    hidden = torch.randn(300, 8, dtype=torch.bfloat16)
    positions = torch.arange(300).repeat(3, 1)

    def run_qsa(original, pos, query, key, value, output, *, qkv=None, gate=None, prepared_input):
        seen_prepared.append(prepared_input)
        output.zero_()

    layer = SimpleNamespace(
        qkv_proj=main,
        num_heads=1,
        num_kv_heads=1,
        head_dim=2,
        use_fused_qsa_prepare=True,
        _run_qsa=run_qsa,
    )
    model_methods["get_forward_context"] = lambda: SimpleNamespace(no_compile_layers={"test.attn": layer})
    out = torch.empty((300, 1, 2), dtype=hidden.dtype)
    gate = torch.empty((300, 1, 2), dtype=hidden.dtype)
    model_methods["_qsa_shared_dynamic_quant_with_output"](hidden, positions, out, gate, "test.attn")

    assert seen_prepared == [None]
    assert main.quant_method.quant_method.quant_calls == 1
