# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from einops import rearrange

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/ops/triton/fla/fused_gdn_prepare.py"
# Load Python dispatch without importing NPU-only registrations. Hardware tests
# exercise the real registered operator and Triton kernel separately.
ns = {"torch": torch}
for node in ast.parse(SOURCE.read_text()).body:
    if (
        isinstance(node, ast.Assign)
        and all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets)
        or isinstance(node, ast.FunctionDef)
        and node.name
        in (
            "supports_gdn_prepare",
            "_prepare_fake",
            "_prepare_config",
            "_prepare",
        )
    ):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_GDN_PREPARE_KERNEL" for t in node.targets
        ):
            continue
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), ns)
supports = ns["supports_gdn_prepare"]


def inputs(tokens=1024, heads=32, width=8192, padding=0, ba_dtype=torch.float32, dim=128):
    qkvz = torch.randn(tokens + 1, width + heads * dim + padding, dtype=torch.bfloat16)[1:, : width + heads * dim]
    ba = torch.randn(tokens + 1, heads * 2 + padding, dtype=ba_dtype)[1:, : heads * 2]
    return qkvz, ba


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("padding", [0, 17])
def test_tp_local_strides_and_fake_metadata(tp, padding):
    heads, width = 32 // tp, 8192 // tp
    x, ba = inputs(heads=heads, width=width, padding=padding)
    assert supports(x, ba, width, heads, 128)
    qkv, b, a, core = ns["_prepare_fake"](x, ba, width, heads, 128)
    assert qkv.shape == (1024, width)
    assert core.shape == (1024, heads, 128)
    assert a.shape == b.shape == (1024, heads)
    assert qkv.dtype == core.dtype == x.dtype
    assert a.dtype == b.dtype == ba.dtype
    assert all(t.is_contiguous() for t in (qkv, b, a, core))


@pytest.mark.parametrize(
    "case",
    [
        "zero_width",
        "zero_heads",
        "bad_shape",
        "integer",
        "column_stride",
        "replicated_ba",
        "rank",
        "tokens",
        "ba_integer",
        "ba_column_stride",
        "heads_limit",
        "zero_dim",
        "device",
    ],
)
def test_unsupported_inputs_fall_back(case):
    x, ba = inputs()
    width, heads = 8192, 32
    if case == "zero_width":
        width = 0
    elif case == "zero_heads":
        heads = 0
    elif case == "bad_shape":
        x = x[:, :-1]
    elif case == "integer":
        x = x.int()
    elif case == "column_stride":
        x = x[:, ::2]
    elif case == "replicated_ba":
        ba = ba.repeat(1, 2)
    elif case == "rank":
        x = x.unsqueeze(0)
    elif case == "ba_integer":
        ba = ba.int()
    elif case == "ba_column_stride":
        ba = torch.empty(1024, 128)[:, ::2]
    elif case == "heads_limit":
        # Keep all shapes valid so only the head-count bound rejects the call.
        x, ba = torch.empty(1, 1026), torch.empty(1, 2050)
        assert not supports(x, ba, 1, 1025, 1)
        with pytest.raises(ValueError, match="Unsupported"):
            ns["_prepare"](x, ba, 1, 1025, 1)
        return
    elif case == "zero_dim":
        assert not supports(x, ba, width, heads, 0)
        with pytest.raises(ValueError, match="Unsupported"):
            ns["_prepare"](x, ba, width, heads, 0)
        return
    elif case == "device":
        ba = torch.empty(ba.shape, device="meta")
    else:
        ba = ba[:1023]
    assert not supports(x, ba, width, heads, 128)
    with pytest.raises(ValueError, match="Unsupported"):
        ns["_prepare"](x, ba, width, heads, 128)


@pytest.fixture
def launch(monkeypatch):
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def run(qkv, b, a, core, x, ba, *args, **tiles):
                tokens, xs, bs, width, heads, core_width = args
                assert tokens == x.shape[0]
                calls.append((grid, x.shape[0], xs, bs, tiles))

            return run

    cls = next(
        n for n in ast.parse(SOURCE.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "GdnPrepareKernel"
    )
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    node.decorator_list = []
    node.returns = None
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), ns)

    def launch_wrapper(qkv, b, a, core, x, ba, tokens, width, heads, core_width):
        ns["__call__"](
            SimpleNamespace(kernel=Kernel(), _warming=False), qkv, b, a, core, x, ba, tokens, width, heads, core_width
        )

    monkeypatch.setitem(ns, "_GDN_PREPARE_KERNEL", launch_wrapper)
    monkeypatch.setitem(
        ns,
        "triton",
        SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda x: 1 << (x - 1).bit_length()),
    )
    return calls


@pytest.mark.parametrize("tokens", [0, 1, 15, 16, 17, 1023, 1024, 1025])
def test_launcher_grid_strides_and_empty_batch(launch, tokens):
    x, ba = inputs(tokens=tokens, padding=13)
    qkv, b, a, core = ns["_prepare"](x, ba, 8192, 32, 128)
    assert len(launch) == int(tokens > 0)
    if tokens == 0:
        assert qkv.shape == (0, 8192) and core.shape == (0, 32, 128)
        return
    grid, count, xs, bs, tiles = launch[0]
    rows = 1 if tokens < 16 else 2
    assert grid == ((tokens + rows - 1) // rows, 1)
    assert (count, xs, bs) == (tokens, x.stride(0), ba.stride(0))
    assert tiles == {"BLOCK_ROWS": rows, "BLOCK_COLS": 8192, "BLOCK_CORE": 4096, "BLOCK_HEADS": 32}


@pytest.fixture
def gdn_dispatch():
    tree = ast.parse((ROOT / "vllm_ascend/attention/gdn.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendGatedDeltaNetAttention")
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    node.decorator_list = []
    scope = {
        "torch": torch,
        "nn": torch.nn,
        "rearrange": rearrange,
        "supports_gdn_prepare": supports,
        "PreparedLinearInput": SimpleNamespace,
        "get_forward_context": lambda: SimpleNamespace(attn_metadata={}),
    }
    helpers = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"_project_gdn_inputs", "_can_overlap_gdn_projections", "_prepare_gdn_qkvz_input"}
    ]
    exec(compile(ast.Module(body=[*helpers, node], type_ignores=[]), "gdn.py", "exec"), scope)
    return scope


@pytest.mark.parametrize(
    "case",
    [
        "local",
        "dynamic",
        "packed",
        "hook",
        "unsupported_scheme",
        "no_preparation",
        "one_token",
        "unsupported_device",
        "capture",
        "compiled",
        "pcp",
        "replicated",
        "gather",
        "custom",
        "width",
    ],
)
def test_eager_projection_order(gdn_dispatch, case):
    # Track stream dependencies as well as launch order. No device is required.
    ops = Mock()
    main, aux = ops.main, ops.aux
    main.record_event.return_value = "ready"
    aux.record_event.return_value = "done"
    hidden = SimpleNamespace(
        device=SimpleNamespace(type="npu"), record_stream=ops.read, size=lambda _: 1 if case == "one_token" else 8
    )
    ba = SimpleNamespace(record_stream=ops.consume)
    ops.switch.return_value = nullcontext()
    ops.qkvz.return_value = ("qkvz", None)
    ops.ba.return_value = (ba, None)
    ops.qkvz.gather_output = case == "gather"
    ops.qkvz.custom_op = None
    prepared = SimpleNamespace(quantized="int8", scale="scale")
    ops.quantize.return_value = None if case == "no_preparation" else prepared
    scheme = SimpleNamespace(prepare_input_for_overlap=ops.quantize)
    ops.qkvz.quant_method = SimpleNamespace(quant_method=scheme)
    ops.qkvz._forward_pre_hooks = {1: object()} if case == "hook" else {}
    ops.qkvz._forward_hooks = {}
    ops.ba.gather_output = False
    ops.ba.custom_op = object() if case == "custom" else None
    ops.ba.output_size_per_partition = 64 if case == "width" else 8
    layer = SimpleNamespace(
        in_proj_qkvz=ops.qkvz,
        in_proj_ba=ops.ba,
        tp_size=16,
        num_v_heads=64,
        disable_tp_for_ba_proj=case == "replicated",
        out_proj=SimpleNamespace(pcp_group=object() if case == "pcp" else None),
    )
    gdn_dispatch.update(
        torch=SimpleNamespace(
            compiler=SimpleNamespace(is_compiling=lambda: case == "compiled"),
            npu=SimpleNamespace(current_stream=lambda: main, is_current_stream_capturing=lambda: case == "capture"),
        ),
        _gdn_ba_stream=lambda: aux,
        AscendMergedColumnParallelLinear=object if case == "local" else type(ops.qkvz),
        AscendLinearMethod=SimpleNamespace,
        AscendW8A8DynamicLinearMethod=object if case == "unsupported_scheme" else SimpleNamespace,
        npu_stream_switch=ops.switch,
        HardwareCapability=SimpleNamespace(GDN_PROJECTION_OVERLAP="overlap"),
        get_current_hardware_profile=lambda: SimpleNamespace(
            supports=lambda cap: cap == "overlap" and case != "unsupported_device"
        ),
    )
    assert gdn_dispatch["_project_gdn_inputs"](layer, hidden, packed=case == "packed") == ("qkvz", ba)
    if case in {"local", "dynamic", "packed", "hook", "unsupported_scheme", "no_preparation"}:
        before_event = [call.quantize(ops.qkvz, hidden)] if case in {"dynamic", "no_preparation"} else []
        expected = before_event + [
            call.main.record_event(),
            *([call.qkvz(prepared)] if case == "dynamic" else []),
            call.read(aux),
            call.switch(aux),
            call.aux.wait_event("ready"),
            call.ba(hidden),
            call.aux.record_event(),
            *([] if case == "dynamic" else [call.qkvz(hidden)]),
            call.consume(main),
            call.main.wait_event("done"),
        ]
        assert ops.mock_calls == expected
    else:
        assert ops.mock_calls == [call.qkvz(hidden), call.ba(hidden)]


@pytest.mark.parametrize(
    "tokens,replicated,dim",
    [
        (1, False, 128),
        (4, False, 64),
        (17, False, 96),
        (120, False, 128),
        (4, False, 256),
        (1024, False, 128),
        (1025, False, 128),
        (1024, True, 128),
    ],
)
def test_actual_gdn_forward_dispatch(monkeypatch, launch, gdn_dispatch, tokens, replicated, dim):
    qkv_width = 4096 + 32 * dim
    x, ba = inputs(tokens=tokens, width=qkv_width, dim=dim)
    if replicated:
        ba = ba.repeat(1, 2)
    original_x, original_ba = x.clone(), ba.clone()

    def fused(x, ba, width, heads, dim):
        qkv, b, a, core = ns["_prepare"](x, ba, width, heads, dim)
        return qkv, x[:, width:].reshape(tokens, heads, dim), b, a, core

    def core(qkv, b, a, z, out, prefix, flag):
        assert qkv.shape == (tokens, qkv_width)
        assert b.shape == a.shape == (tokens, 32)
        assert out.shape == z.shape == (tokens, 32, dim)
        assert z.data_ptr() == x[:, qkv_width:].data_ptr()
        if tokens > 1:
            assert z.stride(0) == x.stride(0)
        if not replicated:
            assert qkv.is_contiguous() and b.is_contiguous() and a.is_contiguous()
        assert (prefix, flag) == ("test", False)
        out.copy_(2 * z)

    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core_norm_with_output", core, raising=False)
    gdn_dispatch["fla_fused_gdn_prepare"] = fused
    layer = SimpleNamespace(
        out_proj=lambda x: (x, None),
        in_proj_qkvz=lambda h: (x, None),
        in_proj_ba=lambda h: (ba, None),
        gqa_interleaved_layout=False,
        key_dim=2048,
        value_dim=32 * dim,
        tp_size=1,
        head_v_dim=dim,
        num_v_heads=32,
        prefix="test",
        _split_ba_for_tp=lambda ba: (ba[:, :32], ba[:, 32:64]),
    )
    output = gdn_dispatch["forward"](layer, torch.zeros(tokens, 1, dtype=torch.bfloat16))
    assert torch.equal(output, 2 * original_x[:, qkv_width:])
    assert len(launch) == int(not replicated and tokens > 1)
    assert torch.equal(x, original_x) and torch.equal(ba, original_ba)


@pytest.mark.parametrize("width", [1023, 1024, 1025, 16385])
def test_column_tail_and_wide_projection(launch, width):
    x, ba = inputs(tokens=2, width=width)
    qkv, b, a, core = ns["_prepare"](x, ba, width, 32, 128)
    assert launch[0][0] == (2, 17 if width > 8192 else 1)
    assert launch[0][4]["BLOCK_COLS"] == (1024 if width > 8192 else 4096)


@pytest.mark.parametrize(
    "dtype,width,prefill", [(torch.float32, 8192, False), (torch.bfloat16, 8193, False), (torch.float16, 8192, True)]
)
def test_large_batch_dispatch_limits(launch, dtype, width, prefill):
    x, ba = inputs(tokens=1024, width=width)
    x = x.to(dtype)
    qkv, b, a, core = ns["_prepare"](x, ba, width, 32, 128)
    assert len(launch) == 1
    assert launch[0][4]["BLOCK_ROWS"] == (2 if prefill else 1)
    assert launch[0][4]["BLOCK_COLS"] == (8192 if prefill else 1024)
