# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
from pathlib import Path
from types import SimpleNamespace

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


def inputs(tokens=1024, heads=32, width=8192, padding=0, ba_dtype=torch.float32):
    qkvz = torch.randn(tokens + 1, width + heads * 128 + padding, dtype=torch.bfloat16)[1:, : width + heads * 128]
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


@pytest.mark.parametrize("tokens,replicated", [(1, False), (4, False), (1024, False), (1025, False), (1024, True)])
def test_actual_gdn_forward_dispatch(monkeypatch, launch, tokens, replicated):
    source = (ROOT / "vllm_ascend/attention/gdn.py").read_text()
    nodes = ast.parse(source).body
    supports_mega = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "_supports_mega_gdn_prefill")
    cls = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "AscendGatedDeltaNetAttention")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("forward", "_forward_default")]
    x, ba = inputs(tokens=tokens)
    if replicated:
        ba = ba.repeat(1, 2)
    original_x, original_ba = x.clone(), ba.clone()

    def fused(x, ba, width, heads, dim):
        qkv, b, a, core = ns["_prepare"](x, ba, width, heads, dim)
        return qkv, x[:, width:].reshape(tokens, heads, dim), b, a, core

    def core(qkv, b, a, z, out, prefix, flag):
        assert qkv.shape == (tokens, 8192)
        assert b.shape == a.shape == (tokens, 32)
        assert out.shape == (tokens, 32, 128)
        if not replicated:
            assert qkv.is_contiguous() and b.is_contiguous() and a.is_contiguous()
        assert (prefix, flag) == ("test", False)
        out.copy_(2 * z)

    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core_norm_with_output", core, raising=False)
    scope = {
        "torch": torch,
        "GatedDeltaNetAttention": SimpleNamespace,
        "rearrange": rearrange,
        "supports_gdn_prepare": supports,
        "fla_fused_gdn_prepare": fused,
        "get_forward_context": lambda: SimpleNamespace(attn_metadata={}),
    }
    exec(compile(ast.Module(body=[supports_mega, *methods], type_ignores=[]), "gdn.py", "exec"), scope)

    class Layer(SimpleNamespace):
        forward = scope["forward"]
        _forward_default = scope["_forward_default"]

    layer = Layer(
        out_proj=lambda x: (x, None),
        in_proj_qkvz=lambda h: (x, None),
        in_proj_ba=lambda h: (ba, None),
        gqa_interleaved_layout=False,
        key_dim=2048,
        value_dim=4096,
        tp_size=1,
        head_v_dim=128,
        num_v_heads=32,
        prefix="test",
        _split_ba_for_tp=lambda ba: (ba[:, :32], ba[:, 32:64]),
    )
    output = layer.forward(torch.zeros(tokens, 1, dtype=torch.bfloat16))
    assert torch.equal(output, 2 * original_x[:, 8192:])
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


@pytest.mark.parametrize("case", ["int8", "bf16", "lora", "fp8", "packed", "no_scale", "no_pages"])
def test_mega_gdn_forward(monkeypatch, case):
    from vllm_ascend.attention import gdn

    def linear(rows, cols, dtype=torch.bfloat16):
        return SimpleNamespace(weight=torch.empty(rows, cols, dtype=dtype, device="meta"))

    qkvz = linear(2048, 12288, torch.int8)
    if case != "no_scale":
        qkvz.weight_scale = torch.empty(12288, device="meta")
    if case == "bf16":
        qkvz = linear(12288, 2048)
    elif case == "fp8":
        qkvz = linear(2048, 12288, torch.float8_e4m3fn)
    elif case == "packed":
        qkvz = linear(6144, 2048, torch.int8)
    layer = SimpleNamespace(
        use_gdn_recoverssm=True,
        hidden_size=2048,
        num_k_heads=16,
        num_v_heads=32,
        tp_size=1,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        gqa_interleaved_layout=False,
        in_proj_qkvz=qkvz,
        in_proj_ba=linear(64, 2048),
        out_proj=linear(2048, 4096),
        vllm_config=SimpleNamespace(
            lora_config=object() if case == "lora" else None,
            cache_config=SimpleNamespace(mamba_ssm_cache_dtype="float32"),
        ),
        prefix="test",
        _forward_default=lambda x, out: out.fill_(2),
    )
    meta = SimpleNamespace(mega_prefill_pages=None if case == "no_pages" else object())
    monkeypatch.setattr(gdn, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"test": meta}))
    x = torch.ones(2, 2048, dtype=torch.bfloat16)
    output = torch.zeros(3, 2048, dtype=x.dtype)

    def mega(hidden, target, prefix):
        assert hidden is x and prefix == layer.prefix
        if case == "int8":
            assert target.data_ptr() == output.data_ptr()
        target.copy_(hidden)

    monkeypatch.setattr(torch.ops.vllm, "ascend_mega_gdn_prefill_with_output", mega, raising=False)
    result = gdn.AscendGatedDeltaNetAttention.forward(layer, x, None if case == "bf16" else output)
    if case in {"int8", "bf16"}:
        assert torch.equal(result, x)
        assert not output[2].any()
    else:
        assert result is output and torch.all(output == 2)


def test_mega_gdn_refresh_preserves_graph_addresses():
    from vllm_ascend.ops.mega_gdn_prefill import refresh_cached_tensors

    weight, bias = torch.ones(2), torch.ones(1)
    cached = ((weight, None), bias)
    assert refresh_cached_tensors(cached, ((torch.zeros(2), None), torch.zeros(1)))
    assert not weight.any() and not bias.any()
    assert not refresh_cached_tensors(cached, ((torch.ones(2), None), torch.ones(2)))
    assert not refresh_cached_tensors(cached, ((torch.ones(2), torch.ones(2)), torch.ones(1)))
    assert not refresh_cached_tensors(cached, None)
    assert not weight.any() and not bias.any()
