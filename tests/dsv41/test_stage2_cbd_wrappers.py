# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise production wrapper, handoff and cache logic without importing CANN."""

import ast
import importlib.util
import re
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2] / "vllm_ascend"
CBD = ROOT / "ops/cannbot_dsl"


class Tensor:
    def __init__(self, shape, dtype="bf16", device="npu", contiguous=True):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = NS(type=device, index=0)
        self.contiguous = contiguous

    def is_contiguous(self):
        return self.contiguous

    def __getitem__(self, rows):
        if isinstance(rows, tuple):
            assert rows == (slice(None), None)
            return Tensor((self.shape[0], 1), self.dtype)
        return Tensor((rows.stop, *self.shape[1:]), self.dtype)

    def view(self, rows, cols):
        return Tensor((self.shape[0] * self.shape[1] // cols if rows == -1 else rows, cols), self.dtype)

    def expand(self, rows, cols):
        return Tensor((self.shape[0], cols), self.dtype)

    def to(self, dtype, memory_format):
        return Tensor(self.shape, dtype)

    def new_ones(self, shape):
        return Tensor(shape)

    def new_empty(self, shape, dtype=None):
        return Tensor(shape, dtype or self.dtype)


def module(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, obj)
    spec.loader.exec_module(obj)
    return obj


@pytest.fixture
def cbd(monkeypatch, tmp_path):
    envs = module(monkeypatch, "_test_envs", ROOT / "envs.py")
    monkeypatch.setenv("VLLM_ASCEND_CBD_CACHE_DIR", str(tmp_path))
    for flag in ("ALLOW_LAZY_COMPILE", "CLIPPED_SWIGLU", "RMSNORM_MXQUANT", "HC_POST_NORM", "KV_NORM_ROPE", "EAGER"):
        monkeypatch.delenv("VLLM_ASCEND_CBD_" + flag, raising=False)
    torch = NS(
        Tensor=Tensor,
        zeros=Tensor,
        cat=lambda xs, dim: Tensor((xs[0].shape[0], sum(x.shape[dim] for x in xs)), xs[0].dtype),
        ones=lambda size, dtype, device: Tensor(size, dtype),
        contiguous_format="contiguous",
        nn=NS(functional=NS(pad=lambda x, pad: Tensor((x.shape[0] + pad[-1], x.shape[1]), x.dtype))),
        float32="fp32",
        bool="bool",
        bfloat16="bf16",
        float8_e4m3fn="fp8",
        uint8="byte",
        compiler=NS(is_compiling=lambda: False),
        npu=NS(is_current_stream_capturing=lambda: True),
    )
    context = NS(is_forward_context_available=lambda: False, get_forward_context=Mock())
    monkeypatch.setitem(sys.modules, "vllm.forward_context", context)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm_ascend", NS(envs=envs))
    hardware = NS(
        HardwareCapability=NS(DYNAMIC_MX_QUANT_FUSION=1),
        get_current_hardware_profile=lambda: NS(supports=lambda flag: flag == 1),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.device.hardware_profile", hardware)
    obj = module(monkeypatch, "_test_cbd", CBD / "__init__.py")
    # The relative import populated sys.modules outside monkeypatch.
    sys.modules.pop("_test_cbd.loader")
    return obj


def test_missing_disabled_and_recapture(cbd, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_CBD_EAGER", "1")
    cbd.torch.npu.is_current_stream_capturing = lambda: False
    x = Tensor((16, 4608))

    def activate():
        return cbd.clipped_swiglu_bf16(x, 7, 1, 0)

    assert activate() is None
    path = cbd.loader.artifact_path("clipped_swiglu_bf16", 2304)
    path.write_bytes(b"binary")
    load = Mock(return_value=Mock())
    monkeypatch.setitem(sys.modules, "cannbot_dsl", NS(load=load))
    assert activate() is None
    load.assert_not_called()
    cbd.loader._meta(path).write_text("{}")
    y = activate()
    assert y.shape == (16, 2304) and y.dtype == "bf16"
    load.return_value.assert_called_once_with(x, 7.0, 1.0, 0.0, y)
    monkeypatch.setenv("VLLM_ASCEND_CBD_CLIPPED_SWIGLU", "0")
    assert activate() is None
    monkeypatch.setenv("VLLM_ASCEND_CBD_CLIPPED_SWIGLU", "1")
    assert activate() is not None
    load.assert_called_once_with(str(path))
    cbd.clear_cbd_cache()
    assert activate() is not None
    assert load.call_count == 2 and path.read_bytes() == b"binary"


@pytest.mark.parametrize(
    "x",
    [
        Tensor((0, 4608)),
        Tensor((1, 4608), "fp16"),
        Tensor((1, 4608), device="cpu"),
        Tensor((3, 4608), contiguous=False),
        Tensor((2, 2, 4608)),
        Tensor((16, 4096)),
    ],
)
def test_stock_only(cbd, x):
    cbd.lookup = Mock()
    assert cbd.clipped_swiglu_mxquant(x, 7, 1, 0) is None
    cbd.lookup.assert_not_called()


@pytest.mark.parametrize(
    "probe,context,eager,enabled",
    [
        (False, None, None, False),
        (False, False, "0", False),
        (None, None, None, False),
        (False, False, "1", True),
        (True, False, "0", True),
        (False, True, None, True),
        (None, True, "0", True),
    ],
)
def test_capture_dispatch(cbd, monkeypatch, probe, context, eager, enabled):
    if probe is None:
        del cbd.torch.npu.is_current_stream_capturing
    else:
        cbd.torch.npu.is_current_stream_capturing = lambda: probe
    cbd.loader.is_forward_context_available = lambda: context is not None
    cbd.loader.get_forward_context = lambda: NS(capturing=context)
    if eager is not None:
        monkeypatch.setenv("VLLM_ASCEND_CBD_EAGER", eager)
    fn = Mock()
    cbd.lookup = Mock(return_value=fn)
    x = Tensor((7, 4608))
    results = (
        cbd.clipped_swiglu_bf16(x, 7, 1, 0),
        cbd.clipped_swiglu_mxquant(x, 7, 1, 0),
        cbd.rmsnorm_mxquant(Tensor((7, 5120)), Tensor((5120,)), 1e-6),
    )
    assert all((out is not None) == enabled for out in results)
    assert cbd.lookup.call_count == fn.call_count == (3 if enabled else 0)


def test_scheme_reload_preserves_live_class(monkeypatch):
    registry = module(monkeypatch, "_test_registry", ROOT / "quantization/methods/registry.py")
    register = registry.register_scheme("W8A8_MXFP8", "linear")
    original = type("Scheme", (), {"__module__": "original"})
    reload_cls = type("Scheme", (), {"__module__": "original"})
    assert register(original) is original
    assert register(original) is original
    assert register(reload_cls) is reload_cls
    for name, source in (("Other", "original"), ("Scheme", "other")):
        with pytest.raises(ValueError, match="Scheme already registered"):
            register(type(name, (), {"__module__": source}))
    assert registry.get_scheme_class("W8A8_MXFP8", "linear") is original


class GateArray(np.ndarray):
    """Exercise the real accuracy gate using raw BF16, E4M3 and E8M0 encodings."""

    def numel(self):
        return self.size

    def int(self):
        return self.astype(np.int32)

    def float(self):
        return (self.astype(np.uint32) << 16).view(np.float32)

    def abs(self):
        return np.abs(self)


@pytest.mark.parametrize(
    "size,flips,step,accepted",
    [
        (10000, 1, 1, True),
        (220160, 1, 1, True),
        (9999, 1, 1, False),
        (20000, 2, 1, True),
        (20000, 3, 1, False),
        (100000, 1, 2, False),
        (512, 0, 0, True),
    ],
)
def test_rmsnorm_accuracy_gate(cbd, monkeypatch, size, flips, step, accepted):
    monkeypatch.setitem(sys.modules, "torch_npu", NS())
    cbd.torch.bfloat16 = np.uint16
    cbd.torch.int16 = np.int16
    cbd.torch.uint8 = np.uint8
    cbd.torch.isfinite = np.isfinite
    cbd.torch.where = lambda *args: np.where(*args).view(GateArray)
    accuracy = module(monkeypatch, "_test_cbd.accuracy", CBD / "accuracy.py")
    y = np.full(size, 0x3F80, dtype=np.uint16).view(GateArray)
    q = np.zeros(size, dtype=np.int8).view(GateArray)
    scale = np.zeros(size // 32, dtype=np.uint8).view(GateArray)
    ref = (y, q, scale)
    got = y.copy()
    got[:flips] += step
    with nullcontext() if accepted else pytest.raises(AssertionError):
        accuracy.check("rmsnorm_mxquant", (got, q, scale), ref, "boundary")
    if not accepted or not flips:
        return
    with pytest.raises(AssertionError):
        accuracy.check("clipped_swiglu_bf16", (got,), (y,), "strict")
    cascade = q.copy()
    cascade[:flips] = 1
    accuracy.check("rmsnorm_mxquant", (got, cascade, scale), ref, "same-lane cascade")
    with pytest.raises(AssertionError):
        accuracy.check("clipped_swiglu_mxquant", (cascade, scale), (q, scale), "strict MX")
    with pytest.raises(AssertionError):
        accuracy.check("hc_post", (got,), (y,), "strict residual")
    for i, lane in ((1, -1), (2, 0)):
        actual = [got, q.copy(), scale.copy()]
        actual[i][lane] = 1
        with pytest.raises(AssertionError):
            accuracy.check("rmsnorm_mxquant", actual, ref, "unrelated mismatch")
    cascade[-1] = 1
    with pytest.raises(AssertionError):
        accuracy.check("rmsnorm_mxquant", (got, cascade, scale), ref, "excess FP8 flips")
    for i, code in ((0, 0x7F80), (0, 0x7FC0), (1, 0x7F), (1, -1), (2, 0xFF)):
        invalid = [t.copy() for t in ref]
        invalid[i][0] = code
        with np.errstate(invalid="ignore"), pytest.raises(AssertionError):
            accuracy.check("rmsnorm_mxquant", invalid, invalid, "matching nonfinite")


def test_bf16_ulp_order(cbd, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", NS())
    cbd.torch.int16 = "int16"
    cbd.torch.where = lambda condition, left, right: left if condition else right
    accuracy = module(monkeypatch, "_test_cbd.accuracy", CBD / "accuracy.py")

    def rank(bits):
        signed = bits if bits < 0x8000 else bits - 0x10000
        return accuracy._bf16_rank(NS(view=lambda _: NS(int=lambda: signed)))

    assert rank(0x8000) == rank(0)
    assert rank(1) - rank(0x8001) == 2
    assert rank(0x4000) - rank(0x3FFF) == 1
    assert rank(0xBFFF) - rank(0xC000) == 1


def test_preload_before_capture(cbd, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_CBD_HC_POST_NORM", "1")
    load = Mock(side_effect=lambda path: Mock())
    monkeypatch.setitem(sys.modules, "cannbot_dsl", NS(load=load))
    cbd.loader._ready = lambda _: True
    cbd.loader.build = Mock()
    cbd.torch.npu.is_current_stream_capturing = lambda: False
    cbd.preload_available_cbd_kernels()
    assert load.call_count == 8
    cbd.torch.npu.is_current_stream_capturing = lambda: True
    for op, widths in cbd.loader.OPS.items():
        for width in widths:
            fn = cbd.lookup(op, width)
            fn.assert_called_once()
            args = fn.call_args.args
            if op == cbd.loader.KV_OP:
                assert args[0].shape == args[-1].shape == (1, 512)
                assert args[2].shape == args[3].shape == (1, 64)
                continue
            if op == cbd.loader.HC_OP:
                assert args[0].shape == (1, width)
                assert args[1].shape == args[8].shape == (1, 4, width)
                assert all(a.shape == (1, 8) and a.dtype == "fp32" for a in args[2:5])
                continue
            assert args[0].shape == (1, width if op == "rmsnorm_mxquant" else 2 * width)
            if op == "rmsnorm_mxquant":
                assert args[1].shape == (width,)
                assert args[2] == 1e-6
            else:
                assert args[1:4] == (7.0, 1.0, 0.0)
    cbd.clear_cbd_cache()
    cbd.loader.preload_all()
    assert cbd.lookup("rmsnorm_mxquant", 5120) is None
    assert load.call_count == 8
    cbd.loader.build.assert_not_called()


def test_extra_context_blocks_first_load(cbd, monkeypatch):
    del cbd.torch.npu.is_current_stream_capturing
    cbd.loader.is_forward_context_available = lambda: True
    ctx = NS(capturing=False, additional_kwargs={"capturing": True})
    cbd.loader.get_forward_context = lambda: ctx
    load = Mock(return_value=Mock())
    monkeypatch.setitem(sys.modules, "cannbot_dsl", NS(load=load))
    monkeypatch.setenv("VLLM_ASCEND_CBD_CLIPPED_SWIGLU", "0")
    cbd.loader._ready = lambda _: True
    cbd.loader.preload_all()
    assert cbd.lookup("rmsnorm_mxquant", 5120) is None
    load.assert_not_called()
    ctx.additional_kwargs["capturing"] = False
    cbd.loader.preload_all()
    assert load.call_count == 5
    ctx.additional_kwargs["capturing"] = True
    assert cbd.lookup("rmsnorm_mxquant", 5120) is load.return_value


def test_warmup_error_does_not_poison_recapture(cbd, monkeypatch):
    cbd.torch.npu.is_current_stream_capturing = lambda: False
    path = cbd.loader.artifact_path("rmsnorm_mxquant", 5120)
    cbd.loader._ready = lambda p: p == path
    fn = Mock()
    load = Mock(side_effect=[Mock(side_effect=RuntimeError("device load failure")), fn])
    monkeypatch.setitem(sys.modules, "cannbot_dsl", NS(load=load))
    cbd.preload_available_cbd_kernels()
    cbd.torch.npu.is_current_stream_capturing = lambda: True
    assert cbd.lookup("rmsnorm_mxquant", 5120) is None
    cbd.torch.npu.is_current_stream_capturing = lambda: False
    cbd.preload_available_cbd_kernels()
    fn.assert_called_once()


def test_transient_load_and_path_change(cbd, monkeypatch, tmp_path):
    cbd.torch.npu.is_current_stream_capturing = lambda: False
    first, second = Mock(), Mock()
    load = Mock(side_effect=[OSError("transient"), first, second])
    monkeypatch.setitem(sys.modules, "cannbot_dsl", NS(load=load))
    cbd.loader._ready = lambda _: True
    op = "rmsnorm_mxquant"
    assert cbd.lookup(op, 5120) is None
    assert cbd.lookup(op, 5120) is first
    assert cbd.lookup(op, 5120) is first
    cbd.loader.artifact_path = lambda *_: tmp_path / "rmsnorm_mxquant_bf16_h5120_a5_deadbeef.so"
    assert cbd.lookup(op, 5120) is second
    assert load.call_count == 3


@pytest.mark.parametrize("probe", [True, False])
def test_capture_cannot_lazy_compile(cbd, monkeypatch, probe):
    monkeypatch.setenv("VLLM_ASCEND_CBD_ALLOW_LAZY_COMPILE", "1")
    cbd.torch.npu.is_current_stream_capturing = lambda: probe
    cbd.loader.is_forward_context_available = lambda: True
    cbd.loader.get_forward_context = lambda: NS(capturing=not probe)
    cbd.loader.build = Mock()
    assert cbd.lookup("rmsnorm_mxquant", 5120) is None
    cbd.loader.build.assert_not_called()


def test_artifact_identity(cbd, monkeypatch, tmp_path):
    loader = cbd.loader
    paths = {loader.artifact_path(op, h) for op, widths in loader.OPS.items() for h in widths}
    assert len(paths) == 8
    assert all(re.search(r"_[a-f0-9]{8}\.so$", path.name) for path in paths)
    monkeypatch.setattr(loader, "__file__", str(tmp_path / "loader.py"))
    for name in ("simd.py", "rmsnorm_mxquant.py"):
        (tmp_path / name).write_bytes((CBD / name).read_bytes())
    cbd.clear_cbd_cache()
    original = loader.artifact_path("rmsnorm_mxquant", 1280)
    assert original in paths
    (tmp_path / "simd.py").write_text("changed")
    cbd.clear_cbd_cache()
    assert loader.artifact_path("rmsnorm_mxquant", 1280) not in paths


def test_publish_after_validation_only(cbd, monkeypatch):
    loader = cbd.loader
    path = loader.artifact_path("rmsnorm_mxquant", 5120)
    monkeypatch.setitem(sys.modules, "fcntl", NS(flock=Mock(), LOCK_EX=2))
    monkeypatch.setitem(sys.modules, "cannbot_dsl", NS(load=lambda p: Path(p).read_bytes()))

    def save(p):
        assert Path(p) != path
        Path(p).write_bytes(b"candidate")
        loader._meta(p).write_text("{}")

    compiler = Mock(return_value=NS(save=save))
    monkeypatch.setitem(sys.modules, "_test_cbd.rmsnorm_mxquant", NS(compile_op=compiler))
    with pytest.raises(AssertionError):
        loader.build("rmsnorm_mxquant", 5120, Mock(side_effect=AssertionError("mismatch")))
    assert not path.exists() and not loader._meta(path).exists()
    assert loader.build("rmsnorm_mxquant", 5120, Mock()) == b"candidate"
    assert loader._ready(path)
    compiler.reset_mock()
    assert loader.build("rmsnorm_mxquant", 5120, Mock()) == b"candidate"
    compiler.assert_not_called()
    loader._meta(path).unlink()
    with pytest.raises(FileExistsError):
        loader.build("rmsnorm_mxquant", 5120, Mock())
    assert path.read_bytes() == b"candidate"


def linear():
    return NS(quant_method=NS(quant_method=NS(accepts_cbd_mx=True)))


@pytest.mark.parametrize("width", [5120, 1280, 1536, 512])
def test_norm_pair_and_fallback(cbd, monkeypatch, width):
    x = Tensor((7, width))
    norm = Mock(weight=Tensor((width,)), variance_epsilon=1e-6, bias_loaded=False)
    a, b = linear(), linear()
    fn = Mock()
    cbd.lookup = Mock(return_value=fn)
    cbd.rmsnorm_mxquant = NS()  # Compiler submodule imported during build.
    y, (q, scale) = cbd.norm_input(norm, x, a, b)
    fn.assert_called_once_with(x, norm.weight, 1e-6, y, q, scale)
    assert y.shape == q.shape == x.shape and scale.shape == (7, width // 64, 2)
    assert (y.dtype, q.dtype, scale.dtype) == ("bf16", "fp8", "byte")
    norm.assert_not_called()
    for invalid in (NS(tp_size=2), NS(mxfp8_tp_padding=(0, 16)), NS(quant_method=None)):
        b = linear()
        vars(b).update(vars(invalid))
        assert cbd.norm_input(norm, x, a, b) == (norm.return_value, None)
    monkeypatch.setenv("VLLM_ASCEND_CBD_RMSNORM_MXQUANT", "0")
    assert cbd.norm_input(norm, x, a) == (norm.return_value, None)
    assert fn.call_count == 1


def method(path, cls, name, **bindings):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    (owner,) = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls]
    (fn,) = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name]
    fn.decorator_list = []
    exec(compile(ast.Module([fn], []), path, "exec"), bindings)
    return bindings[name]


def test_clipped_down_linear_consumes_pair(cbd):
    x = Tensor((43, 4608))
    act = Mock(swiglu_limit=10.0, alpha=1.0, beta=0.0)
    down = Mock(return_value=("result", None))
    down.quant_method = linear().quant_method
    down.tp_size = 1
    down.mxfp8_tp_padding = (0, 0)
    del down.lora_a_stacked
    mlp = NS(gate_up_proj=lambda _: (x, None), act_fn=act, down_proj=down)
    fn = Mock()
    cbd.lookup = Mock(return_value=fn)
    forward = method("models/deepseek_v41/model.py", "DeepseekV41MLP", "forward", cbd=cbd)
    assert forward(mlp, None) == "result"
    q, scale = down.call_args.args[0]
    fn.assert_called_once_with(x, 10.0, 1.0, 0.0, q, scale)
    assert q.shape == (43, 2304) and scale.shape == (43, 36, 2)
    act.assert_not_called()
    down.quant_method.quant_method.accepts_cbd_mx = False
    forward(mlp, None)
    act.assert_called_once_with(x)
    down.assert_called_with(act.return_value)


@pytest.mark.parametrize("recipe", ["A8_MXFP_FUSED", "W8A8_MXFP_LINEAR"])
def test_shared_pair_only_for_unchanged_rows(cbd, recipe):
    paths = NS(A8_MXFP_FUSED="A8_MXFP_FUSED", W8A8_MXFP_LINEAR="W8A8_MXFP_LINEAR", A8_INT_FUSED="int")
    prepare = method(
        "ops/fused_moe/shared_experts.py",
        "AscendSharedExperts",
        "_prepare_gate_up_input",
        cbd=cbd,
        SharedExpertMLPPath=paths,
        has_lora=lambda _: False,
        torch=cbd.torch,
        torch_npu=NS(npu_dynamic_mx_quant=lambda *a, **kw: "stock"),
        PreparedSharedExpertInput=object,
        LinearInput=object,
    )
    worker = NS(
        _select_mlp_path=lambda: recipe,
        layer=NS(gate_up_proj=linear()),
        lora_context=None,
        _prepare_linear_input_for_overlap=lambda *args: "stock",
    )
    x = Tensor((16, 5120))
    prepared = NS(shared_mx=(object(), object()), hidden_states=x)
    assert prepare(worker, x, prepared) is prepared.shared_mx
    assert prepare(worker, Tensor(x.shape), prepared) == "stock"


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("fused_index", [False, True])
def test_attention_prefix_and_q_norm(cbd, overlap, fused_index):
    """Both paths must slice q/scale together and preserve BF16 for an unfused indexer."""
    cv = NS(cv_wq_a=Mock(), cv_wkv=Mock(), cv_wq_b=Mock())
    for projection in vars(cv).values():
        projection._has_communication = False
        projection._is_mxfp8_dynamic = True
    attn = NS(
        dsa_attn=NS(dsa_attn=NS(impl=cv)),
        rotary_emb=NS(layername="test"),
        indexer=NS(fused_prologue_qw=object() if fused_index else None),
        wq_a=Mock(bias=None),
        wkv=Mock(bias=None),
        wq_b=Mock(bias=None),
        kv_norm=Mock(),
        q_norm=Mock(),
        head_dim=512,
    )
    worker = Mock(multistream_dsv4_dsa_overlap=overlap, role=NS(is_index_source=True))
    worker._write_swa_cache_on_main_stream.return_value = True
    qr = Tensor((7, 1280))
    pair = (Tensor(qr.shape, "fp8"), Tensor((7, 20, 2), "byte"))
    cbd.norm_input = Mock(return_value=(qr, pair))
    main, aux = Mock(), Mock()
    cbd.torch.npu.current_stream = lambda: main

    def load(name):
        return method(
            "attention/dsa_v41.py",
            "AscendDSAV41Impl",
            name,
            torch=cbd.torch,
            cbd=cbd,
            Callable=Callable,
            dsv4_dsa_overlap_stream=lambda: aux,
            npu_stream_switch=lambda _: nullcontext(),
        )

    worker._multistream_qkv = load("_multistream_qkv").__get__(worker)
    metadata = NS(swa=NS(num_actual_tokens=7), rope=lambda *_: (None, None))
    full = (Tensor((16, 5120), "fp8"), Tensor((16, 80, 2), "byte"))
    load("_preprocess")(worker, attn, Tensor((16, 5120)), metadata, metadata, packed_input=full)
    if overlap:
        used = cv.cv_wq_a.matmul.call_args.args
        cv.cv_wkv.matmul.assert_called_once_with(*used, bias=None)
        main.wait_stream.assert_called_once_with(aux)
    else:
        used = attn.wq_a.call_args.args[0]
        assert worker._project_kv.call_args.args[1] is used
    assert [t.shape for t in used] == [(7, 5120), (7, 80, 2)]
    for projection in vars(cv).values():
        projection.quantize.assert_not_called()
    if overlap or fused_index:
        cv.cv_wq_b.matmul.assert_called_once_with(*pair, bias=None)
    else:
        attn.wq_b.assert_called_once_with(pair)
    assert worker._prepare_indexer_inputs.call_args.args[2] == (pair if fused_index else qr)


@pytest.mark.parametrize("group,alg,expected", [(32, 0, True), (32, 1, False), (64, 0, False)])
def test_ds_scheme_eligibility(cbd, group, alg, expected):
    accepts = method("quantization/methods/w8a8/w8a8_mxfp8.py", "AscendW8A8MXFP8DynamicLinearMethod", "accepts_cbd_mx")
    scheme = NS(quant_method="fp8", group_size=group, dynamic_mx_quant_scale_alg=alg)
    scheme.accepts_cbd_mx = accepts(scheme)
    assert cbd.accepts_mx(NS(quant_method=scheme)) is expected
    assert cbd.accepts_mx(NS(quant_method=NS(quant_method=scheme))) is expected


def test_benchmark_times_replays_only():
    path = ROOT.parent / "tests/dsv41/a5_smokes/build_verify_stage2_cbd.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    (fn,) = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "time_us"]
    npu = Mock()
    npu.stream.return_value = nullcontext()
    npu.graph.return_value = nullcontext()
    start, end = Mock(), Mock()
    start.elapsed_time.return_value = 4.0
    npu.Event.side_effect = [start, end]
    bindings = {"torch": NS(npu=npu)}
    exec(compile(ast.Module([fn], []), str(path), "exec"), bindings)
    call = Mock()
    assert bindings["time_us"](call, 100, 20) == 2.0
    assert call.call_count == 110
    assert npu.NPUGraph.return_value.replay.call_count == 21
    end.synchronize.assert_called_once()


def test_hc_mask_fallback_and_mx_outputs(cbd, monkeypatch):
    x = Tensor((16, 5120))
    r = Tensor((16, 4, 5120))
    mixes = NS(pre=Tensor((16, 4), "fp32"), post=Tensor((16, 4), "fp32"), comb=Tensor((16, 4, 4), "fp32"))
    norm = NS(weight=Tensor((5120,)), variance_epsilon=1e-6)
    fn = Mock()
    cbd.lookup = Mock(return_value=fn)
    mask = Tensor((16,), "bool")
    assert cbd.hc_post_norm(x, r, mixes, norm, mask) is None
    monkeypatch.setenv("VLLM_ASCEND_CBD_HC_POST_NORM", "1")
    out = cbd.hc_post_norm(x, r, mixes, norm, mask)
    assert [v.shape for v in out] == [(16, 4, 5120), (16, 5120), (16, 5120), (16, 80, 2)]
    pre, post, flags = fn.call_args.args[2:5]
    assert pre.shape == post.shape == (8, 8)
    assert flags.shape == (16, 8) and flags.dtype == "fp32"
    assert cbd.hc_post_norm(x, r, mixes, norm, Tensor((15,), "bool")) is None
    cbd.torch.npu.is_current_stream_capturing = lambda: False
    assert cbd.hc_post_norm(x, r, mixes, norm) is None
    monkeypatch.setenv("VLLM_ASCEND_CBD_EAGER", "1")
    assert cbd.hc_post_norm(x, r, mixes, norm) is not None
    monkeypatch.setenv("VLLM_ASCEND_CBD_HC_POST_NORM", "0")
    assert cbd.hc_post_norm(x, r, mixes, norm) is None
    assert fn.call_count == 2


@pytest.fixture
def real_torch():
    # Resolve before the isolated CBD fixture installs its hardware-free stubs.
    return pytest.importorskip("torch")


def test_rms_parameter_storage(real_torch, cbd, monkeypatch):
    torch = real_torch
    monkeypatch.setitem(sys.modules, "torch", torch)
    cbd.torch = torch
    cbd._supported = lambda _: True
    fn = Mock()
    cbd.lookup = Mock(return_value=fn)
    weight = torch.nn.Parameter(torch.zeros(512, dtype=torch.bfloat16))
    x = torch.zeros(1, 512, dtype=torch.bfloat16)
    assert cbd._as_base_tensor(x) is x
    with torch.inference_mode():
        cbd.rmsnorm_mxquant(x, weight, 1e-6)
    arg = fn.call_args.args[1]
    assert type(arg) is torch.Tensor
    assert arg.data_ptr() == weight.data_ptr()


def test_provider_normalizes_all_tensor_slots(cbd):
    class Subclass(Tensor):
        def as_subclass(self, cls):
            view = cls(self.shape, self.dtype)
            view.storage = self
            return view

    x, weight, out = (Subclass((4,)) for _ in range(3))
    fn = Mock()
    cbd._invoke(fn, x, weight, 1e-6, out)
    a, b, eps, y = fn.call_args.args
    assert all(type(arg) is Tensor for arg in (a, b, y))
    assert (a.storage, b.storage, eps, y.storage) == (x, weight, 1e-6, out)


def test_kv_wrapper_contract(cbd, monkeypatch):
    x = Tensor((16, 512))
    norm = NS(weight=Tensor((512,)), variance_epsilon=1e-6)
    rope = Tensor((16, 1, 1, 64), "fp32")
    fn = Mock()
    cbd.lookup = Mock(return_value=fn)
    assert cbd.kv_norm_rope(x, norm, rope, rope).shape == x.shape
    assert fn.call_args.args[2].shape == fn.call_args.args[3].shape == (16, 64)
    for bad in (Tensor((16, 64)), Tensor((15, 64), "fp32"), Tensor((16, 64), "fp32", contiguous=False)):
        assert cbd.kv_norm_rope(x, norm, bad, rope) is None
    norm.bias_loaded = True
    assert cbd.kv_norm_rope(x, norm, rope, rope) is None
    norm.bias_loaded = False
    cbd.torch.npu.is_current_stream_capturing = lambda: False
    assert cbd.kv_norm_rope(x, norm, rope, rope) is None
    monkeypatch.setenv("VLLM_ASCEND_CBD_EAGER", "1")
    assert cbd.kv_norm_rope(x, norm, rope, rope) is not None
    monkeypatch.setenv("VLLM_ASCEND_CBD_KV_NORM_ROPE", "0")
    assert cbd.kv_norm_rope(x, norm, rope, rope) is None
    assert fn.call_count == 2
