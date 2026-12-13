# SPDX-License-Identifier: Apache-2.0
"""UT for the npugraph_ex read-side artifact arity guard (#24783).

The guard only parses the saved artifact source; it never imports torch_npu
private modules. The load()-level tests stub `npugraph_ex.npu_fx_compiler`
and `npugraph_ex_compile` so they run without an NPU.
"""

import sys
import types
from typing import Any

import pytest
import regex

import vllm_ascend.compilation.compiler_interface as ci

# Structurally faithful sample of a real npugraph_ex artifact: the entry
# `kernel(*args, **kwargs)` unpacks the positional inputs *inside* a
# `global` + `if _is_first_run:` guard. (This is exactly what the previous
# parser failed to recognize.)
REAL_ARTIFACT = """
def forward(*args, node_info=[], is_capturing: bool = False):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1 = args
    return (arg0_1, arg9_1)

_is_first_run = True
def kernel(*args, **kwargs):
    global _is_first_run
    if _is_first_run:
        _is_first_run = False
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1 = args
        assert_size_stride(args[0], (3, 16, 256), (4096, 256, 1))
    return acl_graph(*args, **kwargs)
"""


def _poison(source, n):
    names = ", ".join(f"arg{i}_1" for i in range(n))
    return regex.sub(r"arg0_1(?:, arg\d+_1)+ = args", names + " = args", source)


@pytest.mark.parametrize(
    "source,expected",
    [
        (REAL_ARTIFACT, 10),
        (_poison(REAL_ARTIFACT, 8), 8),
        (_poison(REAL_ARTIFACT, 13), 13),
    ],
)
def test_cached_kernel_arity_real_structures(source, expected):
    assert ci._cached_kernel_arity(source) == expected


def test_forward_fallback_when_kernel_is_ambiguous():
    source = """
def forward(*args, node_info=[], is_capturing: bool = False):
    a, b, c, d, e = args
    return (a, b, c, d, e)

def kernel(*args, **kwargs):
    x, y = args
    p, q, r = args
    return x
"""
    # kernel declares two different widths -> ambiguous -> None; forward wins.
    assert ci._cached_kernel_arity(source) == 5


def test_ambiguous_kernel_only_returns_none():
    source = """
def kernel(*args, **kwargs):
    a, b = args
    x, y, z = args
    return a
"""
    assert ci._cached_kernel_arity(source) is None


def test_single_name_and_starred_unpack_are_not_matched():
    assert ci._cached_kernel_arity("def kernel(*args):\n    only = args\n    return only\n") is None
    assert ci._cached_kernel_arity("def kernel(*args):\n    a, *rest = args\n    return a\n") is None


def test_garbage_returns_none():
    assert ci._cached_kernel_arity("def foo(:\n") is None


class _Sentinel:
    def __init__(self, code):
        self.code = code

    def __call__(self, *args, **kwargs):
        return "REPLAYED"


@pytest.fixture
def fake_npugraph(monkeypatch):
    state: dict[str, Any] = {"replay": 0, "recompile": []}
    mod = types.ModuleType("npugraph_ex.npu_fx_compiler")

    class _CompiledFxArtifacts:
        version = "0.1"

        def __init__(self):
            self.py_code = None

    class _CompiledFxGraph:
        @classmethod
        def load_artifacts(cls, artifacts):
            state["replay"] += 1
            return _Sentinel(artifacts.py_code)

    mod.__dict__["_CompiledFxArtifacts"] = _CompiledFxArtifacts
    mod.__dict__["_CompiledFxGraph"] = _CompiledFxGraph
    parent = sys.modules.get("npugraph_ex") or types.ModuleType("npugraph_ex")
    parent.__dict__["npu_fx_compiler"] = mod
    monkeypatch.setitem(sys.modules, "npugraph_ex", parent)
    monkeypatch.setitem(sys.modules, "npugraph_ex.npu_fx_compiler", mod)
    return state


@pytest.fixture
def compiler(monkeypatch, tmp_path, fake_npugraph):
    def fake_compile(*args, **kwargs):
        fake_npugraph["recompile"].append(len(args[1]))
        return (lambda *a, **k: "RECOMPILED", ("k", None))

    monkeypatch.setattr(ci, "npugraph_ex_compile", fake_compile)
    monkeypatch.setattr(ci, "graph_returns_tuple", lambda graph: True)
    monkeypatch.setattr(
        ci,
        "get_ascend_config",
        lambda: types.SimpleNamespace(ascend_compilation_config=object()),
    )
    comp = ci.AscendCompiler()
    comp.cache_dir = str(tmp_path)
    comp.vllm_config = object()
    return comp


def test_load_rejects_mismatched_and_recompiles(compiler, tmp_path, fake_npugraph):
    bad = tmp_path / "artifact_bad"
    bad.write_text(_poison(REAL_ARTIFACT, 8), encoding="utf-8")
    result = compiler.load(("artifact_bad", str(bad)), object(), [None] * 10, 0, None)
    assert result(*[]) == "RECOMPILED"
    assert fake_npugraph["replay"] == 0
    assert fake_npugraph["recompile"] == [10]


@pytest.mark.parametrize("signature", ["arg0_1, = args", "arg0_1,\t=  args"])
def test_load_replays_single_argument_signatures(compiler, tmp_path, fake_npugraph, signature):
    path = tmp_path / "artifact_single"
    path.write_text(f"def kernel(*args):\n    {signature}\n", encoding="utf-8")
    result = compiler.load(("artifact_single", str(path)), object(), [None], 0, None)
    assert result(*[]) == "REPLAYED"
    assert fake_npugraph["replay"] == 1


def test_load_replays_matching_artifact(compiler, tmp_path, fake_npugraph):
    good = tmp_path / "artifact_good"
    good.write_text(REAL_ARTIFACT, encoding="utf-8")
    result = compiler.load(("artifact_good", str(good)), object(), [None] * 10, 0, None)
    assert result(*[]) == "REPLAYED"
    assert fake_npugraph["replay"] == 1


def test_load_recovers_missing_path_from_cache_dir(compiler, tmp_path, fake_npugraph):
    # cache_dir == tmp_path; the artifact sits at cache_dir/key.
    (tmp_path / "artifact_good").write_text(REAL_ARTIFACT, encoding="utf-8")
    result = compiler.load(("artifact_good", None), object(), [None] * 10, 0, None)
    assert result(*[]) == "REPLAYED"
    assert fake_npugraph["replay"] == 1
