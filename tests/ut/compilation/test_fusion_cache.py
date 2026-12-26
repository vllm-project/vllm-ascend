# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from unittest.mock import patch

import pytest
import torch
from torch._dynamo.utils import counters

from vllm_ascend.compilation.fusion_cache import compile_cached_fusion


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    torch._dynamo.reset()
    yield tmp_path
    torch._dynamo.reset()


def test_cache_preserves_mutation_aliases_and_dynamic_shapes(isolated_cache):
    compilations = []

    def inner(graph, inputs):
        compilations.append(graph)
        return graph

    def backend(graph, inputs):
        return compile_cached_fusion(graph, inputs, inner)

    def model(x, y):
        x.add_(y)
        return x, x.view(-1), x.sin()

    hits_before = counters["aot_autograd"]["autograd_cache_hit"]
    for _ in range(2):
        torch._dynamo.reset()
        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=True)
        for rows in (2, 5):
            x, y = torch.randn(rows, 3), torch.randn(rows, 3)
            expected = x + y
            with torch.no_grad():
                mutated, view, sine = compiled(x, y)
            torch.testing.assert_close(x, expected)
            torch.testing.assert_close(mutated, expected)
            torch.testing.assert_close(view, expected.reshape(-1))
            torch.testing.assert_close(sine, expected.sin())
            assert mutated.data_ptr() == x.data_ptr()
            assert view.data_ptr() == x.data_ptr()
    assert len(compilations) == 1
    assert counters["aot_autograd"]["autograd_cache_hit"] > hits_before


def test_serialization_failure_falls_back_to_uncached_graph(isolated_cache):
    def model(x):
        return x.cos() + 1

    def backend(graph, inputs):
        return compile_cached_fusion(graph, inputs, lambda graph, inputs: graph)

    with patch("vllm_ascend.compilation.fusion_cache.GraphPickler.dumps", side_effect=TypeError("unsupported")):
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        x = torch.randn(3, 4)
        with torch.no_grad():
            torch.testing.assert_close(compiled(x), model(x))


def test_propagated_serialization_failure_disables_aot_cache(isolated_cache):
    from torch._dynamo.backends.common import aot_autograd

    from vllm_ascend.compilation.fusion_cache import FusionCacheSerializationError

    module = torch.fx.symbolic_trace(lambda x: (x.cos() + 1,))
    cache_modes = []

    def inner(graph, inputs):
        cache_modes.append(
            (torch._functorch.config.enable_autograd_cache, torch._functorch.config.enable_remote_autograd_cache)
        )
        return graph

    # PyTorch may swallow persistence errors internally. Explicitly exercise
    # the fallback for errors that propagate out of the cached compiler.
    def fail_serialization(graph, inputs):
        raise FusionCacheSerializationError("unsupported")

    value = torch.randn(3, 4)
    with (
        torch._functorch.config.patch(enable_autograd_cache=True, enable_remote_autograd_cache=True),
        patch(
            "vllm_ascend.compilation.fusion_cache.aot_autograd",
            side_effect=[fail_serialization, aot_autograd(fw_compiler=inner)],
        ),
    ):
        with torch.no_grad():
            compiled = compile_cached_fusion(module, [value], inner)
            torch.testing.assert_close(compiled(value), module(value))
        assert torch._functorch.config.enable_autograd_cache
        assert torch._functorch.config.enable_remote_autograd_cache
    assert cache_modes == [(False, False)]


def test_triton_bypass_disables_aot_cache(isolated_cache):
    def triton_kernel_wrapper_probe(x):
        return x.sin()

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output((graph.call_function(triton_kernel_wrapper_probe, (x,)),))
    module = torch.fx.GraphModule({}, graph)
    cache_modes = []

    def inner(graph, inputs):
        cache_modes.append(
            (torch._functorch.config.enable_autograd_cache, torch._functorch.config.enable_remote_autograd_cache)
        )
        return graph

    value = torch.randn(2, 3)
    with torch._functorch.config.patch(enable_autograd_cache=True, enable_remote_autograd_cache=True):
        with torch.no_grad():
            compiled = compile_cached_fusion(module, [value], inner)
            torch.testing.assert_close(compiled(value), module(value))
        assert torch._functorch.config.enable_autograd_cache
        assert torch._functorch.config.enable_remote_autograd_cache
    assert cache_modes == [(False, False)]
    assert not list(isolated_cache.rglob("*"))


def test_corrupted_cache_recompiles(isolated_cache):
    compilations = []

    def inner(graph, inputs):
        compilations.append(graph)
        return graph

    def backend(graph, inputs):
        return compile_cached_fusion(graph, inputs, inner)

    def model(x):
        return x.cos() + 2

    x = torch.randn(3, 4)
    with torch.no_grad():
        torch.testing.assert_close(torch.compile(model, backend=backend)(x), model(x))
    entries = list((isolated_cache / "aotautograd").glob("*/*"))
    assert entries
    for entry in entries:
        if entry.is_file():
            entry.write_bytes(b"invalid cache entry")
    torch._dynamo.reset()
    with torch.no_grad():
        torch.testing.assert_close(torch.compile(model, backend=backend)(x), model(x))
    assert len(compilations) == 2


@pytest.mark.parametrize("disable_cache,sequence_parallel", [(True, False), (False, True), (False, False)])
def test_cache_respects_disable_and_sequence_parallel(isolated_cache, disable_cache, sequence_parallel):
    from types import SimpleNamespace

    from vllm.config.utils import Range

    from vllm_ascend.compilation.compiler_interface import AscendCompiler
    from vllm_ascend.utils import COMPILATION_PASS_KEY

    graph = torch.fx.symbolic_trace(lambda x: (x.sin(),))
    compiler = AscendCompiler()
    # No legacy fuse_gemm_comms attribute: follow enable_sp.
    compiler.vllm_config = SimpleNamespace()
    config = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=False))
    with (
        patch("vllm_ascend.compilation.compiler_interface.get_ascend_config", return_value=config),
        patch("vllm_ascend.compilation.compiler_interface.enable_sp", return_value=sequence_parallel),
        patch(
            "vllm_ascend.compilation.compiler_interface.compile_cached_fusion", wraps=compile_cached_fusion
        ) as cached,
    ):
        compiler.initialize_cache(str(isolated_cache), disable_cache=disable_cache)
        x = torch.randn(2, 3)
        with torch.no_grad():
            result, handle = compiler.compile(graph, [x], {COMPILATION_PASS_KEY: lambda gm: gm}, Range(1, 8))
            assert result is not None
            torch.testing.assert_close(result(x), graph(x))
    assert handle is None
    assert cached.call_count == int(not disable_cache and not sequence_parallel)
    if disable_cache or sequence_parallel:
        assert not list(isolated_cache.rglob("*"))


@pytest.mark.parametrize(
    "relative",
    [
        "graph_fusion_pass_manager.py",
        "passes/base_pattern.py",
        "passes/norm_quant_fusion_pass.py",
        "passes/qknorm_rope_fusion_pass.py",
        "passes/muls_add_pass.py",
        "passes/mm_reduce_scatter_fusion_pass.py",
        "passes/utils/npugraph_ex_utils_check.py",
        "../ops/triton/linearnorm/split_qkv_rmsnorm_rope_vnorm.py",
    ],
)
def test_fusion_dependency_changes_invalidate_compile_factors(tmp_path, monkeypatch, relative):
    import shutil
    from pathlib import Path
    from types import SimpleNamespace

    import torch_npu

    import vllm_ascend.compilation.compiler_interface as interface
    from vllm_ascend.ascend_config import AscendCompilationConfig

    source = Path(interface.__file__).parent
    copied = tmp_path / "compilation"
    copied.mkdir()
    for name in interface.FUSION_CACHE_SOURCE_FILES:
        target = copied / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    # Copy the exercised dependency even if a regressed allowlist omits it.
    dependency = copied / relative
    dependency.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / relative, dependency)
    monkeypatch.setattr(interface, "__file__", str(copied / "compiler_interface.py"))
    monkeypatch.setattr(
        interface,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=AscendCompilationConfig(enable_npugraph_ex=False)),
    )
    monkeypatch.setattr(interface, "get_current_hardware_profile", lambda: SimpleNamespace(capabilities=[]))
    monkeypatch.setattr(torch_npu, "__version__", "test-version", raising=False)
    compiler = interface.AscendCompiler()
    before = compiler.compile_factors(None)
    (copied / "unrelated.py").write_text("UNRELATED = True\n")
    assert compiler.compile_factors(None) == before
    path = copied / relative
    path.write_text(path.read_text() + "\n# Changed fusion implementation\n")
    assert compiler.compile_factors(None) != before


def test_npugraph_compile_factors_does_not_read_fusion_sources(monkeypatch):
    from types import SimpleNamespace

    import torch_npu

    import vllm_ascend.compilation.compiler_interface as interface

    monkeypatch.setattr(torch_npu, "__version__", "test-version", raising=False)
    config = SimpleNamespace(enable_npugraph_ex=True, enable_static_kernel=False, enable_super_kernel=False)
    monkeypatch.setattr(interface, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=config))
    with patch.object(interface.Path, "read_bytes", side_effect=AssertionError("unrelated fusion source")):
        assert interface.AscendCompiler().compile_factors(None)
