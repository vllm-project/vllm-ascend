# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU tests for NoPE-512 dispatch and graph readiness."""

import ast
import cProfile
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.attention import sfa_nope512_a3 as mod

_ROOT = Path(__file__).resolve().parents[3]
_NPU = SimpleNamespace(type="npu", index=0)


@pytest.fixture(autouse=True)
def isolate_ready_ops(monkeypatch):
    monkeypatch.setattr(mod, "_READY_OPS", {})
    monkeypatch.setattr(mod.torch.compiler, "is_compiling", lambda: False)


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("0", False), ("1", True)])
def test_flag(value, expected, monkeypatch):
    if value is None:
        monkeypatch.delenv("VLLM_ASCEND_SFA_NOPE512", raising=False)
    else:
        monkeypatch.setenv("VLLM_ASCEND_SFA_NOPE512", value)
    assert envs.VLLM_ASCEND_SFA_NOPE512 is expected


def test_disabled_init_does_not_import_or_bind_fast_paths(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_SFA_NOPE512", "0")
    targets = (
        "vllm_ascend/attention/sfa_v1.py",
        "vllm_ascend/device/device_op.py",
        "vllm_ascend/worker/worker.py",
    )
    for target in targets:
        tree = ast.parse((_ROOT / target).read_text(encoding="utf-8"))
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "VLLM_ASCEND_SFA_NOPE512":
                owner = parents[node]
                while not isinstance(owner, ast.FunctionDef):
                    owner = parents[owner]
                assert owner.name in {"__init__", "_init_device"}
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.endswith(("sfa_nope512_a3", "glm53_nope_cache_store"))
            ):
                guard = parents[node]
                assert isinstance(guard, ast.If)
                assert "VLLM_ASCEND_SFA_NOPE512" in ast.unparse(guard.test)
                guard = ast.Module(body=[guard], type_ignores=[])
                impl = SimpleNamespace(
                    enable_sparse_sfa_c8=True, enable_sparse_sfa_turboquant=False, qk_rope_head_dim=0
                )
                # No import machinery is available when running the real selection guard.
                exec(
                    compile(guard, target, "exec"),
                    {"__builtins__": {}, "self": impl, "ascend_envs": envs, "envs_ascend": envs},
                )
                assert not hasattr(impl, "_call_sfa_kernel")
                assert not hasattr(impl, "_store_parallel_kv")


def test_capture_probe_fails_closed(monkeypatch):
    monkeypatch.setattr(mod, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(mod.torch_npu.npu, "is_current_stream_capturing", Mock(side_effect=RuntimeError), raising=False)
    assert mod._is_stream_capturing()


def test_preload_off_skips_library_load(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_SFA_NOPE512", "0")
    load = Mock()
    monkeypatch.setattr(mod.torch.ops, "load_library", load)
    assert not mod.preload_sfa_nope512_a3(_NPU)
    load.assert_not_called()


@pytest.mark.parametrize(
    ("soc", "capture", "registered", "warm", "ready"),
    [
        (250, False, True, True, True),
        (256, False, True, True, True),
        (220, False, True, True, False),
        (999, False, True, True, False),
        (250, True, True, True, False),
        (250, False, False, True, False),
        (250, False, True, False, False),
    ],
)
def test_preload(soc, capture, registered, warm, ready, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_SFA_NOPE512", "1")
    forward = Mock()
    warmup = Mock(return_value=warm)
    soc_probe = Mock(return_value=soc)
    fake_npu = SimpleNamespace(device=lambda _: nullcontext(), get_soc_version=soc_probe)
    ops = SimpleNamespace(
        glm5next_sfa_nope512_forward=forward,
        glm5next_sfa_nope512_warmup_device=warmup,
    )
    capture_probe = Mock(return_value=capture)
    monkeypatch.setattr(mod, "_is_stream_capturing", capture_probe)
    monkeypatch.setattr(mod, "enable_custom_op", lambda: True)
    monkeypatch.setattr(mod.torch_npu, "npu", fake_npu)
    namespace = SimpleNamespace(_C_ascend=SimpleNamespace())

    def load_library(path):
        assert Path(path).name == "libglm5next_sfa_nope512_ops.so"
        if not registered:
            raise OSError("missing optional library")
        namespace._C_ascend = ops

    namespace.load_library = Mock(side_effect=load_library)
    monkeypatch.setattr(mod.torch, "ops", namespace)

    assert mod.preload_sfa_nope512_a3(_NPU) is ready
    capture_probe.assert_called_once()
    assert bool(mod._READY_OPS) is ready
    assert namespace.load_library.call_count == (capture is False and soc in (250, 256))
    if capture is not False:
        soc_probe.assert_not_called()
    if not registered or capture is not False or soc in (220, 999):
        warmup.assert_not_called()
    if ready:
        assert mod.preload_sfa_nope512_a3(_NPU)
        warmup.assert_called_once_with(0)
        capture_probe.assert_called_once()


@pytest.mark.parametrize(
    ("device", "ready", "compiling"),
    [(_NPU, False, False), (_NPU, True, True), (SimpleNamespace(type="cpu", index=None), True, False)],
)
def test_forward_skips_unready_or_ineligible_device(device, ready, compiling, monkeypatch):
    op = Mock()
    if ready:
        mod._READY_OPS[0] = op
    monkeypatch.setattr(mod.torch.compiler, "is_compiling", lambda: compiling)
    assert mod.try_sfa_nope512_a3(SimpleNamespace(device=device), *range(7)) is None
    op.assert_not_called()


def test_enabled_dispatch_uses_native_result_or_stock_fallback(monkeypatch):
    native_result = object()
    native = Mock(side_effect=[native_result, None])
    mod._READY_OPS[0] = native
    stock = Mock(return_value="stock")
    run = mod._execute_sfa
    query = SimpleNamespace(device=_NPU)
    impl = SimpleNamespace(scale=0.125)
    rope = SimpleNamespace(shape=(1, 16, 0))
    kv, indices, page_table, seq_q, seq_kv = (object() for _ in range(5))
    metadata = SimpleNamespace(block_table=page_table)
    args = (stock, impl, query, rope, (kv,), indices, metadata, seq_q, seq_kv)
    # Once ready, graph capture can dispatch without refreshing hardware or registration.
    monkeypatch.setattr(mod, "_is_stream_capturing", Mock(side_effect=AssertionError))
    assert run(*args) is native_result
    native.assert_called_once_with(query, kv, indices, page_table, seq_q, seq_kv, 0.125, 3)
    stock.assert_not_called()
    assert run(*args, block_table=page_table) == "stock"
    assert run(*args, return_lse=True) == "stock"
    assert native.call_count == 2
    assert stock.call_count == 2


def test_bind_only_replaces_eligible_stock_callables(monkeypatch):
    from vllm_ascend.attention import glm53_nope_cache_store

    stock = Mock()

    class Layer:
        def _store_parallel_kv(self, *args):
            return stock(*args)

    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.sfa_v1", SimpleNamespace(AscendSFAImpl=Layer))
    layer = Layer()
    layer.sfa_qsfa_tile_size = 128
    layer._call_sfa_kernel = Mock()
    dispatch = layer._call_sfa_kernel
    mod.bind_sfa_nope512_a3(layer)
    assert layer._call_sfa_kernel is dispatch
    assert "_store_parallel_kv" not in vars(layer)

    mod._READY_OPS[0] = Mock()
    store = Mock(side_effect=[True, False])
    monkeypatch.setattr(glm53_nope_cache_store, "try_store_nope_packed_c8", store)
    layer.sfa_qsfa_tile_size = 256
    mod.bind_sfa_nope512_a3(layer)
    assert layer._call_sfa_kernel is dispatch
    assert "_store_parallel_kv" not in vars(layer)

    layer.sfa_qsfa_tile_size = 128
    mod.bind_sfa_nope512_a3(layer)
    key = SimpleNamespace(device=_NPU)
    scales, cache, slots = object(), object(), object()
    rope = object()
    args = (rope, key, scales, None, [], (cache,), slots, None, False)
    assert layer._store_parallel_kv(*args) == (rope, key)
    stock.assert_not_called()
    assert layer._store_parallel_kv(*args) is stock.return_value
    stock.assert_called_once_with(*args)
    assert store.call_count == 2
    store.assert_called_with(key, scales, slots, cache)


@pytest.mark.parametrize("enabled", [False, True], ids=["off", "on"])
def test_cp_store_dispatch_preserves_cooperative_mro(enabled, monkeypatch):
    # Load the production bases and store methods without importing the NPU backend.
    def load_classes(path, methods, namespace):
        tree = ast.parse((_ROOT / path).read_text(encoding="utf-8"))
        classes = [cls for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name in methods]
        for cls in classes:
            cls.decorator_list.clear()
            cls.body = [
                method
                for method in cls.body
                if isinstance(method, ast.FunctionDef) and method.name in methods[cls.name]
            ] or [ast.Pass()]
        code = ast.parse("from __future__ import annotations")
        code.body.extend(classes)
        exec(compile(ast.fix_missing_locations(code), path, "exec"), namespace)

    namespace = dict(
        torch=torch,
        MLAAttentionImpl=object,
        DCPImplMixin=type("DCPImplMixin", (), {}),
        OProjWeightSwitchMixin=type("OProjWeightSwitchMixin", (), {}),
        AscendSFADCPMetadata=SimpleNamespace,
        _index_select_kv_blocks=lambda cache, indices: cache.index_select(0, indices),
    )
    load_classes(
        "vllm_ascend/attention/sfa_v1.py",
        {"AscendSFAImpl": {"_store_parallel_kv", "uses_packed_sfa_main_cache"}},
        namespace,
    )
    load_classes(
        "vllm_ascend/attention/context_parallel/sfa_cp.py",
        {
            "AscendSFADCPImpl": {"__init__", "_store_parallel_kv", "_record_dcp_kv_gather_context"},
            "AscendSFADSACPImpl": {"_store_parallel_kv"},
            "AscendSFADSADCPImpl": set(),
        },
        namespace,
    )
    from vllm_ascend.attention import glm53_nope_cache_store

    monkeypatch.setitem(
        sys.modules, "vllm_ascend.attention.sfa_v1", SimpleNamespace(AscendSFAImpl=namespace["AscendSFAImpl"])
    )
    if enabled:
        mod._READY_OPS[0] = Mock()

    def init_sfa(layer, *_args):
        layer.qk_rope_head_dim = 0
        layer.enable_sparse_sfa_c8 = True
        layer.enable_sparse_sfa_turboquant = False
        layer.sfa_qsfa_tile_size = 128
        layer.sfa_qsfa_packed_kv_head_dim = 528
        layer._call_sfa_kernel = Mock()
        layer.q_proj = SimpleNamespace(weight=torch.empty(0))
        layer.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=1)),
        )
        if enabled:
            mod.bind_sfa_nope512_a3(layer)

    namespace["AscendSFAImpl"].__init__ = init_sfa

    def check_layout(name):
        dsacp = name != "AscendSFADCPImpl"
        dcp = name != "AscendSFADSACPImpl"
        cache = torch.zeros((2, 2, 1, 528), dtype=torch.int8)
        gathered = torch.tensor([11, 22, 33], dtype=torch.int8).unsqueeze(1).expand(-1, 528)
        keys, scales = gathered.split([512, 16], dim=-1)
        rope = torch.empty((3, 1, 0), dtype=torch.int8)
        local_key = SimpleNamespace(device=_NPU, shape=keys.shape, view=keys.reshape)
        slots = torch.tensor([3, 0, 1])
        metadata = SimpleNamespace(
            num_actual_tokens=2,
            dcp_context=SimpleNamespace(kv_gather_block_ids=torch.tensor([1, 0]), kv_gather_block_table=object()),
        )
        handle = Mock()

        def scatter(target, indices, rows):
            if dsacp:
                handle.wait.assert_called_once_with()
            target[indices.flatten()] = rows

        def store(key, scale, indices, target):
            assert key is local_key
            target.view(-1, 528)[indices] = torch.cat((keys, scale), dim=-1)
            return True

        scatter_cache = Mock(side_effect=scatter)
        fused_store = Mock(side_effect=store)
        namespace["DeviceOperator"] = SimpleNamespace(scatter_cache=scatter_cache)
        monkeypatch.setattr(glm53_nope_cache_store, "try_store_nope_packed_c8", fused_store)
        layer = namespace[name](1, 1, 1.0, 1, None, None, "auto", None, "decoder", None)
        layer._has_prefill = lambda _: True
        layer.dcp_group = object()
        layer._start_dcp_gather = Mock()

        with cProfile.Profile() as profile:
            result = layer._store_parallel_kv(
                rope, local_key, scales, gathered, [handle], (cache,), slots, metadata, False
            )
        if not enabled and dcp:
            python_calls = sum(
                entry.callcount
                for entry in profile.getstats()
                if not isinstance(entry.code, str)
                and Path(entry.code.co_filename).name in {"sfa_cp.py", "sfa_v1.py", "sfa_nope512_a3.py"}
            )
            # The decode context-parallel path makes five SFA calls for DCP and seven for combined DSA-CP + DCP.
            assert python_calls == (7 if dsacp else 5)

        assert result == ((None, None) if dsacp else (rope, local_key))
        assert fused_store.call_count == int(enabled and not dsacp)
        assert scatter_cache.call_count == int(not enabled or dsacp)
        assert handle.wait.call_count == int(dsacp)
        assert layer._start_dcp_gather.call_count == int(dcp)
        if dcp:
            (gather_input,), kwargs = layer._start_dcp_gather.call_args
            assert kwargs == {"dim": 0, "split_sizes": (528,)}
            expected = torch.tensor([[0, 11], [22, 0 if dsacp else 33]], dtype=torch.int8)
            torch.testing.assert_close(gather_input[:, :, 0, 0], expected)
            assert metadata.dcp_context.gather_context is layer._start_dcp_gather.return_value

    for name in ("AscendSFADCPImpl", "AscendSFADSACPImpl", "AscendSFADSADCPImpl"):
        check_layout(name)


def test_mixed_core_host_stub_enforces_schem_mode_1(tmp_path):
    patch_host_stub = runpy.run_path(str(_ROOT / "cmake/patch_ascendc_host_stub.py"))["patch_host_stub"]
    stub = tmp_path / "host_stub.cpp"
    stub.write_text(
        """\
uint32_t launch_and_profiling_test() {
    if (g_kernel_handle == nullptr) {
        return 0;
    }
    AllocAscendMemDevice(&(__ascendc_args.__ascendc_overflow), __ascendc_overflow_status_size);
    uint32_t ret = LaunchAscendKernel(g_kernel_handle, func_key, numBlocks, args, size, stream);
    FreeAscendMemDevice(__ascendc_args.__ascendc_overflow);
    return ret;
}
""",
        encoding="utf-8",
    )
    patch_host_stub(stub, schem_mode_1=True)
    patched = stub.read_text(encoding="utf-8")
    assert "value.schemMode = 1;" in patched
    patch_host_stub(stub, schem_mode_1=True)
    assert stub.read_text(encoding="utf-8") == patched
    stub.write_text(
        patched.replace("value.schemMode = 1;", "value.schemMode = 0; // value.schemMode = 1;"),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Unrecognized mixed-core launch"):
        patch_host_stub(stub, schem_mode_1=True)
