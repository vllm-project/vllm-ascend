# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the external FlashMLA operator adapter."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = ROOT / "vllm_ascend" / "third_party" / "flashmla"
LOADER_PATH = ROOT / "vllm_ascend" / "ops" / "third_party_ops" / "flash_mla.py"
PACKAGE_NAME = "flashmla_under_test"
FORCED_REASON = "forced unavailable for the test"

# Schemas of FlashMLA's csrc/api/api.cpp, used to stand in for the native extension on CPU.
SCHEMAS = {
    "fused_norm_rope_attn_rope_cast_fwd": (
        "(Tensor q, Tensor kv, Tensor indices, float sm_scale, int d_v, Tensor? attn_sink, "
        "Tensor? topk_length, bool enable_q_norm, float rms_norm_eps, Tensor token_positions, "
        "bool is_rope_neox_style, int rope_dim, Tensor cos_sin_cache, int n_wv_group, "
        "int num_per_channels, bool use_tma_aligned_col_major_sf, bool round_sf, "
        "bool use_packed_ue8m0) -> Tensor[]"
    ),
    "fused_norm_rope_attn_rope_cast_decode": (
        "(Tensor q, Tensor kv, Tensor indices, float sm_scale, int d_v, Tensor? attn_sink, "
        "Tensor? topk_length, Tensor? extra_kv, Tensor? extra_indices, Tensor? extra_topk_length, "
        "bool enable_q_norm, float rms_norm_eps, Tensor token_positions, bool is_rope_neox_style, "
        "int rope_dim, Tensor cos_sin_cache, int n_wv_group, int num_per_channels, "
        "bool use_tma_aligned_col_major_sf, bool round_sf, bool use_packed_ue8m0) -> Tensor[]"
    ),
}
OUTPUT_COUNTS = {
    "fused_norm_rope_attn_rope_cast_fwd": 4,
    "fused_norm_rope_attn_rope_cast_decode": 3,
}
CALLS = {}


def fake_kernel(name):
    def kernel(*args):
        CALLS[name] = args
        return [torch.zeros(1) for _ in range(OUTPUT_COUNTS[name])]

    return kernel


def import_package(monkeypatch, available):
    """Import the shim as a standalone package so that vLLM itself is not needed on CPU.

    Override the probe result so the wrappers can be tested without native FlashMLA.
    """
    stub_names = ("vllm_ascend", "vllm_ascend.ops", "vllm_ascend.ops.third_party_ops")
    for name in stub_names:
        stub = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None, is_package=True))
        stub.__path__ = []
        sys.modules[name] = stub
    loader_spec = importlib.util.spec_from_file_location(
        f"{PACKAGE_NAME}._load", LOADER_PATH, submodule_search_locations=[]
    )
    assert loader_spec is not None and loader_spec.loader is not None
    load = importlib.util.module_from_spec(loader_spec)
    sys.modules[f"{PACKAGE_NAME}._load"] = load
    sys.modules["vllm_ascend.ops.third_party_ops.flash_mla"] = load
    loader_spec.loader.exec_module(load)
    monkeypatch.setattr(load, "AVAILABLE", available)
    monkeypatch.setattr(load, "UNAVAILABLE_REASON", None if available else FORCED_REASON)
    monkeypatch.setattr(load, "is_flashmla_available", lambda: available)

    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME, PACKAGE_DIR / "__init__.py", submodule_search_locations=[str(PACKAGE_DIR)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module._load = load
    sys.modules[PACKAGE_NAME] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        for name in [n for n in sys.modules if n == PACKAGE_NAME or n.startswith(f"{PACKAGE_NAME}.")]:
            del sys.modules[name]
        for name in ("vllm_ascend.ops.third_party_ops.flash_mla", *reversed(stub_names)):
            sys.modules.pop(name, None)


@pytest.fixture
def package(monkeypatch):
    """The shim as imported where the extension is missing."""
    yield from import_package(monkeypatch, available=False)


@pytest.fixture
def fake_ops(monkeypatch):
    """The shim as imported with the extension available, routed to recording CPU kernels."""
    # Each test owns its dispatcher registrations, including in shared xdist workers.
    namespace = "vllm_ascend_test_flashmla"
    with torch.library._scoped_library(namespace, "FRAGMENT") as library:
        for name, schema in SCHEMAS.items():
            library.define(name + schema)
            library.impl(name, fake_kernel(name), "CPU")
        monkeypatch.setattr(torch.ops, "flash_mla", getattr(torch.ops, namespace))
        CALLS.clear()
        yield from import_package(monkeypatch, available=True)


def test_unavailable_backend_reports_its_load_failure(package):
    assert not package.is_flashmla_available()
    input_tensor = torch.zeros(1)
    with pytest.raises(RuntimeError, match=FORCED_REASON):
        package.prefill(
            True,
            1e-6,
            input_tensor,
            False,
            64,
            input_tensor,
            8,
            32,
            True,
            True,
            True,
            input_tensor,
            input_tensor,
            input_tensor,
            0.5,
        )


def test_load_library_reports_a_missing_extension(package, monkeypatch, tmp_path):
    monkeypatch.setattr(package._load, "LIBRARY_PATH", tmp_path / "_flashmla_C.so")
    reason = package._load.load_library()
    assert reason is not None and "not found" in reason


def test_load_library_requires_torch_npu(package, monkeypatch, tmp_path):
    library = tmp_path / "_flashmla_C.so"
    library.touch()
    monkeypatch.setattr(package._load, "LIBRARY_PATH", library)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    reason = package._load.load_library()
    assert reason is not None and reason.startswith("FlashMLA requires torch_npu")


def test_load_library_reports_loader_failures(package, monkeypatch, tmp_path):
    library = tmp_path / "_flashmla_C.so"
    library.touch()
    monkeypatch.setattr(package._load, "LIBRARY_PATH", library)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())

    def fail(path):
        raise OSError("bad ELF")

    monkeypatch.setattr(torch.ops, "load_library", fail)
    reason = package._load.load_library()
    assert reason is not None and "Failed to load" in reason and "bad ELF" in reason


def test_load_library_checks_every_operator(fake_ops, monkeypatch, tmp_path):
    library = tmp_path / "_flashmla_C.so"
    library.touch()
    loaded: list[str] = []
    monkeypatch.setattr(fake_ops._load, "LIBRARY_PATH", library)
    monkeypatch.setattr(torch.ops, "load_library", loaded.append)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    assert fake_ops._load.load_library() is None
    assert loaded == [str(library)]
    assert tuple(fake_ops._load.OPERATOR_NAMES) == tuple(SCHEMAS)
    prefill_only = SimpleNamespace(fused_norm_rope_attn_rope_cast_fwd=lambda: None)
    monkeypatch.setattr(torch.ops, "flash_mla", prefill_only)
    reason = fake_ops._load.load_library()
    assert reason is not None and "flash_mla::fused_norm_rope_attn_rope_cast_decode" in reason
    assert "flash_mla::fused_norm_rope_attn_rope_cast_fwd" not in reason


def test_fused_wrappers_forward_arguments(fake_ops):
    tensors = [torch.zeros(i) for i in range(1, 11)]
    q, kv, indices, sink, topk_length, extra_kv, extra_indices, extra_topk_length, positions, cos_sin = tensors
    norm_and_cast = (True, 1e-6, positions, False, 64, cos_sin, 8, 32, True, True, True)

    out = fake_ops.prefill(*norm_and_cast, q, kv, indices, 0.5)
    assert isinstance(out, tuple) and len(out) == 4
    assert CALLS["fused_norm_rope_attn_rope_cast_fwd"] == (q, kv, indices, 0.5, 512, None, None, *norm_and_cast)

    out = fake_ops.decode(
        *norm_and_cast, q, kv, indices, 0.25, 256, sink, topk_length, extra_kv, extra_indices, extra_topk_length
    )
    assert isinstance(out, tuple) and len(out) == 3
    assert CALLS["fused_norm_rope_attn_rope_cast_decode"] == (
        q,
        kv,
        indices,
        0.25,
        256,
        sink,
        topk_length,
        extra_kv,
        extra_indices,
        extra_topk_length,
        *norm_and_cast,
    )
