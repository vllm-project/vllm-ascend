# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for the Python shim and the build script of the bundled FlashMLA operators."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = ROOT / "vllm_ascend" / "third_party" / "flashmla"
PACKAGE_NAME = "flashmla_under_test"
FORCED_REASON = "forced unavailable for the test"

# Schemas of FlashMLA's csrc/api/api.cpp, used to stand in for the native extension on CPU.
SCHEMAS = {
    "sparse_decode_fwd": (
        "(Tensor q, Tensor kv, Tensor indices, Tensor? topk_length, Tensor? attn_sink, "
        "Tensor(a!)? tile_scheduler_metadata, Tensor(b!)? num_splits, Tensor? extra_kv, "
        "Tensor? extra_indices, Tensor? extra_topk_length, int d_v, float sm_scale, "
        "bool enable_batch_invariant=False) -> (Tensor, Tensor, Tensor(a)?, Tensor(b)?)"
    ),
    "sparse_prefill_fwd": (
        "(Tensor q, Tensor kv, Tensor indices, float sm_scale, int d_v, Tensor? attn_sink, "
        "Tensor? topk_length) -> Tensor[]"
    ),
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
    "permute_q_b_proj": "(Tensor q_b_proj, Tensor scale_factors, int h_q, int d_q) -> Tensor[]",
    "permute_wv_proj": "(Tensor wv_proj, Tensor scale_factors, int wv_group_size, int d_o) -> Tensor[]",
}
OUTPUT_COUNTS = {
    "sparse_decode_fwd": 2,  # plus the two optional scheduler tensors
    "sparse_prefill_fwd": 3,
    "fused_norm_rope_attn_rope_cast_fwd": 4,
    "fused_norm_rope_attn_rope_cast_decode": 3,
    "permute_q_b_proj": 2,
    "permute_wv_proj": 2,
}
# The torch operator registry is process-wide, so the CPU kernels are registered once and
# record the arguments of the latest call of every operator here.
CALLS = {}
FAKE_OPS_REGISTERED = False


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_kernel(name):
    def kernel(*args):
        CALLS[name] = args
        outputs = [torch.zeros(1) for _ in range(OUTPUT_COUNTS[name])]
        if name == "sparse_decode_fwd":
            # Optional mutable arguments: hand back the caller's tensors when provided.
            meta = args[5] if args[5] is not None else torch.zeros(1, 8, dtype=torch.int32)
            splits = args[6] if args[6] is not None else torch.zeros(2, dtype=torch.int32)
            return (*outputs, meta, splits)
        return outputs

    return kernel


def import_package(monkeypatch, available):
    """Import the shim as a standalone package so that vLLM itself is not needed on CPU.

    ``_load`` runs its real probe first; the branch ``__init__`` takes afterwards is then
    forced, so the tests do not depend on whether this machine has the extension.
    """
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME, PACKAGE_DIR / "__init__.py", submodule_search_locations=[str(PACKAGE_DIR)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = module
    try:
        load = importlib.import_module(f"{PACKAGE_NAME}._load")
        monkeypatch.setattr(load, "AVAILABLE", available)
        monkeypatch.setattr(load, "UNAVAILABLE_REASON", None if available else FORCED_REASON)
        monkeypatch.setattr(load, "is_flashmla_available", lambda: available)
        spec.loader.exec_module(module)
        yield module
    finally:
        for name in [n for n in sys.modules if n == PACKAGE_NAME or n.startswith(f"{PACKAGE_NAME}.")]:
            del sys.modules[name]


@pytest.fixture
def package(monkeypatch):
    """The shim as imported where the extension is missing."""
    yield from import_package(monkeypatch, available=False)


@pytest.fixture
def fake_ops(monkeypatch):
    """The shim as imported with the extension available, routed to recording CPU kernels."""
    global FAKE_OPS_REGISTERED
    if not FAKE_OPS_REGISTERED:
        if hasattr(torch.ops.flash_mla, "sparse_prefill_fwd"):
            pytest.skip("a real FlashMLA extension is loaded in this process")
        for name, schema in SCHEMAS.items():
            torch.library.define(f"flash_mla::{name}", schema)
            torch.library.impl(f"flash_mla::{name}", "cpu", fake_kernel(name))
        FAKE_OPS_REGISTERED = True
    CALLS.clear()
    yield from import_package(monkeypatch, available=True)


def sparse_decode_inputs(heads=64):
    q = torch.zeros(2, 1, heads, 512)
    k_cache = torch.zeros(8, 64, 1, 528)
    indices = torch.zeros(2, 1, 32, dtype=torch.int32)
    return q, k_cache, indices


def test_package_exports_the_ascend_operators(package):
    assert tuple(SCHEMAS) == package.OPERATOR_NAMES
    assert package.LIBRARY_PATH == ROOT / "vllm_ascend" / "_flashmla_C.so"
    assert package.AVAILABLE is False and package.is_flashmla_available() is False
    assert package.fused_norm_rope_attn_rope_cast.prefill.__module__ == (
        f"{PACKAGE_NAME}.fused_norm_rope_attn_rope_cast"
    )
    for name in package.__all__:
        assert hasattr(package, name), name


def test_unavailable_names_are_stubs(package):
    """Without the extension every operator name is the raising stub, never a wrapper."""
    for name in (
        "get_mla_metadata",
        "flash_mla_with_kvcache",
        "flash_mla_sparse_fwd",
        "prefill",
        "decode",
        "permute_q_b_proj",
        "permute_wv_proj",
    ):
        assert getattr(package, name) is package._raise_flashmla_unavailable, name
    assert not hasattr(package.FlashMLASchedMeta, "Config")  # the placeholder, not the dataclass
    with pytest.raises(RuntimeError, match=FORCED_REASON):
        package.flash_mla_sparse_fwd(torch.zeros(1), torch.zeros(1), torch.zeros(1), 1.0)
    with pytest.raises(RuntimeError, match=FORCED_REASON):
        package.get_mla_metadata()
    package.FlashMLASchedMeta()  # the placeholder stays instantiable for annotations


def test_available_names_are_the_wrappers(fake_ops):
    interface = importlib.import_module(f"{PACKAGE_NAME}.flash_mla_interface")
    assert fake_ops.FlashMLASchedMeta is interface.FlashMLASchedMeta
    assert fake_ops.flash_mla_sparse_fwd is interface.flash_mla_sparse_fwd
    assert fake_ops.flash_mla_with_kvcache is interface.flash_mla_with_kvcache
    assert fake_ops.get_mla_metadata is interface.get_mla_metadata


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
    monkeypatch.setattr(fake_ops._load, "OPERATOR_NAMES", ("sparse_prefill_fwd", "missing_op"))
    reason = fake_ops._load.load_library()
    assert reason is not None and "flash_mla::missing_op" in reason
    assert "sparse_prefill_fwd" not in reason


def test_sparse_prefill_forwards_arguments(fake_ops):
    q, kv, indices, sink, topk_length = (torch.zeros(i) for i in range(1, 6))
    out = fake_ops.flash_mla_sparse_fwd(q, kv, indices, 0.5)
    assert isinstance(out, tuple) and len(out) == 3
    assert CALLS["sparse_prefill_fwd"] == (q, kv, indices, 0.5, 512, None, None)
    fake_ops.flash_mla_sparse_fwd(q, kv, indices, 0.25, 256, sink, topk_length)
    assert CALLS["sparse_prefill_fwd"] == (q, kv, indices, 0.25, 256, sink, topk_length)


def test_sparse_decode_allocates_and_reuses_scheduler_metadata(fake_ops):
    sched_meta, extra = fake_ops.get_mla_metadata("ignored")
    assert extra is None and not sched_meta.have_initialized
    q, k_cache, indices = sparse_decode_inputs()

    out, lse = fake_ops.flash_mla_with_kvcache(q, k_cache, None, None, 512, sched_meta, indices=indices)
    args = CALLS["sparse_decode_fwd"]
    assert args[:2] == (q, k_cache) and args[2] is indices
    assert args[3:10] == (None,) * 7  # no sink, no scheduler tensors yet, no extra cache
    assert args[10:12] == (512, 512**-0.5) and len(args) == 12  # the default flag is elided
    assert len(out) == 1 and len(lse) == 1
    assert sched_meta.have_initialized
    assert sched_meta.tile_scheduler_metadata.shape == (1, 8) and sched_meta.num_splits.shape == (2,)
    assert sched_meta.config.topk == 32 and sched_meta.config.b == 2 and sched_meta.config.h_q == 64
    assert sched_meta.config.page_block_size == 64 and sched_meta.config.h_k == 1
    assert sched_meta.config.extra_page_block_size is None and sched_meta.config.extra_topk is None

    meta, splits = sched_meta.tile_scheduler_metadata, sched_meta.num_splits
    fake_ops.flash_mla_with_kvcache(q, k_cache, None, None, 512, sched_meta, softmax_scale=0.25, indices=indices)
    args = CALLS["sparse_decode_fwd"]
    assert args[5] is meta and args[6] is splits and args[11] == 0.25

    # enable_batch_invariant differs from the first call on the same sched_meta.
    with pytest.raises(AssertionError, match="enable_batch_invariant"):
        fake_ops.flash_mla_with_kvcache(
            q, k_cache, None, None, 512, sched_meta, indices=indices, enable_batch_invariant=True
        )
    fresh, _ = fake_ops.get_mla_metadata()
    fake_ops.flash_mla_with_kvcache(q, k_cache, None, None, 512, fresh, indices=indices, enable_batch_invariant=True)
    assert CALLS["sparse_decode_fwd"][12] is True


def test_sparse_decode_rejects_inconsistent_reuse(fake_ops):
    q, k_cache, indices = sparse_decode_inputs()
    sched_meta, _ = fake_ops.get_mla_metadata()
    fake_ops.flash_mla_with_kvcache(q, k_cache, None, None, 512, sched_meta, indices=indices)
    with pytest.raises(AssertionError, match="h_q"):
        fake_ops.flash_mla_with_kvcache(
            sparse_decode_inputs(heads=128)[0], k_cache, None, None, 512, sched_meta, indices=indices
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"indices": None},
        {"indices": "idx", "causal": True},
        {"indices": "idx", "is_fp8_kvcache": False},
        {"indices": "idx", "num_splits": "splits"},
    ],
)
def test_sparse_decode_validates_arguments(fake_ops, kwargs):
    q, k_cache, indices = sparse_decode_inputs()
    sched_meta, _ = fake_ops.get_mla_metadata()
    for key, value in kwargs.items():
        if value == "idx":
            kwargs[key] = indices
        elif value == "splits":
            kwargs[key] = torch.zeros(3, dtype=torch.int32)
    with pytest.raises(AssertionError):
        fake_ops.flash_mla_with_kvcache(q, k_cache, None, None, 512, sched_meta, **kwargs)
    with pytest.raises(AssertionError, match="FlashMLASchedMeta"):
        fake_ops.flash_mla_with_kvcache(q, k_cache, None, None, 512, object(), indices=indices)


def test_fused_and_permute_wrappers_forward_arguments(fake_ops):
    fused = fake_ops.fused_norm_rope_attn_rope_cast
    # The package re-exports the fused entry points as flat names as well.
    assert (fake_ops.prefill, fake_ops.decode) == (fused.prefill, fused.decode)
    assert (fake_ops.permute_q_b_proj, fake_ops.permute_wv_proj) == (fused.permute_q_b_proj, fused.permute_wv_proj)
    tensors = [torch.zeros(i) for i in range(1, 11)]
    q, kv, indices, sink, topk_length, extra_kv, extra_indices, extra_topk_length, positions, cos_sin = tensors
    norm_and_cast = (True, 1e-6, positions, False, 64, cos_sin, 8, 32, True, True, True)

    out = fused.prefill(*norm_and_cast, q, kv, indices, 0.5)
    assert isinstance(out, tuple) and len(out) == 4
    assert CALLS["fused_norm_rope_attn_rope_cast_fwd"] == (q, kv, indices, 0.5, 512, None, None, *norm_and_cast)
    fused.prefill(*norm_and_cast, q, kv, indices, 0.25, 256, sink, topk_length)
    assert CALLS["fused_norm_rope_attn_rope_cast_fwd"] == (q, kv, indices, 0.25, 256, sink, topk_length, *norm_and_cast)

    out = fused.decode(*norm_and_cast, q, kv, indices, 0.5)
    assert isinstance(out, tuple) and len(out) == 3
    assert CALLS["fused_norm_rope_attn_rope_cast_decode"] == (
        q,
        kv,
        indices,
        0.5,
        512,
        None,
        None,
        None,
        None,
        None,
        *norm_and_cast,
    )
    fused.decode(
        *norm_and_cast, q, kv, indices, 0.25, 256, sink, topk_length, extra_kv, extra_indices, extra_topk_length
    )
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

    weight, scale_factors = torch.zeros(1), torch.zeros(2)
    assert len(fused.permute_q_b_proj((weight, scale_factors), 128, 192)) == 2
    assert CALLS["permute_q_b_proj"] == (weight, scale_factors, 128, 192)
    assert len(fused.permute_wv_proj((weight, scale_factors), 16, 128)) == 2
    assert CALLS["permute_wv_proj"] == (weight, scale_factors, 16, 128)


def test_builder_compiles_only_the_ascend_sources(tmp_path, monkeypatch):
    builder = load_file("test_flashmla_builder", ROOT / "cmake/external_projects/flashmla_build.py")
    cann = tmp_path / "cann"
    cann_lib = cann / "aarch64-linux" / "lib64"
    runtime = cann_lib / "libascendc_runtime.a"
    cann_lib.mkdir(parents=True)
    runtime.touch()
    torch_npu_home = tmp_path / "torch_npu"
    torch_npu_lib = torch_npu_home / "lib"
    torch_npu_lib.mkdir(parents=True)
    monkeypatch.setenv("ASCEND_HOME_PATH", str(cann))
    monkeypatch.setattr(builder.shutil, "which", lambda name: "bisheng")
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__file__=str(torch_npu_home / "__init__.py")))

    source = tmp_path / "FlashMLA"
    kernel = "csrc/ascend_kernels/prefill/sparse/instantiations/v41_h128_decode_sink.asc"
    for relative in (
        *builder.HOST_SOURCES,
        kernel,
        "csrc/api/dense_fwd.cpp",
        "csrc/api/dense_bwd.cpp",
        "csrc/cuda_kernels/sm100/prefill/dense/fmha_cutlass_fwd_sm100.cu",
    ):
        (source / relative).parent.mkdir(parents=True, exist_ok=True)
        (source / relative).touch()

    commands = []

    def record(command, cwd):
        commands.append(command)
        Path(command[command.index("-o") + 1]).touch()

    monkeypatch.setattr(builder, "run_command", record)
    build_dir = tmp_path / "build"
    builder.build(source, build_dir, "g++")

    compiles = [command for command in commands if "-c" in command]
    assert {Path(command[command.index("-c") + 1]) for command in compiles} == {
        *(source / path for path in builder.HOST_SOURCES),
        source / kernel,
    }
    for command in compiles:
        is_device = Path(command[command.index("-c") + 1]).suffix == ".asc"
        assert command[0] == ("bisheng" if is_device else "g++")
        assert "-fPIC" in command and "-std=c++20" in command
        assert "-DFLASH_MLA_IS_BUILD_ON_ASCEND" in command
        assert ("--npu-arch=dav-3510" in command) == is_device
        assert "-DTORCH_TARGET_VERSION=0x020a000000000000" in command
        includes = [command[i + 1] for i, flag in enumerate(command) if flag == "-isystem"]
        assert str(source / "csrc") in includes and str(torch_npu_home / "include") in includes
        assert str(cann / "aarch64-linux" / "asc" / "include") in includes
    objects = [str(command[command.index("-o") + 1]) for command in compiles]
    assert all(Path(obj).is_relative_to(build_dir / "obj") for obj in objects)

    link = commands[-1]
    assert link[0] == "bisheng" and link[1] == "-shared" and link[-1] == str(build_dir / "_flashmla_C.so")
    assert set(link[2 : 2 + len(objects)]) == set(objects)
    assert str(runtime) in link and "-ltorch_npu" in link and "-lascendcl" in link
    assert f"-L{torch_npu_lib}" in link and f"-L{cann_lib}" in link
