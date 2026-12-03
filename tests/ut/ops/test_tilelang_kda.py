# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for WholeKDA scheduling, workspace binding and replay checks."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.kda_verify_utils import check_errors


@pytest.fixture(scope="module")
def kda():
    # Load the real binding and its relative imports without initializing vLLM's
    # accelerator plugins or requiring an Ascend TileLang compiler in CPU CI.
    directory = Path(__file__).resolve().parents[3] / "vllm_ascend" / "ops" / "tilelang" / "megaKda"
    package = ModuleType("_test_mega_kda")
    package.__path__ = [str(directory)]
    placeholders = {
        name: Mock()
        for name in (
            "tilelang",
            "tilelang.ascend",
            "tilelang.ascend.language",
            "tilelang.language",
            "tilelang.language.builtin",
            "tvm",
        )
    }
    with patch.dict(sys.modules, {package.__name__: package, **placeholders}):
        spec = importlib.util.spec_from_file_location(f"{package.__name__}.kda", directory / "kda.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def operator(kda):
    op = kda.WholeKDA.__new__(kda.WholeKDA)
    op.config = (1e-6, -5, (10, 2, 3, 4, 5, 16, 16))
    op.tokens_capacity = 16
    op.atlas_850e = True
    for field in ("win", "wo", "wf", "wg", "cw", "conv", "state", "a", "dt", "nw", "corr", "kg"):
        setattr(op, field, object())
    return op


@pytest.mark.parametrize(
    ("batch", "tokens", "atlas_850e", "tile_rows", "simd", "paired", "diagonal", "strided", "output_k_group"),
    [
        (1, 1, True, 16, False, False, False, False, 4),
        (1, 1, False, 16, False, False, False, False, 0),
        (2, 1, True, 16, False, False, True, False, 4),
        (1, 2, True, 16, False, False, False, False, 0),
        (1, 3, True, 16, False, False, False, False, 0),
        (1, 4, True, 16, False, False, False, False, 0),
        (1, 5, True, 16, False, False, False, False, 0),
        (1, 2, False, 16, False, False, False, False, 0),
        (2, 1, False, 16, False, False, True, False, 0),
        (10, 1, True, 16, True, False, True, False, 4),
        (1, 6, True, 16, False, False, False, False, 4),
        (6, 6, True, 48, False, False, False, True, 4),
        (7, 6, True, 64, True, True, True, False, 1),
        (9, 6, True, 64, True, True, True, False, 1),
        (10, 6, True, 64, True, True, True, False, 1),
        (10, 6, False, 64, True, False, True, True, 0),
        (11, 6, True, 80, True, False, False, False, 0),
        (50, 6, True, 304, True, False, False, False, 0),
        (51, 6, True, 320, True, False, False, False, 0),
        (2, 8, False, 16, False, False, False, False, 0),
        (2, 9, False, 32, True, False, True, False, 0),
        (9, 11, True, 112, True, False, True, False, 0),
        (9, 12, True, 112, False, False, False, False, 0),
        (31, 10, False, 320, True, False, False, False, 0),
        (32, 16, False, 512, True, False, False, False, 0),
        (57, 9, False, 288, True, False, False, False, 0),
        (60, 10, False, 320, True, False, False, False, 0),
        (1, 16, True, 16, False, False, False, False, 0),
        (50, 16, True, 416, True, False, False, False, 0),
    ],
)
@pytest.mark.parametrize("workspace_size", [None, 3, 5])
def test_whole_kda_dispatch(
    kda, operator, batch, tokens, atlas_850e, tile_rows, simd, paired, diagonal, strided, output_k_group, workspace_size
):
    # Meta tensors exercise shapes, dtype and view semantics without allocating the model.
    rows = batch * tokens
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    op = operator
    op.atlas_850e = atlas_850e
    workspace = None if workspace_size is None else op.allocate(x)[:workspace_size]
    with patch.object(kda, "compile_hybrid") as compile_kernel:
        result = op(x, metadata, workspace)
    compile_kernel.assert_called_once_with(
        *op.config,
        tile_rows,
        batch == 1,
        simd,
        paired,
        diagonal,
        strided,
        tokens,
        output_k_group,
        vector_checkpoint=(atlas_850e and batch == 1 and tokens in (1, 2, 3, 4)),
    )
    compile_kernel.return_value.assert_called_once()
    args = compile_kernel.return_value.call_args.args
    assert args[0] is x and args[10] is metadata
    buffers = (args[4], args[14], args[3], args[16], args[17])
    padded = (rows + 63) // 64 * 64
    gates = ((rows + 31) // 32 * 32, 64, 128)
    assert [tuple(buf.shape) for buf in buffers] == [(padded, 24896), (rows, 8192), (padded, 4096), gates, gates]
    assert (rows + tile_rows - 1) // tile_rows * tile_rows <= padded
    if workspace is not None:
        assert all(actual is expected for actual, expected in zip(buffers, workspace))
    assert result.shape == (rows, 4096)
    assert result._base is buffers[2]


@pytest.mark.parametrize(("batch", "tokens", "first"), [(2, 1, "input"), (7, 6, "balanced_input"), (8, 6, "input")])
def test_split_kda_launches_projections_around_the_middle(kda, operator, batch, tokens, first):
    split = kda.SplitWholeKDA.__new__(kda.SplitWholeKDA)
    split.__dict__.update(operator.__dict__)
    x = torch.empty(batch * tokens, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    workspace = split.allocate(x)
    launched = []

    def compile_part(*args, part, **kwargs):
        return lambda *buffers: launched.append((part, buffers))

    with patch.object(kda, "compile_hybrid", side_effect=compile_part):
        output = split(x, metadata, workspace)

    assert [part for part, _ in launched] == [first, "middle", "output"]
    assert all(buffers[4] is workspace[0] and buffers[14] is workspace[1] for _, buffers in launched)
    assert output._base is workspace[2]


@pytest.mark.parametrize("tokens", range(1, 17))
def test_each_window_length_launches_one_kernel(kda, operator, tokens):
    batch = 10
    rows = batch * tokens
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with patch.object(kda, "compile_hybrid") as compile_kernel:
        assert operator(x, metadata).shape == x.shape
    compile_kernel.assert_called_once_with(
        *operator.config,
        ((rows + 15) // 16) * 16,
        False,
        True,
        tokens == 6,
        tokens in (1, 6, 9, 10, 11),
        False,
        tokens,
        {1: 4, 6: 1, 10: 4}.get(tokens, 0),
        vector_checkpoint=False,
    )
    compile_kernel.return_value.assert_called_once()


@pytest.mark.parametrize(("tokens", "separate_gates"), [(8, False), (9, True), (16, True)])
def test_single_request_gate_schedule(kda, tokens, separate_gates):
    config = SimpleNamespace(
        batch=1,
        tokens=tokens,
        tile_rows=16,
        simd=False,
        paired=False,
        diagonal=False,
        strided_history=False,
        output_k_group=0,
    )
    phase = SimpleNamespace(
        kernel_source='extern "C" __global__ void main_kernel(int32_t B) {\n}',
        device_mod=SimpleNamespace(functions={}),
    )
    with (
        patch.object(kda, "program"),
        patch.object(kda, "gate_projection_program"),
        patch.object(kda, "small_batch_program") as middle,
    ):
        source, _, _ = kda.compose(config, (), lambda _: phase)
    assert middle.call_args.kwargs["batch_gates"] is separate_gates
    assert ("piece_g(B);" in source) is separate_gates


@pytest.mark.parametrize(
    ("conv_row", "atlas_850e", "strided"), [(192, False, False), (197, False, True), (197, True, True)]
)
def test_long_window_with_padded_history(kda, operator, conv_row, atlas_850e, strided):
    batch, tokens = 8, 10
    layout = (12 * conv_row + 3, conv_row, 8192, 64 * 16, 64 * 16, 16, 16)
    operator.config = (1e-6, -5, layout)
    operator.atlas_850e = atlas_850e
    x = torch.empty(batch * tokens, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with patch.object(kda, "compile_hybrid") as compile_kernel:
        operator(x, metadata)
    compile_kernel.assert_called_once_with(
        *operator.config, 80, False, True, False, True, strided, tokens, 4 if atlas_850e else 0, vector_checkpoint=False
    )


def test_strided_history_keeps_flat_launch_abi(kda):
    config = SimpleNamespace(
        batch=2,
        tokens=6,
        tile_rows=32,
        simd=False,
        paired=False,
        diagonal=False,
        strided_history=True,
        output_k_group=0,
    )
    signatures = ("int32_t B", "int32_t B", "int32_t conv_blocks", "int32_t B")
    phases = iter(
        SimpleNamespace(
            kernel_source=f'extern "C" __global__ void main_kernel({sig}) {{\n}}',
            device_mod=SimpleNamespace(functions={}),
        )
        for sig in signatures
    )
    with (
        patch.object(kda, "program"),
        patch.object(kda, "gate_projection_program"),
        patch.object(kda, "small_batch_program"),
    ):
        source, _, fields = kda.compose(config, (6200, 193), lambda _: next(phases))
    assert fields == ["B", "conv_rows"]
    assert "piece_mid((conv_rows / 193 + (conv_rows % 193 != 0)));" in source


@pytest.mark.parametrize("output_k_group", [0, 1])
def test_batch10_same_iteration_cube_drain(kda, output_k_group):
    # Retain the instruction boundaries the scheduler consumes from the Ascend lowering.
    # The final Cube-to-Vector copy occurs at it == B. WF and WG have different read windows.
    drain = """      if (1 <= it) {
        asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        asc_copy_l0c2ub(dst, cp);
        asc_sync_intra_arrive(PIPE_FIX, 0);
      }
    }"""
    gate_reads = """      if ((it_1 < (B + 16)) && (16 <= it_1)) {
        asc_copy_gm2ub_align(dst_f, (&(WF[it_1 - 16])));
      }
      if ((it_1 < (B + 17)) && (17 <= it_1)) {
        asc_copy_gm2ub_align(dst_g, (&(WG[it_1 - 17])));
      }"""
    entry = 'extern "C" __global__ void main_kernel(int32_t B, int32_t state_rows) {\n'
    middle = (
        entry
        + """  if ASC_IS_AIC {
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_disable_hf32();
    for (int32_t it = 0; it < (B + 1); ++it) {
      int32_t condval;
      if (1 <= it) {
        asc_sync_intra_wait(PIPE_MTE1, 17);
        gemm(((__cbuf__ float*)buf_dyn_l1 + (((it + 1) & 1) * 32768)));
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(((it + 1) & 1)));
      }
"""
        + drain
        + """
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
  }
  if ASC_IS_AIV {
    for (int32_t it_1 = 0; it_1 < (B + 19); ++it_1) {
"""
        + gate_reads
        + "\n    }\n  }\n}"
    )
    output = (
        entry
        + """  asc_copy_gm2l1_nd2nz(buf, (&(W[kk])));
  ascend_gemm_l1<64, 256, 128>(acc, x, ((__cbuf__ bfloat16_t*)buf_dyn_l1 + (((kk + 1) & 1) * 32768)));
  asc_copy_gm2l1_nd2nz(buf, (&(X[kk])));
}"""
    )
    # compose() silently falls back when a lowering no longer matches.
    phases = iter(
        SimpleNamespace(kernel_source=source, device_mod=SimpleNamespace(functions={}))
        for source in (entry + "}", entry + "}", middle, output)
    )
    package = ModuleType(kda.__package__)
    package.__path__ = [str(Path(kda.__file__).parent)]
    with (
        patch.dict(sys.modules, {package.__name__: package}),
        patch.object(kda, "program") as projection,
        patch.object(kda, "gate_projection_program"),
        patch.object(kda, "simd_middle_program"),
    ):
        config = SimpleNamespace(
            batch=2,
            tokens=6,
            tile_rows=64,
            simd=True,
            paired=True,
            diagonal=True,
            strided_history=False,
            output_k_group=output_k_group,
        )
        source, _, _ = kda.compose(config, (0, 0, 8192), lambda _: next(phases))

    assert projection.call_args.kwargs["k_group"] == output_k_group
    assert ("k = (k + ((int)block_idx / 1) * 1) & 31;" in source) == bool(output_k_group)
    assert "limited_q<832>(Wi,X,P,rows" in source
    assert drain in source and gate_reads in source
    vector = source.split("inline int fused_tilelang_body_v(", 1)[1]
    assert vector.index("asc_sync_intra_wait(PIPE_MTE2,10)") < vector.index("asc_sync_inter_arrive(PIPE_MTE2,15)")
    assert vector.index("asc_sync_inter_wait(PIPE_MTE2,15)") < vector.index("piece_mid(B, state_rows, Wo)")


@pytest.mark.parametrize(("rows", "batch", "capacity"), [(0, 1, 16), (10, 0, 16), (11, 2, 16), (17, 1, 17), (6, 1, 5)])
def test_invalid_window_rejected_before_compilation(kda, operator, rows, batch, capacity):
    operator.tokens_capacity = capacity
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    metadata = torch.empty(3, batch, dtype=torch.int32, device="meta")
    with patch.object(kda, "compile_hybrid") as compile_kernel, pytest.raises(ValueError):
        operator(x, metadata)
    compile_kernel.assert_not_called()


@pytest.mark.parametrize("invalid", [0.012, float("nan")])
def test_replay_rejects_bad_gated_norm_even_when_final_projection_matches(invalid):
    errors = dict.fromkeys(("in_proj", "gated_norm", "o_proj", "conv", "correction", "kg"), 0.0)
    check_errors(errors)
    errors["gated_norm"] = invalid
    with pytest.raises(AssertionError, match="gated_norm"):
        check_errors(errors)


def test_prefetch_single_output(kda):
    # These are the lowering's L1 load and consume addresses for a 16-row output tile.
    rotation = "(((((int64_t)((int32_t)block_idx)) >> (int64_t)2) * (int64_t)4) + ((int64_t)kk)) & (int64_t)31)"
    tile = "((((int64_t)it) * (int64_t)32) + ((int64_t)((int32_t)block_idx)))"
    rows = "((((int64_t)B) + (int64_t)15) >> (int64_t)4)"
    tile32, rows32 = "((it * 32) + ((int32_t)block_idx))", "((B + 15) >> 4)"
    dma = (
        "131072, static_cast<asc_load_l2_cache_mode>(0), 16, "
        "(min(128, (4096 - (((0 <= rmod_1) ? rdiv_1 : (rdiv_1 - 1)) * 128))) * 32), 4096, 0)"
    )
    weight_offset = f"(({rotation} * (int64_t)1048576) + ((rmod >= 0 ? rdiv : (rdiv - (int64_t)1)) * (int64_t)2048))"
    weight_slot = "((kk & 1) * 32768)"
    x_slot = "(((kk & 1) * 4096) + 65536)"
    weight_read = "(((kk + 1) & 1) * 32768)"
    x_read = "((((kk + 1) & 1) * 4096) + 65536)"
    activation = f"((__cbuf__ bfloat16_t*)buf_dyn_l1 + {x_read})"
    operand = f"((__cbuf__ bfloat16_t*)buf_dyn_l1 + {weight_read})"
    source = f"""__aicore__ inline void piece_o() {{
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  for (int32_t it = 0; it < ((B + 15) >> 4); ++it) {{
   for (int32_t kk = 0; kk < 33; ++kk) {{
    int64_t rmod = ({tile} % {rows});
    int64_t rdiv = ({tile} / {rows});
    int32_t rmod_1 = ({tile32} % {rows32});
    int32_t rdiv_1 = ({tile32} / {rows32});
    asc_copy_gm2l1_nd2nz((__cbuf__ o_global_nz_weight*)(buf_dyn_l1 + {weight_slot}), ((&(W[{weight_offset}]))), {dma};
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + {x_slot}), (&(X[{rotation}])));
    ascend_gemm_l1<16, 256, 128, 128, true, bfloat16_t>(acc, {activation}, {operand}, (kk == 1), 0, 0);
   }}
  }}
}}"""
    output, preload = kda.prefetch_single_output(source)
    assert output.count("if (kk >= 7) asc_copy_gm2l1_nd2nz") == 1
    assert "kk > 2 && kk <= 7" in output and "buf_dyn_l1 + kk * 65536" in output
    assert "i < 7" in preload and "i < 2 ? i : i + 1" in preload
    assert "(i + (core / 4) * 4) & 31" in preload
    panel_bytes = 128 * 256 * 2
    assert f"slot * {panel_bytes}" in preload
    slots = [i if i < 2 else i + 1 for i in range(7)]
    assert (max(slots) + 1) * panel_bytes == 512 * 1024
    assert slots[2] * panel_bytes >= 2 * (65536 + 2 * 4096)

    for old, new in [
        (x_slot, "0"),
        (weight_read, "0"),
        (rotation, "kk"),
        ("kk < 33", "kk < 32"),
        (tile, "reversed_core"),
        (tile32, "reversed_core"),
        ("1048576", "524288"),
        ("2048", "4096"),
        ("131072", "65536"),
    ]:
        changed = source.replace(old, new)
        assert kda.prefetch_single_output(changed) == (changed, "")
    extra_l1_access = source.replace("  for (", "  use_scratch(buf_dyn_l1);\n  for (")
    assert kda.prefetch_single_output(extra_l1_access) == (extra_l1_access, "")
