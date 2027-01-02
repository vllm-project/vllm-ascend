import gc
from unittest.mock import patch

import pytest
import torch
from torch._functorch.aot_autograd import aot_module_simplified
from vllm.triton_utils import triton

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.fla import fused_qkvzba_split_reshape as qkvzba_mod
from vllm_ascend.ops.triton.fla.fused_qkvzba_split_reshape import fused_qkvzba_split_reshape_cat


def fused_qkvzba_split_reshape_cat_torch_ref(
    mixed_qkvz,
    mixed_ba,
    num_heads_qk,
    num_heads_v,
    head_qk_dim,
    head_v_dim,
):
    """Pure-torch reference of fused_qkvzba_split_reshape_cat.

    mixed_qkvz layout: [seq, num_heads_qk, (Q, K, V, Z)] where Q/K have
    head_qk_dim elements and V/Z have (num_heads_v // num_heads_qk) * head_v_dim.
    mixed_ba layout:  [seq, num_heads_qk, (B, A)] with num_heads_v // num_heads_qk
    elements each.
    """
    v_heads_per_qk = num_heads_v // num_heads_qk
    qkvz_dim_t = head_qk_dim * 2 + v_heads_per_qk * head_v_dim * 2
    ba_dim_t = v_heads_per_qk * 2

    seq_len = mixed_qkvz.shape[0]
    mixed_qkvz = mixed_qkvz.view(seq_len, num_heads_qk, qkvz_dim_t)
    mixed_ba = mixed_ba.view(seq_len, num_heads_qk, ba_dim_t)

    q = mixed_qkvz[..., :head_qk_dim]
    k = mixed_qkvz[..., head_qk_dim : 2 * head_qk_dim]
    v = mixed_qkvz[..., 2 * head_qk_dim : 2 * head_qk_dim + v_heads_per_qk * head_v_dim]
    z = mixed_qkvz[..., 2 * head_qk_dim + v_heads_per_qk * head_v_dim :]
    b = mixed_ba[..., :v_heads_per_qk]
    a = mixed_ba[..., v_heads_per_qk:]

    v = v.reshape(seq_len, num_heads_v, head_v_dim)
    z = z.reshape(seq_len, num_heads_v, head_v_dim)
    b = b.reshape(seq_len, num_heads_v)
    a = a.reshape(seq_len, num_heads_v)

    q = q.reshape(seq_len, num_heads_qk * head_qk_dim)
    k = k.reshape(seq_len, num_heads_qk * head_qk_dim)
    v_flat = v.reshape(seq_len, num_heads_v * head_v_dim)

    mixed_qkv = torch.cat((q, k, v_flat), dim=-1)
    return mixed_qkv, z, b, a


def validate_cmp(y_cal, y_ref, device="npu"):
    y_cal = y_cal.to(device)
    y_ref = y_ref.to(device)
    # Pure data-movement op (load/store only, no arithmetic): results must be
    # bit-exact, which is the unified precision tolerance for this operator type.
    torch.testing.assert_close(y_ref, y_cal, rtol=0, atol=0, equal_nan=True)


# Real inference shapes from Qwen3-Next (TP=1/4/8 across the 7/8/9-token crossover)
# and Qwen3-GDN-10B (H_qk=16, H_v=128, D=512), mixed floating-point dtypes,
# asymmetric/unaligned inner slice dimensions, and UB fallback boundary cases.
TEST_CASES = [
    (0, 16, 32, 128, 128, torch.bfloat16, torch.bfloat16),
    (1, 16, 32, 128, 128, torch.bfloat16, torch.bfloat16),
    (7, 16, 32, 128, 128, torch.bfloat16, torch.bfloat16),
    (8, 16, 32, 128, 128, torch.bfloat16, torch.bfloat16),
    (9, 16, 32, 128, 128, torch.bfloat16, torch.bfloat16),
    (7, 4, 8, 128, 128, torch.bfloat16, torch.float32),
    (8, 4, 8, 128, 128, torch.bfloat16, torch.bfloat16),
    (9, 4, 8, 128, 128, torch.bfloat16, torch.bfloat16),
    (7, 2, 4, 128, 128, torch.bfloat16, torch.bfloat16),
    (8, 2, 4, 128, 128, torch.bfloat16, torch.bfloat16),
    (9, 2, 4, 128, 128, torch.float16, torch.float32),
    (37, 2, 4, 128, 128, torch.float16, torch.float32),
    (1024, 16, 32, 128, 128, torch.bfloat16, torch.bfloat16),
    (128, 8, 32, 128, 64, torch.float32, torch.float32),
    (128, 8, 32, 128, 64, torch.bfloat16, torch.bfloat16),
    (64, 16, 128, 512, 512, torch.float32, torch.float32),
    (2048, 16, 128, 512, 512, torch.bfloat16, torch.bfloat16),
    (17, 3, 9, 96, 80, torch.float16, torch.float16),
    (19, 6, 18, 60, 48, torch.bfloat16, torch.bfloat16),
    # UB padding, asymmetric narrow inner dimensions, and oversized-head fallback regressions:
    (2, 1, 128, 128, 512, torch.bfloat16, torch.bfloat16),
    (1, 1, 64, 128, 512, torch.float32, torch.float32),
    (9, 255, 255, 1, 1, torch.bfloat16, torch.bfloat16),
    (9, 4096, 4096, 1, 1, torch.bfloat16, torch.bfloat16),
    (9, 1, 1, 384, 1, torch.bfloat16, torch.bfloat16),
    (9, 1, 1, 512, 1, torch.bfloat16, torch.bfloat16),
    (9, 1, 1, 512, 3, torch.bfloat16, torch.bfloat16),
    (9, 1, 1, 512, 7, torch.bfloat16, torch.bfloat16),
    (9, 1, 1, 960, 1, torch.bfloat16, torch.bfloat16),
    (9, 1, 1, 1024, 1, torch.bfloat16, torch.bfloat16),
    (9, 1, 1, 4600, 1, torch.bfloat16, torch.bfloat16),
    (9, 1, 1, 1, 512, torch.bfloat16, torch.bfloat16),
    (9, 1, 1, 1, 1024, torch.bfloat16, torch.bfloat16),
    (2, 3, 3, 5001, 5001, torch.bfloat16, torch.bfloat16),
]

_SUPPORTED_DEVICES = (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5)


@pytest.mark.skipif(get_ascend_device_type() not in _SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
@pytest.mark.parametrize(
    "seq_len, num_heads_qk, num_heads_v, head_qk_dim, head_v_dim, qkvz_dtype, ba_dtype",
    TEST_CASES,
)
def test_fused_qkvzba_split_reshape_cat(
    seq_len,
    num_heads_qk,
    num_heads_v,
    head_qk_dim,
    head_v_dim,
    qkvz_dtype,
    ba_dtype,
):
    torch.random.manual_seed(0)
    device = "npu"

    projected_states_qkvz = torch.randn(
        seq_len, 2 * head_qk_dim * num_heads_qk + 2 * head_v_dim * num_heads_v, dtype=qkvz_dtype, device=device
    )
    projected_states_ba = torch.randn(seq_len, 2 * num_heads_v, dtype=ba_dtype, device=device)

    mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat(
        projected_states_qkvz.clone(),
        projected_states_ba.clone(),
        num_heads_qk,
        num_heads_v,
        head_qk_dim,
        head_v_dim,
    )

    mixed_qkv_ref, z_ref, b_ref, a_ref = fused_qkvzba_split_reshape_cat_torch_ref(
        projected_states_qkvz,
        projected_states_ba,
        num_heads_qk,
        num_heads_v,
        head_qk_dim,
        head_v_dim,
    )

    validate_cmp(mixed_qkv, mixed_qkv_ref)
    validate_cmp(z, z_ref)
    validate_cmp(b, b_ref)
    validate_cmp(a, a_ref)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(get_ascend_device_type() not in _SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
def test_fused_qkvzba_fallback_no_aliasing_and_opcheck_npu():
    """Verify CustomOp schema/FakeTensor opcheck and input-output storage isolation on NPU."""
    device = "npu"
    for seq_len, h_qk, h_v, d_qk, d_v, dt in [
        (1, 1, 64, 128, 512, torch.float32),
        (2, 1, 64, 128, 512, torch.float32),
        (1, 16, 32, 128, 128, torch.bfloat16),
        (8, 16, 32, 128, 128, torch.bfloat16),
    ]:
        qkvz = torch.randn(seq_len, 2 * h_qk * d_qk + 2 * h_v * d_v, dtype=dt, device=device)
        ba = torch.randn(seq_len, 2 * h_v, dtype=dt, device=device)
        torch.library.opcheck(
            torch.ops.vllm.ascend_fused_qkvzba_split_reshape_cat.default,
            (qkvz, ba, h_qk, h_v, d_qk, d_v),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
        )
        qkvz_orig = qkvz.clone()
        ba_orig = ba.clone()
        outs = fused_qkvzba_split_reshape_cat(qkvz, ba, h_qk, h_v, d_qk, d_v)
        refs = fused_qkvzba_split_reshape_cat_torch_ref(qkvz_orig, ba_orig, h_qk, h_v, d_qk, d_v)
        in_ptrs = {qkvz.untyped_storage().data_ptr(), ba.untyped_storage().data_ptr()}
        for out_cal, out_ref in zip(outs, refs):
            validate_cmp(out_cal, out_ref)
            assert out_cal.untyped_storage().data_ptr() not in in_ptrs
            out_cal.fill_(123.0)
        validate_cmp(qkvz, qkvz_orig)
        validate_cmp(ba, ba_orig)


@pytest.mark.skipif(get_ascend_device_type() not in _SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
def test_fused_qkvzba_a2_a3_offline_compile_and_int64_column_ir():
    """Verify selected tilings compile for both A2 and A3 targets and column IR uses i64."""
    gpu_target_cls = triton.backends.compiler.GPUTarget
    targets = [gpu_target_cls("npu", "Ascend910B3", 0), gpu_target_cls("npu", "Ascend910_9391", 0)]
    compile_cases = [
        (9, 1, 1, 512, 1, "*bf16", 2),
        (9, 1, 1, 960, 1, "*bf16", 2),
        (9, 1, 1, 1024, 1, "*bf16", 2),
        (9, 1, 1, 512, 7, "*bf16", 2),
        (9, 1, 1, 1, 1024, "*bf16", 2),
        (9, 4096, 4096, 1, 1, "*bf16", 2),
    ]
    for rows, h_qk, h_v, d_qk, d_v, ptr_ty, esize in compile_cases:
        til = qkvzba_mod._select_qkvzba_tiling(rows, h_qk, h_v, d_qk, d_v, esize, esize, 196608, 40)
        assert til is not None
        hc, rpi, _, sba = til
        for tgt in targets:
            src = triton.compiler.ASTSource(
                fn=qkvzba_mod.fused_qkvzba_split_reshape_cat_kernel,
                signature={
                    "mixed_qkv_ptr": ptr_ty,
                    "z_ptr": ptr_ty,
                    "b_ptr": ptr_ty,
                    "a_ptr": ptr_ty,
                    "mixed_qkvz_ptr": ptr_ty,
                    "mixed_ba_ptr": ptr_ty,
                    "total_rows": "i32",
                    "total_tasks": "i32",
                },
                constexprs={
                    "NUM_HEADS_QK": h_qk,
                    "NUM_HEADS_V": h_v,
                    "HEAD_QK": d_qk,
                    "HEAD_V": d_v,
                    "HEAD_CHUNK": hc,
                    "ROWS_PER_ITER": rpi,
                    "SPLIT_BA_BY_CHUNK": sba,
                },
            )
            triton.compile(src, target=tgt)

    # Verify ultra-wide single-row (1, 65536, 1048576, 9216, 576) emits zero i32 arith.muli
    wide_til = qkvzba_mod._select_qkvzba_tiling(1, 65536, 1048576, 9216, 576, 2, 2, 196608, 40)
    assert wide_til == (1, 1, 40, True)
    cc = triton.compile(
        triton.compiler.ASTSource(
            fn=qkvzba_mod.fused_qkvzba_split_reshape_cat_kernel,
            signature={
                "mixed_qkv_ptr": "*bf16",
                "z_ptr": "*bf16",
                "b_ptr": "*bf16",
                "a_ptr": "*bf16",
                "mixed_qkvz_ptr": "*bf16",
                "mixed_ba_ptr": "*bf16",
                "total_rows": "i32",
                "total_tasks": "i32",
            },
            constexprs={
                "NUM_HEADS_QK": 65536,
                "NUM_HEADS_V": 1048576,
                "HEAD_QK": 9216,
                "HEAD_V": 576,
                "HEAD_CHUNK": 1,
                "ROWS_PER_ITER": 1,
                "SPLIT_BA_BY_CHUNK": True,
            },
        ),
        target=targets[0],
    )
    i32_muli = [ln for ln in cc.asm["ttadapter"].splitlines() if "arith.muli" in ln and ": i32" in ln]
    assert not i32_muli, f"Found unexpected 32-bit arith.muli in compiled IR: {i32_muli}"


@pytest.mark.skipif(get_ascend_device_type() not in _SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
def test_fused_qkvzba_non_contiguous_and_special_bit_patterns():
    """Verify non-contiguous views and IEEE-754 special bit patterns (+/-0.0, +/-inf, subnormal, NaN)."""
    torch.random.manual_seed(42)
    device = "npu"
    seq_len, h_qk, h_v, d_qk, d_v = 13, 4, 8, 128, 128
    qkvz_cols = 2 * h_qk * d_qk + 2 * h_v * d_v
    ba_cols = 2 * h_v

    padded_qkvz = torch.randn(seq_len, qkvz_cols + 32, dtype=torch.float16, device=device)
    padded_ba = torch.randn(seq_len, ba_cols + 16, dtype=torch.float32, device=device)
    special_u16 = torch.tensor([0x0000, 0x8000, 0x7C00, 0xFC00, 0x0001, 0x7E01, 0xFE13], dtype=torch.uint16)
    special_u32 = torch.tensor(
        [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x00000001, 0x7FC00123, 0xFFC00456], dtype=torch.uint32
    )
    padded_qkvz.view(torch.uint16)[0, : len(special_u16)] = special_u16.to(device)
    padded_ba.view(torch.uint32)[0, : len(special_u32)] = special_u32.to(device)

    qkvz_view = padded_qkvz[:, :qkvz_cols]
    ba_view = padded_ba[:, :ba_cols]
    assert not qkvz_view.is_contiguous() and not ba_view.is_contiguous()

    actual = fused_qkvzba_split_reshape_cat(qkvz_view, ba_view, h_qk, h_v, d_qk, d_v)
    expected = fused_qkvzba_split_reshape_cat_torch_ref(
        qkvz_view.contiguous(), ba_view.contiguous(), h_qk, h_v, d_qk, d_v
    )
    for out_cal, out_ref in zip(actual, expected):
        validate_cmp(out_cal, out_ref)
        nan_mask = torch.isnan(out_ref)
        assert torch.equal(torch.isnan(out_cal), nan_mask)
        raw_dtype = torch.uint16 if out_cal.element_size() == 2 else torch.uint32
        assert torch.equal(out_cal[~nan_mask].view(raw_dtype), out_ref.contiguous()[~nan_mask].view(raw_dtype))


@pytest.mark.skipif(get_ascend_device_type() not in _SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
def test_fused_qkvzba_int64_row_and_column_offsets():
    """Verify >2^31 - 1 element offsets across both multi-row strides and single-row columns."""
    torch.random.manual_seed(7)
    device = "npu"

    # 1. Multi-row >2^31 - 1 offsets on mixed_qkvz (4.87B), mixed_qkv (2.70B), and z (2.16B)
    long_seq, wide_hqk, wide_hv, wide_d = 33000, 16, 128, 512
    qkvz_cols = 2 * wide_hqk * wide_d + 2 * wide_hv * wide_d
    ba_cols = 2 * wide_hv

    wide_qkvz = torch.empty((long_seq, qkvz_cols), dtype=torch.bfloat16, device=device)
    wide_ba = torch.empty((long_seq, ba_cols), dtype=torch.bfloat16, device=device)
    probe_slices = [slice(0, 16), slice(14560, 14576), slice(32760, 33000)]
    for sl in probe_slices:
        wide_qkvz[sl] = torch.randn((sl.stop - sl.start, qkvz_cols), dtype=torch.bfloat16, device=device)
        wide_ba[sl] = torch.randn((sl.stop - sl.start, ba_cols), dtype=torch.bfloat16, device=device)

    actual_wide = fused_qkvzba_split_reshape_cat(wide_qkvz, wide_ba, wide_hqk, wide_hv, wide_d, wide_d)
    for sl in probe_slices:
        expected_slice = fused_qkvzba_split_reshape_cat_torch_ref(
            wide_qkvz[sl], wide_ba[sl], wide_hqk, wide_hv, wide_d, wide_d
        )
        for out_cal, out_ref in zip(actual_wide, expected_slice):
            validate_cmp(out_cal[sl], out_ref)

    del wide_qkvz, wide_ba, actual_wide
    gc.collect()
    torch.npu.empty_cache()

    # 2. Single-row ultra-wide column offsets >2^31 - 1 executing the Triton kernel (no fallback):
    # H_qk=131072, H_v=1048576, D=1024 -> v_per_qk=8, single-row mixed_qkvz has 2,415,919,104 elements (>2^31 - 1),
    # and _select_qkvzba_tiling selects (2, 1, 40, True) on 192 KiB UB.
    col_hqk, col_hv, col_d = 131072, 1048576, 1024
    v_per_qk = col_hv // col_hqk
    per_head_qkvz = 2 * col_d + 2 * v_per_qk * col_d
    per_head_ba = 2 * v_per_qk
    qkvzba_mod.init_device_properties_triton()
    selected_tiling = qkvzba_mod._select_qkvzba_tiling(
        1,
        col_hqk,
        col_hv,
        col_d,
        col_d,
        2,
        2,
        qkvzba_mod.get_ub_size_bytes(),
        qkvzba_mod.get_vectorcore_num(),
    )
    assert selected_tiling is not None, "Ultra-wide column offset test must exercise the Triton kernel, not fallback"

    row_qkvz = torch.empty((1, col_hqk * per_head_qkvz), dtype=torch.bfloat16, device=device)
    row_ba = torch.empty((1, 2 * col_hv), dtype=torch.bfloat16, device=device)
    # Populate head chunks straddling 2^31 - 1 (head 116508..116516 -> offset ~2.14748B) and the tail (>2.415B)
    tail_heads = 16
    cross_start = (2**31 // per_head_qkvz) - 4
    for h_start in (cross_start, col_hqk - tail_heads):
        h_stop = h_start + tail_heads
        row_qkvz[:, h_start * per_head_qkvz : h_stop * per_head_qkvz] = torch.randn(
            (1, tail_heads * per_head_qkvz), dtype=torch.bfloat16, device=device
        )
        row_ba[:, h_start * per_head_ba : h_stop * per_head_ba] = torch.randn(
            (1, tail_heads * per_head_ba), dtype=torch.bfloat16, device=device
        )

    with patch.object(
        qkvzba_mod,
        "_torch_qkvzba_split_reshape_cat",
        side_effect=AssertionError("Unexpected PyTorch fallback in Triton column-offset test"),
    ):
        mqkv_1, z_1, b_1, a_1 = fused_qkvzba_split_reshape_cat(row_qkvz, row_ba, col_hqk, col_hv, col_d, col_d)

    q_total = col_hqk * col_d
    tail_v = tail_heads * v_per_qk
    for h_start in (cross_start, col_hqk - tail_heads):
        h_stop = h_start + tail_heads
        v_start = h_start * v_per_qk
        v_stop = v_start + tail_v
        ref_mqkv, ref_z, ref_b, ref_a = fused_qkvzba_split_reshape_cat_torch_ref(
            row_qkvz[:, h_start * per_head_qkvz : h_stop * per_head_qkvz],
            row_ba[:, h_start * per_head_ba : h_stop * per_head_ba],
            tail_heads,
            tail_v,
            col_d,
            col_d,
        )
        validate_cmp(mqkv_1[:, h_start * col_d : h_stop * col_d], ref_mqkv[:, : tail_heads * col_d])
        validate_cmp(
            mqkv_1[:, q_total + h_start * col_d : q_total + h_stop * col_d],
            ref_mqkv[:, tail_heads * col_d : 2 * tail_heads * col_d],
        )
        validate_cmp(
            mqkv_1[:, 2 * q_total + v_start * col_d : 2 * q_total + v_stop * col_d],
            ref_mqkv[:, 2 * tail_heads * col_d :],
        )
        validate_cmp(z_1[:, v_start:v_stop, :], ref_z)
        validate_cmp(b_1[:, v_start:v_stop], ref_b)
        validate_cmp(a_1[:, v_start:v_stop], ref_a)

    del row_qkvz, row_ba, mqkv_1, z_1, b_1, a_1
    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(get_ascend_device_type() not in _SUPPORTED_DEVICES, reason="Requires Ascend A2/A3/A5")
def test_fused_qkvzba_dynamo_aot_no_clone_and_npu_graph_replay():
    """Verify AOTAutograd emits zero buffer clones under dynamic Dynamo and NPUGraph replays bit-exact."""
    torch.random.manual_seed(123)
    device = "npu"
    h_qk, h_v, d_qk, d_v = 16, 32, 128, 128
    qkvz_cols = 2 * h_qk * d_qk + 2 * h_v * d_v
    ba_cols = 2 * h_v

    captured_fw_graphs: list[torch.fx.Graph] = []

    def _inspecting_aot_backend(gm: torch.fx.GraphModule, example_inputs):
        def _fw_compiler(fw_gm: torch.fx.GraphModule, _fw_inputs):
            captured_fw_graphs.append(fw_gm.graph)
            return fw_gm.forward

        return aot_module_simplified(gm, example_inputs, fw_compiler=_fw_compiler)

    compiled_fn = torch.compile(
        lambda x, y: fused_qkvzba_split_reshape_cat(x, y, h_qk, h_v, d_qk, d_v),
        backend=_inspecting_aot_backend,
        fullgraph=True,
        dynamic=True,
    )
    for seq in (7, 8, 9, 64):
        x = torch.randn(seq, qkvz_cols, dtype=torch.bfloat16, device=device)
        y = torch.randn(seq, ba_cols, dtype=torch.bfloat16, device=device)
        outs = compiled_fn(x, y)
        refs = fused_qkvzba_split_reshape_cat_torch_ref(x, y, h_qk, h_v, d_qk, d_v)
        for out_cal, out_ref in zip(outs, refs):
            validate_cmp(out_cal, out_ref)

    # Crossing the 8->9 head-split threshold must reuse one single AOT graph.
    assert len(captured_fw_graphs) == 1
    for seq in (0, 1):
        x = torch.randn(seq, qkvz_cols, dtype=torch.bfloat16, device=device)
        y = torch.randn(seq, ba_cols, dtype=torch.bfloat16, device=device)
        outs = compiled_fn(x, y)
        refs = fused_qkvzba_split_reshape_cat_torch_ref(x, y, h_qk, h_v, d_qk, d_v)
        for out_cal, out_ref in zip(outs, refs):
            validate_cmp(out_cal, out_ref)

    for g in captured_fw_graphs:
        clone_nodes = [n for n in g.nodes if "clone" in str(n.target)]
        assert not clone_nodes, f"Unexpected AOT clone nodes in forward graph: {clone_nodes}"

    static_x = torch.randn(8, qkvz_cols, dtype=torch.bfloat16, device=device)
    static_y = torch.randn(8, ba_cols, dtype=torch.bfloat16, device=device)
    _ = fused_qkvzba_split_reshape_cat(static_x, static_y, h_qk, h_v, d_qk, d_v)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        graph_outs = fused_qkvzba_split_reshape_cat(static_x, static_y, h_qk, h_v, d_qk, d_v)
    torch.npu.synchronize()

    replay_x = torch.randn_like(static_x)
    replay_y = torch.randn_like(static_y)
    static_x.copy_(replay_x)
    static_y.copy_(replay_y)
    graph.replay()
    torch.npu.synchronize()

    replay_refs = fused_qkvzba_split_reshape_cat_torch_ref(replay_x, replay_y, h_qk, h_v, d_qk, d_v)
    for out_cal, out_ref in zip(graph_outs, replay_refs):
        validate_cmp(out_cal, out_ref)

    gc.collect()
    torch.npu.empty_cache()
