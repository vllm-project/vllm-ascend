import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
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
    mixed_qkvz = mixed_qkvz.reshape(seq_len, num_heads_qk, qkvz_dim_t)
    mixed_ba = mixed_ba.reshape(seq_len, num_heads_qk, ba_dim_t)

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


# Real inference shapes (gqa_interleaved_layout=True, TP=1 and TP=4), generic
# FP16/BF16/FP32 shapes, v_heads_per_qk=1, and non-power-of-two masked dimensions
# exercising HAS_QK_MASK, HAS_V_MASK, and HAS_BA_MASK simultaneously.
TEST_CASES = [
    (0, 16, 128, 512, 512, torch.bfloat16),
    (1, 16, 128, 512, 512, torch.bfloat16),
    (4, 16, 128, 512, 512, torch.bfloat16),
    (8, 16, 128, 512, 512, torch.bfloat16),
    (17, 16, 128, 512, 512, torch.bfloat16),
    (16, 4, 32, 512, 512, torch.bfloat16),
    (63, 8, 32, 128, 64, torch.bfloat16),
    (32, 8, 32, 128, 64, torch.float16),
    (17, 8, 8, 128, 64, torch.bfloat16),
    (19, 6, 18, 96, 48, torch.bfloat16),
    (100, 8, 32, 128, 64, torch.bfloat16),
    (128, 8, 32, 128, 64, torch.float32),
    (64, 16, 128, 512, 512, torch.float32),
    (2048, 16, 128, 512, 512, torch.bfloat16),
    (128, 8, 32, 128, 64, torch.bfloat16),
]


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    "seq_len, num_heads_qk, num_heads_v, head_qk_dim, head_v_dim, dtype",
    TEST_CASES,
)
def test_fused_qkvzba_split_reshape_cat(
    seq_len,
    num_heads_qk,
    num_heads_v,
    head_qk_dim,
    head_v_dim,
    dtype,
):
    if num_heads_v % num_heads_qk != 0:
        pytest.skip("num_heads_v must be divisible by num_heads_qk")

    torch.random.manual_seed(0)
    device = "npu"

    projected_states_qkvz = torch.randn(
        seq_len, 2 * head_qk_dim * num_heads_qk + 2 * head_v_dim * num_heads_v, dtype=dtype, device=device
    )

    projected_states_ba = torch.randn(seq_len, 2 * num_heads_v, dtype=dtype, device=device)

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


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    "row_pad,inner_stride,ba_dtype", [(32, 1, torch.bfloat16), (1, 1, torch.float32), (0, 2, torch.bfloat16)]
)
def test_fused_qkvzba_split_reshape_cat_strided_and_mixed_dtypes(row_pad, inner_stride, ba_dtype):
    """Verify aligned/odd row-strided views, non-unit inner strides, and mixed QKVZ/BA dtypes."""
    torch.random.manual_seed(1)
    device = "npu"
    seq_len, num_heads_qk, num_heads_v, head_qk_dim, head_v_dim = 19, 6, 18, 96, 48
    qkvz_dim = 2 * head_qk_dim * num_heads_qk + 2 * head_v_dim * num_heads_v
    ba_dim = 2 * num_heads_v

    qkvz_backing = torch.randn(seq_len, qkvz_dim * inner_stride + row_pad, dtype=torch.bfloat16, device=device)
    ba_backing = torch.randn(seq_len, ba_dim * inner_stride + row_pad, dtype=ba_dtype, device=device)
    qkvz_view = qkvz_backing[:, : qkvz_dim * inner_stride : inner_stride]
    ba_view = ba_backing[:, : ba_dim * inner_stride : inner_stride]

    mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat(
        qkvz_view, ba_view, num_heads_qk, num_heads_v, head_qk_dim, head_v_dim
    )
    mixed_qkv_ref, z_ref, b_ref, a_ref = fused_qkvzba_split_reshape_cat_torch_ref(
        qkvz_view, ba_view, num_heads_qk, num_heads_v, head_qk_dim, head_v_dim
    )
    validate_cmp(mixed_qkv, mixed_qkv_ref)
    validate_cmp(z, z_ref)
    validate_cmp(b, b_ref)
    validate_cmp(a, a_ref)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    "seq_len, num_heads_qk, num_heads_v, head_qk_dim, head_v_dim, dtype",
    [
        (1, 16, 128, 512, 512, torch.bfloat16),
        (17, 16, 128, 512, 512, torch.bfloat16),
        (63, 8, 32, 128, 64, torch.bfloat16),
    ],
)
def test_fused_qkvzba_split_reshape_cat_npugraph(
    seq_len,
    num_heads_qk,
    num_heads_v,
    head_qk_dim,
    head_v_dim,
    dtype,
):
    torch.random.manual_seed(0)
    device = "npu"

    projected_states_qkvz = torch.randn(
        seq_len, 2 * head_qk_dim * num_heads_qk + 2 * head_v_dim * num_heads_v, dtype=dtype, device=device
    )
    projected_states_ba = torch.randn(seq_len, 2 * num_heads_v, dtype=dtype, device=device)

    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        # Warm up Triton compilation on the capture stream before graph capture.
        fused_qkvzba_split_reshape_cat(
            projected_states_qkvz, projected_states_ba, num_heads_qk, num_heads_v, head_qk_dim, head_v_dim
        )
    stream.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream), torch.npu.graph(graph, stream=stream):
        mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat(
            projected_states_qkvz, projected_states_ba, num_heads_qk, num_heads_v, head_qk_dim, head_v_dim
        )
    stream.synchronize()

    # Overwrite input buffers and replay the captured graph to verify dynamic data replay.
    projected_states_qkvz.normal_()
    projected_states_ba.normal_()
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()

    mixed_qkv_ref, z_ref, b_ref, a_ref = fused_qkvzba_split_reshape_cat_torch_ref(
        projected_states_qkvz, projected_states_ba, num_heads_qk, num_heads_v, head_qk_dim, head_v_dim
    )
    validate_cmp(mixed_qkv, mixed_qkv_ref)
    validate_cmp(z, z_ref)
    validate_cmp(b, b_ref)
    validate_cmp(a, a_ref)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
