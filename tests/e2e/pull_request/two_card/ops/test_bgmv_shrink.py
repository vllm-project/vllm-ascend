# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.e2e.common.lora_shrink import (
    DEVICE_TYPE,
    IS_310P,
    SUPPORTED_DEVICES,
    bgmv_expand_cpu_impl,
    bgmv_shrink_cpu_impl,
    cleanup_npu,
    sgmv_expand_cpu_impl,
    sgmv_shrink_cpu_impl,
    test_bgmv_shrink,
    test_bgmv_shrink_h2049_analytical_cancellation,
    test_bgmv_shrink_sentinel_and_4d_weight,
    test_lora_expand_bindings,
    test_lora_ops_u32_dim_bounds,
    test_lora_shrink_empty_batch,
    test_lora_shrink_invalid_inputs,
    test_lora_shrink_npu_graph,
    test_lora_shrink_oob_adapter_id,
    test_lora_shrink_storage_overlap_rejected,
    test_sgmv_shrink,
    tolerances,
)

__all__ = [
    "test_bgmv_shrink",
    "test_bgmv_shrink_h2049_analytical_cancellation",
    "test_bgmv_shrink_sentinel_and_4d_weight",
    "test_lora_expand_bindings",
    "test_lora_ops_non_current_device",
    "test_lora_ops_u32_dim_bounds",
    "test_lora_shrink_empty_batch",
    "test_lora_shrink_invalid_inputs",
    "test_lora_shrink_npu_graph",
    "test_lora_shrink_oob_adapter_id",
    "test_lora_shrink_storage_overlap_rejected",
    "test_sgmv_shrink",
]


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="LoRA direct kernels are registered only in A2/A3/310P builds",
)
@torch.inference_mode()
def test_lora_ops_non_current_device() -> None:
    if torch.npu.device_count() < 2:
        pytest.skip("Requires >= 2 NPUs to verify NPUGuard execution on a non-current device")

    torch.manual_seed(6)
    dtype = torch.float16 if IS_310P else torch.bfloat16
    dev_cur = torch.device("npu", 0)
    dev_target = torch.device("npu", 1)

    batch_size = 16
    hidden_in = 128
    lora_rank = 16
    x = torch.randn([batch_size, hidden_in], dtype=dtype)
    w_s = torch.randn([2, lora_rank, hidden_in], dtype=dtype)
    indices = torch.tensor([i % 2 for i in range(batch_size)], dtype=torch.int64)
    seq_len = torch.tensor([8, 8], dtype=torch.int64)
    lora_ids = torch.tensor([0, 1], dtype=torch.int64)
    y_b = torch.zeros([batch_size, lora_rank], dtype=torch.float32)
    y_s = torch.zeros([batch_size, lora_rank], dtype=torch.float32)

    w_e = torch.randn([2, hidden_in, lora_rank], dtype=dtype)
    y_eb = torch.randn([batch_size, hidden_in], dtype=dtype)
    y_es = y_eb.clone()

    ref_sb = bgmv_shrink_cpu_impl(x, w_s, indices, y_b, 0.5)
    ref_ss = sgmv_shrink_cpu_impl(x, w_s, lora_ids, seq_len, y_s, 0.5)
    ref_eb = bgmv_expand_cpu_impl(ref_sb, w_e, indices, y_eb, 0, hidden_in)
    ref_es = sgmv_expand_cpu_impl(ref_ss, w_e, lora_ids, seq_len, y_es, 0, hidden_in)

    x_t = x.to(dev_target)
    ws_t = w_s.to(dev_target)
    we_t = w_e.to(dev_target)
    idx_t = indices.to(dev_target)
    seq_t = seq_len.to(dev_target)
    lid_t = lora_ids.to(dev_target)
    yb_t = y_b.to(dev_target)
    ys_t = y_s.to(dev_target)
    yeb_t = y_eb.to(dev_target)
    yes_t = y_es.to(dev_target)

    # Set current NPU to device 0 while tensors reside on device 1 to verify NPUGuard.
    with torch.npu.device(dev_cur):
        torch.ops._C_ascend.bgmv_shrink(x_t, ws_t, idx_t, yb_t, 0.5)
        torch.ops._C_ascend.sgmv_shrink(x_t, ws_t, lid_t, seq_t, ys_t, 0.5)
        torch.ops._C_ascend.bgmv_expand(yb_t, we_t, idx_t, yeb_t, 0, hidden_in)
        torch.ops._C_ascend.sgmv_expand(ys_t, we_t, lid_t, seq_t, yes_t, 0, hidden_in)
    torch.npu.synchronize(dev_target)

    atol, rtol = tolerances(dtype, hidden_in)
    torch.testing.assert_close(yb_t.cpu(), ref_sb, atol=atol, rtol=rtol)
    torch.testing.assert_close(ys_t.cpu(), ref_ss, atol=atol, rtol=rtol)
    exp_atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(yeb_t.cpu(), ref_eb, atol=exp_atol, rtol=1e-2)
    torch.testing.assert_close(yes_t.cpu(), ref_es, atol=exp_atol, rtol=1e-2)
    cleanup_npu()
