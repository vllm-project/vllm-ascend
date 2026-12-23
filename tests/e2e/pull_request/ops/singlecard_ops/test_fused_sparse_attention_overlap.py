import math
from importlib import import_module

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

enable_custom_op()

KV_HEAD_DIM = 512
ROPE_HEAD_DIM = 64


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950 packed C8.")
@pytest.mark.parametrize(
    ("cache_dtype", "rows", "heads", "live"),
    [(torch.int8, 4, 8, 4), (torch.float8_e4m3fn, 65, 3, 64)],
)
@torch.inference_mode()
def test_a5_packed_c8_host_write_duplicate_read_and_padding(
    cache_dtype: torch.dtype, rows: int, heads: int, live: int
) -> None:
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    topk = 2048
    scale = 0.125

    def pack(values: torch.Tensor) -> torch.Tensor:
        latent = values.view(-1, 1, 1).expand(-1, 1, KV_HEAD_DIM).to(cache_dtype).contiguous()
        rope = torch.zeros(values.numel(), 1, ROPE_HEAD_DIM, dtype=torch.bfloat16)
        scales = torch.full((values.numel(), 1, 4), scale, dtype=torch.float32)
        return torch.cat((latent.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=-1)

    values = torch.ones(topk)
    values[130] = 2
    initial = pack(values)
    initial[130, 0, KV_HEAD_DIM : KV_HEAD_DIM + 2] = torch.ones(1, dtype=torch.bfloat16).view(torch.uint8)
    # Either missed Host read must remain visible after BF16 rounding at TopK 2048.
    replacement = pack(torch.tensor([64.0, 96.0]))
    key = initial.npu().view(cache_dtype)
    host = allocate_mapped_host(tuple(replacement.shape), cache_dtype)
    registration = host._hisparse_registration
    try:
        host.view(torch.uint8).copy_(replacement)
        host_npu = torch.ops._C_ascend.hisparse_mapped_host_view(host, registration.address_of(host))
        query = torch.zeros((rows, heads, KV_HEAD_DIM + ROPE_HEAD_DIM), dtype=torch.bfloat16, device="npu")
        indices = torch.full((rows, 1, topk), -1, dtype=torch.int32)
        indices[0, 0] = torch.arange(topk, dtype=torch.int32)
        indices[1, 0, :129] = indices[0, 0, :129]
        # Exclude the writer's destination so the duplicate has to read Host.
        indices[1, 0, 35] = 129
        # Include a valid hit in the padded tail. Only the live rows may produce output.
        indices[3:, 0, 0] = 0
        # Only the last live row has nonzero Q. The two keys differ in RoPE
        # and value, so a wrong query row or head changes the attention result.
        indices[live - 1, 0, 1] = 130
        logits = torch.zeros(heads)
        logits[0], logits[-1] = -8, 8
        query[live - 1, :, KV_HEAD_DIM] = (logits * math.sqrt(KV_HEAD_DIM + ROPE_HEAD_DIM)).bfloat16().npu()
        plan = torch.full((rows, 1, topk + 8), -1, dtype=torch.int32)
        plan[:, :, topk:] = 0
        plan[0, 0, topk] = 1 << 1  # Position 35, group 1.
        plan[0, 0, topk + 1] = -(1 << 31)  # Position 2047, group 63.
        plan[1, 0, topk] = 1 << 4  # Position 128, group 4.
        plan[0, 0, 35] = 0
        plan[0, 0, topk - 1] = 1
        plan[1, 0, 128] = -2
        q_end = torch.tensor([live], dtype=torch.int32, device="npu")
        kv_end = torch.tensor([topk], dtype=torch.int32, device="npu")

        output, maximum, sums = torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(
            query,
            key,
            indices.npu(),
            host_npu,
            plan.npu(),
            q_end,
            kv_end,
            1.0 / math.sqrt(KV_HEAD_DIM + ROPE_HEAD_DIM),
        )

        expected = torch.zeros((rows, heads), dtype=torch.bfloat16)
        expected[0] = scale * (topk - 3 + 2 + 64 + 96) / topk
        expected[1] = scale * (128 + 64) / 129
        expected[3 : live - 1] = scale
        expected[live - 1] = scale * (1 + logits.sigmoid())
        torch.testing.assert_close(
            output.cpu(), expected.unsqueeze(-1).expand(rows, heads, KV_HEAD_DIM), rtol=0, atol=0.001
        )
        assert maximum.numel() == sums.numel() == 0
        initial[[35, 2047]] = replacement
        torch.testing.assert_close(key.view(torch.uint8).cpu(), initial, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        host_npu = None
        registration.close()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950 packed C8.")
@torch.inference_mode()
def test_a5_packed_c8_row_zero_write_and_full_hit_replay() -> None:
    cache_dtype = torch.int8
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    topk = 128
    row_bytes = KV_HEAD_DIM + 2 * ROPE_HEAD_DIM + 16
    pristine = torch.zeros((topk, 1, row_bytes), dtype=torch.uint8)
    pristine[..., -16:] = torch.ones(topk, 1, 4, dtype=torch.float32).view(torch.uint8)
    replacement = pristine[:1].clone()
    replacement[..., :KV_HEAD_DIM] = torch.tensor([16], dtype=cache_dtype).view(torch.uint8)
    expected_key = pristine.clone()
    expected_key[0] = replacement[0]
    key = pristine.npu().view(cache_dtype)
    host = allocate_mapped_host(tuple(replacement.shape), cache_dtype)
    registration = host._hisparse_registration
    graph = torch.npu.NPUGraph()
    args = None
    try:
        host.view(torch.uint8).copy_(replacement)
        host_npu = torch.ops._C_ascend.hisparse_mapped_host_view(host, registration.address_of(host))
        query = torch.zeros((1, 8, KV_HEAD_DIM + ROPE_HEAD_DIM), dtype=torch.bfloat16, device="npu")
        indices = torch.full((1, 1, topk), -1, dtype=torch.int32)
        indices[..., :64] = torch.arange(64, dtype=torch.int32)
        plan = torch.full((1, 1, topk + 8), -1, dtype=torch.int32)
        plan[..., topk:] = 0
        plan[..., 0] = 0
        plan[..., topk] = 1
        indices, plan = indices.npu(), plan.npu()
        # Production takes a one-element view of the preallocated query-end table.
        q_end = torch.arange(65, dtype=torch.int32, device="npu")[1:2]
        kv_end = torch.tensor([topk], dtype=torch.int32, device="npu")

        args = (query, key, indices, host_npu, plan, q_end, kv_end, 0.125)

        def check(output: torch.Tensor) -> None:
            reference = torch.full((1, 8, KV_HEAD_DIM), 0.25, dtype=torch.bfloat16)
            torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
            torch.testing.assert_close(key.view(torch.uint8).cpu(), expected_key, rtol=0, atol=0)

        check(torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(*args)[0])
        with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
            output = torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(*args)[0]
        key.view(torch.uint8).copy_(pristine.npu())
        graph.replay()
        check(output)
        # The captured addresses stay fixed when the next step is all hit.
        plan[..., 0] = -1
        plan[..., topk] = 0
        host.view(torch.uint8).zero_()
        graph.replay()
        check(output)

        # With a single head and no live KV, trailing vector cores have no output to clear.
        indices.fill_(-1)
        kv_end.zero_()
        empty, _, _ = torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(
            query[:, :1], key, indices, host_npu, plan, q_end, kv_end, 0.125
        )
        torch.testing.assert_close(empty.cpu(), torch.zeros((1, 1, KV_HEAD_DIM), dtype=query.dtype), rtol=0, atol=0)
        torch.testing.assert_close(key.view(torch.uint8).cpu(), expected_key, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        graph.reset()
        args = None
        host_npu = None
        registration.close()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950 packed C8.")
@torch.inference_mode()
def test_a5_packed_c8_rejects_short_cache_and_invalid_plan() -> None:
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    query = torch.zeros((1, 8, 576), dtype=torch.bfloat16, device="npu")
    key = torch.zeros((128, 1, 656), dtype=torch.int8, device="npu")
    indices = torch.zeros((1, 1, 256), dtype=torch.int32, device="npu")
    plan = torch.full((1, 1, 264), -1, dtype=torch.int32, device="npu")
    q_end = torch.tensor([1], dtype=torch.int32, device="npu")
    kv_end = torch.tensor([128], dtype=torch.int32, device="npu")
    with pytest.raises(RuntimeError, match="at least topk physical cache rows"):
        torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(query, key, indices, key, plan, q_end, kv_end, 0.125)
    for k, width, reason in ((128, 128, "plan must"), (128, 135, "plan must"), (127, 135, "multiple of 8")):
        with pytest.raises(RuntimeError, match=reason):
            torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(
                query, key, indices[..., :k], key, plan[..., :width], q_end, kv_end, 0.125
            )
