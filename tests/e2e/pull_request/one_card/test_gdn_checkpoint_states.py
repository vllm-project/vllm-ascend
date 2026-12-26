# SPDX-License-Identifier: Apache-2.0
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.triton.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import enable_custom_op


@pytest.fixture(scope="module", autouse=True)
def _init_triton_device_properties() -> None:
    # Standalone kernel tests bypass the worker's device initialization.
    init_device_properties_triton()


@pytest.fixture(scope="module")
def _init_checkpoint_prefill_ops() -> None:
    # Registration must happen in this pytest process, as in worker startup.
    if not enable_custom_op():
        pytest.fail("GDN checkpoint prefill tests require the vllm-ascend custom ops extension")
    assert hasattr(torch.ops._C_ascend, "chunk_fwd_o_vllm"), (
        "The installed vllm-ascend extension does not register chunk_fwd_o_vllm"
    )


@pytest.mark.parametrize("cache_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_internal_state_matches_cache_roundtrip(cache_dtype):
    torch.manual_seed(17)
    device = "npu"
    k = torch.randn(1, 192, 2, 128, device=device, dtype=torch.bfloat16) * 0.01
    w = torch.randn_like(k) * 0.01
    u = torch.randn_like(k) * 0.01
    g = torch.zeros(1, 2, 192, device=device, dtype=torch.float32)
    initial = torch.randn(1, 2, 128, 128, device=device, dtype=torch.float32) * 0.01
    states = torch.empty_like(initial)
    _, _, full_final = chunk_gated_delta_rule_fwd_h(
        k,
        w,
        u,
        g,
        initial,
        True,
        checkpoint_output=states,
        checkpoint_offsets=torch.tensor([128], dtype=torch.int32, device=device),
        checkpoint_state_dtype=cache_dtype,
    )
    _, _, truncated = chunk_gated_delta_rule_fwd_h(
        k[:, :128].contiguous(),
        w[:, :128].contiguous(),
        u[:, :128].contiguous(),
        g[:, :, :128].contiguous(),
        initial,
        True,
    )
    assert full_final is not None and truncated is not None
    assert states.dtype == torch.float32
    torch.testing.assert_close(states.transpose(-1, -2), truncated.to(cache_dtype).float(), rtol=0, atol=0)
    _, _, resumed_final = chunk_gated_delta_rule_fwd_h(
        k[:, 128:].contiguous(),
        w[:, 128:].contiguous(),
        u[:, 128:].contiguous(),
        g[:, :, 128:].contiguous(),
        states.to(cache_dtype).transpose(-1, -2).contiguous(),
        True,
    )
    torch.testing.assert_close(resumed_final, full_final, rtol=1e-5, atol=1e-6)


def test_shared_exporter_preserves_ascend_conv_layout_and_mtp_slots():
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointExporter,
        MambaPrefillCheckpointMetadata,
    )

    device = "npu"
    raw = torch.arange(352 * 16, device=device, dtype=torch.float32).view(352, 16)
    conv = torch.full((5, 6, 16), -42.0, device=device)
    recurrent = torch.full((5, 2, 128, 128), -42.0, device=device)
    states = torch.randn(3, 2, 128, 128, device=device)
    checkpoint = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([64, 0, 128], dtype=torch.int32, device=device),
        state_indices=torch.tensor([2, 0, 4], dtype=torch.int64, device=device),
    )
    MambaPrefillCheckpointExporter(state_len=3).export(
        checkpoint,
        raw_qkv=raw,
        conv_state=conv.transpose(-1, -2),
        recurrent_checkpoint=states,
        recurrent_state=recurrent,
        cu_seqlens=torch.tensor([0, 96, 160, 352], dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(conv[2, :3], raw[61:64], rtol=0, atol=0)
    torch.testing.assert_close(conv[4, :3], raw[285:288], rtol=0, atol=0)
    torch.testing.assert_close(recurrent[2], states[0], rtol=0, atol=0)
    torch.testing.assert_close(recurrent[4], states[2], rtol=0, atol=0)
    assert (conv[:, 3:] == -42).all()
    assert (conv[0] == -42).all()
    assert (recurrent[0] == -42).all()


@pytest.mark.usefixtures("_init_checkpoint_prefill_ops")
@pytest.mark.parametrize("layout", ["head_first", "token_slice"])
@pytest.mark.parametrize("cache_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_checkpoint_prefill_matches_dense_inputs_and_restored_tail(layout, cache_dtype):
    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    from vllm_ascend.ops.triton.fla import chunk

    torch.manual_seed(23)
    lengths = [145, 65, 209]
    total, heads, dim = sum(lengths), 4, 128

    def strided_input():
        if layout == "head_first":
            return torch.randn(heads, total, dim, device="npu", dtype=torch.bfloat16).transpose(0, 1).unsqueeze(0)
        return torch.randn(1, total * 2, heads, dim, device="npu", dtype=torch.bfloat16)[:, ::2]

    q, k, v = (strided_input() for _ in range(3))
    assert not v.is_contiguous()
    g = -torch.rand(1, total * 2, heads, device="npu")[:, ::2] * 0.01
    beta = torch.rand(1, total * 2, heads, device="npu", dtype=torch.bfloat16)[:, ::2]
    initial = torch.randn(3, heads, dim, dim, device="npu", dtype=torch.float32) * 0.01
    cu_cpu = torch.tensor([0, 145, 210, total], dtype=torch.int32)
    cu = cu_cpu.to("npu")
    builder = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(linear_num_value_heads=heads)),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
        )
    )
    metadata = _build_non_spec_chunked_prefill_metadata(builder, cu_cpu, torch.device("npu"))
    offsets = torch.tensor([128, 0, 192], device="npu", dtype=torch.int32)
    snapshots = torch.full_like(initial, float("nan"))
    dense_snapshots = torch.full_like(initial, float("nan"))
    with (
        patch.object(chunk, "get_forward_context", return_value=SimpleNamespace(attn_metadata=None)),
        patch.object(chunk, "get_pcp_group", return_value=SimpleNamespace(world_size=1)),
    ):
        actual = chunk.chunk_gated_delta_rule_checkpoint(
            q,
            k,
            v,
            g,
            beta,
            initial,
            cu,
            metadata,
            snapshots,
            offsets,
            checkpoint_state_dtype=cache_dtype,
        )
        expected = chunk.chunk_gated_delta_rule_checkpoint(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.contiguous(),
            beta.contiguous(),
            initial,
            cu,
            metadata,
            dense_snapshots,
            offsets,
            checkpoint_state_dtype=cache_dtype,
        )
        # A real cache hit restores the cache dtype and computes only the tail;
        # no new checkpoint is created, but the recurrence must stay the same.
        tail_cu_cpu = torch.tensor([0, 17], dtype=torch.int32)
        tail_metadata = _build_non_spec_chunked_prefill_metadata(builder, tail_cu_cpu, torch.device("npu"))
        restored = chunk.chunk_gated_delta_rule_checkpoint(
            q[:, 128:145],
            k[:, 128:145],
            v[:, 128:145],
            g[:, 128:145],
            beta[:, 128:145],
            snapshots[:1].to(cache_dtype).transpose(-1, -2).contiguous(),
            tail_cu_cpu.to("npu"),
            tail_metadata,
            None,
            None,
            checkpoint_state_dtype=cache_dtype,
        )
    torch.testing.assert_close(restored[0], actual[0][:, 128:145], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(restored[1], actual[1][:1], rtol=1e-4, atol=1e-5)
    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(snapshots[[0, 2]], dense_snapshots[[0, 2]], rtol=1e-5, atol=1e-6)
    assert torch.isfinite(snapshots[[0, 2]]).all()
    assert torch.isnan(snapshots[1]).all()


def check_gdn_checkpoint_roundtrip(expect_fla: bool, *, at_end: bool = False):
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointExporter,
        MambaPrefillCheckpointMetadata,
    )

    from vllm_ascend.attention.gdn import _get_fla_gdn_prefill_op, use_fla_checkpoint_prefill
    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ops.gdn_checkpoint import (
        plan_fla_checkpoints,
        run_fla_checkpoint_prefill,
        run_gdn_checkpoint_prefill,
    )
    from vllm_ascend.ops.triton.fla import chunk
    from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states

    init_device_properties_triton()
    if expect_fla:
        assert use_fla_checkpoint_prefill(torch.bfloat16)
    if not expect_fla:
        assert enable_custom_op()
    torch.manual_seed(31)
    device = torch.device("npu")
    heads, dim = 2, 128
    lengths = [129, 64, 65] if at_end else [145, 65, 257]
    offsets = [128, 64 if at_end else 0, 64]
    starts = list(accumulate(lengths, initial=0))
    total = sum(lengths)
    builder = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(linear_num_value_heads=heads)),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
        )
    )
    q, k, v = (torch.randn(1, total, heads, dim, device=device, dtype=torch.bfloat16) * 0.1 for _ in range(3))
    g = torch.full((1, total, heads), -0.01, device=device)
    beta = torch.full((1, total, heads), 0.5, device=device, dtype=torch.bfloat16)
    initial = torch.randn(3, heads, dim, dim, device=device, dtype=torch.bfloat16) * 0.001
    raw = torch.randn(total, 16, device=device, dtype=torch.bfloat16)
    # Keep guard elements between physical pages of both caches.
    conv_pages = raw.new_full((5, 7, 16), -42)
    conv = conv_pages[:, :6]
    pages = initial.new_full((5, heads * dim * dim + 16), -42)
    cache = pages[:, :-16].view(5, heads, dim, dim)
    layer = SimpleNamespace(
        kv_cache=(conv, cache),
        _checkpoint_exporter=MambaPrefillCheckpointExporter(state_len=3),
        _ascend_checkpoint_workspace=torch.empty_like(initial, dtype=torch.float32),
    )
    cp = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor(offsets, device=device, dtype=torch.int32),
        state_indices=torch.tensor([2, 3 if at_end else 0, 4], device=device, dtype=torch.int32),
    )

    def run(cu, start, end, state, checkpoint):
        starts = torch.tensor(cu, dtype=torch.int32)
        chunks = _build_non_spec_chunked_prefill_metadata(builder, starts, device, build_device_metadata=not expect_fla)
        meta = SimpleNamespace(
            checkpoint=checkpoint,
            prefill_query_start_loc=starts.to(device),
            non_spec_prefill_metadata=SimpleNamespace(chunk=chunks),
        )
        inputs = [x[:, start:end] for x in (q, k, v, g, beta)]
        if expect_fla:
            op = _get_fla_gdn_prefill_op()
            if checkpoint is not None:
                meta.non_spec_prefill_metadata.fla_checkpoint_plan = plan_fla_checkpoints(
                    builder, lengths, offsets, device
                )
                # Check the actual FLA buffer, not just the exported values.
                first_ptr = None

                def record_final(*args, **kwargs):
                    nonlocal first_ptr
                    result = op(*args, **kwargs)
                    if first_ptr is None:
                        first_ptr = result[1].data_ptr()
                    return result

                with patch.object(layer, "_checkpoint_exporter", wraps=layer._checkpoint_exporter) as exporter:
                    result = run_fla_checkpoint_prefill(layer, meta, raw, *inputs, state, record_final)
                    exporter.export.assert_called_once()
                    saved = exporter.export.call_args.kwargs["recurrent_checkpoint"]
                    assert saved.dtype == cache.dtype and saved.data_ptr() == first_ptr
                return result
            return DeviceOperator.fla_gdn_prefill(*inputs, state, dim**-0.5, chunks, op)
        with (
            patch.object(chunk, "get_forward_context", return_value=SimpleNamespace(attn_metadata=None)),
            patch.object(chunk, "get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        ):
            return run_gdn_checkpoint_prefill(layer, meta, raw, *inputs, state)

    output, final = run(starts, 0, total, initial, cp)
    if at_end:
        # The middle row ends exactly at its checkpoint. Its state must
        # survive the update of the other two rows by the second FLA call.
        full, expected = run(starts, 0, total, initial, None)
        torch.testing.assert_close(cache[3], expected[1], rtol=0, atol=0)
        torch.testing.assert_close(conv[3, :3], raw[starts[2] - 3 : starts[2]], rtol=0, atol=0)
        torch.testing.assert_close(output, full, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(final, expected, rtol=1e-4, atol=1e-5)
    restored = gather_ssm_states(
        cache, cp.state_indices[::2].contiguous(), torch.ones(2, device=device, dtype=torch.bool)
    )
    for i, (row, page) in enumerate(((0, 2), (2, 4))):
        start, end = starts[row] + offsets[row], starts[row + 1]
        tail, last = run([0, end - start], start, end, restored[i : i + 1], None)
        torch.testing.assert_close(conv[page, :3], raw[start - 3 : start], rtol=0, atol=0)
        torch.testing.assert_close(tail, output[:, start:end], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(last, final[row : row + 1], rtol=1e-4, atol=1e-5)
    assert (cache[0] == -42).all() and (conv[0] == -42).all()
    assert (conv_pages[:, 3:] == -42).all()
    assert (pages[:, -16:] == -42).all()


@pytest.mark.parametrize("at_end", [False, True], ids=["direct", "mixed_end"])
def test_checkpoint_roundtrip(at_end):
    from vllm_ascend.attention.gdn import use_fla_checkpoint_prefill

    check_gdn_checkpoint_roundtrip(expect_fla=use_fla_checkpoint_prefill(torch.bfloat16), at_end=at_end)


@pytest.mark.parametrize(
    "lengths, offsets, pages",
    [
        ([145], [128], [3]),
        ([145, 512, 1800, 257, 2049, 83], [128, 384, 1792, 128, 1920, 0], [4, 3, 5, 1, 2, 0]),
        ([311, 129, 8, 17], [256, 0, 0, 0], [2, 0, 0, 0]),
        ([65, 145, 257], [0, 0, 192], [0, 0, 1]),
        ([145, 65, 257, 129], [128, 0, 64, 128], [4, 0, 1, 3]),
        ([96, 193, 145], [64, 128, 64], [2, 4, 1]),
        ([128, 65], [128, 0], [2, 0]),
    ],
)
def test_checkpoint_roundtrip_a5(lengths, offsets, pages):
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointExporter,
        MambaPrefillCheckpointMetadata,
    )
    from vllm.v1.attention.backend import CommonAttentionMetadata

    from vllm_ascend.attention.gdn import _get_fla_gdn_prefill_op, use_fla_checkpoint_prefill
    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
    from vllm_ascend.ops.gdn_checkpoint import plan_fla_checkpoints, run_fla_checkpoint_prefill
    from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states

    if not get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32):
        pytest.skip("A5 CHUNK32 checkpoint roundtrip requires FLA_GDN_PREFILL_CHUNK32")
    init_device_properties_triton()
    # v0.35 computes valid pages on device, so only main uses this
    # path automatically. Exercise the packed operator on both versions.
    assert use_fla_checkpoint_prefill(torch.bfloat16) is hasattr(CommonAttentionMetadata, "mamba_prefill_checkpoints")
    torch.manual_seed(25596)
    device = torch.device("npu")
    total = sum(lengths)
    qkv = torch.randn(1, 8, total, 128, device=device, dtype=torch.bfloat16) * 0.1
    q, k, v = [x.transpose(1, 2) for x in qkv.split([2, 2, 4], dim=1)]
    g = -torch.rand(1, total, 4, device=device) * 0.01
    beta = torch.randn(1, total, 4, device=device, dtype=torch.bfloat16)
    initial = torch.randn(len(lengths), 4, 128, 128, device=device, dtype=torch.bfloat16) * 0.001
    cache = initial.new_full((6, 4, 128, 128), -42)
    raw = qkv.new_empty(total, 16).normal_()
    conv = raw.new_full((6, 6, 16), -42)
    layer = SimpleNamespace(kv_cache=(conv, cache), _checkpoint_exporter=MambaPrefillCheckpointExporter(state_len=3))
    cp = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor(offsets, device=device, dtype=torch.int32),
        state_indices=torch.tensor(pages, device=device, dtype=torch.int32),
    )
    starts = list(accumulate(lengths, initial=0))
    starts_cpu = torch.tensor(starts, dtype=torch.int32)
    chunks = _build_non_spec_chunked_prefill_metadata(None, starts_cpu, device, build_device_metadata=False)
    plan = plan_fla_checkpoints(None, lengths, offsets, device)
    meta = SimpleNamespace(
        checkpoint=cp,
        prefill_query_start_loc=starts_cpu.to(device),
        non_spec_prefill_metadata=SimpleNamespace(chunk=chunks, fla_checkpoint_plan=plan),
    )
    op = _get_fla_gdn_prefill_op()
    inputs = q, k, v, g, beta
    output, final = run_fla_checkpoint_prefill(layer, meta, raw, *inputs, initial, op)

    def reference(start, end, state):
        cu = torch.tensor([0, end - start], dtype=torch.int32)
        chunks = _build_non_spec_chunked_prefill_metadata(None, cu, device, build_device_metadata=False)
        return DeviceOperator.fla_gdn_prefill(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            g[:, start:end],
            beta[:, start:end],
            state,
            128**-0.5,
            chunks,
            op,
        )

    # Restore in a different order from both packed rows and physical pages.
    active = [i for i in reversed(range(len(lengths))) if offsets[i]]
    ids = torch.tensor([pages[i] for i in active], device=device, dtype=torch.int32)
    restored = gather_ssm_states(cache, ids, torch.ones_like(ids, dtype=torch.bool))
    for row, (length, offset, page) in enumerate(zip(lengths, offsets, pages, strict=True)):
        start = starts[row]
        cut = start + (offset or length)
        first, state = reference(start, cut, initial[row : row + 1])
        torch.testing.assert_close(output[:, start:cut], first, rtol=0, atol=0)
        if offset:
            j = active.index(row)
            torch.testing.assert_close(restored[j : j + 1], state, rtol=0, atol=0)
            torch.testing.assert_close(conv[page, :3], raw[cut - 3 : cut], rtol=0, atol=0)
            if offset < length:
                tail, state = reference(cut, start + length, restored[j : j + 1])
                torch.testing.assert_close(output[:, cut : start + length], tail, rtol=0, atol=0)
        torch.testing.assert_close(final[row : row + 1], state, rtol=0, atol=0)
    assert (cache[0] == -42).all() and (conv[0] == -42).all()
    assert (conv[:, 3:] == -42).all()
