# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_ascend.models.glm5next.ops.kda as kda
import vllm_ascend.ops.kda as kda_ops
from vllm_ascend.models.glm5next.gdn_metadata import kda_host_chunk_indices


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_glm_cache_binding_registers_only_the_serving_layout(monkeypatch, state_dtype):
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
    from vllm.v1.worker.utils import clear_layer_kv_caches

    from vllm_ascend.ascend_forward_context import override_mrv2_in_profile_run
    from vllm_ascend.models.glm5next import kda as model_kda
    from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers

    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    layer.local_num_heads, layer.head_dim = 8, 128
    shape = (2, 8, 128, 128)
    stride = 8 * 128**2 + 128
    state = torch.empty_strided(shape, (stride, 128**2, 128, 1), dtype=state_dtype)
    cache = (torch.empty(2, 3, 8 * 128 * 3, dtype=torch.bfloat16), state)
    profiling_cache = (None, torch.empty(shape, dtype=torch.float32))
    layer.pcp_size, layer.projection_tp = 2, None
    registry = JitWarmupRegistry(SimpleNamespace(kernel_config=SimpleNamespace(enable_jit_warmup=True)))
    kernel = object()
    launch = object()

    def register(device, heads, head_dim, state_stride, dtype, cache_dtype):
        assert layer.kv_cache is cache
        JitWarmupRegistry.register(kernel, state_stride)
        return launch

    register_warmup = MagicMock(side_effect=register)
    monkeypatch.setattr(model_kda, "_supports_tilelang_kda_prefill", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.tilelang.kda_prefill",
        SimpleNamespace(register_kda_prefill_warmup=register_warmup),
    )
    layers = {"kda": layer}
    bind_kv_cache_to_layers({"kda": cache}, layers)
    register_warmup.assert_not_called()

    with registry.activate():
        with override_mrv2_in_profile_run(True):
            bind_kv_cache_to_layers({"kda": profiling_cache}, layers)
        assert layer.kv_cache is profiling_cache
        assert len(registry) == 0
        bind_kv_cache_to_layers({"kda": cache}, layers)

    register_warmup.assert_called_once_with(state.device, 8, 128, stride, torch.bfloat16, state_dtype)
    assert registry._registrations[kernel] == [((stride,), {})]
    assert layer.tilelang_kda_prefill is launch
    assert layer.tilelang_kda_conv is None

    clear_layer_kv_caches([layer])
    assert layer.kv_cache == []
    assert layer.tilelang_kda_prefill is None


@pytest.mark.parametrize(
    "accepted,qkv_padding,direct_output",
    [(None, 0, False), (None, 64, False), ([1, 2, 1], 0, False), ([1, 2, 1], 64, False), (None, 64, True)],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrent_raw_gates_rollback_slots_and_padding(monkeypatch, accepted, qkv_padding, direct_output, state_dtype):
    q, k, v = (torch.ones(1, 4, 1, 128 + qkv_padding * i, dtype=torch.bfloat16)[..., :128] for i in (1, 2, 3))
    gate = q * 2
    beta = torch.zeros(1, 4, 1, dtype=torch.bfloat16)
    state = torch.zeros(8, 1, 128, 128, dtype=state_dtype)
    starts = torch.tensor([0, 1, 3], dtype=torch.int32)
    slots = torch.tensor([[2, 3], [5, 6], [0, 0]], dtype=torch.int32)
    accepted_tensor = None if accepted is None else torch.tensor(accepted, dtype=torch.int32)

    def recurrent(q_arg, k_arg, v_arg, gate_arg, beta_arg, state_arg, *, cu_seqlens, ssm_state_indices, **kwargs):
        # Preserve each view's strides and storage without materializing Q/K/V.
        assert q_arg is q and k_arg is k and v_arg is v
        assert kwargs["use_gate_in_kernel"] and kwargs["use_beta_sigmoid_in_kernel"]
        assert kwargs["safe_gate"] and kwargs["lower_bound"] == -4.0
        assert state_arg is state
        torch.testing.assert_close(gate_arg, gate)
        torch.testing.assert_close(beta_arg, beta)
        assert cu_seqlens is starts
        torch.testing.assert_close(ssm_state_indices, slots[:2])
        assert kwargs["state_v_first"] and kwargs["inplace_final_state"]
        assert not kwargs["output_final_state"]
        if accepted_tensor is not None:
            torch.testing.assert_close(kwargs["num_accepted_tokens"], accepted_tensor[:2])
        result = q_arg.clone()
        result[:, 3:] = float("nan")
        return result, None

    monkeypatch.setattr(kda_ops, "recurrent_kda", recurrent)
    destination = torch.full((1, 8, 1, 128), float("nan"), dtype=q.dtype) if direct_output else None

    def writeback(source: torch.Tensor, target: torch.Tensor, ends: torch.Tensor) -> None:
        assert destination is not None
        assert target is destination and ends is starts
        assert torch.isnan(source[:, 3:]).all()
        target.zero_()
        target[:, :3].copy_(source[:, :3])

    monkeypatch.setattr(kda, "write_recurrent_output", writeback)
    out = kda.recurrent_kda(
        q,
        k,
        v,
        gate,
        beta,
        state,
        starts,
        slots,
        torch.zeros(1),
        torch.zeros(128),
        -4,
        accepted_tensor,
        output_buffer=destination,
    )
    if direct_output:
        assert out is destination
    torch.testing.assert_close(out[:, :3], q[:, :3])
    if direct_output:
        # write_recurrent_output zeroes the captured buffer before copying.
        assert torch.count_nonzero(out[:, 3:]) == 0
    else:
        # The recurrent kernel writes valid rows only; padding rows are owned
        # by the caller (index_copy_ / write_recurrent_output), so the sentinel
        # NaNs written by the kernel must survive unchanged.
        assert torch.isnan(out[:, 3:]).all()


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compact", [False, True])
def test_chunk_uses_host_descriptors_and_preserves_vk_cache(monkeypatch, state_dtype, compact):
    q = torch.ones(1, 3, 1, 128, dtype=torch.bfloat16)
    state = torch.arange(4 * 128 * 128, dtype=torch.float32).reshape(4, 1, 128, 128).to(state_dtype)
    saved = state.clone()
    indices = torch.tensor([3] if compact else [3, 1], dtype=torch.int32)
    has_initial = torch.tensor([True] if compact else [True, False])
    metadata = SimpleNamespace(
        cu_seqlens_host=(0, 3) if compact else (0, 1, 3),
        cu_seqlens_kern=None,
        chunk_indices_chunk64_host=(0, 0) if compact else (0, 0, 1, 0),
    )

    def chunk(q_arg, k_arg, v, g, beta, scale, chunk_size, **kwargs):
        assert kwargs["state_v_first"] and kwargs["use_gate_in_kernel"] and kwargs["safe_gate"]
        assert kwargs["cu_seqlens"] is metadata.cu_seqlens_host
        assert kwargs["chunk_indices"] is metadata.chunk_indices_chunk64_host
        assert kwargs["initial_state"].dtype == torch.float32
        assert kwargs["use_qk_l2norm_in_kernel"] is True
        assert l2norm.call_count == 0
        torch.testing.assert_close(kwargs["initial_state"][0], saved[3].float())
        if not compact:
            assert torch.count_nonzero(kwargs["initial_state"][1]) == 0
        torch.testing.assert_close(beta, torch.full_like(beta, 0.5))
        return v, torch.full_like(kwargs["initial_state"], 17)

    monkeypatch.setattr(kda_ops, "chunk_kda_fwd", chunk)
    l2norm = MagicMock(side_effect=lambda x: x)
    monkeypatch.setattr("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", l2norm)
    out = kda.chunk_kda(
        q, q, q, q, torch.zeros(1, 3, 1), state, indices, has_initial, metadata, torch.zeros(1), torch.zeros(128), -4
    )
    for call in l2norm.call_args_list:
        assert call.args[0].is_contiguous()
        torch.testing.assert_close(call.args[0], q)
    torch.testing.assert_close(out, q)
    assert (state[3] == 17).all()
    torch.testing.assert_close(state[0], saved[0])
    torch.testing.assert_close(state[2], saved[2])
    if compact:
        torch.testing.assert_close(state[1], saved[1])
    else:
        assert (state[1] == 17).all()


@pytest.mark.parametrize(
    ("route", "compact"), [("direct", False), ("direct", True), ("unwarmed", True), ("native", False)]
)
def test_prefill_dispatch_preserves_glm_state_slots(monkeypatch, route, compact):
    tokens, heads, dim = 4096, 8, 128
    q = torch.ones(1, tokens, heads, dim, dtype=torch.bfloat16)
    raw_beta = torch.zeros(q.shape[:-1], dtype=torch.bfloat16)
    state = torch.full((3, heads, dim, dim), 3, dtype=torch.float32)
    offsets = (0, 1, tokens)
    slots = torch.tensor([2, 0], dtype=torch.int32)
    has_state = torch.tensor([True, False])
    metadata = SimpleNamespace(
        cu_seqlens_host=(0, 1, 1, tokens) if compact else offsets,
        cu_seqlens_kern=offsets if compact else None,
        chunk_indices_chunk64_host=kda_host_chunk_indices(offsets, 64),
    )
    query_start_loc = torch.tensor(offsets, dtype=torch.int32)
    output_buffer = torch.empty_like(q)

    def launch(
        q,
        k,
        v,
        g,
        beta,
        cache,
        indices,
        initial,
        a_log,
        bias,
        bound,
        output,
        *,
        cu_seqlens_host,
        chunk_indices_host,
        cu_tokens,
    ):
        assert cache is state and output is output_buffer
        assert beta is raw_beta
        torch.testing.assert_close(indices, torch.tensor([2, 0], dtype=torch.int32))
        torch.testing.assert_close(initial, torch.tensor([True, False]))
        assert cu_seqlens_host is offsets
        assert chunk_indices_host is metadata.chunk_indices_chunk64_host
        assert cu_tokens is query_start_loc
        assert cu_tokens.tolist() == list(offsets)
        if route == "unwarmed":
            return None
        cache.index_fill_(0, indices.long(), 7)
        output.copy_(v)
        return output

    def compute(q, k, v, g, beta, initial, cu, chunk_ids, *args, **kwargs):
        assert cu is offsets and chunk_ids is metadata.chunk_indices_chunk64_host
        assert kwargs == {"lower_bound": -5.0, "use_qk_l2norm_in_kernel": True}
        torch.testing.assert_close(initial[:, 0, 0, 0], torch.tensor([3.0, 0.0]))
        torch.testing.assert_close(beta, torch.full_like(raw_beta, 0.5, dtype=torch.float32))
        return v, torch.full_like(initial, 7)

    tilelang = MagicMock(side_effect=launch)
    native = MagicMock(side_effect=compute)
    gather = MagicMock(wraps=kda.gather_initial_states)
    scatter = MagicMock(wraps=kda.scatter_states)
    monkeypatch.setattr(kda, "run_chunk_kda", native)
    monkeypatch.setattr(kda, "gather_initial_states", gather)
    monkeypatch.setattr(kda, "scatter_states", scatter)
    out = kda.chunk_kda(
        q,
        q,
        q,
        q,
        raw_beta,
        state,
        slots,
        has_state,
        metadata,
        torch.zeros(heads),
        torch.zeros(heads * dim),
        -5.0,
        tilelang_prefill=tilelang,
        prefill_query_start_loc=None if route == "native" else query_start_loc,
        output_buffer=output_buffer,
    )
    assert tilelang.call_count == int(route != "native")
    assert native.call_count == gather.call_count == scatter.call_count == int(route != "direct")
    assert out is (output_buffer if route == "direct" else q)
    torch.testing.assert_close(out, q)
    torch.testing.assert_close(state[:, 0, 0, 0], torch.tensor([7.0, 3.0, 7.0]))


@pytest.mark.parametrize(("tokens", "chunk_size"), [(4096, 64), (16384, 32)])
def test_fused_prefill_uses_compact_slots_and_raw_beta(monkeypatch, tokens, chunk_size):
    q = torch.empty(1, tokens, 16, 128, device="meta", dtype=torch.bfloat16)
    beta = torch.empty(q.shape[:-1], device="meta", dtype=q.dtype)
    slots = torch.tensor([2, 1], dtype=torch.int32)
    state = torch.full((4, 16, 128, 128), 3.0)
    offsets = (0, tokens // 2, tokens)
    indices = kda_host_chunk_indices(offsets, chunk_size)
    metadata = SimpleNamespace(
        cu_seqlens_host=(0, tokens // 2, tokens // 2, tokens),
        cu_seqlens_kern=offsets,
        chunk_indices_chunk32_host=indices if chunk_size == 32 else None,
        chunk_indices_chunk64_host=kda_host_chunk_indices(offsets, 64),
    )
    fused = MagicMock(return_value=(q, torch.stack([state[0] + 1, state[0] + 2])))
    monkeypatch.setattr(kda, "chunk_kda_fwd", fused)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    direct = MagicMock(return_value=q)
    flags = torch.tensor([True, False])
    args = (q, q, q, q, beta, state, slots, flags, metadata, torch.zeros(16), torch.zeros(2048), -5.0)
    cu_offsets = torch.tensor(offsets, dtype=torch.int32)
    kda.chunk_kda(*args, tilelang_prefill=direct, prefill_query_start_loc=cu_offsets, allow_chunk32=chunk_size == 32)
    direct.assert_not_called()
    fused_args, kwargs = fused.call_args
    assert fused_args[4] is beta and fused_args[6] == chunk_size
    assert kwargs["cu_seqlens"] is offsets and kwargs["chunk_indices"] is indices
    assert kwargs["state_v_first"] and kwargs["use_beta_sigmoid_in_kernel"] and kwargs["use_qk_l2norm_in_kernel"]
    torch.testing.assert_close(kwargs["initial_state"][:, 0, 0, 0], torch.tensor([3.0, 0.0]))
    torch.testing.assert_close(state[:, 0, 0, 0], torch.tensor([3.0, 5.0, 4.0, 3.0]))
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    kda.chunk_kda(*args, tilelang_prefill=direct, prefill_query_start_loc=cu_offsets, allow_chunk32=chunk_size == 32)
    direct.assert_called_once()
    fused.assert_called_once()
