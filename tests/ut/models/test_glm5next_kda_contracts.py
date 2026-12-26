# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_ascend.models.glm5next.ops.kda as kda
import vllm_ascend.ops.kda as kda_ops
from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata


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
    layer.pcp_size, layer.projection_tp = 8, None
    layer.conv_size = 4
    layer.kernel_config = SimpleNamespace(enable_jit_warmup=False)
    registry = JitWarmupRegistry(SimpleNamespace(kernel_config=layer.kernel_config))
    prefill_warmup = MagicMock()
    conv_warmup = MagicMock()
    for module, exports in (
        ("prefill", SimpleNamespace(register_kda_prefill_warmup=prefill_warmup)),
        ("causal_conv1d", SimpleNamespace(register_kda_conv_warmup=conv_warmup)),
    ):
        monkeypatch.setitem(sys.modules, f"vllm_ascend.ops.tilelang.kda.{module}", exports)
    monkeypatch.setattr(model_kda, "is_ascend_tilelang_available", lambda: True)

    def bind(kv_cache):
        bind_kv_cache_to_layers({"kda": kv_cache}, {"kda": layer})

    with registry.activate():
        bind(cache)
        layer.kernel_config.enable_jit_warmup = True
        with override_mrv2_in_profile_run(True):
            bind(profiling_cache)
        assert layer.kv_cache is profiling_cache
        prefill_warmup.assert_not_called()
        conv_warmup.assert_not_called()
        bind(cache)

    prefill_warmup.assert_called_once_with(state.device, 8, 128, stride, torch.bfloat16, state_dtype)
    conv_warmup.assert_called_once_with(state.device, 8, layer.conv_size)
    bind(cache)
    assert layer.tilelang_kda_prefill is prefill_warmup.return_value
    assert layer.tilelang_kda_conv is conv_warmup.return_value
    with registry.activate():
        bind(profiling_cache)
    prefill_warmup.assert_called_with(state.device, 8, 128, profiling_cache[1].stride(0), torch.bfloat16, torch.float32)
    assert layer.tilelang_kda_conv is None
    clear_layer_kv_caches([layer])
    assert layer.kv_cache == []
    layer.kernel_config.enable_jit_warmup = False
    bind(cache)
    assert layer.tilelang_kda_prefill is None and layer.tilelang_kda_conv is None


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


@pytest.mark.parametrize("direct_output", [False, True])
def test_upstream_recurrent_preserves_previous_checkpoint_for_shorter_verification(monkeypatch, direct_output):
    q, k, v, gate = torch.ones(4, 1, 2, 1, 128, dtype=torch.bfloat16).unbind()
    beta = torch.zeros(1, 2, 1, dtype=torch.bfloat16)
    state = torch.zeros(7, 1, 128, 128)
    starts = torch.tensor([0, 2], dtype=torch.int32)
    # Verify two tokens from checkpoint five. The second request is graph padding.
    slots = torch.tensor([[1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0]], dtype=torch.int32)
    accepted = torch.tensor([5, 1], dtype=torch.int32)
    a_log, bias = torch.zeros(1), torch.zeros(128)
    expected = torch.empty_like(q)
    upstream = MagicMock()
    upstream.fused_recurrent_kda.return_value = (expected, state)
    monkeypatch.setitem(sys.modules, "vllm.models.glm5next.nvidia.ops.third_party.kda", upstream)
    destination = torch.empty(1, 4, 1, 128, dtype=q.dtype) if direct_output else None
    writeback = MagicMock()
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
        a_log,
        bias,
        -4.0,
        accepted,
        output_buffer=destination,
        use_upstream_recurrent=True,
    )

    if direct_output:
        assert out is destination
        writeback.assert_called_once_with(expected, destination, starts)
    else:
        assert out is expected
        writeback.assert_not_called()
    upstream.fused_recurrent_kda.assert_called_once()
    args = upstream.fused_recurrent_kda.call_args.kwargs
    assert args["q"] is q and args["k"] is k and args["v"] is v
    assert args["initial_state"] is state and args["cu_seqlens"] is starts
    torch.testing.assert_close(args["ssm_state_indices"], slots[:1])
    torch.testing.assert_close(args["num_accepted_tokens"], torch.tensor([5], dtype=torch.int32))
    assert args["g"] is gate and args["beta"] is beta
    assert args["a_log"] is a_log and args["g_bias"] is bias
    assert args["compute_gate"] and args["sigmoid_beta"] and args["lower_bound"] == -4.0


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compact", [False, True])
def test_chunk_uses_host_descriptors_and_preserves_vk_cache(monkeypatch, state_dtype, compact):
    q = torch.ones(1, 3, 1, 128, dtype=torch.bfloat16)
    state = torch.arange(4 * 128 * 128, dtype=torch.float32).reshape(4, 1, 128, 128).to(state_dtype)
    saved = state.clone()
    indices = torch.tensor([3] if compact else [3, 1], dtype=torch.int32)
    has_initial = torch.tensor([True] if compact else [True, False])
    metadata = _chunk_metadata((0, 3) if compact else (0, 1, 3))

    def chunk(q_arg, k_arg, v, g, beta, scale, chunk_size, **kwargs):
        assert kwargs["state_v_first"] and kwargs["use_gate_in_kernel"] and kwargs["safe_gate"]
        assert kwargs["cu_seqlens"] is metadata.cu_seqlens_host
        assert kwargs["chunk_indices"] is metadata.chunk_indices_chunk64_host
        assert kwargs["initial_state"].dtype == torch.float32
        assert kwargs["use_qk_l2norm_in_kernel"] is True
        torch.testing.assert_close(kwargs["initial_state"][0], saved[3].float())
        if not compact:
            assert torch.count_nonzero(kwargs["initial_state"][1]) == 0
        torch.testing.assert_close(beta, torch.full_like(beta, 0.5))
        return v, torch.full_like(kwargs["initial_state"], 17)

    monkeypatch.setattr(kda_ops, "chunk_kda_fwd", chunk)
    l2norm = MagicMock(side_effect=AssertionError("CANN should normalize Q and K"))
    monkeypatch.setattr("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", l2norm)
    out = kda.chunk_kda(
        q, q, q, q, torch.zeros(1, 3, 1), state, indices, has_initial, metadata, torch.zeros(1), torch.zeros(128), -4
    )
    torch.testing.assert_close(out, q)
    assert (state[3] == 17).all()
    torch.testing.assert_close(state[[0, 2]], saved[[0, 2]])
    if compact:
        torch.testing.assert_close(state[1], saved[1])
    else:
        assert (state[1] == 17).all()


def _chunk_metadata(starts):
    return _build_non_spec_chunked_prefill_metadata(
        SimpleNamespace(build_chunk32_host_metadata=False),
        torch.tensor(starts, dtype=torch.int32),
        torch.device("cpu"),
        build_device_metadata=False,
    )


@pytest.mark.parametrize(
    ("tokens", "capturing", "route"),
    [
        (4096, False, "queued"),
        (4096, True, "direct"),
        (4160, False, "direct"),
        (4160, False, "unwarmed"),
        (4096, False, "native"),
    ],
)
def test_prefill_dispatch_preserves_glm_state_slots(monkeypatch, tokens, capturing, route):
    heads, dim = 16, 128
    q = torch.ones(1, tokens, heads, dim, dtype=torch.bfloat16)
    v = torch.full_like(q, 2)
    beta = torch.zeros(q.shape[:-1], dtype=q.dtype)
    state = torch.full((3, heads, dim, dim), 3.0)
    slots = torch.tensor([2, 0], dtype=torch.int32)
    flags = torch.tensor([True, False])
    metadata = _chunk_metadata((0, tokens // 2, tokens // 2, tokens))
    offsets = metadata.cu_seqlens_kern
    assert offsets == (0, tokens // 2, tokens)
    starts = torch.tensor(offsets, dtype=torch.int32)
    destination = torch.empty_like(v)
    queued = route == "queued"
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capturing, raising=False)

    def launch(q_arg, k, values, gate, raw_beta, cache, indices, initial, a_log, bias, bound, output, **batch):
        assert batch["cu_seqlens_host"] is offsets and batch["cu_tokens"] is starts
        assert batch["chunk_indices_host"] is metadata.chunk_indices_chunk64_host
        assert output is destination and cache is state and raw_beta is beta
        torch.testing.assert_close(indices, slots)
        torch.testing.assert_close(initial, flags)
        if route == "unwarmed":
            return None
        cache[indices[0]].add_(1)
        cache[indices[1]].fill_(2)
        return output.copy_(values)

    def compute(q_arg, k, values, gate, cann_beta, scale, chunk_size, *, initial_state, **kwargs):
        assert chunk_size == 64
        assert kwargs["cu_seqlens"] is offsets and kwargs["chunk_indices"] is metadata.chunk_indices_chunk64_host
        assert kwargs["state_v_first"] and kwargs["use_qk_l2norm_in_kernel"]
        assert kwargs["use_beta_sigmoid_in_kernel"] == queued
        torch.testing.assert_close(initial_state[:, 0, 0, 0], torch.tensor([3.0, 0.0]))
        if queued:
            assert cann_beta is beta
        else:
            torch.testing.assert_close(cann_beta, torch.full_like(beta, 0.5, dtype=torch.float32))
        return values, torch.stack((initial_state[0] + 1, initial_state[1] + 2))

    tilelang = MagicMock(side_effect=launch)
    native = MagicMock(side_effect=compute)
    monkeypatch.setattr(kda_ops, "chunk_kda_fwd", native)
    out = kda.chunk_kda(
        q,
        q,
        v,
        q,
        beta,
        state,
        slots,
        flags,
        metadata,
        torch.zeros(heads),
        torch.zeros(heads * dim),
        -5.0,
        tilelang_prefill=tilelang,
        prefill_query_start_loc=None if route == "native" else starts,
        output_buffer=destination,
    )
    assert tilelang.call_count == int(route in ("direct", "unwarmed"))
    assert native.call_count == int(route != "direct")
    assert out is (destination if route == "direct" else v)
    torch.testing.assert_close(out, v)
    expected_state = torch.tensor([2.0, 3.0, 4.0])[:, None, None, None].expand_as(state)
    torch.testing.assert_close(state, expected_state)
