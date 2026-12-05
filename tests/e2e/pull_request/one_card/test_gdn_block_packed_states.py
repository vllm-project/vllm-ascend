# SPDX-License-Identifier: Apache-2.0
"""Compare GDN updates on dense and block-interleaved mutable states."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import causal_conv1d_fn, causal_conv1d_update
from fla_npu.ops.ascendc import recurrent_gated_delta_rule as native_recurrent_gated_delta_rule
from vllm.config.compilation import CUDAGraphMode
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import fused_recurrent_gated_delta_rule
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionMetadataBuilder,
    _build_actual_seq_lengths,
)
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.models.qwen4_exp.cache_config import make_slab_view
from vllm_ascend.ops.triton.mamba.causal_conv1d import causal_conv1d_update_varlen
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_


@pytest.fixture
def states(request):
    torch.manual_seed(1234)
    device = torch.device("npu:0")
    params = getattr(request, "param", 4)
    max_query_len, state_dtype = params if isinstance(params, tuple) else (params, torch.float32)
    state_len = max_query_len + 2
    num_blocks = 2 * max_query_len + 2
    conv_bytes = state_len * 2560 * 2
    ssm_bytes = 12 * 128 * 128 * torch.empty((), dtype=state_dtype).element_size()
    stride = 896 * 1024
    backing = torch.full((num_blocks * stride,), 90, dtype=torch.int8, device=device)
    conv = make_slab_view(
        backing,
        dtype=torch.bfloat16,
        num_blocks=num_blocks,
        item_shape=(state_len, 2560),
        storage_offset=0,
        block_stride=stride,
    )
    ssm = make_slab_view(
        backing,
        dtype=state_dtype,
        num_blocks=num_blocks,
        item_shape=(12, 128, 128),
        storage_offset=conv_bytes,
        block_stride=stride,
    )
    conv.copy_(torch.randn(conv.shape, device=device, dtype=conv.dtype) * 0.01)
    ssm.copy_(torch.randn(ssm.shape, device=device, dtype=ssm.dtype) * 0.01)
    yield backing, conv, ssm, conv.clone(), ssm.clone()
    torch.npu.synchronize()
    padding = backing.view(num_blocks, stride)[:, conv_bytes + ssm_bytes :]
    assert torch.all(padding == 90).item()


def check_states(conv, ssm, dense_conv, dense_ssm):
    torch.testing.assert_close(conv, dense_conv, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(ssm, dense_ssm, rtol=1e-3, atol=1e-3)


def test_conv_prefill_decode_and_speculative_updates(states):
    _, conv, ssm, dense_conv, dense_ssm = states
    device = conv.device
    weight = torch.randn((4, 2560), dtype=conv.dtype, device=device) * 0.01
    indices = torch.tensor([2, 7], dtype=torch.int32, device=device)
    x = torch.randn((12, 2560), dtype=conv.dtype, device=device)
    kwargs = dict(
        query_start_loc=torch.tensor([0, 7, 12], dtype=torch.int32, device=device),
        cache_indices=indices,
        has_initial_state=torch.ones(2, dtype=torch.bool, device=device),
        activation="silu",
        null_block_id=0,
    )
    expected = causal_conv1d_fn(x, weight, None, conv_states=dense_conv, **kwargs)
    actual = causal_conv1d_fn(x, weight, None, conv_states=conv, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
    check_states(conv, ssm, dense_conv, dense_ssm)
    for width in (1, 4):
        x = torch.randn((2 * width, 2560), dtype=conv.dtype, device=device)
        kwargs = dict(
            conv_state_indices=indices,
            activation="silu",
            null_block_id=0,
            query_start_loc=torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device),
            max_query_len=width,
        )
        if width > 1:
            kwargs["num_accepted_tokens"] = torch.tensor([1, 3], dtype=torch.int32, device=device)
        actual = causal_conv1d_update(x.clone(), conv, weight, out=torch.empty_like(x), **kwargs)
        expected = causal_conv1d_update(x.clone(), dense_conv, weight, out=torch.empty_like(x), **kwargs)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        check_states(conv, ssm, dense_conv, dense_ssm)


def test_recurrent_decode_speculation_and_indexed_state_io(states):
    _, conv, ssm, dense_conv, dense_ssm = states
    device = ssm.device
    for width in (1, 4):
        tokens = 2 * width
        q = torch.nn.functional.normalize(torch.randn((tokens, 4, 128), device=device), dim=-1).bfloat16()
        k = torch.nn.functional.normalize(torch.randn((tokens, 4, 128), device=device), dim=-1).bfloat16()
        v = torch.randn((tokens, 12, 128), dtype=torch.bfloat16, device=device)
        indices = [2, 7] if width == 1 else list(range(1, 9))
        kwargs = dict(
            beta=torch.full((tokens, 12), 0.5, dtype=torch.bfloat16, device=device),
            g=torch.full((tokens, 12), -0.1, device=device),
            scale=128**-0.5,
            actual_seq_lengths=_build_actual_seq_lengths(
                torch.tensor([0, width, 2 * width], dtype=torch.int32, device=device), 2
            ),
            ssm_state_indices=torch.tensor(indices, dtype=torch.int32, device=device),
        )
        if width > 1:
            kwargs["num_accepted_tokens"] = torch.tensor([1, 3], dtype=torch.int32, device=device)
        expected = native_recurrent_gated_delta_rule(q, k, v, dense_ssm, **kwargs)
        actual = native_recurrent_gated_delta_rule(q, k, v, ssm, **kwargs)
        assert torch.isfinite(expected).all().item()
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        check_states(conv, ssm, dense_conv, dense_ssm)
    state_indices = torch.tensor([7, 2], dtype=torch.int32, device=device)
    mask = torch.tensor([True, False], dtype=torch.bool, device=device)
    selected = gather_ssm_states(ssm, state_indices, mask)
    expected = dense_ssm[state_indices.long()].clone()
    expected[1].zero_()
    torch.testing.assert_close(selected, expected)
    selected.add_(0.25)
    scatter_ssm_states_(ssm, state_indices, selected)
    dense_ssm[state_indices.long()] = selected
    check_states(conv, ssm, dense_conv, dense_ssm)


def _reference_gdn_recurrent(q, k, v, g, beta, state, slots, lengths, accepted):
    """FP32 delta-rule reference, independent of either recurrent kernel."""
    output = torch.empty_like(v)
    head_repeats = v.shape[2] // q.shape[2]
    query = q.float().repeat_interleave(head_repeats, dim=2) * q.shape[-1] ** -0.5
    key = k.float().repeat_interleave(head_repeats, dim=2)
    start = 0
    for row, length in enumerate(lengths):
        h = state[slots[row, accepted[row] - 1]].float().clone()
        for offset in range(length):
            token = start + offset
            h = h * g[0, token].float().exp()[:, None, None]
            delta = (v[0, token].float() - (h * key[0, token, :, None, :]).sum(-1)) * beta[0, token].float()[:, None]
            h = h + delta[:, :, None] * key[0, token, :, None, :]
            output[0, token] = (h * query[0, token, :, None, :]).sum(-1).to(v.dtype)
            state[slots[row, offset]] = h.to(state.dtype)
        start += length
    return output


@pytest.mark.parametrize("states", [4, (4, torch.bfloat16)], indirect=True)
def test_native_recurrent_2d_slots_with_short_last_query(states):
    """Uniform capture replays short queries with full prior-state rows."""
    _, _, ssm, _, _ = states
    device = ssm.device
    tokens = 8
    block_table = torch.cat(
        [
            torch.arange(1, 9, dtype=torch.int32, device=device).reshape(2, 4),
            torch.zeros((2, 4), dtype=torch.int32, device=device),
        ],
        dim=1,
    )
    # Include a padded zero-length row and retain a non-contiguous row stride.
    block_table = torch.cat([block_table, torch.zeros((1, 8), dtype=torch.int32, device=device)])
    slots = block_table[:, :4]
    q = torch.nn.functional.normalize(torch.randn((1, tokens, 4, 128), device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn((1, tokens, 4, 128), device=device), dim=-1).bfloat16()
    v = torch.randn((1, tokens, 12, 128), dtype=torch.bfloat16, device=device) * 0.01
    g = -torch.rand((1, tokens, 12), device=device)
    beta = torch.rand((1, tokens, 12), dtype=torch.bfloat16, device=device)
    initial_state = ssm.clone()
    actual_lengths = torch.tensor([0, 4, 4, 0], dtype=torch.int32, device=device)
    accepted_gpu = torch.ones(3, dtype=torch.int32, device=device)

    def run():
        return native_recurrent_gated_delta_rule(
            q[0],
            k[0],
            v[0],
            ssm,
            g=g[0],
            beta=beta[0],
            scale=128**-0.5,
            actual_seq_lengths=actual_lengths,
            ssm_state_indices=slots,
            num_accepted_tokens=accepted_gpu,
        )

    run()
    torch.npu.synchronize()
    ssm.copy_(initial_state)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run()
    for lengths, accepted in (([4, 2, 0], [1, 3, 1]), ([1, 1, 0], [4, 3, 1]), ([4, 4, 0], [2, 1, 1])):
        # Request order changes without changing the captured table address.
        slots[:2].copy_(slots[:2].flip(0))
        actual_lengths.copy_(torch.tensor([0, *lengths], dtype=torch.int32, device=device))
        accepted_gpu.copy_(torch.tensor(accepted, dtype=torch.int32, device=device))
        reference_state = initial_state.clone()
        expected = _reference_gdn_recurrent(q, k, v, g, beta, reference_state, slots, lengths, accepted)
        live = sum(lengths)
        ssm.copy_(initial_state)
        eager = run()
        torch.testing.assert_close(eager[:live], expected[0, :live], rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(ssm, reference_state, rtol=1e-2, atol=1e-3)
        ssm.copy_(initial_state)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(captured[:live], expected[0, :live], rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(ssm, reference_state, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize(
    "states",
    [4, 9, 10, (10, torch.bfloat16)],
    indirect=True,
    ids=["three-drafts", "eight-drafts", "nine-drafts", "bf16-state"],
)
def test_adaptive_speculation_matches_independent_requests(states):
    """Retain accepted states when the next step trims to one token, with padding."""
    _, conv, ssm, dense_conv, dense_ssm = states
    device = ssm.device
    max_query_len = conv.shape[1] - 2
    slots = torch.arange(1, 2 * max_query_len + 1, dtype=torch.int32, device=device).reshape(2, max_query_len)
    slots = torch.cat([slots, torch.zeros((1, max_query_len), dtype=torch.int32, device=device)])
    conv_indices = slots[:, 0].contiguous()
    reference_state = ssm.clone()
    weight = torch.randn((4, 2560), dtype=conv.dtype, device=device) * 0.01
    steps = [
        ([max_query_len, max_query_len], [1, 1]),
        # A fully accepted block followed by another full-width verification
        # exercises the steady-state path that single-token tests miss.
        ([max_query_len, max_query_len], [max_query_len, max_query_len]),
        ([1, max_query_len - 1], [max_query_len, max_query_len - 1]),
        ([1, 1], [1, max_query_len - 1]),
        ([max_query_len - 1, 1], [1, 1]),
    ]
    for lengths, accepted in steps:
        total = sum(lengths)
        boundaries = [0, lengths[0], total, total]
        qsl = torch.tensor(boundaries, dtype=torch.int32, device=device)
        accepted_gpu = torch.tensor(accepted + [1], dtype=torch.int32, device=device)
        x = torch.randn((total, 2560), dtype=conv.dtype, device=device)
        actual_conv = causal_conv1d_update(
            x.clone(),
            conv,
            weight,
            conv_state_indices=conv_indices,
            num_accepted_tokens=accepted_gpu,
            query_start_loc=qsl,
            max_query_len=max_query_len,
            null_block_id=0,
            activation="silu",
            out=torch.empty_like(x),
        )
        reference_conv = []
        for row, length in enumerate(lengths):
            segment = x[boundaries[row] : boundaries[row + 1]].clone()
            reference_conv.append(
                causal_conv1d_update(
                    segment,
                    dense_conv,
                    weight,
                    conv_state_indices=conv_indices[row : row + 1],
                    num_accepted_tokens=accepted_gpu[row : row + 1],
                    query_start_loc=torch.tensor([0, length], dtype=torch.int32, device=device),
                    max_query_len=max_query_len,
                    null_block_id=0,
                    activation="silu",
                    out=torch.empty_like(segment),
                )
            )
        torch.testing.assert_close(actual_conv, torch.cat(reference_conv), rtol=1e-3, atol=1e-3)

        q = torch.nn.functional.normalize(torch.randn((1, total, 4, 128), device=device), dim=-1).bfloat16()
        k = torch.nn.functional.normalize(torch.randn((1, total, 4, 128), device=device), dim=-1).bfloat16()
        v = torch.randn((1, total, 12, 128), dtype=torch.bfloat16, device=device)
        g = -torch.rand((1, total, 12), device=device)
        beta = torch.rand((1, total, 12), dtype=torch.bfloat16, device=device)
        expected = _reference_gdn_recurrent(q, k, v, g, beta, reference_state, slots, lengths, accepted)
        if max_query_len == 4 and lengths == [4, 4]:
            # The native kernel remains used for short fixed draft blocks.
            # Long fixed blocks select the fused recurrent path: A2 produced
            # NaNs with native full-width nine-token queries.
            native_state = ssm.clone()
            native_output = native_recurrent_gated_delta_rule(
                q[0],
                k[0],
                v[0],
                native_state,
                g=g[0],
                beta=beta[0],
                scale=128**-0.5,
                actual_seq_lengths=_build_actual_seq_lengths(qsl[:3], 2),
                ssm_state_indices=slots[:2].flatten(),
                num_accepted_tokens=accepted_gpu[:2],
            )
        actual, _ = fused_recurrent_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state=ssm,
            cu_seqlens=qsl,
            ssm_state_indices=slots,
            num_accepted_tokens=accepted_gpu,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
        state_rtol = 1e-2 if ssm.dtype == torch.bfloat16 else 1e-3
        torch.testing.assert_close(ssm, reference_state, rtol=state_rtol, atol=1e-3)
        if max_query_len == 4 and lengths == [4, 4]:
            torch.testing.assert_close(actual[0], native_output, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(ssm, native_state, rtol=1e-3, atol=1e-3)
        reference = []
        for row, length in enumerate(lengths):
            start, end = boundaries[row : row + 2]
            output, _ = fused_recurrent_gated_delta_rule(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                g[:, start:end],
                beta[:, start:end],
                initial_state=dense_ssm,
                cu_seqlens=torch.tensor([0, length], dtype=torch.int32, device=device),
                ssm_state_indices=slots[row : row + 1],
                num_accepted_tokens=accepted_gpu[row : row + 1],
            )
            reference.append(output)
        torch.testing.assert_close(actual, torch.cat(reference, dim=1), rtol=0, atol=0)
        torch.testing.assert_close(ssm, dense_ssm, rtol=0, atol=0)
        torch.testing.assert_close(conv, dense_conv, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("states", [9], indirect=True)
@pytest.mark.parametrize("component", ["conv", "recurrent"])
def test_adaptive_single_token_capture_replays_multi_token_queries(states, component):
    """Replay the actual 16x1 capture shape with a 9-token live request."""
    _, conv, ssm, dense_conv, dense_ssm = states
    device = ssm.device
    tokens, rows, width = 16, 16, 9
    slots = torch.zeros((rows, width), dtype=torch.int32, device=device)
    slots[0] = torch.arange(1, width + 1, dtype=torch.int32, device=device)
    accepted = torch.ones(rows, dtype=torch.int32, device=device)
    qsl = torch.arange(rows + 1, dtype=torch.int32, device=device)
    x = torch.randn((tokens, 2560), dtype=conv.dtype, device=device)
    weight = torch.randn((4, 2560), dtype=conv.dtype, device=device) * 0.01
    q = torch.nn.functional.normalize(torch.randn((1, tokens, 4, 128), device=device), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(torch.randn((1, tokens, 4, 128), device=device), dim=-1).bfloat16()
    v = torch.randn((1, tokens, 12, 128), dtype=torch.bfloat16, device=device)
    g = -torch.rand((1, tokens, 12), device=device)
    beta = torch.rand((1, tokens, 12), dtype=torch.bfloat16, device=device)

    def run(state, boundaries, table, counts, num_tokens, native_reference=False):
        if component == "conv":
            conv_update = causal_conv1d_update if native_reference else causal_conv1d_update_varlen
            return conv_update(
                x[:num_tokens].clone() if native_reference else x[:num_tokens],
                state,
                weight,
                conv_state_indices=table[:, 0].contiguous(),
                num_accepted_tokens=counts,
                query_start_loc=boundaries,
                max_query_len=width,
                null_block_id=0,
                activation="silu",
                out=torch.empty_like(x[:num_tokens]),
            )
        output, _ = fused_recurrent_gated_delta_rule(
            q[:, :num_tokens],
            k[:, :num_tokens],
            v[:, :num_tokens],
            g[:, :num_tokens],
            beta[:, :num_tokens],
            initial_state=state,
            cu_seqlens=boundaries,
            ssm_state_indices=table,
            num_accepted_tokens=counts,
        )
        return output[0]

    state, reference_state = (conv, dense_conv) if component == "conv" else (ssm, dense_ssm)
    run(state, qsl, slots, accepted, tokens)
    torch.npu.synchronize()
    state.copy_(reference_state)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = run(state, qsl, slots, accepted, tokens)
    state.copy_(reference_state)

    for length, previous_accepted in ((9, 1), (1, 9), (4, 1), (9, 4)):
        qsl[1:].fill_(length)
        accepted[0] = previous_accepted
        before = reference_state.clone()
        expected = run(
            reference_state,
            torch.tensor([0, length], dtype=torch.int32, device=device),
            slots[:1],
            accepted[:1],
            length,
            native_reference=True,
        )
        padded_eager = run(state, qsl, slots, accepted, tokens)
        torch.testing.assert_close(
            padded_eager[:length],
            expected,
            rtol=1e-3,
            atol=1e-3,
            msg=f"{component}: padded eager output, length={length}, accepted={previous_accepted}",
        )
        torch.testing.assert_close(state, reference_state, rtol=1e-3, atol=1e-3)
        state.copy_(before)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(
            actual[:length],
            expected,
            rtol=1e-3,
            atol=1e-3,
            msg=f"{component}: graph replay output, length={length}, accepted={previous_accepted}",
        )
        torch.testing.assert_close(
            state,
            reference_state,
            rtol=1e-3,
            atol=1e-3,
            msg=f"{component}: graph replay state, length={length}, accepted={previous_accepted}",
        )


def test_adaptive_recurrent_reads_full_state_row_after_nine_drafts():
    """A one-token query must read column nine, independently for each request."""
    device = torch.device("npu:0")
    state = torch.arange(21, dtype=torch.float32, device=device).view(21, 1, 1, 1)
    state = state.expand(21, 4, 128, 128).contiguous()
    slot_storage = torch.zeros((3, 12), dtype=torch.int32, device=device)
    slot_storage[:2, :10] = torch.arange(1, 21, dtype=torch.int32, device=device).reshape(2, 10)
    # A view into a wider block table must retain its physical row stride.
    slots = slot_storage[:, :10]
    q = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16, device=device)
    q[..., 0] = 1
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    g = torch.zeros((1, 2, 4), device=device)
    beta = torch.zeros((1, 2, 4), dtype=torch.bfloat16, device=device)
    output, _ = fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        scale=1.0,
        initial_state=state,
        cu_seqlens=torch.tensor([0, 1, 2, 2], dtype=torch.int32, device=device),
        ssm_state_indices=slots,
        num_accepted_tokens=torch.tensor([10, 10, 1], dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(output[0, 0], torch.full_like(output[0, 0], 10), rtol=0, atol=0)
    torch.testing.assert_close(output[0, 1], torch.full_like(output[0, 1], 20), rtol=0, atol=0)
    torch.testing.assert_close(state[1], torch.full_like(state[1], 10), rtol=0, atol=0)
    torch.testing.assert_close(state[11], torch.full_like(state[11], 20), rtol=0, atol=0)
    assert torch.count_nonzero(state[0]) == 0


def _make_non_adaptive_gdn_builder(device: torch.device, num_spec: int = 3) -> AscendGDNAttentionMetadataBuilder:
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            max_model_len=1024,
            uses_mrope=False,
            hf_text_config=SimpleNamespace(model_type="qwen3_next"),
            get_head_size=lambda: 128,
            get_num_kv_heads=lambda _: 4,
            get_num_attention_heads=lambda _: 12,
        ),
        cache_config=SimpleNamespace(block_size=16, mamba_cache_mode="none", enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=128),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 2, 4, 8],
            max_cudagraph_capture_size=8,
            max_capture_size=8,
        ),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_spec,
            enable_adaptive_verification=False,
            max_num_new_slots_for_drafting=0,
            parallel_drafting=False,
            draft_tensor_parallel_size=1,
            use_eagle_block_drop=lambda: False,
            method="mtp",
        ),
        num_speculative_tokens=num_spec,
        additional_config={},
    )
    spec = MambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,), mamba_cache_mode="none")
    return AscendGDNAttentionMetadataBuilder(spec, ["layer0"], config, device)


def _make_gdn_common_metadata(
    seq_lens: list[int],
    query_lens: list[int],
    block_table: torch.Tensor,
    device: torch.device,
) -> AscendCommonAttentionMetadata:
    q_lens = torch.tensor(query_lens, dtype=torch.int32)
    qsl_cpu = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    qsl_cpu[1:] = q_lens.cumsum(0)
    seq_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    computed = seq_cpu - q_lens
    total = sum(query_lens)
    return AscendCommonAttentionMetadata(
        query_start_loc=qsl_cpu.to(device),
        query_start_loc_cpu=qsl_cpu,
        seq_lens=seq_cpu.to(device),
        _seq_lens_cpu=seq_cpu,
        seq_lens_cpu=seq_cpu,
        seq_lens_cpu_upper_bound=seq_cpu,
        _num_computed_tokens_cpu=computed,
        num_computed_tokens_cpu=computed,
        num_reqs=len(seq_lens),
        num_actual_tokens=total,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=block_table,
        slot_mapping=torch.arange(total, dtype=torch.int64, device=device),
        causal=True,
        is_prefilling=torch.zeros(len(query_lens), dtype=torch.bool),
    )


def test_non_adaptive_short_spec_and_one_token_graph_replay(states):
    """Non-adaptive short spec rows and 1-token graph replay honor accepted_prev > query_len."""
    _, conv, ssm, dense_conv, dense_ssm = states
    device = ssm.device
    builder = _make_non_adaptive_gdn_builder(device, num_spec=3)
    weight = torch.randn((4, 2560), dtype=conv.dtype, device=device) * 0.01
    table = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32, device=device)

    for lengths, drafts, accepted in (([4, 4], [3, 3], [1, 1]), ([1, 4], [0, 3], [4, 2]), ([2, 4], [1, 3], [1, 4])):
        total = sum(lengths)
        common = _make_gdn_common_metadata([32, 32], lengths, table, device)
        meta = builder.build(
            0,
            common,
            num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32, device=device),
            num_decode_draft_tokens_cpu=torch.tensor(drafts, dtype=torch.int32),
            num_actual_reqs=2,
        )
        expect_strided = total < 2 * 4
        assert meta.spec_decode_metadata.use_upstream_recurrent is expect_strided
        assert meta.spec_decode_metadata.use_upstream_conv is False
        conv_meta = meta.spec_decode_metadata.spec_causal_conv1d
        x = torch.randn((total, 2560), dtype=conv.dtype, device=device)
        actual_conv = causal_conv1d_update(
            x.clone(),
            conv,
            weight,
            conv_state_indices=conv_meta.cache_indices[:, 0].contiguous(),
            num_accepted_tokens=conv_meta.num_accepted_tokens,
            query_start_loc=conv_meta.query_start_loc,
            max_query_len=4,
            null_block_id=0,
            activation="silu",
            out=torch.empty_like(x),
        )
        ref_conv = []
        for row, length in enumerate(lengths):
            seg = x[sum(lengths[:row]) : sum(lengths[: row + 1])].clone()
            ref_conv.append(
                causal_conv1d_update(
                    seg,
                    dense_conv,
                    weight,
                    conv_state_indices=table[row : row + 1, 0].contiguous(),
                    num_accepted_tokens=torch.tensor([accepted[row]], dtype=torch.int32, device=device),
                    query_start_loc=torch.tensor([0, length], dtype=torch.int32, device=device),
                    max_query_len=4,
                    null_block_id=0,
                    activation="silu",
                    out=torch.empty_like(seg),
                )
            )
        torch.testing.assert_close(actual_conv, torch.cat(ref_conv), rtol=1e-3, atol=1e-3)
        q = torch.nn.functional.normalize(torch.randn((1, total, 4, 128), device=device), dim=-1).bfloat16()
        k = torch.nn.functional.normalize(torch.randn((1, total, 4, 128), device=device), dim=-1).bfloat16()
        v = torch.randn((1, total, 12, 128), dtype=torch.bfloat16, device=device)
        g = -torch.rand((1, total, 12), device=device)
        beta = torch.rand((1, total, 12), dtype=torch.bfloat16, device=device)
        expected = _reference_gdn_recurrent(q, k, v, g, beta, dense_ssm, table, lengths, accepted)
        if expect_strided:
            actual, _ = fused_recurrent_gated_delta_rule(
                q,
                k,
                v,
                g,
                beta,
                initial_state=ssm,
                cu_seqlens=conv_meta.query_start_loc,
                ssm_state_indices=meta.spec_state_indices_tensor,
                num_accepted_tokens=conv_meta.num_accepted_tokens,
            )
        else:
            actual = native_recurrent_gated_delta_rule(
                q[0],
                k[0],
                v[0],
                ssm,
                g=g[0],
                beta=beta[0],
                scale=128**-0.5,
                actual_seq_lengths=meta.spec_decode_metadata.actual_seq_lengths,
                ssm_state_indices=meta.spec_state_indices_tensor.flatten(),
                num_accepted_tokens=conv_meta.num_accepted_tokens,
            ).unsqueeze(0)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(ssm, dense_ssm, rtol=1e-3, atol=1e-3)

    # Capture 2-row 1-token decode graph and replay with 1 live 0-draft row (accepted=4) + 1 padded row.
    cap_meta = builder.build_for_cudagraph_capture(_make_gdn_common_metadata([32, 32], [1, 1], table, device))
    assert cap_meta.spec_decode_metadata.use_upstream_recurrent is True
    q_buf = torch.nn.functional.normalize(torch.randn((1, 2, 4, 128), device=device), dim=-1).bfloat16()
    k_buf = torch.nn.functional.normalize(torch.randn((1, 2, 4, 128), device=device), dim=-1).bfloat16()
    v_buf = torch.randn((1, 2, 12, 128), dtype=torch.bfloat16, device=device)
    g_buf = -torch.rand((1, 2, 12), device=device)
    beta_buf = torch.rand((1, 2, 12), dtype=torch.bfloat16, device=device)
    before = dense_ssm.clone()
    ssm.copy_(before)
    fused_recurrent_gated_delta_rule(
        q_buf,
        k_buf,
        v_buf,
        g_buf,
        beta_buf,
        initial_state=ssm,
        cu_seqlens=cap_meta.spec_query_start_loc,
        ssm_state_indices=cap_meta.spec_state_indices_tensor,
        num_accepted_tokens=cap_meta.num_accepted_tokens,
    )
    torch.npu.synchronize()
    ssm.copy_(before)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        graph_out, _ = fused_recurrent_gated_delta_rule(
            q_buf,
            k_buf,
            v_buf,
            g_buf,
            beta_buf,
            initial_state=ssm,
            cu_seqlens=cap_meta.spec_query_start_loc,
            ssm_state_indices=cap_meta.spec_state_indices_tensor,
            num_accepted_tokens=cap_meta.num_accepted_tokens,
        )
    ssm.copy_(before)
    ssm[0].zero_()
    builder.build(
        0,
        _make_gdn_common_metadata([32, 0], [1, 1], table, device),
        num_accepted_tokens=torch.tensor([4, 1], dtype=torch.int32, device=device),
        num_decode_draft_tokens_cpu=torch.tensor([0, -1], dtype=torch.int32),
        num_actual_reqs=1,
    )
    graph.replay()
    torch.npu.synchronize()
    expected_1 = _reference_gdn_recurrent(
        q_buf[:, :1], k_buf[:, :1], v_buf[:, :1], g_buf[:, :1], beta_buf[:, :1], dense_ssm, table[:1], [1], [4]
    )
    torch.testing.assert_close(graph_out[:, :1], expected_1, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(ssm[1], dense_ssm[1], rtol=1e-3, atol=1e-3)
    assert torch.count_nonzero(ssm[0]) == 0
