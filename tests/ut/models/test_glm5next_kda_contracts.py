# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import MambaSpec

import vllm_ascend.models.glm5next.kda as model_kda
import vllm_ascend.models.glm5next.ops.kda as kda
import vllm_ascend.ops.kda as kda_ops
from tests.ut.ops.test_gdn_attn_builder import (
    BatchSpec,
    _make_vllm_config,
    _patch_missing_runtime_cdiv,
    create_common_attn_metadata,
)
from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.gdn_metadata import Glm5NextGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.recoverssm_metadata import (
    AscendKDARecoverSSMMetadataBuilder,
    Glm5NextRecoverSSMMetadataBuilder,
)
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace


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


# Sequence lengths that straddle the 32-token chunk boundary, so the chunk32
# and the chunk64 partition are genuinely different:
#   chunk64 -> (0, 0), (1, 0)
#   chunk32 -> (0, 0), (0, 1), (1, 0)
# A shorter input (e.g. 3 tokens) produces one chunk under both chunk sizes,
# so it cannot tell the two descriptors apart.
_CHUNK_TEST_CU_SEQLENS = (0, 40, 48)
_CHUNK_TEST_CU_SEQLENS_COMPACT = (0, 40)
_CHUNK_TEST_TOKENS = 48


def _canonical_chunk_indices(cu_seqlens, chunk_size):
    """Mirror the canonical chunk descriptor the FLA-NPU wrapper expects.

    The upstream chunk32 path rebuilds this sequence-major (seq, local chunk)
    list on every call and rejects a caller-supplied descriptor that differs
    from it, so the vllm-ascend side has to hand over exactly this form.
    """
    indices: list[int] = []
    for seq in range(len(cu_seqlens) - 1):
        length = cu_seqlens[seq + 1] - cu_seqlens[seq]
        for local in range((length + chunk_size - 1) // chunk_size):
            indices.extend((seq, local))
    return tuple(indices)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("chunk32", [False, True])
def test_chunk_dispatch_and_preserves_vk_cache(monkeypatch, state_dtype, compact, chunk32):
    q = torch.ones(1, _CHUNK_TEST_TOKENS, 1, 128, dtype=torch.bfloat16)
    # Straddle zero at the chunk boundary so a shift or broadcast changes the expected beta.
    raw_beta = (torch.arange(_CHUNK_TEST_TOKENS, dtype=torch.bfloat16) - 31.5).view(1, -1, 1) / 16
    expected_beta = raw_beta.clone() if chunk32 else raw_beta.float().sigmoid()
    state = torch.arange(4 * 128 * 128, dtype=torch.float32).reshape(4, 1, 128, 128).to(state_dtype)
    saved = state.clone()
    indices = torch.tensor([3, 1], dtype=torch.int32)
    has_initial = torch.tensor([True, False])
    keep = torch.tensor([0]) if compact else None
    cu_seqlens = _CHUNK_TEST_CU_SEQLENS_COMPACT if compact else _CHUNK_TEST_CU_SEQLENS
    chunk64_indices = _canonical_chunk_indices(cu_seqlens, 64)
    chunk32_indices = _canonical_chunk_indices(cu_seqlens, 32)
    # Two identical tuple literals are interned by CPython, so an identity
    # assertion over them would hold even when the wrong descriptor is
    # selected. Guard the guard: the two descriptors must differ in value and
    # in object identity.
    assert chunk64_indices != chunk32_indices
    metadata = SimpleNamespace(
        keep_meta=keep,
        cu_seqlens_host=cu_seqlens,
        cu_seqlens_kern=None,
        chunk_indices_chunk64_host=chunk64_indices,
        chunk_indices_chunk32_host=chunk32_indices,
    )
    assert metadata.chunk_indices_chunk64_host is not metadata.chunk_indices_chunk32_host
    profile = MagicMock()
    profile.supports.return_value = chunk32
    monkeypatch.setattr(kda, "get_current_hardware_profile", MagicMock(return_value=profile))

    def chunk(q_arg, k_arg, v, g, beta, scale, chunk_size, **kwargs):
        assert chunk_size == (32 if chunk32 else 64)
        assert kwargs["state_v_first"] and kwargs["use_gate_in_kernel"] and kwargs["safe_gate"]
        assert kwargs["cu_seqlens"] is metadata.cu_seqlens_host
        expected_indices = metadata.chunk_indices_chunk32_host if chunk32 else metadata.chunk_indices_chunk64_host
        assert kwargs["chunk_indices"] is expected_indices
        assert kwargs["initial_state"].dtype == torch.float32
        assert kwargs["use_qk_l2norm_in_kernel"] is True
        assert kwargs["use_beta_sigmoid_in_kernel"] is chunk32
        assert kwargs["allow_neg_eigval"] is False
        assert kwargs["use_exp2"] is True
        assert l2norm.call_count == 0
        torch.testing.assert_close(kwargs["initial_state"][0], saved[3].float())
        if not compact:
            assert torch.count_nonzero(kwargs["initial_state"][1]) == 0
        torch.testing.assert_close(beta, expected_beta)
        assert beta.dtype == expected_beta.dtype
        return v, torch.full_like(kwargs["initial_state"], 17)

    monkeypatch.setattr(kda_ops, "chunk_kda_fwd", chunk)
    l2norm = MagicMock()
    monkeypatch.setattr("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", l2norm)
    out, checkpoint = kda.chunk_kda(
        q, q, q, q, raw_beta, state, indices, has_initial, metadata, torch.zeros(1), torch.zeros(128), -4
    )
    assert checkpoint is None
    profile.supports.assert_called_once_with(kda.HardwareCapability.FLA_KDA_PREFILL_CHUNK32)
    for call in l2norm.call_args_list:
        assert call.args[0].is_contiguous()
        torch.testing.assert_close(call.args[0], q)
    l2norm.assert_not_called()
    torch.testing.assert_close(out, q)
    assert (state[3] == 17).all()
    torch.testing.assert_close(state[0], saved[0])
    torch.testing.assert_close(state[2], saved[2])
    if compact:
        torch.testing.assert_close(state[1], saved[1])
    else:
        assert (state[1] == 17).all()


def _make_prefill_layer(monkeypatch, heads, width=1, conv_dtype=torch.bfloat16, lookahead=0, export=None):
    _patch_missing_runtime_cdiv(monkeypatch)
    config = _make_vllm_config(num_heads=heads, mamba_cache_mode="align")
    config.model_config.hf_text_config.linear_num_heads = heads
    config.cache_config.hash_block_size = config.cache_config.cache_hit_alignment_tokens = 32
    config.num_hash_lookahead_tokens = lookahead
    spec = MambaSpec(block_size=64, shapes=((width + 2, heads * 6), (heads, 2, 2)), dtypes=(conv_dtype, torch.bfloat16))
    conv, state = (
        torch.full((8, *shape), -1, dtype=dtype) for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True)
    )
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix, layer.kv_cache = "layer", (conv, state)
    layer.local_num_heads, layer.head_dim = state.shape[1:3]
    layer.local_projection_size = heads * layer.head_dim
    layer.kda_lower_bound, layer._conv_state_dim_first = -5.0, False
    layer.A_log, layer.dt_bias = torch.zeros(heads), torch.zeros(layer.local_projection_size)
    layer._merged_conv_weight = torch.ones(width + 1, 3 * layer.local_projection_size)
    if export is not None:
        layer._checkpoint_alignment = 32
        layer._checkpoint_exporter = SimpleNamespace(export=export)
    config.compilation_config.static_forward_context = {layer.prefix: layer}
    builder = Glm5NextGDNHostMetadataBuilder(spec, [layer.prefix], config, state.device)
    context = SimpleNamespace(attn_metadata={})
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: context)
    monkeypatch.setattr(model_kda, "wait_for_kv_layer_from_connector", MagicMock())
    monkeypatch.setattr(model_kda, "maybe_save_kv_layer_to_connector", MagicMock())
    monkeypatch.setattr(kda_ops.torch_npu, "npu_format_cast", lambda tensor, fmt: tensor)
    return layer, context, builder


@pytest.fixture
def upload(monkeypatch):
    upload = MagicMock(side_effect=torch.tensor)
    monkeypatch.setattr(kda_ops, "async_tensor_h2d", upload)
    return upload


@pytest.mark.parametrize("heads,tokens,eligible", [(2, 17, False), (4, 131072, True), (4, 131073, False)])
def test_flash_kda_prefill_limits(monkeypatch, upload, heads, tokens, eligible):
    # Check the packed token budget without allocating full-length projections.
    mid = tokens // 2
    starts = (0, mid, mid, tokens)
    chunk = SimpleNamespace(cu_seqlens_host=starts, keep_meta=torch.tensor([True, False, True]))
    monkeypatch.setattr(kda_ops, "load_flashinfer_kda", lambda: _count_tokens_flash_kda)
    plan = kda_ops.build_flash_kda_prefill_plan(heads, chunk, torch.tensor(starts, dtype=torch.int32))
    assert upload.call_count == int(eligible)
    if eligible:
        assert plan is not None and plan.cu_seqlens.tolist() == [0, mid, tokens]
    else:
        assert plan is None


@pytest.mark.parametrize("packed,heads", [(False, 8), (True, 4)])
@pytest.mark.parametrize("use_flash", [True, False])
def test_prefill_dispatch_without_checkpoint(monkeypatch, upload, packed, heads, use_flash):
    layer, context, builder = _make_prefill_layer(monkeypatch, heads)
    # One decode followed by 17 prefill tokens, with an empty row in the packed batch.
    batch = BatchSpec([2, 9, 1, 10], [1, 8, 0, 9]) if packed else BatchSpec([2, 18], [1, 17])
    state = layer.kv_cache[1].fill_(3)
    common = create_common_attn_metadata(batch, builder.kv_cache_spec.block_size, state.device)
    common.block_table_tensor[:, 0] = torch.tensor([0, 1, 0, 2] if packed else [0, 1])
    qkv = state.new_ones(18, heads * 6)
    output = state.new_empty(1, 18, heads, 2)
    monkeypatch.setattr(model_kda, "causal_conv1d", MagicMock(return_value=qkv))
    monkeypatch.setattr(model_kda, "recurrent_kda", MagicMock(return_value=torch.ones_like(output[:, :1])))
    live = state[1:3] if packed else state[1:2]
    initial = live.float()
    backend = MagicMock(return_value=(torch.full_like(output[:, 1:], 2), initial + 1))
    monkeypatch.setattr(kda_ops, "load_flashinfer_kda", lambda: backend if use_flash else None)
    fallback = MagicMock(return_value=(torch.ones_like(output[:, 1:]), initial + 2))
    monkeypatch.setattr(kda, "run_chunk_kda", fallback)
    context.attn_metadata[layer.prefix] = builder.build(0, common)
    args = (qkv, torch.zeros_like(output), torch.zeros_like(output[..., 0]), output)
    layer._forward_core(*args)
    assert upload.call_count == int(packed and use_flash)
    assert backend.call_count == int(use_flash)
    assert fallback.call_count == int(not use_flash)
    assert torch.all(output[:, :1] == 1)
    assert torch.all(output[:, 1:] == (2 if use_flash else 1))
    assert torch.all(live == (4 if use_flash else 5))
    assert torch.all(state[0] == 3)
    if not use_flash:
        assert torch.all(fallback.call_args.args[4] == 0.5)
        assert list(fallback.call_args.args[6]) == ([0, 8, 17] if packed else [0, 17])
        return

    args_in, kwargs = backend.call_args
    assert torch.all(args_in[4] == 0)
    torch.testing.assert_close(kwargs["initial_state"], initial)
    assert kwargs["checkpoint_offsets"] is kwargs["checkpoint_output"] is None
    cu = kwargs["cu_seqlens"]
    if packed:
        assert cu.dtype == torch.int64 and cu.tolist() == [0, 8, 17]
    else:
        assert cu is None
        backend.side_effect = RuntimeError("flash_kda failed")
        with pytest.raises(RuntimeError, match="flash_kda failed"):
            layer._forward_core(*args)
        fallback.assert_not_called()


# A unit increment per token makes every output and cache entry identify its absolute position.
def _count_tokens_flash_kda(
    q,
    k,
    v,
    g,
    beta,
    a_log,
    dt_bias,
    initial_state,
    cu_seqlens,
    checkpoint_offsets,
    checkpoint_output,
    state_v_first,
    output_final_state,
    lower_bound,
):
    assert state_v_first and output_final_state
    assert initial_state.dtype == g.dtype == beta.dtype == torch.float32
    cu = torch.tensor([0, v.size(1)]) if cu_seqlens is None else cu_seqlens
    output = torch.empty_like(v)
    for row, (start, end) in enumerate(zip(cu[:-1], cu[1:], strict=True)):
        output[0, start:end] = v[0, start:end].float().cumsum(0) + initial_state[row, :, :, 0]
    final = initial_state + cu.diff().view(-1, 1, 1, 1)
    if checkpoint_output is not None:
        assert checkpoint_output.dtype == torch.float32 and checkpoint_offsets.dtype == torch.int64
        valid = checkpoint_offsets > 0
        checkpoint_output.fill_(float("nan"))
        checkpoint_output[valid] = initial_state[valid] + checkpoint_offsets[valid].view(-1, 1, 1, 1)
    return output, final


@pytest.mark.parametrize(
    "recover,heads,state_dtype,boundary,lower_bound",
    [
        pytest.param(False, 8, torch.bfloat16, 64, -4.0, id="gdn"),
        pytest.param(True, 4, torch.float32, 4096, -0.5, id="recoverssm"),
    ],
)
def test_prefill_checkpoint_single_call_and_cache_isolation(
    monkeypatch, upload, recover, heads, state_dtype, boundary, lower_bound
):
    lengths = [32, 0, 17, boundary + 1, 33]
    starts = tuple(accumulate(lengths, initial=0))
    # RecoverSSM also carries the ordinary decode in its non-spec checkpoint rows.
    decode = [0] if recover else []
    offsets = decode + [32, 0, 0, boundary, 32]
    slots = decode + [8, 0, 7, 6, -1 if recover else 0]
    original = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32),
        state_indices=torch.tensor(slots, dtype=torch.int32),
        offsets=offsets.copy(),
        query_lens=([1] if recover else []) + lengths,
    )
    chunk = SimpleNamespace(cu_seqlens_host=starts, keep_meta=torch.tensor(lengths) > 0)
    metadata = SimpleNamespace(
        checkpoint=original if recover else None,
        num_decodes=int(recover),
        num_spec_decodes=int(not recover),
        gdn_num_reqs=len(lengths) + 1,
        prefill_query_start_loc=torch.tensor(starts, dtype=torch.int32),
        non_spec_prefill_metadata=SimpleNamespace(chunk=chunk),
    )

    backend = MagicMock(side_effect=_count_tokens_flash_kda)
    monkeypatch.setattr(kda_ops, "load_flashinfer_kda", lambda: backend)
    if recover:
        builder_cls, base_cls = Glm5NextRecoverSSMMetadataBuilder, AscendKDARecoverSSMMetadataBuilder
    else:
        builder_cls, base_cls = Glm5NextGDNHostMetadataBuilder, AscendGDNHostMetadataBuilder
    monkeypatch.setattr(base_cls, "build", MagicMock(return_value=metadata))
    builder = builder_cls.__new__(builder_cls)
    builder.vllm_config = _make_vllm_config()
    builder.vllm_config.model_config.hf_text_config.linear_num_heads = heads * 4
    builder.vllm_config.parallel_config = SimpleNamespace(tensor_parallel_size=2, prefill_context_parallel_size=2)

    def build_checkpoint(common, rows):
        # Exclude the interleaved draft row and ignore the unused end of the CPU mask.
        assert rows == [0, 1, 3, 4, 5]
        return original

    if not recover:
        builder.spec_sequence_masks_cpu = torch.tensor([False, False, True, False, False, False, False])
        builder._kda_checkpoint_builder = SimpleNamespace(build=build_checkpoint)
    plan = builder.build(0, SimpleNamespace()).flash_kda_prefill_plan
    upload.assert_called_once()
    assert original.checkpoint_offsets.tolist() == offsets
    assert plan.checkpoint.state_indices.tolist() == [8, 7, 6, slots[-1]]

    # Only final states are scattered. Checkpoint rows are returned to the layer.
    pool = torch.arange(10, dtype=state_dtype).view(10, 1, 1, 1).expand(10, heads + 1, 128, 129).clone()
    state = pool[:, :heads, :, :128]
    expected = pool.clone()
    qkv = torch.empty(1, starts[-1], 3, heads, 128, dtype=torch.bfloat16)
    qkv[:] = torch.tensor([2, -1, 1])[:, None, None]
    q, k, v = qkv.unbind(2)
    gate, beta = torch.full_like(q, -6), torch.zeros_like(q[..., 0])
    a_log = torch.arange(heads, dtype=torch.float32).view(1, 1, heads, 1)
    dt_bias = torch.arange(heads * 128, dtype=torch.float32)
    monkeypatch.setattr(kda_ops.torch_npu, "npu_format_cast", lambda tensor, fmt: tensor)
    indices = torch.tensor([4, 0, 3, 2, 1])
    has_initial = torch.tensor([True, False, False, True, False])
    scatter = MagicMock(wraps=kda.scatter_states)
    monkeypatch.setattr(kda, "scatter_states", scatter)
    output, saved = kda.chunk_kda(q, k, v, gate, beta, state, indices, has_initial, plan, a_log, dt_bias, lower_bound)
    scatter.assert_called_once()
    assert scatter.call_args.args[2].tolist() == [4, 3, 2, 1]
    assert torch.all(saved[0] == 36) and torch.all(saved[2] == boundary + 2)
    backend.assert_called_once()
    args, kwargs = backend.call_args
    for actual, source in zip(args, (q, k, v, gate.float(), beta.float(), a_log.flatten(), dt_bias), strict=True):
        assert actual.is_contiguous() and actual.dtype == source.dtype and torch.equal(actual, source)
    assert kwargs["lower_bound"] == lower_bound
    assert kwargs["cu_seqlens"].tolist() == [0, 32, *starts[3:]]
    assert kwargs["checkpoint_offsets"].tolist() == [32, 0, boundary, 0]
    assert output.shape == v.shape and output.dtype == v.dtype
    positions = torch.cat([torch.arange(1, n + 1) + start for n, start in zip(lengths, [4, 0, 0, 2, 0], strict=True)])
    assert torch.all(output == positions.to(v.dtype).view(1, -1, 1, 1))
    for page, value in {4: 36, 3: 17, 2: boundary + 3, 1: 33}.items():
        expected[page, :heads, :, :128] = value
    assert torch.equal(pool, expected)


@pytest.mark.parametrize(
    "offset,lookahead,hit_tables,width,conv_dtype",
    [
        pytest.param(64, 0, [[0, 3, 4], [5, 0, 0], [0, 3, 6]], 3, torch.bfloat16, id="block-boundary"),
        pytest.param(32, 2, [[0, 4], [5, 0], [0, 6]], 2, torch.float32, id="partial-block-copy-on-write"),
    ],
)
def test_flash_kda_cross_page_continuation_and_shared_prefix_hits(
    monkeypatch, offset, lookahead, hit_tables, width, conv_dtype
):
    """Resume a split prefill, then reuse its saved prefix in two new requests."""

    def export(checkpoint, raw_qkv, conv_state, cu_seqlens, recurrent_checkpoint, recurrent_state):
        ends = cu_seqlens[:-1] + checkpoint.checkpoint_offsets
        for row in (checkpoint.checkpoint_offsets > 0).nonzero(as_tuple=True)[0]:
            end, page = ends[row], checkpoint.state_indices[row]
            conv_state[page, :, :width].copy_(raw_qkv[end - width : end].T)
            recurrent_state[page].copy_(recurrent_checkpoint[row])

    def causal_conv(x, weight, history, starts, indices, run_mode, initial_state_mode):
        for row, page in enumerate(indices.flatten()):
            begin, end = starts[row : row + 2]
            if initial_state_mode[row]:
                assert torch.all(history[page, :width] == x[begin] + torch.arange(-width, 0)[:, None])
            else:
                assert torch.all(x[begin] == 1)
            history[page, :width].copy_(x[end - width : end])
        return torch.ones_like(x)

    layer, context, builder = _make_prefill_layer(monkeypatch, 4, width, conv_dtype, lookahead, export)
    conv, state = layer.kv_cache
    block_size = builder.kv_cache_spec.block_size
    monkeypatch.setattr(model_kda, "causal_conv1d", causal_conv)
    monkeypatch.setattr(kda_ops, "load_flashinfer_kda", lambda: _count_tokens_flash_kda)
    monkeypatch.setattr(kda, "run_chunk_kda", MagicMock(side_effect=AssertionError("unexpected FLA fallback")))

    def forward(seq_lens, query_lens, table, save_prefix=False):
        common = create_common_attn_metadata(BatchSpec(seq_lens, query_lens), block_size, state.device)
        common.block_table_tensor = torch.tensor(table, dtype=torch.int32)
        if save_prefix:
            # v0.35 reserves the preceding column. Newer schedulers supply a detached page.
            if vllm_version_is("0.35.0"):
                common.block_table_tensor[0, -2] = 3
            else:
                common.mamba_prefill_checkpoints = {0: (offset, 3)}
        metadata = builder.build(0, common)
        chunk = metadata.non_spec_prefill_metadata.chunk
        assert chunk.chunk_indices_chunk64 is None and chunk.chunk_offsets_chunk64 is None
        context.attn_metadata[layer.prefix] = metadata
        positions = torch.cat([torch.arange(end - n + 1, end + 1) for end, n in zip(seq_lens, query_lens, strict=True)])
        raw = positions[:, None].expand(-1, 24).to(state.dtype)
        out = state.new_empty((1, sum(query_lens), 4, 2))
        layer._forward_core(raw, torch.zeros_like(out), torch.zeros_like(out[..., 0]), out)
        assert torch.all(out == positions.view(1, -1, 1, 1))
        return out

    # The second forward saves a 128- or 96-token prefix, depending on lookahead.
    prefix = block_size + offset
    full = forward([129], [129], [[0, 0, 7]])
    first = forward([block_size], [block_size], [[1]])
    copy_kv_cache_blocks_inplace([layer.kv_cache], len(state), [KVCacheBlockCopy(1, 2)])
    second = forward([129], [65], [[1, 0, 2]], save_prefix=True)
    assert torch.equal(torch.cat((first, second), dim=1), full)
    assert torch.equal(state[2], state[7]) and torch.equal(conv[2], conv[7])

    # Both hits share page 3. The fresh middle row must ignore the stale contents of page 5.
    total = prefix + 17
    copy_kv_cache_blocks_inplace([layer.kv_cache], len(state), [KVCacheBlockCopy(3, 4), KVCacheBlockCopy(3, 6)])
    forward([total, 17, prefix + 9], [17, 17, 9], hit_tables)

    # Check source pages, the null page and spare rollback columns after both copies.
    expected = state.new_tensor([-1, block_size, 129, prefix, total, 17, prefix + 9, 129])
    assert torch.all(state == expected[:, None, None, None])
    assert torch.all(conv[1:, :width] == expected[1:, None, None] + torch.arange(1 - width, 1)[:, None])
    assert torch.all(conv[0] == -1) and torch.all(conv[:, width:] == -1)


def test_checkpoint_plan_needs_no_host_sync(monkeypatch):
    # A meta tensor allows shape-only operations but cannot supply data to the host.
    device = torch.device("meta")
    indices = torch.empty(3, dtype=torch.int32, device=device)
    meta = MambaPrefillCheckpointMetadata(indices, indices, [0, 32, 0], [0, 33, 17])
    chunk = SimpleNamespace(cu_seqlens_host=(0, 0, 33, 50), keep_meta=indices.bool())
    monkeypatch.setattr(kda_ops, "load_flashinfer_kda", lambda: _count_tokens_flash_kda)
    monkeypatch.setattr(kda_ops, "async_tensor_h2d", torch.tensor)
    plan = kda_ops.build_flash_kda_prefill_plan(4, chunk, torch.empty(4, device=device, dtype=torch.int32), meta)
    assert plan is not None and plan.keep_meta is not None and plan.checkpoint is not None
    assert plan.keep_meta.dtype == torch.int64 and plan.keep_meta.shape == (2,)
    assert plan.checkpoint.checkpoint_offsets.shape == plan.checkpoint.state_indices.shape == (2,)
