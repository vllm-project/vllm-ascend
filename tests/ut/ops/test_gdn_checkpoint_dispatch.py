# SPDX-License-Identifier: Apache-2.0
"""Checkpoint integration tests using production functions and CPU tensors."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops import gdn_checkpoint
from vllm_ascend.ops.triton.fla import chunk


def chunk_metadata():
    return SimpleNamespace(
        **{
            name: torch.zeros(1, dtype=torch.int32)
            for name in (
                "chunk_indices_chunk64",
                "chunk_offsets_chunk64",
                "chunk_indices_large_block",
                "block_indices_cumsum",
            )
        }
    )


@pytest.mark.parametrize(
    "missing",
    [None, "chunk_indices_chunk64", "chunk_offsets_chunk64", "chunk_indices_large_block", "block_indices_cumsum"],
)
def test_checkpoint_requires_device_metadata(missing):
    metadata = chunk_metadata() if missing else None
    if missing:
        setattr(metadata, missing, None)
    with pytest.raises(ValueError, match="prebuilt device chunk metadata"):
        chunk.chunk_gated_delta_rule_checkpoint(*(None for _ in range(7)), metadata, None, None)


def test_checkpoint_normalizes_inputs_preserving_write_buffer(monkeypatch):
    inputs = [torch.empty(1, 3, 4, 8).transpose(1, 2) for _ in range(6)]
    starts = torch.tensor([0, 0, 4, 0], dtype=torch.int32)[::2]
    offsets = torch.tensor([0, 9], dtype=torch.int32)[::2]
    workspace = torch.empty(1, 3, 8, 8)
    expected = (torch.empty(1), torch.empty(1))
    monkeypatch.setattr(chunk, "l2norm_fwd", lambda tensor: tensor)

    def forward(q, k, v, g, beta, scale, initial, final, **kwargs):
        assert all(
            t.is_contiguous() for t in (q, k, v, g, beta, initial, kwargs["cu_seqlens"], kwargs["checkpoint_offsets"])
        )
        assert kwargs["checkpoint_output"] is workspace
        assert kwargs["use_triton_recurrence"]
        return None, expected[0], None, expected[1], None, None, None

    monkeypatch.setattr(chunk, "chunk_gated_delta_rule_fwd", forward)
    actual = chunk.chunk_gated_delta_rule_checkpoint(*inputs, starts, chunk_metadata(), workspace, offsets)
    assert actual[0] is expected[0]
    assert actual[1] is expected[1]


@pytest.mark.parametrize("creates_checkpoint", [False, True])
def test_checkpoint_export_uses_metadata_and_cache_dtype(monkeypatch, creates_checkpoint):
    initial = torch.zeros(1, 2, 8, 4)
    final = torch.zeros(1, 2, 4, 8)
    output = torch.empty(1)
    workspace = torch.empty_like(final)
    checkpoint = SimpleNamespace(checkpoint_offsets=torch.tensor([64])) if creates_checkpoint else None
    metadata = SimpleNamespace(
        checkpoint=checkpoint,
        prefill_query_start_loc=torch.tensor([0, 128]),
        non_spec_prefill_metadata=SimpleNamespace(chunk=chunk_metadata()),
    )
    layer = SimpleNamespace(
        _ascend_checkpoint_workspace=workspace,
        kv_cache=(torch.empty(2, 3, 4), torch.empty(2, 2, 8, 4, dtype=torch.bfloat16)),
        _checkpoint_exporter=SimpleNamespace(export=Mock()),
    )
    backend = Mock(return_value=(output, final))
    monkeypatch.setattr(gdn_checkpoint, "chunk_gated_delta_rule_checkpoint", backend)
    raw = torch.empty(128, 4)
    result, state = gdn_checkpoint.run_gdn_checkpoint_prefill(
        layer, metadata, raw, *(torch.empty(1) for _ in range(5)), initial
    )
    assert result is output
    torch.testing.assert_close(state, final.transpose(-1, -2))
    args, kwargs = backend.call_args
    assert args[5].data_ptr() == initial.data_ptr()
    assert args[6] is metadata.prefill_query_start_loc
    assert kwargs["checkpoint_state_dtype"] == torch.bfloat16
    assert (args[8] is None) == (checkpoint is None)
    assert layer._checkpoint_exporter.export.call_count == int(creates_checkpoint)
    if creates_checkpoint:
        assert layer._checkpoint_exporter.export.call_args.kwargs["raw_qkv"] is raw


@pytest.mark.parametrize(
    "transfer,drop,lookahead,expected",
    [
        (False, None, 0, True),
        (False, False, 0, True),
        (False, True, 1, True),
        (False, True, 0, False),
        (True, None, 0, False),
        (True, True, 1, False),
    ],
)
def test_boundary_policy(transfer, drop, lookahead, expected):
    config = SimpleNamespace(
        kv_transfer_config=object() if transfer else None,
        speculative_config=None if drop is None else SimpleNamespace(use_eagle_block_drop=lambda: drop),
        num_hash_lookahead_tokens=lookahead,
    )
    assert gdn_checkpoint._supports_checkpoint_boundary_policy(config) is not transfer


@pytest.mark.parametrize("native", [False, True])
def test_initialize_gdn_checkpoints(monkeypatch, native):
    from vllm_ascend.attention import gdn

    monkeypatch.setattr(gdn, "use_fla_checkpoint_prefill", lambda dtype: dtype == torch.bfloat16)
    monkeypatch.setattr(gdn, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    config = SimpleNamespace(gdn_internal_prefill_checkpoints=True)
    monkeypatch.setattr(gdn_checkpoint, "get_ascend_config", lambda: config)
    layer = torch.nn.Module()
    layer.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_ubatching=False),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        kv_transfer_config=None,
    )
    layer.head_k_dim = layer.head_v_dim = 128
    layer.conv_kernel_size = 4
    layer.get_state_dtype = lambda: (torch.bfloat16, torch.bfloat16 if native else torch.float32, torch.float32)
    layer._exports_checkpoints = True
    layer.num_v_heads = layer.tp_size = 1
    layer.vllm_config.scheduler_config.max_num_seqs = 2
    layer.vllm_config.compilation_config = SimpleNamespace()

    gdn_checkpoint.initialize_gdn_checkpoints(layer)

    assert layer._ascend_internal_checkpoint_enabled
    assert layer._checkpoint_alignment == 64
    assert layer._checkpoint_exporter.state_len == 3
    gdn.AscendGatedDeltaNetAttention._forward_core(layer, *(torch.empty(1) for _ in range(4)))
    assert (layer._ascend_checkpoint_workspace is None) is native


def test_workspace_sharing_and_fallback():
    context: dict[str, SimpleNamespace] = {}
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        compilation_config=SimpleNamespace(static_forward_context=context),
    )

    def layer(heads=2, exports=True):
        return SimpleNamespace(
            _exports_checkpoints=exports,
            _ascend_checkpoint_workspace=None,
            vllm_config=config,
            num_v_heads=heads,
            tp_size=1,
            head_k_dim=4,
            head_v_dim=8,
        )

    first, second, different, fallback = layer(), layer(), layer(3), layer(exports=False)
    context.update(first=first, second=second, different=different, fallback=fallback)
    for candidate in context.values():
        gdn_checkpoint.ensure_gdn_checkpoint_workspace(candidate, torch.empty(1))
    assert first._ascend_checkpoint_workspace is second._ascend_checkpoint_workspace
    assert first._ascend_checkpoint_workspace is not different._ascend_checkpoint_workspace
    assert first._ascend_checkpoint_workspace.shape == (2, 2, 8, 4)
    assert first._ascend_checkpoint_workspace.dtype == torch.float32
    assert fallback._ascend_checkpoint_workspace is None


@pytest.mark.parametrize("suppress_level", [0, 3])
def test_chunk_forward_only_returns_converted_intermediates_when_requested(monkeypatch, suppress_level):
    q = torch.zeros(1, 4, 1, 8, dtype=torch.bfloat16)
    v = torch.zeros_like(q)
    g = torch.zeros(1, 4, 1)
    initial = torch.zeros(1, 1, 8, 8)
    h, v_new = torch.ones_like(q), torch.ones_like(v)
    monkeypatch.setattr(chunk, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    monkeypatch.setattr(chunk, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(chunk, "chunk_local_cumsum", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(chunk, "chunk_scaled_dot_kkt_fwd", lambda **kwargs: torch.zeros(1))
    monkeypatch.setattr(chunk, "solve_tril", lambda **kwargs: kwargs["A"])
    monkeypatch.setattr(chunk, "recompute_w_u_fwd", lambda **kwargs: (q, v))
    monkeypatch.setattr(chunk, "chunk_gated_delta_rule_fwd_h", lambda **kwargs: (h, v_new, initial))
    # SUPPRESS_LEVEL moved into the function body, so the mock targets the
    # defining module -- same pattern as the #19210 mock follow-up.
    # Resolve the module explicitly to avoid depending on parent attributes,
    # which may be absent on older vLLM versions or with mocked CPU modules.
    monkeypatch.setattr(
        import_module("vllm.third_party.flash_linear_attention.ops.utils"),
        "SUPPRESS_LEVEL",
        suppress_level,
    )
    monkeypatch.setattr(
        torch.ops._C_ascend, "chunk_fwd_o_vllm", lambda *args, **kwargs: v.transpose(1, 2).contiguous(), raising=False
    )
    result = chunk.chunk_gated_delta_rule_fwd(q, q, v, g, g, 0.1, initial, True, use_triton_recurrence=True)
    torch.testing.assert_close(result[1], v)
    assert result[3] is initial
    if suppress_level == 0:
        assert result[4:] == (None, None, None)
    else:
        assert result[4] is q
        torch.testing.assert_close(result[5], h)
        torch.testing.assert_close(result[6], v_new)


def test_split_fla_shares_contiguous_qkv_between_stages(monkeypatch):
    from vllm_ascend.device.device_op import DeviceOperator

    plan = SimpleNamespace(pack=None, restore=None, first_tokens=128, first=0, second=1, tail_rows=None)
    meta = SimpleNamespace(
        non_spec_prefill_metadata=SimpleNamespace(fla_checkpoint_plan=plan),
        checkpoint=None,
        prefill_query_start_loc=None,
    )
    qkv = [torch.randn(1, heads, 145, 8).transpose(1, 2) for heads in (2, 2, 4)]
    spans = []

    def prefill(q, k, v, g, beta, state, *args):
        spans.append((q, k, v))
        return v, state

    monkeypatch.setattr(DeviceOperator, "fla_gdn_prefill", prefill)
    monkeypatch.setattr(gdn_checkpoint, "_write_gdn_checkpoint", lambda *args: None)
    gates = torch.zeros(1, 145, 4)
    initial = torch.zeros(1, 4, 8, 8)
    output, _ = gdn_checkpoint.run_fla_checkpoint_prefill(None, meta, None, *qkv, gates, gates, initial, None)
    torch.testing.assert_close(output, qkv[2])
    for first, tail, source in zip(*spans, qkv, strict=True):
        assert first.is_contiguous() and tail.is_contiguous()
        assert first.untyped_storage().data_ptr() == tail.untyped_storage().data_ptr()
        torch.testing.assert_close(first, source[:, :128])
        torch.testing.assert_close(tail, source[:, 128:])


@pytest.mark.parametrize("offsets", [[64, 0, 128], [0, 64, 145], [129, 64, 0], [0, 0, 0], [64, 0, 0]])
def test_packed_final_states_without_full_h(monkeypatch, offsets):
    from vllm_ascend.attention import gdn_attn_builder as builder
    from vllm_ascend.device.device_op import BaseDeviceAdaptor, DeviceOperator

    lengths = [129, 64, 145]
    starts = torch.tensor([0, 129, 193, 338])
    calls = []

    def chunks(_, cu, device, build_device_metadata):
        indices = tuple(i for r, n in enumerate(cu.diff().tolist()) for c in range((n + 63) // 64) for i in (r, c))
        return SimpleNamespace(cu_seqlens_host=tuple(cu.tolist()), chunk_indices_chunk64_host=indices, keep_meta=None)

    monkeypatch.setattr(builder, "_build_non_spec_chunked_prefill_metadata", chunks)
    monkeypatch.setattr(DeviceOperator, "fla_gdn_prefill", staticmethod(BaseDeviceAdaptor.fla_gdn_prefill))
    plan = gdn_checkpoint.plan_fla_checkpoints(None, lengths, offsets, torch.device("cpu"))
    meta = SimpleNamespace(
        non_spec_prefill_metadata=SimpleNamespace(
            chunk=chunks(None, starts, torch.device("cpu"), False),
            fla_checkpoint_plan=plan,
        ),
        checkpoint=SimpleNamespace(checkpoint_offsets=torch.tensor(offsets)),
        prefill_query_start_loc=starts,
    )
    saved = []
    state_ptrs: list[int] = []

    def save(layer, checkpoint, raw_qkv, states, cu_seqlens):
        assert states.dtype == torch.bfloat16 and states.is_contiguous()
        assert states.data_ptr() == state_ptrs[0]
        saved.append(states.clone())

    monkeypatch.setattr(gdn_checkpoint, "_write_gdn_checkpoint", save)

    def kernel(q, k, v, g, beta, **kwargs):
        assert kwargs["chunk_size"] == 64 and kwargs["output_final_state"]
        assert not {"checkpoint_offsets", "checkpoint_state", "return_intermediate_states"}.intersection(kwargs)
        cu = kwargs["cu_seqlens"]
        calls.append(len(cu) - 1)
        y = v if kwargs["layout"] == "BSND" else v.transpose(1, 2)
        parts = [
            y[:, lo:hi].cumsum(1) + kwargs["initial_state"][i]
            for i, (lo, hi) in enumerate(zip(cu[:-1], cu[1:], strict=True))
        ]
        last = torch.cat([x[:, -1:] for x in parts], 0)
        state_ptrs.append(last.data_ptr())
        return torch.cat(parts, 1), last

    x = torch.ones(1, 338, 1, 1, dtype=torch.bfloat16)
    init = torch.tensor([1, 2, 3], dtype=x.dtype).view(3, 1, 1, 1)
    output, final = gdn_checkpoint.run_fla_checkpoint_prefill(
        None, meta, None, x, x, x, x[..., 0], x[..., 0], init, kernel
    )
    tails = sum(0 < off < n for n, off in zip(lengths, offsets, strict=True))
    assert calls == ([3, tails] if tails else [3])
    assert saved[0].flatten().tolist() == [
        i + (off or n) for i, (n, off) in enumerate(zip(lengths, offsets, strict=True), 1)
    ]
    assert final.flatten().tolist() == [130, 66, 148]
    assert output.flatten().tolist() == [i + t for i, n in enumerate(lengths, 1) for t in range(1, n + 1)]


@pytest.mark.parametrize("bad", ["short", "output", "state", "dtype", "valid"])
def test_fla_prefill_result_contract(bad):
    from vllm_ascend.device.device_op import _unpack_fla_prefill

    output = torch.zeros(1, 64, 2, 4, dtype=torch.bfloat16)
    state = torch.ones(1, 2, 4, 4, dtype=output.dtype)
    result = [output, state]
    if bad == "short":
        result = result[:1]
    elif bad == "output":
        result[0] = output.transpose(1, 2)
    elif bad == "state":
        result[1] = state[:0]
    elif bad == "dtype":
        result[1] = state.float()
    args = result, state, state, None, output.shape, output.dtype
    if bad == "valid":
        out, final = _unpack_fla_prefill(*args)
        assert out is output and final is state
    else:
        with pytest.raises(ValueError, match="FLA prefill"):
            _unpack_fla_prefill(*args)
