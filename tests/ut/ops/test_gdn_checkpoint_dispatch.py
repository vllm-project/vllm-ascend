# SPDX-License-Identifier: Apache-2.0
"""Checkpoint integration tests using production functions and CPU tensors."""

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


def test_initialize_gdn_checkpoints(monkeypatch):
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

    gdn_checkpoint.initialize_gdn_checkpoints(layer)

    assert layer._ascend_internal_checkpoint_enabled
    assert layer._checkpoint_alignment == 64
    assert layer._checkpoint_exporter.state_len == 3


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
    monkeypatch.setattr("vllm.third_party.flash_linear_attention.ops.utils.SUPPRESS_LEVEL", suppress_level)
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


@pytest.mark.parametrize("chunk_size", [32, 64])
def test_fla_checkpoint_selection(chunk_size):
    lengths = [2 * chunk_size + 1, 0, chunk_size, chunk_size + 1]
    cu = torch.tensor([0, lengths[0], lengths[0], sum(lengths[:3]), sum(lengths)])
    offsets = torch.tensor([2 * chunk_size, 0, chunk_size, chunk_size])
    # The compacted sequences have 3, 1 and 2 chunks respectively.
    h = torch.arange(6, dtype=torch.bfloat16).view(1, 6, 1, 1, 1)
    final = torch.arange(10, 14, dtype=torch.float32).view(4, 1, 1, 1)

    selected = gdn_checkpoint.select_fla_checkpoint_states(h, final, cu, offsets, chunk_size)
    torch.testing.assert_close(selected[[0, 2, 3]].flatten(), torch.tensor([2.0, 12.0, 5.0]))


@pytest.mark.parametrize("chunk32", [False, True])
def test_fla_checkpoint_export(monkeypatch, chunk32):
    chunk_size = 32 if chunk32 else 64
    final = torch.ones(1, 2, 4, 4)
    h = torch.arange(64, dtype=torch.bfloat16).view(1, 2, 2, 4, 4)
    metadata = SimpleNamespace(
        checkpoint=SimpleNamespace(checkpoint_offsets=torch.tensor([chunk_size])),
        prefill_query_start_loc=torch.tensor([0, 2 * chunk_size]),
    )
    layer = SimpleNamespace(
        kv_cache=(torch.empty(2, 3, 4), torch.empty(2, 2, 4, 4)),
        _checkpoint_exporter=SimpleNamespace(export=Mock()),
    )
    monkeypatch.setattr(
        gdn_checkpoint, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda capability: chunk32)
    )

    gdn_checkpoint.export_fla_checkpoint_states(layer, metadata, torch.empty(2 * chunk_size, 4), h, final)

    selected = layer._checkpoint_exporter.export.call_args.kwargs["recurrent_checkpoint"]
    torch.testing.assert_close(selected, h[:, 1].to(torch.float32))


def test_prebuilt_chunk_selection_matches_fallback():
    lens = [96, 64, 128]
    offsets = [64, 64, 32]
    sel = gdn_checkpoint.prepare_fla_checkpoint_selection(lens, offsets, 32, torch.device("cpu"))
    args = (
        torch.arange(9.0).view(1, 9, 1, 1, 1),
        torch.full((3, 1, 1, 1), -1.0),
        torch.tensor([0, 96, 160, 288]),
        torch.tensor(offsets),
        32,
    )
    got = gdn_checkpoint.select_fla_checkpoint_states(*args, selection=sel)
    torch.testing.assert_close(got, gdn_checkpoint.select_fla_checkpoint_states(*args))
    assert got.flatten().tolist() == [2.0, -1.0, 6.0]


@pytest.mark.parametrize("chunk_size", [32, 64])
@pytest.mark.parametrize(
    "direct,at_end,transpose", [(True, False, False), (False, False, False), (True, True, False), (True, False, True)]
)
def test_fla_export_recurrent_rows(monkeypatch, chunk_size, direct, at_end, transpose):
    lens = [2 * chunk_size, 3 * chunk_size]
    offsets = [chunk_size, 3 * chunk_size if at_end else 2 * chunk_size]
    cu = torch.tensor([0, lens[0], sum(lens)])
    h = torch.arange(20, dtype=torch.bfloat16).view(1, 5, 1, 2, 2)
    if transpose:
        h = h.transpose(-1, -2)
    final = torch.full((2, 1, 2, 2), -1.0, dtype=h.dtype)
    sel = gdn_checkpoint.prepare_fla_checkpoint_selection(lens, offsets, chunk_size, torch.device("cpu"))
    metadata = SimpleNamespace(
        checkpoint=SimpleNamespace(checkpoint_offsets=torch.tensor(offsets)),
        prefill_query_start_loc=cu,
        non_spec_prefill_metadata=SimpleNamespace(fla_checkpoint_selection=sel),
    )
    layer = SimpleNamespace(
        kv_cache=(torch.empty(2, 3, 4), torch.empty_like(final)),
        _ascend_checkpoint_rows=direct,
        _checkpoint_exporter=SimpleNamespace(export=Mock()),
    )
    monkeypatch.setattr(
        gdn_checkpoint,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda capability: chunk_size == 32),
    )
    gdn_checkpoint.export_fla_checkpoint_states(layer, metadata, torch.empty(sum(lens), 4), h, final)
    args = layer._checkpoint_exporter.export.call_args.kwargs
    states = args["recurrent_checkpoint"]
    if direct and not at_end and not transpose:
        assert states.data_ptr() == h.data_ptr()
        states = states.index_select(0, args["recurrent_rows"])
    else:
        assert "recurrent_rows" not in args
    torch.testing.assert_close(states[0], h[0, 1])
    torch.testing.assert_close(states[1], final[1] if at_end else h[0, 4])


def test_empty_row_does_not_disable_direct_fla_export():
    sel = gdn_checkpoint.prepare_fla_checkpoint_selection([0, 96, 0], [0, 64, 0], 32, torch.device("cpu"))
    assert sel.is_final is None
    assert sel.indices.tolist() == [0, 2, 2]
