# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cover the fused KPool tail key/gate projection.

The cases pin the two properties the module itself has to keep: the stacked
weight preserves the ``[key; gate]`` row order, and a reload refreshes it in
place. The Triton write-back layout is covered by the one-card e2e case instead
of being re-implemented here.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

import vllm_ascend.attention.indexer_kpool as backend_module
import vllm_ascend.ops.keypool as keypool_module
from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.keypool import CANNKeyPoolOp, TritonFusedKeyPoolOp

HEAD_DIM = 4
HIDDEN = 8
LAYERNORM_EPS = 1e-6


def _backend(monkeypatch, speculative_tokens: int = 1) -> Glm5NextKPoolIndexerBackend:
    profile = get_hardware_profile(AscendDeviceType.A5)
    monkeypatch.setattr(backend_module, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(Glm5NextKPoolIndexerBackend, "_init_cann_ops", lambda self: None)
    torch.manual_seed(0)
    source = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1)
        ),
        n_head=2,
        head_dim=HEAD_DIM,
        topk_tokens=8,
        q_lora_rank=4,
        index_kpool=4,
        wq_b=nn.Linear(4, 2 * HEAD_DIM, bias=False),
        wk_weights_proj=nn.Linear(HIDDEN, 2 * HEAD_DIM, bias=False),
        k_norm=nn.LayerNorm(HEAD_DIM, eps=LAYERNORM_EPS, dtype=torch.float32),
        softmax_scale=0.5,
        index_kpool_compress_ape=nn.Parameter(torch.zeros(4, HEAD_DIM)),
        index_kpool_compress_gate=nn.Parameter(torch.randn(HEAD_DIM, HIDDEN)),
        k_cache=SimpleNamespace(prefix="indexer.k_cache", dtype=torch.bfloat16),
        tail_cache=SimpleNamespace(prefix="indexer.tail", compress_ratio=4, ring_capacity=4 + speculative_tokens),
        topk_indices_buffer=None,
    )
    backend = Glm5NextKPoolIndexerBackend(source, qk_rope_head_dim=0)
    backend.process_weights_after_loading()
    return backend


def _cann_op(backend: Glm5NextKPoolIndexerBackend) -> CANNKeyPoolOp:
    op = backend._keypool_op
    if isinstance(op, TritonFusedKeyPoolOp):
        op = op._fallback
    assert isinstance(op, CANNKeyPoolOp)
    return op


def test_weight_stacking_matches_two_projection_reference(monkeypatch):
    backend = _backend(monkeypatch)
    cann_op = _cann_op(backend)
    expected = torch.cat(
        (backend.wk_weights_proj.weight[:HEAD_DIM].detach(), backend.index_kpool_compress_gate.detach()), dim=0
    )
    assert cann_op._kg_weight is not None
    assert cann_op._kg_weight.shape == (2 * HEAD_DIM, HIDDEN)
    torch.testing.assert_close(cann_op._kg_weight, expected)


def test_plain_decode_skips_stacked_weight(monkeypatch):
    backend = _backend(monkeypatch, speculative_tokens=0)
    assert _cann_op(backend)._kg_weight is None


def test_fused_single_gemm_matches_two_projection_reference(monkeypatch):
    backend = _backend(monkeypatch)
    cann_op = _cann_op(backend)
    tail_hidden = torch.randn(6, HIDDEN)

    reference_linear = torch.nn.functional.linear
    calls = []

    def counting_linear(input, weight, bias=None):
        calls.append(weight)
        return reference_linear(input, weight, bias)

    monkeypatch.setattr(keypool_module.F, "linear", counting_linear)
    tail_key, tail_gate = cann_op._project_tail_key_gate(tail_hidden, None, None, LAYERNORM_EPS)

    assert len(calls) == 1
    assert calls[0] is cann_op._kg_weight
    assert tail_key is not tail_gate
    assert tail_key.shape == (6, 2 * HEAD_DIM)
    assert tail_key.is_contiguous()
    # The tail write adds `cols - head_dim` to the gate pointer, so the gate
    # must start at the second half of the fused buffer.
    assert tail_gate.data_ptr() == tail_key.data_ptr() + HEAD_DIM * tail_key.element_size()
    torch.testing.assert_close(tail_gate, tail_key[:, HEAD_DIM:])
    assert tail_gate.stride(0) == 2 * HEAD_DIM
    expected = torch.cat(
        (
            reference_linear(tail_hidden, backend.wk_weights_proj.weight[:HEAD_DIM]),
            reference_linear(tail_hidden, backend.index_kpool_compress_gate),
        ),
        dim=-1,
    ).float()
    torch.testing.assert_close(tail_key, expected)


def test_fused_with_norm_returns_contiguous_key_and_strided_gate(monkeypatch):
    backend = _backend(monkeypatch)
    cann_op = _cann_op(backend)
    tail_hidden = torch.randn(6, HIDDEN)
    norm_weight, norm_bias = backend.k_norm.weight, backend.k_norm.bias

    tail_key, tail_gate = cann_op._project_tail_key_gate(tail_hidden, norm_weight, norm_bias, LAYERNORM_EPS)

    fused = torch.nn.functional.linear(tail_hidden, cann_op._kg_weight).float()
    expected_key = torch.nn.functional.layer_norm(
        fused[:, :HEAD_DIM], (HEAD_DIM,), norm_weight, norm_bias, LAYERNORM_EPS
    )
    torch.testing.assert_close(tail_key, expected_key)
    torch.testing.assert_close(tail_gate, fused[:, HEAD_DIM:])
    assert tail_key.is_contiguous() and tail_key.stride(0) == HEAD_DIM
    # The gate stays a strided view of the fused buffer instead of a copy.
    assert tail_gate.stride(0) == 2 * HEAD_DIM
    assert not tail_gate.is_contiguous()


def test_reload_refreshes_fused_weight_in_place(monkeypatch):
    backend = _backend(monkeypatch)
    cann_op = _cann_op(backend)
    captured = cann_op._kg_weight
    assert captured is not None
    assert "_kg_weight" not in dict(backend.named_buffers(recurse=False))
    assert "_kg_weight" not in dict(backend.named_parameters(recurse=False))
    pointer = captured.data_ptr()

    for value, replace_storage in ((1.0, False), (2.0, True)):
        key_rows = backend.wk_weights_proj.weight[:HEAD_DIM]
        gate = backend.index_kpool_compress_gate
        # The fixtures keep the loaded weights as leaf parameters that require
        # grad, so the in-place refill has to run outside autograd.
        with torch.no_grad():
            if replace_storage:
                backend.wk_weights_proj.weight.data = torch.full_like(backend.wk_weights_proj.weight, value)
                gate.data = torch.full_like(gate, value + 1)
            else:
                key_rows.copy_(torch.full_like(key_rows, value))
                gate.copy_(torch.full_like(gate, value + 1))
        backend.process_weights_after_loading()
        assert cann_op._kg_weight is captured
        assert captured.data_ptr() == pointer
        torch.testing.assert_close(
            captured,
            torch.cat((backend.wk_weights_proj.weight[:HEAD_DIM].detach(), gate.detach()), dim=0),
        )


def test_replaced_parameter_objects_refresh_packing(monkeypatch):
    backend = _backend(monkeypatch, speculative_tokens=1)
    old_gate = backend.index_kpool_compress_gate
    old_ape = backend.index_kpool_compress_ape
    new_gate = nn.Parameter(torch.full((HEAD_DIM, HIDDEN), 3.0))
    new_ape = nn.Parameter(torch.full((4, HEAD_DIM), 2.0))
    backend.index_kpool_compress_gate = new_gate
    backend.index_kpool_compress_ape = new_ape
    assert backend._keypool_op.compress_gate is old_gate
    assert backend._keypool_op.compress_ape is old_ape
    backend.process_weights_after_loading()
    cann_op = _cann_op(backend)
    assert cann_op._kg_weight is not None
    torch.testing.assert_close(cann_op._kg_weight[HEAD_DIM:], new_gate.detach())
    assert backend._keypool_op.compress_gate is new_gate
    assert backend._keypool_op.compress_ape is new_ape
    assert cann_op.compress_gate is new_gate
    assert cann_op.compress_ape is new_ape


def test_cann_fallback_receives_replaced_gate_and_ape(monkeypatch):
    backend = _backend(monkeypatch, speculative_tokens=1)
    new_gate = nn.Parameter(torch.randn(HEAD_DIM, HIDDEN))
    new_ape = nn.Parameter(torch.randn(4, HEAD_DIM))
    backend.index_kpool_compress_gate = new_gate
    backend.index_kpool_compress_ape = new_ape
    backend.process_weights_after_loading()

    state = torch.empty(1, 4, 2 * HEAD_DIM)
    pooled = torch.zeros(1, HEAD_DIM)
    prepare = MagicMock(return_value=state)
    key_pool = MagicMock(return_value=pooled)
    gather = MagicMock()
    write = MagicMock()
    backend._keypool_op.bind_ops(
        prepare_keypool_state=prepare,
        key_pool=key_pool,
        gather_retained_hidden=gather,
        write_keypool_caches=write,
        fused_keypool_and_write_caches=MagicMock(),
    )
    metadata = SimpleNamespace(
        write_metadata=None,
        positions=torch.zeros(1, dtype=torch.int64),
        cum_query_lens=torch.tensor([1], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        start_pos=torch.zeros(1, dtype=torch.int32),
        pool_tail=torch.zeros(1, dtype=torch.int64),
        pooled_slot_mapping=torch.tensor([0], dtype=torch.int64),
        num_actual_tokens=1,
        pcp_hidden_restore_indices=None,
        indexer_row_shard=None,
        dcp_selection=None,
        kv_gather_block_ids=None,
        keypool_state_table=torch.zeros(1, 2, dtype=torch.int32),
        keypool_start_offsets=torch.zeros(1, dtype=torch.int32),
    )
    tail_metadata = SimpleNamespace(
        block_size=5,
        decode_query_bound=0,
        cann_inputs=SimpleNamespace(
            retained_indices=None,
            page_rows=5,
            write_indices=torch.empty(1, 1, dtype=torch.int64),
        ),
    )
    cache = torch.empty(1, 1, 1, HEAD_DIM, dtype=torch.bfloat16)
    tail = torch.empty(1, 5, 2 * HEAD_DIM, dtype=torch.float32)
    result = backend._forward_cann(
        torch.zeros(1, HIDDEN),
        None,
        None,
        cache,
        tail,
        metadata,
        tail_metadata,
        compute_topk=False,
    )
    assert result is None
    prepare.assert_called_once_with(tail, metadata.start_pos, tail_metadata, 4)
    key_pool.assert_called_once()
    assert key_pool.call_args.args[2] is new_gate
    assert key_pool.call_args.args[3] is new_ape
    write.assert_called_once()


@pytest.mark.parametrize("speculative_tokens", [0, 1], ids=["decode", "mtp"])
@pytest.mark.parametrize("mismatch", ["dtype", "shape"])
def test_refit_after_packing_rejects_incompatible_key_gate(monkeypatch, speculative_tokens, mismatch):
    backend = _backend(monkeypatch, speculative_tokens=speculative_tokens)
    cann_op = _cann_op(backend)
    if speculative_tokens:
        assert cann_op._kg_weight is not None
    else:
        assert backend._keypool_op._key_gate_weight is not None
    if mismatch == "dtype":
        new_gate = nn.Parameter(torch.randn(HEAD_DIM, HIDDEN, dtype=torch.float16))
    else:
        new_gate = nn.Parameter(torch.randn(HEAD_DIM + 1, HIDDEN))
    backend.index_kpool_compress_gate = new_gate
    with pytest.raises(RuntimeError, match="Cannot refit packed KeyPool weights"):
        backend.process_weights_after_loading()
