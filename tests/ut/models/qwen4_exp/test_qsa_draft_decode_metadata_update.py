# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for in-place QSA draft decode metadata updates."""

from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import qsa as ascend_qsa
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAMetadataBuilder
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


class _DummyHiSparseSubclass(AscendQSAMetadataBuilder):
    pass


def test_draft_decode_update_capability_gates(monkeypatch):
    monkeypatch.setattr(ascend_qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder, "__init__", lambda *a, **kw: None)

    def make(cls, *, dcp: int = 1, pcp: int = 1, hisparse=None):
        cfg = NS(
            parallel_config=NS(decode_context_parallel_size=dcp, prefill_context_parallel_size=pcp),
            attention_config=NS(hisparse_config=hisparse),
        )
        return cls(None, ["layer0"], cfg, torch.device("cpu"))

    assert AscendQSAMetadataBuilder.supports_draft_decode_metadata_update is False
    assert make(AscendQSAMetadataBuilder).supports_draft_decode_metadata_update is True
    assert make(AscendQSAMetadataBuilder, dcp=2).supports_draft_decode_metadata_update is False
    assert make(AscendQSAMetadataBuilder, pcp=2).supports_draft_decode_metadata_update is False
    assert make(AscendQSAMetadataBuilder, hisparse=object()).supports_draft_decode_metadata_update is False
    assert make(_DummyHiSparseSubclass).supports_draft_decode_metadata_update is False


def test_update_draft_decode_metadata_refreshes_buffers_in_place():
    builder = object.__new__(AscendQSAMetadataBuilder)
    ratio = 4
    rows = 5
    compressed_meta = NS(
        seq_lens=torch.tensor([9, 15, 22], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4, 8], dtype=torch.int32),
    )
    buffers = {
        "compressed_lengths": torch.zeros(4, dtype=torch.int32),
        "residual_lengths": torch.zeros(4, dtype=torch.int32),
        "cu_seqlens_q": torch.zeros(5, dtype=torch.int32),
    }
    main_meta = NS(_qsa_draft_update_state=(compressed_meta, buffers, ratio, rows, None))

    builder.update_draft_decode_metadata(main_meta)

    torch.testing.assert_close(buffers["compressed_lengths"][:3], torch.tensor([2, 3, 5], dtype=torch.int32))
    torch.testing.assert_close(buffers["residual_lengths"][:3], torch.tensor([1, 3, 2], dtype=torch.int32))
    torch.testing.assert_close(buffers["cu_seqlens_q"][:4], torch.tensor([0, 2, 4, 5], dtype=torch.int32))

    # Simulate next draft decode step incrementing sequence lengths in place.
    compressed_meta.seq_lens.add_(1)
    builder.update_draft_decode_metadata(main_meta)
    torch.testing.assert_close(buffers["compressed_lengths"][:3], torch.tensor([2, 4, 5], dtype=torch.int32))
    torch.testing.assert_close(buffers["residual_lengths"][:3], torch.tensor([2, 0, 3], dtype=torch.int32))


def test_speculator_update_draft_decode_metadata_refreshes_qsa_adapter(monkeypatch):
    spec = object.__new__(AscendTargetDependentARSpeculator)
    adapter = MagicMock()
    spec.model_state = NS(qsa_prepared_input_adapter=adapter)
    called = []

    def fake_super(self, attn_metadata, num_reqs):
        called.append((attn_metadata, num_reqs))

    monkeypatch.setattr(
        AscendTargetDependentARSpeculator.__mro__[2],
        "_update_draft_decode_metadata",
        fake_super,
        raising=False,
    )
    meta = {"layer0": object()}
    spec._update_draft_decode_metadata(meta, num_reqs=4)

    assert called == [(meta, 4)]
    adapter.prepare_attention_metadata.assert_called_once_with(meta, full_graph=True)
