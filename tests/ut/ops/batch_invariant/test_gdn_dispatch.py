# SPDX-License-Identifier: Apache-2.0
"""Check mixed GDN dispatch, state ownership and rejection before state writes."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.batch_invariant import gdn as dispatch


@pytest.mark.parametrize("split", [0, 1, 3])
@pytest.mark.parametrize("fail", [False, True])
def test_mixed_forward_writes_each_live_row_once(monkeypatch, split, fail):
    rows = split + 5
    meta = SimpleNamespace(num_spec_decodes=0, num_prefills=1, num_decode_tokens=split, num_actual_tokens=rows)
    layer = SimpleNamespace(prefix="gdn", dt_bias=None)
    ctx = SimpleNamespace(attn_metadata={"gdn": meta})
    native = dispatch.gdn
    monkeypatch.setattr(native, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(native, "_get_packed_conv_weights", lambda layer: None)
    monkeypatch.setattr(native.AscendGatedDeltaNetAttention, "_forward_core", Mock(side_effect=AssertionError))
    wait, save = Mock(), Mock()
    monkeypatch.setattr(native, "wait_for_kv_layer_from_connector", wait)
    monkeypatch.setattr(native, "maybe_save_kv_layer_to_connector", save)
    seen = []

    def segment(owner, metadata, x, a, b, weights, fusion):
        assert owner is layer and metadata is meta
        assert torch.equal(x + 1, a) and torch.equal(x + 2, b)
        seen.append(x.flatten().tolist())
        if fail and x[0].item() == split:
            raise RuntimeError("suffix failure")
        return x + 10

    monkeypatch.setattr(dispatch, "_decode_prefix", segment)
    monkeypatch.setattr(dispatch, "_prefill_suffix", segment)
    x = torch.arange(rows + 2, dtype=torch.float32)[:, None]
    out = torch.full_like(x, -1)
    if fail:
        with pytest.raises(RuntimeError, match="suffix failure"):
            dispatch.prefill_core(layer, x, x + 2, x + 1, out)
        save.assert_not_called()
    else:
        dispatch.prefill_core(layer, x, x + 2, x + 1, out)
        assert torch.equal(out[:rows], x[:rows] + 10)
        assert torch.all(out[rows:] == -1)
        save.assert_called_once_with("gdn", [])
    wait.assert_called_once_with("gdn")
    assert seen == ([list(range(split))] if split else []) + [list(range(split, rows))]
