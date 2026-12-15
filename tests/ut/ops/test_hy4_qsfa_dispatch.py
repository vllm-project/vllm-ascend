# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest
import torch

from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import c8_sparse_attention


@pytest.mark.parametrize(
    ("batch", "rows", "kv_rows", "with_sink", "with_lengths", "use_native"),
    [
        pytest.param(1, 512, 4096, True, False, True, id="prefill-with-sink"),
        pytest.param(4, 1, 2048, True, True, True, id="decode-with-sink"),
        pytest.param(1, 512, 4096, False, False, False, id="no-sink"),
    ],
)
def test_hy4_c8_qsfa_dispatch(monkeypatch, batch, rows, kv_rows, with_sink, with_lengths, use_native):
    from vllm_ascend.ops.triton.hy_v4_flash import mla_utils

    native = Mock(return_value=sentinel.native)
    stock = Mock(return_value=(sentinel.stock, None, None))
    monkeypatch.setattr(mla_utils, "is_950", lambda: True)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hy4_kv_quant_sparse_flash_attention", native, raising=False)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(kv_quant_sparse_flash_attention=stock))

    query = SimpleNamespace(
        device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, ndim=4, shape=(batch, rows, 32, 576)
    )
    kv = SimpleNamespace(dtype=torch.float8_e4m3fn, ndim=4, shape=(batch, kv_rows, 1, 656))
    indices = SimpleNamespace(dtype=torch.int32, shape=(batch, rows, 1, 2048))
    sink = torch.empty(32, dtype=torch.float32) if with_sink else None
    layout = {"layout_query": "BSND", "layout_kv": "BSND"}
    if with_lengths:
        layout["actual_seq_lengths_kv"] = torch.ones(batch, dtype=torch.int32)

    actual = c8_sparse_attention(query, kv, indices, sink, 1.0, **layout)

    called, unused = (native, stock) if use_native else (stock, native)
    assert actual is (sentinel.native if use_native else sentinel.stock)
    called.assert_called_once()
    if use_native:
        called.assert_called_with(query, kv, indices, sink, 1.0, layout.get("actual_seq_lengths_kv"))
    else:
        assert called.call_args.kwargs["sinks"] is sink
    unused.assert_not_called()
