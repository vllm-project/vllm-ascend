# SPDX-License-Identifier: Apache-2.0
"""GDN eager breaks must resolve the current forward context on every replay."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    override_forward_context,
)

from vllm_ascend.attention import gdn
from vllm_ascend.utils import weak_ref_tensor

PREFIX = "layers.0.linear_attn"


@pytest.mark.parametrize("route", ["plain", "packed", "scatter"])
@pytest.mark.parametrize("mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
def test_gdn_breakable_replay(route, mode):
    # Two rows, four tokens. Keep the input and output storage stable.
    qkvz = torch.zeros(4, 16)
    ba = torch.zeros(4, 4)
    out = torch.empty(4, 2, 2)
    scattered = torch.empty_like(out)
    idx = torch.tensor([3, 2, 1, 0], dtype=torch.int32)
    mask = torch.ones(4, dtype=torch.bool)
    calls = []

    def prepare(x, gates, *args, core_attn_out):
        return x[:, :12], x[:, 12:].view_as(out), gates[:, :2], gates[:, 2:], core_attn_out

    def core(qkv, b, a, dst, **kwargs):
        lengths = get_forward_context().attn_metadata[PREFIX]
        calls.append(lengths)
        dst.copy_(qkv[:, :4].reshape_as(dst) + lengths[0])
        if route == "scatter":
            kwargs["norm_scatter_out"].fill_(lengths[1])

    layer = SimpleNamespace(key_dim=4, value_dim=4, tp_size=1, num_v_heads=2, head_v_dim=2, _forward_core=core)

    def context(lengths):
        return override_forward_context(
            ForwardContext(
                no_compile_layers={PREFIX: layer},
                attn_metadata={PREFIX: lengths},
                slot_mapping={},
                cudagraph_runtime_mode=mode,
            )
        )

    segments = []

    def new_segment():
        segment = Mock(spec=["capture_begin", "capture_end", "replay"])
        segments.append(segment)
        return segment

    capture = BreakableCUDAGraphCapture()
    with (
        # Use the same helper as the Ascend worker. CPU arguments pass through unchanged.
        patch("vllm.compilation.breakable_cudagraph.weak_ref_tensor", weak_ref_tensor),
        patch.object(torch.cuda, "CUDAGraph", new_segment),
        patch.object(gdn, "fused_gdn_prepare", side_effect=prepare) as pack,
    ):
        with context((1, 3)), capture:
            if route == "plain":
                gdn.qwen_gdn_attention_core_norm_with_output(
                    qkvz[:, :12], ba[:, :2], ba[:, 2:], qkvz[:, 12:].view_as(out), out, PREFIX, False
                )
            elif route == "packed":
                gdn.qwen_gdn_packed_attention_core_norm_with_output(qkvz, ba, out, PREFIX, False)
            else:
                gdn.qwen_gdn_packed_attention_core_norm_scatter_with_output(
                    qkvz, ba, out, scattered, idx, mask, PREFIX, False
                )
        for segment in segments:
            segment.capture_begin.assert_called_once()
            segment.capture_end.assert_called_once()
        assert calls == [(1, 3)]
        if mode == CUDAGraphMode.FULL:
            assert len(segments) == 1
            assert capture.num_eager_breaks == 0
            return

        assert capture.num_eager_breaks == 1
        assert len(segments) == capture.num_graphs == 2
        for lengths in ((2, 2), (1, 3)):
            qkvz.fill_(len(calls))
            out.fill_(-1)
            scattered.fill_(-1)
            with context(lengths):
                capture.replay()
            assert torch.equal(out, qkvz[:, :4].reshape_as(out) + lengths[0])
            if route == "scatter":
                assert (scattered == lengths[1]).all()
        assert calls == [(1, 3), (2, 2), (1, 3)]
        assert [s.replay.call_count for s in segments] == [2, 2]
        assert pack.call_count == (0 if route == "plain" else 3)
