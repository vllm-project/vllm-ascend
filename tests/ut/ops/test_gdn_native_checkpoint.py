# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch

from vllm_ascend.ops.gdn_native_checkpoint import run_native_checkpoint_prefill


def test_packed_checkpoint_export_preserves_rows_and_output_order():
    snapshots = []
    calls = []

    def prefill(q, initial_state, prebuilt_meta, **kwargs):
        ends = prebuilt_meta.cu_seqlens_host
        calls.append(ends)
        states = initial_state.clone()
        for row, (start, end) in enumerate(zip(ends, ends[1:])):
            states[row] += q[:, start:end].sum()
        return q, states

    def export(checkpoint, recurrent_checkpoint, **kwargs):
        snapshots.append(recurrent_checkpoint.clone())

    q = torch.arange(39, dtype=torch.float32).reshape(1, 39, 1, 1)
    initial = torch.tensor([1.0, 2.0, 3.0])
    checkpoint = SimpleNamespace(query_lens=[0, 35, 4], offsets=[0, 32, 0])
    metadata = SimpleNamespace(
        checkpoint=checkpoint,
        non_spec_prefill_metadata=SimpleNamespace(chunk=None),
        prefill_query_start_loc=torch.tensor([0, 0, 35, 39]),
    )
    layer = SimpleNamespace(kv_cache=[torch.empty(1, 1), initial], _checkpoint_exporter=SimpleNamespace(export=export))
    out, final = run_native_checkpoint_prefill(
        layer, metadata, q, q, q, q, q, q, initial, 1.0, None, SimpleNamespace(fla_gdn_prefill=prefill)
    )
    assert calls == [[0, 32, 36], [0, 3]]
    torch.testing.assert_close(out, q)
    torch.testing.assert_close(snapshots[0], torch.tensor([1, 2 + sum(range(32)), 3 + sum(range(35, 39))]).float())
    torch.testing.assert_close(final, torch.tensor([1, 2 + sum(range(35)), 3 + sum(range(35, 39))]).float())
