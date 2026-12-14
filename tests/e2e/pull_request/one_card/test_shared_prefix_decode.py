# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_ascend.attention import shared_prefix_decode as shared
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


def test_full_batch_physical_prefix():
    tables = SimpleNamespace(block_tables=[SimpleNamespace(gpu=np.empty((16, 260)))], block_sizes=[128])
    mirror = shared.SharedPrefixPages(tables, [0])
    counts = np.full((1, 16), 260)
    batch = SimpleNamespace(
        num_tokens=16,
        num_reqs=16,
        is_prefilling_np=np.zeros(16, dtype=bool),
        idx_mapping_np=np.arange(16),
        num_computed_tokens_np=np.full(16, 32901),
    )
    for row in range(16):
        mirror.update(row, (list(range(1, 261)),), counts, True)
    assert mirror.length(batch) == 32896
    for computed, expected in ((32767, 0), (32768, 32768), (32769, 32768)):
        batch.num_computed_tokens_np.fill(computed)
        assert mirror.length(batch) == expected

    for row in range(8, 16):
        mirror.update(row, ([800] + list(range(2, 261)),), counts, True)
    assert mirror.length(batch) == 0
    # Reusing a request slot with a shorter allocation must clear old pages.
    counts[0, 15] = 1
    mirror.update(15, ([1],), counts, True)
    assert not mirror.rows[0][15, 1:].any()


def test_refilled_block_table_between_replays():
    table = torch.tensor([[4, 7, 9], [4, 8, 10]], dtype=torch.int32)
    meta = SimpleNamespace(block_tables=table, seq_lens_list=[257, 258])
    context = {"layer": meta}
    suffix = shared.SplitParams("layer", False, page_stride=2)
    first = shared.SplitSource(context, 128).get(suffix)[0]
    assert first["block_table"].tolist() == [[14, 18], [16, 20]]

    # Same address, stride and split boundary, different physical pages.
    table.copy_(torch.tensor([[5, 11, 15], [5, 13, 16]], dtype=torch.int32))
    second = shared.SplitSource(context, 128).get(suffix)[0]
    assert second["block_table"].tolist() == [[22, 30], [26, 32]]

    table[:, 1] = 11
    third = shared.SplitSource(context, 256).get(suffix)[0]
    assert third["block_table"].tolist() == [[30], [32]]
    assert third["actual_seq_lengths_kv"] == [1, 2]


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A3, reason="Shared-prefix capture is enabled only on A3"
)
@pytest.mark.parametrize("tail_length", [1, 127, 128, 129])
def test_shared_private_page_boundary(monkeypatch, tail_length):
    # Physically discontiguous pages, K and V in neighboring lanes; the
    # single high-score token on either side makes off-by-one errors visible.
    batch, half = 16, 128
    ids = torch.arange(2 * batch, dtype=torch.int32).reshape(batch, 2) + 1
    table = torch.cat((torch.zeros(batch, 1, dtype=torch.int32), ids), dim=1)
    pairs = torch.zeros(1 + 2 * batch, 2, half, 2, 256, dtype=torch.bfloat16)
    pairs[0, 0, -1, :, 0] = 30
    pairs[0, 1, -1, :, 0] = 1
    for r in range(batch):
        first = int(ids[r, 0])
        pairs[first, 0, 0, :, 0] = 30
        pairs[first, 1, 0, :, 1] = (r + 1) / 16
        next_page = int(ids[r, tail_length // half])
        pairs[next_page, 0, tail_length % half, :, 0] = 32
        pairs[next_page, 1, tail_length % half, :, 2] = 8
    pairs = pairs.npu().flatten(-2)
    table = table.npu()
    meta = SimpleNamespace(block_tables=table, seq_lens_list=[half + tail_length] * batch)
    source = shared.SplitSource({"layer": meta}, half)

    # Run each captured task synchronously with its actual replay bindings.
    # End-to-end graph replay is covered separately on the model.
    def invoke(fn, kwargs, provider):
        fn(**{**kwargs, **source.get(provider)[0]})

    monkeypatch.setattr(shared, "register_task", invoke)
    monkeypatch.setattr(shared, "get_capture_resource", lambda key, make_workspace, use_max: make_workspace())
    impl = SimpleNamespace(num_heads=8, num_kv_heads=2, scale=1 / 16, _layer_name="layer")
    q = torch.zeros(batch, 8, 256, dtype=torch.bfloat16, device="npu")
    q[:, :, 0] = 16
    out = torch.empty_like(q)
    shared.capture_attention(impl, q, pairs[:, 0], pairs[:, 1], table, out)
    expected = torch.zeros_like(q, device="cpu")
    expected[:, :, 0] = 0.5
    expected[:, :, 1] = torch.arange(1, 17).view(16, 1) / 32
    torch.testing.assert_close(out.cpu(), expected, atol=0.004, rtol=0)
