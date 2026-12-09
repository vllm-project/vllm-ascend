# SPDX-License-Identifier: Apache-2.0
"""Compare the 950DT QSA path with FP32 attention on explicitly selected CPU K/V rows."""

import pytest
import torch

from vllm_ascend.models.qwen4_exp.fp8_fia import fused_qsa, fused_qsa_by_request

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available() or torch.npu.get_device_name(0).split("_")[0] != "Ascend950DT",
    reason="Paged native-block-FP8 Qwen4 QSA is enabled on Ascend 950DT",
)


def reference(query, key, value, table, tokens_per_row):
    output = torch.zeros_like(query)
    kv_heads = key.shape[2]
    for row, selected in enumerate(tokens_per_row):
        if not selected:
            continue
        tokens = torch.tensor(selected)
        pages = table[0, tokens // 128]
        valid = (pages >= 0) & (pages < key.shape[0])
        tokens, pages = tokens[valid], pages[valid].long()
        if not tokens.numel():
            continue
        k = key[pages, tokens % 128].float().transpose(0, 1)
        v = value[pages, tokens % 128].float().transpose(0, 1)
        q = query[row].float().reshape(kv_heads, -1, query.shape[-1])
        scores = q @ k.transpose(-1, -2) * query.shape[-1] ** -0.5
        output[row] = (scores.softmax(-1) @ v).reshape_as(query[row])
    return output


@pytest.mark.parametrize(("rows", "capacity"), [(1, 128), (16, 128), (9, 3072), (4, 4096)])
def test_selected_groups_residuals_and_strided_pages(rows, capacity):
    torch.manual_seed(389)
    pages = capacity // 128
    q = torch.randn(rows, 16, 256, dtype=torch.bfloat16)
    k = torch.randn(pages * 2, 128, 2, 256, dtype=q.dtype)
    v = torch.randn_like(k)
    table = torch.randperm(pages, dtype=torch.int32)[None, :]
    if pages > 2:
        table[0, 1:3] = torch.tensor([-1, pages])
    positions = torch.arange(capacity - rows - 1, capacity - 1)
    req = torch.zeros(rows, dtype=torch.int32)
    if rows > 1:
        req[0] = -1
    packed = torch.full((rows, 515), -1, dtype=torch.int32)
    selected = []
    for row, pos in enumerate(positions.tolist()):
        # A reused selection can end before the live position. Keep the last valid
        # group in slot 511 even for a short prompt, independently of padding layout.
        group_count, tail = divmod(pos + 1 - row % 3, 4)
        groups = torch.randperm(group_count)[:512]
        if len(groups):
            packed[row, : len(groups) - 1] = groups[:-1]
            packed[row, 511] = groups[-1]
        residual = list(range(group_count * 4, group_count * 4 + tail))
        packed[row, 512 : 512 + tail] = torch.tensor(residual, dtype=torch.int32)
        selected.append([4 * g + i for g in groups.tolist() for i in range(4)] + residual if req[row] == 0 else [])
    actual = fused_qsa(
        q.npu(),
        k.npu()[::2],
        v.npu()[::2],
        packed.npu(),
        table.npu(),
        req.npu(),
        positions.npu(),
        torch.tensor([capacity - 1], dtype=torch.int32).npu(),
        torch.empty_like(q).npu(),
        capacity,
    )
    torch.testing.assert_close(actual.cpu(), reference(q, k[::2], v[::2], table, selected), atol=0.008, rtol=0.016)


def test_replay_reads_new_length_and_physical_pages():
    torch.manual_seed(724)
    capacity = 384
    q = torch.randn(1, 8, 256, dtype=torch.bfloat16)
    k = torch.randn(6, 128, 2, 256, dtype=q.dtype)
    v = torch.randn_like(k)
    packed = torch.full((1, 515), -1, dtype=torch.int32).npu()
    packed[0, 0], packed[0, 512] = 0, 4
    table = torch.tensor([[0, 1, 2]], dtype=torch.int32).npu()
    length = torch.tensor([5], dtype=torch.int32).npu()
    position = length - 1
    args = (q.npu(), k.npu()[::2], v.npu()[::2], packed, table, torch.zeros_like(position), position, length)
    output = torch.empty_like(args[0])
    fused_qsa(*args, output, capacity)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fused_qsa(*args, output, capacity)
    num_pages = k[::2].shape[0]
    for live, order in [
        (131, [2, 0, 1]),
        (268, [1, 2, 0]),
        (267, [2, -1, num_pages]),  # Only the first logical page is valid.
        (267, [-1, num_pages, -1]),  # No selected K/V rows remain.
        (267, [0, 2, 1]),  # Restore live pages on the same captured graph.
    ]:
        length.fill_(live)
        position.fill_(live - 1)
        new_table = torch.tensor([order], dtype=torch.int32)
        table.copy_(new_table)
        packed.fill_(-1)
        groups, tail = divmod(live, 4)
        packed[0, :groups] = torch.arange(groups, dtype=torch.int32).npu()
        if tail:
            packed[0, 512 : 512 + tail] = torch.arange(groups * 4, live, dtype=torch.int32).npu()
        graph.replay()
        torch.testing.assert_close(
            output.cpu(), reference(q, k[::2], v[::2], new_table, [list(range(live))]), atol=0.008, rtol=0.016
        )


def test_batched_paged_fia_keeps_request_pages_and_row_masks_independent():
    torch.manual_seed(709)
    q = torch.randn(12, 16, 256, dtype=torch.bfloat16)
    k = torch.randn(8, 128, 2, 256, dtype=q.dtype)
    v = torch.randn_like(k)
    table = torch.tensor([[1, -1], [2, 0]], dtype=torch.int32)
    lengths = torch.tensor([128, 133], dtype=torch.int32)
    requests = torch.tensor([0, 0, -1, 0] + [1] * 7, dtype=torch.int32)
    positions = torch.tensor([127] * 4 + [132] * 7, dtype=torch.int32)
    packed = torch.full((11, 515), -1, dtype=torch.int32)
    packed[:, :4] = torch.tensor([0, 31, 32, 0])
    packed[:, -1] = 132
    expected = torch.zeros_like(q)
    for i, req in enumerate(requests.tolist()):
        if req < 0:
            continue
        selected = [0, 1, 2, 3] + list(range(124, 128 if req == 0 else 133))
        expected[i : i + 1] = reference(q[i : i + 1], k[::2], v[::2], table[req : req + 1], [selected])
    out = torch.zeros_like(q, device="npu")
    fused_qsa_by_request(
        q.npu(),
        k.npu()[::2],
        v.npu()[::2],
        packed.npu(),
        table.npu(),
        requests.npu(),
        positions.npu(),
        lengths.npu(),
        out,
        [(0, 4, 128), (4, 11, 144)],
    )
    torch.testing.assert_close(out.cpu(), expected, atol=2**-6, rtol=2**-6)
