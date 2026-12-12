# SPDX-License-Identifier: Apache-2.0
"""Compare device KV updates and paged attention with direct FP32 calculations."""

import math

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.patch.worker.inkling2_mini.paged import decode, write_kv

D, PAGE, REL = 128, 16, 1024


def reference(storage, k, v, q, relative, gate, sinks, slots, positions, blocks, requests, window):
    expected = storage.clone()
    kc, vc = expected.transpose(1, 2).split(D, dim=-1)
    output = torch.zeros_like(gate, dtype=torch.float32)
    for row, (slot, pos) in enumerate(zip(slots.tolist(), positions.tolist())):
        if slot < 0:
            continue
        page, off = divmod(slot, PAGE)
        kc[page, off].copy_(k[row])
        vc[page, off].copy_(v[row])
        start = max(0, pos - window + 1) if window else 0
        key_positions = torch.arange(start, pos + 1)
        pages = blocks[requests[row], key_positions // PAGE].long()
        offset = key_positions % PAGE
        raw_key = kc[pages, offset].float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        raw_value = vc[pages, offset].float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        distance = pos - key_positions
        bias = relative[row].float().index_select(-1, distance.clamp_max(REL - 1))
        bias.masked_fill_(distance[None, :] >= REL, 0)
        scores = torch.einsum("hd,nhd->hn", q[row].float(), raw_key) * (D**-0.5) + bias
        mixed = torch.einsum("hn,nhd->hd", scores.softmax(-1), raw_value)
        extra = (scores.logsumexp(-1) - sinks[row]).sigmoid()[:, None]
        output[row].copy_((mixed * extra).flatten() * gate[row].sigmoid())
    return expected, output.to(torch.bfloat16)


def fixture(rows, heads, kv_heads, max_context):
    pages = math.ceil(max_context / PAGE)
    total_pages = pages * rows + 3
    storage = torch.randn(total_pages, kv_heads, PAGE, D * 2, dtype=torch.bfloat16) * 0.13
    blocks = torch.randperm(total_pages, dtype=torch.int32)[: pages * rows].view(rows, pages)
    return {
        "storage": storage,
        "k": torch.randn(rows, kv_heads, D, dtype=torch.bfloat16) * 0.13,
        "v": torch.randn(rows, kv_heads, D, dtype=torch.bfloat16) * 0.13,
        "q": torch.randn(rows, heads, D, dtype=torch.bfloat16),
        "relative": torch.randn(rows, heads, REL, dtype=torch.bfloat16) * 0.3,
        "gate": torch.randn(rows, heads * D),
        "sinks": torch.randn(rows, heads),
        "blocks": blocks,
    }


def set_positions(f, positions):
    f["positions"] = torch.tensor(positions, dtype=torch.int64)
    slots = [
        int(f["blocks"][f["requests"][row], pos // PAGE]) * PAGE + pos % PAGE if pos >= 0 else -1
        for row, pos in enumerate(positions)
    ]
    f["slots"] = torch.tensor(slots, dtype=torch.int64)


def case(rows, heads, kv_heads, initial, alternate, context, window, queries_per_request):
    device = torch.device("npu", torch.npu.current_device())
    torch.manual_seed(20261209)
    cpu = fixture(rows, heads, kv_heads, context)
    cpu["requests"] = torch.arange(rows, dtype=torch.int32) // queries_per_request
    set_positions(cpu, initial)
    npu = {k: v.to(device) for k, v in cpu.items()}
    kc, vc = npu["storage"].transpose(1, 2).split(D, dim=-1)
    output = torch.empty((rows, heads * D), dtype=torch.bfloat16, device=device)
    requests = npu["requests"]

    def run():
        write_kv(npu["k"], npu["v"], kc, vc, npu["slots"])
        decode(
            npu["q"],
            npu["relative"],
            npu["gate"],
            npu["sinks"],
            kc,
            vc,
            npu["positions"],
            npu["slots"],
            requests,
            npu["blocks"],
            context,
            window,
            D**-0.5,
            output,
        )

    def check(label):
        expected, wanted = reference(**cpu, window=window)
        actual = output.cpu()
        assert torch.equal(npu["storage"].cpu(), expected), f"{label} changed unexpected KV entries"
        error = (actual.float() - wanted.float()).abs()
        torch.testing.assert_close(actual.float(), wanted.float(), rtol=0.01, atol=2e-4)
        print(
            f"{label} rows={rows} heads={heads} context={context} window={window} "
            f"max_abs={error.max().item():.6g} exactly_equal={(actual == wanted).float().mean().item():.4f}",
            flush=True,
        )

    run()
    check("eager")
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    # Use the same graph with different physical pages and a skipped padding row.
    before = cpu["storage"]
    cpu["blocks"] = torch.roll(cpu["blocks"], 1, dims=-1)
    set_positions(cpu, alternate)
    for name in ("blocks", "positions", "slots", "storage"):
        npu[name].copy_(cpu[name])
    graph.replay()
    torch.npu.synchronize()
    check("replay")
    assert torch.equal(before, cpu["storage"])


@pytest.mark.parametrize(
    ("rows", "heads", "kv_heads", "initial", "alternate", "context", "window", "queries_per_request"),
    [
        (1, 3, 1, [31], [64], 256, 0, 1),
        (2, 3, 1, [1026, 517], [1111, -1], 1152, 0, 1),
        (8, 3, 1, [93, 511, 585, 1095, 233, 777, 43, 101], [90, 520, 607, 1100, -1, 800, 73, 112], 1152, 1024, 1),
        (1, 24, 8, [4094], [4021], 4096, 0, 1),
        (8, 24, 8, list(range(4090, 4098)), list(range(4095, 4102)) + [-1], 8192, 0, 8),
        (8, 24, 8, list(range(8180, 8188)), list(range(8184, 8192)), 8192, 1024, 8),
    ],
)
def test_inkling2_paged_kv_replay(rows, heads, kv_heads, initial, alternate, context, window, queries_per_request):
    from vllm_ascend.device.device_config import get_device_config
    from vllm_ascend.device.hardware import AscendDeviceType

    if get_device_config()._device_type != AscendDeviceType.A5:
        pytest.skip("Inkling 2 Mini is validated on Ascend A5.")
    case(rows, heads, kv_heads, initial, alternate, context, window, queries_per_request)
