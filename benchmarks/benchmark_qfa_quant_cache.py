# SPDX-License-Identifier: Apache-2.0
"""Time split vs fused A3 QFA preparation in ACL graphs and verify changed-input replay."""

import argparse
import statistics as stats
from types import SimpleNamespace

import torch

from vllm_ascend.attention.attention_int8_gqa import (
    AscendQFA3Int8Impl,
    qfa_int8_page_size_bytes,
    qfa_int8_paged_cache_views,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import enable_custom_op

NUM_BLOCKS = 24242
BLOCK_SIZE = 128
HEAD_DIM = 256


def benchmark(n, offset, repeats, v_scale, heads):
    # Match a large packet pool. Compare the entire allocation, including unused slots.
    pitch = qfa_int8_page_size_bytes(1, BLOCK_SIZE, HEAD_DIM)
    raw = torch.full((NUM_BLOCKS * pitch,), 13, dtype=torch.int8, device="npu")
    cache = qfa_int8_paged_cache_views(raw, NUM_BLOCKS, 1, HEAD_DIM, BLOCK_SIZE)
    slots = torch.arange(n) + offset
    pages = torch.randperm(NUM_BLOCKS - 1)[slots // BLOCK_SIZE] + 1
    ix = pages.npu(), (slots % BLOCK_SIZE).npu()
    q, k, v = [torch.randn(n, h, HEAD_DIM, dtype=torch.bfloat16).npu() for h in [heads, 1, 1]]
    vs = torch.tensor([v_scale], device="npu")
    impl = object.__new__(AscendQFA3Int8Impl)
    impl.kv_sharing_target_layer_name = None
    meta = SimpleNamespace(
        num_actual_tokens=n, slot_mapping=ix[0] * BLOCK_SIZE + ix[1], qfa_int8_step_cache={"slot_index": ix}
    )

    def run(fused):
        impl._fused_quant_cache = fused
        return impl._prepare_qfa_inputs(q, k, v, cache, meta, None, vs)

    def ref():
        return run(False)

    def optimized():
        return run(True)

    def check(a, b):
        for x, y in zip(a, b):
            assert torch.equal(x.flatten().view(torch.uint8), y.flatten().view(torch.uint8))

    expected = ref()
    full = raw.clone()
    raw.fill_(13)
    check(expected, optimized())
    assert torch.equal(raw, full)
    del full
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        graphs = []
        outputs = []
        for f in [ref, optimized]:
            for _ in range(5):
                f()
            stream.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                for _ in range(repeats):
                    res = f()
            outputs.append(res)
            graphs.append(g)
            for _ in range(5):
                g.replay()
            stream.synchronize()
        times = [[], []]
        for j in range(15):
            for i in [(j + t) % 2 for t in range(2)]:
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                graphs[i].replay()
                end.record()
                stream.synchronize()
                times[i].append(round(start.elapsed_time(end) * 1000 / repeats, 3))
        print("us", n, offset, [stats.median(xs) for xs in times], flush=True)
        # Replay with changed data, zero rows, saturation and ties to even.
        k.copy_(torch.randn_like(k))
        q.copy_(torch.randn_like(q))

        k[0].zero_()
        q[0].zero_()
        vs.fill_(1.0)
        v[..., :8].copy_(
            torch.tensor([-256, -128, -2.5, -1.5, 0.5, 1.5, 127, 256], dtype=v.dtype).npu().expand(n, 1, 8)
        )

        ix[1].copy_(BLOCK_SIZE - 1 - ix[1])

        for i, g in enumerate(graphs):
            raw.fill_(13)
            g.replay()
            stream.synchronize()
            if i == 0:
                full = raw.clone()
            else:
                check(outputs[0], outputs[1])
                assert torch.equal(raw, full)
    torch.npu.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=397)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--offset", type=int, choices=range(BLOCK_SIZE), default=0, metavar="SLOT")
    parser.add_argument("--v-scale", type=float, default=0.081)
    parser.add_argument("--heads", type=int, choices=(2, 4, 8, 16), default=16)
    args = parser.parse_args()
    torch.npu.set_device(0)
    if not get_current_hardware_profile().supports(HardwareCapability.QFA_QUANT_CACHE) or not enable_custom_op():
        raise RuntimeError("Requires A3 with custom kernels enabled")
    torch.manual_seed(args.seed)
    print(f"Q heads: {args.heads}")
    print("units tokens offset [split, fused]")
    for tokens in (4, 16, 128, 256, 512, 1024, 4096, 8192):
        benchmark(tokens, args.offset, args.repeats, args.v_scale, args.heads)
