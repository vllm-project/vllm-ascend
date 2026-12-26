#!/usr/bin/env python3
"""Copy / SFA / split / fused / ready remote 的真实算子对照，无 Pool。"""
import argparse
from contextlib import closing, nullcontext
import json
import shlex
import statistics
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--bs", "--batch-size", dest="bs", type=int, default=32)
    p.add_argument("--misses", nargs="+", type=int, default=[0, 100, 300, 500, 1000, 2048])
    p.add_argument("--heads", type=int, choices=[32, 64, 128], default=32)
    p.add_argument("--source", choices=["ready", "dram"], default="ready")
    p.add_argument("--source-len", type=int, default=131072)
    p.add_argument("--paths", nargs="+", choices=["copy", "sfa", "split", "fused", "remote"],
                   help="默认copy/sfa/split/fused；ready、H32、BS<=32时还包括remote")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--skip-verify", action="store_true",
                   help="仅采集性能，跳过独立 golden 和额外验证 launch")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    if a.paths is None:
        a.paths = ["copy", "sfa", "split", "fused"]
        if a.source == "ready" and a.heads == 32 and a.bs <= 32:
            a.paths.append("remote")
    if (a.bs < 1 or a.warmup < 0 or a.iterations < 1 or a.source_len % 128
            or a.source_len < 8192 + max(a.misses)
            or a.source_len + 384 > 262144 or min(a.misses) < 0 or max(a.misses) > 2048):
        p.error("要求 BS>0、iterations>0、warmup>=0、每请求 union miss 0..2048，source-len 为有效页容量")
    if "remote" in a.paths and (a.source != "ready" or a.heads != 32 or a.bs > 32):
        p.error("remote 当前要求 --source ready、--heads 32、BS<=32")
    print("+ " + shlex.join([sys.executable, *sys.argv]), flush=True)
    import torch
    import torch_npu  # noqa: F401
    from reference_copy_sfa_a5 import (DeviceCase, RemoteReadyCase, make_fixture, golden,
                                       check_fixture, check_attention)

    device = torch.device(a.device)
    if device.type != "npu":
        p.error("--device 使用 npu:2 一类形式")
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = False
    if "950" not in torch.npu.get_device_name(device.index or 0):
        raise RuntimeError("需要 Ascend 950")
    results = []
    for misses in a.misses:
        print(f"REFERENCE_COPY_SFA_PREPARE bs={a.bs} misses={misses} source={a.source}", flush=True)
        fixture = make_fixture(batch=a.bs, routes=4, heads=a.heads,
                               source_len=a.source_len, cache=8192, union=misses,
                               tail=260, dtype=torch.bfloat16, seed=a.seed)
        check_fixture(fixture)
        reference = None if a.skip_verify else golden(fixture)
        case = DeviceCase(fixture, device, source=a.source)
        resident = fixture.expected.to(device)
        for path in a.paths:
            scope = closing(RemoteReadyCase(case)) if path == "remote" else nullcontext(case)
            with scope as runner:
                callback = getattr(runner, path)

                def prepare():
                    runner.reset()
                    if path == "sfa":
                        case.hbm.copy_(resident)

                def verify(output):
                    torch.npu.synchronize()
                    if path == "remote":
                        runner.verify()
                    torch.testing.assert_close(case.hbm.cpu(), fixture.expected, rtol=0, atol=0)
                    if path != "copy":
                        check_attention(output, reference)

                if not a.skip_verify:
                    prepare()
                    verify(callback())
                # 输入恢复及预置reply均在计时外；split的两个kernel之间不插Host同步。
                events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
                          for _ in range(a.iterations)]
                print(f"REFERENCE_COPY_SFA_RUN source={a.source} path={path} misses={misses}", flush=True)
                for _ in range(a.warmup):
                    prepare()
                    output = callback()
                for start, end in events:
                    prepare()
                    start.record()
                    output = callback()
                    end.record()
                torch.npu.synchronize()
                samples = [start.elapsed_time(end) * 1000 for start, end in events]
                if not a.skip_verify:
                    verify(output)
                result = dict(path=path, source=a.source, bs=a.bs, heads=a.heads,
                              tail_tokens=260, query_tail_tokens=[257, 258, 259, 260],
                              union_misses_per_request=misses, payload_bytes=a.bs*misses*656,
                              mean_us=statistics.mean(samples), p50_us=statistics.median(samples),
                              warmup=a.warmup, iterations=a.iterations,
                              verified=not a.skip_verify, timing="npu_event")
                results.append(result)
                print("REFERENCE_COPY_SFA_RESULT " + json.dumps(result), flush=True)
            del runner, scope
        # 不让上一 case 的大 source allocation 留到下一轮。
        del callback, output, case, resident, fixture, reference
        torch.npu.empty_cache()
    print("REFERENCE_COPY_SFA_SUMMARY", flush=True)
    for r in results:
        print(f"bs={r['bs']} miss={r['union_misses_per_request']} source={r['source']} "
              f"path={r['path']} tail_tokens={r['tail_tokens']} "
              f"mean_us={r['mean_us']:.3f} p50_us={r['p50_us']:.3f}")
    print("REFERENCE_COPY_SFA_OK", flush=True)


if __name__ == "__main__":
    main()
