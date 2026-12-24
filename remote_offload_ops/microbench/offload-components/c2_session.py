#!/usr/bin/env python3
"""在同一设备进程顺序执行 C2；每条路径仍使用原 fixture 和验证。"""
from contextlib import nullcontext, redirect_stdout
import json
import os
from pathlib import Path
import sys


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.log.write(value)
        return self.console.write(value)

    def flush(self):
        self.log.flush()
        self.console.flush()


def main(manifest):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / 'test'))
    from test_copy_sfa_mtp_c8 import main as run_variant

    plan = json.loads(Path(manifest).read_text())
    items = plan['items']
    print(f"C2_SESSION_WORKER_BEGIN pid={os.getpid()} device={plan['device']} cases={len(items)}", flush=True)
    legacy_stream = None
    if any(item['legacy'] for item in items) and any(not item['legacy'] for item in items):
        # 只在混合矩阵隔离legacy任务。所有legacy配置共用这一条流；
        # 不和fusion并发，也不改变任一路径内部的capture或事件边界。
        import torch
        import torch_npu  # noqa: F401
        torch.npu.set_device(plan['device'])
        legacy_stream = torch.npu.Stream()

    for item in items:
        directory = Path(item['directory'])
        directory.mkdir(parents=True, exist_ok=False)
        name = f"{item['case_id']}/repeat_{item['repeat']}"
        for step in item['steps']:
            variant = step['name']
            print(f'C2_VARIANT_BEGIN case={name} variant={variant}', flush=True)
            stream = torch.npu.stream(legacy_stream) if item['legacy'] and legacy_stream is not None else nullcontext()
            # 变体返回前已完成校验、销毁图、同步并关闭旧mock。失败则整个会话退出，
            # 不在潜在失败的设备上下文继续下一个配置。
            with (directory / f'{variant}.log').open('w', buffering=1) as log:
                with stream, redirect_stdout(Tee(sys.stdout, log)):
                    run_variant(step['command'][2:])
            print(f'C2_VARIANT_END case={name} variant={variant}', flush=True)
        (directory / 'c2_complete').touch()
    print(f'C2_SESSION_OK cases={len(items)}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
