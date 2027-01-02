#!/usr/bin/env python3
"""定位服务器实际使用的 npugraph_ex backend 与多流识别代码。"""

from __future__ import annotations

import argparse
import functools
import inspect
import shlex
import sys
from pathlib import Path


NEEDLES = (
    "No scope_enter node found",
    "apply_event_closure_with_multi_stream",
    "multi_stream_enabled is False",
)


def print_context(path: Path, context: int) -> int:
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except OSError:
        return 0
    hits = [i for i, line in enumerate(lines) if any(s in line for s in NEEDLES)]
    if not hits:
        return 0
    print(f"SOURCE_MATCH={path}")
    end_of_last_window = -1
    for hit in hits:
        begin, end = max(0, hit - context), min(len(lines), hit + context + 1)
        if begin <= end_of_last_window:
            continue
        print(f"\n--- {path}:{hit + 1} ---")
        for i in range(begin, end):
            print(f"{i + 1:5d}: {lines[i]}")
        end_of_last_window = end
    return len(hits)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=30, help="命中点前后打印的行数")
    args = parser.parse_args()

    print("REPRODUCE_COMMAND=" + shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]))

    import torch
    import torch_npu
    import torchair
    from torch._dynamo.backends.registry import lookup_backend

    print(f"TORCH_VERSION={torch.__version__}")
    print(f"TORCH_NPU_VERSION={getattr(torch_npu, '__version__', '<unknown>')}")
    print(f"TORCHAIR_VERSION={getattr(torchair, '__version__', '<unknown>')}")

    backend = lookup_backend("npugraph_ex")
    target = backend
    while isinstance(target, functools.partial):
        target = target.func
    target = inspect.unwrap(target)
    print(f"BACKEND={backend!r}")
    print(f"BACKEND_MODULE={getattr(target, '__module__', '<unknown>')}")
    print(f"BACKEND_SOURCE={inspect.getsourcefile(target) or '<unknown>'}")

    roots = {
        Path(module.__file__).resolve().parent
        for module in (torch_npu, torchair)
        if getattr(module, "__file__", None)
    }
    print("SEARCH_ROOTS=" + ",".join(map(str, sorted(roots))))
    matches = sum(
        print_context(path, args.context)
        for root in sorted(roots)
        for path in root.rglob("*.py")
    )
    print(f"NPUGRAPH_EX_SOURCE_PROBE_OK matches={matches}")
    return 0 if matches else 2


if __name__ == "__main__":
    raise SystemExit(main())
