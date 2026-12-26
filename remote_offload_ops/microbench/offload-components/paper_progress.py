"""采集/解析进度：TTY可选tqdm，日志环境使用稳定文本，不引入设备依赖。"""
from __future__ import annotations

import builtins
import sys
import time

_active = None


def emit(*values, sep=" ", end="\n", file=None, flush=False):
    """保留子进程实时输出，启用tqdm时避免日志覆盖进度条。"""
    stream = file or sys.stdout
    if _active is not None and _active.bar is not None:
        _active.bar.write(sep.join(str(v) for v in values), end=end, file=stream)
        if flush:
            stream.flush()
    else:
        builtins.print(*values, sep=sep, end=end, file=stream, flush=flush)


class Progress:
    """一个计数单位为一个case的一次独立repeat，不是kernel或迭代次数。"""

    def __init__(self, total, phase, mode="auto", stream=None):
        self.total, self.phase, self.mode = total, phase, mode
        self.stream = stream or sys.stderr
        self.counts = dict(ok=0, failed=0, retained=0, skipped=0)
        self.done = 0
        self.current = ""
        self.detail = ""
        self.bar = None
        self.started = time.monotonic()

    def __enter__(self):
        global _active
        self.previous = _active
        _active = self
        wants_bar = self.mode == "bar" or (self.mode == "auto" and self.stream.isatty())
        if wants_bar:
            try:
                from tqdm import tqdm
            except ImportError:
                builtins.print("PAPER_PROGRESS: 未安装tqdm，改用文本进度；可选安装 python -m pip install tqdm",
                               file=self.stream, flush=True)
            else:
                self.bar = tqdm(total=self.total, desc="Paper "+self.phase, unit="case-repeat",
                                dynamic_ncols=True, file=self.stream, mininterval=.2)
        return self

    def __exit__(self, exc_type, exc, traceback):
        global _active
        try:
            if self.bar is not None:
                self.bar.close()
            elif self.mode != "off":
                self._line("interrupted" if exc_type else "end")
        finally:
            _active = self.previous

    def start(self, group, case_id, repeat, repeats):
        self.current = f"{group}/{case_id} repeat={repeat+1}/{repeats}"
        self.detail = ""
        self._refresh("start")

    def stage(self, detail):
        self.detail = detail
        self._refresh("stage")

    def finish(self, status):
        self.counts[status] += 1
        self.done += 1
        if self.bar is not None:
            self.bar.set_postfix_str(self._postfix(), refresh=False)
            self.bar.update(1)
        elif self.mode != "off":
            self._line(status)

    def _postfix(self):
        counts = " ".join(f"{k}={v}" for k, v in self.counts.items())
        return f"{counts} {self.current} {self.detail}".strip()

    def _refresh(self, event):
        if self.bar is not None:
            self.bar.set_postfix_str(self._postfix())
        elif self.mode != "off":
            self._line(event)

    def _line(self, event):
        elapsed = time.monotonic()-self.started
        builtins.print(f"PAPER_PROGRESS phase={self.phase} done={self.done}/{self.total} "
                       f"event={event} elapsed_s={elapsed:.1f} {self._postfix()}",
                       file=self.stream, flush=True)
