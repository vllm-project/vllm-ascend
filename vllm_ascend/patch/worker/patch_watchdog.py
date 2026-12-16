# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import os
import sys
import time
import traceback

from vllm.utils.watch_dog import ThreadedWatchDog


def patched_watchdog_dump_stack(self, reason: str) -> None:
    try:
        os.makedirs(self.dump_dir, exist_ok=True)
        with open(self.dump_file, "a", encoding="utf-8") as f:
            f.write(f"\n>>> Call stack dump #{self.dump_seq} at {time.ctime()} due to {reason}\n\n")
            frames = sys._current_frames()
            for tid, frame in reversed(list(frames.items())):
                name = ""
                if tid == getattr(self, "main_thread_id", 0):
                    name = "(Main)"
                f.write(f"--- {name}thread {tid} ---\n")
                traceback.print_stack(frame, file=f)
            f.write("\n" + "=" * 64 + "\n")
        self.dump_seq += 1
        self.logger.info("[Watchdog]Dumped stack to %s due to %s", self.dump_file, reason)
    except Exception as e:
        self.logger.warning(
            "[Watchdog]Failed to dump stack trace to %s: %s",
            self.dump_file,
            e,
        )


# patch the dump_stack of ThreadedWatchDog
ThreadedWatchDog.dump_stack = patched_watchdog_dump_stack
