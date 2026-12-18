# SPDX-License-Identifier: Apache-2.0
"""Summarize the public CSV without accelerator libraries or raw worker logs."""

import csv
import statistics
import sys
from pathlib import Path


def summarize(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 30:
        raise ValueError("expected ten TP4 cycles per method")
    for method in ("native", "rebuild", "driver"):
        runs = [r for r in rows if r["method"] == method]
        if sorted(int(r["cycle"]) for r in runs) != list(range(1, 11)):
            raise ValueError(f"missing or duplicate cycles for {method}")
        sleep = statistics.mean(float(r["sleep_s"]) for r in runs)
        wake = statistics.mean(float(r["wake_s"]) for r in runs)
        print(f"{method}: Sleep {sleep:.3f} s, Wake {wake:.3f} s, total {sleep + wake:.3f} s")
        for t in (0, 3, 10):
            samples = [int(r[f"card{card}_{t}"]) for r in runs for card in (2, 3)]
            print(
                f"  +{t}s: mean {statistics.mean(samples):.2f} MiB, max {max(samples)} MiB, "
                f"<=10 MiB {sum(x <= 10 for x in samples)}/20"
            )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("measurements.csv"))
