# SPDX-License-Identifier: Apache-2.0
"""Extract per-invocation device timings from a KDA replay msprof database."""

import argparse
import bisect
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median


def extract_timings(connection):
    markers = connection.execute("""
        SELECT m.startNs, m.endNs, s.value FROM MSTX_EVENTS m
        JOIN STRING_IDS s ON s.id = m.message
        WHERE s.value GLOB 'KDATIME_*' ORDER BY m.startNs
    """).fetchall()
    assert markers and len(markers) % 11 == 0
    starts = [start for start, _, _ in markers]
    groups = defaultdict(list)
    for launch, start, end, name in connection.execute("""
        SELECT p.startNs, t.startNs, t.endNs, n.value
        FROM CANN_API p JOIN TASK t ON p.connectionId = t.connectionId
        JOIN COMPUTE_TASK_INFO k ON k.globalTaskId = t.globalTaskId
        JOIN STRING_IDS n ON n.id = k.name
        JOIN STRING_IDS kind ON kind.id = t.taskType
        JOIN STRING_IDS api ON api.id = p.name
        WHERE kind.value LIKE 'KERNEL%' AND api.value = 'launch' ORDER BY t.startNs
    """):
        position = bisect.bisect_right(starts, launch) - 1
        if position >= 0 and launch <= markers[position][1]:
            assert start < end
            groups[markers[position][2]].append((name, (end - start) / 1000))
    assert set(groups) == {label for _, _, label in markers}

    samples = defaultdict(list)
    for label, tasks in groups.items():
        _, batch, mode, _ = label.split("_")
        assert mode == "whole" and len(tasks) == 1 and tasks[0][0] == "main_kernel", (label, tasks)
        samples[f"{int(batch)}_{mode}"].append(tasks[0][1])
    assert len(samples) == len(markers) // 11 and all(len(values) == 11 for values in samples.values())
    return {
        key: {"median_us": median(values), "samples_us": values, "kernels": ["main_kernel"]}
        for key, values in samples.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir", type=Path, help="msprof output directory containing one PROF_*/msprof_*.db")
    parser.add_argument("output", type=Path, help="Destination for JSON timings")
    args = parser.parse_args()
    (database,) = args.profile_dir.glob("PROF_*/msprof_*.db")
    with closing(sqlite3.connect(database)) as connection:
        results = extract_timings(connection)
    args.output.write_text(json.dumps(results))
    print(args.output, {key: timings["median_us"] for key, timings in results.items()})


if __name__ == "__main__":
    main()
