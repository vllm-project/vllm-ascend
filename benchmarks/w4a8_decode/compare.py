# SPDX-License-Identifier: Apache-2.0
"""Compare paired runs, rejecting incomplete or unmatched data."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from run import DEFAULT_SIZES, verify


def read(path):
    return json.loads(path.read_text())


def summarize(root, size, repeat):
    times = []
    rates = []
    waves = []
    for trial in range(repeat):
        path = root / f"time{trial}/c{size}"
        stats = read(path / "summary.json")
        times.append(verify(path, size, False, root.name == "panel")["median_rank_mean_ms"])
        waves.append(stats["wave_tokens_per_sec"])
        counters = {k.removesuffix("_total"): v for k, v in stats["spec_delta"].items()}
        proposed = counters.get("vllm:spec_decode_num_draft_tokens")
        accepted = counters.get("vllm:spec_decode_num_accepted_tokens")
        if proposed and accepted is not None:
            rates.append(accepted / proposed)
    path = root / f"profile/c{size}"
    verify(path, size, True, root.name == "panel")
    rows = np.load(path / "global_counts.npy")
    blocks = (rows + 63) // 64
    return dict(
        cycle_ms=times,
        cycle_median_ms=statistics.median(times),
        cycle_variance_ms2=statistics.pvariance(times),
        wave_tokens_per_sec=waves,
        wave_acceptance=rates or None,
        first_blocks=float((rows > 0).sum(axis=-1).mean()),
        extra_blocks=float((blocks - (rows > 0)).sum(axis=-1).mean()),
        task_fraction={str(k): float(rows[rows >= k].sum() / rows.sum()) for k in (96, 256, 320)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    base = parser.parse_args().root
    stock, panel = base / "stock", base / "panel"
    a, b = (read(root / "manifest.json") for root in (stock, panel))
    for manifest, expected in ((a, False), (b, True)):
        if manifest["config"]["additional_config"].pop("enable_w4a8_weight_prepack") is not expected:
            raise ValueError("Wrong arm in manifest")
    if a != b:
        raise ValueError("Mismatched inputs, model or settings")
    report = {"probe_equal": read(stock / "probe.json") == read(panel / "probe.json"), "sizes": {}}
    # Older manifests used the four default batch sizes.
    for size in a.get("sizes", DEFAULT_SIZES):
        stat = summarize(stock, size, a["repeat"])
        opt = summarize(panel, size, a["repeat"])
        changes = {}
        for mode in ["profile", *(f"time{i}" for i in range(a["repeat"]))]:
            rel = Path(mode) / f"c{size}/output_ids.npy"
            x, y = np.load(stock / rel), np.load(panel / rel)
            if x.shape != (size, a.get("output_tokens", 1152)) or y.shape != x.shape:
                raise ValueError(f"Unexpected output shape for {rel}")
            changes[mode] = int(np.any(x != y, axis=1).sum())
        report["sizes"][size] = {
            "stock": stat,
            "panel": opt,
            "different_sequences": changes,
            "cycle_saving_pct": 100 * (1 - opt["cycle_median_ms"] / stat["cycle_median_ms"]),
        }
    print(json.dumps(report, indent=2))
    if not report["probe_equal"] or any(any(row["different_sequences"].values()) for row in report["sizes"].values()):
        raise SystemExit("Generated tokens differ. Investigate before attributing changes to the layout.")


if __name__ == "__main__":
    main()
