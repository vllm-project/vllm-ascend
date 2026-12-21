#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
r"""Build one workload calibration from contiguous coordinator JSONL traces.

Example (numbers are illustrative, not measured costs):
  python calibrate.py --fixed20 f20.jsonl --fixed24 f24.jsonl --fixed28 f28.jsonl \
    --warmup 128 --steps 1024 --horizon 128 --switch-us 250 --trial-us 1500 \
    --control-us 50 --out calibration.json

Each input is a single fixed run. Only event=sample rows are measured, using
EP16 step maxima and rank-0 completion timestamps. Native off emits no policy
logs: --off accepts a separately instrumented same-core (20) wall reference
in the same sample format (device_step_us optional). Use --control-us if no
matched off run exists. No output is written after a failed validation.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

# Allow offline calibration on a CPU host without importing the NPU plugin.
v2 = Path(__file__).resolve().parents[2] / "vllm_ascend/worker/v2"
sys.path.insert(0, str(v2))

from megamoe_autocore.audit import noise_p95, paired_noise_p95  # noqa: E402
from megamoe_autocore.controller import Calibration, Sample, _matches, _positive  # noqa: E402

MIN_STEPS = 1024


@dataclass
class Run:
    samples: list[Sample]
    wall_us: float
    span: int

    @property
    def device_us(self):
        return [s.device_step_us for s in self.samples]

    @property
    def kv(self):
        return fmean(s.kv_mean for s in self.samples)

    @property
    def skew(self):
        return fmean(s.route_skew for s in self.samples)


def read_run(path, cores, warmup=0, steps=None, off=False):
    """Validate a selected segment without joining across gaps or restarts."""
    samples, marks = [], []
    boundary = False
    epoch = run_bucket = None
    watermark = -1
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            where = f"{path}:{line_no}"
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected a JSON object")
            if row.get("event") == "startup" or row.get("kind") == "startup":
                manifest = row.get("manifest", {})
                cfg = manifest.get("config", {}) if isinstance(manifest, dict) else None
                if (
                    row.get("rank", 0) != 0
                    or not isinstance(cfg, dict)
                    or cfg.get("mode", "off" if off else "fixed") != ("off" if off else "fixed")
                    or (not off and cfg.get("fixed_cores", cores) != cores)
                ):
                    raise ValueError(f"{where}: wrong rank or mode in startup manifest")
                run_bucket = row.get("bucket")
                boundary = bool(samples)
            if row.get("event") == "reset":
                boundary = bool(samples)
            if row.get("event") != "sample":
                continue
            if warmup:
                warmup -= 1
                continue
            if boundary or row.get("rank", 0) != 0 or row.get("valid", True) is not True:
                raise ValueError(f"{where}: reset, mixed rank or invalid sample")
            if "mode" in row and row["mode"] != ("off" if off else "fixed"):
                raise ValueError(f"{where}: wrong mode for this run")
            current = tuple(
                row.get(k)
                for k in (
                    "run_id",
                    "group_epoch",
                    "graph_epoch",
                    "mapping_epoch",
                    "graph_id",
                    "policy_epoch",
                    "config_epoch",
                )
            )
            if epoch is not None and current != epoch:
                raise ValueError(f"{where}: run, epoch or graph changed")
            epoch = current
            sample = Sample(
                row["step_id"],
                row["cores"],
                row.get("device_step_us"),
                row["kv_mean"],
                row["route_skew"],
                row["bucket"],
                row.get("completed_us"),
            )
            if (
                type(sample.step_id) is not int
                or sample.step_id < 0
                or (samples and sample.step_id != samples[-1].step_id + 1)
            ):
                raise ValueError(f"{where}: invalid, missing, duplicate or reordered step")
            if type(sample.cores) is not int or sample.cores != cores:
                raise ValueError(f"{where}: expected {cores} actual cores")
            mark = row.get("watermark", sample.step_id)
            if type(mark) is not int or mark < max(watermark, sample.step_id):
                raise ValueError(f"{where}: stale group completion watermark")
            watermark = mark
            if (
                not _positive(sample.kv_mean)
                or not _positive(sample.route_skew)
                or sample.route_skew < 1
                or not isinstance(sample.bucket, str)
                or not sample.bucket
                or (not off and not _positive(sample.device_step_us))
            ):
                raise ValueError(f"{where}: incomplete workload or device timing")
            if run_bucket and sample.bucket.split(":")[0] != run_bucket:
                raise ValueError(f"{where}: workload differs from startup manifest")
            stamp = sample.completed_us
            if stamp is not None:
                if not _positive(stamp) or (marks and stamp <= marks[-1][1]):
                    raise ValueError(f"{where}: invalid or nonmonotonic completion time")
                marks.append((sample.step_id, stamp))
            samples.append(sample)
            if len(samples) == steps:
                break
    if len(samples) < MIN_STEPS or (steps is not None and len(samples) != steps):
        raise ValueError(f"{path}: got {len(samples)} samples, need {steps or MIN_STEPS} contiguous steps")
    if len(marks) < 2:
        raise ValueError(f"{path}: need at least two completion watermarks")
    first, last = marks[0], marks[-1]
    span = last[0] - first[0]
    # Coalesced completions have one observed timestamp, never one per step.
    # Require coverage across the selected run to avoid fitting a short tail.
    if first[0] - samples[0].step_id >= 128 or samples[-1].step_id - last[0] >= 128:
        raise ValueError(f"{path}: missing completion evidence for an entire endpoint slow window")
    return Run(samples, (last[1] - first[1]) / span, span)


def calibrate(args):
    if args.warmup < 0 or (args.steps is not None and args.steps < MIN_STEPS):
        raise ValueError(f"warmup must be nonnegative and steps >= {MIN_STEPS}")
    files = {n: getattr(args, f"fixed{n}") for n in (20, 24, 28)}
    if args.off is not None and any(args.off.samefile(path) for path in files.values()):
        raise ValueError("off must be a separate control run")
    runs = {n: read_run(path, n, args.warmup, args.steps) for n, path in files.items()}
    base = runs[20]
    control = args.control_us
    if args.off is not None:
        runs["off"] = read_run(args.off, 20, args.warmup, args.steps, off=True)
        control = base.wall_us - runs["off"].wall_us
        if control < 0:
            raise ValueError("negative observed overhead; repeat paired runs or supply measured --control-us")
    baselines = {n: fmean(runs[n].device_us) for n in files}
    noise = {n: noise_p95(runs[n].device_us, args.fast_window_steps, args.transition_steps) for n in files}
    window = (args.transition_steps, args.fast_window_steps, getattr(args, "lag", 5))
    paired = (
        {n: paired_noise_p95(runs[n].device_us, *window) for n in files}
        if getattr(args, "paired_noise", False)
        else None
    )
    cal = Calibration(
        bucket=base.samples[0].bucket,
        kv_mean=base.kv,
        route_skew=base.skew,
        baseline_us=baselines,
        wall20_us=base.wall_us,
        noise_p95=max(noise.values()),
        paired_noise=paired,
        paired_window=window,
        horizon=args.horizon,
        control_us=control,
        switch_us=args.switch_us,
        trial_us=args.trial_us,
    )
    kv, skew = [r.kv for r in runs.values()], [r.skew for r in runs.values()]
    if max(kv) > 1.05 * min(kv) or max(skew) > 1.10 * min(skew):
        raise ValueError("unmatched KV or routing means across runs")
    for label, run in runs.items():
        for sample in run.samples:
            if not _matches(sample, cal):
                raise ValueError(f"{label} step {sample.step_id}: workload bucket, KV or routing changed")
    summary = {
        label: dict(
            first=r.samples[0].step_id,
            last=r.samples[-1].step_id,
            steps=len(r.samples),
            wall_span=r.span,
            wall_us=r.wall_us,
            kv_mean=r.kv,
            route_skew=r.skew,
            noise_p95=noise.get(label),
        )
        for label, r in runs.items()
    }
    return cal, summary


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for cores in (20, 24, 28):
        cli.add_argument(f"--fixed{cores}", required=True, type=Path)
    cost = cli.add_mutually_exclusive_group(required=True)
    cost.add_argument("--off", type=Path, help="independent, externally timed same-workload 20-core off JSONL")
    cost.add_argument("--control-us", type=float, help="measured incremental control cost per step")
    cli.add_argument("--horizon", required=True, type=int, help="conservative remaining stable steps")
    cli.add_argument("--switch-us", required=True, type=float, help="extra cost of final switch")
    cli.add_argument("--trial-us", required=True, type=float, help="extra cost per triple outside device timings")
    cli.add_argument("--warmup", type=int, default=0, help="discard this many initial sample rows in every file")
    cli.add_argument("--steps", type=int, help="use this many consecutive samples per file (default: all)")
    cli.add_argument("--fast-window-steps", type=int, default=8)
    cli.add_argument("--lag", type=int, default=5)
    cli.add_argument(
        "--paired-noise",
        action="store_true",
        help="calibrate mean gain of two triples, requires at least 20 full pairs per tier",
    )
    cli.add_argument("--transition-steps", type=int, default=2)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    try:
        calibration, summary = calibrate(args)
        data = json.dumps(asdict(calibration), indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as out:
            out.write(data + "\n")
    except (ValueError, KeyError, OSError, OverflowError) as exc:
        cli.error(str(exc))
    print(json.dumps(dict(runs=summary, calibration=asdict(calibration)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
