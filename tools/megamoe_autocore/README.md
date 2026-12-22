# EP16 MegaMoE target decode

This experimental option selects 20, 24 or 28 AI cores for DeepSeek V4.1 Flash
target MegaMoE layers on 16 Ascend 950DT devices. The draft model keeps its
native kernels. Leave `megamoe_autocore` unset or set `mode` to `off` for the
ordinary execution path.

## Prerequisites

- Use the V2 runner with DP = EP = 16, TP = PP = 1, 32 redundant experts
  (R32), EPLB enabled, DSpark with three drafts, and `FULL_DECODE_ONLY`.
  Capture a full batch of 64 requests per rank with four rows per request.
  Only pure decode with all 256 actual rows on every rank is eligible.
- Use a DeepGEMM build exposing `low_latency` and `num_ai_cores` in both
  Python and the native MegaMoE binding. Keep the JIT headers available.
- The two V2 hooks in [vllm.patch](vllm.patch) are required on **every**
  worker when enabled. The patch was checked against vLLM revision
  `4cc0dd4cb95e7cbe783e2532778520cfda95b914`. From this repository's root,
  with `VLLM_DIR` pointing to your matching editable vLLM checkout, run

  ```bash
  patch="$PWD/tools/megamoe_autocore/vllm.patch"
  git -C "$VLLM_DIR" apply --check "$patch"
  git -C "$VLLM_DIR" apply "$patch"
  ```

  Restart the workers using that checkout. The hooks carry the vote on
  the existing DP exchange and record sequence lengths and verification
  counts before the next draft proposal overwrites them. Startup checks
  both hooks and compares the graph registry across all ranks.
- Provide KV capacity for 64 independent 128K contexts per rank. The
  forced-routing benchmark alone permits a 130944-token shared prefix
  with 64 private suffixes of 128 + 4096 tokens. That case requires prefix
  caching, local recompute, non-layerwise MooncakeConnectorV2 consumer,
  asynchronous EPLB with a 100000-step interval, and no virtual KV.
  Forced routing is for benchmarks only. Keep it off for normal inference.

## Collect and use a calibration

Use identical `--additional-config` settings on every rank. Merge the following
object into the existing configuration and run once per fixed tier, changing
`fixed_cores` to 20, 24 and 28. Use separate log directories for each run.

```json
{
  "megamoe_autocore": {
    "mode": "fixed",
    "fixed_cores": 20,
    "log_dir": "/tmp/megamoe_autocore/fixed20"
  }
}
```

Check the startup record for all three graph variants and successful replay
comparisons. Use contiguous rank-zero samples from a stable EPLB mapping
with at least 128K computed tokens per request. The following example uses
2048 measured steps per tier. Supply measured overheads in microseconds
and a conservative expected residence time in steps.

```bash
python tools/megamoe_autocore/calibrate.py \
  --fixed20 "$LOG20" --fixed24 "$LOG24" --fixed28 "$LOG28" \
  --paired-noise --steps 2048 --horizon "$HORIZON" \
  --control-us "$CONTROL_US" --trial-us "$TRIAL_US" --switch-us "$SWITCH_US" \
  --out calibration.json
```

For a dry run set `mode` to `shadow`. To allow switching set it to `adaptive`.
In both cases put the **contents** of the generated JSON object in
`megamoe_autocore.calibration`. Without matching calibration the controller
starts at 20 cores and does not initiate a trial. Recalibrate after a
workload, graph or expert mapping change.

The default minimum relative gain is 0.02. To use a 1% floor, set
`megamoe_autocore.min_relative_gain` to `0.01` alongside the paired
calibration. The larger of the floor and the two relevant same-tier noise
estimates gates the mean gain across two A/B/A confirmations. The controller
also checks drift, net savings, trial budget and sustained wall-time
regression. A safety request stays pending until the group executes the safe
tier. Inspect the rank-zero decision and dispatch records to distinguish
a trial from a committed selection.
