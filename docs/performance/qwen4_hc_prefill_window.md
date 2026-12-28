# Qwen4 HC Prefill window coalescing

Opt in through `enable_qwen4_hc_prefill_window=true` in additional config.
This draft ports the project's merged-window schedule and its required CV
kernels onto current main. It is independent of the small-row HC PR.

For local 2049-4096-row **pure Prefill**, BF16 HC4, width 8192, low rank 256
and epsilon 1e-6, run norm, the padded down projection and activation over
one 256-aligned window rather than scheduling two 2048-row windows. The
weight-stationary Cube/Vector up+gate stage consumes this merged activation.
The required CV kernels are included because current main lacks that baseline.
The port removes the experiment's process-wide monkeypatch and path/hash pins.

Selection uses scheduler metadata, not input size alone. Decode, mixed batches,
unknown phases, compilation/capture/warmup, incompatible layouts and other
hardware retain existing behavior. Original checkpoint parameters are retained;
prepared NZ/interleaved weights are private derived storage. Mutable scratch
is separated by device and NPU stream. Residual input is cloned before the
historical in-place CV combine so upstream input ownership is preserved.

Historical 20-request screening moved TTFT P90 from 518.142 to 515.433 ms,
but did not establish stable independent P90 improvement. Do not attribute
combined final-model results to window coalescing alone. This is not a new
current-main performance measurement.

Completed locally: phase/shape/capture/padding policy tests, syntax, Ruff and
diff checks. Before enabling outside a draft: verify NPU numerical behavior
and exact synchronization, full/partial/empty residual cases, static weights
and reload, all boundary sizes, multi-stream scratch ownership, end-to-end
TTFT and model accuracy. The new merged path deliberately does not run in
Decode graphs; graph lifecycle regression must still be checked.
