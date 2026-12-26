# fused_add_argmax

## Description

- **Function**: Select the first maximum of each row of base logits plus Markov bias, without materializing the full sum. The production caller is `AscendDSparkSpeculator._sample_markov_chain` in Model Runner V2; Core retains batch preparation and dispatch. This is a DSpark greedy-drafting optimization, not a replacement for general sampling.
- **Formula**: `z = cast_to_input_dtype(fp32(a) + fp32(b))`; output the smallest vocabulary index maximizing `z`, with the pin-specific NaN rule below.
- **Algorithm flow**:
    1. Split each vocabulary row into `ceil(vocab / block)` tiles.
    2. Load both inputs, add with source-dtype rounding, and reduce each tile to a value/index pair.
    3. Reduce the partial pairs with the same tie/NaN rule and write one draft-vocabulary ID per row.
    4. The caller maps the draft ID to the target vocabulary before writing the next Markov dependency. Mapping is outside the two kernels.
- **Supported modes**: Eager and NPU graph capture/replay on Ascend. Intended for Atlas A2, Atlas A3, and 950PR&950DT Products with the supported Triton backend; actual cross-device validation is pending. No device family is excluded in dispatch. The existing PR description reports a prior 910B serving A/B; it does not validate this revision.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `a` | Input | Base logits `[rows, vocab]` | FP16 / BF16 / FP32 | ND, unit vocabulary stride |
| `b` | Input | Markov bias, same shape/dtype/device as `a` | Same as `a` | ND, unit vocabulary stride |
| `out` | Output | Draft IDs `[rows]`; positive element stride allowed | INT32 / INT64 | ND |
| `max_rows` | Attribute | Workspace row capacity, at least 1 | Python int | Scalar |
| `max_vocab` | Attribute | Workspace vocabulary capacity, in `[1, 2147483647)` | Python int | Scalar |
| `device` | Attribute | Device for both persistent scratch buffers | torch.device | NPU |
| `block` | Attribute | Positive power-of-two tile size; default 4096 | Python int | Scalar |
| `nan_as_neg_inf` | Attribute | Sanitize NaNs before selecting the maximum; default `True` | Python bool | Scalar |

## Constraints

- Both inputs are 2D, on the workspace device, with matching shape and dtype, `rows <= max_rows`, and `0 < vocab <= max_vocab`. Row strides may differ and rows may be non-contiguous. Zero rows perform no launches or writes.
- `out` is 1D with exactly `rows` elements and positive stride. Its contents are overwritten only at those elements. Inputs are unchanged. The caller must ensure that output does not alias either input or scratch; alias detection is not performed.
- `try_run` returns `False` without writing when shape/dtype/device/layout checks fail. `run` raises `ValueError` for the same unsupported inputs. Kernel/compiler failures are not swallowed.
- The selected ID requires exact equality with the parent sampler (`rtol=0`, `atol=0`), not floating-point output tolerances. Source-dtype addition rounding is preserved, including when rounding creates a tie.
- On the current supported release and Core main, `nan_as_neg_inf=True` matches `greedy_argmax`: NaNs become `-inf` and ties select the first index, including all-NaN/all-`-inf` rows. The optional `False` mode retains the legacy `torch.argmax` first-NaN rule for standalone callers; the production path uses the default. Positive infinity remains a valid maximum in either mode.
- Allocate the workspace before graph capture. Scratch storage is `8 * max_rows * ceil(max_vocab / block)` bytes. `run` performs no tensor allocations or host reads. Reuse only on one ordered stream; concurrent graph executions need separate workspaces. Graph replay must retain captured addresses.
- Integration is opt-in through `enable_dspark_fused_add_argmax` (default `false`). The existing additional config mechanism is used because this is an experimental implementation choice, independent of speculative token count, top-k or probabilistic sampling settings. No environment variable is added.
- Probabilistic sampling, top-k, acceptance-estimator consumers, output transforms, custom `sample_sequential` / `sample_markov_chain` hooks, and recurrent Markov heads use the parent path. Independent confidence-head outputs and draft-to-target mapping are retained.

### Tile selection and JIT specialization

4096 follows the upstream greedy sampler's tile and is a conservative starting point, not a device limit or a measured optimum. Correctness tests cover 2048, 4096 and 8192. Compare their total latency at the deployment's actual shapes before claiming that 4096 is fastest; block selection evidence is pending.

| Parameter/configuration | Specialization and rationale |
| --- | --- |
| Row count | Used only in launch grids; changing it alone does not specialize |
| Vocabulary, number of partials | `constexpr`; masks and scratch addressing depend on these model-level values |
| Tile and final reduction width | `constexpr`; required for `tl.arange` and reductions |
| NaN policy | `constexpr`; selected once for the installed vLLM pin |
| Input/output dtype | Pointer element types create variants |
| Input row strides, output stride | Runtime values with `do_not_specialize` |
| Output address alignment | Suppressed because sequential output columns have different alignment |
| Other tensor address alignment | Backend alignment classes may create variants; actual pointer values are not specialization keys |
| Compiler, source, target, options | Changes can require new artifacts |

No separate warmup registry is added. Required variants are reached through the normal graph-capture/warmup route, but actual startup coverage and serving compilation counts remain to be validated. Reduce unnecessary variants before adding registry warmup.

## Origin and Differences

- **Origin**: Uses the two-stage decomposition of upstream `vllm/v1/worker/gpu/sample/greedy_argmax.py`; the load/add and persistent workspace integration are Ascend-specific.
- **Differences**: Adds the Markov bias inside the first reduction, rounds to the source dtype, uses standard `tl.max` / `tl.min`, supports strided output columns, and reuses scratch. The full-vocabulary MRV2 greedy hook overlaps PR #16788; ownership of that common step must be agreed before merge. Whichever implementation lands must preserve draft-to-target mapping before the next Markov step.

## Test Cases

The nightly test calls the installed pin's real `DSparkSpeculator._sample_logits` as the oracle. It covers empty/single rows, tile boundaries, non-contiguous rows, strided INT32/INT64 outputs, graph replay with changed contents, ties, NaNs, infinities and low-precision rounding. The `[16, 131072]` case is a representative large-vocabulary shape, not a claim about the benchmark checkpoint's vocabulary; validate the actual checkpoint shape as well.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/spec_decode/test_dspark_fused_add_argmax.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dspark_fused_add_argmax.py
```

Run both supported vLLM pins. The CPU integration test compares complete sequential chains against the real parent, including mapped IDs consumed by later steps and confidence outputs. Its workspace is a CPU stand-in, so it does not validate Triton lowering.

### Standalone measurement

Use an actual step snapshot saved as `torch.save({'a': base_logits[:, step], 'b': bias}, path)`. Tensor-only snapshots are loaded with `weights_only=True`. The comparison uses the same input tensors, parent sampler and output stride for every tile; the baseline includes materialized addition, parent sampling and the output copy. Fused time includes both launches. Synthetic inputs are also available with `--vocab`, `--rows`, `--steps` and `--dtype`; label them as synthetic.

```bash
python benchmarks/benchmark_dspark_fused_add_argmax.py --inputs /path/to/step.pt
python benchmarks/benchmark_dspark_fused_add_argmax.py --inputs /path/to/step.pt --graph
```

Record the JSON output, device/software versions, actual shapes/strides, per-tile timings and exact ID mismatch counts. For individual partial/finish timings, attach an NPU profiler trace of the same run. Do not sum separately instrumented kernel times in place of the measured two-launch latency.

The benchmark counts this operator's `_do_compile` entries, including disk-cache lookups. Only a fresh process and empty Triton cache make these cold compilation counts. Its first shape and subsequent dynamic-row counts are microbenchmark phases, not model startup/serving counts. The instrumentation is restored after use and is absent from production execution.

### Remaining model and hardware evidence

- Run the nightly test on applicable devices and attach the actual CI/run URL.
- Compare actual requests under matched 910B A/B conditions and compare per-request, per-step draft IDs, both before and after target mapping. Also compare Markov inputs, confidence outputs and final generated IDs. Report compared/mismatched counts and the first mismatch. A microbenchmark snapshot does not establish request-level equivalence.
- Rerun serving throughput/latency and model accuracy on a fixed evaluation dataset after the semantics fix. Report versions, checkpoint, dataset, seeds, scheduler/graph settings and repeated measurements. The earlier acceptance rates (50.80% / 51.88%) alone do not prove either equivalence or a sampler difference.
- Instrument JIT entries in each actual worker process before initialization. Take a counter snapshot after model startup/warmup/capture, then report the serving delta with observed shapes, dtypes, strides and specialization keys. Distinguish cold compiler invocations from persistent-cache reuse. The standalone script's scoped counter can be reused for these two kernels; also report other compiles if claiming a route-wide total.
- Record validation results and links in the PR description. Hardware measurements and actual model startup/serving JIT counts have not been produced by this revision's authoring environment; NPU validation is CI testing only until real runs are attached.
