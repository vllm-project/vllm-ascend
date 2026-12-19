# Preload regression tests

All preload cases live in `test_preload.py`: `TestPreloadPR` has the basic cases
and `TestPreloadNightly` has the extended cases. `conftest.py` provides fixtures
and CI selection, `helpers.py` manages processes and assertions, and `runner.py`
executes models in fresh subprocesses and returns JSON measurements.

Ascend preload requires a vLLM build that provides `vllm.preload` (the vLLM
main commit pinned by vllm-ascend main or newer). It shares whole NPU storages
through the `npu_ipc` backend and always maps zero-copy. With the vLLM v0.34.0
and v0.35.0 releases only the default-load-format startup case and the
`ipc_cache` rejection case run; every other case is skipped.

Preload supports Atlas A2 and Atlas A3 hardware. Other hardware families,
including A5 (950PR/950DT), are rejected before weight loading; this is the
current preload support scope.

Preload also accepts non-quantized BF16 or FP16 MoE text models with standard
tensor parallelism. Set `weight_nz_mode=0` on both preload and serve, and keep
expert parallelism, EPLB and fused MC2 disabled.

The tests use one NPU and a non-quantized dense text model. The default model is
`Qwen/Qwen3-0.6B`; pass `--preload-model /path/to/checkpoint` to use a local copy.
Run from the repository root with the supported vLLM/CANN/torch_npu environment.
A skipped case does not establish preload functionality.

## PR coverage

File and directory targets select the PR cases by default; the collection hook
in `conftest.py` deselects the nightly class unless it is explicitly requested.

```bash
pytest -sv --durations=0 tests/e2e/pull_request/one_card/model_runner_v2/preload/test_preload.py
```

`TestPreloadPR` covers:

- Startup with the default load format: one case (all vLLM versions).
- `ipc_cache` rejection on vLLM 0.34.0: one case (vLLM 0.34.0 only).
- NPU storage IPC with repeated consumers and NZ rejection: three cases.
- BF16 eager zero-copy loading, inference equivalence and model memory
  accounting: one case.
- Missing daemon and dtype mismatch, each with strict rejection and explicit
  fallback to disk: four cases.
- Public preload/serve CLI and repeated completions requests: one case.

## Nightly coverage

The A2 nightly configuration selects `TestPreloadNightly` explicitly as
`preload-model-runner-v2`:

```bash
pytest -sv --durations=0 tests/e2e/pull_request/one_card/model_runner_v2/preload/test_preload.py::TestPreloadNightly
```

| Test | dtype | Execution |
| --- | --- | --- |
| Loading | BF16 | graph |
| Loading | FP16 | graph |
| YaRN cache rebinding | BF16 | eager |

The other two cases cover five repeated zero-copy restarts and ordinary NZ disk
loading. Each preload test has an independent producer; disk baselines are reused
within the module for matching configurations.

## Logs and device isolation

Engine and producer logs and JSON results are stored below pytest's temporary
directory; failures report the relevant log path. Shared fixtures clean up
process groups, including workers left behind after their parent exits.

Run on an otherwise idle device. The restart-drift check compares device free
memory and cannot distinguish allocations made by other workloads.
Preserve the inherited `ASCEND_RT_VISIBLE_DEVICES` selection when invoking pytest.
