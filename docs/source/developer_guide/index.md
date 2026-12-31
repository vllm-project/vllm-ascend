# Developer Guide

This section is for developers who want to contribute to vLLM Ascend or understand its internal architecture.

## Contribution

- **[Contribute to vLLM Ascend](contribution/index.md)** — Where to start, and what happens to a pull request
- **[Set up a development environment](contribution/setup.md)** — Lint tools, local CI checks, and test containers
- **[Code style](contribution/code_style.md)** — The rules the linters enforce and the Python conventions
- **[Submit a pull request](contribution/pull_requests.md)** — Commits, title, description, CI commands, and the owner approval gate
- **[Write and run tests](contribution/testing.md)** — Unit and E2E tests, and how to register a new test
- **[How CI works](contribution/ci.md)** — What runs on a pull request, how tests are selected and routed, and what to do when CI fails

- **[Run E2E tests on a PR](contribution/e2e_ci_test.md)** — The `/ci e2e` command
- **[Nightly and weekly CI tests](contribution/nightly_ci_test.md)** — The `/ci nightly` command and how to add a test case
- **[Multi-node CI tests](contribution/multi_node_test.md)** — Multi-node test cases, and how to run them locally
- **[Profile from a PR comment](contribution/ci_profiling.md)** — Collecting profiler traces with `/ci nightly --profile`

- **[Operator contribution quality bar](contribution/operator_quality_bar.md)** — Evidence and quality requirements shared by all operator contributions
- **[Contributing Triton operators](contribution/triton_operators.md)** — Deliverables, upstream kernel overrides, and testing for Triton operators
- **[Contributing TileLang operators](contribution/contributing_tilelang_operators.md)** — Deliverables, registration, and integration for TileLang operators

- **[Writing documentation](contribution/doc_writing.md)** — Templates, translation, and preview
- **[Dependency version management](contribution/dependency_version_management.md)** — Where each dependency pin lives

## Design Documents

Explore the design documents covering patch architecture, CPU binding, model runner internals, disaggregated prefill, EPLB, ACL Graph, KV Cache Pool, custom operators, context parallel, quantization, and NPUGraph.

- **[Triton JIT warmup on Ascend](Design_Documents/triton_jit_warmup.md)** — Kernel registration, startup compilation and validation
- **[TileLang JIT warmup on Ascend](Design_Documents/tilelang_jit_warmup.md)** — Kernel registration, startup compilation, graph checks and validation
- **[CATLASS JIT warmup on Ascend](Design_Documents/catlass_jit_warmup.md)** — How vLLM Ascend warms up kernels from external packages and shares compiled binaries across workers

## Evaluation

- **[Using EvalScope](evaluation/using_evalscope.md)** — Model evaluation with EvalScope
- **[Using lm_eval](evaluation/using_lm_eval.md)** — Model evaluation with lm_eval
- **[Using AISBench](evaluation/using_ais_bench.md)** — Model evaluation with AISBench
- **[Using OpenCompass](evaluation/using_opencompass.md)** — Model evaluation with OpenCompass

## Performance and Debug

- **[Performance Benchmark](performance_and_debug/performance_benchmark.md)** — Benchmarking guide
- **[Optimization and Tuning](performance_and_debug/optimization_and_tuning.md)** — Performance optimization
- **[KV Cache Pool Troubleshooting](performance_and_debug/kv_cache_pool_troubleshooting.md)** — Fault isolation, error codes, and performance checks for KV Cache Pool and PD disaggregation
- **[Service Profiling Guide](performance_and_debug/service_profiling_guide.md)** — Service profiling
- **[msprobe Guide](performance_and_debug/msprobe_guide.md)** — Debugging with msprobe
