# Developer Guide

This section is for developers who want to contribute to vLLM Ascend or understand its internal architecture.

## Contribution

- **[Contribution Guide](contribution/index.md)** — How to contribute to vLLM Ascend
- **[Testing](contribution/testing.md)** — Write and run unit, E2E, and nightly tests
- **[Doc Writing](contribution/doc_writing.md)** — Documentation contribution guide
- **[Multi-Node Test](contribution/multi_node_test.md)** — Multi-node testing guide
- **[Nightly CI Test](contribution/nightly_ci_test.md)** — Nightly CI testing
- **[E2E CI Test](contribution/e2e_ci_test.md)** — E2E CI testing

- **[Contributing Triton operators](contribution/triton_operators.md)** — Deliverables and operator quality requirements
- **[Contributing TileLang operators](contribution/contributing_tilelang_operators.md)** — Deliverables, operator quality requirements and integration for 950PR&950DT Products

## Design Documents

- **[MoE Communication Selection](Design_Documents/moe_communication_selection.md)**: Policy priorities, capacity contracts, configuration migration, and regression validation.

Explore the design documents covering patch architecture, CPU binding, model runner internals, disaggregated prefill, EPLB, ACL Graph, KV Cache Pool, custom operators, context parallel, quantization, and NPUGraph.

- **[Triton JIT warmup on Ascend](Design_Documents/triton_jit_warmup.md)** — Kernel registration, startup compilation and validation
- **[TileLang JIT warmup on Ascend](Design_Documents/tilelang_jit_warmup.md)** — Kernel registration, startup compilation, graph checks and validation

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
