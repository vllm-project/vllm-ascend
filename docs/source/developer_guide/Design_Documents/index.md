# Design Documents

This section provides an overview of the features implemented in vLLM Ascend. Developers can refer to this guide to understand how vLLM Ascend works.

- [KVPP: KV Cache Layer Parallelism](kvpp.md) — Physical cache placement, full-layer broadcast, and test design.
- [Persistent Incremental Csrc Build Cache](persistent_csrc_build_cache.md) — Fine-grained native build reuse, correctness identity, concurrency, and CI integration.
- [Triton JIT warmup on Ascend](triton_jit_warmup.md) — Kernel registration, startup compilation, and validation.
- [TileLang JIT warmup on Ascend](tilelang_jit_warmup.md) — Kernel registration, startup compilation, graph checks, and validation.
- [CATLASS JIT warmup on Ascend](catlass_jit_warmup.md) — How vLLM Ascend warms up kernels from external packages and shares compiled binaries across workers.
