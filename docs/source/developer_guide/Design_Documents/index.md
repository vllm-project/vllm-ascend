# Design Documents

This section provides an overview of the features implemented in vLLM Ascend. Developers can refer to this guide to understand how vLLM Ascend works.

- [KVPP: KV Cache Layer Parallelism](kvpp.md) — Physical cache placement, full-layer broadcast, and test design.
- [Persistent Incremental Csrc Build Cache](persistent_csrc_build_cache.md) — Fine-grained native build reuse, correctness identity, concurrency, and CI integration.
- [Triton JIT warmup on Ascend](triton_jit_warmup.md) — Kernel registration, startup compilation, and validation.
- [TileLang JIT warmup on Ascend](tilelang_jit_warmup.md) — Kernel registration, startup compilation, graph checks, and validation.
- [Mooncake PD 异构能力并入 V2 重构设计](mooncake_pd_heterogeneous_v2_refactor.md) - V2 transfer policy、模型 payload/layout strategy 与迁移验收。
