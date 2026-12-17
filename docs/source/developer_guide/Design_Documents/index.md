# Design Documents

This section provides an overview of the features implemented in vLLM Ascend. Developers can refer to this guide to understand how vLLM Ascend works.

- [KVPP: KV Cache Layer Parallelism](kvpp.md) — Physical cache placement, full-layer broadcast, and test design.
- [Prefill PCP and DCP Push to Decode HiSparse](push_pcp_dcp_hisparse.md) — DCP-aware page mapping, partial-page writes, and isolated AscendStore shards.
- [Prefill PCP 和 DCP Push 到 Decode HiSparse](push_pcp_dcp_hisparse_zh.md) — 原有数据路径、边界页处理、AscendStore 分片隔离及设计理由。
- [Persistent Incremental Csrc Build Cache](persistent_csrc_build_cache.md) — Fine-grained native build reuse, correctness identity, concurrency, and CI integration.
- [Triton JIT warmup on Ascend](triton_jit_warmup.md) — Kernel registration, startup compilation, and validation.
- [TileLang JIT warmup on Ascend](tilelang_jit_warmup.md) — Kernel registration, startup compilation, graph checks, and validation.
