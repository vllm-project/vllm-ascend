# Qwen4Exp DFlash2 target verification — sparse KV reuse

Measure how often different queries of a single request select the same
complete KV groups during one target verification step. Start with A3,
BF16, fixed speculation length, decode only and PP = PCP = DCP = 1.
Exclude skip-topk, HiSparse and adaptive verification. Keep the existing
complete-group sort setting and record it with every run.

## Measurement contract

Sample prepared GBSA indices and counts with explicit valid rows, query
boundaries, request IDs, visible lengths and request block tables. Within
each layer, request and KV head, count selections M and distinct groups U.
Report 1 - sum(U) / sum(M), undefined for zero selections. Keep residual
tokens separate. Reject repeated IDs within a row. For rows {1,3}, {2,3}
and {}, membership masks are 001, 010 and 011, and the bound is 25%.

## Decision before changing dispatch

Profile unmodified CANN GBSA with index export disabled. Compare identical,
partially shared and disjoint selections with distinct query vectors and
matched shapes, page distribution and work. Check GBSA duration, HBM bytes,
L2 hits and Cube/Vector utilization. Mark missing counters unavailable.
Repeat on conversation, code and math workloads using anonymized aggregates.

Logical overlap alone cannot establish HBM savings. With measured GBSA
time fraction f, local speedup s and added preparation fraction h, the
projected speedup is 1 / (1 - f + f/s + h). Stop if even the zero-cost
upper bound misses the goal or CANN already exploits the overlap. Preserve
per-row causality, residuals and softmax in any subsequent prototype.

## Reproduce

From the repository root with PyTorch installed, run:

```bash
python benchmarks/qwen4_verify_kv_reuse.py --queries 4 --context 2048 --batch 1
```

Each row selects four groups per sampled 128-token page, reserving the
last page for residuals. The generator samples up to 128 pages and uses
the current QSA ratio of four. In the example all three cases have M=240
and 15 selected pages. U is 60, 150 and 240 respectively. Pairwise Jaccard
values follow ascending active row pairs. Empty unions produce JSON null.

On an A3 host with the plugin and CANN operators installed, add `--npu`.
The eager BF16 adapter uses six query heads, one KV head, dimension 256,
NHD pages, seed 42 and default complete-group sorting. It reuses Q/K/V
across cases. Three rotating trials each include five warmups followed by
`--iterations` calls (default 50). Each JSON line reports one trial mean
in milliseconds including preparation and metadata. Use `--case partial`
(or `identical`, `disjoint`) to isolate a profiler trace. No device index
export occurs in the benchmark. Use the profiler for isolated GBSA time.

Sweep queries 1/2/4/6/8, batch 1/8/32 and contexts 2048/8192/32768/65536.
Record revisions, launch command, device, CANN and torch_npu versions,
individual trials and dispersion. Compare end-to-end TPOT p50/p95,
throughput, acceptance and first greedy divergence separately on real
workloads before considering a dispatch change.

## Analyze a sampled target layer

Call `analyze` outside graph capture and timing. It copies tensors to the
host. Pass prepared indices [heads, rows, width], counts [heads, rows],
per-row visible lengths, original request query boundaries, token-to-request
mapping, explicit valid-row mask and request-level kernel page table.
Use the row-layout preparation result for visibility when packed GBSA
returns request lengths. Supply the actual ratio, page size and head
dimension. Preserve only anonymized summaries. Log layer and sort setting
alongside them. Never combine group identities across calls.

Byte estimates cover complete groups. With `int8=True` the analyzer counts
one FP32 dynamic K scale per token and head separately. Static V and P
scales are independent of selections. This is accounting only. The benchmark
executes BF16 exclusively. No serving feature is enabled or needs rollback.
