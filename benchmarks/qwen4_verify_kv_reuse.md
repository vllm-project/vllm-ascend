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
