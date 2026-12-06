# RFC: A5 shared Engram table with dynamic readers and 2.5x lookup

Status: draft / experimental
Target: public design discussion, no private code.

## Summary

DeepSeek V4.1 Engram on A5 uses a 202.8 GB packed table (768M rows × 264 B).
This RFC describes an experimental shared-table service:

- one owner process registers the full table once over `MAP_SHARED`;
- per-card readers attach to a local owner and fetch rows with AIV-issued URMA
  READ WQEs;
- one 48-row READ batch per doorbell/CQE;
- lease-based readers can join, leave, renew, and retire on crash.

Measured on a real table, DP6/TP1/EP6, six co-located owners:

- 2k lookup wall is **0.39–0.54× vendor time** (1.9–2.5× faster);
- startup is **0.55–0.75× vendor**;
- PSS is **1.08×** the table (one physical copy);
- 8k prefill is serviceable; the vendor adapter is capped at 65,536 rows;
- join/leave/rejoin/renew/crash retirement pass, with zero row mismatches.

End-to-end throughput is **parity**, not a speedup. This RFC explains why and
what would be required to change it.

## Relationship to upstream shared Engram

Upstream already has `shared_engram` (MemFabric host mapping on 910C) and
`shared_engram_rdma` (HIXL selected-row READ on 910B and A5 UB). An in-flight
A5 node-local path (#24019, porting #22528 to main) also uses an owner plus
shared host pages; its consumers map the owner pages through UVA and reuse the
existing gather. This RFC is a second data plane for the same problem: the
consumer issues URMA READ WQEs from an AIV kernel, so the owner needs no HIXL
engine and no per-reader pinned host stage. The control plane is a Unix-socket
lease protocol with join, leave, renew, and TTL retirement.

The RFC does not propose replacing the HIXL path. It records a measured
alternative and the conditions under which it wins: 48-row batching, K shard
readers, and one 202.8 GB registration. Productization still needs a public RA
API. Both paths measured E2E parity on A5 in our runs.

## Design

1. **Owner**: maps one table file, registers it once, publishes endpoint, QP and
   MR keys. One owner per model card.
2. **Reader**: a thin RA session creates a device-domain jetty/JFC; the AIV
   kernel writes one READ WQE per scattered row and consumes CQEs. The reader
   writes into a persistent HBM MR; dequant produces bf16.
3. **Batching**: 48 rows per doorbell/CQE (`B-1` defer WQEs + one submit WQE).
   The row count of a lookup is unchanged; only the doorbell/CQE count drops.
4. **Sharding**: K readers per card, each with its own QP/CQ and EID. Owner and
   shards must come from one die's contiguous EID inventory.
5. **Membership**: reader leases with TTL; graceful close sends an explicit
   leave op; crash retirement falls back to TTL; same-EID rejoin works.
6. **Model integration**: opt-in (`ENGRAM_ROUTEB=1`), default off; unset means
   the vendor reader.

## Evidence

| Item | Result |
|---|---|
| 2k lookup isolated | 0.394–0.537× vendor time |
| 2k lookup whole-device | 0.476–0.534× vendor time |
| startup | 0.546–0.753× vendor |
| one table | PSS 1.084–1.085× |
| token identity | 0/8 short + 0/8 long |
| 8k | serviceable; vendor 65,536-row cap |
| membership | 8 rounds × 49,152 rows, 0 mismatch, 0 HOLD |

## Why E2E is parity

- 2k lookup is ~3 ms of a 470–670 ms TTFT.
- Decode long (rows=3072) is ~2.10 ms/token vs vendor ~5.88 ms/token, but c1
  token time is ~16.1 ms and throughput is 61.9 vs 62.1 tok/s.
- The model runs Engram preparation on a separate stream
  (`multistream_engram_overlap`), so lookup wall is hidden behind compute.
- Disabling that model-level flag was measured in a quiet window: Route B /
  vendor c1 long throughput was **0.9938×**, short **1.0122×**. The flag
  changes E2E by only ~1.5–3% and the stack ranking stays at parity. The
  reader-internal async paths remain (Route B shard streams and the HIXL
  transport), so this tests the model-level switch. The hiding therefore has
  additional sources: device async/pipelining, cross-rank EP queueing, or the
  lookup marker not being incremental critical-path time. That attribution is
  open.
- The 2k TTFT tail is a cross-rank EP scheduling wave: concurrent p90 1221.7 ms
  vs sequential one-rank-at-a-time p90 369.3 ms.

The lookup win is real at the component level. It has not produced an E2E
throughput win in the measured 2k, c1, or overlap-off cases. It remains
relevant where lookup sits on the critical path: 8k serviceability, cold start,
and lookup-bound workloads. Capturing the lookup into a graph is a separate
question; component graph replay reduces host submit but can add wall overhead,
and model-level benefit is unproven.

## Open questions

1. Can the private RA dependency be replaced by a public HIXL/CANN API?
2. Does a model-level graph capture of the lookup + dequant produce an E2E win?
3. Can the EP scheduling wave be reduced (balance scheduling, EPLB, chunked
   prefill, DP admission)?
4. What is the host-submit share of decode ITL in production?
5. What hides the lookup when `multistream_engram_overlap` is off, and does
   higher concurrency or larger prefill expose the component gap?

## Integration path

- Keep the feature opt-in and default off.
- Upstream the reader/kernel code only after the public API replacement or an
  accepted experimental build gate.
- Treat the owner service and lease protocol as a separate component.
- Do not claim an E2E speedup; publish the lookup and capability results with
  the parity boundary.

## Reproduction

The measurements above need an A5 environment, the RA/SHMEM headers used by the
owner and reader, and the 202.8 GB packed table. The CPU ABI tests and the
lookup kernel are portable; the device data plane is the part that requires the
private headers.
