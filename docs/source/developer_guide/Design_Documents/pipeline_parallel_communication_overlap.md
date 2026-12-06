# Pipeline Parallel Communication Overlap

## Overview

Pipeline parallel (PP) communication can delay computation when sends are
waited at the next worker entry or receives inherit preceding compute-stream
work. This optimization uses dedicated communication streams and waits at the
points where tensors are consumed or overwritten.

## How It Works

### Sending

FULL ACLGraph and eager batches automatically use send overlap on non-last PP stages
without a microbatch runner.

The worker owns `PPSendRuntime`, which submits sends after the producer stream
and records graph output-write events directly on that stream, after HCCL
completion dependencies. No separate per-send completion event is allocated.
The coordinator retains source tensors until
its completed-send cleanup runs. The graph manager shares this
runtime and owns an external event for each captured graph.

During capture, the Ascend model wrapper inserts a wait after model forward,
before the output is copied into persistent graph storage. Before replay,
the corresponding event is recorded after outstanding sends. This allows the
next batch's preceding computation to overlap with the previous transfer.

The worker creates one send runtime for non-last stages without microbatch
execution when the resolved graph configuration is NONE, FULL, or
FULL_DECODE_ONLY. Every outgoing batch then uses this runtime without checking
its execution mode. PIECEWISE and FULL_AND_PIECEWISE configurations retain
standard sends for all batches, including FULL and eager batches.
FULL replay requires its captured output reuse event.
Eager batches send their output tensors directly and retain them until transfer
completion. Input preparation does not wait for previous sends. This adds no
send-buffer copy or CPU wait. Eager fallback batches in graph-enabled
deployments use the same path. Forwarding aux hidden states that alias the
runner's persistent intermediate storage is not protected against overwrite
by the next batch and requires separate adaptation.

### Receiving

`PPRecvRuntime` allocates inputs and submits receives on a dedicated stream.
`AsyncIntermediateTensors` waits for transport and reconstruction before the
compute stream consumes them.

Receive tensors record their use on the consumer stream before reconstruction.
All-gather reconstruction allocates its output on that consumer stream. After
forward submission, `mark_consumed()` queues only the consumer completion event
and releases the runtime's active batch reference. The allocator protects
storage while device reads remain pending. At the in-flight limit, the runtime
waits for the oldest consumer event before allocating another batch.

## Receive Capacity and Memory

Receive overlap is automatic on non-first PP stages, with a fixed limit of
two in-flight batches. The limit includes the active receive and earlier
batches still using their input storage. Two batches allow receiving B while
A computes. No receive runtime is created with PP=1.

Automatic KV cache sizing reserves the maximum template payload multiplied by
the in-flight limit, plus one batch of reconstruction headroom when TP exceeds
one. Explicit `kv_cache_memory_bytes` uses user-managed sizing.

## Limitations

Send overlap covers FULL graphs and eager execution. PIECEWISE graphs and microbatch
execution require separate output synchronization. Speculative decoding and
LoRA are allowed by the enablement check and require end-to-end validation.
Models returning views of other persistent buffers need synchronization at
those buffers' write sites before using direct eager sends.

Earlier PCP2 and DCP2 smoke tests passed on Qwen3-8B and DeepSeek-V2-Lite,
respectively. Subsequent runtime refactoring requires renewed device validation.
MiniMax-M3.1-Flash PCP and DCP tests encountered model-backend initialization
limitations.

Performance depends on exposed communication time, scheduling and resource
contention. Earlier serving comparisons showed lower TTFT in some workloads
without a consistent output-throughput improvement.
