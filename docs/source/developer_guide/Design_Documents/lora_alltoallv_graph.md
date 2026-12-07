# Device-count AlltoAllV for MoE LoRA graphs

The host-split AlltoAllV dispatcher copies routing counts to the CPU and waits
for an event before allocating its receive tensor. FULL decode capture cannot
execute that wait. The device-count dispatcher keeps the count-dependent work
inside the graph, using the CANN 9.3 AscendC HCCL AlltoAllV API on A3.

The initial path supports unquantized MoE weights. The existing full-graph
configuration selects it when LoRA and AlltoAll expert communication are enabled
on supported hardware. Selection follows shared model configuration for both
eager prefill and captured decode. Quantized expert execution is rejected by
this path until its capacity-sized GMM contract is separately validated.

## Counts and storage

Each rank all-gathers a fixed-size expert histogram. Device operations derive
send counts, receive counts and prefix offsets. A registered MC2 operator
obtains the HCCL execution context and transfers these four vectors to UB. Its
device kernel passes the live counts and offsets to HCCL AlltoAllV. Registration
provides communication resources; the MoE strategy remains AlltoAll.

For EP size `R`, a source token bound `M`, top-k `K` and `L` local experts, the
receive storage bound is `max(1, R * M * min(K, L))` rows. Top-k selections are
distinct. Every source token can therefore send at most `min(K, L)` rows to one
receiver. `M` comes from the DP-wide token bucket prepared before model
execution, including a peer larger than the local batch. The existing vLLM DP
coordinator synchronizes graph mode and pads graph inputs to the same maximum
token bucket across ranks. This makes the bound valid for replay of that bucket,
including a locally idle rank. Tensor-parallel token sharding is included when
deriving the source bound.

Storage capacity is not a communication count. HCCL dispatch and reverse combine
send only the rows described by device counts. Expert GMMs consume per-expert
valid counts with capacity-sized input/output storage. Search over cumulative
counts reconstructs expert ownership without a data-dependent output shape.
Unused rows sort after valid rows; hidden states and adapter indices are masked.
The final combine masks unwritten GMM rows with `where`, so NaNs in unused
storage cannot leak through a multiplication by zero.

## Adapter identity and runner integration

Hidden states and global adapter IDs use the same dispatch counts and expert
permutation. Each receiver translates IDs through its current device slot table.
Base tokens and unused rows use `-1`. LoRA increments remain at their existing
boundaries: w13 before activation and w2 after the base down projection.

The residency coordinator reuses the existing worker LoRA manager for loading,
activation and eviction. It gathers the requested adapter union and loads each
receiver's expert shards before graph dispatch. Peers report activation errors
before entering device communication. No separate adapter cache or loader is
introduced. The coordinator is adapted from the correctness work in
[PR #23475](https://github.com/vllm-project/vllm-ascend/pull/23475).

The runner overrides existing extension points. `gather_batch_req_state` runs
once for real and idle forwards, unlike the local token-mapping hook, so it owns
the residency collective. `_set_active_loras` delegates token mapping to
upstream and refreshes the slot table without loading the same adapter twice.
Both hooks execute outside graph capture. Idle dummy forwards request zero
warmup adapters to preserve real expert weights. Runner integration is scoped
to unquantized EP; AllGather and quantized protocols retain separate acceptance.

Private access to the worker manager's slot identities is confined to the
coordinator. An upstream public slot-table interface should replace that access
when available. Upstream continues to own checkpoint loading and cache policy.

## Validation and costs

CPU regressions cover EP2/EP4, top-k 1/2, multiple local experts, unequal source
sizes, empty sources, zero receive, capacity bounds and receiver-local slots.
The two-device regression captures once per shape, then changes routing and
adapter slot assignments, including an empty source and adapter replacement.
It checks dispatch/GMM/combine against an independent reference and verifies
stable output and metadata addresses. Native NPU execution is required; CPU
mocks do not establish graph support.

The native operator has fixed-shape inputs and a mutating receive argument with
a Meta implementation. Its wrapper validates shapes, dtypes and contiguous
storage without reading route values. A source regression rejects host count
reads, split waits and the host-split transport in the new dispatcher.

Capacity buffers increase reserved memory, especially with large EP groups or
capture buckets. Sorting and masks also visit capacity-sized arrays, while
communication and expert matmuls use valid counts. Compare decode latency and
memory against same-version eager AlltoAllV with identical models, adapters,
topology and inputs. Successful capture alone does not establish a performance
improvement. A3/BF16 device evidence does not establish A5 or quantized support.


## Recorded A3 functional acceptance

The initial standalone patch was validated on vLLM-Ascend `6c6c551857` with
vLLM core `62d4bc3c7`, CANN 9.3.0.P253 and torch_npu 2.13.0.post1. It passed
106 CPU tests (11 existing skips), 42 native transport replay checks, 14 GMM
valid-row checks and 56 checks in the public two-NPU dispatch/GMM/combine test.
A two-layer BF16 Qwen3-MoE dummy-weight fixture at TP1/DP2/EP2 completed
FULL/eager/FULL restarts with 50 requests each. Each FULL run's 44 saved
responses matched eager tokens and selected-token logprobs exactly.

The later eight-layer real-weight GLM5.3-Flash TP2/DP2/EP4 test includes
separate model/layout/MLA prerequisites and compatibility fixes. Each mode
passed 513 requests and 255 controls; 513 eager/FULL pairs matched with zero
selected-token logprob difference. See the [complete validation snapshot](https://github.com/Annarine/vllm-ascend/tree/codex/b7-functional-validation-20261207/validation/b7-20261207)
for exact dependency heads, source patch, software versions and limitations.
These combined-model results must not be attributed to the B7 PR alone.

The recorded evidence is A3/BF16 functional acceptance. A5, quantized FULL,
dataset accuracy and production performance/peak-memory acceptance remain
separate. The A5 report in #24052 is not closed by this A3 implementation.
