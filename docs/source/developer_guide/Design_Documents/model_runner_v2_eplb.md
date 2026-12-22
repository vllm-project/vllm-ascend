# Model Runner V2 EPLB Architecture

Model Runner V2 on Ascend uses the upstream vLLM Expert Parallelism Load
Balancer (EPLB) control plane and adds a small Ascend-specific integration
plane. Upstream code owns load windows, policy execution, placement state, and
the rearrangement transaction. vLLM Ascend owns device routing, executed-load
recording, quantized expert-weight views, and the movement adapters (asynchronous
HIXL by default, Gloo CPU staging as fallback, and synchronous HCCL when
explicitly selected).

This page describes the current EPLB architecture. For the decisions
behind this ownership model, see
[RFC #13410](https://github.com/vllm-project/vllm-ascend/issues/13410). For
user-visible configuration and the supported feature matrix, see the
[EPLB user guide](../../user_guide/feature_guide/expert_parallelism_load_balancer.md).

## Mental model

EPLB has a control plane, a data plane, and a movement plane:

- The **control plane** decides where each logical expert is placed and when
  the placement changes. Its source of truth is the upstream `EplbState`.
- The **data plane** maps each token's logical expert choice to the physical
  expert installed on the local rank, runs fused MoE, and records the experts
  that actually executed.
- The **movement plane** exposes the real quantized expert storage and moves it
  either asynchronously in a background worker (`hixl` / `torch_gloo`, where
  the model-runner thread commits completed layers between forwards) or
  synchronously at step boundaries (`hccl`).

The Ascend integration adapts the boundaries between these planes; it does not
implement a second controller or placement lifecycle.

```mermaid
flowchart TD
    A["Upstream EPLB controller"] -->|"committed placement"| B["Ascend EPLB state"]
    B -->|"refresh in place"| C["Device lookup table"]
    D["Router logical expert IDs"] --> C
    C -->|"physical expert IDs"| E["Quantized fused MoE"]
    E -->|"executed expert counts"| F["Load recorder"]
    F --> A
    A -->|"policy placement"| G["Quantization-owned weight views"]
    G <-->|"HIXL / HCCL direct transfer (Gloo fallback)"| H["Peer EP ranks"]
    G -->|"main-thread commit"| B
```

## Component boundaries

| Component | Responsibility |
| --- | --- |
| Upstream `EPLBController`, `EplbState`, and async worker | Load windows, default policy invocation, placement calculation, and rearrangement ordering |
| `AscendEPLBController` | Batch load-collection-phase filtering and construction of Ascend state |
| `AscendEplbState` and `AscendEplbLayerState` | Stable device lookup derived from committed upstream placement |
| Router adapter | Per-instance logical-to-physical ID mapping without replacing the upstream router class |
| Fused MoE EPLB helpers | Device lookup and post-compute physical load recording |
| Quantization method | View of the expert tensors and metadata actually consumed by its kernel |
| `AscendHixlEplbCommunicator` | Default upstream asynchronous communicator: receiver-initiated one-sided reads between NPU memory regions registered with the HIXL engine |
| `AscendHcclEplbCommunicator` | Explicit synchronous communicator: direct NPU-to-NPU raw-byte transfers over HCCL `all_to_all_single` in byte-bounded rounds without persistent staging buffers |
| `AscendGlooEplbCommunicator` | Fallback communicator: upstream asynchronous contract implemented with CPU staging over Gloo |
| Platform patch | Capability adaptation, communicator selection consensus, and the narrow construction/commit hooks not exposed by upstream |

The platform patch is an entry adapter. Runtime routing, state management, and
communication live in explicit components so that patching does not become an
alternative implementation of EPLB.

## Request and layer flow

At runner initialization, platform validation checks EPLB mode, quantization
layout, and execution features. Unsupported combinations fail before serving.
Ascend uses the upstream EPLB control plane.

At the start of a Model Runner V2 batch, the runner tells
`AscendEPLBController` whether the batch belongs to the configured load
collection phase. The phase may collect all batches, prefill batches, or decode
batches. A mixed batch containing prefill work is classified as prefill, and
on disaggregated decode nodes prompt-tail recomputation is classified as
decode. This decision is made once per batch rather than once per token or
MoE layer. Phase filtering only applies to policies that consume custom load
statistics (STAIR); with the upstream `default` policy the field is accepted
but has no effect.

Each MoE layer then follows one routing path:

1. The upstream router selects logical experts and produces routing weights.
2. The instance-bound Ascend router adapter gathers physical expert IDs from
   the layer's device lookup.
3. The quantization method receives the routing weights and physical IDs and
   runs fused MoE. It does not select experts again.
4. After the fused MoE call returns, the EPLB load recorder accumulates token
   counts for each physical expert in the upstream load buffer when load
   collection is enabled for the batch.

Phase filtering applies only to the load submitted by a rank. Every rank still
advances the upstream EPLB state machine and participates in its collectives in
the same order, even when local batches belong to different phases.

The lookup is a fixed-shape device tensor whose object identity remains stable.
When placement changes, `AscendEplbLayerState` builds the new values and copies
them into the existing tensor. Long-lived router instances and compiled call
sites therefore keep a valid reference without reconstructing Python objects
in the layer hot path.

## Rearrangement and weight views

When an upstream load window closes, the configured policy calculates a new
placement — STAIR by default on Ascend, with the upstream `default` policy
available for comparison experiments — and the upstream asynchronous worker
moves the changed layers' expert weights through the selected transport. The
model-runner thread installs each published layer, commits its placement,
and refreshes the device lookup before acknowledging the receive workspace.
Routing never observes a lookup for an uncommitted placement.

The initial placement also differs from upstream when redundant experts are
configured: Ascend spreads the redundant physical experts round-robin across
EP ranks instead of appending them to the last ranks, so the very first
rearrangement starts from a balanced replica distribution.

Expert storage is quantization-specific. Some kernels consume independent
per-expert tensors, while others consume packed tensors or associated scale and
metadata layouts. Each supported quantization method exposes a weight view of
the exact storage read by compute. Rearrangement operates through that view;
it does not assume that a canonical model parameter is the active kernel
storage.

Support therefore requires all of the following for a format:

- the compute tensors and coupled metadata can be identified.
- the view preserves the ordering expected by the upstream movement contract.
- movement updates the same storage used by the fused kernel.
- post-move execution remains valid for repeated rearrangements.

Formats that cannot satisfy these conditions are rejected during validation.
The current format and execution-mode support table lives in the
[EPLB user guide](../../user_guide/feature_guide/expert_parallelism_load_balancer.md),
not in this architecture page.

## Communication and synchronization

The movement plane has three communicators implementing the upstream
communicator interface:

- `AscendHixlEplbCommunicator` (default, asynchronous): receiver-initiated one-sided reads
  between NPU memory regions registered with the HIXL engine. Participating
  expert weights and receive buffers from all models are registered as aligned,
  merged live tensor ranges. One state-owned HIXL session holds their underlying
  storage until deregistration succeeds. Unrelated allocator growth does not
  change these registrations. Each session supports up to 4000 merged regions
  across all participating models; larger sets fail before backend registration.
- `AscendHcclEplbCommunicator` (explicit `communicator="hccl"`, synchronous):
  direct NPU-to-NPU transfers over HCCL `all_to_all_single` in lockstep
  byte-bounded rounds (`max_batch_bytes=128 MiB` by default) that reuse one
  transient send/receive pool per layer. On NPU, raw physical bytes are packed,
  unpacked, and committed into live expert weights via coalesced
  `acl.rt.memcpy_async`, preserving internal `FRACTAL_NZ` and ND layouts
  without persistent staging buffers or HIXL memory registration.
- `AscendGlooEplbCommunicator` (fallback, asynchronous): CPU-staged P2P over Gloo with
  pinned staging buffers.

Communicator selection is a two-stage consensus. The config stage probes each
rank locally and records a provisional choice; the EPLB controller then
reduces the per-rank bindings (official `hixl` package or none) across the
EPLB group before the policy or state is built. The group uses HIXL only when
every rank resolves the official package; a missing package degrades the
whole group to Gloo and clamps the STAIR migration limits the user left unset
(explicitly configured limits are preserved with a warning). An explicit
`communicator` setting skips the
consensus. HIXL initialization or runtime failures fail fast instead of
falling back mid-flight: ranks may disagree on transfer progress and live
slots may already be in transition (see
[RFC #17572](https://github.com/vllm-project/vllm-ascend/issues/17572)).

Initialization confirms engine creation, registration, metadata exchange, and connection across ranks, failing fast on the first unreachable HIXL peer with rank and endpoint diagnostics. Explicit shutdown drains every submitted request, disconnects peers, confirms that incoming connections are gone, deregisters memory, and finalizes the engine. Failed cleanup, including initialization rollback, retains the remaining handles and storage on a fatal exception chain and terminates the worker before registered memory is released.

Asynchronous mode (`hixl` / `torch_gloo`) publishes one layer at a time from
the background worker and waits for the model-runner thread to commit the
placement and refresh the layer's device lookup before reusing the receive
workspace. Synchronous mode (`hccl`) plans changed layers on the trigger step
and paces their weight transfer, map commit, and in-place lookup refresh across
consecutive step boundaries (one changed layer per step by default), resetting
the next rearrangement interval after the final changed layer commits.

## Invariants

Changes to this integration must preserve these invariants:

1. Upstream placement state is the only source of truth for Model Runner V2.
2. Expert selection runs once; quantized compute consumes physical expert IDs.
3. The device lookup changes only after the corresponding placement commits.
4. Load is recorded in the physical expert ID space by the graph-safe routing
   operation and excludes padding.
5. Weight movement updates the exact storage used by the active quantized
   kernel.
6. The worker does not reuse transfer workspace before the main thread
   commits the layer and refreshes routing.
7. Unsupported modes fail during initialization instead of silently degrading.
8. EPLB-disabled execution stays isolated from the EPLB path.
9. The routing hot path avoids host loops, device-to-host synchronization, and
   mutable Python mapping work.

## Extension and debugging anchors

When adding a quantization format, begin with its expert-weight view and prove
that the fused kernel reads the moved tensors. Do not add layout knowledge to
the controller or router. When adding an execution mode, check its placement
commit boundary and whether router instances retain the stable lookup.

For stale or incorrect expert selection after rearrangement, inspect the
committed `EplbState` and the in-place lookup refresh. For successful movement
with unchanged model behavior, inspect the quantization-owned weight view. For
missing or shifted load statistics, verify that the fused routing operation
records physical IDs and excludes padding. Startup rejections should be checked against
the [EPLB user guide](../../user_guide/feature_guide/expert_parallelism_load_balancer.md) support matrix and
[additional configuration reference](../../user_guide/configuration/additional_config.md).

Useful log anchors: `Ascend EPLB selected …` lines record the communicator
consensus decision; `Ascend async EPLB cycle committed` and
`Ascend sync EPLB cycle committed` lines summarize each
committed movement cycle (predicted imbalance — mean and p95 max-to-average
rank-load ratios, lower is better — before and after, changed layers,
transfer counts); with `--eplb-config.log_balancedness true`, upstream
`EPLB step: … balancedness=…` lines record per-step load balance.

Repository test placement and registration rules are documented in the
[testing guide](../contribution/testing.md).
