# QSA DCP group ownership

Qwen3.8 uses the same interleaved KV ownership as SFA. The compressed indexer
addresses four-token groups, so it uses a group interleave of `I / 4` for a
configured token interleave of `I`.

## Interface and invariants

- The QSA builder passes the token slot mask, request boundaries, and local
  compressed block table to vLLM's `get_compressed_slot_mapping`, also used by
  Kimi. A complete group writes one state on its owner. Replayed and padded
  rows carry slot `-1`.
- `distributed_topk(return_local=True)` returns the global winners owned by
  this rank as compact local group IDs. `prepare_qsa_gbsa_inputs` consumes
  these IDs and uses `dcp_local_length` to compute visibility in original tokens.
- The kernel emits local group IDs in selection order with `-1` padding, local
  group counts and visible token lengths, query offsets, and a page table per row.
- Interleave must be divisible by four. A compressed group and its partial tail
  therefore belong to exactly one rank. The scheduler block size must also be
  divisible by interleave, as required by vLLM's block-table mapping.
- All 512 complete groups can participate. The last three packed columns hold
  global tail token IDs, including when MTP reuses step 0. GBSA converts this
  visibility to a local prefix, so only the owner contributes residual tokens.
  A padded row contributes none, even if its packed buffer still holds a tail.
- Decode preserves input cache page strides and does not gather historical KV.
  Prefill uses the existing PCP global write view, then gathers allocated
  history pages and restores global token order for each local query segment.
- Rows with zero complete groups and zero trailing tokens have output zero and LSE negative infinity
  before the existing DCP output exchange/merge.

For token interleave `I`, world size `D`, rank `r`, and group ID `g`, the owner
is `floor(g / (I/4)) % D`. Its local ID is
`floor(g / (D*I/4)) * (I/4) + g % (I/4)`. Local prefix lengths use full rounds
plus the rank's clipped portion of the final round.

The decode BF16 LightningIndexerV2 path treats each query as a separate one-query
request. vLLM's `get_dcp_local_seq_lens` converts its global count of visible
complete groups into a rank-local count. The operator uses `mask_mode=0` and
`cmp_ratio=1`. It requests scores and reuses `distributed_topk` to select global
winners in rank-local coordinates. Queries are replicated across PCP, so main
attention keeps its TP-local heads without a query AllGather. GBSA returns local
output and FP32 LSE for the existing PCP-axis DCP merge. GDN head sharding and
the indexer's raw-key ring reuse the PCP implementation.

For prefill or a mixed batch, PCP ranks own different query segments. Both the
compressed indexer and main attention consume a full KV view and use their
existing unsharded operator paths. The QSA metadata builder prepares one page
selection and token-restoration mapping per cache group; layers reuse it.
Sub-page interleaves require token restoration because a global operator page
can contain tokens from several ranks. Empty query receivers still send pages.
Repeated local segments of one request share the restored pages. PCP keeps its
existing policy of recomputing TopK across MTP steps.

For mixed batches, QSA follows Kimi's prefill-only gather policy: keep one
replicated decode prefix and gather only the prefill suffixes. The raw indexer
metadata builder prepares the gather layout once per step; main K/V, raw
indexer keys and optional RoPE positions reuse it. QSA restores the original
request order before four-token compression; Kimi's slot-layout rearrangement
is unnecessary for this write view. Short prefill
segments remain prefill even when their local query length is one. This removes
duplicate decode rows from the input gather, not the later history-page gather
needed by the full-KV attention path.

Main K/V use the existing cache-store kernel's paired interface; raw and
compressed indexer keys retain its single-cache interface.

## Bounded prefill history

SFA and QSA reuse MLA's context planner through `kv_chunk_utils`. One workspace
per ubatch/lane holds at most 1 GiB of combined send and receive storage and is
reserved during profiling. Page geometry and DCP interleave determine aligned
chunk boundaries. Global request lengths determine collective order; repeated
PCP query fragments share history pages, and empty receivers still participate.
The metadata owns the address plan and reuses it across layers.
SFA/QSA keep a request whole when its history fits one chunk, splitting only
oversized histories. CPU query offsets limit each chunk's attention to the
local query range it covers; collectives still execute on every rank.

Histories within the budget keep one gather. Larger histories are consumed one
chunk at a time with an FP32 output/LSE aggregate. QSA filters global group IDs
into each chunk and preserves the saved MTP residual exactly once. If compressed
indexer history also exceeds the budget, local candidate scores and global IDs
are merged into one bounded TopK before attention. Pure decode retains sharded
KV and its existing distributed TopK/attention merge.

The transport workspace is reused only after its consumer on the calling
stream. Concurrent execution uses the existing WorkspaceManager ubatch/lane
ownership. The cap bounds communication storage, not all attention activations,
operator scratch space, or token-order restoration copies.

## Specialization and validation

World size, interleave, head count, and sparse width specialize the integer
kernel. Request lengths and group IDs are tensor values and do not specialize.
There is no autotuning or new warmup registry. Runtime calls use the public
wrapper. NPU compilation counts and performance still require hardware evidence.

CPU reference tests compare exact ownership, page-slot mapping, local prefix
lengths, the full selection plus its causal tail, and dense attention/LSE equivalence. NPU tests
exercise real Triton compilation and CANN GBSA output/LSE, including an empty
rank. Run:

```bash
pytest tests/ut/models/qwen4_exp/test_dcp.py tests/ut/models/qwen4_exp/test_qsa_upstream_abi.py
pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_dcp.py
torchrun --standalone --nproc-per-node=4 -m pytest --noconftest tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_qsa_pcp_dcp.py
```

QSA rejects DCP larger than PCP, keeping each DCP group inside a fixed TP rank.
The paired upstream topology currently permits DCP=1 or DCP=PCP under this
constraint; partial PCP subgroups are not enabled by this adapter. TP can be
enabled independently in the adapter, subject to head divisibility checks.
The implementation uses BF16 main and compressed caches. An omitted interleave
resolves to 128; explicit settings must preserve four-token groups.
Multi-rank HCCL, ACLGraph replay, real-weight accuracy, and AISBench performance
must be validated before claiming runtime support.

The paired vLLM revision `c410543d9` still validates non-MLA DCP as TP-axis
sharding. Ascend's existing model-config wrapper skips those TP-head checks
for DCP=PCP>1 using a validation-only copy; the runtime configuration keeps
its original DCP size. Remove this compatibility branch once supported vLLM
versions validate PCP-axis DCP correctly. Passing configuration validation
and multi-rank operator tests does not establish end-to-end model support.
