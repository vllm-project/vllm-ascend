# Cross-Encoder Mooncake Store SSD

This integration requires vLLM with `StoreLoadScheduler`, `StoreLoadSpec`,
`EncoderCacheAllocator`, and the `store_loads` / `store_copy_done` connector
metadata. Use Torch 2.13.0, torch-npu 2.13.0.post1, and
mooncake-transfer-engine-npu 0.3.14.post1. CPU contract tests do not establish NPU
correctness, SSD I/O, model accuracy, or performance; hardware validation is
still required.

Use `ECMooncakeConnector` with `cross_encoder_cache: true` on an encoder-only
producer. Producers require TP, PP and DP equal to one. The Ascend plugin selects
the Ascend worker and scheduler automatically. Configure
`mooncake_protocol: "ascend"` in `ec_connector_extra_config`, and set
`ec_buffer_device: "npu"` on the EC transfer configuration. Store configuration
also requires `protocol: "ascend"`.

The scheduler uses a separate CPU-only lookup client. Whole missing image groups
reserve normal encoder-cache capacity, sharing queued and in-flight images across
requests. The downstream asynchronous GET executor reads payloads directly into
the existing registered NPU staging pool. There is no CPU embedding receive slab.
`store_read_buffer_bytes` bounds object/read grouping; it does not allocate a host
slab on this path.

A single FIFO GET thread waits for pool leases before taking the native I/O lock.
Consecutive images from each dispatch share a batch GET when their object headers,
payloads and pool alignment fit within the read limit and total pool capacity.
Each image retains its own load ID and hit/miss result; a shared batch completes
after its cache copies are ready. Temporary pool pressure waits without allowing
later images to overtake the batch.
The existing payload callback sends P2P directly from those registered addresses.
A private NPU stream copies the payload into an independently owned cache tensor;
only confirmed completion publishes that tensor into the encoder cache. A pool
lease remains held until both its copy event and all direct P2P readers finish.
Uncertain completion remains fatal and retains the memory owners.

Computed outputs retain the existing deferred PUT and NPU P2P staging path.
The core `prepare_saves` selects outputs; `claim_saves` claims publication tickets.
The executor reports the admitted load IDs once. There is no second CPU loader,
independent asynchronous GET byte quota, or consume/discard acknowledgement loop.
The scheduler keeps the existing core group reservations and shared-group holds;
the NPU pool alone chooses receive addresses. Only small headers move to CPU for
validation; direct NPU reads do not establish SSD-to-NPU DMA without host staging
inside the native Store owner.

For a standalone Store, set `mode: "standalone-store"`,
`global_segment_size: 0` and `enable_offload: true` in the Store JSON. Start a
compatible external master and owner with SSD enabled. The NPU owner uses
`--protocol=ascend`. For embedded ownership, `enable_offload: true` passes
`enable_ssd_offload=True` to the native setup API. Native offload storage paths
and temporary buffers continue to use Mooncake's standard settings.

Pause request dispatch and drain HTTP requests, GET, device copies and PUT before
calling the public encoder-cache reset on every service. Keep Store objects and
clients across replay rounds. Concurrent reset is not supported.

The accompanying full validation workload retains MUIRBench 512 measurements,
16 warmups, 2350 original images, A/B/C groups and two opposite-encoder replays.
Each round checks output text, completion counts, successful PUT/load hashes and
actual disk-only copies. SSD configuration alone is not evidence of SSD coverage.
