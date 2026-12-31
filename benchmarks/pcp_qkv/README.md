# Native Q quantization and fused PCP cache replication on A3

The standalone benchmark measures whether quantizing Q locally can overlap
with peer KV writes over NPU IPC. It supports PCP2 and PCP4. The serving
path supports PCP2 only. Run the two experiments separately.

## Test PCP2 in a running model

Use a checkpoint with `QK_INT8_DYNAMIC_V_INT8` quantization, BF16 inputs,
32 query heads, two KV heads and a head dimension of 256. Keep sleep mode
off. Each pipeline stage must place its two PCP workers on mutually
accessible A3 devices on one trusted host. IPC handles grant write access
to the exported storage.

Merge the following settings into the existing launch command. Preserve
other keys in both JSON objects and pass each option only once.

```bash
--tensor-parallel-size 1 --prefill-context-parallel-size 2 \
--kv-cache-dtype int8 \
--compilation-config '{"cudagraph_mode":"NONE"}' \
--additional-config '{"enable_qfa_pcp2_fusion":true}'
```

For eligible prefill-only batches, each sender uses all vector cores
(48 on A3) for KV quantization and scatter into its local and peer caches.
The kernel writes K, K descales and V using each receiver's slots. This
replaces the KV payload AllGather and separate scatter. After the cache
write fence and notification, the native NPU operator quantizes the actual
Q rows and the caller transposes their descales to contiguous NT layout.
Each pipeline stage uses its own PCP group. A device AllGather still
exchanges slot mappings once per step, and an AllReduce after each
layer's writes ensures both ranks finish before attention reads the cache.
Other batches and pairs that cannot establish IPC use the collective and
scatter path.

1. **Establish a baseline.** Use a working PCP2 INT8 QFA deployment with collective KV exchange. Setting `enable_qfa_pcp2_fusion` to `false` (the default) preserves the existing backend. If that backend rejects PCP, use a known working collective baseline and record both revisions.
2. **Check outputs.** Replay identical token IDs with greedy sampling. Compare generated token IDs with the baseline for a full chunk, a prompt ending in a partial chunk and a multi-token continuation that reads the populated cache. Investigate mismatches before comparing speed.
3. **Confirm dispatch.** Look for `QFA PCP2 fused prefill dispatched with 48 KV programs and native Q` in worker logs. Profile a warmed-up prefill on both ranks of a pipeline stage and check for `_qfa_pcp_prepare` before QFA. A trace with only the fallback path cannot measure the fusion.
4. **Measure end to end.** With profiling off, replay eight distinct 131,072-token prompts at concurrency eight with one output token each. Allow room for the output token in the model context. Keep pipeline parallelism, chunk size, cache settings and request order fixed. Reset the prefix cache before each trial. Report the first trial separately if it includes compilation. Report input tokens/s and time to first token across trials, along with the observed variation.

## Run the standalone benchmark

Use two or four mutually accessible A3 devices, one process per device,
with the same device ordering and a trusted Gloo group. From the repository
root in an Ascend vLLM environment, run each case on idle devices.

```bash
export PYTHONPATH="$PWD/benchmarks:$PWD:$PYTHONPATH"
torchrun --standalone --nproc-per-node=2 -m pcp_qkv.benchmark --tokens 16384
torchrun --standalone --nproc-per-node=4 -m pcp_qkv.benchmark --tokens 8192
```

`--tokens` counts global tokens. The default without `--breakdown` is 8192. For a 48-vector-core
device, try `--q-programs 16`, `24` and `32` with the same inputs. The
default reserves half the grid for Q. Each setting changes JIT constants.
`--repeats` sets the timed sample count per mode (default 30).

### Isolate Q and KV costs on two devices

From the checkout root, put the benchmark directory on the import path.
This avoids collisions with the upstream vLLM `benchmarks` package.

```bash
PYTHONPATH="$PWD/benchmarks:$PWD:$PYTHONPATH" \
  torchrun --standalone --nproc-per-node=2 -m pcp_qkv.benchmark \
  --breakdown --tokens 15232 --q-programs 24 --warmup 5 --repeats 50
```

With `--breakdown`, the default global token count is 15,232. The two
senders each hold 7,616 rows of contiguous BF16 Q [7616, 32, 256] and
K/V [7616, 2, 256]. The experiment uses 119 active pages of 128 rows
with a pitch of 132,096 bytes. The slot view has stride (15232, 1),
matching a sender column in the gathered receiver tables. Inputs, V
scales and page IDs are synthetic. A fixed seed keeps inputs identical
between modes. The cache includes two guard pages.

| Case | Timed work |
| --- | --- |
| `native_q` | NPU dynamic Q quantization and contiguous NT descales |
| `q_*` | Triton Q only, with preallocated outputs |
| `kv_local_*` | KV quantization, reordering and one local cache write |
| `kv_peer_*` | The same operations with one remote destination |
| `kv_local_pair_*` | Write two distinct local buffers using both receivers' slots |
| `kv_ipc_full`, `kv_ipc_split` | Write the local cache and the peer cache using the same slots |
| `kv_ipc_native_q` | Full-grid KV quantization and IPC scatter followed by native Q quantization and contiguous NT descales |

The combined case measures both operations on one stream within the same
event interval. It includes native output allocation. Only the experimental
split cases use `--q-programs`. Serving also exchanges slot tables, fences
the writers with HCCL and notifies the cache consumer. These costs are
outside the microbenchmark.

The `full` suffix gives the branch all vector programs. The `split`
suffix uses its allocation from the concurrent launch. At 48 programs
and a 24/24 split, compare `q_split` and `kv_ipc_split` to identify the
longer isolated branch. Compare `concurrent` with the slower branch
and `serial_split` to estimate scheduling overlap. Compare
`kv_ipc_split` with `kv_local_pair_split` to hold the write volume
constant. This difference includes any changes in contention and
cannot measure link latency in isolation.

A partial writer checks only its assigned logical rows against the
reference and verifies the rest remain untouched, including rows in a
page shared by both senders. Q-only runs check for stray cache writes.
KV-only runs check both Q output canaries.

### Data and ownership

The input on each rank is contiguous BF16 Q, K and V in token-major order
with 32 query heads, two KV heads and 256 channels. Each rank owns one front
and one back half-shard. Each receiver independently permutes 128-token
pages. The host computes the first slot of each eight-token tile in each
replica. All slots in a tile are contiguous and within one page.

- Q programs reduce one head across the channel dimension for eight tokens.
  They store INT8 Q locally and write FP32 descales directly in head-major
  order. Each local Q row has exactly one writer regardless of group size.
- KV programs dynamically quantize K, apply per-head V scales and transpose
  fragments once. The sender writes a 256-byte strip per fragment and eight
  FP32 K descales per head into each mapped replica, including its own.
  The regular benchmark adds 512 padding bytes per page. The PCP2
  breakdown uses compact page spacing.
- The two program ranges are independent. The grid gives the device an
  opportunity to overlap Q with remote stores. Actual co-residency, link
  contention and speedup depend on the device and compiler.

[PR #29084](https://github.com/vllm-project/vllm-ascend/pull/29084) motivated
the experiment with a four-rank pull protocol and separate Q quantization.
Here each sender pushes directly to disjoint final slots. There is no
intermediate gathered packet, device-side polling or flag reuse. A local
kernel return alone does **not** establish that other writers are done.
All processes synchronize the device and rendezvous before reading or
reusing a cache. The benchmark retains the mappings through the last fence.

### Controls and validation

| Mode | Launches | Q and KV program counts |
| --- | ---: | --- |
| `serial` | 2 | Each launch uses the full grid |
| `serial_split` | 2 | Each launch uses its share of the grid |
| `concurrent` | 1 | Both shares run in one grid |

The two serial controls execute KV first and then Q using the same device
functions as the concurrent run. Compare with `serial_split` to hold worker
counts fixed and with `serial` to measure the cost of dividing the grid.
Fewer launches can also affect latency. Use a hardware trace to establish
overlap before attributing any change to communication hiding.

Each mode warms up before timing (`--warmup`, default 3). Each sample
records NPU event time and host wall time through the completion
barrier. For each metric the benchmark takes the slowest rank per sample
and reports the median in microseconds. Device percentiles use the slower
rank per sample. Per-rank medians are also reported. Setup, mapping, compilation, the
initial rendezvous, reference checks and attention are outside the timer.
The Gloo fence is included only in wall time. These controls compare two
ways of scheduling IPC writes. They do not measure HCCL or serving latency.

Native NPU quantization and a CPU gather reconstruct logical token order
independently. The runner checks INT8 bytes, both guard pages and page
padding exactly. FP32 descales use relative tolerance 1e-6 and zero absolute
tolerance. A mismatch on any rank fails the run.

The benchmark requires aligned equal shards, synthetic page maps and
writable peer mappings through the torch_npu reducer. It excludes replicated
prefixes, partial tiles, idle ranks, graph capture and recovery from device
or peer failure. The entire process group is one PCP group.
