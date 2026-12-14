# gather_row: host-CPU implementation for HiSparse

A standalone host implementation of the HiSparse `gather_row` operator. One row
walk (`gather_row_impl.h`) is compiled into a plain C-ABI shared library,
`libgather_row_cpu.so`, which links only libc/libstdc++ (optionally libgomp) and
has no torch, torch_npu or CANN dependency. Python loads it through ctypes, so a
CPU-only process can gather without initialising CANN. The shape follows the
Engram host row pack (`csrc/engram_hixl/native.cpp`).

Semantics follow `vllm_ascend/ops/triton/hisparse.py::gather_rows_kernel`.

## Why a CPU implementation

Moving a row from host memory to the device one descriptor at a time costs about
5 us per 512 B row, i.e. roughly 0.1 GB/s. The library instead packs a contiguous
destination *run* into a pinned staging buffer in hot-cache byte order and lands it
with one DMA, so the host-to-device bytes cross PCIe once and no per-row descriptor
is paid. Measured pinned H2D on A2 is 21-22 GB/s, and the Triton kernel reading a
host-mapped cache already reaches 20.6 GB/s (about 95% of the link), so the CPU
path changes the *mover*, not the link: it removes descriptors and CPU-side index
work from the AI Core. It also lets the host cache stay unmapped for the device,
because the CPU is its only reader.

For a host-resident hot cache (Engram / host-side KV) the same walk runs host to
host, one `memcpy` per row spread over a worker pool.

## Layout

| Layer | File | Notes |
| --- | --- | --- |
| Row walk | `gather_row_impl.h` | The only copy of the row walk and the stage walk; header-only |
| Host library | `native.cpp` -> `libgather_row_cpu.so` | C ABI: `gather_row_pack`, `gather_row_stage`, `gather_row_stage_work`, `gather_row_pack_work`, `gather_row_last_error` |
| Python wrapper | `vllm_ascend/hisparse/gather_row.py` | ctypes loading, the `GatherNotStaged` fallback contract, pinned-mirror and staging reuse |
| Randomised check | `tests/ut/hisparse/test_gather_row_cpu_h2d.py` | Random shapes, modes and padding patterns: stage+blit must equal pack byte for byte, and the single-run probe must accept exactly the plans with one written run |

## Semantics

All inputs are flat storage; the layout travels in the arguments:

- `source`, `destination`, `attention`: int32 `[rows, top_k]`
- `counts`: int32 `[rows]`, compact mode (mutually exclusive with `mask`)
- `mask`: uint8/bool `[rows, top_k]`, miss-mask mode
- `state`: int32 `[rows]`; `state[row] < 0` marks a padding row
- `host`, `hot`: uint8 row storage, `hot` updated in place

Parity points confirmed against the Triton kernel:

1. `source >= host_rows`: the Triton load is masked to zero but the store still
   happens, so the destination row is cleared.
2. `state[row] < 0`: nothing is copied, but `attention` still receives `-1` (the
   attention store sits outside the copy branch).
3. `destination >= hot_rows`: nothing is copied, `attention` is still written.
4. `counts` is clamped to `[0, top_k]`; `mask` only gates copies, never attention.
5. `attention = destination // hot_block * attention_block + destination % hot_block`,
   or `-1` for a padding row or a negative destination.
6. Duplicate destinations are unordered, as in the Triton kernel.

`host` and `hot` must not overlap: rows are copied with `memcpy`, and an in-place
compaction has no defined result in the Triton kernel either. The Python wrapper
rejects overlapping buffers.

## Host-to-device staging rules

`gather_row_h2d` splits the plan into runs of destination slots that the walk
writes completely, and moves each run with one contiguous DMA:

- `gather_row_stage_work` runs three linear passes (covered slot range, bitmap
  mark, maximal-run merge), so no sort is needed. Gaps between runs - mask misses,
  compact columns past the count, padding rows, negative sources - are not moved,
  which is why a run can be landed without overwriting a live row.
- Each run costs one DMA descriptor, about 4 us on A2, so the run count is the
  budget: `_MAX_STAGED_RUNS = 32`. Above that the wrapper raises
  `GatherNotStaged` instead of falling back to one descriptor per row.
- The hot cache must be dense (`hot_stride_bytes == hot_block * row_bytes`). A
  padded block stride makes a run a strided view, and one DMA would rewrite the
  inter-block padding.
- `chunk_bytes` is off by default: one DMA per run. Splitting a run into pack/DMA
  chunks was implemented and measured slower on A2 (8.4 MB: 0.92 ms as one DMA
  versus 1.82 ms at 2 MB chunks), because every chunk pays another descriptor.
  An explicit budget must cover at least `_MIN_DMA_BYTES` (64 KiB).
- `GatherNotStaged` means "this plan does not meet the staging condition". A
  missing or stale library is a `RuntimeError`, never a fallback.
- `attention` is not covered by the run budget: every walked column gets its
  index, and `stage_rows == 0` is the attention-only pass for plans with nothing
  to move. Compact plans do not walk `col >= counts[row]`; the wrapper fills those
  columns with `-1` so a reused staging buffer cannot leak stale indices.

## Build

The library is built by the `gather_row_cpu` CMake target and installed next to
the Python package (`vllm_ascend/libgather_row_cpu.so`) by `pip install -e .`.
A `COMPILE_CUSTOM_KERNELS=0` install does not build it; compile it directly after
changing `native.cpp`:

```bash
g++ -O3 -DNDEBUG -fPIC -shared -fopenmp -DGATHER_ROW_HAVE_OPENMP=1 -std=c++17 \
    -pthread csrc/attention/gather_row/native.cpp -o vllm_ascend/libgather_row_cpu.so
```

Without `-DGATHER_ROW_HAVE_OPENMP=1` the same sources build the single-threaded
fallback, which is what a host without OpenMP gets.

## Tests

```bash
# CPU accuracy: host-to-host, the stage/probe invariants, H2D argument checks
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest -q tests/ut/hisparse/

# H2D accuracy on an NPU, against a NumPy reference and (for one dense plan)
# against the Triton kernel
python3 -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_gather_row_h2d.py
```

The CPU tests build the library from `native.cpp` when the installed package does
not ship one - with the same OpenMP flags as the CMake target - so they also run in
the CPU job that installs with `COMPILE_CUSTOM_KERNELS=0`. Without a C++ compiler
they skip with the command to build it by hand.

## Benchmarks

`benchmarks/benchmark_gather_row.py` (host-to-host versus Triton) and
`benchmarks/benchmark_gather_row_h2d.py` (pack plus DMA, per call). Usage and the
A2 reference numbers are in `benchmarks/README.md`.

## Implementation notes

- The worker count follows the bytes actually copied
  (`rows * top_k * row_bytes`), not the source matrix size: a compact plan may
  touch far less than `top_k`, and a size-based formula puts every decode shape on
  the one-thread path. The ladder is 1 thread below 256 KiB, 8 below 1 MiB, 16
  below 8 MiB, 32 below 128 MiB, and 48 above; `threads` overrides it.
- The parallel unit is (row, column block), so a small `rows` - prefill staging
  with 1-16 rows - still uses every worker. Column blocks never cross a row, which
  keeps a row's writes on one thread.
- A power-of-two `hot_block` turns `/` and `%` into a shift and a mask, computed
  once when the layout is parsed.
- The layout is validated once before the row loop (`ValidateLayout`), so the row
  loop carries no bound checks.
- `attention`, `counts` and `mask` are dispatched as templates outside the row
  loop; the loop itself is unrolled four wide and prefetches the next rows.
- OpenMP uses its persistent pool: no thread is created per call.

Tried and dropped: `OMP_SCHEDULE=guided`, `OMP_PROC_BIND`, NUMA pinning (lower
single-node bandwidth), `OMP_WAIT_POLICY=active` (within noise), `madvise`/THP,
sorting by destination before writing (the sort costs more than it saves), and
hand-written 64 B / 16 B copy loops (same speed as libc).

## Limits

- Only contiguous destination runs can be staged. A scattered plan makes the
  wrapper raise `GatherNotStaged` and the caller keeps the Triton implementation.
- The wrapper is not wired into the HiSparse `_gather` switch yet; this operator,
  its tests and its benchmarks are delivered on their own.
- `gather_row_h2d` reuses pinned staging buffers keyed by shape, so two concurrent
  calls with the same plan shape would share a buffer. The production path is
  single-threaded per instance.
