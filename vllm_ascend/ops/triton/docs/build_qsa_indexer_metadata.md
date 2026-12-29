# build_qsa_indexer_metadata

## Description

The Qwen4Exp Ascend indexer builder prepares token coordinates and cache write
slots in persistent buffers. The QSA builders share a batch for one MRV2 metadata build and pair raw and
compressed owners with the same query and sequence-length views and live extent.
MRV2 finalizes registered work before preparing inputs that read these buffers.
Each program handles 8 token rows when the output has at most 256 rows,
including graph padding, and 64 token rows for larger outputs.
Each lane searches the device query boundaries for its request and computes
the logical position as `seq_len + (row - query_end)`. The two owners receive
the same coordinates in their respective buffers to retain stable addresses.
An individual owner can also be built on its own.
The builder delegates to the existing metadata dispatch when the Qwen model
state selects the scoped HiSparse indexer path.

## Parameters and constraints

| Argument | Contract |
| --- | --- |
| `common` | Device int32 request boundaries and sequence lengths, plus the number of output token rows including graph padding. |
| `num_mapped_tokens` | Live extent taken from the final live CPU boundary. Per-request boundaries come from the device. |
| `raw` | Optional ring descriptor, its strided 2-D block table and positive ring size. Only the last ring of each query may write and block zero owns no ring. |
| `compressed` | Optional compressed descriptor, its strided 2-D block table, original slot map, positive compression ratio and keys per kernel block. Only completed groups with a valid original slot may write. Ratio one reuses the original slots. |
| Output views | Contiguous request IDs (int32), logical positions and slots (int64), sized for every output row, on the same device as the inputs. Padding receives request zero, position −1 and slot −1 for computed slot maps. |

## Origin and differences

The integer semantics follow vLLM's Qwen4Exp Torch indexer builder. The Ascend
kernel writes both owners in one pass using their individual kernel block tables.
Ascend key compression consumes slots directly and LightningIndexer consumes
per-request lengths, so the builder returns empty views for `visible_blocks`
and `k_work_metadata`. MTP prefill tail selection preserves an empty
`visible_blocks` view and selects tail rows when the Torch builder populates
the field. Union prefill retains its separate visible-length input.
Request and token counts are runtime parameters. Tile size, layout strides, ring
size, compression geometry and the presence of each owner specialize the kernel.

## Test cases

From the vLLM-Ascend root in the matching Ascend container, run
`pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_indexer_metadata.py`.
The test compares integer outputs exactly against the upstream Torch path.
It covers graph padding, mixed query lengths, empty requests, ring wrap,
page boundaries, invalid slots, strided tables, zero live rows, and valid
high-index compressed writes in a 128K context. It exercises raw-only,
compressed-only, and paired builds, graph replay after input changes, and
MTP prefill tail selection using the fused and Torch builder outputs.
