# build_replay_swa_slots

## Description

DeepSeek V4.1 bounded replay gathers SWA KV rows into compact global token order before writing them. This operator prepares the write addresses for every selected SWA builder in one launch. It reads one physical slot per token from the corresponding global cache group. A nonnegative slot maps to `(slot // page_size, slot % page_size)` and is preserved in the flat output. Negative slots produce a flat address of `-1` and the pair `(-1, -1)`.

## Devices and execution modes

- **Device targets** include Atlas A2, Atlas A3, and Ascend 950PR/950DT with Triton-Ascend. The operator uses the same integer address calculation on each device family.
- **Serving path** is PCP prefill on Model Runner V2 for DeepSeek V4.1 bounded replay. The replay adapter accepts `NONE` and `FULL_DECODE_ONLY`. In both configurations the operator runs in eager prefill preparation. With `FULL_DECODE_ONLY`, decode can use ACL graphs independently of this operator.

## Parameters

| Parameter | Contents | Type and shape |
| --- | --- | --- |
| global_slots | Compact global write slots, with independent group and token strides | int64 [cache groups, tokens] |
| group_specs | Contiguous rows containing the physical cache group index and positive storage page size | int32 [SWA builders, 2] |
| warmup | Compile the runtime kernel during replay state initialization | bool |
| coords | Allocated page and row addresses | int32 [SWA builders, tokens, 2] |
| flat | Allocated physical slots | int64 [SWA builders, tokens] |

## Constraints

The operation is local to a device and uses the scheduler-global write order. Repeated physical group indices and empty token batches are supported. The inputs are read-only. Each Triton program handles one SWA builder and up to eight consecutive tokens. Padded tiles use masked loads and stores. Other cache planes retain their own addressing and compression rules.

## Tile selection

On Atlas A2 with PCP4/TP2, the tile sweep covered 24 input shapes captured from serving, with 128–318 replay tokens, 10 SWA builders, and five physical cache groups. Of the tile sizes 8, 16, 32, 64, 128, 256, and 512, tile 8 was fastest for 21 of 24 shapes in each cache condition. Tile 16 was fastest for the other three. Both warmup and runtime use `REPLAY_SWA_SLOT_TILE_SIZE`.

The following medians measure from prepared global slots to both outputs ready. The fused paths include both output allocations. The per-builder path retains its preallocated outputs and shares them within each physical cache group. The benchmark excludes planning and communication.

| Path | Hot cache (ms) | After L2 eviction (ms) |
| --- | ---: | ---: |
| Existing per-builder path | 2.229 | 2.249 |
| Fused with the 256-token prototype tile | 0.214 | 0.234 |
| Fused with the 8-token tile | 0.155 | 0.174 |

## Runnable example

Run this in a Python environment with vLLM Ascend, Torch NPU, and Triton-Ascend installed on a machine with an Ascend NPU. The single cache group uses pages of 128 slots. Physical slot `130` maps to page `1`, row `2`, and invalid slot `-1` maps to `(-1, -1)`.

```python
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.decoder_replay import build_replay_swa_slots

slots = torch.tensor([[130, -1]], dtype=torch.int64, device="npu")
specs = torch.tensor([[0, 128]], dtype=torch.int32, device="npu")
coords, flat = build_replay_swa_slots(slots, specs)

coords_list, flat_list = coords.cpu().tolist(), flat.cpu().tolist()
assert coords_list == [[[1, 2], [-1, -1]]]
assert flat_list == [[130, -1]]
print(coords_list, flat_list)
```

## Origin and test cases

The address calculation follows the uncompressed path in AscendDSAV41MetadataBuilder._build_cache_slots. The standalone device comparison checks reordered groups, heterogeneous pages, invalid slots, 64-bit addresses, noncontiguous reads and tile tails.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_build_replay_swa_slots.py
```
