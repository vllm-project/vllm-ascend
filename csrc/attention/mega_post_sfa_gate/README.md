# DSA post-SFA gate and output packing

## Operation

The A3 and A5 kernels apply the DSA gate after sparse flash attention and pack the
result for the output-TP projection. They round the sigmoid to BF16 before
multiplication, preserving the rounding order of the unfused gate. Output
rows past the valid token count are zero-filled.

The operator replaces the gate layout conversion, Triton
`flash_attention_gate` and output packing before the output-TP projection.
The kernel reads the token-major attention output and the rank-major gate
directly and writes the packed, rank-major result. A caller with the same
layouts, capacities and BF16 rounding order can reuse this interface.

## Torch interface

```python
packed = torch.ops._C_ascend.mega_post_sfa_gate(
    attn_out, gate_raw, t_local, tp_size, chunk_size, gate_cap, o_cap
)
```

| Parameter | Shape or type | Meaning |
| --- | --- | --- |
| `attn_out` | BF16 `[T, P * W]`, or an equivalent view | Token-major attention output |
| `gate_raw` | BF16 `[P, G, W]`, or an equivalent view | Gate in rank-major order |
| `t_local`, `tp_size`, `chunk_size` | `T`, `P`, `W` | Valid rows, ranks, and columns per rank |
| `gate_cap`, `o_cap` | `G`, `O` | Gate and output row capacities |
| `packed` | Flat BF16 tensor of length `P * O * W` | Logical shape `[P, O, W]` |

Inputs must be on the same NPU. Rank count and width must be positive, and
both capacities must cover all valid rows. The host checks that the tiling
counters fit the device kernel.

## Build and dispatch

The Ascend 910_93 (A3) and Ascend 950 (A5) branches of `csrc/build_aclnn.sh`
include this operator. The package build
compiles the kernel in `op_kernel/` and its shape and tiling rules in `op_host/`.
The host tiling caps the block count by the output row count and available AIV
cores. BS12 local TP8 and single-rank BS12 inputs use separate tiling keys.
Both layouts share the general kernel path for other supported shapes.
The SFA caller uses the fused operator for matching local TP projection groups.

A3 uses arch22 vector instructions with FP32 UB scratch for sigmoid and
multiplication. It shares the two-slot DMA pipeline, direct rank-major gate
reads, output packing and padding with A5. The largest tile uses 48 KiB of UB
(24 KiB for BF16 DMA slots and 24 KiB for FP32 arithmetic). A3 only builds
and selects general tiling key 0; A5 retains its register-resident VF and BS12
specializations. The Python caller dispatches through the registered operator
on either device without a separate layout conversion.

## Validation

The [single-card test](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_mega_post_sfa_gate.py)
covers BF16 rounding, padding, unaligned widths, invalid sizes, and ACL Graph
replay with changed inputs. It includes the A3
local-TP shape `T=G=O=4`, `P=16`, `W=768`, and a partially padded graph bucket.
The Decode BS12 benchmark uses `T=G=O=48`, `P=8` for local TP, and `W=1536`.

## A3 validation coverage

The A3-only `TestMegaPostSfaGateA3` single-card cases cover BF16 inputs,
TP1/4/8/16, widths 126/128/130 around the alignment boundary and
2046/2048/2050 around the tile boundary, an odd width, empty inputs,
padding, invalid capacities, Meta layout and ACL Graph replay. The
independent PyTorch reference preserves intermediate BF16 sigmoid rounding.
Comparisons use `rtol=8e-3, atol=2e-3`; padding and unchanged inputs are
checked exactly. Loading or registration failures fail these cases on A3.

The A3 (`ascend910_93`) build and host selector use only general tiling
key 0. The existing ACLNN two-stage adapter is reused without interface
changes. Run these cases on one A3 NPU:

```bash
pytest -v tests/e2e/nightly/single_node/ops/singlecard_ops/test_mega_post_sfa_gate.py::TestMegaPostSfaGateA3
```
