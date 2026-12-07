# DSA post-SFA gate and output packing

## Operation

The A5 kernel applies the DSA gate after sparse flash attention and packs the
result for the output-TP projection. It rounds the sigmoid to BF16 before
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

The Ascend 950 branch of `csrc/build_aclnn.sh` includes this operator. The package build
compiles the kernel in `op_kernel/` and its shape and tiling rules in `op_host/`.
The host tiling caps the block count by the output row count and available AIV
cores. BS12 local TP8 and BS12 rank-local DCP use separate tiling keys. Both
layouts share the general kernel path for other supported shapes. The
TP8/DCP8 caller supplies one rank-local shard after the DCP merge.

## Validation

The [single-card test](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_mega_post_sfa_gate.py)
covers BF16 rounding, padding, unaligned widths, the rank-local caller, and
invalid sizes, and ACL Graph replay. The Decode BS12 benchmark uses `T=G=O=48`,
`P=8` for local TP or `P=1` for DCP, with `W=1536`.
