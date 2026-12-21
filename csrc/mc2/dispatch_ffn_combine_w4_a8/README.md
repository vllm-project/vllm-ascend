# W4A8 weight panels for fused MC2

On Ascend A3, set `enable_fused_mc2=1` and
`enable_w4a8_weight_prepack=true` in `--additional-config` to prepack
the target model's routed experts at load time. This requires static
expert parallelism (2–32 ranks), without LoRA, EPLB or expert offload.
Rebuild the custom operators and PyTorch extension together. Restart
the service to change layouts.

Each 256-column panel matches the existing L1 tile width. Pairing INT4
values along K lets CATLASS load B into L0B without transposing. Keeping
K slices of one panel adjacent lets the native nZ copy read a full
1024 × 256 tile in 16 contiguous 8 KiB blocks with one DataCopy call.
A final 256-row slice uses four blocks. Scales and biases keep their
original channel order.

| Projection | Dense INT32 input | Panel INT32 view |
| --- | --- | --- |
| Gate and up | [E, H, 2I / 8] | [E, 2I / 256, 256, H / 8] |
| Down | [E, I, H / 8] | [E, H / 256, 256, I / 8] |

H and I must be positive multiples of 256. Per-expert lists omit E.
Use `prepack_w4a8_weight` on both projections and pass
`prepacked_w4a8=True` to `dispatch_ffn_combine`. The helper casts bytes
to NZ before viewing them as INT32. Casting INT32 directly changes the
physical block size. The default path keeps the original zN layout.

The two-rank A3 regression test covers both weight forms, the 64/65-row
boundary, a partial K tile, malformed layouts and bitwise output parity.

```bash
pytest -q tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_dispatch_ffn_combine_w4a8.py
```
