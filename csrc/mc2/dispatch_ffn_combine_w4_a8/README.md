# W4A8 weight panels for fused MC2

On Ascend A3, set `enable_fused_mc2=1` and
`enable_w4a8_weight_prepack=true` in `--additional-config` to prepack
the target model's routed experts at load time. This requires static
expert parallelism (2–32 ranks), without LoRA, EPLB or expert offload.
Install the Python loader, PyTorch extension and custom operator package
from the same build. An older host tiling library can accept the same
API call but misread panel dimensions. Restart to change layouts.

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

H and I must be positive multiples of 256. Use `prepack_w4a8_weight`
on both projections. It casts bytes to NZ before viewing them as INT32.
Casting INT32 directly changes the physical block size.

Call `dispatch_ffn_combine` as usual. Host tiling identifies the layout
from both logical shapes and the weight list length. Stacked experts use
rank 3 for the original zN layout and rank 4 for panels. The model loader
uses stacked experts.

The operator treats a one-item weight list as stacked. With one local
expert, keep the leading `E=1` dimension on both W13 (gate and up) and
W2 (down). For example, with `H=1024` and `I=1280`, the panel shapes are
`[1, 10, 256, 128]` and `[1, 4, 256, 160]`, respectively.

Omit `E` only when passing multiple per-expert tensors in each list.
A leading singleton on a legacy gate/up tensor is distinct from the
even number of gate/up panels.

The two-rank A3 regression test covers both weight forms, the 64/65-row
boundary, a partial K tile, malformed layouts and bitwise output parity.

```bash
pytest -q tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_dispatch_ffn_combine_w4a8.py
```
