# Huginn-0125 C220 kernels

The A2 build compiles the CCE translation units with Bisheng. CMake embeds
the resulting device images into `libhuginn_c220.so`. The host launcher loads
them once per device and queues work on the current torch_npu stream.
The images and their CANN handles must stay alive during ACLGraph replay.

The device sources and shared support headers were emitted with Ascriptor
8222cd12 from the Huginn-0125 pre-LoopMax kernels. The support headers are
Apache-2.0. The build needs neither the Ascriptor Python package nor a
checkpoint. Rebuild the target after changing any device source.

| Image | BF16 input width | Output width | Output tile | Input stage | L0 K |
|---|---:|---:|---:|---:|---:|
| gate_up | 5280 | 35840 | 16 | 5280 | 880 |
| qkv | 5280 | 15840 | 16 | 5280 | 880 |
| attn_out | 5280 | 5280 | 16 | 5280 | 880 |
| gate_up_nz | 5280 | 35840 | 256 | 480 | 48 |
| qkv_nz | 5280 | 15840 | 80 | 1056 | 96 |
| mlp_down_nz | 17920 | 5280 | 48 | 1792 | 224 |
| adapter_half_fp32 | 5280 | 5280 | 48 | 1760 | 176 |

The cube kernels use 20 blocks and one input row. Packed weights use
stage-major order with 16 adjacent input elements per output row.
The adapter writes FP32 partial outputs so the two projections can be added
before the BF16 cast. The vector image includes residual RMSNorm, paired
RMSNorm, bias plus rotary embedding, and SwiGLU.

The three NZ projections and attention output read weights through a
cache-bypass alias. The runtime must confirm the device reports the encoded
offset before loading these images. Keep the tile table in `huginn_c220.py`,
the launcher dimensions and the CCE images synchronized. Qualify any new
chip or offset independently before enabling it.
