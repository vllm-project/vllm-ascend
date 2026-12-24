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
| loopmax_attn_out | 5280 | 5280 | 96 | 1056 | 96 |
| gate_up_nz | 5280 | 35840 | 256 | 480 | 48 |
| loopmax_gate_up | 5280 | 35840 | 896 | 96 | 16 |
| qkv_nz | 5280 | 15840 | 80 | 1056 | 96 |
| loopmax_qkv | 5280 | 15840 | 880 | 96 | 16 |
| mlp_down_nz | 17920 | 5280 | 48 | 1792 | 224 |
| loopmax_mlp_down | 17920 | 5280 | 96 | 1120 | 224 |
| adapter_half_fp32 | 5280 | 5280 | 48 | 1760 | 176 |
| loopmax_adapter | 10560 | 5280 | 96 | 1056 | 96 |
| loopmax_vocab | 5280 | 65536 | 256 | 480 | 48 |

The cube kernels use 20 blocks. LoopMax block projections have separate 16-
and 32-row entry points that share a stage-major weight buffer. The mixed Cube
and Vector vocabulary kernel scores 16 proposal rows. It rounds scores to BF16
before returning each group's best score and first matching ID, plus its first
NaN ID. The proposal merges the group records and drops the anchor's predicted
token when drafting. Vocabulary scoring uses an additional packed copy of the LM head.
Other cube entry points use one input row. Packed weights store 16 adjacent
input elements per output row. LoopMax keeps the original weights for other input shapes and
packs one copy per gate/up, attention, MLP down, or adapter weight, including the
drafter's attention weights. The attention output projection accepts a
contiguous matrix with the ND or base NCHW format tag. The latter is how
the proposal's BSND attention can expose the same row-major bytes.
The LoopMax gate/up and QKV kernels share a two-slot L1 schedule that overlaps
the next packed-weight transfer with Cube computation. Packed weight reads use the verified L2 bypass
alias. The kernel visits K in ascending order and rounds the accumulator to BF16
during the output write.
The LoopMax MLP down kernel reads each packed stage in two 560-column
transfers. Two L1 slots overlap weight loads with Cube work, and each input
tile in L1 serves all output tiles assigned to its core.
The LoopMax adapter reads state and embedding as separate inputs and accumulates
their full dot product in checkpoint order before rounding to BF16.
The single-row adapter writes FP32 partial outputs so the two projections can be added
before the BF16 cast. The vector image includes residual RMSNorm, paired
RMSNorm, bias plus rotary embedding, and SwiGLU.

The original NZ projections, single-row attention output, and cache-bypassing
LoopMax projections read weights through a device-specific alias. The runtime checks the device
offset before loading the images. Keep the tile table in `huginn_c220.py`,
the launcher dimensions and the CCE images synchronized. Qualify new devices
and offsets independently before enabling them.
