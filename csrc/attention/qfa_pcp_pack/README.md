# Experimental A3 INT8 GQA packet for PCP2

Build separately in this directory with CANN, PyTorch and torch_npu installed.

```bash
source /usr/local/Ascend/cann/set_env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
torchrun --standalone --nproc-per-node=2 validate.py
```

Load `build/libqfa_pcp.so` using `torch.ops.load_library`. Call
`torch.ops.qfa_pcp.pack(q, k, v, scale)` with contiguous BF16 Q [n,16,256],
K and V [n,1,256] and a positive finite FP32 scalar V divisor on the same NPU.
Use equal padded lengths on both ranks, 1 to 4096 local rows and no replicated tokens.

Q stays local as INT8 with FP32 descales [16,n]. Gather the byte packet along
dimension 0. Each rank contributes three consecutive sections of 256n K bytes,
256n V bytes and 4n FP32 K descale bytes. See validate.py for unpacking and a
comparison against gathering BF16 first. The QFA backend loads the library from this build directory on each worker
in a source checkout. It writes the expanded rank-major slots, trims Q padding
and uses the BF16 gather fallback for larger or replicated batches. This
requires the Qwen3.5 recurrent PCP model changes for full model execution.
The library is not packaged automatically in the wheel.
