# A3 W4A8 grouped matmul, SwiGLU and quantization replay

This manual single-card regression uses real rank-0, layer-0 operator inputs.
It needs an Ascend A3 runtime with the vLLM Ascend extension and custom OPP
built and installed from the revision under test. Run one process per OPP
revision.

## Capture a fixture

Use a dedicated vLLM Ascend service with an A3 W4A8 model that reaches
`grouped_matmul_swiglu_quant_v2` in layer 0. Use eager mode and point
`PYTHONPATH` to this directory. Set `VLLM_ASCEND_GMM_CAPTURE_DIR` to a fresh
directory writable by the service, then add
`--worker-cls capture_worker.CaptureWorker --enforce-eager` to the usual
service command. After readiness, create an empty file named `enabled` in
that directory. The worker records the first invocation of each dispatched
row count (up to 12 shapes) as `rows-<count>.pt`, with shared weights in
`weight.pt`. No checkpoint needs to be copied into the repository.

For a model routing to 10 experts per token, submit prompts as token IDs with
`max_tokens=1` and capture these actual prefill layouts:

| Requests × input tokens | Dispatched rows |
| --- | ---: |
| 1 × 1 | 10 |
| 1 × 56 | 560 |
| 1 × 512 | 5,120 |
| 2 × 512 | 10,240 |
| 3 × 512 | 15,360 |

For multi-request cases, verify the captured row counts to confirm that the
requests ran in the same prefill step. The reference fixture should come
from the fixed OPP if using the exact capture comparison. Fixture files
contain model weights and intermediate activations, so keep them outside
Git.

## Run the checks

Stop the capture service to free the device. Set up the CANN environment
and select the A3 device as usual, then run:

```bash
python replay.py /path/to/fixture --output replay.json --check-capture
OPENBLAS_NUM_THREADS=1 python cpu_reference.py /path/to/fixture --output cpu.json
```

The replay interleaves dispatch sizes for 30 rounds, compares INT8 codes and
scales exactly, and checks by-expert row reversal and duplication. It also
records dequantized error against a BF16 grouped matmul + SwiGLU + dynamic
quantization reference. The script writes its JSON before exiting nonzero
on a regression. To assess repeatability alone on the original OPP, omit
`--check-capture`.

The CPU script is independent of the Ascend kernel. It checks held-out rows
from the saved outputs using the A3 MSD rounding and scaling rules. The
fixture should use per-channel scales and `swiglu_limit=0`.
