# Optional HC combine and TextGatedResidual fusion

This experimental inference path targets Qwen4 on Ascend A3. It reuses the
installed TextGatedResidual pipeline and inserts the pending residual update
into its input stage. The default is off. Regular builds do not require
these sources or either shared library.

## Build and test

Use the same Linux environment and Python interpreter as the server. The
tested environment has the A3 compiler, CANN 9.3.0.P253, the matching
ops-transformer headers, PyTorch and torch-npu. Run from the source root.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python csrc/kernels/hc_combine_mix/build.py --output vllm_ascend/models/qwen4_exp/libhc_combine_mix.so
python csrc/kernels/hc_combine_mix/build_binding.py
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc_fused.py -k test_a3_combine_mix_exact
```

The two shared objects must be next to the imported `hc_fused.py` on each
worker. The build customizes a temporary copy of the toolkit headers.
It checks the SHA-256 digests of the three affected pipeline headers before
specialization. It never modifies the installed toolkit. A digest mismatch
requires reviewing the new layout, synchronization, tile dimensions and
workspace sizing before porting. Do not disable the checks. Rebuild after
changing the CANN, torch-npu or PyTorch installation.

Enable with `--additional-config '{"qwen4_exp":{"fused_hc_combine_mix":true}}'`.
Merge this into any existing additional config. An eligible model with the
flag enabled needs both libraries at weight preparation time. Disable the
flag and restart to use the original implementation.

## Numerical and dispatch contract

- BF16, four branches, hidden size 2048, rank 256, FP32 gamma and final
  injection weights. The input stage promotes to FP32, multiplies, adds and
  rounds back to BF16 before the original RMS normalization. Its three
  outputs are the rounded residual, mixed activation and next injection.
- The model selects this path for 2048 to 4096 rows in multiples of four
  with contiguous, zero-offset inputs. The binding checks the physical
  format of each input because FRACTAL_NZ can report contiguous strides.
  ND tensors pass through without a copy. The binding converts other
  formats to ND before the kernel reads the rows.
- A full 128-row tile is split across two vector sub-blocks. A partial tile
  still needs 32-byte scale transfers.
  Smaller batches including typical decodes, unsupported layouts and
  boundaries without injection follow the existing path.
- Test both the entry point and end-to-end generation before deployment.
  Compare greedy IDs on identical prompts, validate known answers, measure
  prefill and decoding separately, and check cache hits and preemptions.
  Keep the scheduling and batching settings identical across runs.
