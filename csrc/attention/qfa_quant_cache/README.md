# Fused INT8 QFA preparation on A3

Build vLLM Ascend from this revision in the matching vLLM and CANN environment.
On an A3 host the default custom kernel build includes this operator.

```bash
python -m pip install -v --no-build-isolation -e .
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_qfa_quant_cache.py
python benchmarks/benchmark_qfa_quant_cache.py --heads 8
```

Use a checkpoint with `QK_INT8_DYNAMIC_V_INT8` and the existing
`--kv-cache-dtype int8 --block-size 128` options. For Qwen3.5-397B with
32 Q heads and two KV heads, TP sizes 2, 4, 8 and 16 give 16, 8, 4 and 2
Q heads per rank respectively. Each rank has one KV head. Pass the local
Q head count to the benchmark with `--heads` (default 16). The backend
selects the corresponding specialization automatically for
contiguous BF16 inputs and aligned PA_NZ packets. No additional flag or
standalone shared library is required.

The backend retains split preparation on A2, when the extension is absent,
and for other geometries or input layouts. KV-sharing consumers only
quantize Q. The attention computation itself is unchanged.

## Internal interface

After `vllm_ascend.utils.enable_custom_op()` loads the extension, the
backend invokes the following operator on the current NPU stream.

```python
q_int8, q_descale_nt = torch.ops._C_ascend.qfa_quant_cache(
    query, key, value, v_scale, pages, offsets, k_nz, k_descale, v_nz
)
```

- Query has shape `[T, H, 256]` with H in {2, 4, 8, 16}.
  Key and value have shape `[T, 1, 256]`.
  The inputs cover the same positive number of tokens. V uses a positive
  FP32 divisor of shape `[1]` from the layer calibration.
- Pages and offsets are contiguous INT64 vectors of length T derived from
  the step slot mapping. Live tokens must have distinct destinations.
  Padding maps to the reserved null block.
- The three mutable views come from `qfa_int8_paged_cache_views` and share
  the same byte pitch. K and V are INT8 `[blocks, 1, 8, 128, 32]`.
  K descales are FP32 `[blocks, 1, 128, 1]`. Packet starts and pitch must
  be 32-byte aligned. The kernel writes the specified token slots in place.
- The outputs are INT8 Q in the input layout and contiguous FP32 descales
  in `[H, T]` order. Each Q or K row uses its own absolute maximum.
  The backend notifies KV transfer after submitting the write.

The benchmark compares both paths in alternating order over 15 rounds.
It reports median microseconds per call and checks the complete cache
and both outputs before and after changing graph inputs. It excludes
attention and model execution.
