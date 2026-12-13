# merge_paged_c8_partitions

## Description

- **Function**: Merge history/local QSFA contexts using max/sum statistics and apply the sink once.
- **Formula**: Let p=max(max_h,max_l,sink), w_i=sum_i*exp(max_i-p). output=(context_h*w_h+context_l*w_l)/(w_h+w_l+exp(sink-p)). Empty/invalid partitions contribute zero.
- **Algorithm flow**: Eight query/head rows per program, stable FP32 exponent weighting and explicit empty/nonfinite-statistic masking.
- **Supported modes**: 950PR&950DT Products for the packed-C8 DFly path; native QSFA and the target mirror/writer are required. This move adds no hardware qualification.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `context` | Input | [2*queries,heads,value_dim], optional singleton query axis | FP16/BF16/FP32 | ND |
| `maximum, sums` | Input | Contiguous paired [2*queries,heads] statistics | FP32 | ND |
| `partition_live` | Input | Contiguous [2*queries] flags | bool | ND |
| `sinks` | Input | Contiguous [heads] logits | FP32 | ND |
| `output` | Output | Fresh [queries,heads,value_dim] | context dtype | ND |

## Constraints

Complete partition pairs, nonzero head count and power-of-two value width; QSFA supplies compatible contiguous statistics on one device. Inputs are read-only. Runtime and graph capture use the same wrapper and launch options.

## Origin and Differences

- **Origin**: HY4 Flash DFly adaptation from #24524, split into #25715.
- **Differences**: This reorganization moves the existing implementation into its own operator module. Arithmetic, rounding, tiling, specialization controls and launch options are unchanged. Moving source modules may invalidate old JIT artifacts once. There is no standalone warmup registration; runtime/dummy/capture share the wrapper.

## Test Cases

FP16/BF16/FP32, empty/NaN statistics, exact-zero empty output and a once-only sink; real QSFA integration additionally compares against dense CPU attention. Numerical device tests are canonical nightly cases; CPU tests cover host allocation, dispatch/rejection and ownership rather than emulating device arithmetic. No full-model accuracy/performance result is inferred from these tests.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy4_dfly_merge_paged_c8_partitions.py::test_partition_merge_ignores_empty_statistics
```
