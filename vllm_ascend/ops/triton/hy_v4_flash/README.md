# HY4 Flash operators

This directory contains HY4's Triton kernels and their existing tensor-level
launchers. Model classes, checkpoint loading, batch metadata and graph ownership
remain in `vllm_ascend/models/hy_v4_flash/`.

| File | Responsibility |
| --- | --- |
| `attention_ops.py`, `cache.py`, `window_flash256.py` | Attention preparation, packed C8 reads/writes and attention operator calls. |
| `indexpool_ops.py` | IndexPool scoring, quantization, candidate expansion and page selection. |
| `engram_kernels.py` | Engram hashing, mapped-table lookup and gate/residual operators. |
| `ihc.py`, `rope.py` | HyperConnection and rotary-position operators. |
| `dfly.py`, `moe.py`, `vocab.py` | Draft-model tensor operations, local-expert masking and vocabulary indices. |
| `prefill.py`, `prepare.py` | Prefill and target-input preparation kernels. |

The relocation preserves kernel bodies, launch parameters, precision boundaries,
supported shapes and fallback decisions. It introduces no operator or switch.
Existing HY4 unit and NPU operator tests import these implementations directly.
See [Engram operators](../docs/engram.md) for the existing Engram interfaces.

CATLASS implementations are in `vllm_ascend/ops/catlass/hy_v4_flash/`.
The native CPU lookup and its loader are in `vllm_ascend/ops/cpu/`;
`engram_row_lookup_cpu.so` must reside beside `hy4_engram_lookup.py`.
